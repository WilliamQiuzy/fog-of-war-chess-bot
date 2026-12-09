#include "evalnet.hpp"

#include <algorithm>
#include <cstring>
#include <string>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace fowsearch {

namespace {

using fow::Bitboard;

constexpr unsigned char kMagic[8] = {'F', 'O', 'W', 'N', 'E', 'T', '1', '\0'};
constexpr std::size_t kHeaderBytes = sizeof kMagic + 4 * sizeof(std::int32_t);
constexpr std::int64_t kDenominator = std::int64_t(kNetActivation) * kNetActivation * kNetOutputUnit;
constexpr int kGroup = 4;  // rows added to the sums in one pass; the loops spell the four out

// A row that adds nothing, to fill a group up.
alignas(64) const std::int16_t kZeroRow[kNetMaxHidden] = {};

// The dense inputs are shifted down with rounding towards minus infinity; the language leaves
// what a shift does to a negative number to the compiler.
static_assert((-1 >> 1) == -1, "a right shift of a negative number has to round down");

std::int32_t read_int32(const unsigned char* at) {
  const std::uint32_t bits = std::uint32_t(at[0]) | std::uint32_t(at[1]) << 8 | std::uint32_t(at[2]) << 16 |
                             std::uint32_t(at[3]) << 24;
  std::int32_t value;
  std::memcpy(&value, &bits, sizeof value);
  return value;
}

// Fills `out` with `count` 16-bit values from `at` on; returns where the next ones start.
const unsigned char* read_int16s(const unsigned char* at, std::size_t count, std::vector<std::int16_t>& out) {
  out.resize(count);
  for (std::size_t i = 0; i < count; ++i, at += 2) {
    const std::uint16_t bits = std::uint16_t(at[0] | at[1] << 8);
    std::memcpy(&out[i], &bits, sizeof bits);
  }
  return at;
}

// What a file with dense inputs has to end in: fowsearch_eval_layout's text.
std::string feature_names() {
  std::string names;
  for (int i = 0; i < kFeatureCount; ++i) names += (i ? " " : "") + std::string(kFeatureNames[i]);
  return names;
}

}  // namespace

std::shared_ptr<const EvalNet> EvalNet::parse(const unsigned char* bytes, std::size_t count) {
  if (bytes == nullptr || count < kHeaderBytes || std::memcmp(bytes, kMagic, sizeof kMagic) != 0) return nullptr;
  const std::int32_t hidden = read_int32(bytes + 8), dense = read_int32(bytes + 12), text = read_int32(bytes + 20);
  if (hidden < kNetBlock || hidden > kNetMaxHidden || hidden % kNetBlock != 0) return nullptr;
  if (dense != 0 && dense != kNetDenseInputs) return nullptr;
  const std::string names = dense != 0 ? feature_names() : std::string();
  if (text < 0 || std::size_t(text) != names.size()) return nullptr;
  const std::size_t rows = std::size_t(kNetPieceRows) + std::size_t(dense) + 2;
  if (count != kHeaderBytes + 2 * rows * std::size_t(hidden) + names.size()) return nullptr;

  auto net = std::make_shared<EvalNet>();
  net->hidden = hidden;
  net->dense_inputs = dense;
  net->out_bias = read_int32(bytes + 16);
  const unsigned char* at = bytes + kHeaderBytes;
  at = read_int16s(at, std::size_t(kNetPieceRows) * std::size_t(hidden), net->piece);
  at = read_int16s(at, std::size_t(dense) * std::size_t(hidden), net->dense);
  at = read_int16s(at, std::size_t(hidden), net->bias);
  at = read_int16s(at, std::size_t(hidden), net->out);
  if (std::memcmp(at, names.data(), names.size()) != 0) return nullptr;
  for (const std::int16_t weight : net->piece)
    if (weight < -kNetPieceLimit || weight > kNetPieceLimit) return nullptr;
  return net;
}

int net_score(const fow::Position& p, const Features& f, const EvalNet& net) {
  const std::size_t hidden = std::size_t(net.hidden);
  // The rows that take part, in whole groups: one for every piece on the board ...
  const std::int16_t* pieces[64];
  int piece_count = 0;
  const fow::Color me = p.side_to_move();
  const int flip = me == fow::WHITE ? 0 : 56;
  for (int theirs = 0; theirs < 2; ++theirs) {
    const fow::Color owner = theirs ? ~me : me;
    for (int type = fow::PAWN; type <= fow::KING; ++type) {
      const std::int16_t* table = net.piece.data() + std::size_t(6 * theirs + type - 1) * 64 * hidden;
      for (Bitboard b = p.pieces(owner, fow::PieceType(type)); b;)
        pieces[piece_count++] = table + std::size_t(fow::pop_lsb(b) ^ flip) * hidden;
    }
  }
  while (piece_count % kGroup != 0) pieces[piece_count++] = kZeroRow;
  // ... and one for every dense input that is not 0: most are 0 in most positions, and a row
  // times 0 is not worth reading.
  const std::int16_t* inputs[kNetDenseInputs + kGroup];
  std::int16_t values[kNetDenseInputs + kGroup];
  int input_count = 0;
  if (net.dense_inputs != 0) {
    const std::int16_t* row = net.dense.data();
    // Written down whether it counts or not and kept only if it does: which counts are 0 changes
    // from one position to the next, and a jump on it would be a guess.
    const auto take = [&](std::int16_t x) {
      values[input_count] = x;
      inputs[input_count] = row;
      input_count += x != 0;
      row += hidden;
    };
    for (int side = 0; side < 2; ++side)
      for (int i = 0; i < kFeatureCount; ++i) take(f.side[side][i]);
    take(std::int16_t(f.phase));
  }
  for (; input_count % kGroup != 0; ++input_count) {
    values[input_count] = 0;
    inputs[input_count] = kZeroRow;
  }

  const std::int16_t* bias = net.bias.data();
  const std::int16_t* out = net.out.data();
  constexpr std::int32_t half = 1 << (kNetDenseShift - 1);
  std::int64_t sum = 0;  // up to 1024 * 255 * 255 * 32768
#if defined(__AVX2__)
  // The copy of the library built for 256-bit vectors spells the arithmetic out, sixteen units to
  // a register: g++ at -O2 leaves the loops of the other branch scalar, and the net then costs
  // ten times the rest of a node.  The values are the same.  Rows are read from end to end, a few
  // at a time, into sums that stay in the nearest cache: the rows are what has to come from far
  // away, and a row read in order is fetched ahead.  Within a register the 32-bit numbers sit as
  // unpacklo / unpackhi leave them (units 0-3 and 8-11, then 4-7 and 12-15) from the first
  // widening to the last sum, so nothing has to put them back in order.
  static_assert(kNetBlock == 16 && kGroup == 4, "rows are taken sixteen units, four pieces and two inputs at a time");
  const std::size_t blocks = hidden / kNetBlock;
  const __m256i zero = _mm256_setzero_si256();
  const auto load = [](const std::int16_t* at) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(at)); };
  __m256i acc[kNetMaxHidden / kNetBlock];
  for (std::size_t b = 0; b < blocks; ++b) acc[b] = zero;
  for (int i = 0; i < piece_count; i += kGroup) {
    const std::int16_t *r0 = pieces[i], *r1 = pieces[i + 1], *r2 = pieces[i + 2], *r3 = pieces[i + 3];
    for (std::size_t b = 0; b < blocks; ++b) {
      const std::size_t j = b * kNetBlock;
      const __m256i two = _mm256_add_epi16(load(r0 + j), load(r1 + j)), more = _mm256_add_epi16(load(r2 + j), load(r3 + j));
      acc[b] = _mm256_add_epi16(acc[b], _mm256_add_epi16(two, more));
    }
  }
  __m256i mixed[2][kNetMaxHidden / kNetBlock];
  for (std::size_t b = 0; b < blocks; ++b) mixed[0][b] = mixed[1][b] = zero;
  for (int i = 0; i < input_count; i += 2) {
    // Two inputs at once: their rows interleaved, times the pair of their values, added in pairs.
    const std::int16_t *r0 = inputs[i], *r1 = inputs[i + 1];
    const __m256i x = _mm256_set1_epi32(std::int32_t(std::uint32_t(std::uint16_t(values[i])) |
                                                    std::uint32_t(std::uint16_t(values[i + 1])) << 16));
    for (std::size_t b = 0; b < blocks; ++b) {
      const __m256i a = load(r0 + b * kNetBlock), c = load(r1 + b * kNetBlock);
      mixed[0][b] = _mm256_add_epi32(mixed[0][b], _mm256_madd_epi16(_mm256_unpacklo_epi16(a, c), x));
      mixed[1][b] = _mm256_add_epi32(mixed[1][b], _mm256_madd_epi16(_mm256_unpackhi_epi16(a, c), x));
    }
  }
  const __m256i on = _mm256_set1_epi32(kNetActivation);
  const __m256i round = _mm256_set1_epi32(half);
  const auto widen = [](__m256i v, int high) {  // eight of sixteen 16-bit values as 32-bit ones
    const __m256i sign = _mm256_srai_epi16(v, 15);
    return high ? _mm256_unpackhi_epi16(v, sign) : _mm256_unpacklo_epi16(v, sign);
  };
  __m256i total = zero;  // four 64-bit partial sums
  for (std::size_t b = 0; b < blocks; ++b) {
    const __m256i weight = load(bias + b * kNetBlock), o = load(out + b * kNetBlock);
    for (int high = 0; high < 2; ++high) {
      const __m256i shifted = _mm256_srai_epi32(_mm256_add_epi32(mixed[high][b], round), kNetDenseShift);
      const __m256i a = _mm256_add_epi32(_mm256_add_epi32(widen(acc[b], high), widen(weight, high)), shifted);
      const __m256i v = _mm256_min_epi32(_mm256_max_epi32(a, zero), on);
      // v * out * v stays below 2^31 (255 * 255 * 32767); only the sum of them needs 64 bits.
      const __m256i term = _mm256_mullo_epi32(_mm256_mullo_epi32(v, widen(o, high)), v);
      total = _mm256_add_epi64(total, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(term)));
      total = _mm256_add_epi64(total, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(term, 1)));
    }
  }
  alignas(32) std::int64_t parts[4];
  _mm256_store_si256(reinterpret_cast<__m256i*>(parts), total);
  sum = parts[0] + parts[1] + parts[2] + parts[3];
#else
  // Every loop over the units is written as whole blocks of kNetBlock: a fixed number of steps over
  // local arrays is what a compiler turns into vector instructions without being told H (g++ at -O2
  // does so for nothing less).  The rows go in kGroup at a time, which is that much less reading
  // and writing of the sums; sums kept one block at a time instead are quicker with one compiler
  // and several times slower with another.
  alignas(64) std::int16_t acc[kNetMaxHidden];
  alignas(64) std::int32_t mixed[kNetMaxHidden];
  std::memset(acc, 0, hidden * sizeof acc[0]);
  std::memset(mixed, 0, hidden * sizeof mixed[0]);
  for (int i = 0; i < piece_count; i += kGroup) {
    const std::int16_t *a = pieces[i], *b = pieces[i + 1], *c = pieces[i + 2], *d = pieces[i + 3];
    for (std::size_t j = 0; j < hidden; j += kNetBlock)
      for (std::size_t k = j; k < j + kNetBlock; ++k) acc[k] = std::int16_t(acc[k] + a[k] + b[k] + c[k] + d[k]);
  }
  // 16-bit weights times the counts of one position: the sums fit in 32 bits with room to spare.
  for (int i = 0; i < input_count; i += kGroup) {
    const std::int16_t *a = inputs[i], *b = inputs[i + 1], *c = inputs[i + 2], *d = inputs[i + 3];
    const std::int16_t xa = values[i], xb = values[i + 1], xc = values[i + 2], xd = values[i + 3];
    for (std::size_t j = 0; j < hidden; j += kNetBlock)
      for (std::size_t k = j; k < j + kNetBlock; ++k) mixed[k] += xa * a[k] + xb * b[k] + xc * c[k] + xd * d[k];
  }

  for (std::size_t j = 0; j < hidden; j += kNetBlock) {
    for (std::size_t k = j; k < j + kNetBlock; ++k) {
      const std::int32_t a = acc[k] + bias[k] + ((mixed[k] + half) >> kNetDenseShift);
      const std::int32_t v = std::min(std::max(a, 0), kNetActivation);
      sum += std::int64_t(v * out[k]) * v;
    }
  }
#endif
  const std::int64_t scaled = sum * kNetScore + kDenominator / 2;
  std::int64_t value = scaled / kDenominator;
  if (scaled % kDenominator < 0) --value;  // rounding down below zero as above it
  value += net.out_bias;
  return int(std::clamp<std::int64_t>(value, -kNetScoreLimit, kNetScoreLimit));
}

}  // namespace fowsearch
