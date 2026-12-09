#include "eval.hpp"

#include <algorithm>
#include <cstdlib>

#include "evalnet.hpp"

namespace fowsearch {

const int kPieceValue[7] = {0, 100, 320, 330, 500, 950, 0};

namespace {

using fow::Bitboard;
using fow::Color;

constexpr int kTempo = 10;
constexpr int kPawnAdvance[8] = {0, 0, 4, 10, 20, 40, 80, 0};  // by rank, from the pawn's own side
constexpr int kExposureCap = 6;  // weight of the attacking force beyond which exposure costs no more
double g_exposure_scale = 1.0;   // written only between searches (set_exposure_scale)
const EvalWeights* g_weights = nullptr;  // likewise (set_eval_weights)
const EvalNet* g_net = nullptr;          // likewise (set_eval_net)
int g_net_margin = 0;                    // likewise (set_eval_net_margin)

// Piece-square tables from White's point of view (a1 = 0); Black mirrors ranks.
struct Tables {
  int square[7][64];

  Tables() {
    for (int sq = 0; sq < 64; ++sq) {
      const int file = fow::file_of(sq), rank = fow::rank_of(sq);
      const int file_edge = std::min(file, 7 - file), rank_edge = std::min(rank, 7 - rank);
      const int centre = std::min(file_edge, rank_edge);  // 0 on the rim .. 3 in the middle
      square[0][sq] = 0;
      square[fow::PAWN][sq] = kPawnAdvance[rank] + (rank >= 2 && rank <= 4 ? 4 * std::max(0, file_edge - 1) : 0);
      square[fow::KNIGHT][sq] = 12 * centre - 24;
      square[fow::BISHOP][sq] = 5 * centre - 8;
      square[fow::ROOK][sq] = (rank == 6 ? 12 : 0) + (file_edge == 3 ? 4 : 0);
      square[fow::QUEEN][sq] = 2 * centre;
      // A king is safest at home behind its pawns; every step forward costs.
      square[fow::KING][sq] = rank == 0 ? (file_edge <= 2 ? 15 : 0) : rank == 1 ? -15 : -45;
    }
  }
};

const Tables& tables() {
  static const Tables built;
  return built;
}

int side_score(const fow::Position& p, Color side, const Tables& t) {
  const int flip = side == fow::WHITE ? 0 : 56;
  int score = 0;
  for (int type = fow::PAWN; type <= fow::KING; ++type) {
    for (Bitboard b = p.pieces(side, fow::PieceType(type)); b;)
      score += kPieceValue[type] + t.square[type][fow::pop_lsb(b) ^ flip];
  }
  return score;
}

// Open lines into the king, scaled by what the other side has to use them.
int exposure(const fow::Position& p, Color side) {
  const int king = p.king_square(side);
  if (king == fow::NO_SQUARE) return 0;
  const Bitboard enemy = p.by_color[~side];
  const int force = 3 * fow::popcount(p.by_type[fow::QUEEN] & enemy) + fow::popcount(p.by_type[fow::ROOK] & enemy) +
                    fow::popcount(p.by_type[fow::BISHOP] & enemy);
  if (force == 0) return 0;
  const Bitboard occ = p.occupied();
  const Bitboard lines = (fow::bishop_attacks(king, occ) | fow::rook_attacks(king, occ)) & ~p.by_color[side];
  return fow::popcount(lines) * std::min(force, kExposureCap);
}

// The tuned evaluation of a position whose features are `f`.
int tuned_score(const fow::Position& p, const Features& f, const EvalWeights& w) {
  const Color me = p.side_to_move();
  const int mine = me == fow::WHITE ? 0 : 56, theirs = mine ^ 56;  // square flips to each owner's side
  std::int64_t ends[2];
  for (int end = 0; end < 2; ++end) {
    // 16-bit weights times counts of at most 64, a few dozen of them: the sum fits in 32 bits.
    std::int32_t weighted = 0;
    for (int i = 0; i < kFeatureSlots; ++i)
      weighted += std::int32_t(w.own[end][i]) * f.side[0][i] + std::int32_t(w.other[end][i]) * f.side[1][i];
    std::int64_t sum = std::int64_t(w.tempo[end]) + weighted;
    for (int type = fow::PAWN; type <= fow::KING; ++type) {
      for (Bitboard b = p.pieces(me, fow::PieceType(type)); b;) sum += w.psq[end][type][fow::pop_lsb(b) ^ mine];
      for (Bitboard b = p.pieces(~me, fow::PieceType(type)); b;) sum -= w.psq[end][type][fow::pop_lsb(b) ^ theirs];
    }
    ends[end] = sum;
  }
  const std::int64_t mixed = ends[0] * f.phase + ends[1] * (kFullPhase - f.phase);
  const std::int64_t score = mixed / (kFullPhase * kEvalWeightUnit);
  return int(std::clamp<std::int64_t>(score, -kWinBound + 1, kWinBound - 1));
}

}  // namespace

int evaluate(const fow::Position& p) {
  if (g_weights != nullptr) return evaluate_with(p, *g_weights, g_net);
  const Tables& t = tables();
  const Color side = p.side_to_move();
  const int own = side_score(p, side, t) - int(g_exposure_scale * exposure(p, side));
  const int other = side_score(p, ~side, t) - int(g_exposure_scale * exposure(p, ~side));
  return std::clamp(own - other + kTempo, -kWinBound + 1, kWinBound - 1);
}

void set_exposure_scale(double scale) { g_exposure_scale = scale >= 0.0 ? scale : 0.0; }

void set_eval_weights(const EvalWeights* weights) { g_weights = weights; }

void set_eval_net(const EvalNet* net) { g_net = net; }

void set_eval_net_margin(int centipawns) { g_net_margin = centipawns > 0 ? centipawns : 0; }

void unpack(const std::int32_t* flat, EvalWeights& out) {
  for (int end = 0; end < 2; ++end) {
    for (int sq = 0; sq < 64; ++sq) out.psq[end][0][sq] = 0;
    for (int type = fow::PAWN; type <= fow::KING; ++type)
      for (int sq = 0; sq < 64; ++sq) out.psq[end][type][sq] = *flat++;
  }
  for (std::int16_t (*block)[kFeatureSlots] : {out.own, out.other}) {
    for (int end = 0; end < 2; ++end) {
      for (int i = 0; i < kFeatureSlots; ++i)
        block[end][i] = i < kFeatureCount ? std::int16_t(std::clamp<std::int32_t>(*flat++, -32767, 32767)) : std::int16_t(0);
    }
  }
  for (int end = 0; end < 2; ++end) out.tempo[end] = *flat++;
}

int evaluate_tuned(const fow::Position& p, const EvalWeights& w) {
  Features f;
  extract(p, f);
  return tuned_score(p, f, w);
}

int evaluate_with(const fow::Position& p, const EvalWeights& w, const EvalNet* net) {
  Features f;  // extracted once, for both
  extract(p, f);
  const int tuned = tuned_score(p, f, w);
  if (net == nullptr) return tuned;
  return std::clamp(tuned + net_score(p, f, *net), -kWinBound + 1, kWinBound - 1);
}

int evaluate_within(const fow::Position& p, int alpha, int beta) {
  if (g_weights == nullptr || g_net == nullptr || g_net_margin == 0) return evaluate(p);
  Features f;
  extract(p, f);
  const int tuned = tuned_score(p, f, *g_weights);
  if (tuned - g_net_margin >= beta || tuned + g_net_margin <= alpha) return tuned;
  return std::clamp(tuned + net_score(p, f, *g_net), -kWinBound + 1, kWinBound - 1);
}

}  // namespace fowsearch
