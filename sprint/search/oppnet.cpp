#include "oppnet.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace fowsearch {

using fow::Color;
using fow::Move;
using fow::Position;

int opp_tokens(const Position& p, std::int16_t* out, bool relations) {
  const Color mover = p.side_to_move(), other = ~mover;
  const int flip = mover == fow::WHITE ? 0 : 56;
  const fow::Bitboard mover_sees = p.visible_mask(mover), other_sees = p.visible_mask(other);
  const int spacing = relations ? kOppRelationCodes : kOppCodes;
  int count = 0;
  for (fow::Bitboard pieces = p.occupied(); pieces && count < kOppMaxTokens - 4;) {
    const int sq = fow::pop_lsb(pieces);
    const std::uint8_t piece = p.board[sq];
    const int type = fow::piece_type(piece) - 1;
    const Color owner = fow::piece_color(piece);
    const bool mine = owner == mover;
    const bool seen = ((mine ? other_sees : mover_sees) >> sq) & 1;
    int code = mine ? type + (seen ? 6 : 0) : 12 + type + (seen ? 0 : 6);
    if (relations) code += (p.attacked_by(~owner, sq) ? kOppCodes : 0) + (p.attacked_by(owner, sq) ? 2 * kOppCodes : 0);
    out[count++] = std::int16_t((sq ^ flip) * spacing + code);
  }
  const std::uint8_t rights = p.castling;
  const bool white = mover == fow::WHITE;
  const bool held[4] = {(rights & (white ? fow::WHITE_OO : fow::BLACK_OO)) != 0,
                        (rights & (white ? fow::WHITE_OOO : fow::BLACK_OOO)) != 0,
                        (rights & (white ? fow::BLACK_OO : fow::WHITE_OO)) != 0,
                        (rights & (white ? fow::BLACK_OOO : fow::WHITE_OOO)) != 0};
  for (int i = 0; i < 4; ++i)
    if (held[i]) out[count++] = std::int16_t(64 * spacing + i);
  return count;
}

int game_tokens(const char* ucis, const MovePrior* hand_prior, std::int16_t* tokens, std::int16_t* history,
                std::uint16_t* legal, std::uint8_t* flags, float* hand, std::int16_t* counts, std::int16_t* played,
                std::uint8_t* quiet, int capacity, bool relations, std::int16_t* memory) {
  Position p = Position::startpos();
  // By colour: the squares on which that colour has seen a piece of the other since it last moved, or lost a
  // piece to it (what it remembers, whether or not it sees the square now).
  fow::Bitboard known[2] = {0, 0};
  Move earlier[2];  // [0]: the move just played (by the side not to move now), [1]: the one before it
  int made = 0;
  int rows = 0;
  for (const char* cursor = ucis;;) {
    while (*cursor == ' ') ++cursor;
    if (*cursor == '\0' || rows == capacity) return rows;
    const char* end = cursor;
    while (*end != '\0' && *end != ' ') ++end;
    Move move;
    if (!Move::parse(cursor, std::size_t(end - cursor), move) || !p.is_pseudo_legal(move)) return -1;

    const Color mover = p.side_to_move(), other = ~mover;
    const int flip = mover == fow::WHITE ? 0 : 56;
    std::int16_t* row_tokens = tokens + std::size_t(kOppMaxTokens) * rows;
    std::fill(row_tokens, row_tokens + kOppMaxTokens, std::int16_t(-1));
    opp_tokens(p, row_tokens, relations);
    std::int16_t* row_history = history + std::size_t(4) * rows;
    row_history[0] = made >= 2 ? std::int16_t(earlier[1].from ^ flip) : std::int16_t(-1);
    row_history[1] = made >= 2 ? std::int16_t(earlier[1].to ^ flip) : std::int16_t(-1);
    row_history[2] = made >= 1 ? std::int16_t(earlier[0].from ^ flip) : std::int16_t(-1);
    row_history[3] = made >= 1 ? std::int16_t(earlier[0].to ^ flip) : std::int16_t(-1);

    std::uint16_t* row_legal = legal + std::size_t(kOppMaxLegal) * rows;
    std::uint8_t* row_flags = flags + std::size_t(kOppMaxLegal) * rows;
    float* row_hand = hand != nullptr ? hand + std::size_t(kOppMaxLegal) * rows : nullptr;
    std::fill(row_legal, row_legal + kOppMaxLegal, std::uint16_t(0xFFFF));
    std::fill(row_flags, row_flags + kOppMaxLegal, std::uint8_t(0));
    if (row_hand != nullptr) std::fill(row_hand, row_hand + kOppMaxLegal, 0.0f);

    // What the mover remembers from earlier turns, and the pieces it could newly attack: those it does not
    // attack now, split by whether it remembers them.
    const fow::Bitboard remembered = known[mover] & p.by_color[other];
    if (memory != nullptr) {
      std::int16_t* row_memory = memory + std::size_t(kOppMaxMemory) * rows;
      std::fill(row_memory, row_memory + kOppMaxMemory, std::int16_t(-1));
      int kept = 0;
      for (fow::Bitboard left = remembered; left && kept < kOppMaxMemory;) {
        const int sq = fow::pop_lsb(left);
        row_memory[kept++] = std::int16_t((sq ^ flip) * 6 + fow::piece_type(p.board[sq]) - 1);
      }
    }
    int targets[16];
    bool target_known[16];
    int target_count = 0;
    for (fow::Bitboard left = p.by_color[other] & ~(p.by_type[fow::PAWN] | p.by_type[fow::KING]); left;) {
      const int sq = fow::pop_lsb(left);
      if (target_count == 16 || p.attacked_by(mover, sq)) continue;
      targets[target_count] = sq;
      target_known[target_count++] = (remembered >> sq) & 1;
    }

    Move moves[fow::MAX_MOVES];
    const int count = p.gen_moves(moves);
    float weight[fow::MAX_MOVES];
    if (hand_prior != nullptr) hand_prior->weights(p, moves, count, weight);
    char before[65], seen[65], after_played[65];
    p.observation(other, before);
    {
      Position next = p;
      next.make(move);
      next.observation(other, after_played);
    }
    const int other_king = p.king_square(other);
    int classes = 0;
    bool fits = true;
    int index_played = -1;
    for (int i = 0; i < count && fits; ++i) {
      const int cls = opp_class(mover, moves[i]);
      int slot = -1;
      for (int j = 0; j < classes; ++j)
        if (row_legal[j] == cls) slot = j;
      if (slot < 0) {
        if (classes == kOppMaxLegal) {
          fits = false;
          break;
        }
        slot = classes++;
        row_legal[slot] = std::uint16_t(cls);
        Position next = p;
        next.make(moves[i]);
        next.observation(other, seen);
        std::uint8_t flag = std::memcmp(seen, after_played, 64) == 0 ? 1 : 0;
        if (p.board[moves[i].to] != 0 || (fow::piece_type(p.board[moves[i].from]) == fow::PAWN &&
                                          ((moves[i].from ^ moves[i].to) & 7) != 0))
          flag |= 2;
        if (other_king != fow::NO_SQUARE && moves[i].to != other_king && next.king_square(other) != fow::NO_SQUARE &&
            next.attacked_by(mover, other_king))
          flag |= 4;
        for (int t = 0; t < target_count; ++t)
          if (targets[t] != moves[i].to && next.attacked_by(mover, targets[t])) flag |= target_known[t] ? 8 : 16;
        row_flags[slot] = flag;
      }
      if (row_hand != nullptr) row_hand[slot] += weight[i];
      if (moves[i].from == move.from && moves[i].to == move.to) index_played = slot;
    }
    counts[rows] = std::int16_t(fits ? classes : 0);
    played[rows] = std::int16_t(fits ? index_played : -1);
    quiet[rows] = std::memcmp(before, after_played, 64) == 0 ? 1 : 0;
    ++rows;

    // Both sides have now looked at this position; then the move: the piece that moved is no longer known
    // where it stood, and is known where it lands only if it took something there (the loser saw its piece go).
    known[mover] |= p.visible_mask(mover) & p.by_color[other];
    known[other] |= p.visible_mask(other) & p.by_color[mover];
    const bool takes = p.board[move.to] != 0 ||
                       (fow::piece_type(p.board[move.from]) == fow::PAWN && ((move.from ^ move.to) & 7) != 0);
    p.make(move);
    known[other] &= ~(fow::Bitboard(1) << move.from);
    if (takes) known[other] |= fow::Bitboard(1) << move.to;
    else known[other] &= ~(fow::Bitboard(1) << move.to);
    known[mover] &= p.by_color[other];
    known[other] &= p.by_color[mover];
    earlier[1] = earlier[0];
    earlier[0] = move;
    ++made;
    cursor = end;
  }
}

std::size_t OppNet::flat_size(int first, int second, bool relations) {
  return std::size_t(relations ? kOppRelationTokens : kOppTokens) * first + first + std::size_t(second) * first +
         second + std::size_t(kOppClasses) * second + kOppClasses;
}

bool OppNet::load(const float* flat, std::size_t count, int first_width, int second_width) {
  if (flat == nullptr || first_width <= 0 || second_width <= 0 || first_width > kOppMaxWidth ||
      second_width > kOppMaxWidth)
    return false;
  if (count == flat_size(first_width, second_width, true)) {
    relations = true;
  } else if (count == flat_size(first_width, second_width, false)) {
    relations = false;
  } else {
    return false;
  }
  first = first_width;
  second = second_width;
  const float* cursor = flat;
  const auto take = [&cursor](std::vector<float>& into, std::size_t n) {
    into.assign(cursor, cursor + n);
    cursor += n;
  };
  take(embed, std::size_t(relations ? kOppRelationTokens : kOppTokens) * first);
  take(bias1, std::size_t(first));
  dense.resize(std::size_t(first) * second);
  for (int j = 0; j < second; ++j)
    for (int k = 0; k < first; ++k) dense[std::size_t(k) * second + j] = cursor[std::size_t(j) * first + k];
  cursor += std::size_t(second) * first;
  take(bias2, std::size_t(second));
  take(out, std::size_t(kOppClasses) * second);
  take(bias_out, std::size_t(kOppClasses));
  return true;
}

// The loops below are written so that the compiler vectorises them without leave to reorder floating-point
// sums: the two hidden layers are built by adding whole rows (each element its own sum), and the scores,
// which are sums over one row each, keep four running totals.
void OppNet::scores(const Position& p, const int* classes, int count, float* out_scores, const float* context) const {
  std::int16_t tokens[kOppMaxTokens];
  const int held = opp_tokens(p, tokens, relations);
  float hidden1[kOppMaxWidth], hidden2[kOppMaxWidth];
  std::memcpy(hidden1, bias1.data(), sizeof(float) * std::size_t(first));
  if (context != nullptr)
    for (int k = 0; k < first; ++k) hidden1[k] += context[k];
  for (int t = 0; t < held; ++t) {
    const float* row = embed.data() + std::size_t(tokens[t]) * first;
    for (int k = 0; k < first; ++k) hidden1[k] += row[k];
  }
  std::memcpy(hidden2, bias2.data(), sizeof(float) * std::size_t(second));
  for (int k = 0; k < first; ++k) {
    const float value = hidden1[k];
    if (!(value > 0.0f)) continue;  // ReLU: about half the units are silent
    const float* row = dense.data() + std::size_t(k) * second;
    for (int j = 0; j < second; ++j) hidden2[j] += value * row[j];
  }
  for (int j = 0; j < second; ++j) hidden2[j] = hidden2[j] > 0.0f ? hidden2[j] : 0.0f;
  const int blocks = second / 4 * 4;
  for (int i = 0; i < count; ++i) {
    const float* row = out.data() + std::size_t(classes[i]) * second;
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = 0; j < blocks; j += 4) {
      sum[0] += row[j] * hidden2[j];
      sum[1] += row[j + 1] * hidden2[j + 1];
      sum[2] += row[j + 2] * hidden2[j + 2];
      sum[3] += row[j + 3] * hidden2[j + 3];
    }
    float total = bias_out[std::size_t(classes[i])] + ((sum[0] + sum[1]) + (sum[2] + sum[3]));
    for (int j = blocks; j < second; ++j) total += row[j] * hidden2[j];
    out_scores[i] = total;
  }
}

void OppNet::scores_under_each(const Position& p, const int* classes, int count, const float* contexts, int n,
                               float* out_scores) const {
  std::int16_t tokens[kOppMaxTokens];
  const int held = opp_tokens(p, tokens, relations);
  float base[kOppMaxWidth], hidden1[kOppMaxWidth], hidden2[kOppMaxWidth];
  std::memcpy(base, bias1.data(), sizeof(float) * std::size_t(first));
  for (int t = 0; t < held; ++t) {
    const float* row = embed.data() + std::size_t(tokens[t]) * first;
    for (int k = 0; k < first; ++k) base[k] += row[k];
  }
  const int blocks = second / 4 * 4;
  for (int c = 0; c < n; ++c) {
    const float* context = contexts + std::size_t(c) * first;
    for (int k = 0; k < first; ++k) hidden1[k] = base[k] + context[k];
    std::memcpy(hidden2, bias2.data(), sizeof(float) * std::size_t(second));
    for (int k = 0; k < first; ++k) {
      const float value = hidden1[k];
      if (!(value > 0.0f)) continue;
      const float* row = dense.data() + std::size_t(k) * second;
      for (int j = 0; j < second; ++j) hidden2[j] += value * row[j];
    }
    for (int j = 0; j < second; ++j) hidden2[j] = hidden2[j] > 0.0f ? hidden2[j] : 0.0f;
    float* to = out_scores + std::size_t(c) * count;
    for (int i = 0; i < count; ++i) {
      const float* row = out.data() + std::size_t(classes[i]) * second;
      float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int j = 0; j < blocks; j += 4) {
        sum[0] += row[j] * hidden2[j];
        sum[1] += row[j + 1] * hidden2[j + 1];
        sum[2] += row[j + 2] * hidden2[j + 2];
        sum[3] += row[j + 3] * hidden2[j + 3];
      }
      float total = bias_out[std::size_t(classes[i])] + ((sum[0] + sum[1]) + (sum[2] + sum[3]));
      for (int j = blocks; j < second; ++j) total += row[j] * hidden2[j];
      to[i] = total;
    }
  }
}

void NetPrior::weights_under_each(const Position& pos, const Move* moves, int count, float* out) const {
  const int n = hypotheses();
  if (count <= 0 || n <= 0) return;
  int classes[fow::MAX_MOVES];
  const Color mover = pos.side_to_move();
  for (int i = 0; i < count; ++i) classes[i] = opp_class(mover, moves[i]);
  std::vector<float> scores(std::size_t(n) * count);
  net_->scores_under_each(pos, classes, count, teams_->data(), n, scores.data());
  for (int c = 0; c < n; ++c) finish(moves, count, scores.data() + std::size_t(c) * count, out + std::size_t(c) * count);
}

void NetPrior::finish(const Move* moves, int count, float* scores, float* out) const {
  float top = scores[0];
  for (int i = 1; i < count; ++i) top = std::max(top, scores[i]);
  for (int i = 0; i < count; ++i) {
    float weight = std::exp(sharpness_ * (scores[i] - top));
    if (moves[i].promo != 0 && moves[i].promo != fow::QUEEN) weight *= under_promotion_;
    out[i] = weight;
  }
}

void NetPrior::weights(const Position& pos, const Move* moves, int count, float* out) const {
  if (count <= 0) return;
  int classes[fow::MAX_MOVES];
  float scores[fow::MAX_MOVES];
  const Color mover = pos.side_to_move();
  for (int i = 0; i < count; ++i) classes[i] = opp_class(mover, moves[i]);
  net_->scores(pos, classes, count, scores, int(context_.size()) == net_->first ? context_.data() : nullptr);
  finish(moves, count, scores, out);
}

void NetPrior::weights_closely(const Position& pos, const Move* moves, int count, float* out) const {
  if (former_ == nullptr) {
    weights(pos, moves, count, out);
    return;
  }
  if (count <= 0) return;
  float scores[fow::MAX_MOVES];
  former_->scores(pos, moves, count, scores);
  finish(moves, count, scores, out);
}

// ---------------------------------------------------------------------------------------------- OppFormer

namespace {

constexpr int kFormerMaxWidth = 256;   // of a token's vector, and of the feed-forward layer in between
constexpr float kNormEpsilon = 1e-5f;  // torch.nn.LayerNorm's

// y (rows x out) = x (rows x in) through a layer stored input-major, plus the bias.  Written as sums of whole
// rows so that the compiler vectorises it; `skip_zeros` after a ReLU.
void through(const float* x, int rows, int in, const std::vector<float>& weight, const std::vector<float>& bias, int out,
             float* y, bool skip_zeros) {
  for (int r = 0; r < rows; ++r) {
    float* to = y + std::size_t(r) * out;
    std::memcpy(to, bias.data(), sizeof(float) * std::size_t(out));
    const float* from = x + std::size_t(r) * in;
    for (int i = 0; i < in; ++i) {
      const float value = from[i];
      if (skip_zeros && value == 0.0f) continue;
      const float* column = weight.data() + std::size_t(i) * out;
      for (int j = 0; j < out; ++j) to[j] += value * column[j];
    }
  }
}

void layer_norm(const float* x, int rows, int width, const std::vector<float>& weight, const std::vector<float>& bias, float* y) {
  for (int r = 0; r < rows; ++r) {
    const float* from = x + std::size_t(r) * width;
    float* to = y + std::size_t(r) * width;
    float mean = 0.0f;
    for (int j = 0; j < width; ++j) mean += from[j];
    mean /= float(width);
    float spread = 0.0f;
    for (int j = 0; j < width; ++j) spread += (from[j] - mean) * (from[j] - mean);
    const float scale = 1.0f / std::sqrt(spread / float(width) + kNormEpsilon);
    for (int j = 0; j < width; ++j) to[j] = (from[j] - mean) * scale * weight[std::size_t(j)] + bias[std::size_t(j)];
  }
}

float dot(const float* a, const float* b, int n) {
  float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int blocks = n / 4 * 4;
  for (int j = 0; j < blocks; j += 4) {
    sum[0] += a[j] * b[j];
    sum[1] += a[j + 1] * b[j + 1];
    sum[2] += a[j + 2] * b[j + 2];
    sum[3] += a[j + 3] * b[j + 3];
  }
  float total = (sum[0] + sum[1]) + (sum[2] + sum[3]);
  for (int j = blocks; j < n; ++j) total += a[j] * b[j];
  return total;
}

// Takes rows x in stored row per output (as trained) into the input-major layout `through` wants.
void take_layer(const float*& cursor, int out, int in, std::vector<float>& weight) {
  weight.resize(std::size_t(in) * out);
  for (int j = 0; j < out; ++j)
    for (int i = 0; i < in; ++i) weight[std::size_t(i) * out + j] = cursor[std::size_t(j) * in + i];
  cursor += std::size_t(out) * in;
}

void take(const float*& cursor, std::size_t n, std::vector<float>& into) {
  into.assign(cursor, cursor + n);
  cursor += n;
}

}  // namespace

std::size_t OppFormer::flat_size(int width, int layers, int inner, int key_width) {
  const std::size_t w = std::size_t(width), block = 4 * w + 4 * (w * w + w) + (std::size_t(inner) * w + inner) + (w * inner + w);
  return std::size_t(kOppTokens) * w + std::size_t(layers) * block + 2 * w + 2 * (std::size_t(key_width) * w + key_width) +
         std::size_t(64) * key_width;
}

bool OppFormer::load(const float* flat, std::size_t count, int width_, int layers, int heads_, int inner_, int key_width_) {
  if (flat == nullptr || width_ <= 0 || layers <= 0 || heads_ <= 0 || inner_ <= 0 || key_width_ <= 0 ||
      width_ > kFormerMaxWidth || inner_ > 4 * kFormerMaxWidth || key_width_ > kFormerMaxWidth || width_ % heads_ != 0 ||
      count != flat_size(width_, layers, inner_, key_width_))
    return false;
  width = width_;
  heads = heads_;
  inner = inner_;
  key_width = key_width_;
  const float* cursor = flat;
  const std::size_t w = std::size_t(width);
  take(cursor, std::size_t(kOppTokens) * w, embed);
  blocks.assign(std::size_t(layers), Block());
  for (Block& block : blocks) {
    take(cursor, w, block.norm1_w);
    take(cursor, w, block.norm1_b);
    take_layer(cursor, width, width, block.query);
    take_layer(cursor, width, width, block.key);
    take_layer(cursor, width, width, block.value);
    take(cursor, w, block.query_b);
    take(cursor, w, block.key_b);
    take(cursor, w, block.value_b);
    take_layer(cursor, width, width, block.mix);
    take(cursor, w, block.mix_b);
    take(cursor, w, block.norm2_w);
    take(cursor, w, block.norm2_b);
    take_layer(cursor, inner, width, block.up);
    take(cursor, std::size_t(inner), block.up_b);
    take_layer(cursor, width, inner, block.down);
    take(cursor, w, block.down_b);
  }
  take(cursor, w, norm_w);
  take(cursor, w, norm_b);
  take_layer(cursor, key_width, width, origin);
  take(cursor, std::size_t(key_width), origin_b);
  take_layer(cursor, key_width, width, onto);
  take(cursor, std::size_t(key_width), onto_b);
  take(cursor, std::size_t(64) * key_width, square);
  return true;
}

void OppFormer::scores(const Position& p, const Move* moves, int count, float* out_scores) const {
  std::int16_t tokens[kOppMaxTokens];
  const int rows = opp_tokens(p, tokens);
  const std::size_t w = std::size_t(width);
  // Working space on the stack: at most 36 tokens of at most kFormerMaxWidth (or four times that in between).
  std::vector<float> space(std::size_t(rows) * (w * 6 + std::size_t(inner)) + std::size_t(rows) * rows);
  float* x = space.data();
  float* normed = x + rows * w;
  float* query = normed + rows * w;
  float* key = query + rows * w;
  float* value = key + rows * w;
  float* mixed = value + rows * w;
  float* wide = mixed + rows * w;
  float* attention = wide + std::size_t(rows) * inner;
  for (int r = 0; r < rows; ++r) std::memcpy(x + r * w, embed.data() + std::size_t(tokens[r]) * w, sizeof(float) * w);
  const int head_width = width / heads;
  const float sharpen = 1.0f / std::sqrt(float(head_width));
  for (const Block& block : blocks) {
    layer_norm(x, rows, width, block.norm1_w, block.norm1_b, normed);
    through(normed, rows, width, block.query, block.query_b, width, query, false);
    through(normed, rows, width, block.key, block.key_b, width, key, false);
    through(normed, rows, width, block.value, block.value_b, width, value, false);
    std::fill(mixed, mixed + rows * w, 0.0f);
    for (int h = 0; h < heads; ++h) {
      const int offset = h * head_width;
      for (int r = 0; r < rows; ++r) {
        float* row = attention + std::size_t(r) * rows;
        float top = -1e30f;
        for (int c = 0; c < rows; ++c) {
          row[c] = sharpen * dot(query + r * w + offset, key + c * w + offset, head_width);
          top = std::max(top, row[c]);
        }
        float total = 0.0f;
        for (int c = 0; c < rows; ++c) {
          row[c] = std::exp(row[c] - top);
          total += row[c];
        }
        float* to = mixed + r * w + offset;
        for (int c = 0; c < rows; ++c) {
          const float share = row[c] / total;
          const float* from = value + c * w + offset;
          for (int j = 0; j < head_width; ++j) to[j] += share * from[j];
        }
      }
    }
    through(mixed, rows, width, block.mix, block.mix_b, width, normed, false);
    for (std::size_t i = 0; i < rows * w; ++i) x[i] += normed[i];
    layer_norm(x, rows, width, block.norm2_w, block.norm2_b, normed);
    through(normed, rows, width, block.up, block.up_b, inner, wide, false);
    for (std::size_t i = 0; i < std::size_t(rows) * inner; ++i) wide[i] = wide[i] > 0.0f ? wide[i] : 0.0f;
    through(wide, rows, inner, block.down, block.down_b, width, normed, true);
    for (std::size_t i = 0; i < rows * w; ++i) x[i] += normed[i];
  }
  layer_norm(x, rows, width, norm_w, norm_b, normed);
  // Heads: the moving piece's vector against the target square's (the square itself plus what stands on it).
  const std::size_t k = std::size_t(key_width);
  std::vector<float> heads_space(std::size_t(rows) * k * 2);
  float* from_vector = heads_space.data();
  float* onto_vector = from_vector + rows * k;
  through(normed, rows, width, origin, origin_b, key_width, from_vector, false);
  through(normed, rows, width, onto, onto_b, key_width, onto_vector, false);
  int row_of[64];
  std::fill(row_of, row_of + 64, -1);
  for (int r = 0; r < rows; ++r)
    if (tokens[r] < kOppPieceTokens) row_of[tokens[r] / kOppCodes] = r;
  const int flip = p.side_to_move() == fow::WHITE ? 0 : 56;
  const float scale = 1.0f / std::sqrt(float(key_width));
  float target[kFormerMaxWidth];
  for (int i = 0; i < count; ++i) {
    const int from = moves[i].from ^ flip, to = moves[i].to ^ flip;
    const int mover_row = row_of[from];
    if (mover_row < 0) {  // cannot happen for a move of the position
      out_scores[i] = -30.0f;
      continue;
    }
    const float* base = square.data() + std::size_t(to) * k;
    if (row_of[to] >= 0) {
      const float* extra = onto_vector + std::size_t(row_of[to]) * k;
      for (std::size_t j = 0; j < k; ++j) target[j] = base[j] + extra[j];
    } else {
      std::memcpy(target, base, sizeof(float) * k);
    }
    out_scores[i] = scale * dot(from_vector + std::size_t(mover_row) * k, target, key_width);
  }
}

}  // namespace fowsearch
