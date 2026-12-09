#include "material.hpp"

#include <algorithm>
#include <cstddef>

#include "attacks.hpp"
#include "eval.hpp"

namespace fowsearch {
namespace {

using fow::Move;
using fow::Position;

constexpr int kCapturePlies = 8;  // a longer exchange than this is cut off as it stands

// What `m`, one of gen_captures(p), wins at once; -1 for the capture of a king.
int won_by(const Position& p, Move m) {
  const std::uint8_t victim = p.board[m.to];
  if (victim != 0 && fow::piece_type(victim) == fow::KING) return -1;
  const bool pawn = fow::piece_type(p.board[m.from]) == fow::PAWN;
  int won = victim != 0 ? kPieceValue[fow::piece_type(victim)] : 0;
  if (victim == 0 && pawn && ((m.from ^ m.to) & 7)) won = kPieceValue[fow::PAWN];  // en passant
  if (m.promo != 0) won += kPieceValue[m.promo] - kPieceValue[fow::PAWN];
  return won;
}

// Fail-soft alpha-beta over captures; the side to move may always stop (0).
int gain(const Position& p, int alpha, int beta, int plies) {
  int best = 0;
  if (best >= beta || plies == 0) return best;
  alpha = std::max(alpha, best);
  Move moves[fow::MAX_MOVES];
  int won[fow::MAX_MOVES];
  const int count = gen_captures(p, moves);
  for (int i = 0; i < count; ++i) won[i] = won_by(p, moves[i]);
  for (int i = 0; i < count; ++i) {
    int pick = i;  // the largest immediate gain first
    for (int j = i + 1; j < count; ++j)
      if (won[j] > won[pick]) pick = j;
    std::swap(moves[i], moves[pick]);
    std::swap(won[i], won[pick]);
    if (won[i] <= alpha) break;  // a king capture (-1), or too little to matter whatever follows
    Position child = p;
    child.make(moves[i]);
    const int value = won[i] - gain(child, won[i] - beta, won[i] - alpha, plies - 1);
    if (value <= best) continue;
    best = value;
    if (value <= alpha) continue;
    alpha = value;
    if (alpha >= beta) break;
  }
  return best;
}

}  // namespace

int capture_gain(const Position& p) { return std::min(gain(p, 0, kMaxCaptureGain, kCapturePlies), kMaxCaptureGain); }

int game_move_losses(const char* ucis, std::uint8_t* from, std::uint8_t* to, std::uint8_t* promo, std::int16_t* loss,
                     std::int32_t* counts, int move_capacity, int capacity) {
  Position p = Position::startpos();
  int rows = 0, written = 0;
  for (const char* cursor = ucis;;) {
    while (*cursor == ' ') ++cursor;
    if (*cursor == '\0') return rows;
    const char* end = cursor;
    while (*end != '\0' && *end != ' ') ++end;
    Move played;
    if (!Move::parse(cursor, std::size_t(end - cursor), played) || !p.is_pseudo_legal(played)) return -1;
    Move moves[fow::MAX_MOVES];
    const int count = p.gen_moves(moves);
    if (rows >= capacity || written + count > move_capacity) return -2;
    for (int i = 0; i < count; ++i) {
      Position after = p;
      after.make(moves[i]);
      from[written] = moves[i].from;
      to[written] = moves[i].to;
      promo[written] = moves[i].promo;
      loss[written] = std::int16_t(capture_gain(after));
      ++written;
    }
    counts[rows++] = count;
    p.make(played);
    cursor = end;
  }
}

}  // namespace fowsearch
