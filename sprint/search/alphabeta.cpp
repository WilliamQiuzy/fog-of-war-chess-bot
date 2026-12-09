#include "alphabeta.hpp"

#include <chrono>
#include <cstring>

#include "attacks.hpp"
#include "eval.hpp"

namespace fowsearch {
namespace {

using fow::Move;
using fow::Position;

constexpr std::uint64_t kClockInterval = 1024;  // nodes between looks at the clock
constexpr int kMaxQuiescence = 6;               // capture plies below the horizon
constexpr int kEvasionPlies = 2;                // of which a side in check may try every move
constexpr int kHashScore = 1 << 30;  // the remembered best move goes first
constexpr int kCaptureScore = 1 << 20;
constexpr int kKillerScore = 1 << 19;
constexpr int kHistoryLimit = 1 << 18;
constexpr int kNullMinDepth = 3;   // a pass is tried from this depth on
constexpr int kNullDeepDepth = 6;  // and costs one ply more from this one
constexpr int kLateMinDepth = 3;   // late moves are reduced from this depth on
constexpr int kLateFrom = 3;       // ... after this many moves were searched
constexpr int kLateDeepDepth = 6;  // by two plies from this depth on
constexpr int kLateDeepFrom = 12;  // ... after this many moves

bool is_capture(const Position& p, Move m) {
  if (p.board[m.to] != 0) return true;
  return fow::piece_type(p.board[m.from]) == fow::PAWN && ((m.from ^ m.to) & 7);  // en passant
}

// Most valuable victim first, least valuable attacker to break ties.
int capture_score(const Position& p, Move m) {
  const int victim = p.board[m.to] != 0 ? kPieceValue[fow::piece_type(p.board[m.to])] : kPieceValue[fow::PAWN];
  return kCaptureScore + 16 * victim - kPieceValue[fow::piece_type(p.board[m.from])] + (m.promo ? 8000 : 0);
}

// Moves the best remaining move to position `from`.
void select_best(Move* moves, int* scores, int from, int count) {
  int best = from;
  for (int i = from + 1; i < count; ++i)
    if (scores[i] > scores[best]) best = i;
  std::swap(moves[from], moves[best]);
  std::swap(scores[from], scores[best]);
}

// Forced wins are scored by distance from the root; the table keeps them as
// distance from the node, so that an entry means the same on every path.
int to_table(int value, int ply) {
  return value >= kWinBound ? value + ply : value <= -kWinBound ? value - ply : value;
}
int from_table(int value, int ply) {
  return value >= kWinBound ? value - ply : value <= -kWinBound ? value + ply : value;
}

// A stored result settles a node when it is exact, or a bound on the right side of the window.
bool usable(const TableEntry& entry, int alpha, int beta, int ply) {
  const int value = from_table(entry.value, ply);
  return entry.bound == Bound::EXACT || (entry.bound == Bound::LOWER && value >= beta) ||
         (entry.bound == Bound::UPPER && value <= alpha);
}

// A value is a function of position and depth only as long as no line below
// can reach the 50-move draw; closer to it the table is left alone.
bool far_from_draw(const Position& p, int depth) {
  return p.halfmove + depth + kMaxQuiescence + 1 < fow::FIFTY_MOVE_HALFMOVES;
}

Bound bound_of(int best, int alpha_at_entry, int beta) {
  return best <= alpha_at_entry ? Bound::UPPER : best >= beta ? Bound::LOWER : Bound::EXACT;
}

// `by` attacks the king of the other side (which would be taken next unless something is done).
bool attacks_king(const Position& p, fow::Color by) {
  const int king = p.king_square(~by);
  return king != fow::NO_SQUARE && p.attacked_by(by, king);
}

// Something besides pawns and the king: without it a pass says little about the position.
bool has_pieces(const Position& p, fow::Color side) {
  return (p.by_color[side] & ~(p.by_type[fow::PAWN] | p.by_type[fow::KING])) != 0;
}

}  // namespace

double steady_seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

Searcher::Searcher(std::atomic<bool>& stop, double deadline, std::uint64_t node_limit, TranspositionTable* table,
                   Pruning pruning)
    : stop_(stop), deadline_(deadline), node_limit_(node_limit), table_(table), pruning_(pruning) {
  std::memset(history_, 0, sizeof history_);
}

// True when the search has to unwind.
bool Searcher::count_node() {
  ++nodes_;
  if (nodes_ % kClockInterval == 0 &&
      ((node_limit_ != 0 && nodes_ >= node_limit_) || steady_seconds() >= deadline_))
    stop_.store(true, std::memory_order_relaxed);
  return stop_.load(std::memory_order_relaxed);
}

int Searcher::search(const Position& p, int depth, int alpha, int beta, int ply, bool after_pass) {
  if (p.king_capturable()) return kWin - ply;
  if (p.halfmove >= fow::FIFTY_MOVE_HALFMOVES) return 0;
  if (depth <= 0 || ply >= kMaxPly - 1) return quiesce(p, alpha, beta, ply, 0);
  if (count_node()) return 0;

  const bool tabled = table_ != nullptr && far_from_draw(p, depth);
  const std::uint64_t key = tabled ? p.repetition_key() : 0;
  const int alpha_at_entry = alpha;
  Move remembered;
  if (tabled) {
    const TableEntry* entry = table_->probe(key, depth, remembered);
    if (entry != nullptr && usable(*entry, alpha, beta, ply)) return from_table(entry->value, ply);
  }

  const fow::Color mover = p.side_to_move();
  const bool reducing = pruning_.late_reduction > 0 && depth >= kLateMinDepth;
  const bool passing = pruning_.null_reduction > 0 && !after_pass && depth >= kNullMinDepth && beta < kWinBound &&
                       beta > -kWinBound && has_pieces(p, mover);
  // Only looked at where it is needed: my king is attacked, so standing still loses it.
  const bool threatened = (reducing || passing) && attacks_king(p, ~mover);
  if (passing && !threatened && evaluate_within(p, beta - 1, beta) >= beta) {
    Position passed = p;
    passed.pass();
    const int reduction = pruning_.null_reduction + (depth >= kNullDeepDepth ? 1 : 0);
    const int value = -search(passed, depth - 1 - reduction, -beta, -beta + 1, ply + 1, true);
    if (stopped()) return 0;
    if (value >= beta) return value >= kWinBound ? beta : value;  // a win found by passing is not a win
  }

  Move moves[fow::MAX_MOVES];
  int scores[fow::MAX_MOVES];
  const int count = p.gen_moves(moves);
  if (count == 0) return -(kWin - ply);
  const int side = p.turn;
  for (int i = 0; i < count; ++i) {
    const Move m = moves[i];
    if (m == remembered) {
      scores[i] = kHashScore;
    } else if (is_capture(p, m)) {
      scores[i] = capture_score(p, m);
    } else if (m == killers_[ply][0] || m == killers_[ply][1]) {
      scores[i] = kKillerScore + (m.promo == fow::QUEEN ? 1 : 0);
    } else {
      scores[i] = history_[side][m.from][m.to] + (m.promo == fow::QUEEN ? kKillerScore : 0);
    }
  }

  int best = -kInfinity;
  int searched = 0;
  Move best_move;
  for (int i = 0; i < count; ++i) {
    select_best(moves, scores, i, count);
    const Move m = moves[i];
    if (m.promo == fow::ROOK || m.promo == fow::BISHOP) continue;  // never better than a queen here
    Position child = p;
    child.make(m);
    int value;
    if (pruning_.late_reduction == 0 || searched == 0) {
      value = -search(child, depth - 1, -beta, -alpha, ply + 1);
    } else {
      // Quiet, late in the ordering, and neither side's king under attack: probably not the move.
      int reduction = 0;
      if (reducing && searched >= kLateFrom && scores[i] < kKillerScore && !threatened && !attacks_king(child, mover))
        reduction = depth >= kLateDeepDepth && searched >= kLateDeepFrom ? 2 : 1;
      value = -search(child, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1);
      if (!stopped() && value > alpha && (reduction > 0 || value < beta))
        value = -search(child, depth - 1, -beta, -alpha, ply + 1);
    }
    ++searched;
    if (stopped()) return 0;
    if (value <= best) continue;
    best = value;
    best_move = m;
    if (value <= alpha) continue;
    alpha = value;
    if (value < beta) continue;
    if (!is_capture(p, m)) {
      if (!(m == killers_[ply][0])) {
        killers_[ply][1] = killers_[ply][0];
        killers_[ply][0] = m;
      }
      std::int32_t& slot = history_[side][m.from][m.to];
      if (slot < kHistoryLimit) slot += depth * depth;
    }
    break;
  }
  if (tabled) table_->store(key, depth, to_table(best, ply), bound_of(best, alpha_at_entry, beta), best_move);
  return best;
}

int Searcher::quiesce(const Position& p, int alpha, int beta, int ply, int qdepth) {
  if (p.king_capturable()) return kWin - ply;
  if (p.halfmove >= fow::FIFTY_MOVE_HALFMOVES) return 0;
  if (count_node()) return 0;

  const fow::Color side = p.side_to_move();
  const int king = p.king_square(side);
  const bool evade = qdepth < kEvasionPlies && king != fow::NO_SQUARE && p.attacked_by(~side, king);
  Move moves[fow::MAX_MOVES];
  int scores[fow::MAX_MOVES];
  int count;
  int best;
  if (evade) {  // standing pat would lose the king: every move is a candidate
    count = p.gen_moves(moves);
    if (count == 0) return -(kWin - ply);
    best = -kInfinity;
    for (int i = 0; i < count; ++i) scores[i] = is_capture(p, moves[i]) ? capture_score(p, moves[i]) : 0;
  } else {
    best = evaluate_within(p, alpha, beta);
    if (best >= beta || qdepth >= kMaxQuiescence || ply >= kMaxPly - 1) return best;
    if (best > alpha) alpha = best;
    count = gen_captures(p, moves);
    for (int i = 0; i < count; ++i) scores[i] = capture_score(p, moves[i]);
  }

  for (int i = 0; i < count; ++i) {
    select_best(moves, scores, i, count);
    const Move m = moves[i];
    if (m.promo == fow::ROOK || m.promo == fow::BISHOP) continue;
    Position child = p;
    child.make(m);
    const int value = -quiesce(child, -beta, -alpha, ply + 1, qdepth + 1);
    if (stopped()) return 0;
    if (value <= best) continue;
    best = value;
    if (value <= alpha) continue;
    alpha = value;
    if (value >= beta) break;
  }
  return best;
}

}  // namespace fowsearch
