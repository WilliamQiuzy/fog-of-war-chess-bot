// Depth-limited alpha-beta inside one particle, where everything is known.
//
// Rules as the referee applies them at the start of a ply: the side to move
// wins if it attacks the enemy king, draws after 100 half-moves without a
// capture or pawn move, and loses if it has no move.  There is no check: a
// move that leaves the own king attacked is simply a losing move.
//
// Leaves are resolved by a capture search; a side whose king is attacked there
// may try every move for a couple of plies instead of standing pat.
//
// One Searcher belongs to one thread.  Unless told to (Pruning), it never prunes
// on anything but the alpha-beta window, and its transposition table (optional)
// is consulted only for results of the very same depth, so with a full window
// the value it returns does not depend on move ordering, on other threads, or on
// what it searched before.  Those only change how many nodes it takes.
#ifndef FOW_SEARCH_ALPHABETA_HPP
#define FOW_SEARCH_ALPHABETA_HPP

#include <atomic>
#include <cstdint>

#include "../engine/fow.hpp"
#include "tt.hpp"

namespace fowsearch {

// What the search may skip to get deeper.  All zero: nothing, and the value returned is the
// exact minimax value of the depth-limited tree.
struct Pruning {
  // Plies taken off the search that follows a pass (0: no pass is tried; one more from
  // depth 6 on).  Where the side to move stands at or above beta and its king is not
  // attacked, the opponent gets two moves in a row; if even that leaves the value at or
  // above beta, the node is cut.
  int null_reduction = 0;
  // 1: every move after the first is searched with a null window first, quiet moves late in
  // the ordering also one ply short (two when both depth and ordering are far along); a move
  // that beats alpha that way is searched again in full.
  int late_reduction = 0;
};

class Searcher {
 public:
  // `stop` is shared: any searcher that runs past `deadline` (steady-clock
  // seconds) or past `node_limit` nodes (0 = none) raises it and all unwind.
  // `table` (may be null) must not be used by another thread meanwhile.
  Searcher(std::atomic<bool>& stop, double deadline, std::uint64_t node_limit, TranspositionTable* table = nullptr,
           Pruning pruning = {});

  // Value in centipawns for the side to move, exact inside (alpha, beta).
  // `ply` is the distance from the root (wins found sooner score higher).
  // Meaningless once stopped() is true.  `after_pass`: the move before this node was a pass.
  int search(const fow::Position& p, int depth, int alpha, int beta, int ply, bool after_pass = false);

  bool stopped() const { return stop_.load(std::memory_order_relaxed); }
  std::uint64_t nodes() const { return nodes_; }

 private:
  static constexpr int kMaxPly = 64;

  int quiesce(const fow::Position& p, int alpha, int beta, int ply, int qdepth);
  bool count_node();

  std::atomic<bool>& stop_;
  double deadline_;
  std::uint64_t node_limit_;
  std::uint64_t nodes_ = 0;
  TranspositionTable* table_;
  Pruning pruning_;
  fow::Move killers_[kMaxPly][2];
  std::int32_t history_[2][64][64];
};

double steady_seconds();

}  // namespace fowsearch

#endif  // FOW_SEARCH_ALPHABETA_HPP
