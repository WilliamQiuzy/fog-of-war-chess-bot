// Last rung of the belief's recovery ladder: positions built from the current
// observation alone.
//
// Everything I can see is copied as seen.  The enemy pieces I cannot see are
// placed on fogged squares, starting from where an earlier particle had them
// when one is available (so that material and development survive) and from the
// enemy's remaining material otherwise.  The fog is not free: a pawn of mine
// that cannot advance has an enemy piece in front of it, and a fogged square my
// pawn could capture on is empty.  A candidate is accepted only if it would
// show me exactly the observation and the referee would not have ended the
// game there.
#ifndef FOW_SEARCH_RECOVER_HPP
#define FOW_SEARCH_RECOVER_HPP

#include <vector>

#include "belief.hpp"

namespace fowsearch {

struct RebuildRequest {
  const View* view = nullptr;
  fow::Color me = fow::WHITE;
  fow::Color turn = fow::WHITE;                   // side to move in the positions to build
  const std::vector<Particle>* parents = nullptr; // particles before the unexplained ply; may be null or empty
  bool mover_is_me = false;                       // who played that ply
  const fow::Move* my_move = nullptr;             // my move, if I played it and it is known
  const MovePrior* prior = nullptr;
  double prior_floor = 0.0;
  std::uint8_t my_castling = 0;                   // my castling rights before that ply
  const int* enemy_pool = nullptr;                // [7], upper bound on enemy material by piece type
  int target = 0;                                 // distinct positions wanted
  int ply = 0;
};

struct RebuildResult {
  std::vector<Particle> particles;  // never empty, equal weights
  bool consistent = true;           // false: nothing passed the acceptance test, one best effort returned
};

RebuildResult rebuild_from_observation(const RebuildRequest& request, Rng& rng);

}  // namespace fowsearch

#endif  // FOW_SEARCH_RECOVER_HPP
