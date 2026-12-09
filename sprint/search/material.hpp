// What a move leaves for the other side to take.  In the fog most pieces are
// lost to an attacker their owner did not see; the network learns how likely
// that is from games, and both its training labels (game_move_losses) and the
// search's own estimate over its particles come from the function here.
#ifndef FOW_SEARCH_MATERIAL_HPP
#define FOW_SEARCH_MATERIAL_HPP

#include <cstdint>

#include "../engine/fow.hpp"

namespace fowsearch {

constexpr int kMaxCaptureGain = 1000;  // centipawns; gains are reported up to this much

// The most material, in centipawns (0..kMaxCaptureGain), the side to move can win by
// captures and promotions alone when the other side answers in kind and either may
// stop at any point.  A king is never taken (it takes like any other piece): this is
// about pieces, the king's own safety is counted elsewhere.
int capture_gain(const fow::Position& p);

// For every position of a game given as moves from the start position (the position
// before each move) and every move available in it: capture_gain of the position the
// move leads to, i.e. what the reply can win.  The moves of all positions are written
// one after another (`from`, `to`, `promo` as in fow::Move, `loss` in centipawns) and
// counts[i] says how many belong to position i.  Returns the number of positions, -1
// for a move that cannot be played, -2 if `move_capacity` or `capacity` is too small.
int game_move_losses(const char* ucis, std::uint8_t* from, std::uint8_t* to, std::uint8_t* promo, std::int16_t* loss,
                     std::int32_t* counts, int move_capacity, int capacity);

}  // namespace fowsearch

#endif  // FOW_SEARCH_MATERIAL_HPP
