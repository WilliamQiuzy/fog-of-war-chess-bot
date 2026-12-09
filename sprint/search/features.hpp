// What the tuned evaluation is made of: counts that describe one side of a
// position, chosen for this game rather than for chess.  A king here is lost to
// the check its owner did not see, so the lines into a king are split into the
// squares its side sees and the ones it does not, and what a side sees at all is
// counted as an asset.
//
// The weights are fitted to the results of arena games (sprint/train/tune_eval.py),
// from exactly these numbers: the fitting data comes out of game_features().
#ifndef FOW_SEARCH_FEATURES_HPP
#define FOW_SEARCH_FEATURES_HPP

#include <cstdint>

#include "../engine/fow.hpp"

namespace fowsearch {

// X(name) for every feature, in the order of the arrays.
//
// RANK/FILE/DIAG_*: squares on the open lines out of the king (up to and including
// the first enemy piece) that the king's side does not / does see; _1 counts them
// when the enemy has at least one piece that moves along such a line (rook or
// queen; bishop or queen), _2 when it has at least two.
#define FOW_FEATURES(X)                                                                        \
  X(RANK_UNSEEN_1) X(RANK_UNSEEN_2) X(RANK_SEEN_1) X(RANK_SEEN_2)                              \
  X(FILE_UNSEEN_1) X(FILE_UNSEEN_2) X(FILE_SEEN_1) X(FILE_SEEN_2)                              \
  X(DIAG_UNSEEN_1) X(DIAG_UNSEEN_2) X(DIAG_SEEN_1) X(DIAG_SEEN_2)                              \
  X(KNIGHT_UNSEEN)   /* unseen squares a knight would check from, if the enemy has a knight */ \
  X(SHELTER_NEAR)    /* own pawns on the three squares in front of the king */                 \
  X(SHELTER_FAR)     /* and on the three beyond those */                                       \
  X(ZONE_PAWN) X(ZONE_KNIGHT) X(ZONE_BISHOP) X(ZONE_ROOK) X(ZONE_QUEEN)                        \
  /* ^ enemy pieces of that type attacking the king's square or a square next to it */         \
  X(ZONE_UNDEFENDED) /* squares next to the king the enemy attacks and only the king guards */ \
  X(CASTLING)        /* castling rights left (0..2) */                                         \
  X(MOBILITY_KNIGHT) X(MOBILITY_BISHOP) X(MOBILITY_ROOK) X(MOBILITY_QUEEN)                     \
  X(VISION)          /* squares seen that hold no piece of the side's own */                   \
  X(ENEMY_SEEN)      /* enemy pieces seen */                                                   \
  X(HANGING_PAWN) X(HANGING_KNIGHT) X(HANGING_BISHOP) X(HANGING_ROOK) X(HANGING_QUEEN)         \
  /* ^ own pieces the enemy attacks and nothing guards */                                      \
  X(MINOR_BY_PAWN) X(ROOK_BY_LESSER) X(QUEEN_BY_LESSER) /* attacked by something cheaper */    \
  X(PASSED_2) X(PASSED_3) X(PASSED_4) X(PASSED_5) X(PASSED_6) X(PASSED_7)                      \
  /* ^ passed pawns by rank, counted from the side's own back rank */                          \
  X(DOUBLED) X(ISOLATED) X(BISHOP_PAIR) X(ROOK_OPEN) X(ROOK_HALF_OPEN)                         \
  X(IN_CHECK_UNSEEN) X(IN_CHECK_SEEN) /* the king is attacked now; by no / by some piece its side sees */ \
  X(UNSEEN_CHECK_KNIGHT) X(UNSEEN_CHECK_BISHOP) X(UNSEEN_CHECK_ROOK) X(UNSEEN_CHECK_QUEEN)     \
  /* ^ moves of an enemy piece of that type that would attack the king from a square its side does not see */ \
  X(SEEN_CHECKS)     /* and such moves, of any piece, to a square it does see */               \
  X(ZONE_UNSEEN)     /* enemy pieces attacking the king's zone from squares its side does not see */ \
  X(STALKED_MINOR) X(STALKED_ROOK) X(STALKED_QUEEN) /* own pieces attacked only by enemy pieces the side does not see */ \
  X(LOOSE_MINOR) X(LOOSE_ROOK) X(LOOSE_QUEEN) /* own pieces that nothing of the side's own guards, attacked or not */ \
  X(LOOSE_FAR)       /* of those, the ones in the far half of the board */

enum Feature : int {
#define X(name) name,
  FOW_FEATURES(X)
#undef X
  kFeatureCount
};

extern const char* const kFeatureNames[kFeatureCount];

constexpr int kFullPhase = 24;  // 4 per queen, 2 per rook, 1 per bishop or knight, both sides

// Feature arrays are padded with zeros to a whole number of eights, so that the weighted sum
// over them is a loop of fixed length the compiler turns into a handful of vector instructions.
constexpr int kFeatureSlots = (kFeatureCount + 7) / 8 * 8;

struct Features {
  std::int16_t side[2][kFeatureSlots];  // [0]: the side to move, [1]: the other side
  int phase;                            // 0 (bare kings and pawns) .. kFullPhase
};

void extract(const fow::Position& p, Features& out);

// One row per position of a game given as moves from the start position ("e2e4 e7e5 ..."),
// the position before each move and not the final one.  `boards` gets 64 codes per row from
// the mover's point of view (its own back rank first): 0 empty, 1..6 its own pawn..king,
// 7..12 the other side's.  `features` gets 2 * kFeatureCount values per row, `phases` one.
// Returns the number of rows written (at most `capacity`), or -1 for a move that cannot be played.
int game_features(const char* ucis, std::uint8_t* boards, std::int16_t* features, std::int32_t* phases, int capacity);

}  // namespace fowsearch

#endif  // FOW_SEARCH_FEATURES_HPP
