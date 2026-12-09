// A small network added to the tuned evaluation: one hidden layer over the pieces on their
// squares and, optionally, over the counts of features.hpp, read out through a squared
// activation.  It is fitted in PyTorch (sprint/train/eval_net.py) as a correction to the tuned
// evaluation's log-odds and run here with integers only, so that every build of the library
// gives the same score.
//
// The file (little-endian, no padding):
//
//     8 bytes   "FOWNET1\0"
//     int32     H         hidden units; a multiple of 16, 16 <= H <= 1024
//     int32     D         dense inputs; 0, or 2 * kFeatureCount + 1
//     int32     out_bias  centipawns
//     int32     N         length of the feature-name text; 0 when D == 0
//     int16     piece[12][64][H]   by board code - 1 and square, both from the mover's side
//     int16     dense[D][H]
//     int16     bias[H]
//     int16     out[H]
//     N bytes   the names of the features joined by single spaces (fowsearch_eval_layout)
//
// 24 + 2 * H * (768 + D + 2) + N bytes exactly.  A file with dense inputs whose names are not
// this library's own, in its order, was fitted to other counts and is refused.
//
// The score of a position, for the side to move ("the mover"; flip = 0 for White, 56 for Black):
//
//     acc[j]  = sum over the pieces, of type t (pawn 1 .. king 6) on square s (a1 = 0), of
//               piece[c][s ^ flip][j], with c = t - 1 for the mover's and 6 + t - 1 for the others
//               (the board codes of game_features, less one)
//     t[j]    = sum over d of x[d] * dense[d][j], where x is the mover's features, the other
//               side's and the phase (Features::side[0], side[1], phase); 0 without dense inputs
//     a[j]    = acc[j] + bias[j] + ((t[j] + 32) >> 6)       rounding down
//     v[j]    = min(max(a[j], 0), 255)
//     net     = floor((sum over j of v[j] * out[j] * v[j]) * 300 / (255 * 255 * 1024) + 1/2) + out_bias
//
// A hidden unit's range [0, 1] is [0, 255] here, the dense weights carry 6 more bits than that,
// the output weights are in units of 1 / 1024, and 300 centipawns are one unit of log-odds
// (tune_eval.SCORE_PER_LOGIT).
#ifndef FOW_SEARCH_EVALNET_HPP
#define FOW_SEARCH_EVALNET_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "../engine/fow.hpp"
#include "features.hpp"

namespace fowsearch {

constexpr int kNetActivation = 255;     // a hidden unit that is fully on
constexpr int kNetOutputUnit = 1024;    // the output weights are in units of 1 / this
constexpr int kNetDenseShift = 6;       // bits a dense weight has more than a piece weight
constexpr int kNetScore = 300;          // centipawns per unit of log-odds
constexpr int kNetBlock = 16;           // H is a whole number of these
constexpr int kNetMaxHidden = 1024;
constexpr int kNetPieceRows = 12 * 64;  // board code - 1, then the square
constexpr int kNetDenseInputs = 2 * kFeatureCount + 1;
// The sums over the pieces are kept in 16 bits, which 32 pieces of at most this weight fit; a
// file with a larger one is refused.
constexpr int kNetPieceLimit = 1023;
// |net_score| is at most this: far beyond any score, and small enough to add one to.
constexpr int kNetScoreLimit = 1 << 30;

struct EvalNet {
  int hidden = 0;                   // H
  int dense_inputs = 0;             // D
  std::int32_t out_bias = 0;
  std::vector<std::int16_t> piece;  // [kNetPieceRows][H]
  std::vector<std::int16_t> dense;  // [D][H]
  std::vector<std::int16_t> bias;   // [H]
  std::vector<std::int16_t> out;    // [H]

  // The net in a file's `count` bytes; null for anything that is not exactly such a file.
  static std::shared_ptr<const EvalNet> parse(const unsigned char* bytes, std::size_t count);
};

// What the net says of a position, in centipawns for the side to move; `f` is extract(p).
// The value above, cut off at +-kNetScoreLimit.  For a position with more than 32 pieces
// it means nothing.
int net_score(const fow::Position& p, const Features& f, const EvalNet& net);

}  // namespace fowsearch

#endif  // FOW_SEARCH_EVALNET_HPP
