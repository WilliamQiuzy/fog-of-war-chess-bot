// Static evaluation for the in-particle search.  Two of them: the hand-written one
// (material, piece-square tables and how exposed each king is to the other side's
// long-range pieces), and a tuned one that is a weighted sum of the counts in
// features.hpp with weights fitted to arena results.  The tuned one is used while
// weights are set, and a net (evalnet.hpp) may then add its correction to it.
#ifndef FOW_SEARCH_EVAL_HPP
#define FOW_SEARCH_EVAL_HPP

#include <cstdint>

#include "../engine/fow.hpp"
#include "features.hpp"

namespace fowsearch {

struct EvalNet;  // evalnet.hpp

constexpr int kWin = 30000;       // the side to move takes the king now
constexpr int kWinBound = 29000;  // |score| at or above this is a forced king capture
constexpr int kInfinity = 32000;

extern const int kPieceValue[7];  // centipawns, indexed by fow::PieceType

// Centipawns from the point of view of the side to move; |result| < kWinBound.
int evaluate(const fow::Position& p);

// Multiplier on the hand-written king-exposure term for every later evaluate() in this
// process (1 = as written).  choose() sets it from its configuration before any thread searches.
void set_exposure_scale(double scale);

// Weights of the tuned evaluation, in units of 1 / kEvalWeightUnit centipawns, each given
// for the two ends of a game: [0] with all the pieces on (phase kFullPhase), [1] with none
// (phase 0); a position in between mixes the two sums by its phase.
constexpr int kEvalWeightUnit = 16;
struct EvalWeights {
  std::int32_t psq[2][7][64];            // a piece of that type on that square, counted from its owner's back rank
  std::int16_t own[2][kFeatureSlots];    // times the features of the side to move (|weight| < 2048 centipawns)
  std::int16_t other[2][kFeatureSlots];  // times the features of the other side
  std::int32_t tempo[2];                 // for having the move
};
// The flat form, in this order: psq[end][pawn..king][square], own[end][feature],
// other[end][feature], tempo[end].
constexpr int kEvalWeightCount = 2 * 6 * 64 + 4 * kFeatureCount + 2;
// `flat` holds kEvalWeightCount values; a feature weight beyond what 16 bits hold is cut to the nearest that fits.
void unpack(const std::int32_t* flat, EvalWeights& out);

// The weights every later evaluate() in this process uses (null: the hand-written
// evaluation).  The object must outlive its use; choose() sets it like the scale above.
void set_eval_weights(const EvalWeights* weights);

// The tuned evaluation by itself, same scale and bounds as evaluate().
int evaluate_tuned(const fow::Position& p, const EvalWeights& weights);

// The net every later evaluate() in this process adds to the tuned evaluation (null: none), set
// like the weights and unused without them: the hand-written evaluation has no net.
void set_eval_net(const EvalNet* net);

// What evaluate() gives while these weights and this net (null: none) are set: the tuned score
// plus the net's, kept inside the same bounds.
int evaluate_with(const fow::Position& p, const EvalWeights& weights, const EvalNet* net);

// evaluate() for a search that only asks whether the score is at most alpha, at least beta or in
// between.  The net is most of the cost of a score, so where the tuned score alone lies further
// outside (alpha, beta) than the net margin, the net is left out and the tuned score returned: a
// correction smaller than the margin could not have brought it back in.  A margin of 0 (the
// default), like no net, makes this evaluate().
int evaluate_within(const fow::Position& p, int alpha, int beta);

// The margin above, in centipawns, for every later evaluate_within() in this process; set like the net.
void set_eval_net_margin(int centipawns);

}  // namespace fowsearch

#endif  // FOW_SEARCH_EVAL_HPP
