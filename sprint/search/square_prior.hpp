// A guess, from outside the belief, at what stands on every square: for each
// square the log-probability of "no enemy piece" and of each enemy piece type.
// It comes from a network that sees only my observation history.
//
// The score of a particle is the sum, over the squares I cannot see, of the
// log-probability of what the particle has there (each term at least
// log(1e-4)).  Particles are only ever compared with others that match the same
// view, so the part of that sum that is the same for all of them -- every
// hidden square counted as empty -- is left out: score() adds, for each hidden
// enemy piece, how much likelier the prior finds that piece than an empty square.
//
// The belief uses the score to decide which particles survive thinning (with
// the survivors' weights corrected, so that nothing is biased), the search to
// weight particles at decision time.  It never changes a stored weight.
#ifndef FOW_SEARCH_SQUARE_PRIOR_HPP
#define FOW_SEARCH_SQUARE_PRIOR_HPP

#include <algorithm>
#include <cmath>
#include <memory>

#include "../engine/fow.hpp"

namespace fowsearch {

constexpr int kSquareClasses = 7;  // 0 = no enemy piece, 1..6 = enemy pawn..king (fow::PieceType)

class SquarePrior {
 public:
  // `log_probability` is 64 x 7, row-major [square a1..h8][class].  Null if
  // any entry is NaN.
  static std::shared_ptr<const SquarePrior> make(const double* log_probability) {
    static const double kFloor = std::log(1e-4);
    auto prior = std::make_shared<SquarePrior>();
    for (int sq = 0; sq < 64; ++sq) {
      double clamped[kSquareClasses];
      for (int c = 0; c < kSquareClasses; ++c) {
        const double value = log_probability[sq * kSquareClasses + c];
        if (!(value == value)) return nullptr;
        clamped[c] = std::max(value, kFloor);
      }
      for (int c = 0; c < kSquareClasses; ++c) prior->gain_[sq][c] = clamped[c] - clamped[0];
    }
    return prior;
  }

  // Score of `p` for the side `me` that sees exactly the squares in `visible`,
  // up to a constant shared by every position matching that view.
  double score(const fow::Position& p, fow::Color me, fow::Bitboard visible) const {
    double total = 0.0;
    for (fow::Bitboard hidden = p.by_color[~me] & ~visible; hidden;) {
      const int sq = fow::pop_lsb(hidden);
      total += gain_[sq][fow::piece_type(p.board[sq])];
    }
    return total;
  }

 private:
  double gain_[64][kSquareClasses];  // clamped log-probability of the class minus that of class 0
};

}  // namespace fowsearch

#endif  // FOW_SEARCH_SQUARE_PRIOR_HPP
