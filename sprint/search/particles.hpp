// A weighted hypothesis about the hidden position, and the two operations the
// belief and the search share on sets of them.
#ifndef FOW_SEARCH_PARTICLES_HPP
#define FOW_SEARCH_PARTICLES_HPP

#include <cstddef>
#include <vector>

#include "../engine/fow.hpp"
#include "rng.hpp"

namespace fowsearch {

struct Particle {
  fow::Position pos;
  double weight;
};

// Scales the weights to sum to 1 (equal weights if the sum is unusable).
void normalise(std::vector<Particle>& particles);

// Weighted sampling without replacement down to `keep` particles, by priority
// sampling (Duffield, Lund, Thorup): keep the `keep` largest weight / uniform;
// survivors lighter than the cut-off are raised to it, which leaves the
// expected weight of every subset unchanged.  The order of the survivors is
// kept and the result is not renormalised.
//
// With `log_importance` (one entry per particle) the particles compete by
//     size = weight * ((1 - defensive) * importance / mean importance + defensive)
// instead, importance = exp(log_importance): a survivor's weight becomes
// weight * max(1, cut-off / size), its weight divided by the probability that
// it survived.  The expected weight of every subset is still unchanged, so the
// importance decides who survives and never what the set as a whole says.
// The `defensive` share (0..1) is the part of the competition that ignores the
// importance.  Without it a sharp importance keeps only what it likes, and the
// mass of everything else rests on rare survivors with huge weights: unbiased
// on paper, useless in any single draw.  With it that mass is carried by a
// plain sample whose weights are raised by at most about 1 / defensive.
void thin(std::vector<Particle>& particles, std::size_t keep, Rng& rng,
          const std::vector<double>* log_importance = nullptr, double defensive = 0.0);

}  // namespace fowsearch

#endif  // FOW_SEARCH_PARTICLES_HPP
