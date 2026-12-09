// Small seeded generator (splitmix64).  Every random decision in the belief
// goes through one of these so that a run is reproducible from its seed.
#ifndef FOW_SEARCH_RNG_HPP
#define FOW_SEARCH_RNG_HPP

#include <cstdint>

namespace fowsearch {

class Rng {
 public:
  // Different `stream` values give unrelated sequences for the same seed.
  explicit Rng(std::uint64_t seed, std::uint64_t stream = 0)
      : state_(mix(seed ^ mix(stream + 0x9E3779B97F4A7C15ULL))) {}

  std::uint64_t next() {
    state_ += 0x9E3779B97F4A7C15ULL;
    return mix(state_);
  }
  // Uniform in (0, 1]: safe as a divisor.
  double uniform_open() { return double((next() >> 11) + 1) * (1.0 / 9007199254740992.0); }
  // Uniform in [0, 1).
  double uniform() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
  // Uniform integer in [0, n); n must be positive.
  int below(int n) { return int((std::uint64_t(std::uint32_t(next() >> 32)) * std::uint64_t(n)) >> 32); }

 private:
  static std::uint64_t mix(std::uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  std::uint64_t state_;
};

}  // namespace fowsearch

#endif  // FOW_SEARCH_RNG_HPP
