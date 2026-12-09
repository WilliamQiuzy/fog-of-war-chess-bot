// Internal consistency checks for the rules engine that need no oracle: fast
// paths against their slow definitions, incremental state against recomputation.
// Agreement with the referee itself is tested from Python (sprint/tests).
#ifndef FOW_ENGINE_FOW_SELFTEST_HPP
#define FOW_ENGINE_FOW_SELFTEST_HPP

#include <cstdint>
#include <string>

namespace fow {
namespace selftest {

// xorshift64*: small deterministic generator for benchmarks and self-tests.
struct Rng {
  std::uint64_t state;
  explicit Rng(std::uint64_t seed) : state(seed ? seed : 1) {}
  std::uint64_t next() {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return state * 0x2545F4914F6CDD1DULL;
  }
  std::uint64_t below(std::uint64_t bound) { return next() % bound; }
};

// Plays `games` random games and checks every position; returns "" or the first failure.
std::string run(int games);

}  // namespace selftest
}  // namespace fow

#endif  // FOW_ENGINE_FOW_SELFTEST_HPP
