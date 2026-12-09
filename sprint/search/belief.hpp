// Particle-filter belief over the hidden position, for one side.
//
// Feed it, in order, every observation string the referee sends and every move
// the side actually played.  Between two observations exactly one ply was
// played.  The belief approximates this exact filter:
//
//   my ply        apply my move to every particle; drop the particle if the
//                 move is not pseudo-legal there, if the opponent (now to move)
//                 attacks my king or has no move, or if what I would see
//                 differs from the observation I received.
//   their ply     replace every particle by all its pseudo-legal successors,
//                 weighted by parent weight * prior(move | parent); drop those
//                 where I (now to move) attack their king or have no move, and
//                 those I would see differently.
//
// "The game went on" is information: the referee would have stopped it.
// Identical successors are merged (referee position_key: placement, turn,
// castling rights, en-passant square when a capture exists).  More distinct
// successors than `max_particles` are thinned by priority sampling, a weighted
// sampling without replacement whose adjusted weights stay unbiased.
//
// The particle set is never empty.  If the filter kills everything (the true
// position was thinned away earlier) the belief first replays the recent plies
// from a saved checkpoint with a larger budget and fresh randomness, and if
// that fails rebuilds positions from the current observation alone and marks
// itself degraded (see recover.hpp).
#ifndef FOW_SEARCH_BELIEF_HPP
#define FOW_SEARCH_BELIEF_HPP

#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include "../engine/fow.hpp"
#include "particles.hpp"
#include "prior.hpp"
#include "rng.hpp"
#include "square_prior.hpp"
#include "view.hpp"

namespace fowsearch {

struct BeliefConfig {
  int max_particles = 2000;
  std::uint64_t seed = 1;
  double prior_floor = 0.01;      // uniform share mixed into a non-uniform prior
  int checkpoint_interval = 4;    // observations between two checkpoints
  int max_checkpoints = 4;
  int recovery_factor = 8;        // budget multiplier while replaying a checkpoint
  int recovery_cap = 40000;       // and its absolute ceiling
  double recovery_seconds = 1.0;  // wall-clock allowance for all replays of one recovery
  int rebuild_target = 400;       // positions to build from the observation alone
  // Share of a square-prior-steered thinning that ignores the prior, so that
  // what the prior dislikes is still represented by a fair sample (particles.hpp).
  double thin_defensive = 0.2;
  // Threads that work out a costly prior (prior.hpp, is_costly) for a large belief; the result
  // does not depend on the number.
  int prior_threads = 2;
  // A prior with a slower, better model (MovePrior::looks_closely) is asked that way for this many of the
  // heaviest particles and the ordinary way for the rest; a few hundred carry most of a belief's weight.
  int prior_close = 1024;
  // A prior with hypotheses about who the opponent is (MovePrior::hypotheses) is asked, for this many of the
  // heaviest particles, how likely each hypothesis made what was then observed; 0: never.
  int evidence_parents = 256;
};

struct BeliefCounters {
  int observations = 0;
  int particles = 0;
  double effective_sample_size = 0.0;
  std::uint64_t successors = 0;        // (parent, move) pairs examined, all plies
  std::uint64_t last_successors = 0;   // the same for the latest observation
  std::uint64_t last_distinct = 0;     // distinct consistent successors before thinning
  int thinned = 0;                     // observations after which particles were dropped at random
  // Total weight after the latest thinning over the total before it (1 if none
  // happened).  Its expectation is 1; how far single values stray from 1 shows
  // how hard the square prior is pulling.
  double last_thin_mass = 1.0;
  int recoveries = 0;                  // observations whose filter result was empty
  int checkpoint_recoveries = 0;       // ... repaired by replaying a checkpoint
  int rebuilds = 0;                    // ... rebuilt from the observation alone
  int inconsistent_rebuilds = 0;       // ... where not even one consistent position was found
  int unrecorded_own_plies = 0;        // own plies replayed without knowing the move
  bool degraded = false;               // some ancestor of the particles came from a rebuild
  int observations_since_rebuild = -1;
  double update_seconds = 0.0;         // total time inside observe()
  double last_update_seconds = 0.0;
};

class Belief {
 public:
  Belief(fow::Color me, const BeliefConfig& config, std::shared_ptr<const MovePrior> prior = nullptr);

  // The next observation.  False (and no change) if the text is malformed.
  bool observe(const char* view_text);
  // The move I just sent; false if it is not my turn or a move is pending.
  bool record_move(fow::Move move);
  // Forget everything and continue from these positions (they must share the
  // side to move).  Used for known positions; weights are normalised.
  bool reset(const std::vector<Particle>& particles);

  fow::Color me() const { return me_; }
  bool started() const { return !particles_.empty(); }
  fow::Color side_to_move() const { return turn_; }
  const std::vector<Particle>& particles() const { return particles_; }
  const BeliefCounters& counters() const { return counters_; }
  BeliefConfig& config() { return config_; }
  const BeliefConfig& config() const { return config_; }
  const MovePrior& prior() const { return *prior_; }
  // For each hypothesis of the prior about who the opponent is: the sum, over the opponent's moves so far, of
  // the log of how likely the hypothesis made what I observed (up to a term common to all).  Empty if the
  // prior has none.  Differences between entries are what count.
  const std::vector<double>& evidence() const { return evidence_; }
  int evidence_steps() const { return evidence_steps_; }
  void set_prior(std::shared_ptr<const MovePrior> prior);

  // An outside guess at the hidden squares (square_prior.hpp), in force for the
  // observations that follow until replaced; null removes it.  When an
  // observation's successors have to be thinned, they compete by
  // weight * exp(thin_strength * score); the survivors' weights are corrected,
  // so the belief stays an unbiased estimate of the same distribution.
  void set_square_prior(std::shared_ptr<const SquarePrior> prior, double thin_strength);
  // score() of every particle, with what the latest observation showed as the
  // visible squares (for the search; the belief itself is not changed).
  std::vector<double> square_scores(const SquarePrior& prior) const;

  // Weight of the particle equal to `p` (referee position_key), 0 if absent.
  double weight_of(const fow::Position& p) const;
  // Empty when every invariant holds: at least one particle, positive weights
  // summing to 1, and every particle reproduces the latest observation with
  // the side to move neither attacking the enemy king nor out of moves.
  std::string check() const;

 private:
  struct Event {  // one ply: what I played (if I did) and what I then saw
    View view;
    bool has_move;
    fow::Move move;
    std::shared_ptr<const SquarePrior> square_prior;  // in force when it was observed (may be null)
    double thin_strength;
  };
  struct Checkpoint {
    std::size_t events;  // events applied to reach these particles
    fow::Color turn;
    int thinned;         // counters_.thinned when it was taken
    std::vector<Particle> particles;
  };
  class Merger;

  // One ply of the filter, before thinning.  With a deadline (steady-clock
  // seconds, 0 = none) it may give up: false, and `out` is meaningless.
  bool step(const std::vector<Particle>& in, const Event& event, fow::Color mover, std::vector<Particle>& out,
            double deadline = 0.0);
  bool expand(const std::vector<Particle>& in, const View& view, fow::Color mover, std::vector<Particle>& out,
              double deadline);
  bool replay(const Checkpoint& checkpoint, int budget, std::uint64_t stream, double deadline,
              std::vector<Particle>& out);
  void recover(const Event& event, fow::Color mover, std::vector<Particle>& out);
  void rebuild(const View& view, const Event* event, fow::Color mover, fow::Color turn, std::vector<Particle>& out);
  void thin_for(const Event& event, std::vector<Particle>& particles, std::size_t keep, Rng& rng);
  void adopt(std::vector<Particle>& next);
  void save_checkpoint();
  void note_capture(fow::Move move);

  fow::Color me_;
  BeliefConfig config_;
  std::shared_ptr<const MovePrior> prior_;
  Rng rng_;
  fow::Color turn_ = fow::WHITE;
  std::vector<Particle> particles_;
  std::vector<Particle> scratch_;
  std::vector<Event> events_;
  std::deque<Checkpoint> checkpoints_;
  View last_view_{};
  bool has_view_ = false;
  fow::Bitboard visible_ = 0;  // what I see now: the latest view, or the first particle's after reset()
  std::shared_ptr<const SquarePrior> square_prior_;
  double thin_strength_ = 0.0;
  bool has_pending_ = false;
  fow::Move pending_{};
  int enemy_pool_[7];  // upper bound on the enemy's material by piece type
  std::uint8_t my_castling_;  // my castling rights in the current particles
  BeliefCounters counters_;
  std::shared_ptr<Merger> merger_;
  std::vector<double> evidence_;  // see evidence()
  int evidence_steps_ = 0;
};

}  // namespace fowsearch

#endif  // FOW_SEARCH_BELIEF_HPP
