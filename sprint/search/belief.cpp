#include "belief.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <system_error>
#include <thread>

#include "recover.hpp"

namespace fowsearch {
namespace {

using fow::Bitboard;
using fow::Color;
using fow::Move;
using fow::Position;
using fow::square_bb;

constexpr int kStartPool[7] = {0, 8, 2, 2, 2, 1, 1};
constexpr std::uint8_t kSideRights[2] = {fow::WHITE_OO | fow::WHITE_OOO, fow::BLACK_OO | fow::BLACK_OOO};
constexpr double kWeightTolerance = 1e-9;
constexpr std::size_t kClockStride = 256;  // parents between looks at the clock while replaying
constexpr std::size_t kThreadedParents = 4096;  // a belief this large shares a costly prior out between threads
constexpr std::size_t kThreadedCloseParents = 32;  // and one this small already, when the prior takes a closer look

double now_seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// An en-passant square nobody can capture on changes nothing: drop it so that
// such positions merge (this is the referee's position_key).
void normalise_ep(Position& p) {
  if (p.ep != fow::NO_SQUARE && !p.ep_capturable()) p.ep = fow::NO_SQUARE;
}

// The referee would not have stopped the game in this position.
bool game_goes_on(const Position& p) { return !p.king_capturable() && p.has_moves(); }

}  // namespace

// Sums the weights of identical positions while they are appended to a vector.
class Belief::Merger {
 public:
  void reset(std::size_t expected) {
    std::size_t size = 1024;
    while (size < expected * 4) size <<= 1;
    slots_.assign(size, 0);
    keys_.clear();
  }

  void add(const Position& p, double weight, std::vector<Particle>& out) {
    const std::uint64_t key = p.repetition_key();
    const std::size_t mask = slots_.size() - 1;
    for (std::size_t i = key & mask;; i = (i + 1) & mask) {
      const std::uint32_t slot = slots_[i];
      if (slot == 0) {
        out.push_back({p, weight});
        keys_.push_back(key);
        slots_[i] = std::uint32_t(out.size());
        if (out.size() * 2 > slots_.size()) grow();
        return;
      }
      if (keys_[slot - 1] == key && out[slot - 1].pos.same_repetition_position(p)) {
        out[slot - 1].weight += weight;
        return;
      }
    }
  }

 private:
  void grow() {
    slots_.assign(slots_.size() * 2, 0);
    const std::size_t mask = slots_.size() - 1;
    for (std::size_t index = 0; index < keys_.size(); ++index) {
      std::size_t i = keys_[index] & mask;
      while (slots_[i] != 0) i = (i + 1) & mask;
      slots_[i] = std::uint32_t(index + 1);
    }
  }

  std::vector<std::uint32_t> slots_;  // index + 1 into the output vector, 0 = free
  std::vector<std::uint64_t> keys_;
};

Belief::Belief(Color me, const BeliefConfig& config, std::shared_ptr<const MovePrior> prior)
    : me_(me),
      config_(config),
      prior_(prior ? std::move(prior) : std::make_shared<UniformPrior>()),
      rng_(config.seed),
      my_castling_(kSideRights[me]),
      merger_(std::make_shared<Merger>()) {
  std::copy(std::begin(kStartPool), std::end(kStartPool), enemy_pool_);
}

void Belief::set_prior(std::shared_ptr<const MovePrior> prior) {
  prior_ = prior ? std::move(prior) : std::make_shared<UniformPrior>();
}

void Belief::set_square_prior(std::shared_ptr<const SquarePrior> prior, double thin_strength) {
  square_prior_ = std::move(prior);
  thin_strength_ = square_prior_ != nullptr ? thin_strength : 0.0;
}

std::vector<double> Belief::square_scores(const SquarePrior& prior) const {
  std::vector<double> scores(particles_.size());
  for (std::size_t i = 0; i < particles_.size(); ++i) scores[i] = prior.score(particles_[i].pos, me_, visible_);
  return scores;
}

// Thins the successors of `event`, steered by the square prior that was in
// force when it was observed.  Strength 0 is exactly the plain thinning.
void Belief::thin_for(const Event& event, std::vector<Particle>& particles, std::size_t keep, Rng& rng) {
  if (particles.size() <= keep) return;
  double before = 0.0, after = 0.0;
  for (const Particle& particle : particles) before += particle.weight;
  if (event.square_prior == nullptr || event.thin_strength == 0.0) {
    thin(particles, keep, rng);
  } else {
    std::vector<double> log_importance(particles.size());
    for (std::size_t i = 0; i < particles.size(); ++i)
      log_importance[i] = event.thin_strength * event.square_prior->score(particles[i].pos, me_, event.view.visible);
    thin(particles, keep, rng, &log_importance, config_.thin_defensive);
  }
  for (const Particle& particle : particles) after += particle.weight;
  counters_.last_thin_mass = before > 0.0 ? after / before : 1.0;
}

bool Belief::observe(const char* view_text) {
  View view;
  if (!View::parse(view_text, view)) return false;
  const double started = now_seconds();
  const std::uint64_t successors_before = counters_.successors;
  counters_.last_thin_mass = 1.0;
  std::vector<Particle>& next = scratch_;
  next.clear();
  if (particles_.empty()) {  // the first observation shows the start position
    const Position start = Position::startpos();
    turn_ = fow::WHITE;
    if (view.matches(start, me_)) {
      next.push_back({start, 1.0});
    } else {
      ++counters_.recoveries;
      rebuild(view, nullptr, ~turn_, turn_, next);
    }
    counters_.last_distinct = next.size();
  } else {
    const Color mover = turn_;
    const Event event{view, mover == me_ && has_pending_, pending_, square_prior_, thin_strength_};
    events_.push_back(event);
    if (mover == me_ && !has_pending_) ++counters_.unrecorded_own_plies;
    step(particles_, event, mover, next);
    counters_.last_distinct = next.size();
    if (next.empty()) {
      recover(event, mover, next);
    } else if (next.size() > std::size_t(std::max(1, config_.max_particles))) {
      thin_for(event, next, std::size_t(std::max(1, config_.max_particles)), rng_);
      ++counters_.thinned;
    }
    turn_ = ~mover;
  }
  has_pending_ = false;
  last_view_ = view;
  has_view_ = true;
  visible_ = view.visible;
  adopt(next);
  counters_.last_successors = counters_.successors - successors_before;
  counters_.last_update_seconds = now_seconds() - started;
  counters_.update_seconds += counters_.last_update_seconds;
  return true;
}

bool Belief::record_move(Move move) {
  if (particles_.empty() || turn_ != me_ || has_pending_) return false;
  note_capture(move);
  pending_ = move;
  has_pending_ = true;
  return true;
}

bool Belief::reset(const std::vector<Particle>& particles) {
  if (particles.empty()) return false;
  const Color turn = particles.front().pos.side_to_move();
  for (const Particle& particle : particles)
    if (particle.pos.side_to_move() != turn || !(particle.weight > 0.0)) return false;
  std::vector<Particle> merged;
  merger_->reset(particles.size());
  std::fill(std::begin(enemy_pool_), std::end(enemy_pool_), 0);
  for (const Particle& particle : particles) {
    Position p = particle.pos;
    normalise_ep(p);
    merger_->add(p, particle.weight, merged);
    for (int t = fow::PAWN; t <= fow::KING; ++t)
      enemy_pool_[t] = std::max(enemy_pool_[t], fow::popcount(p.pieces(~me_, fow::PieceType(t))));
  }
  turn_ = turn;
  events_.clear();
  checkpoints_.clear();
  has_pending_ = false;
  has_view_ = false;
  counters_ = BeliefCounters{};
  rng_ = Rng(config_.seed);
  adopt(merged);
  visible_ = particles_.front().pos.visible_mask(me_);
  return true;
}

void Belief::note_capture(Move move) {
  const Position& p = particles_.front().pos;  // every particle agrees on the squares I can move to
  const std::uint8_t target = p.board[move.to];
  int type = fow::NO_PIECE_TYPE;
  if (target != 0 && fow::piece_color(target) != me_) {
    type = fow::piece_type(target);
  } else if (target == 0 && fow::piece_type(p.board[move.from]) == fow::PAWN && ((move.from ^ move.to) & 7)) {
    type = fow::PAWN;  // en passant
  }
  if (type == fow::NO_PIECE_TYPE) return;
  if (enemy_pool_[type] > 0) {
    --enemy_pool_[type];
  } else if (enemy_pool_[fow::PAWN] > 0) {
    --enemy_pool_[fow::PAWN];  // it was a promoted pawn
  }
}

bool Belief::step(const std::vector<Particle>& in, const Event& event, Color mover, std::vector<Particle>& out,
                  double deadline) {
  out.clear();
  merger_->reset(in.size());
  if (mover != me_ || !event.has_move) return expand(in, event.view, mover, out, deadline);
  for (const Particle& parent : in) {
    ++counters_.successors;
    if (!parent.pos.is_pseudo_legal(event.move)) continue;
    Position child = parent.pos;
    child.make(event.move);
    if (!event.view.matches(child, me_) || !game_goes_on(child)) continue;
    normalise_ep(child);
    merger_->add(child, parent.weight, out);
  }
  return true;
}

bool Belief::expand(const std::vector<Particle>& in, const View& view, Color mover, std::vector<Particle>& out,
                    double deadline) {
  const bool theirs = mover != me_;
  const UniformPrior uniform;
  const MovePrior& prior = theirs ? *prior_ : static_cast<const MovePrior&>(uniform);
  Move moves[fow::MAX_MOVES];
  double probability[fow::MAX_MOVES];
  // A costly prior on a large belief, outside a timed replay: every parent's probabilities are
  // worked out first, the parents shared out between threads; `start` says where each one's are.
  std::vector<double> ahead;
  std::vector<std::size_t> start;
  // The heaviest particles get the prior's closer look, if it has one (never in a timed replay): a particle
  // is heavy if its weight reaches the prior_close-th largest.
  double heavy = std::numeric_limits<double>::infinity();
  if (theirs && deadline <= 0.0 && prior.looks_closely() && config_.prior_close > 0 && !in.empty()) {
    const std::size_t close = std::size_t(config_.prior_close);
    if (in.size() <= close) {
      heavy = 0.0;
    } else {
      std::vector<double> weights(in.size());
      for (std::size_t i = 0; i < in.size(); ++i) weights[i] = in[i].weight;
      std::nth_element(weights.begin(), weights.begin() + std::ptrdiff_t(close - 1), weights.end(), std::greater<double>());
      heavy = weights[close - 1];
    }
  }
  const bool closely = heavy < std::numeric_limits<double>::infinity();
  // Who is the opponent?  For the heaviest particles the prior's hypotheses each say how likely the moves
  // were; what turns out to match the observation is added up per hypothesis (never in a timed replay).
  const int hypotheses = theirs && deadline <= 0.0 && config_.evidence_parents > 0 && !in.empty() ? prior.hypotheses() : 0;
  double asked = std::numeric_limits<double>::infinity();
  std::vector<double> matched(std::size_t(std::max(hypotheses, 0)), 0.0);
  std::vector<float> under;
  if (hypotheses > 0) {
    const std::size_t parents = std::size_t(config_.evidence_parents);
    if (in.size() <= parents) {
      asked = 0.0;
    } else {
      std::vector<double> weights(in.size());
      for (std::size_t i = 0; i < in.size(); ++i) weights[i] = in[i].weight;
      std::nth_element(weights.begin(), weights.begin() + std::ptrdiff_t(parents - 1), weights.end(), std::greater<double>());
      asked = weights[parents - 1];
    }
  }
  if (theirs && deadline <= 0.0 && prior.is_costly() && config_.prior_threads > 1 &&
      (in.size() >= kThreadedParents || (closely && in.size() >= kThreadedCloseParents))) {
    start.resize(in.size() + 1, 0);
    for (std::size_t i = 0; i < in.size(); ++i) start[i + 1] = start[i] + std::size_t(in[i].pos.gen_moves(moves));
    ahead.resize(start.back());
    const std::size_t lanes = std::size_t(std::min(config_.prior_threads, 4));
    const auto fill = [&](std::size_t lane) {
      Move own[fow::MAX_MOVES];
      for (std::size_t i = lane; i < in.size(); i += lanes) {
        const int count = in[i].pos.gen_moves(own);
        move_probabilities(prior, config_.prior_floor, in[i].pos, own, count, ahead.data() + start[i],
                           in[i].weight >= heavy);
      }
    };
    std::vector<std::thread> helpers;
    helpers.reserve(lanes);  // so that starting a helper can fail only by not getting a thread
    std::size_t started = 1;
    try {
      for (; started < lanes; ++started) helpers.emplace_back(fill, started);
    } catch (const std::system_error&) {
      // No more threads to be had: this thread does their share below.
    }
    fill(0);
    for (std::thread& helper : helpers) helper.join();
    for (std::size_t lane = started; lane < lanes; ++lane) fill(lane);
  }
  std::size_t until_clock = kClockStride;
  for (std::size_t index = 0; index < in.size(); ++index) {
    const Particle& parent = in[index];
    if (deadline > 0.0 && --until_clock == 0) {
      if (now_seconds() >= deadline) return false;
      until_clock = kClockStride;
    }
    const Position& p = parent.pos;
    const int count = p.gen_moves(moves);
    counters_.successors += std::uint64_t(count);
    Bitboard lost = 0;
    if (theirs) {  // their move takes at most one of my pieces and never adds one
      lost = p.by_color[me_] ^ view.by_color[me_];
      if ((lost & ~p.by_color[me_]) || (lost & (lost - 1))) continue;
    }
    if (ahead.empty()) {
      move_probabilities(prior, config_.prior_floor, p, moves, count, probability, parent.weight >= heavy);
    } else {
      std::copy_n(ahead.data() + start[index], count, probability);
    }
    const bool ask = hypotheses > 0 && parent.weight >= asked && count > 0;
    if (ask) {  // each hypothesis's probabilities of this particle's moves, with the floor as above
      under.resize(std::size_t(hypotheses) * count);
      prior.weights_under_each(p, moves, count, under.data());
      for (int h = 0; h < hypotheses; ++h) {
        float* row = under.data() + std::size_t(h) * count;
        double total = 0.0;
        for (int i = 0; i < count; ++i) total += row[i] > 0.0f ? double(row[i]) : 0.0;
        for (int i = 0; i < count; ++i)
          row[i] = float(total > 0.0 ? (1.0 - config_.prior_floor) * std::max(double(row[i]), 0.0) / total + config_.prior_floor / count
                                     : 1.0 / count);
      }
    }
    for (int i = 0; i < count; ++i) {
      const Move move = moves[i];
      if (theirs) {
        // Cheap necessary conditions before the position is copied: the square
        // left is empty, the square reached holds the moved piece, and exactly
        // the piece I am missing was captured.  view.matches() decides.
        const std::uint8_t piece = p.board[move.from];
        const Bitboard to = square_bb(move.to);
        if ((view.visible & square_bb(move.from)) && view.board[move.from] != 0) continue;
        if ((view.visible & to) &&
            view.board[move.to] != fow::make_piece(mover, move.promo ? fow::PieceType(move.promo) : fow::piece_type(piece)))
          continue;
        Bitboard captured = p.by_color[me_] & to;
        if (!captured && fow::piece_type(piece) == fow::PAWN && move.to == p.ep && ((move.from ^ move.to) & 7))
          captured = square_bb(mover == fow::WHITE ? move.to - 8 : move.to + 8) & p.by_color[me_];
        if (captured != lost) continue;
      }
      if (!(probability[i] > 0.0)) continue;
      Position child = p;
      child.make(move);
      // After their move a matching view already implies that the game goes on
      // (I see every square I attack, and a side without moves sees only its
      // own pieces); the test stays for views the referee would never send.
      if (!view.matches(child, me_) || !game_goes_on(child)) continue;
      if (ask)
        for (int h = 0; h < hypotheses; ++h) matched[std::size_t(h)] += parent.weight * double(under[std::size_t(h) * count + i]);
      normalise_ep(child);
      merger_->add(child, parent.weight * probability[i], out);
    }
  }
  if (hypotheses > 0 && *std::max_element(matched.begin(), matched.end()) > 0.0) {
    if (evidence_.size() != matched.size()) evidence_.assign(matched.size(), 0.0);
    for (std::size_t h = 0; h < matched.size(); ++h) evidence_[h] += std::log(std::max(matched[h], 1e-300));
    ++evidence_steps_;
  }
  return true;
}

bool Belief::replay(const Checkpoint& checkpoint, int budget, std::uint64_t stream, double deadline,
                    std::vector<Particle>& out) {
  Rng rng(config_.seed, stream);
  std::vector<Particle> current = checkpoint.particles;
  std::vector<Particle> next;
  Color mover = checkpoint.turn;
  for (std::size_t i = checkpoint.events; i < events_.size(); ++i) {
    if (!step(current, events_[i], mover, next, deadline) || next.empty()) return false;
    thin_for(events_[i], next, std::size_t(budget), rng);
    normalise(next);
    current.swap(next);
    mover = ~mover;
  }
  out.swap(current);
  return true;
}

void Belief::recover(const Event& event, Color mover, std::vector<Particle>& out) {
  ++counters_.recoveries;
  const std::size_t limit = std::size_t(std::max(1, config_.max_particles));
  const long long wanted = static_cast<long long>(limit) * std::max(1, config_.recovery_factor);
  const int budget = int(std::max<long long>(static_cast<long long>(limit), std::min<long long>(wanted, config_.recovery_cap)));
  const double deadline = now_seconds() + config_.recovery_seconds;
  std::uint64_t attempt = 0;
  for (auto it = checkpoints_.rbegin(); it != checkpoints_.rend(); ++it) {
    // Without thinning since the checkpoint a replay would end the same way.
    if (it->thinned == counters_.thinned) continue;
    ++attempt;
    if (!replay(*it, budget, (std::uint64_t(counters_.recoveries) << 8) + attempt, deadline, out)) continue;
    thin_for(event, out, limit, rng_);
    ++counters_.checkpoint_recoveries;
    return;
  }
  rebuild(event.view, &event, mover, ~mover, out);
}

void Belief::rebuild(const View& view, const Event* event, Color mover, Color turn, std::vector<Particle>& out) {
  RebuildRequest request;
  request.view = &view;
  request.me = me_;
  request.turn = turn;
  request.parents = &particles_;
  request.mover_is_me = event != nullptr && mover == me_;
  request.my_move = event != nullptr && event->has_move ? &event->move : nullptr;
  request.prior = prior_.get();
  request.prior_floor = config_.prior_floor;
  request.my_castling = my_castling_;
  request.enemy_pool = enemy_pool_;
  request.target = std::max(1, std::min(config_.max_particles, config_.rebuild_target));
  request.ply = particles_.empty() ? 0 : particles_.front().pos.ply + 1;
  Rng rng(config_.seed, 0x5EB1D0000ULL + std::uint64_t(counters_.rebuilds));
  RebuildResult result = rebuild_from_observation(request, rng);
  out.swap(result.particles);
  ++counters_.rebuilds;
  if (!result.consistent) ++counters_.inconsistent_rebuilds;
  counters_.degraded = true;
  counters_.observations_since_rebuild = -1;  // adopt() counts this observation as 0
  checkpoints_.clear();  // they lead to the dead end that was just left
}

void Belief::save_checkpoint() {
  if (config_.max_checkpoints <= 0) return;
  checkpoints_.push_back({events_.size(), turn_, counters_.thinned, particles_});
  while (checkpoints_.size() > std::size_t(config_.max_checkpoints)) checkpoints_.pop_front();
}

void Belief::adopt(std::vector<Particle>& next) {
  normalise(next);
  particles_.swap(next);
  double squares = 0.0;
  for (const Particle& particle : particles_) squares += particle.weight * particle.weight;
  counters_.particles = int(particles_.size());
  counters_.effective_sample_size = squares > 0.0 ? 1.0 / squares : 0.0;
  ++counters_.observations;
  if (counters_.degraded) ++counters_.observations_since_rebuild;
  my_castling_ = std::uint8_t(particles_.front().pos.castling & kSideRights[me_]);
  const bool due = config_.checkpoint_interval > 0 && events_.size() % std::size_t(config_.checkpoint_interval) == 0;
  if (due || checkpoints_.empty()) save_checkpoint();
}

double Belief::weight_of(const Position& p) const {
  for (const Particle& particle : particles_)
    if (particle.pos.same_repetition_position(p)) return particle.weight;
  return 0.0;
}

std::string Belief::check() const {
  if (particles_.empty()) return "no particles";
  char message[256];
  double total = 0.0;
  for (std::size_t i = 0; i < particles_.size(); ++i) {
    const Particle& particle = particles_[i];
    if (!(particle.weight > 0.0) || !std::isfinite(particle.weight)) {
      std::snprintf(message, sizeof message, "particle %zu has weight %g", i, particle.weight);
      return message;
    }
    total += particle.weight;
    const Position& p = particle.pos;
    if (p.side_to_move() != turn_) {
      std::snprintf(message, sizeof message, "particle %zu has the wrong side to move", i);
      return message;
    }
    if (has_view_) {
      char seen[65];
      p.observation(me_, seen);
      if (std::strcmp(seen, last_view_.text) != 0) {
        std::snprintf(message, sizeof message, "particle %zu shows %s", i, seen);
        return message;
      }
    }
    if (p.king_capturable()) {
      std::snprintf(message, sizeof message, "particle %zu: the side to move attacks the enemy king", i);
      return message;
    }
    if (!p.has_moves()) {
      std::snprintf(message, sizeof message, "particle %zu: the side to move has no move", i);
      return message;
    }
  }
  if (std::fabs(total - 1.0) > kWeightTolerance) {
    std::snprintf(message, sizeof message, "weights sum to %.12f", total);
    return message;
  }
  return "";
}

}  // namespace fowsearch
