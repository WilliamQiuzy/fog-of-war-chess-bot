#include "search.hpp"

#include <algorithm>
#include <limits>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <system_error>
#include <thread>

#include "alphabeta.hpp"
#include "attacks.hpp"
#include "eval.hpp"
#include "material.hpp"

namespace fowsearch {
namespace {

using fow::Color;
using fow::Move;
using fow::Position;

constexpr int kMaxThreads = 4;
constexpr int kMaxTableMegabytes = 1024;
constexpr double kLossPassShare = 0.25;    // of the budget, for p_immediate_loss beyond the search set
constexpr std::size_t kClockStride = 64;   // particles between looks at the clock in that pass
// Time of depth d over time of depth d - 1, measured on mid-game beliefs:
// median 4.9 for depth 2 (p10 2.1, p90 13), 6.4 for depth 3 (p10 3.1, p90 11).
constexpr double kFirstGrowth = 5.0;       // assumed for depth 2, before any ratio is known
constexpr double kMinGrowth = 4.0, kMaxGrowth = 12.0;  // bounds on the last ratio when it predicts the next
constexpr double kWinStep = 1e-4;          // utility lost per ply of delay before a forced king capture
constexpr int kFinalistsFromDepth = 2;     // config.finalists narrows the depths after this one
constexpr double kMinAversionFactor = 0.25, kMaxAversionFactor = 2.5;  // what aversion_slope may make of the aversion
constexpr double kMaxAversion = 50.0;  // beyond this exp(aversion * 2) leaves the doubles; it is the worst particle anyway
constexpr std::size_t kDeepenFloor = 32;    // particles a cut depth must have finished to count (deepen_fraction)
constexpr double kDeepenMinSeconds = 0.05;  // with less than this left a depth that will not fit is not started
constexpr std::size_t kPartialSecondFloor = 8;  // particles a cut depth 2 must have finished to count (partial_second)
constexpr double kMaxMaterialUtility = 0.99;
constexpr std::size_t kExpectFloor = 8;     // particles the look at the likely replies must get through to count
constexpr int kPieceAtRisk = 300;           // centipawns to be won that count as a piece (RootMove::p_hang_any)
constexpr std::size_t kScoutParticles = 512;  // particles a move's view is taken in (SearchConfig::scout)

struct Root {
  std::vector<Particle> set;  // what is searched: thinned, heaviest first, same move list everywhere
  // SearchConfig::search_order 1: the set stands in sampling order instead, and this is each particle's
  // priority in it (weight / a uniform draw, falling).  Empty: heaviest first.
  std::vector<double> priority;
  std::vector<Move> moves;      // my moves, likeliest first when a root prior was given
  std::vector<Move> generated;  // the same moves in gen_moves order
  Color me = fow::WHITE;
  const MovePrior* prior = nullptr;
  double prior_floor = 0.0;
  const SearchConfig* config = nullptr;
  double caution = 0.0;  // config->caution, or 0 while a check on my king is suspected
  double center = 0.0;   // centipawns taken out of a score before it is squashed (SearchConfig::value_center)
};

bool same_moves(const Position& p, const std::vector<Move>& moves) {
  Move own[fow::MAX_MOVES];
  if (p.gen_moves(own) != int(moves.size())) return false;
  return std::equal(moves.begin(), moves.end(), own);
}

// My move attacks their king and they cannot see any of the attackers.
bool hidden_check(const Position& after, Color me) {
  const int king = after.king_square(~me);
  if (king == fow::NO_SQUARE) return false;
  const fow::Bitboard attackers = attackers_of(after, me, king);
  return attackers != 0 && !(attackers & after.visible_mask(~me));
}

// How far the opponent is taken to be unaware of the hidden check `move` gave (p before it, `after` after).
double trust_in(const SearchConfig& config, const Position& p, const Position& after, Move move, Color me) {
  if (config.trust_capture >= 0.0 && p.board[move.to] != 0) return config.trust_capture;
  if (config.trust_seen >= 0.0) {
    const bool checker = (attackers_of(after, me, after.king_square(~me)) & fow::square_bb(move.to)) != 0;
    if (checker && (p.visible_mask(~me) & fow::square_bb(move.from)) != 0) return config.trust_seen;
  }
  return config.trust;
}

// Centipawns I stand to win next move from the best piece of theirs (knight or better) that the
// opponent, to move in `after`, cannot know is attacked: every piece of mine that attacks it
// stands where they do not see, and taking it pays even if it is taken back.
int stalk_gain(const Position& after, Color me) {
  const Color them = ~me;
  const fow::Bitboard seen = after.visible_mask(them);
  int best = 0;
  for (fow::Bitboard targets = after.by_color[them] & ~(after.by_type[fow::PAWN] | after.by_type[fow::KING]); targets;) {
    const int sq = fow::pop_lsb(targets);
    fow::Bitboard attackers = attackers_of(after, me, sq);
    if (attackers == 0 || (attackers & seen) != 0) continue;
    int cheapest = kInfinity;  // a king that takes a guarded piece is lost: it never counts as cheap
    while (attackers) {
      const fow::PieceType type = fow::piece_type(after.board[fow::pop_lsb(attackers)]);
      if (type != fow::KING) cheapest = std::min(cheapest, kPieceValue[type]);
    }
    const int victim = kPieceValue[fow::piece_type(after.board[sq])];
    const bool guarded = after.attacked_by(them, sq);
    if (guarded && cheapest == kInfinity) continue;  // only my king attacks it
    best = std::max(best, guarded ? victim - cheapest : victim);
  }
  return best;
}

// The worst for me of their replies to `after` that check my king from where I will not see it,
// counting the chance (config.caution) that I leave the king there; 1 if there is no such reply.
double unseen_reply(const Root& root, const Position& after, int depth, Searcher& searcher) {
  const SearchConfig& config = *root.config;
  Move replies[fow::MAX_MOVES];
  const int count = after.gen_moves(replies);
  double worst = 1.0;
  for (int i = 0; i < count; ++i) {
    Position next = after;
    next.make(replies[i]);
    if (next.king_capturable() || !hidden_check(next, ~root.me)) continue;
    const int score = searcher.search(next, std::max(depth - 2, 0), -kInfinity, kInfinity, 2);
    if (searcher.stopped()) return 1.0;
    worst = std::min(worst, (1.0 - root.caution) * squash(score, config.value_scale, root.center) - root.caution);
  }
  return worst;
}

// What the opponent does in one particle when it cannot know what I played: its best move had I passed,
// and what it would see then.  Worked out once per particle and depth.
struct Unaware {
  bool known = false;
  Move reply;
  char view[65];
};

Unaware unaware_plan(const Root& root, const Position& p, int depth, Searcher& searcher) {
  Unaware plan;
  Position passed = p;
  passed.pass();
  if (passed.king_capturable()) return plan;  // my king is attacked: whatever I do, it is no secret that I must
  Move replies[fow::MAX_MOVES];
  const int count = passed.gen_moves(replies);
  int best = -kInfinity;
  for (int i = 0; i < count; ++i) {
    Position next = passed;
    next.make(replies[i]);
    // Their score is minus mine; a reply no better than the best so far need not be exact.
    const int score = next.king_capturable() ? -(kWin - 2) : -searcher.search(next, depth - 2, -kInfinity, -best, 2);
    if (searcher.stopped()) return plan;
    if (score > best) {
      best = score;
      plan.reply = replies[i];
    }
  }
  if (best == -kInfinity) return plan;
  passed.observation(~root.me, plan.view);
  plan.known = true;
  return plan;
}

// Utility for me of playing `move` in `p`, searched `depth` plies in all.
double value_of(const Root& root, const Position& p, Move move, int depth, Searcher& searcher,
                const Unaware* plan = nullptr) {
  const SearchConfig& config = *root.config;
  Position after = p;
  after.make(move);
  if (after.king_capturable()) return -1.0;  // the reply takes my king
  if (after.halfmove >= fow::FIFTY_MOVE_HALFMOVES) return squash(0, config.value_scale, root.center);
  if (!after.has_moves()) return 1.0;
  const bool trusting = config.trust > 0.0 || config.trust_capture > 0.0 || config.trust_seen > 0.0;
  const double trust = trusting && hidden_check(after, root.me) ? trust_in(config, p, after, move, root.me) : 0.0;
  if (!(trust > 0.0)) {
    double value = squash(-searcher.search(after, depth - 1, -kInfinity, kInfinity, 1), config.value_scale, root.center);
    if (plan != nullptr && plan->known && !searcher.stopped()) {
      char view[65];
      after.observation(~root.me, view);
      if (std::memcmp(view, plan->view, 64) == 0 && after.is_pseudo_legal(plan->reply)) {
        Position next = after;
        next.make(plan->reply);
        const int score = next.king_capturable() ? kWin - 2 : searcher.search(next, depth - 2, -kInfinity, kInfinity, 2);
        if (searcher.stopped()) return 0.0;
        const double blind = squash(score, config.value_scale, root.center);
        if (blind > value) value += std::min(config.unaware, 1.0) * (blind - value);
      }
    }
    return root.caution > 0.0 && !searcher.stopped() ? std::min(value, unseen_reply(root, after, depth, searcher))
                                                     : value;
  }

  Move replies[fow::MAX_MOVES];
  double probability[fow::MAX_MOVES];
  const int count = after.gen_moves(replies);
  move_probabilities(*root.prior, root.prior_floor, after, replies, count, probability);
  int minimax = kInfinity;
  double expectation = 0.0;
  for (int i = 0; i < count; ++i) {
    Position next = after;
    next.make(replies[i]);
    // A reply that leaves the king attacked lets me take it at once.
    const int score = next.king_capturable() ? kWin - 2 : searcher.search(next, depth - 2, -kInfinity, kInfinity, 2);
    if (searcher.stopped()) return 0.0;
    minimax = std::min(minimax, score);
    expectation += probability[i] * squash(score, config.value_scale, root.center);
  }
  return (1.0 - trust) * squash(minimax, config.value_scale, root.center) + trust * expectation;
}

struct DepthRun {
  int depth = 0;
  std::size_t stride = 1;                 // number of workers
  std::vector<double>* values = nullptr;  // particle-major, one value per root move
  std::vector<char>* done = nullptr;      // a particle's row is complete
  const std::vector<char>* active = nullptr;  // the root moves this depth searches; the others keep their values
};

// Worker `lane` takes every stride-th particle, heaviest first.  The split is
// the same at every depth, so a worker's table still holds what it learned
// about its particles one depth earlier.
void work(const Root& root, DepthRun& run, Searcher& searcher, std::size_t lane) {
  const std::size_t width = root.moves.size();
  for (std::size_t index = lane; index < root.set.size(); index += run.stride) {
    if (searcher.stopped()) return;
    double* row = run.values->data() + index * width;
    Unaware plan;
    if (root.config->unaware > 0.0 && run.depth >= 2) plan = unaware_plan(root, root.set[index].pos, run.depth, searcher);
    if (searcher.stopped()) return;
    for (std::size_t m = 0; m < width; ++m) {
      if (!(*run.active)[m]) continue;
      row[m] = value_of(root, root.set[index].pos, root.moves[m], run.depth, searcher, &plan);
      if (searcher.stopped()) return;
    }
    (*run.done)[index] = 1;
  }
}

std::size_t run_depth(const Root& root, int depth, std::vector<double>& values, std::vector<char>& done,
                      const std::vector<char>& active, std::vector<std::unique_ptr<Searcher>>& searchers) {
  DepthRun run;
  run.depth = depth;
  run.stride = searchers.size();
  run.values = &values;
  run.done = &done;
  run.active = &active;
  std::fill(done.begin(), done.end(), char(0));
  std::vector<std::thread> helpers;
  std::size_t started = 1;
  try {
    for (; started < searchers.size(); ++started)
      helpers.emplace_back([&root, &run, &searchers, started] { work(root, run, *searchers[started], started); });
  } catch (const std::system_error&) {
    // No more threads to be had (process limit): this thread does their share.
  }
  work(root, run, *searchers[0], 0);
  for (std::thread& helper : helpers) helper.join();
  for (std::size_t lane = started; lane < searchers.size(); ++lane) work(root, run, *searchers[lane], lane);
  return std::size_t(std::count(done.begin(), done.end(), char(1)));
}

// Weight of the particles in which each root move loses the king at once, or
// gives a hidden check; with `hang`, also the weighted material the reply wins
// (share of kMaxCaptureGain); with `stalk`, the weighted stalk_gain.  Returns the weight covered.
double scan_particle(const Particle& particle, const Root& root, std::vector<double>& loss,
                     std::vector<double>& hidden, std::vector<double>* hang = nullptr,
                     std::vector<double>* stalk = nullptr, std::vector<double>* hang_count = nullptr) {
  for (std::size_t m = 0; m < root.moves.size(); ++m) {
    Position after = particle.pos;
    after.make(root.moves[m]);
    if (hang != nullptr) {
      const int gain = capture_gain(after);
      (*hang)[m] += particle.weight * gain / kMaxCaptureGain;
      // The same without the weights, and how many particles have a piece's worth to be won: what the
      // belief holds possible, whatever it holds likely.
      if (hang_count != nullptr) {
        (*hang_count)[2 * m] += double(gain) / kMaxCaptureGain;
        (*hang_count)[2 * m + 1] += gain >= kPieceAtRisk ? 1.0 : 0.0;
      }
    }
    if (after.king_capturable()) {
      loss[m] += particle.weight;
      continue;
    }
    if (hidden_check(after, root.me)) hidden[m] += particle.weight;
    if (stalk != nullptr) (*stalk)[m] += particle.weight * stalk_gain(after, root.me);
  }
  return particle.weight;
}

void order_roots(Root& root, std::vector<double>& prior, const RootPrior* given) {
  prior.assign(root.moves.size(), 0.0);
  if (given == nullptr || given->moves.size() != given->probabilities.size()) return;
  double total = 0.0;
  for (std::size_t m = 0; m < root.moves.size(); ++m) {
    for (std::size_t i = 0; i < given->moves.size(); ++i) {
      const double p = given->probabilities[i];
      if (given->moves[i] == root.moves[m] && p > 0.0 && std::isfinite(p)) prior[m] = p;
    }
    total += prior[m];
  }
  if (!(total > 0.0)) return;
  std::vector<std::size_t> order(root.moves.size());
  for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return prior[a] > prior[b]; });
  std::vector<Move> moves;
  std::vector<double> sorted;
  for (const std::size_t index : order) {
    moves.push_back(root.moves[index]);
    sorted.push_back(prior[index] / total);
  }
  root.moves.swap(moves);
  prior.swap(sorted);
}

// Without any search result: prefer taking the most valuable piece.
double capture_hint(const Position& p, Move move) {
  const std::uint8_t victim = p.board[move.to];
  return victim == 0 ? 0.0 : 1e-3 * kPieceValue[fow::piece_type(victim)] / kPieceValue[fow::QUEEN];
}

// New values for the `active` moves, which become the contenders; the other moves keep theirs.
// Which particles count in a set whose depth may have been cut short, and for how much.  Heaviest first:
// every finished particle, by its weight.  In sampling order (SearchConfig::search_order 1) and with nothing
// to fall back on for the unfinished ones: the finished particles from the front on are a priority sample of
// the set -- they count, each raised to the priority of the first one left out if it is lighter, which
// makes their sum stand for the whole set (Duffield, Lund, Thorup, as particles.hpp).
struct Counted {
  std::size_t upto;   // particles before this index may count
  double floor;       // and none counts for less than this

  Counted(const Root& root, const std::vector<char>& done, bool fallback) : upto(root.set.size()), floor(0.0) {
    if (root.priority.empty() || fallback) return;
    const std::size_t first_left = std::size_t(std::find(done.begin(), done.end(), char(0)) - done.begin());
    if (first_left >= root.set.size()) return;
    upto = first_left;
    floor = root.priority[first_left];
  }
  double weight(const Root& root, std::size_t i) const { return std::max(root.set[i].weight, floor); }
};

void aggregate(const Root& root, const std::vector<double>& deep, const std::vector<char>& done,
               const std::vector<double>* shallow, const std::vector<char>& active, Decision& decision) {
  const std::size_t width = root.moves.size();
  const Counted counted(root, done, shallow != nullptr);
  double aversion = std::clamp(root.config->aversion, 0.0, kMaxAversion);
  if (aversion > 0.0 && root.config->aversion_slope != 0.0) {
    // The standing: the best plain mean among the moves in play, over the same particles.
    std::vector<double> mean(width, 0.0);
    double weight_sum = 0.0;
    for (std::size_t i = 0; i < counted.upto; ++i) {
      const std::vector<double>* source = done[i] ? &deep : shallow;
      if (source == nullptr) continue;
      const double* row = source->data() + i * width;
      for (std::size_t m = 0; m < width; ++m) mean[m] += counted.weight(root, i) * row[m];
      weight_sum += counted.weight(root, i);
    }
    double standing = -1.0;
    for (std::size_t m = 0; m < width; ++m)
      if (active[m] && weight_sum > 0.0) standing = std::max(standing, mean[m] / weight_sum);
    aversion *= std::clamp(1.0 + root.config->aversion_slope * standing, kMinAversionFactor, kMaxAversionFactor);
  }
  std::vector<double> sum(width, 0.0);
  double total = 0.0;
  decision.particles_used = 0;
  for (std::size_t i = 0; i < counted.upto; ++i) {
    const std::vector<double>* source = done[i] ? &deep : shallow;
    if (source == nullptr) continue;
    const double weight = counted.weight(root, i);
    const double* row = source->data() + i * width;
    if (aversion > 0.0) {  // values lie in [-1, 1]: the exponentials cannot overflow
      for (std::size_t m = 0; m < width; ++m) sum[m] += weight * std::exp(-aversion * row[m]);
    } else {
      for (std::size_t m = 0; m < width; ++m) sum[m] += weight * row[m];
    }
    total += weight;
    ++decision.particles_used;
  }
  if (!(total > 0.0)) return;
  for (std::size_t m = 0; m < width; ++m) {
    decision.moves[m].contender = active[m] != 0;
    if (active[m]) decision.moves[m].value = aversion > 0.0 ? -std::log(sum[m] / total) / aversion : sum[m] / total;
  }
}

// risk_rule 2: the loss the outside estimate sees beyond the particles', taken off the score at
// risk_strength per unit of probability.  Not scaled by (1 + value): the value of a bad position
// comes from an opponent who sees everything, and against a real one staying alive is worth more.
double unseen_loss(const SearchConfig& config, const RootMove& move) {
  if (config.risk_rule != 2 || !(config.risk_strength > 0.0) || move.outside_risk < 0.0) return 0.0;
  return config.risk_strength * std::max(0.0, move.outside_risk - move.p_immediate_loss);
}

// The same for pieces: the material the outside estimate expects the reply to win beyond what
// the particles expect, as utility.
double unseen_hang(const SearchConfig& config, const RootMove& move) {
  if (!(config.hang_strength > 0.0) || move.outside_hang < 0.0) return 0.0;
  const double beyond = move.outside_hang - move.p_hang;
  return config.hang_strength * (config.hang_rule == 1 ? beyond : std::max(0.0, beyond)) * kMaxCaptureGain /
         config.value_scale;
}

// Fills in every move's p_loss and returns the smallest.
double settle_losses(const SearchConfig& config, Decision& decision) {
  double least = 2.0;
  for (RootMove& move : decision.moves) {
    move.p_loss = move.p_immediate_loss;
    if (config.risk_strength > 0.0 && move.outside_risk >= 0.0 && config.risk_rule != 2) {
      const double outside = config.risk_strength * move.outside_risk;
      move.p_loss = config.risk_rule == 1 ? std::max(move.p_immediate_loss, outside)
                                          : (1.0 - config.risk_strength) * move.p_immediate_loss + outside;
    }
    least = std::min(least, move.p_loss);
  }
  return least;
}

// SearchConfig::hang_possible, or the queen's own weight for a move of the queen.
double possible_weight(const SearchConfig& config, const RootMove& move) {
  const double weight = move.moves_queen && config.hang_possible_queen >= 0.0 ? config.hang_possible_queen : config.hang_possible;
  return weight > 0.0 ? weight : 0.0;  // also maps NaN to 0
}

bool allowed(const SearchConfig& config, const RootMove& move, double least) {
  return config.loss_rule == 0 || move.p_loss <= least + config.loss_tolerance;
}

// prior_fade: how much of the prior bonus is left at the standing, the best value among the moves
// the choice is made from (`chosen_from` says which those are).
template <typename ChosenFrom>
double prior_room(const SearchConfig& config, const Decision& decision, double least, ChosenFrom chosen_from) {
  const double fade = std::clamp(config.prior_fade, 0.0, 1.0);
  if (!(fade > 0.0)) return 1.0;  // also for NaN
  double standing = -1.0;
  bool any = false;
  for (std::size_t m = 0; m < decision.moves.size(); ++m) {
    if (!chosen_from(m) || !allowed(config, decision.moves[m], least)) continue;
    standing = std::max(standing, decision.moves[m].value);
    any = true;
  }
  if (!any) return 1.0;
  standing = std::clamp(standing, -1.0, 1.0);
  return 1.0 - fade * standing * standing;
}

// What the final choice maximises among the allowed moves; `room` is prior_room's share of the prior bonus.
double score_of(const SearchConfig& config, const RootMove& move, double room) {
  double share = config.repetition_draw > 0.0 ? std::min(config.repetition_draw, 1.0) : 0.0;  // also maps NaN to 0
  if (config.repetition_draw_from > 0.0)  // nothing below that distance from 0, the full share at +-1
    share *= config.repetition_draw_from < 1.0
                 ? std::clamp((std::abs(move.value) - config.repetition_draw_from) / (1.0 - config.repetition_draw_from), 0.0, 1.0)
                 : 0.0;
  const double drawn = std::min(share * move.repeats, 1.0);
  return move.value * (1.0 - drawn) + room * config.prior_bonus * move.prior -
         config.repetition_penalty * move.repeats - unseen_loss(config, move) - unseen_hang(config, move) -
         std::max(0.0, config.hang_aversion) * move.p_hang - possible_weight(config, move) * move.p_hang_any +
         std::max(0.0, config.stalk_strength) * move.stalk / config.value_scale + std::max(0.0, config.scout) * move.scout +
         std::max(0.0, config.expect) * move.expect - std::max(0.0, config.blind) * move.blind;
}

void pick(const SearchConfig& config, Decision& decision) {
  const double least = settle_losses(config, decision);
  const double room =
      prior_room(config, decision, least, [&](std::size_t m) { return decision.moves[m].contender; });
  for (RootMove& move : decision.moves) move.score = score_of(config, move, room);
  double best = -1e9;
  for (std::size_t m = 0; m < decision.moves.size(); ++m) {
    const RootMove& move = decision.moves[m];
    if (!move.contender || !allowed(config, move, least)) continue;
    const double score = move.score;
    if (score > best) {
      best = score;
      decision.best_index = int(m);
    }
  }
  if (decision.best_index < 0) {  // cannot happen: the contenders are allowed moves; never leave without a move
    for (std::size_t m = 0; m < decision.moves.size(); ++m)
      if (decision.best_index < 0 || decision.moves[m].p_loss < decision.moves[std::size_t(decision.best_index)].p_loss)
        decision.best_index = int(m);
  }
  decision.best = decision.moves[std::size_t(decision.best_index)].move;
  decision.valid = true;
}

// Leaves `active` on the config.finalists best allowed moves among those active now (no change
// if there are no more than that).  Returns how many stay active.
std::size_t narrow(const SearchConfig& config, Decision& decision, std::vector<char>& active) {
  const double least = settle_losses(config, decision);
  std::vector<std::size_t> order;
  for (std::size_t m = 0; m < active.size(); ++m)
    if (active[m] && allowed(config, decision.moves[m], least)) order.push_back(m);
  const std::size_t keep = std::size_t(std::max(config.finalists, 1));
  if (order.size() > keep) {
    const double room = prior_room(config, decision, least, [&](std::size_t m) { return active[m] != 0; });
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      return score_of(config, decision.moves[a], room) > score_of(config, decision.moves[b], room);
    });
    order.resize(keep);
  }
  if (order.empty()) return std::size_t(std::count(active.begin(), active.end(), char(1)));
  std::fill(active.begin(), active.end(), char(0));
  for (const std::size_t m : order) active[m] = 1;
  return order.size();
}

// What the likely replies to `move` leave me above the best reply, in utility: the sum over the
// model's likeliest replies of P(reply) * (value after it - value after the best reply), both searched
// to the same horizon (`depth` plies after the reply).  0 once the searcher has stopped.
double reply_gain(const Root& root, const Position& p, Move move, int depth, const MovePrior& model, Searcher& searcher) {
  const SearchConfig& config = *root.config;
  Position after = p;
  after.make(move);
  if (after.king_capturable() || !after.has_moves()) return 0.0;
  Move replies[fow::MAX_MOVES];
  float weight[fow::MAX_MOVES];
  const int count = after.gen_moves(replies);
  model.weights(after, replies, count, weight);
  double total = 0.0;
  int order[fow::MAX_MOVES];
  for (int i = 0; i < count; ++i) {
    if (!(weight[i] > 0.0f)) weight[i] = 0.0f;  // also NaN
    total += double(weight[i]);
    order[i] = i;
  }
  if (!(total > 0.0)) return 0.0;
  const int looked = std::min(count, std::max(1, config.expect_replies));
  std::partial_sort(order, order + looked, order + count, [&weight](int a, int b) { return weight[a] > weight[b]; });
  const double best_reply = squash(-searcher.search(after, depth + 1, -kInfinity, kInfinity, 1), config.value_scale, root.center);
  if (searcher.stopped()) return 0.0;
  double gain = 0.0;
  for (int j = 0; j < looked; ++j) {
    Position next = after;
    next.make(replies[order[j]]);
    // A reply that leaves the king attacked lets me take it at once.
    const int score = next.king_capturable() ? kWin - 2 : searcher.search(next, depth, -kInfinity, kInfinity, 2);
    if (searcher.stopped()) return 0.0;
    const double value = squash(score, config.value_scale, root.center);
    if (value > best_reply) gain += double(weight[order[j]]) / total * (value - best_reply);
  }
  return gain;
}

// SearchConfig::expect: fills RootMove::expect for the best few allowed moves, on the heaviest particles,
// until `deadline`.  The same particles for every move, or nothing.
void expect_replies(const Root& root, Decision& decision, double deadline, TranspositionTable* table) {
  const SearchConfig& config = *root.config;
  const MovePrior* model = config.reply_model.get();
  if (!(config.expect > 0.0) || model == nullptr || decision.depth < 1 || root.set.empty()) return;
  const double least = settle_losses(config, decision);
  const double room = prior_room(config, decision, least, [&](std::size_t m) { return decision.moves[m].contender; });
  std::vector<std::size_t> order;
  for (std::size_t m = 0; m < decision.moves.size(); ++m)
    if (decision.moves[m].contender && allowed(config, decision.moves[m], least)) order.push_back(m);
  if (order.size() < 2) return;  // nothing to choose between
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return score_of(config, decision.moves[a], room) > score_of(config, decision.moves[b], room);
  });
  order.resize(std::min(order.size(), std::size_t(std::max(2, config.expect_moves))));
  std::atomic<bool> stop{false};
  Searcher searcher(stop, deadline, 0, table, Pruning{config.null_reduction, config.late_reduction});
  const int depth = std::clamp(config.expect_depth, 0, 4);
  const std::size_t limit = std::min(root.set.size(), std::size_t(std::max(1, config.expect_particles)));
  std::vector<double> gain(order.size(), 0.0), row(order.size(), 0.0);
  double covered = 0.0;
  std::size_t finished = 0;
  for (std::size_t i = 0; i < limit; ++i) {
    bool whole = true;
    for (std::size_t k = 0; k < order.size() && whole; ++k) {
      row[k] = reply_gain(root, root.set[i].pos, decision.moves[order[k]].move, depth, *model, searcher);
      whole = !searcher.stopped();
    }
    if (!whole) break;
    for (std::size_t k = 0; k < order.size(); ++k) gain[k] += root.set[i].weight * row[k];
    covered += root.set[i].weight;
    ++finished;
  }
  decision.nodes += searcher.nodes();
  if (!(covered > 0.0) || (finished < limit && finished < kExpectFloor)) return;  // too little to go by
  for (std::size_t k = 0; k < order.size(); ++k) decision.moves[order[k]].expect = gain[k] / covered;
}

// What their replies to `move` that I would not see threaten, in utility: the sum, over the quiet replies
// to a square outside my view that newly attack a knight, bishop, rook or queen of mine and leave my king
// alone, of P(reply) * surprise * (value if I answer - value if I pass and they move again), both searched
// `depth` plies; surprise is (1 - q)^blind_surprise with q the reply's share among all their quiet replies
// outside my view.  0 once the searcher has stopped.
double hidden_threat(const Root& root, const Position& p, Move move, int depth, const MovePrior& model, Searcher& searcher) {
  const SearchConfig& config = *root.config;
  const Color me = root.me, them = ~me;
  Position after = p;
  after.make(move);
  if (after.king_capturable() || !after.has_moves()) return 0.0;
  Move replies[fow::MAX_MOVES];
  float weight[fow::MAX_MOVES];
  const int count = after.gen_moves(replies);
  model.weights(after, replies, count, weight);
  const fow::Bitboard valued = after.by_color[me] & ~(after.by_type[fow::PAWN] | after.by_type[fow::KING]);
  double total = 0.0, unseen = 0.0;
  int threats[fow::MAX_MOVES];
  int found = 0;
  for (int i = 0; i < count; ++i) {
    if (!(weight[i] > 0.0f)) weight[i] = 0.0f;  // also NaN
    total += double(weight[i]);
    const Move reply = replies[i];
    if (weight[i] == 0.0f || after.board[reply.to] != 0) continue;  // losing a piece is something I notice
    Position next = after;
    next.make(reply);
    const fow::Bitboard arrived = fow::square_bb(reply.to);
    if (next.board[reply.to] == 0 || (next.visible_mask(me) & arrived) != 0) continue;  // in my view
    unseen += double(weight[i]);
    if (next.king_capturable()) continue;  // it gave its king away
    const int king = next.king_square(me);
    if (king == fow::NO_SQUARE || attackers_of(next, them, king) != 0) continue;  // a check: the king's terms have it
    bool fresh = false;  // a piece of mine it attacks from there and did not attack from where it stood
    for (fow::Bitboard targets = valued; targets && !fresh;) {
      const int sq = fow::pop_lsb(targets);
      fresh = (attackers_of(next, them, sq) & arrived) != 0 && (attackers_of(after, them, sq) & fow::square_bb(reply.from)) == 0;
    }
    if (fresh) threats[found++] = i;
  }
  if (!(total > 0.0)) return 0.0;
  const double power = std::max(0.0, config.blind_surprise);
  double threat = 0.0;
  for (int j = 0; j < found; ++j) {
    const int i = threats[j];
    const double surprise = power > 0.0 ? std::pow(std::max(0.0, 1.0 - double(weight[i]) / unseen), power) : 1.0;
    if (!(surprise > 0.0)) continue;
    Position next = after;
    next.make(replies[i]);
    const double answered = squash(searcher.search(next, depth, -kInfinity, kInfinity, 2), config.value_scale, root.center);
    if (searcher.stopped()) return 0.0;
    Position passed = next;
    passed.pass();
    const double ignored = squash(-searcher.search(passed, depth, -kInfinity, kInfinity, 3), config.value_scale, root.center);
    if (searcher.stopped()) return 0.0;
    if (answered > ignored) threat += double(weight[i]) / total * surprise * (answered - ignored);
  }
  return threat;
}

// SearchConfig::blind: fills RootMove::blind for the best few allowed moves, on the heaviest particles,
// until `deadline`.  The same particles for every move, or nothing; a move not looked at is given the
// largest figure found, so that it cannot pass the others for not having been looked at.
void blind_replies(const Root& root, Decision& decision, double deadline, TranspositionTable* table) {
  const SearchConfig& config = *root.config;
  const MovePrior* model = config.reply_model.get();
  if (!(config.blind > 0.0) || model == nullptr || decision.depth < 1 || root.set.empty()) return;
  const double least = settle_losses(config, decision);
  const double room = prior_room(config, decision, least, [&](std::size_t m) { return decision.moves[m].contender; });
  std::vector<std::size_t> order;
  for (std::size_t m = 0; m < decision.moves.size(); ++m)
    if (decision.moves[m].contender && allowed(config, decision.moves[m], least)) order.push_back(m);
  if (order.size() < 2) return;  // nothing to choose between
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return score_of(config, decision.moves[a], room) > score_of(config, decision.moves[b], room);
  });
  order.resize(std::min(order.size(), std::size_t(std::max(2, config.blind_moves))));
  std::atomic<bool> stop{false};
  Searcher searcher(stop, deadline, 0, table, Pruning{config.null_reduction, config.late_reduction});
  const int depth = std::clamp(config.blind_depth, 0, 4);
  const std::size_t limit = std::min(root.set.size(), std::size_t(std::max(1, config.blind_particles)));
  std::vector<double> threat(order.size(), 0.0), row(order.size(), 0.0);
  double covered = 0.0;
  std::size_t finished = 0;
  for (std::size_t i = 0; i < limit; ++i) {
    bool whole = true;
    for (std::size_t k = 0; k < order.size() && whole; ++k) {
      row[k] = hidden_threat(root, root.set[i].pos, decision.moves[order[k]].move, depth, *model, searcher);
      whole = !searcher.stopped();
    }
    if (!whole) break;
    for (std::size_t k = 0; k < order.size(); ++k) threat[k] += root.set[i].weight * row[k];
    covered += root.set[i].weight;
    ++finished;
  }
  decision.nodes += searcher.nodes();
  if (!(covered > 0.0) || (finished < limit && finished < kExpectFloor)) return;  // too little to go by
  double largest = 0.0;
  for (std::size_t k = 0; k < order.size(); ++k) largest = std::max(largest, threat[k] / covered);
  for (RootMove& move : decision.moves) move.blind = largest;
  for (std::size_t k = 0; k < order.size(); ++k) decision.moves[order[k]].blind = threat[k] / covered;
}

// SearchConfig::solve: the best few allowed moves get the value of the three-ply game on a sample of the
// particles (solve.hpp), worked out before `deadline`, and become the moves the choice is made among.
// Nothing changes if the game is not ready in time.
void solve_finalists(const Root& root, Decision& decision, double deadline, const SearchMemory& tables) {
  const SearchConfig& config = *root.config;
  if (!(config.solve > 0.0) || decision.depth < 1 || root.set.empty()) return;
  const double least = settle_losses(config, decision);
  const double room = prior_room(config, decision, least, [&](std::size_t m) { return decision.moves[m].contender; });
  std::vector<std::size_t> order;
  for (std::size_t m = 0; m < decision.moves.size(); ++m)
    if (decision.moves[m].contender && allowed(config, decision.moves[m], least)) order.push_back(m);
  if (order.size() < 2) return;  // nothing to choose between
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return score_of(config, decision.moves[a], room) > score_of(config, decision.moves[b], room);
  });
  order.resize(std::min(order.size(), std::size_t(std::max(2, config.solve_moves))));
  std::vector<Move> moves;
  for (const std::size_t m : order) moves.push_back(decision.moves[m].move);
  SolveConfig solving;
  solving.particles = config.solve_particles;
  solving.depth = std::clamp(config.solve_depth, 0, 8);
  solving.answers = config.solve_answers;
  solving.replies = config.solve_replies;
  solving.iterations = config.solve_iterations;
  solving.threads = config.threads;
  solving.model_share = config.solve_model;
  solving.model_floor = root.prior_floor;
  solving.aversion = config.solve_aversion >= 0.0 ? config.solve_aversion : config.aversion;
  solving.tremble = config.solve_tremble;
  solving.value_scale = config.value_scale;
  solving.pruning = Pruning{config.null_reduction, config.late_reduction};
  solving.seed = config.seed;
  std::vector<TranspositionTable*> lent;
  for (const auto& table : tables.tables) lent.push_back(table.get());
  // My strategy in that game is learned on what the choice will be made on: the value from the search
  // above, corrected by what the hiding is worth, with what the final choice adds to it.
  const double share = std::min(config.solve, 1.0);
  SolveSettings settings;
  settings.blend = share;
  for (const std::size_t m : order) {
    RootMove valueless = decision.moves[m];
    valueless.value = 0.0;
    settings.bonus.push_back(score_of(config, valueless, room));
    settings.base.push_back(decision.moves[m].value);
  }
  Solution solution;
  const bool solved = solve_roots(root.set, moves, root.me, config.reply_model.get(), solving, settings, deadline, lent, solution, decision.solve);
  decision.nodes += decision.solve.search_nodes;
  if (!solved) return;
  const double favourite = *std::max_element(solution.strategy.begin(), solution.strategy.end());
  const double support = std::clamp(config.solve_support, 0.0, 1.0);
  for (RootMove& move : decision.moves) move.contender = false;
  for (std::size_t k = 0; k < order.size(); ++k) {
    RootMove& move = decision.moves[order[k]];
    move.solved = solution.value[k];
    move.solved_open = solution.open[k];
    move.solved_share = solution.strategy[k];
    move.value += share * (solution.value[k] - solution.open[k]);
    // Two moves they cannot tell apart are worth about the same in that game however much one of them
    // risks: the risk is covered by my playing the other most of the time.  So the moves my strategy
    // plays often are the ones to choose from, not whichever has the highest value.
    move.contender = solution.strategy[k] >= support * favourite;
  }
}

}  // namespace

double squash(int score, double scale, double center) {
  if (score >= kWinBound) return 1.0 - kWinStep * (kWin - score);
  if (score <= -kWinBound) return -1.0 + kWinStep * (kWin + score);
  return kMaxMaterialUtility * std::tanh((double(score) - center) / scale);
}

std::uint64_t own_placement_key(const Position& p, Color side) {
  std::uint64_t key = 0x9E3779B97F4A7C15ULL;
  for (fow::Bitboard b = p.by_color[side]; b;) {
    const int sq = fow::pop_lsb(b);
    std::uint64_t z = std::uint64_t(sq) * 8 + fow::piece_type(p.board[sq]) + 1;  // one mixed word per (square, piece)
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    key ^= z ^ (z >> 31);
  }
  return key;
}

Decision choose(const std::vector<Particle>& particles, Color me, const MovePrior& prior, double prior_floor,
                const SearchConfig& given, const RootPrior* root_prior, const std::vector<std::uint64_t>* own_history,
                SearchMemory* memory, const RootRisk* root_risk, const RootHang* root_hang) {
  const double started = steady_seconds();
  SearchConfig config = given;  // the settings in force for this move: some depend on the standing (below)
  // With a look at the likely replies to come (expect), the search proper keeps that share of the budget for it.
  const bool expecting = config.expect > 0.0 && config.reply_model != nullptr;
  // And with a look at the replies I would not see (blind), that share as well.
  const bool wary = config.blind > 0.0 && config.reply_model != nullptr;
  const double budget = std::max(0.0, config.budget_seconds);
  // And with the best moves played out as a game of hidden information (solve), that share too.
  const bool solving = config.solve > 0.0;
  const double expect_share = expecting ? std::clamp(config.expect_share, 0.0, 0.5) : 0.0;
  const double blind_share = wary ? std::clamp(config.blind_share, 0.0, 0.4) : 0.0;
  const double solve_share = solving ? std::clamp(config.solve_share, 0.0, 0.8) : 0.0;
  const double kept = std::min(expect_share + blind_share + solve_share, 0.9);
  const double deadline = started + budget * (1.0 - kept);
  set_exposure_scale(config.exposure_scale);
  set_eval_weights(config.eval_weights.get());
  const bool few = config.net_max_particles <= 0 || particles.size() <= std::size_t(config.net_max_particles);
  const EvalNet* net = config.eval_weights == nullptr ? nullptr : few ? config.eval_net.get() : config.eval_net_heavy.get();
  set_eval_net(net);
  set_eval_net_margin(config.net_margin);
  Decision decision;
  decision.particles_total = int(particles.size());
  if (particles.empty()) return decision;

  Root root;
  root.me = me;
  root.prior = &prior;
  root.prior_floor = prior_floor;
  root.config = &config;
  {
    Move moves[fow::MAX_MOVES];
    const int count = particles.front().pos.gen_moves(moves);
    if (count == 0 || particles.front().pos.side_to_move() != me) return decision;
    root.moves.assign(moves, moves + count);
    root.generated = root.moves;
  }
  std::vector<double> root_priors;
  order_roots(root, root_priors, root_prior);
  const std::size_t width = root.moves.size();
  decision.moves.resize(width);
  for (std::size_t m = 0; m < width; ++m) {
    decision.moves[m].move = root.moves[m];
    decision.moves[m].prior = root_priors[m];
    decision.moves[m].moves_queen = fow::piece_type(particles.front().pos.board[root.moves[m].from]) == fow::QUEEN;
    if (root_risk != nullptr && root_risk->moves.size() == root_risk->probabilities.size()) {
      for (std::size_t i = 0; i < root_risk->moves.size(); ++i) {
        if (root_risk->moves[i] == root.moves[m]) decision.moves[m].outside_risk = root_risk->probabilities[i];
      }
    }
    if (root_hang != nullptr && root_hang->moves.size() == root_hang->probabilities.size()) {
      for (std::size_t i = 0; i < root_hang->moves.size(); ++i) {
        if (root_hang->moves[i] == root.moves[m]) decision.moves[m].outside_hang = root_hang->probabilities[i];
      }
    }
    decision.moves[m].value = capture_hint(particles.front().pos, root.moves[m]);
    if (own_history != nullptr && !own_history->empty()) {
      Position after = particles.front().pos;
      after.make(root.moves[m]);
      const std::uint64_t key = own_placement_key(after, me);
      const auto seen = std::count(own_history->begin(), own_history->end(), key);
      decision.moves[m].repeats = int(std::min<std::ptrdiff_t>(seen, kMaxRepeats));
    }
  }

  if (config.caution > 0.0) {
    double attacked = 0.0, total = 0.0;
    for (const Particle& particle : particles) {
      const int king = particle.pos.king_square(me);
      total += particle.weight;
      if (king != fow::NO_SQUARE && particle.pos.attacked_by(~me, king)) attacked += particle.weight;
    }
    if (total > 0.0 && attacked / total < config.caution_check_mass) root.caution = config.caution;
  }

  // The search set: thinned if the belief is larger, heaviest first.
  root.set = particles;
  if (config.max_search_particles > 0 && root.set.size() > std::size_t(config.max_search_particles)) {
    Rng rng(config.seed, 0x5EA2C4ULL + particles.size());
    thin(root.set, std::size_t(config.max_search_particles), rng);
  }
  // Every particle that reproduces my observation has my move list; anything
  // else (only possible after an inconsistent rebuild) cannot be searched.
  const auto mismatch = [&root](const Particle& particle) {
    return particle.pos.side_to_move() != root.me || !same_moves(particle.pos, root.generated);
  };
  const std::size_t before = root.set.size();
  root.set.erase(std::remove_if(root.set.begin(), root.set.end(), mismatch), root.set.end());
  decision.mismatched = int(before - root.set.size());
  if (root.set.empty()) root.set.push_back({particles.front().pos, 1.0});  // the particle the moves came from
  if (config.search_order == 1) {
    // Sampling order: by weight over a uniform draw, falling.  The first k particles of it are a priority
    // sample of the set for every k, so a depth cut short anywhere stands on a fair sample (see Counted).
    Rng rng(config.seed, 0x0D3A11ULL + particles.size());
    std::vector<std::pair<double, std::size_t>> keyed(root.set.size());
    for (std::size_t i = 0; i < root.set.size(); ++i) keyed[i] = {root.set[i].weight / rng.uniform_open(), i};
    std::stable_sort(keyed.begin(), keyed.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<Particle> ordered;
    ordered.reserve(root.set.size());
    for (const auto& entry : keyed) {
      ordered.push_back(root.set[entry.second]);
      root.priority.push_back(entry.first);
    }
    root.set.swap(ordered);
  } else {
    std::stable_sort(root.set.begin(), root.set.end(),
                     [](const Particle& a, const Particle& b) { return a.weight > b.weight; });
  }
#ifdef FOW_SEARCH_DEBUG
  if (decision.mismatched != 0) {
    std::fprintf(stderr, "[fowsearch] %d particles disagree about the root moves\n", decision.mismatched);
    std::abort();
  }
#endif
  decision.particles_searched = int(root.set.size());
  {
    // The standing: what the evaluation makes of the position before I move, over the search set.
    double sum = 0.0, weight = 0.0;
    for (const Particle& particle : root.set) {
      sum += particle.weight * evaluate(particle.pos);
      weight += particle.weight;
    }
    const double standing = weight > 0.0 ? sum / weight : 0.0;
    decision.standing = int(std::lround(standing));
    const double beyond = std::max(0.0, std::abs(standing) - std::max(0.0, config.value_center_from));
    root.center = std::clamp(config.value_center, 0.0, 1.0) * std::copysign(beyond, standing);
    const Position& likeliest = root.set.front().pos;
    for (int type = fow::PAWN; type <= fow::QUEEN; ++type)
      decision.material += kPieceValue[type] * (fow::popcount(likeliest.pieces(me, fow::PieceType(type))) -
                                                fow::popcount(likeliest.pieces(~me, fow::PieceType(type))));
    if (standing < config.hang_from || decision.material < config.hang_from_material) {  // not far enough ahead for caution to pay
      config.hang_aversion = 0.0;
      config.hang_possible = 0.0;
      config.hang_possible_queen = -1.0;
    }
  }

  // Immediate-loss and hidden-check weights: the search set always (at least
  // its first particle), the whole belief instead if that fits early on.
  std::vector<double> loss(width, 0.0), hidden(width, 0.0), hang(width, 0.0), stalk(width, 0.0), hang_count(2 * width, 0.0);
  std::size_t scanned = 0;
  // The particles' estimate of the material at risk is taken from the search set only (it is
  // the dearer of the three), and only when it is used: by hang_aversion, or to compare an
  // outside estimate with.
  const bool hanging = (config.hang_strength > 0.0 && root_hang != nullptr && !root_hang->moves.empty()) || config.hang_aversion > 0.0 ||
                       config.hang_possible > 0.0 || config.hang_possible_queen > 0.0;
  const bool stalking = config.stalk_strength > 0.0;
  double covered = 0.0, set_weight = 0.0;
  for (const Particle& particle : root.set) set_weight += particle.weight;
  for (std::size_t i = 0; i < root.set.size(); ++i) {
    if (i > 0 && i % kClockStride == 0 && steady_seconds() >= deadline) break;
    covered += scan_particle(root.set[i], root, loss, hidden, hanging ? &hang : nullptr, stalking ? &stalk : nullptr,
                             hanging ? &hang_count : nullptr);
    ++scanned;
  }
  decision.loss_coverage = set_weight > 0.0 ? covered / set_weight : 0.0;
  for (std::size_t m = 0; m < width; ++m) {
    decision.moves[m].p_hang = covered > 0.0 ? hang[m] / covered : 0.0;
    decision.moves[m].p_hang_flat = scanned > 0 ? hang_count[2 * m] / double(scanned) : 0.0;
    decision.moves[m].p_hang_any = scanned > 0 ? hang_count[2 * m + 1] / double(scanned) : 0.0;
    decision.moves[m].stalk = covered > 0.0 ? stalk[m] / covered : 0.0;
  }
  if (config.scout > 0.0 && root.set.size() > 1) {
    // What each move would show me: my view after it in the first particles of the search set, and
    // the entropy of that view under their weights.
    const std::size_t sample = std::min(root.set.size(), kScoutParticles);
    std::vector<std::pair<std::uint64_t, double>> views(sample);
    double total = 0.0;
    for (std::size_t i = 0; i < sample; ++i) total += root.set[i].weight;
    double least = std::numeric_limits<double>::infinity();
    for (std::size_t m = 0; m < width && total > 0.0; ++m) {
      for (std::size_t i = 0; i < sample; ++i) {
        Position after = root.set[i].pos;
        after.make(root.moves[m]);
        char view[65];
        after.observation(me, view);
        std::uint64_t key = 0xCBF29CE484222325ULL;  // FNV-1a over the 64 squares
        for (int sq = 0; sq < 64; ++sq) key = (key ^ std::uint8_t(view[sq])) * 0x100000001B3ULL;
        views[i] = {key, root.set[i].weight};
      }
      std::sort(views.begin(), views.end());
      double entropy = 0.0, run = 0.0;
      for (std::size_t i = 0; i < sample; ++i) {
        run += views[i].second;
        if (i + 1 == sample || views[i + 1].first != views[i].first) {
          if (run > 0.0) entropy -= run / total * std::log(run / total);
          run = 0.0;
        }
      }
      decision.moves[m].scout = entropy;
      least = std::min(least, entropy);
    }
    if (total > 0.0)
      for (std::size_t m = 0; m < width; ++m) decision.moves[m].scout -= least;
  }
  if (root.set.size() < particles.size() - std::size_t(decision.mismatched) && decision.loss_coverage >= 1.0) {
    const double limit = started + kLossPassShare * config.budget_seconds;
    std::vector<double> full_loss(width, 0.0), full_hidden(width, 0.0);
    double full = 0.0;
    bool complete = true;
    for (std::size_t i = 0; i < particles.size(); ++i) {
      if (i % kClockStride == 0 && steady_seconds() >= limit) {
        complete = false;
        break;
      }
      if (i > 0 && mismatch(particles[i])) continue;
      full += scan_particle(particles[i], root, full_loss, full_hidden);
    }
    if (complete && full > 0.0) {
      loss.swap(full_loss);
      hidden.swap(full_hidden);
      covered = full;
    }
  }
  for (std::size_t m = 0; m < width; ++m) {
    decision.moves[m].p_immediate_loss = covered > 0.0 ? loss[m] / covered : 0.0;
    decision.moves[m].p_hidden_check = covered > 0.0 ? hidden[m] / covered : 0.0;
  }

  if (width > 1) {
    const int threads = std::max(1, std::min({config.threads, kMaxThreads, int(root.set.size())}));
    std::atomic<bool> stop{false};
    std::vector<std::unique_ptr<Searcher>> searchers;
    const std::uint64_t node_share = config.max_nodes == 0 ? 0 : std::max<std::uint64_t>(1, config.max_nodes / std::uint64_t(threads));
    // One table per worker, kept in `memory` between calls when the caller has one.
    SearchMemory local;
    SearchMemory& tables = memory != nullptr ? *memory : local;
    if (config.tt_megabytes <= 0 || tables.scored_by != net) tables.tables.clear();  // scored by another evaluation
    tables.scored_by = net;
    const std::size_t megabytes = std::size_t(std::max(0, std::min(config.tt_megabytes, kMaxTableMegabytes)));
    for (int t = 0; t < threads; ++t) {
      TranspositionTable* table = nullptr;
      if (megabytes > 0) {
        if (tables.tables.size() <= std::size_t(t)) tables.tables.emplace_back();
        std::unique_ptr<TranspositionTable>& slot = tables.tables[std::size_t(t)];
        if (slot == nullptr || slot->buckets() != TranspositionTable::buckets_for(megabytes))
          slot = std::make_unique<TranspositionTable>(megabytes);
        slot->new_search();
        table = slot.get();
      }
      searchers.push_back(std::make_unique<Searcher>(stop, deadline, node_share, table,
                                                     Pruning{config.null_reduction, config.late_reduction}));
    }
    std::vector<double> current(root.set.size() * width, 0.0), complete;
    std::vector<char> done(root.set.size(), 0), active(width, 1);
    std::size_t searched = width;  // root moves in the depth just run
    double last_seconds = 0.0, growth = kFirstGrowth;
    for (int depth = 1; depth <= config.max_depth; ++depth) {
      // The depth before this one may have had more moves to search than this one will.
      std::vector<char> next = active;
      const std::size_t next_count =
          config.finalists > 0 && depth > kFinalistsFromDepth ? narrow(config, decision, next) : searched;
      const double depth_started = steady_seconds();
      const double share = double(next_count) / double(searched);
      const double needed = depth == 1 ? 0.0 : config.start_fraction * last_seconds * growth * share;
      // A depth up to deepen_until is started even when it is not expected to fit: the heaviest particles
      // come first, and what it finishes of them may be enough (see below).
      const bool reaching = config.deepen_fraction > 0.0 && depth <= config.deepen_until;
      if (depth_started + needed >= deadline && !(reaching && depth_started + kDeepenMinSeconds < deadline)) break;
      active.swap(next);
      decision.deepest_started = depth;
      const std::size_t finished = run_depth(root, depth, current, done, active, searchers);
      decision.depth_seconds.push_back(steady_seconds() - depth_started);
      if (finished == root.set.size()) {
        aggregate(root, current, done, nullptr, active, decision);
        decision.depth = depth;
        complete = current;
      } else {
        if (depth == 1 && finished > 0) {
          aggregate(root, current, done, nullptr, active, decision);
          decision.depth = 1;
        } else if (depth > 1 && reaching &&
                   double(finished) >= std::max(double(kDeepenFloor), config.deepen_fraction * double(root.set.size()))) {
          aggregate(root, current, done, nullptr, active, decision);  // the cut depth, on the particles it finished
          decision.depth = depth;
        } else if (depth == 2 && config.partial_second != 0 &&
                   finished >= std::max<std::size_t>(kPartialSecondFloor, root.set.size() / 20)) {
          aggregate(root, current, done, nullptr, active, decision);
          decision.depth = 2;
        } else if (depth > 1 && config.mix_partial_depth != 0 && finished > 0) {
          aggregate(root, current, done, &complete, active, decision);
          decision.particles_deeper = int(finished);
        }
        break;
      }
      if (stop.load()) break;
      const double seconds = steady_seconds() - depth_started;
      // Growth per move searched, so that a narrower depth does not pass for a cheap one.
      if (depth > 1 && last_seconds > 1e-6 && share > 0.0)
        growth = std::clamp(seconds / (last_seconds * share), kMinGrowth, kMaxGrowth);
      last_seconds = seconds;
      searched = next_count;
    }
    for (const auto& searcher : searchers) decision.nodes += searcher->nodes();
    // What was kept is handed out in turn; each look ends where the next one's share begins.
    double until = deadline;
    if (expecting)
      expect_replies(root, decision, until += budget * expect_share,
                     tables.tables.empty() ? nullptr : tables.tables.front().get());
    if (wary)
      blind_replies(root, decision, until += budget * blind_share, tables.tables.empty() ? nullptr : tables.tables.front().get());
    if (solving) solve_finalists(root, decision, started + budget, tables);
  }

  pick(config, decision);
  decision.seconds = steady_seconds() - started;
  return decision;
}

}  // namespace fowsearch
