#include "fowsearch.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "alphabeta.hpp"
#include "attacks.hpp"
#include "belief.hpp"
#include "eval.hpp"
#include "evalnet.hpp"
#include "material.hpp"
#include "oppnet.hpp"
#include "search.hpp"

using fowsearch::Belief;
using fowsearch::BeliefConfig;
using fowsearch::BeliefCounters;
using fowsearch::Decision;
using fowsearch::Particle;

// Arena games: opponents give check about 4 times per 100 moves, far more than
// a uniform choice among their moves would.
constexpr double kDefaultCheckWeight = 3.0;
// A group of particles is never scaled to nothing: zero weights would not
// survive the thinning to the search set as zeros.
constexpr double kMinGroupMass = 1e-9;

struct fowsearch_handle {
  fowsearch_handle(fow::Color side, const BeliefConfig& config) : belief(side, config) {}
  Belief belief;
  fowsearch::SearchConfig search;
  fowsearch::RootPrior root_prior;  // empty: none
  fowsearch::RootRisk root_risk;    // empty: none
  fowsearch::RootHang root_hang;    // empty: none
  double capture_weight = 1.0;      // opponent model (TacticalPrior): both 1 = uniform
  double check_weight = kDefaultCheckWeight;
  double castle_weight = 1.0;
  std::shared_ptr<const fowsearch::OppNet> opp_net;  // the learned opponent model (null: none)
  std::vector<float> opp_context;   // who the opponent is, in the network's own terms (empty: not said)
  std::shared_ptr<const std::vector<float>> opp_teams;  // the teams the network knows, one such vector each (null: none)
  std::shared_ptr<const fowsearch::OppFormer> opp_former;  // its larger companion for the heaviest particles (null: none)
  double net_sharpness = 1.0;       // exponent on its probabilities; 0: use the hand-written model
  bool reply_net = false;           // the search's unaware-opponent expectation also asks the network
  std::shared_ptr<const fowsearch::MovePrior> learned;  // the network as a prior (null without one): SearchConfig::reply_model
  double eval_strength = 0.0;       // of the tuned evaluation in the opponent model (EvalPrior); 0 = none
  // What the search's unaware-opponent expectation uses: never the evaluation, which knows of the check.
  std::shared_ptr<const fowsearch::MovePrior> reply_prior = std::make_shared<fowsearch::UniformPrior>();
  std::vector<std::uint64_t> own_history;  // own_placement_key at the start and after each of my moves
  fowsearch::SearchMemory memory;   // transposition tables, kept from move to move
  std::shared_ptr<const fowsearch::SquarePrior> square_prior;  // null: none
  double weight_strength = 0.0;     // of the square prior, in choose()
  double check_probability = -1.0;  // the network's "I am in check now" for the coming choice (< 0: none)
  double check_strength = 0.0;
  Decision last;                    // what choose() decided most recently
};

namespace {

void apply_opponent_model(fowsearch_handle& handle) {
  handle.learned = nullptr;
  if (handle.capture_weight == 1.0 && handle.check_weight == 1.0 && handle.castle_weight == 1.0) {
    handle.reply_prior = std::make_shared<fowsearch::UniformPrior>();
  } else {
    handle.reply_prior =
        std::make_shared<fowsearch::TacticalPrior>(handle.capture_weight, handle.check_weight, handle.castle_weight);
  }
  if (handle.opp_net != nullptr && handle.net_sharpness > 0.0) {
    auto learned = std::make_shared<fowsearch::NetPrior>(handle.opp_net, handle.net_sharpness, 0.03, handle.opp_former,
                                                         handle.opp_context, handle.opp_teams);
    handle.belief.set_prior(learned);
    handle.learned = learned;
    // What a real opponent does about a check it cannot see is in the data the network was fitted to.
    if (handle.reply_net) handle.reply_prior = learned;
  } else if (handle.eval_strength > 0.0 && handle.search.eval_weights != nullptr) {
    handle.belief.set_prior(std::make_shared<fowsearch::EvalPrior>(handle.search.eval_weights, handle.eval_strength,
                                                                   handle.capture_weight, handle.check_weight,
                                                                   handle.castle_weight));
  } else {
    handle.belief.set_prior(handle.reply_prior);
  }
}

// OPTIONS: every numeric setting reachable through fowsearch_set_option.
struct Option {
  const char* name;
  double (*get)(const fowsearch_handle&);
  void (*set)(fowsearch_handle&, double);
};

// Option values arrive as doubles; counts are clamped before the conversion
// (converting an out-of-range double to an integer is undefined).
template <typename T>
T option_value(double v) {
  if (std::is_floating_point<T>::value) return T(v);
  return T(std::min(std::max(v, 0.0), 1e9));
}

#define FOW_BELIEF_OPTION(field, type)                                             \
  {#field, [](const fowsearch_handle& h) { return double(h.belief.config().field); }, \
   [](fowsearch_handle& h, double v) { h.belief.config().field = option_value<type>(v); }}

#define FOW_SEARCH_OPTION(field, type)                                    \
  {#field, [](const fowsearch_handle& h) { return double(h.search.field); }, \
   [](fowsearch_handle& h, double v) { h.search.field = option_value<type>(v); }}

const Option OPTIONS[] = {
    // belief (belief.hpp, BeliefConfig)
    FOW_BELIEF_OPTION(max_particles, int),
    FOW_BELIEF_OPTION(prior_floor, double),
    FOW_BELIEF_OPTION(checkpoint_interval, int),
    FOW_BELIEF_OPTION(max_checkpoints, int),
    FOW_BELIEF_OPTION(recovery_factor, int),
    FOW_BELIEF_OPTION(recovery_cap, int),
    FOW_BELIEF_OPTION(recovery_seconds, double),
    FOW_BELIEF_OPTION(rebuild_target, int),
    FOW_BELIEF_OPTION(thin_defensive, double),
    FOW_BELIEF_OPTION(prior_threads, int),
    FOW_BELIEF_OPTION(prior_close, int),
    FOW_BELIEF_OPTION(evidence_parents, int),
    // opponent model (prior.hpp): how many times likelier than a quiet move a
    // capture is, and a move that leaves my king attacked
    {"prior_capture_weight", [](const fowsearch_handle& h) { return h.capture_weight; },
     [](fowsearch_handle& h, double v) {
       h.capture_weight = v > 0.0 ? v : 1.0;
       apply_opponent_model(h);
     }},
    {"prior_check_weight", [](const fowsearch_handle& h) { return h.check_weight; },
     [](fowsearch_handle& h, double v) {
       h.check_weight = v > 0.0 ? v : 1.0;
       apply_opponent_model(h);
     }},
    {"prior_castle_weight", [](const fowsearch_handle& h) { return h.castle_weight; },
     [](fowsearch_handle& h, double v) {
       h.castle_weight = v > 0.0 ? v : 1.0;
       apply_opponent_model(h);
     }},
    {"prior_net", [](const fowsearch_handle& h) { return h.net_sharpness; },
     [](fowsearch_handle& h, double v) {
       h.net_sharpness = v > 0.0 ? v : 0.0;
       apply_opponent_model(h);
     }},
    {"reply_net", [](const fowsearch_handle& h) { return h.reply_net ? 1.0 : 0.0; },
     [](fowsearch_handle& h, double v) {
       h.reply_net = v != 0.0;
       apply_opponent_model(h);
     }},
    {"prior_eval_strength", [](const fowsearch_handle& h) { return h.eval_strength; },
     [](fowsearch_handle& h, double v) {
       h.eval_strength = v > 0.0 ? v : 0.0;
       apply_opponent_model(h);
     }},
    // search (search.hpp, SearchConfig)
    FOW_SEARCH_OPTION(threads, int),
    FOW_SEARCH_OPTION(max_depth, int),
    FOW_SEARCH_OPTION(max_nodes, std::uint64_t),
    FOW_SEARCH_OPTION(max_search_particles, int),
    // Setting the table size also empties the tables.
    {"tt_megabytes", [](const fowsearch_handle& h) { return double(h.search.tt_megabytes); },
     [](fowsearch_handle& h, double v) {
       h.search.tt_megabytes = option_value<int>(v);
       h.memory.tables.clear();
     }},
    // What a table holds was searched with the pruning in force: a change empties the tables.
    {"null_reduction", [](const fowsearch_handle& h) { return double(h.search.null_reduction); },
     [](fowsearch_handle& h, double v) {
       h.search.null_reduction = option_value<int>(v);
       h.memory.tables.clear();
     }},
    {"late_reduction", [](const fowsearch_handle& h) { return double(h.search.late_reduction); },
     [](fowsearch_handle& h, double v) {
       h.search.late_reduction = option_value<int>(v);
       h.memory.tables.clear();
     }},
    // Likewise for the scores the net was left out of.
    {"net_margin", [](const fowsearch_handle& h) { return double(h.search.net_margin); },
     [](fowsearch_handle& h, double v) {
       h.search.net_margin = option_value<int>(v);
       h.memory.tables.clear();
     }},
    FOW_SEARCH_OPTION(net_max_particles, int),
    FOW_SEARCH_OPTION(trust, double),
    FOW_SEARCH_OPTION(trust_capture, double),
    FOW_SEARCH_OPTION(trust_seen, double),
    FOW_SEARCH_OPTION(unaware, double),
    FOW_SEARCH_OPTION(caution, double),
    FOW_SEARCH_OPTION(caution_check_mass, double),
    FOW_SEARCH_OPTION(loss_rule, int),
    FOW_SEARCH_OPTION(loss_tolerance, double),
    FOW_SEARCH_OPTION(risk_strength, double),
    FOW_SEARCH_OPTION(risk_rule, int),
    FOW_SEARCH_OPTION(hang_strength, double),
    FOW_SEARCH_OPTION(hang_rule, int),
    FOW_SEARCH_OPTION(hang_aversion, double),
    FOW_SEARCH_OPTION(hang_possible, double),
    FOW_SEARCH_OPTION(hang_possible_queen, double),
    FOW_SEARCH_OPTION(aversion, double),
    FOW_SEARCH_OPTION(aversion_slope, double),
    FOW_SEARCH_OPTION(stalk_strength, double),
    FOW_SEARCH_OPTION(value_scale, double),
    FOW_SEARCH_OPTION(scout, double),
    FOW_SEARCH_OPTION(value_center, double),
    FOW_SEARCH_OPTION(value_center_from, double),
    FOW_SEARCH_OPTION(hang_from, double),
    FOW_SEARCH_OPTION(hang_from_material, double),
    FOW_SEARCH_OPTION(exposure_scale, double),
    FOW_SEARCH_OPTION(prior_bonus, double),
    FOW_SEARCH_OPTION(expect, double),
    FOW_SEARCH_OPTION(expect_moves, int),
    FOW_SEARCH_OPTION(expect_particles, int),
    FOW_SEARCH_OPTION(expect_replies, int),
    FOW_SEARCH_OPTION(expect_depth, int),
    FOW_SEARCH_OPTION(expect_share, double),
    FOW_SEARCH_OPTION(blind, double),
    FOW_SEARCH_OPTION(blind_moves, int),
    FOW_SEARCH_OPTION(blind_particles, int),
    FOW_SEARCH_OPTION(blind_depth, int),
    FOW_SEARCH_OPTION(blind_share, double),
    FOW_SEARCH_OPTION(blind_surprise, double),
    FOW_SEARCH_OPTION(solve, double),
    FOW_SEARCH_OPTION(solve_moves, int),
    FOW_SEARCH_OPTION(solve_particles, int),
    FOW_SEARCH_OPTION(solve_depth, int),
    FOW_SEARCH_OPTION(solve_answers, int),
    FOW_SEARCH_OPTION(solve_replies, int),
    FOW_SEARCH_OPTION(solve_iterations, int),
    FOW_SEARCH_OPTION(solve_model, double),
    FOW_SEARCH_OPTION(solve_tremble, double),
    FOW_SEARCH_OPTION(solve_support, double),
    FOW_SEARCH_OPTION(solve_share, double),
    FOW_SEARCH_OPTION(solve_aversion, double),
    FOW_SEARCH_OPTION(prior_fade, double),
    FOW_SEARCH_OPTION(repetition_penalty, double),
    FOW_SEARCH_OPTION(repetition_draw, double),
    FOW_SEARCH_OPTION(repetition_draw_from, double),
    FOW_SEARCH_OPTION(mix_partial_depth, int),
    FOW_SEARCH_OPTION(partial_second, int),
    FOW_SEARCH_OPTION(deepen_fraction, double),
    FOW_SEARCH_OPTION(deepen_until, int),
    FOW_SEARCH_OPTION(finalists, int),
    FOW_SEARCH_OPTION(start_fraction, double),
    FOW_SEARCH_OPTION(search_order, int),
};

constexpr std::size_t kStatsMoves = 5;  // root moves listed in the choose() statistics

const Option* find_option(const char* name) {
  for (const Option& option : OPTIONS)
    if (std::strcmp(option.name, name) == 0) return &option;
  return nullptr;
}

// Copies `text` if it fits; otherwise leaves an empty string.
int copy_out(const std::string& text, char* out, int capacity) {
  if (out == nullptr || capacity <= 0) return FOWSEARCH_BAD_ARGUMENT;
  if (text.size() + 1 > std::size_t(capacity)) {
    out[0] = '\0';
    return FOWSEARCH_BAD_ARGUMENT;
  }
  std::memcpy(out, text.c_str(), text.size() + 1);
  return FOWSEARCH_OK;
}

std::string belief_json(const Belief& belief) {
  const BeliefCounters& c = belief.counters();
  char text[768];
  std::snprintf(text, sizeof text,
                "{\"observations\":%d,\"particles\":%d,\"ess\":%.2f,\"successors\":%llu,\"last_successors\":%llu,"
                "\"last_distinct\":%llu,\"thinned\":%d,\"last_thin_mass\":%.9g,\"recoveries\":%d,"
                "\"checkpoint_recoveries\":%d,\"rebuilds\":%d,"
                "\"inconsistent_rebuilds\":%d,\"unrecorded_own_plies\":%d,\"degraded\":%s,"
                "\"observations_since_rebuild\":%d,\"update_seconds\":%.6f,\"last_update_seconds\":%.6f}",
                c.observations, c.particles, c.effective_sample_size, static_cast<unsigned long long>(c.successors),
                static_cast<unsigned long long>(c.last_successors), static_cast<unsigned long long>(c.last_distinct),
                c.thinned, c.last_thin_mass, c.recoveries, c.checkpoint_recoveries, c.rebuilds, c.inconsistent_rebuilds,
                c.unrecorded_own_plies, c.degraded ? "true" : "false", c.observations_since_rebuild, c.update_seconds,
                c.last_update_seconds);
  return text;
}

// What the network-driven reweighting did for one decision.
struct Reweighting {
  double prior_ess = -1.0;     // effective sample size after the square prior (-1: not applied)
  double check_mass = 0.0;     // weight of the particles in which my king is attacked, before calibration
  double check_target = -1.0;  // what the check probability asks that mass to be (-1: none set)
};

// The belief's particles with the weights the search is to use.  The square
// prior (weight_strength) and the check probability each rescale them when
// set; `storage` is filled only then, and the belief itself is never touched.
const std::vector<Particle>& search_particles(const fowsearch_handle& handle, std::vector<Particle>& storage,
                                              Reweighting& info) {
  const std::vector<Particle>& particles = handle.belief.particles();
  const std::vector<Particle>* current = &particles;
  if (handle.square_prior != nullptr && handle.weight_strength > 0.0) {
    const std::vector<double> scores = handle.belief.square_scores(*handle.square_prior);
    const double top = *std::max_element(scores.begin(), scores.end());
    storage = particles;
    double total = 0.0, squares = 0.0;
    for (std::size_t i = 0; i < storage.size(); ++i) {
      storage[i].weight *= std::exp(handle.weight_strength * (scores[i] - top));
      total += storage[i].weight;  // positive: the best-scored particle keeps its weight
    }
    for (Particle& particle : storage) {
      particle.weight /= total;
      squares += particle.weight * particle.weight;
    }
    info.prior_ess = 1.0 / squares;
    current = &storage;
  }

  // The particles in which my king is attacked right now, as one group.
  const fow::Color me = handle.belief.me();
  std::vector<char> in_check(current->size(), 0);
  double total = 0.0;
  for (std::size_t i = 0; i < current->size(); ++i) {
    const fow::Position& p = (*current)[i].pos;
    const int king = p.king_square(me);
    in_check[i] = king != fow::NO_SQUARE && p.attacked_by(~me, king);
    total += (*current)[i].weight;
    if (in_check[i]) info.check_mass += (*current)[i].weight;
  }
  if (total > 0.0) info.check_mass /= total;
  if (handle.check_probability < 0.0) return *current;
  const double mass = info.check_mass;
  info.check_target = (1.0 - handle.check_strength) * mass + handle.check_strength * handle.check_probability;
  if (!(handle.check_strength > 0.0) || !(mass > 0.0) || !(mass < 1.0)) return *current;  // nothing to rescale
  const double target = std::min(std::max(info.check_target, kMinGroupMass), 1.0 - kMinGroupMass);
  if (current != &storage) storage = particles;
  for (std::size_t i = 0; i < storage.size(); ++i)
    storage[i].weight *= (in_check[i] ? target / mass : (1.0 - target) / (1.0 - mass)) / total;
  return storage;
}

void remember_placement(fowsearch_handle& handle, const fow::Position& position) {
  handle.own_history.push_back(fowsearch::own_placement_key(position, handle.belief.me()));
}

// Runs `body`, turning any exception into FOWSEARCH_FAILED: nothing may
// unwind into the C caller.
template <typename Body>
int guarded(Body body) {
  try {
    return body();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "[fowsearch] %s\n", error.what());
  } catch (...) {
    std::fprintf(stderr, "[fowsearch] unknown error\n");
  }
  return FOWSEARCH_FAILED;
}

}  // namespace

extern "C" {

const char* fowsearch_version(void) {
#ifdef FOW_SEARCH_DEBUG
  return "fowsearch 0.1 debug";  // aborts when particles disagree about the root moves
#else
  return "fowsearch 0.1";
#endif
}

fowsearch_handle* fowsearch_create(int side, unsigned long long seed, int max_particles, int threads) {
  if ((side != 0 && side != 1) || max_particles < 1 || threads < 1) return nullptr;
  try {
    fow::init();
    BeliefConfig config;
    config.seed = seed;
    config.max_particles = max_particles;
    auto* handle = new fowsearch_handle(fow::Color(side), config);
    handle->search.threads = threads;
    apply_opponent_model(*handle);
    return handle;
  } catch (...) {
    return nullptr;
  }
}

void fowsearch_destroy(fowsearch_handle* handle) { delete handle; }

int fowsearch_set_option(fowsearch_handle* handle, const char* name, double value) {
  if (handle == nullptr || name == nullptr || !(value == value)) return FOWSEARCH_BAD_ARGUMENT;
  const Option* option = find_option(name);
  if (option == nullptr) return FOWSEARCH_BAD_ARGUMENT;
  option->set(*handle, value);
  return FOWSEARCH_OK;
}

int fowsearch_get_option(const fowsearch_handle* handle, const char* name, double* value) {
  if (handle == nullptr || name == nullptr || value == nullptr) return FOWSEARCH_BAD_ARGUMENT;
  const Option* option = find_option(name);
  if (option == nullptr) return FOWSEARCH_BAD_ARGUMENT;
  *value = option->get(*handle);
  return FOWSEARCH_OK;
}

int fowsearch_observe(fowsearch_handle* handle, const char* view) {
  if (handle == nullptr || view == nullptr) return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    const bool first = !handle->belief.started();
    if (!handle->belief.observe(view)) return FOWSEARCH_BAD_ARGUMENT;
    if (first) remember_placement(*handle, handle->belief.particles().front().pos);
    return FOWSEARCH_OK;
  });
}

int fowsearch_record_move(fowsearch_handle* handle, const char* uci) {
  if (handle == nullptr || uci == nullptr) return FOWSEARCH_BAD_ARGUMENT;
  fow::Move move;
  if (!fow::Move::parse(uci, std::strlen(uci), move)) return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    if (!handle->belief.record_move(move)) return FOWSEARCH_BAD_STATE;
    handle->root_prior = fowsearch::RootPrior{};  // it was for the choice just made
    handle->root_risk = fowsearch::RootRisk{};    // so was this
    handle->root_hang = fowsearch::RootHang{};    // and this
    handle->check_probability = -1.0;             // and so was this
    fow::Position after = handle->belief.particles().front().pos;  // my pieces are the same in every particle
    if (after.is_pseudo_legal(move)) {
      after.make(move);
      remember_placement(*handle, after);
    }
    return FOWSEARCH_OK;
  });
}

int fowsearch_choose(fowsearch_handle* handle, double clock_seconds, double budget_seconds, char* out_uci,
                     char* stats_json, int stats_capacity) {
  if (handle == nullptr || out_uci == nullptr || !(budget_seconds == budget_seconds)) return FOWSEARCH_BAD_ARGUMENT;
  out_uci[0] = '\0';
  if (stats_json != nullptr && stats_capacity > 0) stats_json[0] = '\0';
  return guarded([&] {
    const Belief& belief = handle->belief;
    if (!belief.started()) return FOWSEARCH_NO_MOVE;
    if (belief.side_to_move() != belief.me()) return FOWSEARCH_BAD_STATE;
    fowsearch::SearchConfig config = handle->search;
    config.budget_seconds = budget_seconds;
    config.reply_model = handle->learned;
    config.seed = belief.config().seed + std::uint64_t(belief.counters().observations);
    const fowsearch::RootPrior* prior = handle->root_prior.moves.empty() ? nullptr : &handle->root_prior;
    const fowsearch::RootRisk* risk = handle->root_risk.moves.empty() ? nullptr : &handle->root_risk;
    const fowsearch::RootHang* hang = handle->root_hang.moves.empty() ? nullptr : &handle->root_hang;
    std::vector<Particle> reweighted;
    Reweighting info;
    const std::vector<Particle>& particles = search_particles(*handle, reweighted, info);
    handle->last = fowsearch::choose(particles, belief.me(), *handle->reply_prior, belief.config().prior_floor, config,
                                     prior, &handle->own_history, &handle->memory, risk, hang);
    handle->last.prior_ess = info.prior_ess;
    handle->last.check_mass = info.check_mass;
    handle->last.check_target = info.check_target;
    if (!handle->last.valid) return FOWSEARCH_NO_MOVE;
    handle->last.best.to_uci(out_uci);
    if (stats_json != nullptr) copy_out(handle->last.json(clock_seconds, &belief.counters(), kStatsMoves), stats_json, stats_capacity);
    return FOWSEARCH_OK;
  });
}

int fowsearch_last_decision(const fowsearch_handle* handle, char* json, int capacity) {
  if (handle == nullptr) return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] { return copy_out(handle->last.json(0.0, nullptr, handle->last.moves.size()), json, capacity); });
}

int fowsearch_set_root_prior(fowsearch_handle* handle, const char* ucis, const double* probabilities, int count) {
  if (handle == nullptr || count < 0 || (count > 0 && (ucis == nullptr || probabilities == nullptr)))
    return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    fowsearch::RootPrior prior;
    const char* cursor = ucis;
    for (int i = 0; i < count; ++i) {
      while (*cursor == ' ') ++cursor;
      const char* end = cursor;
      while (*end != '\0' && *end != ' ') ++end;
      fow::Move move;
      if (!fow::Move::parse(cursor, std::size_t(end - cursor), move)) return FOWSEARCH_BAD_ARGUMENT;
      if (!(probabilities[i] >= 0.0)) return FOWSEARCH_BAD_ARGUMENT;
      prior.moves.push_back(move);
      prior.probabilities.push_back(probabilities[i]);
      cursor = end;
    }
    handle->root_prior = prior;
    return FOWSEARCH_OK;
  });
}

namespace {

// `count` moves ("e2e4 g1f3 ...") with one value in [0, 1] each; false if anything is malformed.
bool parse_unit_values(const char* ucis, const double* values, int count, fowsearch::RootPrior& out) {
  const char* cursor = ucis;
  for (int i = 0; i < count; ++i) {
    while (*cursor == ' ') ++cursor;
    const char* end = cursor;
    while (*end != '\0' && *end != ' ') ++end;
    fow::Move move;
    if (!fow::Move::parse(cursor, std::size_t(end - cursor), move)) return false;
    if (!(values[i] >= 0.0 && values[i] <= 1.0)) return false;
    out.moves.push_back(move);
    out.probabilities.push_back(values[i]);
    cursor = end;
  }
  return true;
}

}  // namespace

int fowsearch_set_root_risk(fowsearch_handle* handle, const char* ucis, const double* probabilities, int count) {
  if (handle == nullptr || count < 0 || (count > 0 && (ucis == nullptr || probabilities == nullptr)))
    return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    fowsearch::RootRisk risk;
    if (!parse_unit_values(ucis, probabilities, count, risk)) return FOWSEARCH_BAD_ARGUMENT;
    handle->root_risk = risk;
    return FOWSEARCH_OK;
  });
}

int fowsearch_set_root_hang(fowsearch_handle* handle, const char* ucis, const double* shares, int count) {
  if (handle == nullptr || count < 0 || (count > 0 && (ucis == nullptr || shares == nullptr)))
    return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    fowsearch::RootHang hang;
    if (!parse_unit_values(ucis, shares, count, hang)) return FOWSEARCH_BAD_ARGUMENT;
    handle->root_hang = hang;
    return FOWSEARCH_OK;
  });
}

int fowsearch_set_square_prior(fowsearch_handle* handle, const double* log_prob, double thin_strength,
                               double weight_strength) {
  if (handle == nullptr) return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    handle->square_prior = nullptr;
    handle->weight_strength = 0.0;
    handle->belief.set_square_prior(nullptr, 0.0);
    if (log_prob == nullptr) return FOWSEARCH_OK;
    const auto valid = [](double strength) { return strength >= 0.0 && strength < 1e9; };  // false for NaN
    if (!valid(thin_strength) || !valid(weight_strength)) return FOWSEARCH_BAD_ARGUMENT;
    std::shared_ptr<const fowsearch::SquarePrior> prior = fowsearch::SquarePrior::make(log_prob);
    if (prior == nullptr) return FOWSEARCH_BAD_ARGUMENT;
    handle->square_prior = prior;
    handle->weight_strength = weight_strength;
    handle->belief.set_square_prior(prior, thin_strength);
    return FOWSEARCH_OK;
  });
}

int fowsearch_set_check_probability(fowsearch_handle* handle, double probability, double strength) {
  if (handle == nullptr) return FOWSEARCH_BAD_ARGUMENT;
  handle->check_probability = -1.0;
  handle->check_strength = 0.0;
  if (probability < 0.0) return FOWSEARCH_OK;  // cleared
  if (!(probability <= 1.0) || !(strength >= 0.0 && strength <= 1.0)) return FOWSEARCH_BAD_ARGUMENT;  // also NaN
  handle->check_probability = probability;
  handle->check_strength = strength;
  return FOWSEARCH_OK;
}

int fowsearch_search_weights(const fowsearch_handle* handle, double* weights, int capacity) {
  if (handle == nullptr || weights == nullptr || capacity < 0) return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    std::vector<Particle> reweighted;
    Reweighting info;
    const std::vector<Particle>& particles = search_particles(*handle, reweighted, info);
    int written = 0;
    for (; written < capacity && std::size_t(written) < particles.size(); ++written)
      weights[written] = particles[std::size_t(written)].weight;
    return written;
  });
}

int fowsearch_particle_count(const fowsearch_handle* handle) {
  return handle == nullptr ? FOWSEARCH_BAD_ARGUMENT : int(handle->belief.particles().size());
}

int fowsearch_particles(const fowsearch_handle* handle, int first, int count, char* keys, double* weights) {
  if (handle == nullptr || first < 0 || count < 0) return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    const std::vector<Particle>& particles = handle->belief.particles();
    int written = 0;
    for (std::size_t i = std::size_t(first); i < particles.size() && written < count; ++i, ++written) {
      if (keys != nullptr) {
        const std::string key = particles[i].pos.repetition_key_string();
        std::snprintf(keys + std::size_t(written) * FOWSEARCH_KEY_BYTES, FOWSEARCH_KEY_BYTES, "%s", key.c_str());
      }
      if (weights != nullptr) weights[written] = particles[i].weight;
    }
    return written;
  });
}

double fowsearch_weight_of(const fowsearch_handle* handle, const char* fen) {
  fow::Position position;
  if (handle == nullptr || fen == nullptr || !fow::Position::from_fen(fen, position)) return -1.0;
  return handle->belief.weight_of(position);
}

int fowsearch_belief_stats(const fowsearch_handle* handle, char* json, int capacity) {
  if (handle == nullptr) return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] { return copy_out(belief_json(handle->belief), json, capacity); });
}

int fowsearch_check(const fowsearch_handle* handle, char* message, int capacity) {
  if (handle == nullptr) return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    const std::string problem = handle->belief.check();
    if (message != nullptr && capacity > 0) std::snprintf(message, std::size_t(capacity), "%s", problem.c_str());
    return problem.empty() ? 0 : 1;
  });
}

int fowsearch_reset(fowsearch_handle* handle, const char* fens, const double* weights, int count) {
  if (handle == nullptr || fens == nullptr || count < 1) return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    std::vector<Particle> particles;
    const char* cursor = fens;
    for (int i = 0; i < count; ++i) {
      const char* end = std::strchr(cursor, '\n');
      const std::string fen = end != nullptr ? std::string(cursor, end) : std::string(cursor);
      Particle particle;
      if (!fow::Position::from_fen(fen, particle.pos)) return FOWSEARCH_BAD_ARGUMENT;
      particle.weight = weights != nullptr ? weights[i] : 1.0;
      particles.push_back(particle);
      if (end == nullptr && i + 1 < count) return FOWSEARCH_BAD_ARGUMENT;
      cursor = end != nullptr ? end + 1 : cursor;
    }
    if (!handle->belief.reset(particles)) return FOWSEARCH_BAD_ARGUMENT;
    handle->own_history.clear();
    remember_placement(*handle, handle->belief.particles().front().pos);
    return FOWSEARCH_OK;
  });
}

int fowsearch_set_eval_weights(fowsearch_handle* handle, const int* weights, int count) {
  if (handle == nullptr || (count != 0 && (count != fowsearch::kEvalWeightCount || weights == nullptr)))
    return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    handle->memory.tables.clear();  // what they hold was scored by the evaluation being replaced
    if (count == 0) {
      handle->search.eval_weights = nullptr;
    } else {
      const std::vector<std::int32_t> flat(weights, weights + count);
      auto unpacked = std::make_shared<fowsearch::EvalWeights>();
      fowsearch::unpack(flat.data(), *unpacked);
      handle->search.eval_weights = std::move(unpacked);
    }
    apply_opponent_model(*handle);  // the opponent model may score with them
    return FOWSEARCH_OK;
  });
}

namespace {

// Parses a net file's bytes into one of a handle's two nets; count 0 empties it.
int set_net(fowsearch_handle* handle, const unsigned char* bytes, int count,
            std::shared_ptr<const fowsearch::EvalNet> fowsearch::SearchConfig::* which) {
  if (handle == nullptr || count < 0 || (count != 0 && bytes == nullptr)) return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    std::shared_ptr<const fowsearch::EvalNet> net;
    if (count != 0) {
      net = fowsearch::EvalNet::parse(bytes, std::size_t(count));
      if (net == nullptr) return int(FOWSEARCH_BAD_ARGUMENT);  // the net in force stays
    }
    handle->memory.tables.clear();  // what they hold was scored by the evaluation being replaced
    handle->memory.scored_by = nullptr;
    handle->search.*which = std::move(net);
    return int(FOWSEARCH_OK);
  });
}

}  // namespace

int fowsearch_set_eval_net(fowsearch_handle* handle, const unsigned char* bytes, int count) {
  return set_net(handle, bytes, count, &fowsearch::SearchConfig::eval_net);
}

int fowsearch_set_eval_net_heavy(fowsearch_handle* handle, const unsigned char* bytes, int count) {
  return set_net(handle, bytes, count, &fowsearch::SearchConfig::eval_net_heavy);
}

int fowsearch_eval_layout(char* out, int capacity) {
  return guarded([&] {
    std::string names;
    for (int i = 0; i < fowsearch::kFeatureCount; ++i) names += (i ? " " : "") + std::string(fowsearch::kFeatureNames[i]);
    return copy_out(names, out, capacity);
  });
}

int fowsearch_evaluate(const char* fen, const int* weights, int count, int* score) {
  fow::Position position;
  if (fen == nullptr || score == nullptr || !fow::Position::from_fen(fen, position) ||
      (count != 0 && (count != fowsearch::kEvalWeightCount || weights == nullptr)))
    return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    if (count == 0) {
      fowsearch::set_eval_weights(nullptr);
      *score = fowsearch::evaluate(position);
      return FOWSEARCH_OK;
    }
    const std::vector<std::int32_t> flat(weights, weights + count);
    fowsearch::EvalWeights unpacked;
    fowsearch::unpack(flat.data(), unpacked);
    *score = fowsearch::evaluate_tuned(position, unpacked);
    return FOWSEARCH_OK;
  });
}

int fowsearch_evaluate_net(const char* fen, const int* weights, int count, const unsigned char* net, int net_count,
                           int* score) {
  fow::Position position;
  if (fen == nullptr || score == nullptr || weights == nullptr || count != fowsearch::kEvalWeightCount ||
      net_count < 0 || (net_count != 0 && net == nullptr) || !fow::Position::from_fen(fen, position))
    return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    std::shared_ptr<const fowsearch::EvalNet> parsed;
    if (net_count != 0) {
      parsed = fowsearch::EvalNet::parse(net, std::size_t(net_count));
      if (parsed == nullptr) return int(FOWSEARCH_BAD_ARGUMENT);
    }
    const std::vector<std::int32_t> flat(weights, weights + count);
    fowsearch::EvalWeights unpacked;
    fowsearch::unpack(flat.data(), unpacked);
    // Scored from what was given, as evaluate() scores from what a search has set: nothing is set here.
    *score = fowsearch::evaluate_with(position, unpacked, parsed.get());
    return int(FOWSEARCH_OK);
  });
}

int fowsearch_game_features(const char* ucis, unsigned char* boards, short* features, int* phases, int capacity) {
  if (ucis == nullptr || boards == nullptr || features == nullptr || phases == nullptr || capacity < 0)
    return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    const int rows = fowsearch::game_features(ucis, boards, features, phases, capacity);
    return rows < 0 ? int(FOWSEARCH_BAD_ARGUMENT) : rows;
  });
}

int fowsearch_game_tokens(const char* ucis, const int* weights, int weight_count, double strength,
                          double capture_weight, double check_weight, double castle_weight, short* tokens,
                          short* history, unsigned short* legal, unsigned char* flags, float* hand, short* counts,
                          short* played, unsigned char* quiet, int capacity, int relations) {
  return fowsearch_game_tokens_memory(ucis, weights, weight_count, strength, capture_weight, check_weight, castle_weight,
                                      tokens, history, legal, flags, hand, counts, played, quiet, capacity, relations,
                                      nullptr);
}

int fowsearch_game_tokens_memory(const char* ucis, const int* weights, int weight_count, double strength,
                                 double capture_weight, double check_weight, double castle_weight, short* tokens,
                                 short* history, unsigned short* legal, unsigned char* flags, float* hand,
                                 short* counts, short* played, unsigned char* quiet, int capacity, int relations,
                                 short* memory) {
  if (ucis == nullptr || tokens == nullptr || history == nullptr || legal == nullptr || flags == nullptr ||
      counts == nullptr || played == nullptr || quiet == nullptr || capacity < 0 ||
      (weight_count != 0 && (weight_count != fowsearch::kEvalWeightCount || weights == nullptr || hand == nullptr)))
    return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    std::unique_ptr<fowsearch::MovePrior> prior;
    if (weight_count != 0) {
      const std::vector<std::int32_t> flat(weights, weights + weight_count);
      auto unpacked = std::make_shared<fowsearch::EvalWeights>();
      fowsearch::unpack(flat.data(), *unpacked);
      prior = std::make_unique<fowsearch::EvalPrior>(unpacked, strength, capture_weight, check_weight, castle_weight);
    }
    const int rows = fowsearch::game_tokens(ucis, prior.get(), tokens, history, legal, flags,
                                            weight_count != 0 ? hand : nullptr, counts, played, quiet, capacity,
                                            relations != 0, memory);
    return rows < 0 ? int(FOWSEARCH_BAD_ARGUMENT) : rows;
  });
}

int fowsearch_game_move_losses(const char* ucis, unsigned char* from, unsigned char* to, unsigned char* promo,
                               short* loss, int* counts, int move_capacity, int capacity) {
  if (ucis == nullptr || from == nullptr || to == nullptr || promo == nullptr || loss == nullptr || counts == nullptr ||
      move_capacity < 0 || capacity < 0)
    return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    const int rows = fowsearch::game_move_losses(ucis, from, to, promo, loss, counts, move_capacity, capacity);
    return rows < 0 ? int(FOWSEARCH_BAD_ARGUMENT) : rows;
  });
}

int fowsearch_capture_gain(const char* fen) {
  fow::Position position;
  if (fen == nullptr || !fow::Position::from_fen(fen, position)) return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] { return fowsearch::capture_gain(position); });
}

int fowsearch_set_opponent_net(fowsearch_handle* handle, const float* flat, long long count, int first, int second) {
  if (handle == nullptr || count < 0 || (count != 0 && flat == nullptr)) return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    if (count == 0) {
      handle->opp_net = nullptr;
    } else {
      auto net = std::make_shared<fowsearch::OppNet>();
      if (!net->load(flat, std::size_t(count), first, second)) return int(FOWSEARCH_BAD_ARGUMENT);
      handle->opp_net = std::move(net);
    }
    if (handle->opp_net == nullptr || int(handle->opp_context.size()) != handle->opp_net->first) handle->opp_context.clear();
    if (handle->opp_net == nullptr || (handle->opp_teams != nullptr && handle->opp_teams->size() % std::size_t(handle->opp_net->first) != 0))
      handle->opp_teams = nullptr;
    apply_opponent_model(*handle);
    return int(FOWSEARCH_OK);
  });
}

int fowsearch_set_opponent_context(fowsearch_handle* handle, const float* context, int n) {
  if (handle == nullptr || n < 0 || (n != 0 && context == nullptr)) return FOWSEARCH_BAD_ARGUMENT;
  if (n != 0 && (handle->opp_net == nullptr || n != handle->opp_net->first)) return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    for (int i = 0; i < n; ++i)
      if (!std::isfinite(context[i])) return int(FOWSEARCH_BAD_ARGUMENT);
    handle->opp_context.assign(context, context + n);
    apply_opponent_model(*handle);
    return int(FOWSEARCH_OK);
  });
}

int fowsearch_set_opponent_teams(fowsearch_handle* handle, const float* table, int rows, int width) {
  if (handle == nullptr || rows < 0 || (rows != 0 && table == nullptr)) return FOWSEARCH_BAD_ARGUMENT;
  if (rows != 0 && (handle->opp_net == nullptr || width != handle->opp_net->first)) return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    if (rows == 0) {
      handle->opp_teams = nullptr;
    } else {
      const std::size_t count = std::size_t(rows) * std::size_t(width);
      for (std::size_t i = 0; i < count; ++i)
        if (!std::isfinite(table[i])) return int(FOWSEARCH_BAD_ARGUMENT);
      handle->opp_teams = std::make_shared<const std::vector<float>>(table, table + count);
    }
    apply_opponent_model(*handle);
    return int(FOWSEARCH_OK);
  });
}

int fowsearch_opponent_evidence(fowsearch_handle* handle, double* out, int capacity) {
  if (handle == nullptr || capacity < 0 || (capacity != 0 && out == nullptr)) return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    const std::vector<double>& evidence = handle->belief.evidence();
    for (std::size_t i = 0; i < evidence.size() && int(i) < capacity; ++i) out[i] = evidence[i];
    return int(evidence.size());
  });
}

int fowsearch_set_opponent_former(fowsearch_handle* handle, const float* flat, long long count, int width, int layers,
                                  int heads, int inner, int key) {
  if (handle == nullptr || count < 0 || (count != 0 && flat == nullptr)) return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    if (count == 0) {
      handle->opp_former = nullptr;
    } else {
      auto former = std::make_shared<fowsearch::OppFormer>();
      if (!former->load(flat, std::size_t(count), width, layers, heads, inner, key)) return int(FOWSEARCH_BAD_ARGUMENT);
      handle->opp_former = std::move(former);
    }
    apply_opponent_model(*handle);
    return int(FOWSEARCH_OK);
  });
}

int fowsearch_debug_former_scores(const char* fen, const float* flat, long long count, int width, int layers, int heads,
                                  int inner, int key, const char* ucis, float* out, int capacity) {
  fow::Position position;
  if (fen == nullptr || flat == nullptr || ucis == nullptr || out == nullptr || count <= 0 || capacity < 0 ||
      !fow::Position::from_fen(fen, position))
    return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    fowsearch::OppFormer former;
    if (!former.load(flat, std::size_t(count), width, layers, heads, inner, key)) return int(FOWSEARCH_BAD_ARGUMENT);
    fow::Move moves[fow::MAX_MOVES];
    int n = 0;
    for (const char* cursor = ucis;;) {
      while (*cursor == ' ') ++cursor;
      if (*cursor == '\0') break;
      const char* end = cursor;
      while (*end != '\0' && *end != ' ') ++end;
      if (n == capacity || n == fow::MAX_MOVES || !fow::Move::parse(cursor, std::size_t(end - cursor), moves[n]) ||
          !position.is_pseudo_legal(moves[n]))
        return int(FOWSEARCH_BAD_ARGUMENT);
      ++n;
      cursor = end;
    }
    former.scores(position, moves, n, out);
    return n;
  });
}

int fowsearch_debug_opp_scores(const char* fen, const float* flat, long long count, int first, int second,
                               const unsigned short* classes, int n, float* out) {
  fow::Position position;
  if (fen == nullptr || flat == nullptr || classes == nullptr || out == nullptr || count <= 0 || n < 0 ||
      n > fow::MAX_MOVES || !fow::Position::from_fen(fen, position))
    return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    fowsearch::OppNet net;
    if (!net.load(flat, std::size_t(count), first, second)) return int(FOWSEARCH_BAD_ARGUMENT);
    int wanted[fow::MAX_MOVES];
    for (int i = 0; i < n; ++i) {
      if (classes[i] >= fowsearch::kOppClasses) return int(FOWSEARCH_BAD_ARGUMENT);
      wanted[i] = classes[i];
    }
    net.scores(position, wanted, n, out);
    return int(FOWSEARCH_OK);
  });
}

int fowsearch_debug_search(const char* fen, int depth, int tt_megabytes, int null_reduction, int late_reduction,
                           int* score, long long* nodes) {
  fow::Position position;
  if (fen == nullptr || score == nullptr || nodes == nullptr || depth < 1 || tt_megabytes < 0 ||
      !fow::Position::from_fen(fen, position))
    return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    fowsearch::set_eval_weights(nullptr);
    fowsearch::set_eval_net(nullptr);
    fowsearch::set_eval_net_margin(0);
    std::atomic<bool> stop{false};
    std::unique_ptr<fowsearch::TranspositionTable> table;
    if (tt_megabytes > 0) table = std::make_unique<fowsearch::TranspositionTable>(std::size_t(tt_megabytes));
    fowsearch::Searcher searcher(stop, std::numeric_limits<double>::infinity(), 0, table.get(),
                                 fowsearch::Pruning{null_reduction, late_reduction});
    for (int d = 1; d <= depth; ++d)  // as in play: every depth up to the last, on the same table
      *score = searcher.search(position, d, -fowsearch::kInfinity, fowsearch::kInfinity, 0);
    *nodes = static_cast<long long>(searcher.nodes());
    return FOWSEARCH_OK;
  });
}

int fowsearch_debug_solve(int kind, int rows, int columns, const double* payoff, const double* model, const double* bonus,
                          int iterations, double model_share, double tremble, double* values, double* strategy, double* open) {
  if (kind < 0 || kind > 2 || rows < 1 || columns < 1 || rows > 64 || columns > 64 || payoff == nullptr ||
      values == nullptr || strategy == nullptr || iterations < 1)
    return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    // One particle.  Kind 0: every row is a root move of mine, all of them one infoset of theirs with the
    // columns as replies.  Kind 1: one root move, the rows their replies, all of them one infoset of mine
    // with the columns as answers.  Kind 2: as kind 0, but they see my move: an infoset of theirs per row.
    const int replies = kind == 1 ? rows : columns;
    fowsearch::SolveTree tree;
    tree.roots = kind == 1 ? 1 : rows;
    tree.weight = {1.0};
    tree.reply_actions.assign(std::size_t(kind == 2 ? rows : 1), replies);
    if (kind == 1) tree.answer_actions = {columns};
    for (int root = 0; root < tree.roots; ++root) {
      fowsearch::SolveTree::MoveNode x;
      x.root = root;
      x.infoset = kind == 2 ? root : 0;
      x.first = int(tree.replies.size());
      x.count = replies;
      tree.moves.push_back(x);
      for (int r = 0; r < replies; ++r) {
        fowsearch::SolveTree::ReplyNode n;
        n.model = float(model != nullptr ? model[r] : 1.0 / replies);
        if (kind != 1) {
          n.value = float(payoff[root * columns + r]);
        } else {
          n.infoset = 0;
          n.answers = int(tree.answers.size());
          for (int c = 0; c < columns; ++c) tree.answers.push_back(float(payoff[r * columns + c]));
        }
        tree.replies.push_back(n);
      }
    }
    fowsearch::SolveSettings settings;
    settings.iterations = iterations;
    settings.model_share = model_share;
    settings.tremble = tremble;
    if (bonus != nullptr) settings.bonus.assign(bonus, bonus + tree.roots);
    const fowsearch::Solution solution = fowsearch::solve(tree, settings);
    for (int root = 0; root < tree.roots; ++root) {
      values[root] = solution.value[std::size_t(root)];
      strategy[root] = solution.strategy[std::size_t(root)];
      if (open != nullptr) open[root] = solution.open[std::size_t(root)];
    }
    return FOWSEARCH_OK;
  });
}

int fowsearch_debug_captures(const char* fen, char* out, int capacity) {
  fow::Position position;
  if (fen == nullptr || !fow::Position::from_fen(fen, position)) return FOWSEARCH_BAD_ARGUMENT;
  return guarded([&] {
    fow::Move moves[fow::MAX_MOVES];
    const int count = fowsearch::gen_captures(position, moves);
    std::string text;
    for (int i = 0; i < count; ++i) text += (i ? " " : "") + moves[i].uci();
    return copy_out(text, out, capacity);
  });
}

}  // extern "C"
