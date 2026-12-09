// Decision::json: the per-move statistics line.
#include <algorithm>
#include <cstdio>

#include "search.hpp"

namespace fowsearch {
namespace {

template <typename... Args>
void append(std::string& out, const char* format, Args... args) {
  char text[512];
  const int length = std::snprintf(text, sizeof text, format, args...);
  if (length > 0) out.append(text, std::min<std::size_t>(std::size_t(length), sizeof text - 1));
}

}  // namespace

std::string Decision::json(double clock_seconds, const BeliefCounters* belief, std::size_t top) const {
  std::string out = "{";
  if (!valid) {
    out += "\"move\":null}";
    return out;
  }
  const RootMove& chosen = moves[std::size_t(best_index)];
  double least = 1.0;
  for (const RootMove& move : moves) least = std::min(least, move.p_immediate_loss);
  append(out, "\"move\":\"%s\",\"depth\":%d,\"started\":%d,\"value\":%.4f,\"p_loss\":%.4f,\"min_p_loss\":%.4f,",
         best.uci().c_str(), depth, deepest_started, chosen.value, chosen.p_immediate_loss, least);
  append(out, "\"p_hidden\":%.4f,\"moves\":%zu,\"particles\":%d,\"searched\":%d,\"used\":%d,\"deeper\":%d,",
         chosen.p_hidden_check, moves.size(), particles_total, particles_searched, particles_used, particles_deeper);
  append(out, "\"mismatched\":%d,\"loss_coverage\":%.3f,\"nodes\":%llu,\"ms\":%.1f,\"knps\":%.0f,\"clock\":%.2f",
         mismatched, loss_coverage, static_cast<unsigned long long>(nodes), 1000.0 * seconds,
         seconds > 0.0 ? double(nodes) / seconds / 1000.0 : 0.0, clock_seconds);
  if (belief != nullptr) {
    append(out, ",\"ess\":%.1f,\"degraded\":%s,\"recoveries\":%d,\"rebuilds\":%d,\"belief_ms\":%.1f",
           belief->effective_sample_size, belief->degraded ? "true" : "false", belief->recoveries, belief->rebuilds,
           1000.0 * belief->last_update_seconds);
  }
  if (prior_ess >= 0.0) append(out, ",\"prior_ess\":%.1f", prior_ess);
  if (check_mass >= 0.0) append(out, ",\"check_mass\":%.4f", check_mass);
  append(out, ",\"standing\":%d,\"material\":%d", standing, material);
  if (check_target >= 0.0) append(out, ",\"check_target\":%.4f", check_target);
  if (solve.valid)
    append(out, ",\"solve\":{\"n\":%d,\"m\":%d,\"nodes\":%d,\"theirs\":%d,\"mine\":%d,\"shared\":%d,\"it\":%d,\"sn\":%llu,\"ms\":%.1f}",
           solve.particles, solve.roots, solve.nodes, solve.their_infosets, solve.my_infosets, solve.shared, solve.iterations,
           static_cast<unsigned long long>(solve.search_nodes), 1000.0 * solve.seconds);
  out += ",\"depth_ms\":[";
  for (std::size_t i = 0; i < depth_seconds.size(); ++i) append(out, "%s%.1f", i ? "," : "", 1000.0 * depth_seconds[i]);
  out += "]";
  // The best few moves by value, for the log.
  std::vector<std::size_t> order(moves.size());
  for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(),
                   [this](std::size_t a, std::size_t b) { return moves[a].value > moves[b].value; });
  out += ",\"top\":[";
  for (std::size_t i = 0; i < std::min(top, order.size()); ++i) {
    const RootMove& move = moves[order[i]];
    append(out, "%s{\"m\":\"%s\",\"v\":%.4f,\"l\":%.4f,\"o\":%.4f,\"c\":%.4f,\"h\":%.4f,\"p\":%.4f,\"r\":%d,"
                "\"g\":%.4f,\"gp\":%.4f,\"f\":%d,\"s\":%.1f,\"q\":%.4f,\"x\":%.4f,\"b\":%.4f,\"z\":%.4f,\"zo\":%.4f,\"zp\":%.3f,\"gf\":%.4f,\"ga\":%.4f,\"i\":%.3f}",
           i ? "," : "", move.move.uci().c_str(), move.value, move.p_immediate_loss, move.outside_risk, move.p_loss,
           move.p_hidden_check, move.prior, move.repeats, move.outside_hang, move.p_hang, move.contender ? 1 : 0,
           move.stalk, move.score, move.expect, move.blind, move.solved,
           move.solved_open, move.solved_share, move.p_hang_flat, move.p_hang_any, move.scout);
  }
  out += "]}";
  return out;
}

}  // namespace fowsearch
