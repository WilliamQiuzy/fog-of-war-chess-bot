#include "particles.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

namespace fowsearch {

void normalise(std::vector<Particle>& particles) {
  double total = 0.0;
  for (const Particle& particle : particles) total += particle.weight;
  if (!(total > 0.0) || !std::isfinite(total)) {
    for (Particle& particle : particles) particle.weight = 1.0 / double(particles.size());
    return;
  }
  for (Particle& particle : particles) particle.weight /= total;
}

namespace {
constexpr double kMinLogImportance = -600.0;  // relative to the largest: keeps every size above zero
}

void thin(std::vector<Particle>& particles, std::size_t keep, Rng& rng, const std::vector<double>* log_importance,
          double defensive) {
  const std::size_t count = particles.size();
  if (count <= keep) return;
  // The quantity particles compete by: their weight, or their weight times a
  // mixture of the importance (scaled to mean 1) and the constant 1.
  std::vector<double> size;
  if (log_importance != nullptr) {
    const double top = *std::max_element(log_importance->begin(), log_importance->end());
    const double share = std::min(std::max(defensive, 0.0), 1.0);
    size.resize(count);
    double weight_total = 0.0, tilted_total = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
      size[i] = std::exp(std::max((*log_importance)[i] - top, kMinLogImportance));
      weight_total += particles[i].weight;
      tilted_total += particles[i].weight * size[i];
    }
    const double scale = tilted_total > 0.0 ? (1.0 - share) * weight_total / tilted_total : 0.0;
    for (std::size_t i = 0; i < count; ++i) size[i] = particles[i].weight * (scale * size[i] + share);
  }
  std::vector<std::pair<double, std::uint32_t>> priority(count);
  for (std::size_t i = 0; i < count; ++i)
    priority[i] = {(size.empty() ? particles[i].weight : size[i]) / rng.uniform_open(), std::uint32_t(i)};
  std::nth_element(priority.begin(), priority.begin() + std::ptrdiff_t(keep), priority.end(),
                   [](const auto& a, const auto& b) { return a.first > b.first; });
  const double threshold = priority[keep].first;
  std::vector<std::uint32_t> kept(keep);
  for (std::size_t i = 0; i < keep; ++i) kept[i] = priority[i].second;
  std::sort(kept.begin(), kept.end());
  std::vector<Particle> out;
  out.reserve(keep);
  for (const std::uint32_t index : kept) {
    out.push_back(particles[index]);
    Particle& survivor = out.back();
    survivor.weight = size.empty() ? std::max(survivor.weight, threshold)
                                   : survivor.weight * std::max(1.0, threshold / size[index]);
  }
  particles.swap(out);
}

}  // namespace fowsearch
