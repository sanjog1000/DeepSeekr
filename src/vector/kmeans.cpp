#include "vector/kmeans.hpp"
#include "common/simd.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace mse {

std::vector<std::size_t> KMeans::chooseDimensions(std::size_t dimensions,
                                                  std::size_t coarse_dimensions) {
    if (dimensions == 0) return {};
    const std::size_t use = coarse_dimensions == 0 ? dimensions : std::min(dimensions, coarse_dimensions);
    std::vector<std::size_t> dims;
    dims.reserve(use);
    if (use == dimensions) {
        for (std::size_t i = 0; i < dimensions; ++i) dims.push_back(i);
    } else {
        // Evenly spread dimensions across the embedding to avoid a prefix-only bias.
        for (std::size_t i = 0; i < use; ++i) {
            dims.push_back((i * dimensions) / use);
        }
    }
    return dims;
}

bool KMeans::train(const std::vector<std::vector<float>>& samples,
                   std::size_t k,
                   std::size_t iterations,
                   std::vector<std::vector<float>>& centroids,
                   std::size_t coarse_dimensions,
                   std::uint32_t seed) {
    if (samples.empty() || samples.front().empty() || k == 0 || iterations == 0) return false;
    const std::size_t d = samples.front().size();
    for (const auto& v : samples) if (v.size() != d) return false;

    k = std::min(k, samples.size());
    const auto dims = chooseDimensions(d, coarse_dimensions);
    std::mt19937 rng(seed);
    std::vector<std::size_t> indices(samples.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::shuffle(indices.begin(), indices.end(), rng);

    centroids.clear();
    centroids.resize(k, std::vector<float>(d, 0.0f));
    for (std::size_t c = 0; c < k; ++c) centroids[c] = samples[indices[c]];

    std::vector<std::size_t> assignments(samples.size(), 0);
    std::vector<std::vector<float>> sums(k, std::vector<float>(d, 0.0f));
    std::vector<std::size_t> counts(k, 0);

    for (std::size_t it = 0; it < iterations; ++it) {
        std::fill(assignments.begin(), assignments.end(), 0);
        for (auto& s : sums) std::fill(s.begin(), s.end(), 0.0f);
        std::fill(counts.begin(), counts.end(), 0);

        for (std::size_t i = 0; i < samples.size(); ++i) {
            float best_distance = std::numeric_limits<float>::infinity();
            std::size_t best = 0;
            for (std::size_t c = 0; c < k; ++c) {
                float dist = 0.0f;
                if (dims.size() == d) {
                    dist = simd::squaredL2(samples[i].data(), centroids[c].data(), d);
                } else {
                    for (const auto dim : dims) {
                        const float diff = samples[i][dim] - centroids[c][dim];
                        dist += diff * diff;
                    }
                }
                if (dist < best_distance) {
                    best_distance = dist;
                    best = c;
                }
            }
            assignments[i] = best;
            ++counts[best];
            for (std::size_t dim = 0; dim < d; ++dim) sums[best][dim] += samples[i][dim];
        }

        for (std::size_t c = 0; c < k; ++c) {
            if (counts[c] == 0) {
                centroids[c] = samples[indices[(it * k + c) % indices.size()]];
            } else {
                const float inv = 1.0f / static_cast<float>(counts[c]);
                for (std::size_t dim = 0; dim < d; ++dim) centroids[c][dim] = sums[c][dim] * inv;
            }
        }
    }
    return true;
}

bool KMeans::trainSpherical(const std::vector<std::vector<float>>& samples,
                            std::size_t k,
                            std::size_t iterations,
                            std::vector<std::vector<float>>& centroids,
                            std::uint32_t seed) {
    if (samples.empty() || samples.front().empty() || k == 0 || iterations == 0) return false;
    const std::size_t d = samples.front().size();

    // Normalize a private training view. The authoritative repository values
    // remain untouched; these unit vectors are only used to learn directions.
    std::vector<std::vector<float>> unit_samples;
    unit_samples.reserve(samples.size());
    for (const auto& sample : samples) {
        if (sample.size() != d) return false;
        std::vector<float> normalized(sample);
        double norm2 = 0.0;
        for (float value : normalized) {
            if (!std::isfinite(value)) return false;
            norm2 += static_cast<double>(value) * value;
        }
        if (!(norm2 > 1e-24) || !std::isfinite(norm2)) return false;
        const float inv_norm = static_cast<float>(1.0 / std::sqrt(norm2));
        for (float& value : normalized) value *= inv_norm;
        unit_samples.push_back(std::move(normalized));
    }

    k = std::min(k, unit_samples.size());
    std::mt19937 rng(seed);
    std::uniform_int_distribution<std::size_t> first_pick(0, unit_samples.size() - 1);

    // Spherical k-means++: for unit vectors squared L2 distance is
    // 2 - 2*cosine, so the ordinary k-means++ weighting remains applicable.
    centroids.clear();
    centroids.reserve(k);
    std::vector<double> nearest_distance(unit_samples.size(),
                                         std::numeric_limits<double>::infinity());
    std::vector<std::uint8_t> selected(unit_samples.size(), 0);
    const std::size_t first = first_pick(rng);
    centroids.push_back(unit_samples[first]);
    selected[first] = 1;

    auto update_nearest_distances = [&](const std::vector<float>& center) {
        for (std::size_t i = 0; i < unit_samples.size(); ++i) {
            const float distance = simd::squaredL2(unit_samples[i].data(), center.data(), d);
            if (static_cast<double>(distance) < nearest_distance[i])
                nearest_distance[i] = std::max(0.0, static_cast<double>(distance));
        }
    };
    update_nearest_distances(centroids.front());

    for (std::size_t c = 1; c < k; ++c) {
        std::vector<double> weights = nearest_distance;
        double total_weight = 0.0;
        for (double weight : weights) total_weight += weight;

        std::size_t next = unit_samples.size();
        if (total_weight > 1e-18 && std::isfinite(total_weight)) {
            std::discrete_distribution<std::size_t> pick(weights.begin(), weights.end());
            next = pick(rng);
            // A selected point has zero weight in exact arithmetic. Guard
            // against round-off / degenerate samples without hanging.
            if (next >= unit_samples.size() || selected[next]) next = unit_samples.size();
        }
        if (next == unit_samples.size()) {
            for (std::size_t i = 0; i < selected.size(); ++i) {
                if (!selected[i]) { next = i; break; }
            }
        }
        if (next == unit_samples.size()) next = c % unit_samples.size();
        centroids.push_back(unit_samples[next]);
        selected[next] = 1;
        update_nearest_distances(centroids.back());
    }

    std::vector<std::vector<float>> sums(k, std::vector<float>(d, 0.0f));
    std::vector<std::size_t> counts(k, 0);
    std::vector<std::size_t> assignments(unit_samples.size(), 0);
    std::vector<float> best_scores(unit_samples.size(), -std::numeric_limits<float>::infinity());

    for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
        for (auto& sum : sums) std::fill(sum.begin(), sum.end(), 0.0f);
        std::fill(counts.begin(), counts.end(), 0);

        for (std::size_t i = 0; i < unit_samples.size(); ++i) {
            float best_score = -std::numeric_limits<float>::infinity();
            std::size_t best = 0;
            for (std::size_t c = 0; c < k; ++c) {
                const float score = simd::dot(unit_samples[i].data(), centroids[c].data(), d);
                if (score > best_score) { best_score = score; best = c; }
            }
            assignments[i] = best;
            best_scores[i] = best_score;
            ++counts[best];
            for (std::size_t dim = 0; dim < d; ++dim)
                sums[best][dim] += unit_samples[i][dim];
        }

        for (std::size_t c = 0; c < k; ++c) {
            if (counts[c] == 0) {
                // Re-seed empty clusters from the currently worst represented
                // sample. The deterministic index tie-break keeps runs stable.
                std::size_t worst = 0;
                for (std::size_t i = 1; i < best_scores.size(); ++i) {
                    if (best_scores[i] < best_scores[worst]) worst = i;
                }
                centroids[c] = unit_samples[worst];
                best_scores[worst] = std::numeric_limits<float>::infinity();
                continue;
            }

            double norm2 = 0.0;
            for (float value : sums[c]) norm2 += static_cast<double>(value) * value;
            if (!(norm2 > 1e-24) || !std::isfinite(norm2)) {
                centroids[c] = unit_samples[(iteration * k + c) % unit_samples.size()];
                continue;
            }
            const float inv_norm = static_cast<float>(1.0 / std::sqrt(norm2));
            for (std::size_t dim = 0; dim < d; ++dim)
                centroids[c][dim] = sums[c][dim] * inv_norm;
        }
    }
    return true;
}


bool KMeans::trainSphericalBestOf(const std::vector<std::vector<float>>& samples,
                                  std::size_t k,
                                  std::size_t iterations,
                                  std::size_t restarts,
                                  std::vector<std::vector<float>>& centroids,
                                  std::uint32_t seed) {
    if (samples.empty() || restarts == 0) return false;
    const std::size_t d = samples.front().size();
    if (d == 0) return false;

    std::vector<std::vector<float>> unit_samples;
    unit_samples.reserve(samples.size());
    for (const auto& sample : samples) {
        if (sample.size() != d) return false;
        std::vector<float> unit(sample);
        double norm2 = 0.0;
        for (float value : unit) {
            if (!std::isfinite(value)) return false;
            norm2 += static_cast<double>(value) * value;
        }
        if (!(norm2 > 1e-24) || !std::isfinite(norm2)) return false;
        const float inv = static_cast<float>(1.0 / std::sqrt(norm2));
        for (float& value : unit) value *= inv;
        unit_samples.push_back(std::move(unit));
    }

    double best_objective = -std::numeric_limits<double>::infinity();
    std::vector<std::vector<float>> best_centroids;
    for (std::size_t restart = 0; restart < restarts; ++restart) {
        std::vector<std::vector<float>> candidate;
        const std::uint32_t trial_seed = seed + static_cast<std::uint32_t>(restart * 0x9E3779B9u);
        if (!trainSpherical(samples, k, iterations, candidate, trial_seed)) return false;
        double objective = 0.0;
        for (const auto& sample : unit_samples) {
            float best_score = -std::numeric_limits<float>::infinity();
            for (const auto& centroid : candidate) {
                const float score = simd::dot(sample.data(), centroid.data(), d);
                if (score > best_score) best_score = score;
            }
            objective += best_score;
        }
        objective /= static_cast<double>(unit_samples.size());
        if (objective > best_objective) {
            best_objective = objective;
            best_centroids.swap(candidate);
        }
    }
    if (best_centroids.empty()) return false;
    centroids.swap(best_centroids);
    return true;
}

} // namespace mse
