#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace mse {

class KMeans {
public:
    // Trains a compact coarse/codebook quantizer. When coarse_dimensions is
    // smaller than dimensions, assignment uses a deterministic sampled
    // subset of dimensions while centroid updates retain full dimensions.
    static bool train(const std::vector<std::vector<float>>& samples,
                      std::size_t k,
                      std::size_t iterations,
                      std::vector<std::vector<float>>& centroids,
                      std::size_t coarse_dimensions = 0,
                      std::uint32_t seed = 42);

    // Spherical k-means for cosine / inner-product retrieval. Samples and
    // centroids are normalized, assignment maximizes cosine similarity, and
    // deterministic k-means++ initialization is used. The legacy train()
    // implementation remains unchanged for existing index/GPU paths.
    static bool trainSpherical(const std::vector<std::vector<float>>& samples,
                               std::size_t k,
                               std::size_t iterations,
                               std::vector<std::vector<float>>& centroids,
                               std::uint32_t seed = 42);
    // Run deterministic independent spherical k-means++ restarts and keep
    // the model with the best mean cosine assignment objective.
    static bool trainSphericalBestOf(const std::vector<std::vector<float>>& samples,
                                     std::size_t k,
                                     std::size_t iterations,
                                     std::size_t restarts,
                                     std::vector<std::vector<float>>& centroids,
                                     std::uint32_t seed = 42);

private:
    static std::vector<std::size_t> chooseDimensions(std::size_t dimensions,
                                                     std::size_t coarse_dimensions);
};

} // namespace mse
