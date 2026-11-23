#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mse {

class ProductQuantizer {
public:
    ProductQuantizer() = default;
    ProductQuantizer(std::size_t dimensions, std::size_t subquantizers, std::size_t codebook_size);

    bool reset(std::size_t dimensions, std::size_t subquantizers, std::size_t codebook_size);
    // Legacy L2 trainer with optional projected assignment.
    bool train(const std::vector<std::vector<float>>& samples,
               std::size_t iterations = 6,
               std::size_t assignment_dimensions = 0);
    // Full-subvector assignment and deterministic k-means++ codebooks.
    // The optional block-orthogonal OPQ rotation keeps encoding and
    // cosine scoring in the same coordinate system.
    bool trainCPU(const std::vector<std::vector<float>>& samples,
                  std::size_t iterations = 20,
                  bool enable_opq = true);

    bool trained() const noexcept { return trained_; }
    std::size_t dimensions() const noexcept { return dimensions_; }
    std::size_t subquantizers() const noexcept { return m_; }
    std::size_t codebookSize() const noexcept { return ks_; }
    std::size_t subvectorDimensions() const noexcept { return subdim_; }
    bool hasOPQRotation() const noexcept { return !rotations_.empty(); }

    bool encode(const std::vector<float>& vector, std::vector<std::uint8_t>& codes) const;
    bool encodeResidual(const std::vector<float>& vector,
                        const std::vector<float>& centroid,
                        std::vector<std::uint8_t>& codes) const;

    float adcDistance(const std::vector<float>& query,
                      const std::vector<std::uint8_t>& codes) const;
    float adcResidualDistance(const std::vector<float>& query,
                              const std::vector<float>& centroid,
                              const std::vector<std::uint8_t>& codes) const;

    bool buildDistanceTable(const std::vector<float>& query,
                            std::vector<float>& table) const;
    bool buildResidualDistanceTable(const std::vector<float>& query,
                                    const std::vector<float>& centroid,
                                    std::vector<float>& table) const;

    // CPU cosine/inner-product helpers. PQ codewords are in the OPQ-rotated
    // coordinate system; these helpers preserve exact cosine geometry.
    bool buildDotTable(const std::vector<float>& query,
                       std::vector<float>& table) const;
    bool reconstructedNorm(const std::vector<std::uint8_t>& codes,
                           float& norm) const;
    bool buildReconstructedDotTable(const std::vector<float>& query,
                                    const std::vector<float>& centroid,
                                    std::vector<float>& table) const;
    bool reconstructedResidualNorm(const std::vector<float>& centroid,
                                   const std::vector<std::uint8_t>& codes,
                                   float& norm) const;

    bool save(const std::string& path) const;
    bool load(const std::string& path);

private:
    bool loadValidated(const std::string& path);
    struct GivensRotation {
        std::uint32_t p = 0;
        std::uint32_t q = 0;
        float cosine = 1.0f;
        float sine = 0.0f;
    };

    std::size_t dimensions_ = 0;
    std::size_t m_ = 0;
    std::size_t ks_ = 0;
    std::size_t subdim_ = 0;
    bool trained_ = false;

    // Layout: [subquantizer][codeword][subvector dimension].
    std::vector<float> codebooks_;
    // Ordered sequence of orthogonal Givens rotations. Storing the sequence
    // keeps memory and apply cost O(D log block_size), not O(D^2).
    std::vector<GivensRotation> rotations_;

    const float* codeword(std::size_t subquantizer, std::size_t code) const;
    bool validateVector(const std::vector<float>& vector) const;
    bool applyRotation(const std::vector<float>& input, std::vector<float>& output) const;
    bool applyInverseRotation(const std::vector<float>& input, std::vector<float>& output) const;
    bool encodeTransformed(const std::vector<float>& vector,
                           std::vector<std::uint8_t>& codes) const;
    bool reconstructTransformed(const std::vector<std::uint8_t>& codes,
                                std::vector<float>& reconstructed) const;
    bool trainCodebooksKMeansPlusPlus(const std::vector<std::vector<float>>& samples,
                                      std::size_t iterations,
                                      std::uint32_t seed);
    bool learnBlockOPQ(std::vector<std::vector<float>>& transformed_samples,
                       const std::vector<std::vector<float>>& reconstructed_samples);
};

} // namespace mse
