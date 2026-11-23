#include "vector/product_quantizer.hpp"
#include "common/binary_io.hpp"
#include "common/simd.hpp"
#include "vector/kmeans.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>

namespace mse {
namespace {

bool trainSubspaceKMeansPlusPlus(const std::vector<std::vector<float>>& samples,
                                 std::size_t k,
                                 std::size_t iterations,
                                 std::uint32_t seed,
                                 std::vector<std::vector<float>>& centroids) {
    if (samples.empty() || samples.front().empty() || k == 0 || iterations == 0) return false;
    const std::size_t n = samples.size();
    const std::size_t d = samples.front().size();
    for (const auto& sample : samples) {
        if (sample.size() != d) return false;
        for (float x : sample) if (!std::isfinite(x)) return false;
    }
    k = std::min(k, n);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<std::size_t> first_pick(0, n - 1);
    centroids.clear();
    centroids.reserve(k);
    std::vector<double> nearest(n, std::numeric_limits<double>::infinity());
    std::vector<std::uint8_t> selected(n, 0);
    const std::size_t first = first_pick(rng);
    centroids.push_back(samples[first]);
    selected[first] = 1;

    for (std::size_t c = 1; c < k; ++c) {
        const auto& latest = centroids.back();
        double total = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double dist = std::max(0.0, static_cast<double>(simd::squaredL2(
                samples[i].data(), latest.data(), d)));
            nearest[i] = std::min(nearest[i], dist);
            if (!selected[i]) total += nearest[i];
        }
        std::size_t next = n;
        if (total > 1e-24 && std::isfinite(total)) {
            std::vector<double> weights = nearest;
            for (std::size_t i = 0; i < n; ++i) if (selected[i]) weights[i] = 0.0;
            std::discrete_distribution<std::size_t> pick(weights.begin(), weights.end());
            next = pick(rng);
            if (next >= n || selected[next]) next = n;
        }
        if (next == n) {
            for (std::size_t i = 0; i < n; ++i) if (!selected[i]) { next = i; break; }
        }
        if (next == n) next = c % n;
        centroids.push_back(samples[next]);
        selected[next] = 1;
    }

    std::vector<double> sums(k * d, 0.0);
    std::vector<std::size_t> counts(k, 0);
    std::vector<double> best_distances(n, 0.0);
    std::vector<std::size_t> assignments(n, 0);
    for (std::size_t it = 0; it < iterations; ++it) {
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);
        for (std::size_t i = 0; i < n; ++i) {
            float best = std::numeric_limits<float>::infinity();
            std::size_t best_id = 0;
            for (std::size_t c = 0; c < k; ++c) {
                const float dist = simd::squaredL2(samples[i].data(), centroids[c].data(), d);
                if (dist < best) { best = dist; best_id = c; }
            }
            assignments[i] = best_id;
            best_distances[i] = best;
            ++counts[best_id];
            double* dst = sums.data() + best_id * d;
            for (std::size_t j = 0; j < d; ++j) dst[j] += samples[i][j];
        }
        for (std::size_t c = 0; c < k; ++c) {
            if (counts[c] == 0) {
                const auto worst = static_cast<std::size_t>(std::max_element(
                    best_distances.begin(), best_distances.end()) - best_distances.begin());
                centroids[c] = samples[worst];
                best_distances[worst] = -1.0;
                continue;
            }
            const double inv = 1.0 / static_cast<double>(counts[c]);
            for (std::size_t j = 0; j < d; ++j)
                centroids[c][j] = static_cast<float>(sums[c * d + j] * inv);
        }
    }
    return true;
}

} // namespace

ProductQuantizer::ProductQuantizer(std::size_t dimensions,
                                   std::size_t subquantizers,
                                   std::size_t codebook_size) {
    reset(dimensions, subquantizers, codebook_size);
}

bool ProductQuantizer::reset(std::size_t dimensions,
                             std::size_t subquantizers,
                             std::size_t codebook_size) {
    if (dimensions == 0 || subquantizers == 0 || codebook_size == 0 ||
        codebook_size > 256 || dimensions % subquantizers != 0) return false;
    dimensions_ = dimensions;
    m_ = subquantizers;
    ks_ = codebook_size;
    subdim_ = dimensions / subquantizers;
    trained_ = false;
    codebooks_.clear();
    rotations_.clear();
    return true;
}

bool ProductQuantizer::validateVector(const std::vector<float>& vector) const {
    if (vector.size() != dimensions_) return false;
    for (float x : vector) if (!std::isfinite(x)) return false;
    return true;
}

const float* ProductQuantizer::codeword(std::size_t subquantizer, std::size_t code) const {
    const std::size_t offset = (subquantizer * ks_ + code) * subdim_;
    return codebooks_.data() + offset;
}

bool ProductQuantizer::train(const std::vector<std::vector<float>>& samples,
                             std::size_t iterations,
                             std::size_t assignment_dimensions) {
    if (dimensions_ == 0 || m_ == 0 || ks_ == 0 || samples.empty() || iterations == 0) return false;
    for (const auto& v : samples) if (!validateVector(v)) return false;
    rotations_.clear();
    const std::size_t actual_k = std::min(ks_, samples.size());
    codebooks_.assign(m_ * ks_ * subdim_, 0.0f);
    for (std::size_t sub = 0; sub < m_; ++sub) {
        std::vector<std::vector<float>> subvectors;
        subvectors.reserve(samples.size());
        const std::size_t begin = sub * subdim_;
        for (const auto& v : samples) {
            subvectors.emplace_back(v.begin() + static_cast<std::ptrdiff_t>(begin),
                                    v.begin() + static_cast<std::ptrdiff_t>(begin + subdim_));
        }
        std::vector<std::vector<float>> centroids;
        if (!KMeans::train(subvectors, actual_k, iterations, centroids,
                          assignment_dimensions == 0 ? subdim_ : std::min(subdim_, assignment_dimensions),
                          static_cast<std::uint32_t>(42 + sub * 17))) return false;
        for (std::size_t c = 0; c < ks_; ++c) {
            const std::size_t source = std::min(c, actual_k - 1);
            const std::size_t dst = (sub * ks_ + c) * subdim_;
            std::copy(centroids[source].begin(), centroids[source].end(),
                      codebooks_.begin() + static_cast<std::ptrdiff_t>(dst));
        }
    }
    trained_ = true;
    return true;
}

bool ProductQuantizer::trainCodebooksKMeansPlusPlus(
    const std::vector<std::vector<float>>& samples,
    std::size_t iterations,
    std::uint32_t seed) {
    if (samples.empty() || iterations == 0) return false;
    for (const auto& sample : samples) if (!validateVector(sample)) return false;
    const std::size_t actual_k = std::min(ks_, samples.size());
    codebooks_.assign(m_ * ks_ * subdim_, 0.0f);
    for (std::size_t sub = 0; sub < m_; ++sub) {
        std::vector<std::vector<float>> subvectors;
        subvectors.reserve(samples.size());
        const std::size_t begin = sub * subdim_;
        for (const auto& v : samples) {
            subvectors.emplace_back(v.begin() + static_cast<std::ptrdiff_t>(begin),
                                    v.begin() + static_cast<std::ptrdiff_t>(begin + subdim_));
        }
        std::vector<std::vector<float>> centroids;
        if (!trainSubspaceKMeansPlusPlus(subvectors, actual_k, iterations,
                                         seed + static_cast<std::uint32_t>(sub * 7919), centroids)) return false;
        for (std::size_t c = 0; c < ks_; ++c) {
            const std::size_t source = std::min(c, actual_k - 1);
            const std::size_t dst = (sub * ks_ + c) * subdim_;
            std::copy(centroids[source].begin(), centroids[source].end(),
                      codebooks_.begin() + static_cast<std::ptrdiff_t>(dst));
        }
    }
    return true;
}

bool ProductQuantizer::applyRotation(const std::vector<float>& input,
                                     std::vector<float>& output) const {
    if (input.size() != dimensions_) return false;
    output = input;
    for (const auto& rotation : rotations_) {
        const float a = output[rotation.p];
        const float b = output[rotation.q];
        output[rotation.p] = rotation.cosine * a - rotation.sine * b;
        output[rotation.q] = rotation.sine * a + rotation.cosine * b;
    }
    return true;
}

bool ProductQuantizer::applyInverseRotation(const std::vector<float>& input,
                                            std::vector<float>& output) const {
    if (input.size() != dimensions_) return false;
    output = input;
    for (auto it = rotations_.rbegin(); it != rotations_.rend(); ++it) {
        const float a = output[it->p];
        const float b = output[it->q];
        output[it->p] = it->cosine * a + it->sine * b;
        output[it->q] = -it->sine * a + it->cosine * b;
    }
    return true;
}

bool ProductQuantizer::encodeTransformed(const std::vector<float>& vector,
                                         std::vector<std::uint8_t>& codes) const {
    if (vector.size() != dimensions_ || codebooks_.size() != m_ * ks_ * subdim_) return false;
    codes.resize(m_);
    for (std::size_t sub = 0; sub < m_; ++sub) {
        const std::size_t begin = sub * subdim_;
        float best_dist = std::numeric_limits<float>::infinity();
        std::size_t best = 0;
        for (std::size_t c = 0; c < ks_; ++c) {
            const float dist = simd::squaredL2(vector.data() + begin, codeword(sub, c), subdim_);
            if (dist < best_dist) { best_dist = dist; best = c; }
        }
        codes[sub] = static_cast<std::uint8_t>(best);
    }
    return true;
}

bool ProductQuantizer::reconstructTransformed(const std::vector<std::uint8_t>& codes,
                                              std::vector<float>& reconstructed) const {
    // Reconstruction is also used internally while CPU OPQ is being trained,
    // before trainCPU() commits trained_=true. Validate the codebook state
    // directly rather than requiring the public trained flag here.
    if (codes.size() != m_ || codebooks_.size() != m_ * ks_ * subdim_) return false;
    reconstructed.resize(dimensions_);
    for (std::size_t sub = 0; sub < m_; ++sub) {
        const std::size_t code = codes[sub];
        if (code >= ks_) return false;
        std::copy_n(codeword(sub, code), subdim_, reconstructed.data() + sub * subdim_);
    }
    return true;
}

bool ProductQuantizer::learnBlockOPQ(
    std::vector<std::vector<float>>& transformed_samples,
    const std::vector<std::vector<float>>& reconstructed_samples) {
    if (transformed_samples.empty() || transformed_samples.size() != reconstructed_samples.size()) return false;
    const std::size_t n = transformed_samples.size();
    // Mix dimensions across PQ subspaces using a compact block-orthogonal
    // Givens schedule. A 128-D block for 64-D subvectors couples adjacent PQ
    // groups; smaller subvectors use at least 16-D blocks.
    std::size_t block_size = std::max<std::size_t>(16, std::min<std::size_t>(128, subdim_ * 2));
    if (block_size < subdim_) block_size = subdim_;
    while (block_size % subdim_ != 0) ++block_size;
    block_size = std::min(block_size, dimensions_);

    bool changed = false;
    for (std::size_t block = 0; block < dimensions_; block += block_size) {
        const std::size_t width = std::min(block_size, dimensions_ - block);
        if (width < 2) continue;
        for (std::size_t offset = width / 2; offset >= 1; offset /= 2) {
            for (std::size_t i = 0; i + offset < width; ++i) {
                if ((i & offset) != 0) continue;
                const std::size_t p = block + i;
                const std::size_t q = block + i + offset;
                // OPQ rotations must couple coordinates belonging to different
                // product subquantizers; within-subquantizer rotations add no
                // representational capacity.
                if (p / subdim_ == q / subdim_) continue;
                double a_sum = 0.0;
                double b_sum = 0.0;
                for (std::size_t row = 0; row < n; ++row) {
                    const float xp = transformed_samples[row][p];
                    const float xq = transformed_samples[row][q];
                    const float yp = reconstructed_samples[row][p];
                    const float yq = reconstructed_samples[row][q];
                    a_sum += static_cast<double>(yp) * xp + static_cast<double>(yq) * xq;
                    b_sum += -static_cast<double>(yp) * xq + static_cast<double>(yq) * xp;
                }
                const double magnitude = std::hypot(a_sum, b_sum);
                if (!(magnitude > 1e-18) || !std::isfinite(magnitude)) continue;
                const float c = static_cast<float>(a_sum / magnitude);
                const float s = static_cast<float>(b_sum / magnitude);
                if (std::fabs(s) < 1e-5f) continue;
                for (auto& sample : transformed_samples) {
                    const float xp = sample[p];
                    const float xq = sample[q];
                    sample[p] = c * xp - s * xq;
                    sample[q] = s * xp + c * xq;
                }
                rotations_.push_back({static_cast<std::uint32_t>(p),
                                      static_cast<std::uint32_t>(q), c, s});
                changed = true;
            }
            if (offset == 1) break; // avoid unsigned underflow
        }
    }
    return changed;
}

bool ProductQuantizer::trainCPU(const std::vector<std::vector<float>>& samples,
                                std::size_t iterations,
                                bool enable_opq) {
    if (dimensions_ == 0 || m_ == 0 || ks_ == 0 || samples.empty() || iterations < 2) return false;
    for (const auto& sample : samples) if (!validateVector(sample)) return false;
    rotations_.clear();
    std::vector<std::vector<float>> transformed;
    transformed.reserve(samples.size());
    for (const auto& sample : samples) transformed.push_back(sample);

    const std::size_t warm_iterations = enable_opq ? std::max<std::size_t>(3, iterations / 3) : iterations;
    if (!trainCodebooksKMeansPlusPlus(transformed, warm_iterations, 0x51A7u)) return false;
    if (enable_opq && m_ > 1 && dimensions_ >= 16) {
        std::vector<std::vector<float>> reconstructed;
        reconstructed.reserve(transformed.size());
        std::vector<std::uint8_t> codes;
        for (const auto& sample : transformed) {
            if (!encodeTransformed(sample, codes)) return false;
            std::vector<float> decoded;
            if (!reconstructTransformed(codes, decoded)) return false;
            reconstructed.push_back(std::move(decoded));
        }
        if (learnBlockOPQ(transformed, reconstructed)) {
            const std::size_t final_iterations = std::max<std::size_t>(3, iterations - warm_iterations);
            if (!trainCodebooksKMeansPlusPlus(transformed, final_iterations, 0x0F0A5u)) return false;
        }
    }
    trained_ = true;
    return true;
}

bool ProductQuantizer::encode(const std::vector<float>& vector,
                              std::vector<std::uint8_t>& codes) const {
    if (!trained_ || !validateVector(vector)) return false;
    std::vector<float> transformed;
    if (!applyRotation(vector, transformed)) return false;
    return encodeTransformed(transformed, codes);
}

bool ProductQuantizer::encodeResidual(const std::vector<float>& vector,
                                      const std::vector<float>& centroid,
                                      std::vector<std::uint8_t>& codes) const {
    if (!trained_ || !validateVector(vector) || centroid.size() != dimensions_) return false;
    std::vector<float> residual(dimensions_);
    for (std::size_t d = 0; d < dimensions_; ++d) residual[d] = vector[d] - centroid[d];
    std::vector<float> transformed;
    if (!applyRotation(residual, transformed)) return false;
    return encodeTransformed(transformed, codes);
}

bool ProductQuantizer::buildDistanceTable(const std::vector<float>& query,
                                          std::vector<float>& table) const {
    if (!trained_ || !validateVector(query)) return false;
    std::vector<float> transformed;
    if (!applyRotation(query, transformed)) return false;
    table.resize(m_ * ks_);
    for (std::size_t sub = 0; sub < m_; ++sub) {
        const std::size_t begin = sub * subdim_;
        for (std::size_t c = 0; c < ks_; ++c)
            table[sub * ks_ + c] = simd::squaredL2(
                transformed.data() + begin, codeword(sub, c), subdim_);
    }
    return true;
}

bool ProductQuantizer::buildResidualDistanceTable(const std::vector<float>& query,
                                                   const std::vector<float>& centroid,
                                                   std::vector<float>& table) const {
    if (!trained_ || !validateVector(query) || centroid.size() != dimensions_) return false;
    std::vector<float> residual(dimensions_);
    for (std::size_t d = 0; d < dimensions_; ++d) residual[d] = query[d] - centroid[d];
    std::vector<float> transformed;
    if (!applyRotation(residual, transformed)) return false;
    table.resize(m_ * ks_);
    for (std::size_t sub = 0; sub < m_; ++sub) {
        const std::size_t begin = sub * subdim_;
        for (std::size_t c = 0; c < ks_; ++c)
            table[sub * ks_ + c] = simd::squaredL2(
                transformed.data() + begin, codeword(sub, c), subdim_);
    }
    return true;
}

bool ProductQuantizer::buildDotTable(const std::vector<float>& query,
                                     std::vector<float>& table) const {
    if (!trained_ || !validateVector(query)) return false;
    std::vector<float> transformed;
    if (!applyRotation(query, transformed)) return false;
    table.resize(m_ * ks_);
    for (std::size_t sub = 0; sub < m_; ++sub) {
        const std::size_t begin = sub * subdim_;
        for (std::size_t c = 0; c < ks_; ++c)
            table[sub * ks_ + c] = simd::dot(
                transformed.data() + begin, codeword(sub, c), subdim_);
    }
    return true;
}

bool ProductQuantizer::reconstructedNorm(const std::vector<std::uint8_t>& codes,
                                         float& norm) const {
    norm = 0.0f;
    if (!trained_ || codes.size() != m_) return false;
    double norm2 = 0.0;
    for (std::size_t sub = 0; sub < m_; ++sub) {
        if (static_cast<std::size_t>(codes[sub]) >= ks_) return false;
        const float* cw = codeword(sub, codes[sub]);
        for (std::size_t j = 0; j < subdim_; ++j)
            norm2 += static_cast<double>(cw[j]) * cw[j];
    }
    if (!(norm2 >= 0.0) || !std::isfinite(norm2)) return false;
    norm = static_cast<float>(std::sqrt(norm2));
    return std::isfinite(norm);
}

bool ProductQuantizer::buildReconstructedDotTable(const std::vector<float>& query,
                                                  const std::vector<float>& centroid,
                                                  std::vector<float>& table) const {
    if (!trained_ || !validateVector(query) || centroid.size() != dimensions_) return false;
    std::vector<float> transformed_query;
    if (!applyRotation(query, transformed_query)) return false;
    table.resize(m_ * ks_);
    for (std::size_t sub = 0; sub < m_; ++sub) {
        const std::size_t begin = sub * subdim_;
        const float centroid_dot = simd::dot(query.data() + begin, centroid.data() + begin, subdim_);
        for (std::size_t code = 0; code < ks_; ++code) {
            table[sub * ks_ + code] = centroid_dot +
                simd::dot(transformed_query.data() + begin, codeword(sub, code), subdim_);
        }
    }
    return true;
}

bool ProductQuantizer::reconstructedResidualNorm(const std::vector<float>& centroid,
                                                 const std::vector<std::uint8_t>& codes,
                                                 float& norm) const {
    norm = 0.0f;
    if (!trained_ || centroid.size() != dimensions_ || codes.size() != m_) return false;
    std::vector<float> transformed_residual;
    if (!reconstructTransformed(codes, transformed_residual)) return false;
    std::vector<float> residual;
    if (!applyInverseRotation(transformed_residual, residual)) return false;
    double norm2 = 0.0;
    for (std::size_t d = 0; d < dimensions_; ++d) {
        const double value = static_cast<double>(centroid[d]) + residual[d];
        if (!std::isfinite(value)) return false;
        norm2 += value * value;
    }
    if (!std::isfinite(norm2) || norm2 < 0.0) return false;
    norm = static_cast<float>(std::sqrt(norm2));
    return std::isfinite(norm);
}

float ProductQuantizer::adcDistance(const std::vector<float>& query,
                                    const std::vector<std::uint8_t>& codes) const {
    std::vector<float> table;
    if (!buildDistanceTable(query, table) || codes.size() != m_) return std::numeric_limits<float>::infinity();
    float total = 0.0f;
    for (std::size_t sub = 0; sub < m_; ++sub) {
        if (codes[sub] >= ks_) return std::numeric_limits<float>::infinity();
        total += table[sub * ks_ + codes[sub]];
    }
    return total;
}

float ProductQuantizer::adcResidualDistance(const std::vector<float>& query,
                                            const std::vector<float>& centroid,
                                            const std::vector<std::uint8_t>& codes) const {
    std::vector<float> table;
    if (!buildResidualDistanceTable(query, centroid, table) || codes.size() != m_) return std::numeric_limits<float>::infinity();
    float total = 0.0f;
    for (std::size_t sub = 0; sub < m_; ++sub) {
        if (codes[sub] >= ks_) return std::numeric_limits<float>::infinity();
        total += table[sub * ks_ + codes[sub]];
    }
    return total;
}

bool ProductQuantizer::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    BinaryWriter w(out);
    const std::uint32_t magic = 0x50515133u; // PQQ3: includes CPU OPQ rotations
    const std::uint64_t d = dimensions_, m = m_, ks = ks_;
    const std::uint8_t trained = trained_ ? 1 : 0;
    const std::uint64_t rotation_count = rotations_.size();
    if (!w.write(magic) || !w.write(d) || !w.write(m) || !w.write(ks) ||
        !w.write(trained) || !w.write(rotation_count)) return false;
    for (const auto& rotation : rotations_) {
        if (!w.write(rotation.p) || !w.write(rotation.q) ||
            !w.write(rotation.cosine) || !w.write(rotation.sine)) return false;
    }
    const std::uint64_t n = codebooks_.size();
    if (!w.write(n)) return false;
    if (n) out.write(reinterpret_cast<const char*>(codebooks_.data()),
                     static_cast<std::streamsize>(n * sizeof(float)));
    return static_cast<bool>(out);
}

bool ProductQuantizer::load(const std::string& path) {
    ProductQuantizer loaded;
    if (!loaded.loadValidated(path)) return false;
    *this = std::move(loaded);
    return true;
}

bool ProductQuantizer::loadValidated(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    BinaryReader r(in);
    std::uint32_t magic = 0;
    std::uint64_t d = 0, m = 0, ks = 0, n = 0, rotation_count = 0;
    std::uint8_t trained = 0;
    if (!r.read(magic) || (magic != 0x50515132u && magic != 0x50515133u) ||
        !r.read(d) || !r.read(m) || !r.read(ks) || !r.read(trained)) return false;
    if (d == 0 || d > 100000 || m == 0 || m > d || ks == 0 || ks > 256 || d % m != 0) return false;
    if (magic == 0x50515133u && !r.read(rotation_count)) return false;
    if (trained > 1 || rotation_count > d * 64ULL || !r.hasElements(rotation_count, 16)) return false;
    if (!reset(static_cast<std::size_t>(d), static_cast<std::size_t>(m), static_cast<std::size_t>(ks))) return false;
    rotations_.reserve(static_cast<std::size_t>(rotation_count));
    for (std::uint64_t i = 0; i < rotation_count; ++i) {
        GivensRotation rotation;
        if (!r.read(rotation.p) || !r.read(rotation.q) ||
            !r.read(rotation.cosine) || !r.read(rotation.sine)) return false;
        if (rotation.p >= dimensions_ || rotation.q >= dimensions_ || rotation.p == rotation.q ||
            !std::isfinite(rotation.cosine) || !std::isfinite(rotation.sine) ||
            std::fabs(rotation.cosine * rotation.cosine + rotation.sine * rotation.sine - 1.0f) > 1e-3f)
            return false;
        rotations_.push_back(rotation);
    }
    if (!r.read(n) || n != m_ * ks_ * subdim_ || !r.hasElements(n, sizeof(float))) return false;
    codebooks_.resize(static_cast<std::size_t>(n));
    if (n) in.read(reinterpret_cast<char*>(codebooks_.data()), static_cast<std::streamsize>(n * sizeof(float)));
    if (!in) return false;
    for (float value : codebooks_) if (!std::isfinite(value)) return false;
    if (in.peek() != std::char_traits<char>::eof()) return false;
    trained_ = trained != 0;
    return true;
}

} // namespace mse
