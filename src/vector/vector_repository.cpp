#include "vector/vector_repository.hpp"
#include "vector/half.hpp"
#include "common/binary_io.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>

#if defined(__F16C__)
#include <immintrin.h>
#endif

namespace mse {
namespace {

// Independent SIMD lanes avoid a serial accumulation dependency.
// Use double products and sums to handle cancellation, large finite queries
// and near-tied scores.
double dotHalfFloat(const std::uint16_t* half_values,
                    const float* query,
                    std::size_t dimensions) noexcept {
    double dot = 0.0;
    std::size_t i = 0;
#if defined(__F16C__)
    __m256d lo = _mm256_setzero_pd();
    __m256d hi = _mm256_setzero_pd();
    for (; i + 8 <= dimensions; i += 8) {
        const __m128i packed = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(half_values + i));
        const __m256 floats = _mm256_cvtph_ps(packed);
        const __m256 q = _mm256_loadu_ps(query + i);
        lo = _mm256_add_pd(lo, _mm256_mul_pd(
            _mm256_cvtps_pd(_mm256_castps256_ps128(floats)),
            _mm256_cvtps_pd(_mm256_castps256_ps128(q))));
        hi = _mm256_add_pd(hi, _mm256_mul_pd(
            _mm256_cvtps_pd(_mm256_extractf128_ps(floats, 1)),
            _mm256_cvtps_pd(_mm256_extractf128_ps(q, 1))));
    }
    alignas(32) double lanes[4];
    _mm256_store_pd(lanes, _mm256_add_pd(lo, hi));
    dot = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
#endif
    for (; i < dimensions; ++i) {
        dot += static_cast<double>(halfToFloat(half_values[i])) * query[i];
    }
    return dot;
}

} // namespace

VectorRepository::VectorRepository(std::size_t dimensions) : dimensions_(dimensions) {}

void VectorRepository::clear() {
#ifdef MSE_GPU_FLAT_RESIDENCY
    auto gpu_write = gpu_generation_.beginMutation();
#endif
    dimensions_ = 0;
    doc_ids_.clear();
    data_.clear();
    norm_by_row_.clear();
    row_by_doc_.clear();
    deleted_.clear();
}

bool VectorRepository::setDimensions(std::size_t dimensions) {
    if (dimensions == 0) return false;
#ifdef MSE_GPU_FLAT_RESIDENCY
    auto gpu_write = gpu_generation_.beginMutation();
#endif
    if (!doc_ids_.empty() && dimensions != dimensions_) return false;
    dimensions_ = dimensions;
    return true;
}

bool VectorRepository::add(std::uint32_t doc_id, const std::vector<float>& vector) {
#ifdef MSE_GPU_FLAT_RESIDENCY
    auto gpu_write = gpu_generation_.beginMutation();
#endif
    return appendRow(doc_id, vector);
}

bool VectorRepository::appendRow(std::uint32_t doc_id, const std::vector<float>& vector) {
    if (doc_id == 0 || vector.empty()) return false;
    if (dimensions_ != 0 && vector.size() != dimensions_) return false;
    if (row_by_doc_.find(doc_id) != row_by_doc_.end()) return false;

    for (float x : vector) {
        if (!std::isfinite(x)) return false;
    }

    // Validate the decoded FP16 row before committing the ID.
    // A finite FP32 input can overflow half precision, and a tiny nonzero row
    // can round to all zeros. Neither is a valid row for cosine scoring.
    std::vector<std::uint16_t> quantized;
    quantized.reserve(vector.size());
    double quantizedNorm2 = 0.0;
    for (float x : vector) {
        const std::uint16_t half = floatToHalf(x);
        quantized.push_back(half);
        const double value = static_cast<double>(halfToFloat(half));
        quantizedNorm2 += value * value;
    }
    if (!(quantizedNorm2 > 0.0) || !std::isfinite(quantizedNorm2)) return false;
    const std::size_t row = doc_ids_.size();
    const auto data_size = data_.size();
    try {
        doc_ids_.push_back(doc_id);
        deleted_.push_back(0);
        data_.insert(data_.end(), quantized.begin(), quantized.end());
        norm_by_row_.push_back(std::sqrt(quantizedNorm2));
        row_by_doc_.emplace(doc_id, row);
    } catch (...) {
        truncateRows(row, data_size);
        throw;
    }
    dimensions_ = vector.size();
    return true;
}

void VectorRepository::undoLastAdd(std::size_t previous_width) noexcept {
    row_by_doc_.erase(doc_ids_.back());
    truncateRows(size() - 1, data_.size() - dimensions_);
    dimensions_ = previous_width;
}

void VectorRepository::truncateRows(std::size_t rows, std::size_t half_values) noexcept {
    doc_ids_.resize(rows);
    deleted_.resize(rows);
    norm_by_row_.resize(rows);
    data_.resize(half_values);
}

bool VectorRepository::remove(std::uint32_t doc_id) {
#ifdef MSE_GPU_FLAT_RESIDENCY
    auto gpu_write = gpu_generation_.beginMutation();
#endif
    auto it = row_by_doc_.find(doc_id);
    if (it == row_by_doc_.end()) return false;
    deleted_[it->second] = 1;
    return true;
}

bool VectorRepository::contains(std::uint32_t doc_id) const {
    auto it = row_by_doc_.find(doc_id);
    return it != row_by_doc_.end() && deleted_[it->second] == 0;
}

bool VectorRepository::containsStored(std::uint32_t doc_id) const {
    return row_by_doc_.find(doc_id) != row_by_doc_.end();
}

std::size_t VectorRepository::rowOf(std::uint32_t doc_id) const {
    auto it = row_by_doc_.find(doc_id);
    return it == row_by_doc_.end() ? std::numeric_limits<std::size_t>::max() : it->second;
}

std::uint32_t VectorRepository::docIdAt(std::size_t row) const {
    if (row >= doc_ids_.size()) return 0;
    return doc_ids_[row];
}

VectorRepository::CosineQuery::CosineQuery(
    const VectorRepository& repository,
    const std::vector<float>& query) noexcept
    : repository_(&repository), query_(&query) {
    query_shape_valid_ = query.size() == repository.dimensions_ &&
                         repository.norm_by_row_.size() == repository.doc_ids_.size();
    if (!query_shape_valid_) return;

    double query_norm2 = 0.0;
    for (float value : query) {
        query_norm2 += static_cast<double>(value) * value;
    }
    // This mirrors cosineImpl's handling of zero and non-finite inputs: zero
    // norms score 0, while NaNs continue to propagate through normal arithmetic.
    query_norm_ = std::sqrt(query_norm2);
}

float VectorRepository::CosineQuery::scoreRow(std::size_t row) const noexcept {
    if (!repository_ || !query_ || !query_shape_valid_ ||
        row >= repository_->doc_ids_.size() || query_norm_ <= 0.0) return 0.0f;

    const std::size_t dimensions = repository_->dimensions_;
    const std::size_t base = row * dimensions;
    if (base > repository_->data_.size() ||
        dimensions > repository_->data_.size() - base) return 0.0f;

    const double vector_norm = repository_->norm_by_row_[row];
    if (vector_norm <= 0.0) return 0.0f;
    const double dot = dotHalfFloat(repository_->data_.data() + base,
                                    query_->data(), dimensions);
    return static_cast<float>(dot / (query_norm_ * vector_norm));
}

float VectorRepository::CosineQuery::scoreIncludingDeleted(
    std::uint32_t doc_id, bool* is_live) const noexcept {
    if (is_live) *is_live = false;
    if (!repository_) return 0.0f;
    const auto it = repository_->row_by_doc_.find(doc_id);
    if (it == repository_->row_by_doc_.end()) return 0.0f;
    const std::size_t row = it->second;
    const bool live = row < repository_->deleted_.size() && repository_->deleted_[row] == 0;
    if (is_live) *is_live = live;
    return scoreRow(row);
}

bool VectorRepository::CosineQuery::scoreLive(
    std::uint32_t doc_id, float& score) const noexcept {
    score = 0.0f;
    if (!repository_) return false;
    const auto it = repository_->row_by_doc_.find(doc_id);
    if (it == repository_->row_by_doc_.end()) return false;
    const std::size_t row = it->second;
    if (row >= repository_->deleted_.size() || repository_->deleted_[row] != 0) return false;
    score = scoreRow(row);
    return true;
}

bool VectorRepository::CosineQuery::scoreLiveAtRow(
    std::size_t row, float& score) const noexcept {
    score = 0.0f;
    if (!repository_ || row >= repository_->doc_ids_.size() ||
        row >= repository_->deleted_.size() || repository_->deleted_[row] != 0) return false;
    score = scoreRow(row);
    return true;
}

float VectorRepository::CosineQuery::scoreIncludingDeletedAtRow(
    std::size_t row, bool* is_live) const noexcept {
    const bool live = repository_ && row < repository_->doc_ids_.size() &&
                      row < repository_->deleted_.size() && repository_->deleted_[row] == 0;
    if (is_live) *is_live = live;
    return scoreRow(row);
}

float VectorRepository::cosine(std::uint32_t doc_id, const std::vector<float>& query) const {
    return cosineImpl(doc_id, query, false);
}

float VectorRepository::cosineIncludingDeleted(std::uint32_t doc_id,
                                               const std::vector<float>& query) const {
    return cosineImpl(doc_id, query, true);
}

float VectorRepository::cosineImpl(std::uint32_t doc_id,
                                   const std::vector<float>& query,
                                   bool include_deleted) const {
    auto it = row_by_doc_.find(doc_id);
    if (it == row_by_doc_.end() ||
        (!include_deleted && deleted_[it->second] != 0) ||
        query.size() != dimensions_ || norm_by_row_.size() != doc_ids_.size()) return 0.0f;
    const std::size_t row = it->second;
    const std::size_t base = row * dimensions_;

    double dot = 0.0;
    double qnorm2 = 0.0;
    for (std::size_t i = 0; i < dimensions_; ++i) {
        const float v = halfToFloat(data_[base + i]);
        const float q = query[i];
        dot += static_cast<double>(v) * q;
        qnorm2 += static_cast<double>(q) * q;
    }
    const double vnorm = norm_by_row_[row];
    if (qnorm2 <= 0.0 || vnorm <= 0.0) return 0.0f;
    return static_cast<float>(dot / (std::sqrt(qnorm2) * vnorm));
}

void VectorRepository::cosineBatch(const std::vector<std::uint32_t>& doc_ids,
                                  const std::vector<float>& query,
                                  std::vector<float>& scores) const {
    scores.assign(doc_ids.size(), 0.0f);
    if (query.size() != dimensions_ || norm_by_row_.size() != doc_ids_.size()) return;

    double qnorm2 = 0.0;
    for (float value : query) qnorm2 += static_cast<double>(value) * value;
    if (qnorm2 <= 0.0 || !std::isfinite(qnorm2)) return;
    const double qnorm = std::sqrt(qnorm2);

    for (std::size_t j = 0; j < doc_ids.size(); ++j) {
        const auto it = row_by_doc_.find(doc_ids[j]);
        if (it == row_by_doc_.end()) continue;
        const std::size_t row = it->second;
        if (deleted_[row] != 0) continue;
        const double vnorm = norm_by_row_[row];
        if (!(vnorm > 0.0) || !std::isfinite(vnorm)) continue;
        const std::size_t base = row * dimensions_;
        const double dot = dotHalfFloat(data_.data() + base, query.data(), dimensions_);
        scores[j] = static_cast<float>(dot / (qnorm * vnorm));
    }
}

void VectorRepository::copyVector(std::uint32_t doc_id, std::vector<float>& out) const {
    out.clear();
    auto it = row_by_doc_.find(doc_id);
    if (it == row_by_doc_.end() || deleted_[it->second] != 0) return;
    const std::size_t base = it->second * dimensions_;
    out.resize(dimensions_);
    for (std::size_t i = 0; i < dimensions_; ++i) out[i] = halfToFloat(data_[base + i]);
}

bool VectorRepository::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    BinaryWriter w(out);
    const std::uint32_t magic = 0x56454332u; // VEC2
    const std::uint64_t n = doc_ids_.size();
    const std::uint64_t d = dimensions_;
    if (!w.write(magic) || !w.write(n) || !w.write(d)) return false;
    if (n) {
        out.write(reinterpret_cast<const char*>(doc_ids_.data()), static_cast<std::streamsize>(n * sizeof(std::uint32_t)));
        out.write(reinterpret_cast<const char*>(deleted_.data()), static_cast<std::streamsize>(n * sizeof(std::uint8_t)));
        out.write(reinterpret_cast<const char*>(data_.data()), static_cast<std::streamsize>(n * d * sizeof(std::uint16_t)));
    }
    return static_cast<bool>(out);
}

bool VectorRepository::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    BinaryReader r(in);
    std::uint32_t magic = 0;
    std::uint64_t n = 0, d = 0;
    if (!r.read(magic) || magic != 0x56454332u || !r.read(n) || !r.read(d)) return false;
    if (d == 0 || d > 100000 || n > 100000000ULL) return false;
    if (n > std::numeric_limits<std::size_t>::max() / d) return false;
    if (!r.hasElements(n, 5 + 2*d)) return false;

    VectorRepository loaded(static_cast<std::size_t>(d));
    loaded.doc_ids_.resize(static_cast<std::size_t>(n));
    loaded.deleted_.resize(static_cast<std::size_t>(n));
    loaded.data_.resize(static_cast<std::size_t>(n * d));
    in.read(reinterpret_cast<char*>(loaded.doc_ids_.data()), static_cast<std::streamsize>(n * sizeof(std::uint32_t)));
    in.read(reinterpret_cast<char*>(loaded.deleted_.data()), static_cast<std::streamsize>(n * sizeof(std::uint8_t)));
    in.read(reinterpret_cast<char*>(loaded.data_.data()), static_cast<std::streamsize>(n * d * sizeof(std::uint16_t)));
    if (!in) return false;
    loaded.row_by_doc_.reserve(static_cast<std::size_t>(n * 1.3) + 1);
    loaded.norm_by_row_.resize(static_cast<std::size_t>(n), 0.0);
    for (std::size_t i = 0; i < loaded.doc_ids_.size(); ++i) {
        if (loaded.deleted_[i] > 1 || loaded.doc_ids_[i] == 0 || !loaded.row_by_doc_.emplace(loaded.doc_ids_[i], i).second) return false;
        double norm2 = 0.0;
        const std::size_t base = i * loaded.dimensions_;
        for (std::size_t d_idx = 0; d_idx < loaded.dimensions_; ++d_idx) {
            const double value = static_cast<double>(halfToFloat(loaded.data_[base + d_idx]));
            norm2 += value * value;
        }
        if (!(norm2 > 0.0) || !std::isfinite(norm2)) return false;
        loaded.norm_by_row_[i] = std::sqrt(norm2);
    }
    if (in.peek() != std::char_traits<char>::eof()) return false;
#ifdef MSE_GPU_FLAT_RESIDENCY
    auto gpu_write = gpu_generation_.beginMutation();
#endif
    *this = std::move(loaded);
    return true;
}

} // namespace mse
