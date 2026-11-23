#include "vector/ivf_pq_index.hpp"
#include "add_transaction.hpp"
#include "vector/kmeans.hpp"
#include "common/simd.hpp"
#include "common/binary_io.hpp"
#include "common/cpu_pq_scan.hpp"
#include "gpu/cuda_backend.hpp"
#include "gpu/ivfpq_dispatch.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <queue>
#include <unordered_set>

namespace mse {

IVFPQIndex::IVFPQIndex(VectorRepository& repository,
                       std::size_t nlist,
                       std::size_t nprobe,
                       std::size_t m,
                       std::size_t ks,
                       std::size_t ivf_train_samples,
                       std::size_t pq_train_samples,
                       std::size_t train_iterations,
                       bool use_gpu,
                       std::size_t ivf_train_iterations,
                       std::size_t rerank_candidates,
                       float candidate_scan_fraction)
    : repository_(repository),
      nlist_(std::max<std::size_t>(1, nlist)),
      nprobe_(std::max<std::size_t>(1, nprobe)),
      m_(std::max<std::size_t>(1, m)),
      ks_(std::min<std::size_t>(256, std::max<std::size_t>(1, ks))),
      ivf_train_samples_(std::max<std::size_t>(256, ivf_train_samples)),
      pq_train_samples_(std::max<std::size_t>(256, pq_train_samples)),
      train_iterations_(std::max<std::size_t>(2, train_iterations)),
      ivf_train_iterations_(std::max<std::size_t>(2, ivf_train_iterations)),
      rerank_candidates_(std::max<std::size_t>(10, rerank_candidates)),
      candidate_scan_fraction_(std::max(0.05f, std::min(1.0f, candidate_scan_fraction))),
      use_gpu_(use_gpu),
      // Train and load the same cosine model for CPU and CUDA.
      // Device availability matters only when dispatching a search.
      cpu_mode_(true),
      pq_(repository.dimensions(), m_, ks_) {}

std::size_t IVFPQIndex::nearestCentroid(const std::vector<float>& vector) const {
    if (cpu_mode_) {
        std::size_t best = 0;
        float best_score = -std::numeric_limits<float>::infinity();
        for (std::size_t c = 0; c < nlist_; ++c) {
            const std::size_t base = c * dimensions_;
            const float norm = c < centroid_norms_.size() ? centroid_norms_[c] : 0.0f;
            if (!(norm > 1e-12f)) continue;
            // ||query|| is constant for all centroids, so it can be omitted
            // when ranking cosine similarities.
            const float score = simd::dot(vector.data(), centroids_.data() + base, dimensions_) / norm;
            if (score > best_score) { best_score = score; best = c; }
        }
        return best;
    }

    std::size_t best = 0;
    float best_dist = std::numeric_limits<float>::infinity();
    for (std::size_t c = 0; c < nlist_; ++c) {
        const std::size_t base = c * dimensions_;
        const float dist = simd::squaredL2(vector.data(), centroids_.data() + base, dimensions_);
        if (dist < best_dist) { best_dist = dist; best = c; }
    }
    return best;
}

bool IVFPQIndex::setCpuSearchParameters(std::size_t probes, float scan_fraction,
                                       std::size_t rerank_candidates) {
    if (!cpu_mode_ || probes == 0 || probes > nlist_ || rerank_candidates < 10 ||
        !std::isfinite(scan_fraction) || scan_fraction < 0.05f || scan_fraction > 1.0f) return false;
    nprobe_ = probes;
    candidate_scan_fraction_ = scan_fraction;
    rerank_candidates_ = rerank_candidates;
    return true;
}

bool IVFPQIndex::centroidVector(std::size_t list, std::vector<float>& out) const {
    if (list >= nlist_ || dimensions_ == 0 || centroids_.size() != nlist_ * dimensions_) return false;
    const std::size_t base = list * dimensions_;
    out.assign(centroids_.begin() + static_cast<std::ptrdiff_t>(base),
               centroids_.begin() + static_cast<std::ptrdiff_t>(base + dimensions_));
    return true;
}

void IVFPQIndex::refreshCentroidNorms() {
    centroid_norms_.clear();
    if (dimensions_ == 0 || centroids_.size() != nlist_ * dimensions_) return;
    centroid_norms_.resize(nlist_, 0.0f);
    for (std::size_t c = 0; c < nlist_; ++c) {
        const float* center = centroids_.data() + c * dimensions_;
        double norm2 = 0.0;
        for (std::size_t d = 0; d < dimensions_; ++d)
            norm2 += static_cast<double>(center[d]) * center[d];
        if (norm2 > 0.0 && std::isfinite(norm2))
            centroid_norms_[c] = static_cast<float>(std::sqrt(norm2));
    }
}

bool IVFPQIndex::rebuildReconstructedInverseNorms() {
    reconstructed_inverse_norms_.clear();
    if (!cpu_mode_) return true;
    if (!trained_ || list_ids_.size() != nlist_ || list_codes_.size() != nlist_ ||
        centroids_.size() != nlist_ * dimensions_) return false;

    reconstructed_inverse_norms_.resize(nlist_);
    for (std::size_t list = 0; list < nlist_; ++list) {
        if (list_codes_[list].size() != list_ids_[list].size() * m_) return false;
        std::vector<float> centroid;
        if (!centroidVector(list, centroid)) return false;
        auto& inverse_norms = reconstructed_inverse_norms_[list];
        inverse_norms.reserve(list_ids_[list].size());
        std::vector<std::uint8_t> code(m_);
        for (std::size_t i = 0; i < list_ids_[list].size(); ++i) {
            std::copy_n(list_codes_[list].data() + i * m_, m_, code.data());
            float norm = 0.0f;
            if (!pq_.reconstructedResidualNorm(centroid, code, norm)) return false;
            inverse_norms.push_back(norm > 1e-12f ? 1.0f / norm : 0.0f);
        }
    }
    return true;
}

bool IVFPQIndex::encodeIntoList(std::uint32_t doc_id, AddTransaction* transaction) {
    if (!trained_ || !repository_.contains(doc_id)) return false;
    // The shared cosine model requires unique document membership across all lists.
    if (cpu_mode_ && indexed_doc_ids_.find(doc_id) != indexed_doc_ids_.end()) return false;
    std::vector<float> v, centroid;
    repository_.copyVector(doc_id, v);
    if (v.empty()) return false;
    const std::size_t list = nearestCentroid(v);
    if (!centroidVector(list, centroid)) return false;
    std::vector<std::uint8_t> code;
    if (!pq_.encodeResidual(v, centroid, code)) return false;

    float reconstructed_norm = 0.0f;
    if (cpu_mode_ && !pq_.reconstructedResidualNorm(centroid, code, reconstructed_norm)) return false;
    const float reconstructed_inverse_norm = reconstructed_norm > 1e-12f
        ? 1.0f / reconstructed_norm : 0.0f;
    if (transaction) {
        transaction->trackAppend(list_ids_[list]);
        transaction->trackAppend(list_codes_[list]);
        if (cpu_mode_) {
            // A trained CPU model has one norm bucket for every list.
            if (reconstructed_inverse_norms_.size() != nlist_) return false;
            transaction->trackAppend(reconstructed_inverse_norms_[list]);
            transaction->record([this, doc_id]() noexcept { indexed_doc_ids_.erase(doc_id); });
        }
    }
    list_ids_[list].push_back(doc_id);
    auto& dst = list_codes_[list];
    dst.insert(dst.end(), code.begin(), code.end());
    if (cpu_mode_) {
        if (reconstructed_inverse_norms_.size() != nlist_) reconstructed_inverse_norms_.resize(nlist_);
        reconstructed_inverse_norms_[list].push_back(reconstructed_inverse_norm);
    }
    if (cpu_mode_) indexed_doc_ids_.insert(doc_id);
    return true;
}

bool IVFPQIndex::train() {
    if (repository_.size() == 0 || repository_.dimensions() == 0 || repository_.dimensions() % m_ != 0) return false;
    dimensions_ = repository_.dimensions();
    CudaBackend::invalidateCaches();

    // Sample evenly across live rows for the shared cosine model.
    // The legacy branch uses a fixed stride over stored rows and skips
    // tombstones as it visits them.
    const std::size_t count = std::min(ivf_train_samples_, repository_.size());
    std::vector<std::vector<float>> samples;
    samples.reserve(count);
    if (cpu_mode_) {
        std::vector<std::uint32_t> active_ids;
        active_ids.reserve(repository_.size());
        for (std::size_t row = 0; row < repository_.size(); ++row) {
            const auto id = repository_.docIdAt(row);
            if (repository_.contains(id)) active_ids.push_back(id);
        }
        if (active_ids.empty()) return false;
        const std::size_t sample_count = std::min(ivf_train_samples_, active_ids.size());
        samples.reserve(sample_count);
        for (std::size_t i = 0; i < sample_count; ++i) {
            const std::size_t row = static_cast<std::size_t>(
                (static_cast<long double>(i) * active_ids.size()) / sample_count);
            std::vector<float> v;
            repository_.copyVector(active_ids[std::min(row, active_ids.size() - 1)], v);
            if (!v.empty()) samples.push_back(std::move(v));
        }
    } else {
        const std::size_t stride = std::max<std::size_t>(1, repository_.size() / count);
        for (std::size_t i = 0, taken = 0; i < repository_.size() && taken < count; i += stride) {
            const auto id = repository_.docIdAt(i);
            if (!repository_.contains(id)) continue;
            std::vector<float> v;
            repository_.copyVector(id, v);
            if (!v.empty()) { samples.push_back(std::move(v)); ++taken; }
        }
    }
    if (samples.empty()) return false;

    nlist_ = std::min(nlist_, samples.size());
    std::vector<std::vector<float>> cents;
    if (cpu_mode_) {
        // Spherical centroids align training with cosine routing in the shared
        // model. Restarts trade training time for a better objective, with
        // fewer restarts at higher dimensions.
        const std::size_t restarts = dimensions_ >= 2048 ? 1 : (dimensions_ >= 256 ? 2 : 3);
        if (!KMeans::trainSphericalBestOf(samples, nlist_,
                                          std::max<std::size_t>(8, ivf_train_iterations_),
                                          restarts, cents, 2027)) return false;
    } else {
        // The legacy model uses projected L2 assignment.
        if (!KMeans::train(samples, nlist_, train_iterations_, cents,
                           std::min<std::size_t>(128, dimensions_), 2027)) return false;
    }
    centroids_.assign(nlist_ * dimensions_, 0.0f);
    for (std::size_t c = 0; c < nlist_; ++c)
        std::copy(cents[c].begin(), cents[c].end(), centroids_.begin() + static_cast<std::ptrdiff_t>(c * dimensions_));
    if (cpu_mode_) refreshCentroidNorms();
    else centroid_norms_.clear();

    // Residual training sample.
    const std::size_t pq_count = std::min(pq_train_samples_, samples.size());
    std::vector<std::vector<float>> residuals;
    residuals.reserve(pq_count);
    for (std::size_t i = 0; i < pq_count; ++i) {
        // CPU PQ training spans the complete coarse-training pool; taking
        // only its prefix can bias codebooks when corpus rows are clustered.
        const std::size_t sample_index = cpu_mode_
            ? static_cast<std::size_t>((static_cast<long double>(i) * samples.size()) / pq_count)
            : (i % samples.size());
        const auto& v = samples[std::min(sample_index, samples.size() - 1)];
        const std::size_t list = nearestCentroid(v);
        std::vector<float> centroid;
        if (!centroidVector(list, centroid)) return false;
        std::vector<float> r(v.size());
        for (std::size_t d = 0; d < v.size(); ++d) r[d] = v[d] - centroid[d];
        residuals.push_back(std::move(r));
    }
    if (!pq_.reset(dimensions_, m_, ks_)) return false;
    if (cpu_mode_) {
        const std::size_t cpu_pq_iterations = dimensions_ >= 2048
            ? std::max<std::size_t>(8, train_iterations_)
            : std::max<std::size_t>(20, train_iterations_);
        if (!pq_.trainCPU(residuals, cpu_pq_iterations, true)) return false;
    } else {
        // The legacy codebooks use at most 64 dimensions per subvector for
        // assignment and honor the configured iteration count.
        if (!pq_.train(residuals, train_iterations_,
                       std::min<std::size_t>(64, dimensions_ / m_))) return false;
    }

    trained_ = true;
    return rebuild();
}

bool IVFPQIndex::rebuild() {
    if (!trained_) return false;
    list_ids_.clear();
    list_codes_.clear();
    indexed_doc_ids_.clear();
    if (cpu_mode_) indexed_doc_ids_.reserve(repository_.size());
    list_ids_.resize(nlist_);
    list_codes_.resize(nlist_);
    reconstructed_inverse_norms_.clear();
    if (cpu_mode_) reconstructed_inverse_norms_.resize(nlist_);
    for (std::size_t i = 0; i < repository_.size(); ++i) {
        const auto id = repository_.docIdAt(i);
        if (repository_.contains(id) && !encodeIntoList(id)) return false;
    }
    return true;
}

bool IVFPQIndex::add(std::uint32_t doc_id, const std::vector<float>& vector) {
    (void)vector;
    if (!repository_.contains(doc_id)) return false;
    if (!trained_) return false;
    return encodeIntoList(doc_id);
}

bool IVFPQIndex::remove(std::uint32_t doc_id) {
    return repository_.remove(doc_id);
}

double IVFPQIndex::candidateRecallAtK(
    const std::vector<float>& query,
    const std::vector<std::uint32_t>& exact_doc_ids) const {
    if (!cpu_mode_) return -1.0;
    if (!trained_ || query.size() != dimensions_ || exact_doc_ids.empty()) return 0.0;
    double query_norm2 = 0.0;
    for (float value : query) {
        if (!std::isfinite(value)) return 0.0;
        query_norm2 += static_cast<double>(value) * value;
    }
    if (!(query_norm2 > 1e-24) || !std::isfinite(query_norm2)) return 0.0;

    const auto ranked_lists = nearestCosineLists(query, nlist_);
    if (ranked_lists.empty()) return 0.0;
    const std::size_t target_candidates = static_cast<std::size_t>(
        std::ceil(static_cast<double>(repository_.size()) * candidate_scan_fraction_));
    std::vector<std::pair<std::size_t, float>> lists;
    std::size_t scanned_candidates = 0;
    for (const auto& ranked : ranked_lists) {
        lists.push_back(ranked);
        scanned_candidates += list_ids_[ranked.first].size();
        if (lists.size() >= std::min(nprobe_, nlist_) &&
            scanned_candidates >= target_candidates) break;
    }

    std::unordered_set<std::uint32_t> relevant(exact_doc_ids.begin(), exact_doc_ids.end());
    std::unordered_set<std::uint32_t> found;
    found.reserve(relevant.size());
    for (const auto& selected : lists) {
        for (const auto id : list_ids_[selected.first]) {
            if (relevant.find(id) != relevant.end() && repository_.contains(id)) found.insert(id);
        }
    }
    return static_cast<double>(found.size()) / static_cast<double>(relevant.size());
}

std::vector<std::pair<std::size_t, float>> IVFPQIndex::nearestLists(const std::vector<float>& query,
                                                                    std::size_t count) const {
    std::vector<std::pair<std::size_t, float>> result;
    if (!trained_ || query.size() != dimensions_ || count == 0) return result;
    result.reserve(nlist_);
    for (std::size_t c = 0; c < nlist_; ++c) {
        const std::size_t base = c * dimensions_;
        const float dist = simd::squaredL2(query.data(), centroids_.data() + base, dimensions_);
        result.push_back({c, dist});
    }
    const std::size_t keep = std::min(count, result.size());
    if (keep < result.size()) {
        std::nth_element(result.begin(), result.begin() + static_cast<std::ptrdiff_t>(keep), result.end(),
                     [](const auto& a, const auto& b) { return a.second < b.second; });
    }
    result.resize(keep);
    std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second < b.second;
        return a.first < b.first;
    });
    return result;
}

std::vector<std::pair<std::size_t, float>> IVFPQIndex::nearestCosineLists(
    const std::vector<float>& query, std::size_t count) const {
    std::vector<std::pair<std::size_t, float>> result;
    if (!trained_ || query.size() != dimensions_ || count == 0 ||
        centroids_.size() != nlist_ * dimensions_ || centroid_norms_.size() != nlist_) return result;

    result.reserve(nlist_);
    for (std::size_t c = 0; c < nlist_; ++c) {
        const float norm = centroid_norms_[c];
        if (!(norm > 1e-12f)) {
            result.push_back({c, -std::numeric_limits<float>::infinity()});
            continue;
        }
        // Query norm is common to all centroids and therefore does not affect
        // their ranking; divide by centroid norm to obtain cosine ordering.
        const float score = simd::dot(query.data(), centroids_.data() + c * dimensions_, dimensions_) / norm;
        result.push_back({c, score});
    }

    const std::size_t keep = std::min(count, result.size());
    const auto better = [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    };
    if (keep < result.size()) {
        std::nth_element(result.begin(), result.begin() + static_cast<std::ptrdiff_t>(keep), result.end(), better);
    }
    result.resize(keep);
    std::sort(result.begin(), result.end(), better);
    return result;
}

std::vector<SearchHit> IVFPQIndex::searchCosineModel(const std::vector<float>& query,
                                                  std::size_t top_k,
                                                  SearchExecution* execution) const {
    if (!trained_ || query.size() != dimensions_ || top_k == 0 ||
        list_ids_.size() != nlist_ || list_codes_.size() != nlist_ ||
        reconstructed_inverse_norms_.size() != nlist_) return {};

    double query_norm2 = 0.0;
    for (float value : query) {
        if (!std::isfinite(value)) return {};
        query_norm2 += static_cast<double>(value) * value;
    }
    if (!(query_norm2 > 1e-24) || !std::isfinite(query_norm2)) return {};
    const float query_norm = static_cast<float>(std::sqrt(query_norm2));
    const float query_inverse_norm = query_norm > 1e-12f ? 1.0f / query_norm : 0.0f;

    gpu_ivfpq::RankedLists ranked_lists;
    if (execution) {
        if (!gpu_ivfpq::route(query, centroids_, centroid_norms_, ranked_lists, execution) ||
            execution->cleanup_error) return {};
    } else {
        ranked_lists = nearestCosineLists(query, nlist_);
    }
    if (ranked_lists.empty()) return {};
    const std::size_t target_candidates = static_cast<std::size_t>(
        std::ceil(static_cast<double>(repository_.size()) * candidate_scan_fraction_));
    std::vector<std::pair<std::size_t, float>> lists;
    std::size_t scanned_candidates = 0;
    for (const auto& ranked : ranked_lists) {
        lists.push_back(ranked);
        scanned_candidates += list_ids_[ranked.first].size();
        if (lists.size() >= std::min(nprobe_, nlist_) &&
            scanned_candidates >= target_candidates) break;
    }
    if (lists.empty()) return {};

    struct WorstFirst {
        bool operator()(const SearchHit& a, const SearchHit& b) const {
            if (a.score != b.score) return a.score > b.score;
            return a.doc_id < b.doc_id;
        }
    };

    std::size_t estimated_candidates = 0;
    for (const auto& selected : lists) estimated_candidates += list_ids_[selected.first].size();
    const std::size_t max_size = std::numeric_limits<std::size_t>::max();
    const std::size_t scaled = top_k > max_size / 256 ? max_size : top_k * 256;
    const std::size_t rerank_limit=exact_rerank_budget_ ? std::max(top_k,std::min(exact_rerank_budget_,std::max(rerank_candidates_,scaled))) : std::max(rerank_candidates_,scaled);
    // When the rerank budget covers every selected row, PQ cannot eliminate
    // any candidates. Score directly and avoid LUT construction, code scanning,
    // shortlist selection and sorting thousands of scores. Full-list probing
    // retains its existing exact-search invariant as well.
    if (lists.size() == nlist_ || estimated_candidates <= rerank_limit) {
        std::priority_queue<SearchHit, std::vector<SearchHit>, WorstFirst> exact_heap;
        const auto scorer = repository_.prepareCosineQuery(query);
        for (const auto& selected : lists) {
            for (const auto id : list_ids_[selected.first]) {
                float score = 0.0f;
                if (!scorer.scoreLive(id, score)) continue;
                const SearchHit hit{id, score};
                if (exact_heap.size() < top_k) exact_heap.push(hit);
                else if (score > exact_heap.top().score ||
                         (score == exact_heap.top().score && id < exact_heap.top().doc_id)) {
                    exact_heap.pop();
                    exact_heap.push(hit);
                }
            }
        }
        std::vector<SearchHit> exact;
        exact.reserve(exact_heap.size());
        while (!exact_heap.empty()) { exact.push_back(exact_heap.top()); exact_heap.pop(); }
        std::sort(exact.begin(), exact.end(), [](const SearchHit& a, const SearchHit& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.doc_id < b.doc_id;
        });
        if (execution) execution->outcome = GpuDisposition::gpu;
        return exact;
    }

    std::vector<SearchHit> approximate_hits;
    approximate_hits.reserve(estimated_candidates);

    // For a residual reconstruction x_hat = c + R^-1(w),
    // q dot x_hat = q dot c + (R q) dot w. The PQ codeword dot table is
    // therefore query-only and can be built once, not once per IVF list.
    // This is both algebraically exact for the reconstructed vector and
    // avoids O(nprobe * M * Ks * subdim) redundant table construction.
    std::vector<float> dot_table;
    dot_table.reserve(m_ * ks_);
    if (!pq_.buildDotTable(query, dot_table)) return {};

    std::vector<float> centroid;
    centroid.reserve(dimensions_);
    if (execution) {
        if (!gpu_ivfpq::scoreSelected(repository_, query, centroids_, lists, list_ids_,
                                      list_codes_, reconstructed_inverse_norms_, m_, ks_,
                                      dot_table, query_inverse_norm, approximate_hits, execution) ||
            execution->cleanup_error) return {};
        execution->outcome = GpuDisposition::gpu;
    } else for (const auto& selected : lists) {
        const std::size_t list = selected.first;
        if (!centroidVector(list, centroid)) return {};
        const float centroid_dot = simd::dot(query.data(), centroid.data(), dimensions_);

        const auto& ids = list_ids_[list];
        const auto& codes = list_codes_[list];
        const auto& inverse_norms = reconstructed_inverse_norms_[list];
        if (codes.size() != ids.size() * m_ || inverse_norms.size() != ids.size()) return {};

        for (std::size_t i = 0; i < ids.size(); ++i) {
            const std::uint32_t id = ids[i];
            if (!repository_.contains(id)) continue;
            const auto* code = codes.data() + i * m_;
            float dot = centroid_dot;
            if (!cpuPQDot(code, dot_table.data(), m_, ks_, centroid_dot, dot)) return {};
            const float score = inverse_norms[i] > 0.0f
                ? dot * query_inverse_norm * inverse_norms[i] : 0.0f;
            if (std::isfinite(score)) approximate_hits.push_back({id, score});
        }
    }
    if (approximate_hits.empty()) return {};

    // A wider shortlist can keep neighbors that PQ scores underestimate.
    // Rerank the retained IDs with exact cosine on the stored rows.
    const std::size_t shortlist_limit = std::min(approximate_hits.size(),
        rerank_limit);

    const auto better = [](const SearchHit& a, const SearchHit& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.doc_id < b.doc_id;
    };
    if (approximate_hits.size() > shortlist_limit) {
        std::nth_element(approximate_hits.begin(),
                         approximate_hits.begin() + static_cast<std::ptrdiff_t>(shortlist_limit),
                         approximate_hits.end(), better);
        approximate_hits.resize(shortlist_limit);
    }

    // Exact reranking improves order within the shortlist. It cannot recover
    // any true neighbor omitted by coarse routing or by shortlist selection.
    std::vector<SearchHit> reranked;
    reranked.reserve(approximate_hits.size());
    std::vector<std::uint32_t> rerank_ids;
    rerank_ids.reserve(approximate_hits.size());
    for (const auto& candidate : approximate_hits) {
        reranked.push_back({candidate.doc_id, 0.0f});
        rerank_ids.push_back(candidate.doc_id);
    }
    std::vector<float> exact_scores;
    repository_.cosineBatch(rerank_ids, query, exact_scores);
    for (std::size_t i = 0; i < reranked.size(); ++i) reranked[i].score = exact_scores[i];
    std::partial_sort(reranked.begin(), reranked.begin() +
                      static_cast<std::ptrdiff_t>(std::min(top_k, reranked.size())),
                      reranked.end(), better);
    if (reranked.size() > top_k) reranked.resize(top_k);
    return reranked;
}

std::vector<SearchHit> IVFPQIndex::search(const std::vector<float>& query, std::size_t top_k) const {
    if (!use_gpu_) return searchCosineModel(query, top_k);
    SearchExecution execution(ExecutionPolicy::gpu_preferred);
    return search(query, top_k, execution);
}

std::vector<SearchHit> IVFPQIndex::search(const std::vector<float>& query, std::size_t top_k,
                                         SearchExecution& execution) const {
    execution.index = "ivf_pq";
    execution.outcome = GpuDisposition::cpu;
    double norm2 = 0.0;
    for (float value : query) norm2 += static_cast<double>(value) * value;
    if (query.empty() || (dimensions_ && query.size() != dimensions_) ||
        !std::isfinite(norm2) || !(norm2 > 1e-24)) {
        execution.invalidate();
        return {};
    }
    if (!execution.wantsGpu()) return searchCosineModel(query, top_k);
    if (!trained_ || top_k == 0) {
        execution.rejectGpu(GpuIssue::no_work);
        return {};
    }
    if (CudaBackend::probe(execution) == GpuAvailability::available) {
        auto hits = searchCosineModel(query, top_k, &execution);
        if (execution.outcome == GpuDisposition::gpu) return hits;
    }
    execution.rejectGpu(execution.availability == GpuAvailability::available
        ? GpuIssue::operation_failed : GpuIssue::unavailable);
    // Restart CPU routing as well as scoring after any GPU stage fails.
    return execution.rejected() ? std::vector<SearchHit>{} : searchCosineModel(query, top_k);
}

bool IVFPQIndex::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    BinaryWriter w(out);
    const std::uint32_t magic = 0x49505132u; // IPQ2
    const std::uint8_t trained = trained_ ? 1 : 0;
    const std::uint64_t d = dimensions_, nl = nlist_, np = nprobe_, m = m_, ks = ks_;
    if (!w.write(magic) || !w.write(trained) || !w.write(d) || !w.write(nl) || !w.write(np) || !w.write(m) || !w.write(ks)) return false;
    const std::uint64_t cn = centroids_.size();
    if (!w.write(cn)) return false;
    if (cn) out.write(reinterpret_cast<const char*>(centroids_.data()), static_cast<std::streamsize>(cn * sizeof(float)));
    const std::uint64_t list_n = list_ids_.size();
    if (!w.write(list_n)) return false;
    for (std::size_t i = 0; i < list_n; ++i) {
        const std::uint64_t sz = list_ids_[i].size();
        if (!w.write(sz)) return false;
        if (sz) out.write(reinterpret_cast<const char*>(list_ids_[i].data()), static_cast<std::streamsize>(sz * sizeof(std::uint32_t)));
        const std::uint64_t cb = list_codes_[i].size();
        if (!w.write(cb)) return false;
        if (cb) out.write(reinterpret_cast<const char*>(list_codes_[i].data()), static_cast<std::streamsize>(cb));
    }
    if (!pq_.save(path + ".codebook")) return false;
    return static_cast<bool>(out);
}

bool IVFPQIndex::load(const std::string& path) {
    IVFPQIndex loaded(repository_, nlist_, nprobe_, m_, ks_, ivf_train_samples_, pq_train_samples_,
        train_iterations_, use_gpu_, ivf_train_iterations_, rerank_candidates_, candidate_scan_fraction_);
    if (!loaded.loadValidated(path)) return false;
    std::swap(dimensions_, loaded.dimensions_); std::swap(nlist_, loaded.nlist_);
    std::swap(nprobe_, loaded.nprobe_); std::swap(trained_, loaded.trained_);
    centroids_.swap(loaded.centroids_); centroid_norms_.swap(loaded.centroid_norms_);
    list_ids_.swap(loaded.list_ids_); list_codes_.swap(loaded.list_codes_);
    indexed_doc_ids_.swap(loaded.indexed_doc_ids_);
    reconstructed_inverse_norms_.swap(loaded.reconstructed_inverse_norms_);
    std::swap(pq_, loaded.pq_);
    return true;
}

bool IVFPQIndex::loadValidated(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    BinaryReader r(in);
    std::uint32_t magic = 0;
    std::uint8_t trained = 0;
    std::uint64_t d = 0, nl = 0, np = 0, m = 0, ks = 0, cn = 0, list_n = 0;
    if (!r.read(magic) || magic != 0x49505132u || !r.read(trained) || !r.read(d) || !r.read(nl) || !r.read(np) || !r.read(m) || !r.read(ks) || !r.read(cn)) return false;
    if (d == 0 || d > 100000 || m == 0 || m > d || d % m != 0 || nl == 0 || nl > 1000000ULL || cn != d * nl) return false;
    if (m != m_ || ks != ks_ || trained > 1 || np == 0 || repository_.dimensions() != d || !r.hasElements(cn, 4)) return false;
    std::vector<float> centroids(static_cast<std::size_t>(cn));
    if (cn) in.read(reinterpret_cast<char*>(centroids.data()), static_cast<std::streamsize>(cn * sizeof(float)));
    if (!in || !r.read(list_n) || list_n != nl || !r.hasElements(nl, 16)) return false;
    for (float value : centroids) if (!std::isfinite(value)) return false;
    std::vector<std::vector<std::uint32_t>> ids(static_cast<std::size_t>(nl));
    std::vector<std::vector<std::uint8_t>> codes(static_cast<std::size_t>(nl));
    std::unordered_set<std::uint32_t> loaded_indexed_ids;
    loaded_indexed_ids.reserve(repository_.size());
    for (std::size_t i = 0; i < static_cast<std::size_t>(nl); ++i) {
        std::uint64_t sz = 0, cb = 0;
        if (!r.read(sz) || sz > repository_.size() - loaded_indexed_ids.size() || !r.hasElements(sz, 4)) return false;
        ids[i].resize(static_cast<std::size_t>(sz));
        if (sz) in.read(reinterpret_cast<char*>(ids[i].data()), static_cast<std::streamsize>(sz * sizeof(std::uint32_t)));
        if (!r.read(cb) || cb != sz * m || cb > 5000000000ULL || !r.hasElements(cb, 1)) return false;
        codes[i].resize(static_cast<std::size_t>(cb));
        if (cb) in.read(reinterpret_cast<char*>(codes[i].data()), static_cast<std::streamsize>(cb));
        if (!in) return false;
        for (auto id : ids[i]) {
            if (!repository_.containsStored(id)) return false;
            if (!loaded_indexed_ids.insert(id).second) return false;
        }
    }
    ProductQuantizer loaded_pq(static_cast<std::size_t>(d), static_cast<std::size_t>(m),
                               static_cast<std::size_t>(ks));
    if (!loaded_pq.load(path + ".codebook")) return false;
    if (loaded_pq.dimensions() != d || loaded_pq.subquantizers() != m || loaded_pq.codebookSize() != ks ||
        (trained != 0 && !loaded_pq.trained())) return false;
    for (const auto& list : codes) for (auto code : list) if (code >= ks) return false;
    if (in.peek() != std::char_traits<char>::eof()) return false;

    dimensions_ = static_cast<std::size_t>(d);
    nlist_ = static_cast<std::size_t>(nl);
    nprobe_ = std::min<std::size_t>(static_cast<std::size_t>(np), nlist_);
    centroids_.swap(centroids);
    list_ids_.swap(ids);
    list_codes_.swap(codes);
    if (cpu_mode_) indexed_doc_ids_.swap(loaded_indexed_ids);
    else indexed_doc_ids_.clear();
    pq_ = std::move(loaded_pq);
    trained_ = trained != 0;
    if (cpu_mode_) {
        refreshCentroidNorms();
        if (!rebuildReconstructedInverseNorms()) return false;
    } else {
        centroid_norms_.clear();
        reconstructed_inverse_norms_.clear();
    }
    CudaBackend::invalidateCaches();
    return true;
}

} // namespace mse
