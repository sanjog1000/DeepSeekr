#include "vector/ivf_index.hpp"
#include "add_transaction.hpp"
#include "vector/kmeans.hpp"
#include "common/simd.hpp"
#include "gpu/cuda_backend.hpp"
#include "common/binary_io.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <queue>
#include <random>
#include <unordered_set>

namespace mse {

IVFIndex::IVFIndex(VectorRepository& repository,
                   std::size_t nlist,
                   std::size_t nprobe,
                   std::size_t train_samples,
                   std::size_t train_iterations,
                   float candidate_scan_fraction)
    : repository_(repository),
      nlist_(std::max<std::size_t>(1, nlist)),
      nprobe_(std::max<std::size_t>(1, nprobe)),
      train_samples_(std::max<std::size_t>(256, train_samples)),
      train_iterations_(std::max<std::size_t>(2, train_iterations)),
      candidate_scan_fraction_(std::max(0.05f, std::min(1.0f, candidate_scan_fraction))) {}

bool IVFIndex::checkVector(const std::vector<float>& vector) const {
    if (vector.empty() || dimensions_ == 0 || vector.size() != dimensions_) return false;
    for (float x : vector) if (!std::isfinite(x)) return false;
    return true;
}

bool IVFIndex::setSearchParameters(std::size_t probes, float scan_fraction) {
    if (probes == 0 || probes > nlist_ || !std::isfinite(scan_fraction) ||
        scan_fraction < 0.05f || scan_fraction > 1.0f) return false;
    nprobe_ = probes;
    candidate_scan_fraction_ = scan_fraction;
    return true;
}

std::size_t IVFIndex::nearestCentroid(const std::vector<float>& vector) const {
    if (!trained_ || vector.size() != dimensions_ || centroids_.empty()) return 0;
    std::size_t best = 0;
    float best_score = -std::numeric_limits<float>::infinity();
    for (std::size_t c = 0; c < nlist_; ++c) {
        const std::size_t base = c * dimensions_;
        // Spherical training produces unit centroids. Query norm is constant,
        // so dot-product ordering is cosine ordering.
        const float score = simd::dot(vector.data(), centroids_.data() + base, dimensions_);
        if (score > best_score) {
            best_score = score;
            best = c;
        }
    }
    return best;
}

bool IVFIndex::assign(std::uint32_t doc_id, AddTransaction* transaction) {
    if (!trained_ || !repository_.contains(doc_id)) return false;
    std::vector<float> v;
    repository_.copyVector(doc_id, v);
    if (!checkVector(v)) return false;
    const std::size_t list = nearestCentroid(v);
    auto& bucket = lists_[list];
    if (std::find(bucket.begin(), bucket.end(), doc_id) == bucket.end()) {
        const std::size_t row = repository_.rowOf(doc_id);
        if (row == std::numeric_limits<std::size_t>::max()) return false;
        if (transaction) {
            transaction->trackAppend(bucket);
            transaction->trackAppend(list_rows_[list]);
        }
        bucket.push_back(doc_id);
        list_rows_[list].push_back(row);
    }
    return true;
}

bool IVFIndex::train() {
    if (repository_.size() == 0 || repository_.dimensions() == 0) return false;
    dimensions_ = repository_.dimensions();
    CudaBackend::invalidateCaches();
    const std::size_t available = repository_.size();
    const std::size_t sample_count = std::min(train_samples_, available);
    std::vector<std::vector<float>> samples;
    samples.reserve(sample_count);

    // Spread the training sample across the repository. Spherical k-means
    // uses all embedding dimensions, matching the cosine objective used
    // to route queries.
    const std::size_t stride = std::max<std::size_t>(1, available / sample_count);
    for (std::size_t i = 0, taken = 0; taken < sample_count && i < available; i += stride) {
        const auto id = repository_.docIdAt(i);
        if (!repository_.contains(id)) continue;
        std::vector<float> v;
        repository_.copyVector(id, v);
        if (!v.empty()) {
            samples.push_back(std::move(v));
            ++taken;
        }
    }
    if (samples.empty()) return false;

    nlist_ = std::min(nlist_, samples.size());
    std::vector<std::vector<float>> cents;
    const std::size_t restarts = dimensions_ >= 2048 ? 1 : (dimensions_ >= 256 ? 2 : 3);
    if (!KMeans::trainSphericalBestOf(samples, nlist_,
                                      std::max<std::size_t>(8, train_iterations_),
                                      restarts, cents, 1337)) return false;

    centroids_.assign(nlist_ * dimensions_, 0.0f);
    for (std::size_t c = 0; c < nlist_; ++c)
        std::copy(cents[c].begin(), cents[c].end(), centroids_.begin() + static_cast<std::ptrdiff_t>(c * dimensions_));
    lists_.clear();
    lists_.resize(nlist_);
    list_rows_.clear();
    list_rows_.resize(nlist_);
    trained_ = true;

    for (std::size_t row = 0; row < repository_.size(); ++row) {
        const auto id = repository_.docIdAt(row);
        if (repository_.contains(id)) assign(id);
    }
    return true;
}

std::vector<std::pair<std::size_t, float>> IVFIndex::nearestLists(const std::vector<float>& query,
                                                                  std::size_t count) const {
    std::vector<std::pair<std::size_t, float>> result;
    if (!trained_ || query.size() != dimensions_ || count == 0) return result;
    result.reserve(nlist_);
    for (std::size_t c = 0; c < nlist_; ++c) {
        const std::size_t base = c * dimensions_;
        const float score = simd::dot(query.data(), centroids_.data() + base, dimensions_);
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

double IVFIndex::candidateRecallAtK(
    const std::vector<float>& query,
    const std::vector<std::uint32_t>& exact_doc_ids) const {
    if (!trained_ || query.size() != dimensions_ || exact_doc_ids.empty()) return 0.0;
    const auto ranked_lists = nearestLists(query, nlist_);
    const std::size_t target_candidates = static_cast<std::size_t>(
        std::ceil(static_cast<double>(repository_.size()) * candidate_scan_fraction_));
    std::size_t scanned_candidates = 0;
    std::vector<std::pair<std::size_t, float>> selected;
    for (const auto& ranked : ranked_lists) {
        selected.push_back(ranked);
        scanned_candidates += lists_[ranked.first].size();
        if (selected.size() >= std::min(nprobe_, nlist_) &&
            scanned_candidates >= target_candidates) break;
    }
    std::unordered_set<std::uint32_t> relevant(exact_doc_ids.begin(), exact_doc_ids.end());
    std::unordered_set<std::uint32_t> found;
    found.reserve(relevant.size());
    for (const auto& item : selected) {
        for (std::uint32_t id : lists_[item.first]) {
            if (repository_.contains(id) && relevant.find(id) != relevant.end()) found.insert(id);
        }
    }
    return static_cast<double>(found.size()) / static_cast<double>(relevant.size());
}

bool IVFIndex::add(std::uint32_t doc_id, const std::vector<float>& vector) {
    if (vector.empty()) return false;
    if (dimensions_ == 0) dimensions_ = vector.size();
    if (vector.size() != dimensions_) return false;
    if (!repository_.contains(doc_id)) return false;
    if (trained_) assign(doc_id);
    return true;
}

bool IVFIndex::remove(std::uint32_t doc_id) {
    return repository_.remove(doc_id);
}

std::vector<SearchHit> IVFIndex::search(const std::vector<float>& query, std::size_t top_k) const {
    if (!trained_ || !checkVector(query) || top_k == 0) return {};
    const auto ranked_lists = nearestLists(query, nlist_);
    std::vector<std::pair<std::size_t, float>> lists;
    const std::size_t target_candidates = static_cast<std::size_t>(
        std::ceil(static_cast<double>(repository_.size()) * candidate_scan_fraction_));
    std::size_t scanned_candidates = 0;
    for (const auto& ranked : ranked_lists) {
        lists.push_back(ranked);
        scanned_candidates += lists_[ranked.first].size();
        if (lists.size() >= std::min(nprobe_, nlist_) &&
            scanned_candidates >= target_candidates) break;
    }

    struct Worse {
        bool operator()(const SearchHit& a, const SearchHit& b) const {
            if (a.score != b.score) return a.score > b.score; // min-heap by score via inverted comparator
            return a.doc_id < b.doc_id;
        }
    };
    std::priority_queue<SearchHit, std::vector<SearchHit>, Worse> heap;
    const auto scorer = repository_.prepareCosineQuery(query);

    for (const auto& l : lists) {
        const auto& ids = lists_[l.first];
        const bool has_row_cache = list_rows_.size() == lists_.size() &&
                                   l.first < list_rows_.size() &&
                                   list_rows_[l.first].size() == ids.size();
        if (has_row_cache) {
            const auto& rows = list_rows_[l.first];
            for (std::size_t i = 0; i < ids.size(); ++i) {
                float score = 0.0f;
                const std::uint32_t id = ids[i];
                // Row indices are stable for normal append/delete operations.
                // If a caller has replaced/reloaded the repository out of band,
                // fall back to the ID lookup rather than scoring a mismatched row.
                const bool scored = repository_.docIdAt(rows[i]) == id
                    ? scorer.scoreLiveAtRow(rows[i], score)
                    : scorer.scoreLive(id, score);
                if (!scored) continue;
                SearchHit hit{id, score};
                if (heap.size() < top_k) heap.push(hit);
                else if (score > heap.top().score || (score == heap.top().score && id < heap.top().doc_id)) {
                    heap.pop();
                    heap.push(hit);
                }
            }
        } else {
            // Defensive fallback for an incomplete row cache (normally not
            // reachable after train/load): retain the original safe ID path.
            for (const auto id : ids) {
                float score = 0.0f;
                if (!scorer.scoreLive(id, score)) continue;
                SearchHit hit{id, score};
                if (heap.size() < top_k) heap.push(hit);
                else if (score > heap.top().score || (score == heap.top().score && id < heap.top().doc_id)) {
                    heap.pop();
                    heap.push(hit);
                }
            }
        }
    }

    std::vector<SearchHit> result;
    result.reserve(heap.size());
    while (!heap.empty()) { result.push_back(heap.top()); heap.pop(); }
    std::sort(result.begin(), result.end(), [](const SearchHit& a, const SearchHit& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.doc_id < b.doc_id;
    });
    return result;
}

bool IVFIndex::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    BinaryWriter w(out);
    const std::uint32_t magic = 0x49564632u; // IVF2
    const std::uint64_t d = dimensions_, nl = nlist_, np = nprobe_;
    const std::uint8_t trained = trained_ ? 1 : 0;
    if (!w.write(magic) || !w.write(d) || !w.write(nl) || !w.write(np) || !w.write(trained)) return false;
    const std::uint64_t centroid_n = centroids_.size();
    if (!w.write(centroid_n)) return false;
    if (centroid_n) out.write(reinterpret_cast<const char*>(centroids_.data()), static_cast<std::streamsize>(centroid_n * sizeof(float)));
    const std::uint64_t list_n = lists_.size();
    if (!w.write(list_n)) return false;
    for (const auto& list : lists_) {
        const std::uint64_t sz = list.size();
        if (!w.write(sz)) return false;
        if (sz) out.write(reinterpret_cast<const char*>(list.data()), static_cast<std::streamsize>(sz * sizeof(std::uint32_t)));
    }
    return static_cast<bool>(out);
}

bool IVFIndex::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    BinaryReader r(in);
    std::uint32_t magic = 0;
    std::uint64_t d = 0, nl = 0, np = 0, centroid_n = 0, list_n = 0;
    std::uint8_t trained = 0;
    if (!r.read(magic) || magic != 0x49564632u || !r.read(d) || !r.read(nl) || !r.read(np) || !r.read(trained) || !r.read(centroid_n)) return false;
    if (d == 0 || d > 100000 || nl == 0 || nl > 1000000ULL || centroid_n != d * nl) return false;
    if (repository_.dimensions() != 0 && repository_.dimensions() != d) return false;
    if (trained > 1 || np == 0 || !r.hasElements(centroid_n, sizeof(float))) return false;

    std::vector<float> centroids(static_cast<std::size_t>(centroid_n));
    if (centroid_n) in.read(reinterpret_cast<char*>(centroids.data()), static_cast<std::streamsize>(centroid_n * sizeof(float)));
    if (!in) return false;
    if (!r.read(list_n) || list_n != nl) return false;
    if (!r.hasElements(list_n, sizeof(std::uint64_t))) return false;
    for (float value : centroids) if (!std::isfinite(value)) return false;
    std::unordered_set<std::uint32_t> seen;
    std::vector<std::vector<std::uint32_t>> lists(static_cast<std::size_t>(list_n));
    std::vector<std::vector<std::size_t>> list_rows(static_cast<std::size_t>(list_n));
    for (std::size_t list_index = 0; list_index < lists.size(); ++list_index) {
        auto& list = lists[list_index];
        auto& rows = list_rows[list_index];
        std::uint64_t sz = 0;
        if (!r.read(sz) || sz > repository_.size() - seen.size() || !r.hasElements(sz, sizeof(std::uint32_t))) return false;
        list.resize(static_cast<std::size_t>(sz));
        rows.reserve(static_cast<std::size_t>(sz));
        if (sz) in.read(reinterpret_cast<char*>(list.data()), static_cast<std::streamsize>(sz * sizeof(std::uint32_t)));
        if (!in) return false;
        for (auto id : list) {
            if (id == 0 || !repository_.containsStored(id) || !seen.insert(id).second) return false;
            const std::size_t row = repository_.rowOf(id);
            if (row >= repository_.size() || repository_.docIdAt(row) != id) return false;
            rows.push_back(row);
        }
    }

    if (in.peek() != std::char_traits<char>::eof()) return false;
    if (trained) for (auto id : repository_.rawDocIds())
        if (repository_.contains(id) && seen.count(id) == 0) return false;
    dimensions_ = static_cast<std::size_t>(d);
    nlist_ = static_cast<std::size_t>(nl);
    nprobe_ = std::min<std::size_t>(static_cast<std::size_t>(np), nlist_);
    centroids_.swap(centroids);
    lists_.swap(lists);
    list_rows_.swap(list_rows);
    trained_ = trained != 0;
    CudaBackend::invalidateCaches();
    return true;
}

} // namespace mse
