#include "vector/flat_pq_index.hpp"
#include "add_transaction.hpp"
#include "common/binary_io.hpp"
#include "common/cpu_pq_scan.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>

namespace mse {

FlatPQIndex::FlatPQIndex(VectorRepository& repository,
                         std::size_t m,
                         std::size_t ks,
                         std::size_t train_samples,
                         std::size_t train_iterations,
                         std::size_t rerank_candidates)
    : repository_(repository), pq_(repository.dimensions(), m, ks),
      m_(m), ks_(ks), train_samples_(std::max<std::size_t>(256, train_samples)),
      train_iterations_(std::max<std::size_t>(2, train_iterations)),
      rerank_candidates_(std::max<std::size_t>(10, rerank_candidates)) {}

bool FlatPQIndex::encodeAndAppend(std::uint32_t doc_id, AddTransaction* transaction) {
    if (!trained_ || !repository_.contains(doc_id) || indexed_doc_ids_.count(doc_id)) return false;
    std::vector<float> v;
    repository_.copyVector(doc_id, v);
    if (v.empty()) return false;
    std::vector<std::uint8_t> bytes;
    if (!pq_.encode(v, bytes)) return false;
    float decoded_norm = 0.0f;
    if (!pq_.reconstructedNorm(bytes, decoded_norm)) return false;
    const float inverse_norm = decoded_norm > 1e-12f ? 1.0f / decoded_norm : 0.0f;
    if (transaction) {
        transaction->trackAppend(doc_ids_);
        transaction->trackAppend(rows_);
        transaction->trackAppend(codes_);
        transaction->trackAppend(reconstructed_inverse_norms_);
        transaction->record([this, doc_id]() noexcept { indexed_doc_ids_.erase(doc_id); });
    }
    doc_ids_.push_back(doc_id);
    rows_.push_back(repository_.rowOf(doc_id));
    codes_.insert(codes_.end(), bytes.begin(), bytes.end());
    reconstructed_inverse_norms_.push_back(inverse_norm);
    indexed_doc_ids_.insert(doc_id);
    return true;
}

bool FlatPQIndex::liveAt(std::size_t index) const {
    if (index < rows_.size()) {
        const auto row = rows_[index];
        if (repository_.docIdAt(row) == doc_ids_[index] && row < repository_.rawDeleted().size())
            return repository_.rawDeleted()[row] == 0;
    }
    return repository_.contains(doc_ids_[index]);
}

bool FlatPQIndex::train() {
    if (repository_.size() == 0 || repository_.dimensions() == 0) return false;
    if (m_ == 0 || ks_ == 0 || ks_ > 256 || repository_.dimensions() % m_ != 0) return false;
    std::vector<std::vector<float>> samples;
    const std::size_t count = std::min(train_samples_, repository_.size());
    const std::size_t stride = std::max<std::size_t>(1, repository_.size() / count);
    samples.reserve(count);
    for (std::size_t i = 0, taken = 0; i < repository_.size() && taken < count; i += stride) {
        const auto id = repository_.docIdAt(i);
        if (!repository_.contains(id)) continue;
        std::vector<float> v;
        repository_.copyVector(id, v);
        if (!v.empty()) { samples.push_back(std::move(v)); ++taken; }
    }
    if (samples.empty()) return false;
    if (!pq_.reset(repository_.dimensions(), m_, ks_)) return false;
    // CPU PQ training uses complete subvectors, k-means++ codebooks and a
    // learned block-orthogonal OPQ rotation. Keep 4k-D training bounded while
    // retaining enough examples to populate the 256-entry codebooks.
    const std::size_t cpu_iterations = repository_.dimensions() >= 2048
        ? std::max<std::size_t>(8, train_iterations_) : std::max<std::size_t>(20, train_iterations_);
    if (!pq_.trainCPU(samples, cpu_iterations, true)) return false;
    trained_ = true;
    doc_ids_.clear();
    rows_.clear();
    rows_.reserve(repository_.size());
    indexed_doc_ids_.clear();
    indexed_doc_ids_.reserve(repository_.size());
    codes_.clear();
    reconstructed_inverse_norms_.clear();
    reconstructed_inverse_norms_.reserve(repository_.size());
    for (std::size_t i = 0; i < repository_.size(); ++i) {
        const auto id = repository_.docIdAt(i);
        if (repository_.contains(id) && !encodeAndAppend(id)) return false;
    }
    return true;
}

bool FlatPQIndex::add(std::uint32_t doc_id, const std::vector<float>& vector) {
    (void)vector;
    if (!repository_.contains(doc_id)) return false;
    if (!trained_) return false;
    return encodeAndAppend(doc_id);
}

bool FlatPQIndex::remove(std::uint32_t doc_id) {
    return repository_.remove(doc_id);
}

std::vector<SearchHit> FlatPQIndex::search(const std::vector<float>& query, std::size_t top_k) const {
    if (!trained_ || query.size() != repository_.dimensions() || top_k == 0 || doc_ids_.empty()) return {};
    std::vector<float> table;
    if (!pq_.buildDotTable(query, table)) return {};
    double query_norm2 = 0.0;
    for (float value : query) {
        if (!std::isfinite(value)) return {};
        query_norm2 += static_cast<double>(value) * value;
    }
    if (!(query_norm2 > 1e-24) || !std::isfinite(query_norm2)) return {};
    const float query_norm = static_cast<float>(std::sqrt(query_norm2));

    const std::size_t scaled = top_k > std::numeric_limits<std::size_t>::max() / 64
        ? std::numeric_limits<std::size_t>::max() : top_k * 64;
    const std::size_t shortlist_limit = std::min(doc_ids_.size(),
        std::max(rerank_candidates_, scaled));
    // Keep the exact top-R of each completed prefix. A row discarded here
    // already has R better rows and cannot re-enter the global top-R.
    // This bounds per-query candidates without per-document heap updates.
    const auto better = [](const SearchHit& a, const SearchHit& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.doc_id < b.doc_id;
    };
    const auto scratch_limit=shortlist_limit+std::min(doc_ids_.size()-shortlist_limit,
        std::max<std::size_t>(8192,shortlist_limit));
    std::vector<SearchHit> approximate_hits;
    approximate_hits.reserve(scratch_limit);
    for (std::size_t i = 0; i < doc_ids_.size(); ++i) {
        const auto id = doc_ids_[i];
        if (!liveAt(i)) continue;
        const auto* stored_code = codes_.data() + i * m_;
        float dot = 0.0f;
        if (!cpuPQDot(stored_code, table.data(), m_, ks_, 0.0f, dot)) return {};
        const float inverse_norm = i < reconstructed_inverse_norms_.size()
            ? reconstructed_inverse_norms_[i] : 0.0f;
        const float approximate_cosine = inverse_norm > 0.0f
            ? dot * inverse_norm / query_norm : 0.0f;
        if (std::isfinite(approximate_cosine)) approximate_hits.push_back({id, approximate_cosine});
        if(approximate_hits.size()==scratch_limit && approximate_hits.size()>shortlist_limit) {
            std::nth_element(approximate_hits.begin(),approximate_hits.begin()+static_cast<std::ptrdiff_t>(shortlist_limit),approximate_hits.end(),better);
            approximate_hits.resize(shortlist_limit);
        }
    }
    if (approximate_hits.size() > shortlist_limit) {
        std::nth_element(approximate_hits.begin(),
                         approximate_hits.begin() + static_cast<std::ptrdiff_t>(shortlist_limit),
                         approximate_hits.end(), better);
        approximate_hits.resize(shortlist_limit);
    }

    std::vector<std::uint32_t> candidate_ids;
    candidate_ids.reserve(approximate_hits.size());
    for (const auto& hit : approximate_hits) candidate_ids.push_back(hit.doc_id);
    std::vector<float> exact_scores;
    repository_.cosineBatch(candidate_ids, query, exact_scores);
    if (exact_scores.size() != candidate_ids.size()) return {};

    std::vector<SearchHit> reranked;
    reranked.reserve(candidate_ids.size());
    for (std::size_t i = 0; i < candidate_ids.size(); ++i) {
        if (repository_.contains(candidate_ids[i])) reranked.push_back({candidate_ids[i], exact_scores[i]});
    }
    std::partial_sort(reranked.begin(), reranked.begin() +
                      static_cast<std::ptrdiff_t>(std::min(top_k, reranked.size())),
                      reranked.end(), better);
    if (reranked.size() > top_k) reranked.resize(top_k);
    return reranked;
}

double FlatPQIndex::candidateRecallAtK(
    const std::vector<float>& query,
    const std::vector<std::uint32_t>& exact_doc_ids) const {
    if (!trained_ || query.size() != repository_.dimensions() || exact_doc_ids.empty() || doc_ids_.empty()) return 0.0;
    std::vector<float> table;
    if (!pq_.buildDotTable(query, table)) return 0.0;
    double query_norm2 = 0.0;
    for (float value : query) query_norm2 += static_cast<double>(value) * value;
    if (!(query_norm2 > 1e-24) || !std::isfinite(query_norm2)) return 0.0;
    const float query_norm = static_cast<float>(std::sqrt(query_norm2));
    const std::size_t min_for_top_k = exact_doc_ids.size() > std::numeric_limits<std::size_t>::max() / 64
        ? std::numeric_limits<std::size_t>::max() : exact_doc_ids.size() * 64;
    const std::size_t shortlist_limit = std::min(doc_ids_.size(),
        std::max(rerank_candidates_, min_for_top_k));
    std::vector<SearchHit> approximate_hits;
    approximate_hits.reserve(doc_ids_.size());
    for (std::size_t i = 0; i < doc_ids_.size(); ++i) {
        const auto id = doc_ids_[i];
        if (!liveAt(i)) continue;
        const auto* code = codes_.data() + i * m_;
        float dot = 0.0f;
        if (!cpuPQDot(code, table.data(), m_, ks_, 0.0f, dot)) return 0.0;
        const float inverse_norm = i < reconstructed_inverse_norms_.size()
            ? reconstructed_inverse_norms_[i] : 0.0f;
        const float score = inverse_norm > 0.0f ? dot * inverse_norm / query_norm : 0.0f;
        if (std::isfinite(score)) approximate_hits.push_back({id, score});
    }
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
    std::vector<std::uint32_t> found;
    found.reserve(approximate_hits.size());
    for (const auto& hit : approximate_hits) found.push_back(hit.doc_id);
    std::sort(found.begin(), found.end());
    std::size_t hits = 0;
    for (auto id : exact_doc_ids)
        if (std::binary_search(found.begin(), found.end(), id)) ++hits;
    return static_cast<double>(hits) / static_cast<double>(exact_doc_ids.size());
}

bool FlatPQIndex::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    BinaryWriter w(out);
    const std::uint32_t magic = 0x46505132u; // FPQ2
    const std::uint8_t trained = trained_ ? 1 : 0;
    const std::uint64_t n = doc_ids_.size(), m = m_, ks = ks_;
    if (!w.write(magic) || !w.write(trained) || !w.write(n) || !w.write(m) || !w.write(ks)) return false;
    if (!pq_.save(path + ".codebook")) return false;
    if (n) {
        out.write(reinterpret_cast<const char*>(doc_ids_.data()), static_cast<std::streamsize>(n * sizeof(std::uint32_t)));
        out.write(reinterpret_cast<const char*>(codes_.data()), static_cast<std::streamsize>(n * m * sizeof(std::uint8_t)));
    }
    return static_cast<bool>(out);
}

bool FlatPQIndex::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    BinaryReader r(in);
    std::uint32_t magic = 0;
    std::uint8_t trained = 0;
    std::uint64_t n = 0, m = 0, ks = 0;
    if (!r.read(magic) || magic != 0x46505132u || !r.read(trained) || !r.read(n) || !r.read(m) || !r.read(ks)) return false;
    if (m != m_ || ks != ks_ || m == 0 || m > 100000 || trained > 1 ||
        n > repository_.size() || !r.hasElements(n, 4+m)) return false;
    ProductQuantizer loaded_pq;
    if (!loaded_pq.load(path + ".codebook")) return false;
    if (loaded_pq.dimensions() != repository_.dimensions() || loaded_pq.subquantizers() != m ||
        loaded_pq.codebookSize() != ks || (trained && !loaded_pq.trained())) return false;
    std::vector<std::uint32_t> ids(static_cast<std::size_t>(n));
    std::vector<std::uint8_t> codes(static_cast<std::size_t>(n * m));
    if (n) {
        in.read(reinterpret_cast<char*>(ids.data()), static_cast<std::streamsize>(n * sizeof(std::uint32_t)));
        in.read(reinterpret_cast<char*>(codes.data()), static_cast<std::streamsize>(n * m));
    }
    if (!in) return false;
    std::unordered_set<std::uint32_t> indexed_ids;
    std::vector<std::size_t> rows;
    rows.reserve(ids.size());
    indexed_ids.reserve(ids.size());
    for (auto id : ids) {
        if (!repository_.containsStored(id) || !indexed_ids.insert(id).second) return false;
        rows.push_back(repository_.rowOf(id));
    }
    std::vector<float> inverse_norms;
    inverse_norms.reserve(static_cast<std::size_t>(n));
    std::vector<std::uint8_t> code(static_cast<std::size_t>(m));
    for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) {
        std::copy_n(codes.data() + i * static_cast<std::size_t>(m), static_cast<std::size_t>(m), code.data());
        float norm = 0.0f;
        if (!loaded_pq.reconstructedNorm(code, norm)) return false;
        inverse_norms.push_back(norm > 1e-12f ? 1.0f / norm : 0.0f);
    }
    if (in.peek() != std::char_traits<char>::eof()) return false;
    pq_ = std::move(loaded_pq);
    doc_ids_.swap(ids); codes_.swap(codes); reconstructed_inverse_norms_.swap(inverse_norms);
    indexed_doc_ids_.swap(indexed_ids);
    rows_.swap(rows);
    trained_ = trained != 0;
    return true;
}

} // namespace mse
