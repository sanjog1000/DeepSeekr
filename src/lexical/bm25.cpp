#include "lexical/bm25.hpp"
#include "common/binary_io.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <queue>
#include <unordered_map>

namespace mse {

BM25Index::BM25Index(float k1, float b, float delta)
    : k1_(k1), b_(b), delta_(delta) {}

void BM25Index::clear() {
    terms_.clear();
    doc_lengths_.clear();
    deleted_docs_.clear();
    document_count_ = 0;
    total_tokens_ = 0;
}

bool BM25Index::addDocument(std::uint32_t doc_id, const std::vector<std::string>& tokens) {
    if (doc_id == 0 || tokens.empty()) return false;
    if (doc_lengths_.find(doc_id) != doc_lengths_.end()) return false;

    std::unordered_map<std::string, std::uint32_t> frequencies;
    frequencies.reserve(tokens.size());
    for (const auto& token : tokens) {
        if (!token.empty()) ++frequencies[token];
    }
    if (frequencies.empty()) return false;

    doc_lengths_.emplace(doc_id, static_cast<std::uint32_t>(tokens.size()));
    ++document_count_;
    total_tokens_ += tokens.size();

    for (const auto& kv : frequencies) {
        terms_[kv.first].postings.push_back({doc_id, kv.second});
    }
    return true;
}


bool BM25Index::removeDocument(std::uint32_t doc_id) {
    auto it = doc_lengths_.find(doc_id);
    if (it == doc_lengths_.end()) return false;
    if (!deleted_docs_.insert(doc_id).second) return false;
    if (document_count_ > 0) --document_count_;
    if (total_tokens_ >= it->second) total_tokens_ -= it->second;
    return true;
}

float BM25Index::averageDocumentLength() const noexcept {
    if (document_count_ == 0) return 0.0f;
    return static_cast<float>(static_cast<double>(total_tokens_) / document_count_);
}

bool BM25Index::containsTerm(const std::string& term) const {
    auto it = terms_.find(term);
    return it != terms_.end() && !it->second.postings.empty();
}

double BM25Index::termIdf(const std::string& term) const {
    auto it = terms_.find(term);
    if (it == terms_.end() || it->second.postings.empty() || document_count_ == 0) return 0.0;
    const auto& postings = it->second.postings;
    const std::size_t live_df = deleted_docs_.empty() ? postings.size() : static_cast<std::size_t>(std::count_if(
        postings.begin(), postings.end(), [&](const Posting& posting) {
            return deleted_docs_.find(posting.doc_id) == deleted_docs_.end();
        }));
    if (live_df == 0) return 0.0;
    const double df = static_cast<double>(live_df);
    return std::log1p((static_cast<double>(document_count_) - df + 0.5) / (df + 0.5));
}

bool BM25Index::hitOrder(const SearchHit& a, const SearchHit& b) {
    if (a.score != b.score) return a.score > b.score;
    return a.doc_id < b.doc_id;
}

std::vector<SearchHit> BM25Index::search(const std::vector<std::string>& query,
                                         std::size_t top_k) const {
    if (top_k == 0 || query.empty() || document_count_ == 0) return {};

    std::vector<std::string> unique_query;
    unique_query.reserve(query.size());
    std::unordered_map<std::string, bool> seen;
    seen.reserve(query.size() * 2 + 1);
    for (const auto& q : query) {
        if (!q.empty() && seen.emplace(q, true).second) unique_query.push_back(q);
    }
    if (unique_query.empty()) return {};

    const double avgdl = averageDocumentLength();
    if (avgdl <= 0.0) return {};

    std::unordered_map<std::uint32_t, float> scores;
    scores.reserve(top_k * 8 + 16);

    for (const auto& term : unique_query) {
        const auto term_it = terms_.find(term);
        if (term_it == terms_.end()) continue;

        const auto& postings = term_it->second.postings;
        const std::size_t df = deleted_docs_.empty() ? postings.size() : static_cast<std::size_t>(std::count_if(
            postings.begin(), postings.end(), [&](const Posting& posting) {
                return deleted_docs_.find(posting.doc_id) == deleted_docs_.end();
            }));
        if (df == 0 || df > document_count_) continue;

        const double idf = std::log1p(
            (static_cast<double>(document_count_ - df) + 0.5) /
            (static_cast<double>(df) + 0.5));

        for (const auto& posting : postings) {
            if (deleted_docs_.find(posting.doc_id) != deleted_docs_.end()) continue;
            const auto len_it = doc_lengths_.find(posting.doc_id);
            if (len_it == doc_lengths_.end()) continue;

            const double dl = len_it->second;
            const double norm = 1.0 - b_ + b_ * (dl / avgdl);
            const double denom = static_cast<double>(posting.term_frequency) + k1_ * norm;
            if (denom <= 0.0 || !std::isfinite(denom)) continue;

            double score = idf *
                ((static_cast<double>(posting.term_frequency) * (k1_ + 1.0)) / denom + delta_);
            if (!std::isfinite(score)) continue;
            scores[posting.doc_id] += static_cast<float>(score);
        }
    }

    if (scores.empty()) return {};

    struct WorseFirst {
        bool operator()(const SearchHit& a, const SearchHit& b) const {
            if (a.score != b.score) return a.score > b.score;
            return a.doc_id < b.doc_id;
        }
    };

    std::priority_queue<SearchHit, std::vector<SearchHit>, WorseFirst> heap;
    for (const auto& kv : scores) {
        SearchHit hit{kv.first, kv.second};
        if (heap.size() < top_k) {
            heap.push(hit);
        } else if (hit.score > heap.top().score ||
                   (hit.score == heap.top().score && hit.doc_id < heap.top().doc_id)) {
            heap.pop();
            heap.push(hit);
        }
    }

    std::vector<SearchHit> result;
    result.reserve(heap.size());
    while (!heap.empty()) {
        result.push_back(heap.top());
        heap.pop();
    }
    std::sort(result.begin(), result.end(), hitOrder);
    return result;
}

bool BM25Index::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    BinaryWriter w(out);
    const std::uint32_t magic = 0x424D3235u; // BM25
    if (!w.write(magic) || !w.write(k1_) || !w.write(b_) || !w.write(delta_)) return false;
    const std::uint64_t doc_n = doc_lengths_.size();
    if (!w.write(doc_n)) return false;
    for (const auto& kv : doc_lengths_) {
        if (!w.write(kv.first) || !w.write(kv.second)) return false;
    }
    const std::uint64_t deleted_n = deleted_docs_.size();
    if (!w.write(deleted_n)) return false;
    for (const auto id : deleted_docs_) if (!w.write(id)) return false;
    const std::uint64_t term_n = terms_.size();
    if (!w.write(term_n)) return false;
    for (const auto& kv : terms_) {
        if (!w.writeString(kv.first)) return false;
        const std::uint64_t posting_n = kv.second.postings.size();
        if (!w.write(posting_n)) return false;
        for (const auto& p : kv.second.postings) {
            if (!w.write(p.doc_id) || !w.write(p.term_frequency)) return false;
        }
    }
    return static_cast<bool>(out);
}

bool BM25Index::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    BinaryReader r(in);

    std::uint32_t magic = 0;
    float k1 = 0.0f, b = 0.0f, delta = 0.0f;
    if (!r.read(magic) || magic != 0x424D3235u || !r.read(k1) || !r.read(b) || !r.read(delta)) return false;

    BM25Index loaded(k1, b, delta);
    std::uint64_t doc_n = 0;
    if (!r.read(doc_n)) return false;
    if (doc_n > 100000000ULL || !r.hasElements(doc_n, 8) ||
        !std::isfinite(k1) || k1 < 0 || !std::isfinite(b) || b < 0 || b > 1 || !std::isfinite(delta)) return false;
    loaded.doc_lengths_.reserve(static_cast<std::size_t>(doc_n));
    for (std::uint64_t i = 0; i < doc_n; ++i) {
        std::uint32_t id = 0, len = 0;
        if (!r.read(id) || !r.read(len) || id == 0) return false;
        if (!loaded.doc_lengths_.emplace(id, len).second) return false;
        loaded.total_tokens_ += len;
    }
    loaded.document_count_ = loaded.doc_lengths_.size();

    std::uint64_t deleted_n = 0;
    if (!r.read(deleted_n) || deleted_n > doc_n) return false;
    for (std::uint64_t i = 0; i < deleted_n; ++i) {
        std::uint32_t id = 0;
        if (!r.read(id) || loaded.doc_lengths_.find(id) == loaded.doc_lengths_.end()) return false;
        if (!loaded.deleted_docs_.insert(id).second) return false;
    }
    if (loaded.deleted_docs_.size() > loaded.document_count_) return false;
    for (const auto id : loaded.deleted_docs_) {
        --loaded.document_count_;
        const auto it = loaded.doc_lengths_.find(id);
        if (it != loaded.doc_lengths_.end()) loaded.total_tokens_ -= std::min<std::uint64_t>(loaded.total_tokens_, it->second);
    }

    std::uint64_t term_n = 0;
    if (!r.read(term_n) || term_n > 100000000ULL || !r.hasElements(term_n, 17)) return false;
    loaded.terms_.reserve(static_cast<std::size_t>(term_n));
    for (std::uint64_t i = 0; i < term_n; ++i) {
        std::string term;
        if (!r.readString(term) || term.empty() || loaded.terms_.count(term)) return false;
        std::uint64_t posting_n = 0;
        if (!r.read(posting_n) || posting_n > doc_n || !r.hasElements(posting_n, 8)) return false;
        auto& tl = loaded.terms_[term].postings;
        tl.reserve(static_cast<std::size_t>(posting_n));
        std::unordered_set<std::uint32_t> seen;
        for (std::uint64_t j = 0; j < posting_n; ++j) {
            Posting p;
            if (!r.read(p.doc_id) || !r.read(p.term_frequency) || p.doc_id == 0 || p.term_frequency == 0) return false;
            if (!seen.insert(p.doc_id).second) return false;
            if (loaded.doc_lengths_.find(p.doc_id) == loaded.doc_lengths_.end()) return false;
            tl.push_back(p);
        }
    }

    if (in.peek() != std::char_traits<char>::eof()) return false;
    *this = std::move(loaded);
    return true;
}

} // namespace mse
