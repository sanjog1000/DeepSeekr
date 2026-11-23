#pragma once

#include "common/types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mse {

class BM25Index {
public:
    BM25Index(float k1 = 1.2f, float b = 0.75f, float delta = 0.0f);

    void clear();
    bool addDocument(std::uint32_t doc_id, const std::vector<std::string>& tokens);
    bool removeDocument(std::uint32_t doc_id);

    std::vector<SearchHit> search(const std::vector<std::string>& query,
                                  std::size_t top_k) const;

    std::size_t documentCount() const noexcept { return document_count_; }
    std::uint64_t totalTokens() const noexcept { return total_tokens_; }
    float averageDocumentLength() const noexcept;
    bool containsTerm(const std::string& term) const;
    bool containsDocument(std::uint32_t id) const {
        return doc_lengths_.count(id) != 0 && deleted_docs_.count(id) == 0;
    }
    double termIdf(const std::string& term) const;

    bool save(const std::string& path) const;
    bool load(const std::string& path);

private:
    struct TermInfo {
        std::vector<Posting> postings;
    };

    float k1_;
    float b_;
    float delta_;
    std::size_t document_count_ = 0;
    std::uint64_t total_tokens_ = 0;
    std::unordered_map<std::string, TermInfo> terms_;
    std::unordered_map<std::uint32_t, std::uint32_t> doc_lengths_;
    std::unordered_set<std::uint32_t> deleted_docs_;

    static bool hitOrder(const SearchHit& a, const SearchHit& b);
};

} // namespace mse
