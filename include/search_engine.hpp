#pragma once

#include "common/config.hpp"
#include "common/types.hpp"
#include "lexical/bm25.hpp"
#include "ranking/dynamic_fusion.hpp"
#include "ranking/page_rank.hpp"
#include "vector/ann_manager.hpp"

#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace mse {

struct SearchTimings {
    double bm25_ms=0,ann_ms=0,fusion_ms=0,rerank_ms=0;
    std::size_t lexical_candidates=0,semantic_candidates=0,fused_candidates=0;
};

class SearchEngine {
public:
    explicit SearchEngine(const SearchConfig& config = SearchConfig());

    bool addDocument(std::uint32_t doc_id,
                     const std::string& url,
                     const std::vector<std::string>& tokens);

    bool addEmbedding(std::uint32_t doc_id, const std::vector<float>& embedding);
    bool removeDocument(std::uint32_t doc_id);

    std::vector<SearchResult> search(const std::vector<std::string>& query_tokens,
                                     const std::vector<float>& query_embedding,
                                     const PageRankGraph& web,
                                     std::size_t top_k = 20,
                                     SearchTimings* timings = nullptr,
                                     SearchExecution* execution = nullptr) const;

    std::vector<SearchHit> exactSemanticSearch(const std::vector<float>& query,
                                               std::size_t top_k) const;

    bool trainIndexes();
    bool rebuildIndexes();

    bool saveState(const std::string& directory, std::string* error = nullptr) const;
    bool loadState(const std::string& directory, std::string* error = nullptr);

    std::size_t documentCount() const noexcept;
    std::size_t semanticDocumentCount() const noexcept;
    std::uint32_t maxDocumentId() const noexcept;
    bool cudaAvailable() const noexcept;

    // Each access takes its own lock. Use compareSemanticSearch for a
    // same-generation comparison with owned results across a reload.
    std::size_t embeddingDimensions() const;
    bool initializeEmptyEmbeddingStore(std::size_t dimensions);

    struct SemanticComparison {
        std::vector<SearchHit> exact;
        std::vector<SearchHit> approximate;
    };
    SemanticComparison compareSemanticSearch(const std::vector<float>& query, std::size_t top_k,
                                             SearchExecution& execution) const;

private:
    SearchConfig config_;
    BM25Index bm25_;
    std::unique_ptr<ANNManager> ann_;
    DynamicFusion fusion_;
    std::unordered_map<std::uint32_t, std::string> urls_;
    std::uint32_t current_id_ = 0;
    mutable std::shared_mutex mutex_;

    bool saveDocuments(const std::string& path) const;
    bool loadDocuments(const std::string& path);
};

} // namespace mse
