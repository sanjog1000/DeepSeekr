#pragma once

#include "vector/vector_index.hpp"
#include "vector/vector_repository.hpp"
#include "common/config.hpp"

#include <cstdint>
#include <random>
#include <unordered_map>
#include <vector>

namespace mse {

class AddTransaction;

class HNSWIndex final : public VectorIndex {
public:
    HNSWIndex(VectorRepository& repository,
              std::size_t m = 24,
              std::size_t ef_construction = 160,
              std::size_t ef_search = 128);

    bool add(std::uint32_t doc_id, const std::vector<float>& vector) override;
    bool remove(std::uint32_t doc_id) override;
    std::vector<SearchHit> search(const std::vector<float>& query, std::size_t top_k) const override;
    bool save(const std::string& path) const override;
    bool load(const std::string& path) override;
    const char* name() const noexcept override { return "HNSW"; }

    bool buildFromRepository();
    bool setEfSearch(std::size_t ef);

private:
    friend class ANNManager;
    struct Node {
        std::uint32_t doc_id = 0;
        std::vector<std::vector<std::uint32_t>> neighbors;
        int level = 0;
    };

    VectorRepository& repository_;
    std::size_t M_;
    std::size_t ef_construction_;
    std::size_t ef_search_;
    std::unordered_map<std::uint32_t, Node> nodes_;
    // Keep pruning scores outside query-time nodes. Batch construction releases
    // this cache, and incremental insertion can reconstruct the scores.
    std::unordered_map<std::uint32_t, std::vector<std::vector<float>>> neighbor_scores_;
    std::uint32_t entry_point_ = 0;
    int max_level_ = -1;
    mutable std::mt19937 rng_{42};

    bool insertNode(std::uint32_t doc_id, const std::vector<float>& vector,
                    AddTransaction* transaction);
    int randomLevel();
    float similarity(std::uint32_t a, std::uint32_t b) const;
    void ensureNeighborScores(std::uint32_t doc_id);
    void prune(std::uint32_t id, int layer);
    std::vector<SearchHit> diverseNeighbors(const std::vector<SearchHit>& ranked,
                                            std::size_t limit) const;
    void connect(std::uint32_t a, std::uint32_t b, int layer, float similarity,
                 AddTransaction* transaction);
    // Prepared-score traversal reuses the query norm and validates liveness in
    // the same repository lookup. It is used for both construction and queries;
    // the serialized graph remains the ID-only representation.
    std::vector<SearchHit> searchLayerPrepared(
        const std::vector<float>& query,
        const VectorRepository::CosineQuery& scorer,
        std::uint32_t entry,
        int layer,
        std::size_t ef,
        bool reserve_query_workspace = false) const;
};

} // namespace mse
