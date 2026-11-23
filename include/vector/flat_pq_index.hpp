#pragma once

#include "vector/vector_index.hpp"
#include "vector/vector_repository.hpp"
#include "vector/product_quantizer.hpp"

#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace mse {

class AddTransaction;

class FlatPQIndex final : public VectorIndex {
public:
    FlatPQIndex(VectorRepository& repository,
                std::size_t m = 64,
                std::size_t ks = 256,
                std::size_t train_samples = 16384,
                std::size_t train_iterations = 20,
                std::size_t rerank_candidates = 512);

    bool add(std::uint32_t doc_id, const std::vector<float>& vector) override;
    bool remove(std::uint32_t doc_id) override;
    std::vector<SearchHit> search(const std::vector<float>& query, std::size_t top_k) const override;
    bool save(const std::string& path) const override;
    bool load(const std::string& path) override;
    const char* name() const noexcept override { return "FlatPQ"; }

    bool train();
    bool trained() const noexcept { return trained_; }
    std::size_t rerankCandidates() const noexcept { return rerank_candidates_; }
    double candidateRecallAtK(const std::vector<float>& query,
                              const std::vector<std::uint32_t>& exact_doc_ids) const;

private:
    friend class ANNManager;
    VectorRepository& repository_;
    ProductQuantizer pq_;
    std::size_t m_;
    std::size_t ks_;
    std::size_t train_samples_;
    std::size_t train_iterations_;
    std::size_t rerank_candidates_;
    bool trained_ = false;
    std::vector<std::uint32_t> doc_ids_;
    std::vector<std::size_t> rows_;
    std::unordered_set<std::uint32_t> indexed_doc_ids_;
    std::vector<std::uint8_t> codes_; // doc_count x m
    // Cached inverse L2 norms of decoded OPQ vectors. These remain aligned
    // with doc_ids_/codes_ and avoid an O(D) norm reconstruction per query.
    std::vector<float> reconstructed_inverse_norms_;

    bool encodeAndAppend(std::uint32_t doc_id, AddTransaction* transaction = nullptr);
    bool liveAt(std::size_t index) const;
};

} // namespace mse
