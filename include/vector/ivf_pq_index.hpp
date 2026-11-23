#pragma once

#include "gpu/search_execution.hpp"

#include "vector/vector_index.hpp"
#include "vector/vector_repository.hpp"
#include "vector/product_quantizer.hpp"
#include "common/config.hpp"

#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace mse {

class AddTransaction;

class IVFPQIndex final : public VectorIndex {
public:
    IVFPQIndex(VectorRepository& repository,
               std::size_t nlist = 4096,
               std::size_t nprobe = 64,
               std::size_t m = 64,
               std::size_t ks = 256,
               std::size_t ivf_train_samples = 16384,
               std::size_t pq_train_samples = 16384,
               std::size_t train_iterations = 20,
               bool use_gpu = true,
               std::size_t ivf_train_iterations = 20,
               std::size_t rerank_candidates = 8192,
               float candidate_scan_fraction = 0.85f);

    bool add(std::uint32_t doc_id, const std::vector<float>& vector) override;
    bool remove(std::uint32_t doc_id) override;
    std::vector<SearchHit> search(const std::vector<float>& query, std::size_t top_k) const override;
    std::vector<SearchHit> search(const std::vector<float>& query, std::size_t top_k,
                                  SearchExecution& execution) const;
    bool save(const std::string& path) const override;
    bool load(const std::string& path) override;
    const char* name() const noexcept override { return "IVF-PQ"; }

    bool train();
    bool trained() const noexcept { return trained_; }
    // CPU application policy only. Zero preserves the established benchmark budget.
    bool setExactRerankBudget(std::size_t value) {
        if(!cpu_mode_ || value<10 || value>4096)return false;
        exact_rerank_budget_=value;return true;
    }
    std::size_t nlist() const noexcept { return nlist_; }
    std::size_t nprobe() const noexcept { return nprobe_; }
    std::size_t codeBytesPerVector() const noexcept { return m_; }
    std::size_t rerankCandidates() const noexcept { return rerank_candidates_; }
    bool setCpuSearchParameters(std::size_t probes, float scan_fraction,
                                std::size_t rerank_candidates);

    // CPU diagnostic: fraction of caller-supplied exact neighbors present in
    // the probed IVF lists before PQ ranking/shortlisting. IDs must use the
    // repository's document-ID convention. This diagnostic evaluates the
    // shared cosine model using host-side routing.
    double candidateRecallAtK(const std::vector<float>& query,
                              const std::vector<std::uint32_t>& exact_doc_ids) const;

    // Rebuilds list membership/codes using the current authoritative repository.
    bool rebuild();

private:
    friend class ANNManager;
    bool loadValidated(const std::string& path);
    VectorRepository& repository_;
    std::size_t nlist_;
    std::size_t nprobe_;
    std::size_t m_;
    std::size_t ks_;
    std::size_t ivf_train_samples_;
    std::size_t pq_train_samples_;
    std::size_t train_iterations_;
    std::size_t ivf_train_iterations_;
    std::size_t rerank_candidates_;
    std::size_t exact_rerank_budget_=0;
    float candidate_scan_fraction_;
    bool use_gpu_;
    // Construction selects the cosine model for both execution backends.
    // Device availability is checked when executing a GPU request.
    bool cpu_mode_;
    std::size_t dimensions_ = 0;
    bool trained_ = false;

    std::vector<float> centroids_;
    // Both routing backends consume one precomputed norm per centroid.
    std::vector<float> centroid_norms_;
    ProductQuantizer pq_;
    std::vector<std::vector<std::uint32_t>> list_ids_;
    std::vector<std::vector<std::uint8_t>> list_codes_;
    // Maintained at index build/update/load time to enforce unique membership
    // without allocating a per-query deduplication hash table.
    std::unordered_set<std::uint32_t> indexed_doc_ids_;
    // Row i supplies the inverse reconstruction norm for ID i and code i
    // within the same list for host and device cosine scoring.
    std::vector<std::vector<float>> reconstructed_inverse_norms_;

    std::size_t nearestCentroid(const std::vector<float>& vector) const;
    bool centroidVector(std::size_t list, std::vector<float>& out) const;
    bool encodeIntoList(std::uint32_t doc_id, AddTransaction* transaction = nullptr);
    void refreshCentroidNorms();
    bool rebuildReconstructedInverseNorms();
    std::vector<std::pair<std::size_t, float>> nearestLists(const std::vector<float>& query,
                                                            std::size_t count) const;
    std::vector<std::pair<std::size_t, float>> nearestCosineLists(const std::vector<float>& query,
                                                                  std::size_t count) const;
    std::vector<SearchHit> searchCosineModel(const std::vector<float>& query,
                                           std::size_t top_k,
                                           SearchExecution* execution = nullptr) const;
};

} // namespace mse
