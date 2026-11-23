#pragma once

#include "vector/vector_index.hpp"
#include "vector/vector_repository.hpp"
#include "common/config.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace mse {

class AddTransaction;

class IVFIndex final : public VectorIndex {
public:
    IVFIndex(VectorRepository& repository,
             std::size_t nlist = 4096,
             std::size_t nprobe = 64,
             std::size_t train_samples = 16384,
             std::size_t train_iterations = 20,
             float candidate_scan_fraction = 0.85f);

    bool add(std::uint32_t doc_id, const std::vector<float>& vector) override;
    bool remove(std::uint32_t doc_id) override;
    std::vector<SearchHit> search(const std::vector<float>& query, std::size_t top_k) const override;
    bool save(const std::string& path) const override;
    bool load(const std::string& path) override;
    const char* name() const noexcept override { return "IVF-Flat"; }

    bool train();
    bool trained() const noexcept { return trained_; }
    std::size_t nlist() const noexcept { return nlist_; }
    std::size_t nprobe() const noexcept { return nprobe_; }
    bool setSearchParameters(std::size_t probes, float scan_fraction);
    double candidateRecallAtK(const std::vector<float>& query,
                              const std::vector<std::uint32_t>& exact_doc_ids) const;

    std::vector<std::pair<std::size_t, float>> nearestLists(const std::vector<float>& query,
                                                            std::size_t count) const;

private:
    friend class ANNManager;
    VectorRepository& repository_;
    std::size_t nlist_;
    std::size_t nprobe_;
    std::size_t train_samples_;
    std::size_t train_iterations_;
    float candidate_scan_fraction_;
    bool trained_ = false;
    std::size_t dimensions_ = 0;
    std::vector<float> centroids_; // nlist x dimensions
    std::vector<std::vector<std::uint32_t>> lists_;
    // Parallel to lists_: stable repository row indices avoid a hash lookup
    // for every candidate during IVF-Flat search. Rows remain stable when a
    // document is deleted (deletion is a tombstone) or new rows are appended.
    std::vector<std::vector<std::size_t>> list_rows_;

    bool checkVector(const std::vector<float>& vector) const;
    std::size_t nearestCentroid(const std::vector<float>& vector) const;
    bool assign(std::uint32_t doc_id, AddTransaction* transaction = nullptr);
};

} // namespace mse
