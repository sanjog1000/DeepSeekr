#pragma once

#include "common/config.hpp"
#include "gpu/search_execution.hpp"
#include "common/types.hpp"
#include "vector/vector_repository.hpp"
#include "vector/flat_index.hpp"
#include "vector/hnsw_index.hpp"
#include "vector/ivf_index.hpp"
#include "vector/flat_pq_index.hpp"
#include "vector/ivf_pq_index.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

namespace mse {

class ANNManager {
public:
    explicit ANNManager(const SearchConfig& config = SearchConfig());

    void clear();
    bool add(std::uint32_t doc_id, const std::vector<float>& vector);
    bool remove(std::uint32_t doc_id);

    bool trainCompressedIndexes();
    bool rebuildAllIndexes();

    std::vector<SearchHit> search(const std::vector<float>& query,
                                  std::size_t top_k, SearchExecution* execution = nullptr) const;

    std::vector<SearchHit> exactSearch(const std::vector<float>& query,
                                       std::size_t top_k) const;

    bool save(const std::string& directory) const;
    bool load(const std::string& directory);

    VectorRepository& repository() noexcept { return *repository_; }
    const VectorRepository& repository() const noexcept { return *repository_; }

    bool isTrained() const noexcept;
    bool cudaAvailable() const noexcept;

private:
    SearchConfig config_;
    std::unique_ptr<VectorRepository> repository_ = std::make_unique<VectorRepository>();
    void resetIndexes(bool clear_repository);
    bool loadValidated(const std::string& directory);
    std::unique_ptr<FlatIndex> flat_;
    std::unique_ptr<HNSWIndex> hnsw_;
    std::unique_ptr<IVFIndex> ivf_;
    std::unique_ptr<FlatPQIndex> flat_pq_;
    std::unique_ptr<IVFPQIndex> ivf_pq_;
};

} // namespace mse
