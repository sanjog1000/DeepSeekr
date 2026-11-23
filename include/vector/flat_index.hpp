#pragma once

#include "gpu/search_execution.hpp"
#include "vector/vector_index.hpp"
#include "vector/vector_repository.hpp"
#include <cstdint>

namespace mse {

class FlatIndex final : public VectorIndex {
public:
    explicit FlatIndex(VectorRepository& repository, bool use_gpu = true)
        : repository_(repository), use_gpu_(use_gpu) {}

    bool add(std::uint32_t doc_id, const std::vector<float>& vector) override;
    bool remove(std::uint32_t doc_id) override;
    std::vector<SearchHit> search(const std::vector<float>& query, std::size_t top_k) const override;
    std::vector<SearchHit> search(const std::vector<float>& query, std::size_t top_k,
                                  SearchExecution& execution) const;
    bool save(const std::string& path) const override;
    bool load(const std::string& path) override;
    const char* name() const noexcept override { return "Flat"; }

private:
    std::vector<SearchHit> searchCpu(const std::vector<float>& query, std::size_t top_k) const;
    VectorRepository& repository_;
    bool use_gpu_;
};

} // namespace mse
