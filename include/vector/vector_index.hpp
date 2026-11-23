#pragma once

#include "common/types.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mse {

class VectorIndex {
public:
    virtual ~VectorIndex() = default;
    virtual bool add(std::uint32_t doc_id, const std::vector<float>& vector) = 0;
    virtual bool remove(std::uint32_t doc_id) = 0;
    virtual std::vector<SearchHit> search(const std::vector<float>& query, std::size_t top_k) const = 0;
    virtual bool save(const std::string& path) const = 0;
    virtual bool load(const std::string& path) = 0;
    virtual const char* name() const noexcept = 0;
};

} // namespace mse
