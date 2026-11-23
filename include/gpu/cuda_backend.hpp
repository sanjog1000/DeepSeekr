#pragma once

#include "common/types.hpp"
#include "gpu/search_execution.hpp"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace mse {

struct GpuFlatGeneration;

class CudaBackend {
public:
    // Legacy device-count predicate. Use probe for per-request diagnostics.
    static bool available() noexcept;
    static GpuAvailability probe(SearchExecution& execution) noexcept;

    // Compatibility entry point. Device resources belong to a repository
    // generation or a request workspace, so there is no global cache to clear.
    static void invalidateCaches() noexcept;

    // Distance-oriented primitives retained for direct callers.

    static bool nearestCentroids(const std::vector<float>& query,
                                 const std::vector<float>& centroids,
                                 std::size_t nlist,
                                 std::size_t dimensions,
                                 std::size_t nprobe,
                                 std::vector<std::pair<std::size_t, float>>& out);

    static bool pqScan(const std::vector<std::uint8_t>& codes,
                       const std::vector<std::uint32_t>& doc_ids,
                       std::size_t m,
                       std::size_t ks,
                       const std::vector<float>& distance_table,
                       std::size_t top_k,
                       std::vector<SearchHit>& out);

    static bool pqScanGrouped(const std::vector<std::uint8_t>& codes,
                              const std::vector<std::uint32_t>& doc_ids,
                              const std::vector<std::uint32_t>& group_ids,
                              std::size_t groups,
                              std::size_t m,
                              std::size_t ks,
                              const std::vector<float>& distance_tables,
                              std::size_t top_k,
                              std::vector<SearchHit>& out);

    static bool flatCosineFP16(const std::vector<std::uint16_t>& half_vectors,
                               const std::vector<std::uint32_t>& doc_ids,
                               const std::vector<std::uint8_t>& deleted,
                               const std::vector<float>& query,
                               std::size_t dimensions,
                               std::size_t top_k,
                               std::vector<SearchHit>& out,
                               SearchExecution* execution = nullptr
#ifdef MSE_GPU_FLAT_RESIDENCY
                               , GpuFlatGeneration* generation = nullptr
#endif
                               );
};

} // namespace mse
