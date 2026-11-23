#include "gpu/cuda_backend.hpp"
#include "gpu/ivfpq_cosine.hpp"

namespace mse {

bool CudaBackend::available() noexcept { return false; }
GpuAvailability CudaBackend::probe(SearchExecution& execution) noexcept {
    return execution.availability = GpuAvailability::not_compiled;
}
void CudaBackend::invalidateCaches() noexcept {}

bool CudaBackend::nearestCentroids(const std::vector<float>&,
                                   const std::vector<float>&,
                                   std::size_t,
                                   std::size_t,
                                   std::size_t,
                                   std::vector<std::pair<std::size_t, float>>& out) {
    out.clear();
    return false;
}

bool CudaBackend::pqScan(const std::vector<std::uint8_t>&,
                         const std::vector<std::uint32_t>&,
                         std::size_t,
                         std::size_t,
                         const std::vector<float>&,
                         std::size_t,
                         std::vector<SearchHit>& out) {
    out.clear();
    return false;
}

bool CudaBackend::pqScanGrouped(const std::vector<std::uint8_t>&,
                                 const std::vector<std::uint32_t>&,
                                 const std::vector<std::uint32_t>&,
                                 std::size_t,
                                 std::size_t,
                                 std::size_t,
                                 const std::vector<float>&,
                                 std::size_t,
                                 std::vector<SearchHit>& out) {
    out.clear();
    return false;
}

bool CudaBackend::flatCosineFP16(const std::vector<std::uint16_t>&,
                                 const std::vector<std::uint32_t>&,
                                 const std::vector<std::uint8_t>&,
                                 const std::vector<float>&,
                                 std::size_t,
                                 std::size_t,
                                 std::vector<SearchHit>& out,
                                 SearchExecution*
#ifdef MSE_GPU_FLAT_RESIDENCY
                                 , GpuFlatGeneration*
#endif
                                 ) {
    out.clear();
    return false;
}

bool gpu_ivfpq::centroidCosineKeys(const std::vector<float>&, const std::vector<float>&,
                                  const std::vector<float>&, std::vector<float>& out, SearchExecution*) {
    out.clear();
    return false;
}

bool gpu_ivfpq::residualCosineScores(const std::vector<std::uint8_t>&,
                                    const std::vector<std::size_t>&, std::size_t, std::size_t,
                                    const std::vector<float>&, const std::vector<float>&, float,
                                    const std::vector<float>&, std::vector<float>& out, SearchExecution*) {
    out.clear();
    return false;
}

} // namespace mse
