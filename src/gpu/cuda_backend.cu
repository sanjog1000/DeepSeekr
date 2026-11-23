#include <utility>
#include "gpu/cuda_backend.hpp"
#include "gpu/ivfpq_cosine.hpp"
#include "cuda_launch_bounds.hpp"
#ifdef MSE_GPU_FLAT_RESIDENCY
#include "gpu/flat_residency.hpp"
#include <cuda.h>
#include <atomic>
#endif

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <vector>

#ifdef MSE_CUDA_FAULT_TESTS
#include "fault_hooks.hpp"
#define MSE_CUDA_TEST_FAIL(stage) cuda_test::failAt(cuda_test::Stage::stage)
#else
#define MSE_CUDA_TEST_FAIL(stage) false
#endif

namespace mse {
#ifdef MSE_GPU_FLAT_RESIDENCY
// A primary context reset can invalidate storage independently of its handle.
struct ContextAllocation {
    CUcontext context = nullptr;
    unsigned long long context_id = 0;
    int device = -1;
    std::size_t capacity = 0;
    unsigned char* storage = nullptr;

    unsigned long long buffer_id = 0;

    bool allocationIdentity(unsigned long long& id) const noexcept {
        // The multi-attribute query returns null attributes for unmapped memory.
        // The buffer ID distinguishes a later allocation at a recycled address.
        CUcontext owner = nullptr;
        CUpointer_attribute attributes[] = {CU_POINTER_ATTRIBUTE_CONTEXT,
                                            CU_POINTER_ATTRIBUTE_BUFFER_ID};
        void* values[] = {&owner, &id};
        return cuPointerGetAttributes(2, attributes, values,
                                      reinterpret_cast<CUdeviceptr>(storage)) == CUDA_SUCCESS &&
               owner != nullptr && owner == context;
    }

    bool rememberAllocation(SearchExecution* execution) noexcept {
        if (allocationIdentity(buffer_id)) return true;
        const auto result = cudaFree(storage);
        storage = nullptr;
        if (execution) {
            execution->recordError("allocation", "buffer_identity");
            if (result != cudaSuccess && !execution->cleanup_error)
                execution->cleanup_error = cudaGetErrorName(result);
        }
        return false;
    }

    bool ownsStorage() const noexcept {
        unsigned long long id = 0;
        return storage && allocationIdentity(id) && id == buffer_id;
    }

    ~ContextAllocation() noexcept {
        if (!ownsStorage()) return;
        if (cuCtxPushCurrent(context) == CUDA_SUCCESS) {
            (void)cudaFree(storage);
            CUcontext popped;
            (void)cuCtxPopCurrent(&popped);
        }
    }
};
struct FlatDeviceRows : ContextAllocation {
    std::uint64_t epoch = 0;
    std::size_t dimensions = 0, count = 0;
};
#endif
namespace {
#ifdef MSE_GPU_FLAT_RESIDENCY
std::atomic<std::uint64_t> flat_epoch{0};

std::shared_ptr<FlatDeviceRows> acquireRows(GpuFlatGeneration& generation,
        const std::vector<std::uint16_t>& vectors, const std::vector<std::uint8_t>& deleted,
        std::size_t dim, int device, SearchExecution* execution);
#endif

using cuda_detail::blockSize;
using cuda_detail::blocksFor;

__global__ void centroidCosineKeyKernel(const float* query, const float* centroids,
                                        const float* norms, std::size_t count,
                                        std::size_t dim, float* scores) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float norm = norms[i];
    if (!(norm > 1e-12f)) {
        scores[i] = 0.0f;
        return;
    }
    double dot = 0.0;
    for (std::size_t d = 0; d < dim; ++d)
        dot += static_cast<double>(query[d]) * centroids[i * dim + d];
    scores[i] = __double2float_rn(dot / norm);
}

__global__ void residualCosineKernel(const unsigned char* codes, const std::size_t* groups,
                                     std::size_t count, std::size_t m, std::size_t ks,
                                     const float* table, const float* centroid_dots,
                                     float query_inv, const float* reconstructed_inv,
                                     float* scores) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if (reconstructed_inv[i] == 0.0f) {
        scores[i] = 0.0f;
        return;
    }
    float dot = centroid_dots[groups[i]];
    for (std::size_t s = 0; s < m; ++s)
        dot += table[s * ks + codes[i * m + s]];
    scores[i] = (dot * query_inv) * reconstructed_inv[i];
}

__global__ void centroidDistanceKernel(const float* query,
                                       const float* centroids,
                                       std::size_t nlist,
                                       std::size_t dim,
                                       float* distances) {
    const std::size_t c = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= nlist) return;
    double sum = 0.0;
    const float* centroid = centroids + c * dim;
    for (std::size_t d = 0; d < dim; ++d) {
        const float diff = query[d] - centroid[d];
        sum += static_cast<double>(diff) * diff;
    }
    distances[c] = __double2float_rn(sum);
}

__global__ void pqDistanceKernel(const unsigned char* codes,
                                 std::size_t count,
                                 std::size_t m,
                                 std::size_t ks,
                                 const float* table,
                                 float* distances) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned char* code = codes + i * m;
    float sum = 0.0f;
    for (std::size_t sub = 0; sub < m; ++sub) {
        sum += table[sub * ks + code[sub]];
    }
    distances[i] = sum;
}

__global__ void pqGroupedDistanceKernel(const unsigned char* codes,
                                        const std::uint32_t* group_ids,
                                        std::size_t count,
                                        std::size_t m,
                                        std::size_t ks,
                                        const float* tables,
                                        float* distances) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned char* code = codes + i * m;
    const std::uint32_t group = group_ids[i];
    const float* table = tables + static_cast<std::size_t>(group) * m * ks;
    float sum = 0.0f;
    for (std::size_t sub = 0; sub < m; ++sub) sum += table[sub * ks + code[sub]];
    distances[i] = sum;
}

__global__ void flatCosineKernel(const __half* vectors,
                                 const std::uint32_t* doc_ids,
                                 const unsigned char* deleted,
                                 const float* query,
                                 double query_norm,
                                 std::size_t count,
                                 std::size_t dim,
                                 float* scores) {
    const std::size_t row = blockIdx.x;
    if (row >= count) return;
    if (deleted[row]) {
        if (threadIdx.x == 0) scores[row] = -CUDART_INF_F;
        return;
    }

    double sum = 0.0;
    double vector_norm = 0.0;
    const __half* v = vectors + row * dim;
    for (std::size_t d = threadIdx.x; d < dim;) {
        const double value = static_cast<double>(__half2float(v[d]));
        sum += value * query[d];
        vector_norm += value * value;
        if (dim - d <= blockDim.x) break;
        d += blockDim.x;
    }

    __shared__ double partial[blockSize];
    __shared__ double partial_norm[blockSize];
    partial[threadIdx.x] = sum;
    partial_norm[threadIdx.x] = vector_norm;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            partial[threadIdx.x] += partial[threadIdx.x + stride];
            partial_norm[threadIdx.x] += partial_norm[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const double norm = sqrt(partial_norm[0] * query_norm);
        scores[row] = norm > 0.0 ? static_cast<float>(partial[0] / norm) : 0.0f;
    }
}

// Each warp scores one row. All lanes take the same row eligibility branch.
__global__ void flatWarpCosineKernel(const __half* vectors, const unsigned char* deleted,
        const float* query, double query_norm, std::size_t count, std::size_t dim, float* scores) {
    const unsigned lane = threadIdx.x % 32;
    const std::size_t row = static_cast<std::size_t>(blockIdx.x) * (blockSize / 32) + threadIdx.x / 32;
    if (row >= count) return;
    if (deleted[row]) {
        if (!lane) scores[row] = -CUDART_INF_F;
        return;
    }
    double dot = 0, norm2 = 0;
    const __half* values = vectors + row * dim;
    for (std::size_t d = lane; d < dim; d += 32) {
        const double v = __half2float(values[d]);
        dot += v * query[d];
        norm2 += v * v;
    }
    for (unsigned stride = 16; stride; stride /= 2) {
        dot += __shfl_down_sync(0xffffffffu, dot, stride);
        norm2 += __shfl_down_sync(0xffffffffu, norm2, stride);
    }
    if (!lane) {
        const double norm = sqrt(norm2 * query_norm);
        scores[row] = norm > 0 ? static_cast<float>(dot / norm) : 0.0f;
    }
}

bool cudaOk(cudaError_t error, SearchExecution* execution = nullptr,
            const char* stage = nullptr) noexcept {
    if (error == cudaSuccess) return true;
    if (execution) {
        execution->recordError(stage, cudaGetErrorName(error));
        if (error == cudaErrorNoKernelImageForDevice || error == cudaErrorInvalidDeviceFunction ||
            error == cudaErrorUnsupportedPtxVersion)
            execution->availability = GpuAvailability::unsupported_device;
    }
    return false;
}

bool injected(bool fail, SearchExecution* execution, const char* stage) noexcept {
    if (fail && execution) execution->recordError(stage, "injected_failure");
    return fail;
}

bool hasShape(std::size_t elements, std::size_t rows, std::size_t columns) noexcept {
    return columns != 0 && elements / columns == rows && elements % columns == 0;
}

bool finiteValues(const std::vector<float>& values) {
    return std::all_of(values.begin(), values.end(), [](float value) {
        return std::isfinite(value);
    });
}

bool validDistances(const std::vector<float>& distances) {
    return std::all_of(distances.begin(), distances.end(), [](float distance) {
        return std::isfinite(distance) && distance >= 0.0f;
    });
}

bool finiteLiveHalfRows(const std::vector<std::uint16_t>& values,
                        const std::vector<std::uint8_t>& deleted, std::size_t dim) {
    for (std::size_t row = 0; row < deleted.size(); ++row) {
        if (deleted[row]) continue;
        const auto* data = values.data() + row * dim;
        for (std::size_t d = 0; d < dim; ++d) {
            if ((data[d] & 0x7c00u) == 0x7c00u) return false;
        }
    }
    return true;
}

#ifdef MSE_GPU_FLAT_RESIDENCY
bool currentContext(CUcontext& context, unsigned long long& id, SearchExecution* execution) {
    // Initialize the runtime context before the driver query. After a device
    // reset, cuCtxGetCurrent can still report the destroyed primary context.
    if (!cudaOk(cudaFree(nullptr), execution, "device")) return false;
    const auto status = cuCtxGetCurrent(&context);
    if (status != CUDA_SUCCESS || !context || cuCtxGetId(context, &id) != CUDA_SUCCESS) {
        if (execution) execution->recordError("device", "context_identity");
        return false;
    }
    return true;
}

// Query data is overwritten on every call. A recursive call can acquire a
// different allocation while the outer frame retains its own shared lease.
std::shared_ptr<ContextAllocation> acquireScratch(std::size_t bytes, int device,
                                                  SearchExecution* execution) {
    thread_local std::shared_ptr<ContextAllocation> idle;
    CUcontext ctx = nullptr;
    unsigned long long id = 0;
    if (!currentContext(ctx, id, execution)) return {};
    if (idle && idle.use_count() == 1 && idle->context_id == id &&
        idle->device == device && idle->capacity >= bytes && idle->ownsStorage())
        return idle;
    auto next = std::make_shared<ContextAllocation>();
    next->context = ctx;
    next->context_id = id;
    next->device = device;
    constexpr std::size_t cap = 4u * 1024u * 1024u;
    std::size_t capacity = bytes;
    if (bytes <= cap) {
        capacity = 4096;
        while (capacity < bytes) capacity *= 2;
    }
    if (injected(MSE_CUDA_TEST_FAIL(Allocate), execution, "allocation") ||
        !cudaOk(cudaMalloc(&next->storage, capacity), execution, "allocation") ||
        !next->rememberAllocation(execution)) return {};
    next->capacity = capacity;
    if (capacity <= cap) idle = next;
    return next;
}

std::shared_ptr<FlatDeviceRows> acquireRows(GpuFlatGeneration& generation,
        const std::vector<std::uint16_t>& vectors, const std::vector<std::uint8_t>& deleted,
        std::size_t dim, int device, SearchExecution* execution) {
    CUcontext context = nullptr;
    unsigned long long id = 0;
    if (!currentContext(context, id, execution)) return {};
    std::lock_guard<std::mutex> lock(generation.initialization);
    const auto epoch = flat_epoch.load(std::memory_order_relaxed);
    auto& cached = generation.rows;
    if (cached && cached->context_id == id && cached->device == device &&
        cached->epoch == epoch && cached->count == deleted.size() && cached->dimensions == dim &&
        cached->ownsStorage())
        return cached;
    cached.reset();
    if (!finiteLiveHalfRows(vectors, deleted, dim)) return {};
    auto rows = std::make_shared<FlatDeviceRows>();
    rows->context = context;
    rows->context_id = id;
    rows->epoch = epoch;
    rows->device = device;
    rows->count = deleted.size();
    rows->dimensions = dim;
    const auto bytes = vectors.size() * sizeof(std::uint16_t);
    if (bytes > std::numeric_limits<std::size_t>::max() - deleted.size() ||
        injected(MSE_CUDA_TEST_FAIL(Allocate), execution, "allocation") ||
        !cudaOk(cudaMalloc(&rows->storage, bytes + deleted.size()), execution, "allocation") ||
        !rows->rememberAllocation(execution) ||
        injected(MSE_CUDA_TEST_FAIL(Upload), execution, "upload") ||
        !cudaOk(cudaMemcpy(rows->storage, vectors.data(), bytes, cudaMemcpyHostToDevice), execution, "upload") ||
        injected(MSE_CUDA_TEST_FAIL(Upload), execution, "upload") ||
        !cudaOk(cudaMemcpy(rows->storage + bytes, deleted.data(), deleted.size(), cudaMemcpyHostToDevice),
                execution, "upload") ||
        !cudaOk(cudaStreamSynchronize(nullptr), execution, "upload")) return {};
    cached = rows;
    return rows;
}
#endif

bool validCodes(const std::vector<std::uint8_t>& codes, std::size_t ks) {
    return ks >= 1 && ks <= 256 &&
           std::all_of(codes.begin(), codes.end(), [ks](auto code) { return code < ks; });
}

bool launchConfig(std::size_t blocks, std::size_t indexLanes,
                  int& device, unsigned int& grid, SearchExecution* execution = nullptr) noexcept {
    if (execution && execution->availability != GpuAvailability::available &&
        CudaBackend::probe(*execution) != GpuAvailability::available) return false;
    int maxGridX = 0;
    if ((!execution && !CudaBackend::available()) ||
        !cudaOk(cudaGetDevice(&device), execution, "device") ||
        !cudaOk(cudaDeviceGetAttribute(&maxGridX, cudaDevAttrMaxGridDimX, device),
                execution, "launch_config") ||
        maxGridX <= 0 ||
        !cuda_detail::validGrid(blocks, static_cast<std::size_t>(maxGridX), indexLanes)) {
        return false;
    }
    grid = static_cast<unsigned int>(blocks);
    return true;
}

// All buffers belong to one synchronous call on the calling host thread.
// The caller must quiesce CUDA users before destroying or resetting a context.
template<class T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(int device, SearchExecution* execution = nullptr) noexcept
        : device_(device), execution_(execution) {}
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    ~DeviceBuffer() noexcept {
        if (!pointer_ || borrowed_) return;
        int current = -1;
        // Never switch the caller's device or retry a failed free against an
        // uncertain context. A lost context is recovered by its owner.
        const auto current_status = cudaGetDevice(&current);
        const auto release_status = current_status == cudaSuccess && current == device_
            ? cudaFree(pointer_) : (current_status != cudaSuccess ? current_status : cudaErrorInvalidDevice);
        const bool released = release_status == cudaSuccess;
        if (!released && execution_ && !execution_->cleanup_error)
            execution_->cleanup_error = cudaGetErrorName(release_status);
#ifdef MSE_CUDA_FAULT_TESTS
        cuda_test::recordRelease(released);
#else
        (void)released;
#endif
    }

    bool allocate(std::size_t count) noexcept {
        if (pointer_ || !cuda_detail::fitsBytes<T>(count) ||
            injected(MSE_CUDA_TEST_FAIL(Allocate), execution_, "allocation")) return false;
        const auto bytes = count * sizeof(T);
        if (region_) {
            pointer_ = region_;
            count_ = count;
            borrowed_ = true;
            return true;
        }
        T* allocation = nullptr;
        if (!cudaOk(cudaMalloc(&allocation, bytes), execution_, "allocation")) return false;
        pointer_ = allocation;
        count_ = count;
#ifdef MSE_CUDA_FAULT_TESTS
        cuda_test::recordAllocation();
#endif
        return true;
    }

    void bind(T* region) noexcept { region_ = region; }

    template<class U>
    bool upload(const std::vector<U>& values) noexcept {
        static_assert(sizeof(U) == sizeof(T), "Upload element widths must match");
        return allocate(values.size()) && !injected(MSE_CUDA_TEST_FAIL(Upload), execution_, "upload") &&
               cudaOk(cudaMemcpy(pointer_, values.data(), count_ * sizeof(T), cudaMemcpyHostToDevice),
                      execution_, "upload");
    }

    bool download(std::vector<T>& values) const noexcept {
        return values.size() == count_ && !injected(MSE_CUDA_TEST_FAIL(Download), execution_, "download") &&
               cudaOk(cudaMemcpy(values.data(), pointer_, count_ * sizeof(T), cudaMemcpyDeviceToHost),
                      execution_, "download");
    }

    T* get() const noexcept { return pointer_; }

private:
    int device_;
    SearchExecution* execution_;
    T* pointer_ = nullptr;
    T* region_ = nullptr;
    bool borrowed_ = false;
    std::size_t count_ = 0;
};

#ifdef MSE_GPU_PQ_WORKSPACE
// Offsets are in bytes. cudaMalloc supplies the base alignment. These slices
// live until the synchronous score readback and are private to this call.
struct DeviceLayout {
    std::size_t bytes = 0;

    template<class T>
    bool append(std::size_t count, std::size_t& offset) noexcept {
        constexpr auto limit = std::numeric_limits<std::size_t>::max();
        const auto padding = (alignof(T) - bytes % alignof(T)) % alignof(T);
        if (padding > limit - bytes) return false;
        offset = bytes + padding;
        if (count > (limit - offset) / sizeof(T)) return false;
        bytes = offset + count * sizeof(T);
        return true;
    }
};
#endif

void beforeLaunch() {
    // Clear this host thread's CUDA error slot before launch so a prior
    // request's error cannot be attributed to the new kernel.
    (void)cudaGetLastError();
#ifdef MSE_CUDA_FAULT_TESTS
    cuda_test::beforeLaunch();
#endif
}

bool finishKernel(SearchExecution* status = nullptr) noexcept {
    const auto launch = cudaGetLastError();
    const auto execution = cudaDeviceSynchronize();
#ifdef MSE_CUDA_FAULT_TESTS
    if (cudaOk(launch) && cudaOk(execution)) cuda_test::recordKernel();
#endif
    return cudaOk(launch, status, "launch") && cudaOk(execution, status, "execution") &&
           !injected(MSE_CUDA_TEST_FAIL(Execution), status, "execution");
}

std::vector<float> readbackStorage(std::size_t count) {
    if (MSE_CUDA_TEST_FAIL(HostAllocation)) throw std::bad_alloc{};
    return std::vector<float>(count);
}

} // namespace

bool CudaBackend::available() noexcept {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

GpuAvailability CudaBackend::probe(SearchExecution& execution) noexcept {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || (status == cudaSuccess && count == 0))
        return execution.availability = GpuAvailability::no_device;
    if (!cudaOk(status, &execution, "device_count"))
        return execution.availability = status == cudaErrorInsufficientDriver ||
            status == cudaErrorSystemDriverMismatch || status == cudaErrorCompatNotSupportedOnDevice
            ? GpuAvailability::unsupported_device : GpuAvailability::runtime_unavailable;
    int compute_mode = 0;
    if (!cudaOk(cudaGetDevice(&execution.device), &execution, "device") ||
        !cudaOk(cudaDeviceGetAttribute(&compute_mode, cudaDevAttrComputeMode, execution.device),
                &execution, "compute_mode"))
        return execution.availability = GpuAvailability::runtime_unavailable;
    return execution.availability = compute_mode == cudaComputeModeProhibited
        ? GpuAvailability::unsupported_device : GpuAvailability::available;
}

void CudaBackend::invalidateCaches() noexcept {
#ifdef MSE_GPU_FLAT_RESIDENCY
    flat_epoch.fetch_add(1, std::memory_order_relaxed);
#endif
}

bool gpu_ivfpq::centroidCosineKeys(const std::vector<float>& query,
                                  const std::vector<float>& centroids,
                                  const std::vector<float>& centroid_norms,
                                  std::vector<float>& out, SearchExecution* execution) try {
    out.clear();
    const auto count = centroid_norms.size();
    const auto dim = query.size();
    if (!hasShape(centroids.size(), count, dim) || count > out.max_size() ||
        !finiteValues(query) || !finiteValues(centroids) ||
        !validDistances(centroid_norms)) return false;
    double norm2 = 0.0;
    for (float v : query) norm2 += static_cast<double>(v) * v;
    if (!(norm2 > 1e-24) || !std::isfinite(norm2)) return false;
    int device = -1;
    unsigned int grid = 0;
    if (!launchConfig(blocksFor(count), blockSize, device, grid, execution)) return false;
    DeviceBuffer<float> d_query(device, execution), d_centroids(device, execution), d_norms(device, execution), d_scores(device, execution);
#if defined(MSE_GPU_FLAT_RESIDENCY) && defined(MSE_GPU_PQ_WORKSPACE)
    std::shared_ptr<ContextAllocation> scratch;
    if (count > 1) {
        DeviceLayout layout;
        std::size_t q, c, n, s;
        if (!layout.append<float>(query.size(), q) || !layout.append<float>(centroids.size(), c) ||
            !layout.append<float>(count, n) || !layout.append<float>(count, s)) return false;
        scratch = acquireScratch(layout.bytes, device, execution);
        if (!scratch) return false;
        auto* base = scratch->storage;
        d_query.bind(reinterpret_cast<float*>(base + q));
        d_centroids.bind(reinterpret_cast<float*>(base + c));
        d_norms.bind(reinterpret_cast<float*>(base + n));
        d_scores.bind(reinterpret_cast<float*>(base + s));
    }
#endif
    if (!d_query.upload(query) || !d_centroids.upload(centroids) ||
        !d_norms.upload(centroid_norms) || !d_scores.allocate(count)) return false;
    if (execution) execution->attempted |= static_cast<unsigned>(GpuKernel::centroid_cosine);
    beforeLaunch();
    centroidCosineKeyKernel<<<grid, blockSize>>>(d_query.get(), d_centroids.get(),
                                               d_norms.get(), count, dim, d_scores.get());
    if (!finishKernel(execution)) return false;
    auto scores = readbackStorage(count);
    if (!d_scores.download(scores) || !finiteValues(scores)) return false;
    if (execution) execution->completed |= static_cast<unsigned>(GpuKernel::centroid_cosine);
    out.swap(scores);
    return true;
} catch (const std::bad_alloc&) {
    if (execution) execution->recordError("host_allocation", "out_of_memory");
    return false;
}

bool gpu_ivfpq::residualCosineScores(const std::vector<std::uint8_t>& codes,
                                    const std::vector<std::size_t>& group_by_row,
                                    std::size_t m, std::size_t ks,
                                    const std::vector<float>& dot_table,
                                    const std::vector<float>& centroid_dots,
                                    float query_inverse_norm,
                                    const std::vector<float>& reconstructed_inverse_norms,
                                    std::vector<float>& out, SearchExecution* execution) try {
    out.clear();
    const auto count = group_by_row.size();
    if (count > out.max_size() || !hasShape(dot_table.size(), m, ks) ||
        (count == 0 ? !codes.empty() : !hasShape(codes.size(), count, m)) ||
        reconstructed_inverse_norms.size() != count || !validCodes(codes, ks) ||
        !(query_inverse_norm > 0.0f) || !std::isfinite(query_inverse_norm) ||
        !finiteValues(dot_table) || !finiteValues(centroid_dots) ||
        !validDistances(reconstructed_inverse_norms) ||
        !std::all_of(group_by_row.begin(), group_by_row.end(),
                     [&](auto group) { return group < centroid_dots.size(); })) return false;
    if (count == 0) return CudaBackend::available();
    int device = -1;
    unsigned int grid = 0;
    if (!launchConfig(blocksFor(count), blockSize, device, grid, execution)) return false;
#ifdef MSE_GPU_PQ_WORKSPACE
    DeviceBuffer<unsigned char> workspace(device, execution);
#endif
    DeviceBuffer<std::uint8_t> d_codes(device, execution);
    DeviceBuffer<std::size_t> d_groups(device, execution);
    DeviceBuffer<float> d_table(device, execution), d_dots(device, execution), d_inv(device, execution), d_scores(device, execution);
#ifdef MSE_GPU_PQ_WORKSPACE
    DeviceLayout layout;
    std::size_t code_offset, group_offset, table_offset, dot_offset, inv_offset, score_offset;
    if (!layout.append<std::uint8_t>(codes.size(), code_offset) ||
        !layout.append<std::size_t>(count, group_offset) ||
        !layout.append<float>(dot_table.size(), table_offset) ||
        !layout.append<float>(centroid_dots.size(), dot_offset) ||
        !layout.append<float>(count, inv_offset) || !layout.append<float>(count, score_offset)) return false;
#ifdef MSE_GPU_FLAT_RESIDENCY
    auto scratch = acquireScratch(layout.bytes, device, execution);
    if (!scratch) return false;
    workspace.bind(scratch->storage);
#endif
    if (!workspace.allocate(layout.bytes)) return false;
    auto* base = workspace.get();
    d_codes.bind(base + code_offset);
    d_groups.bind(reinterpret_cast<std::size_t*>(base + group_offset));
    d_table.bind(reinterpret_cast<float*>(base + table_offset));
    d_dots.bind(reinterpret_cast<float*>(base + dot_offset));
    d_inv.bind(reinterpret_cast<float*>(base + inv_offset));
    d_scores.bind(reinterpret_cast<float*>(base + score_offset));
#endif
    if (!d_codes.upload(codes) || !d_groups.upload(group_by_row) || !d_table.upload(dot_table) ||
        !d_dots.upload(centroid_dots) || !d_inv.upload(reconstructed_inverse_norms) ||
        !d_scores.allocate(count)) return false;
    if (execution) execution->attempted |= static_cast<unsigned>(GpuKernel::pq_cosine);
    beforeLaunch();
    residualCosineKernel<<<grid, blockSize>>>(d_codes.get(), d_groups.get(), count, m, ks,
        d_table.get(), d_dots.get(), query_inverse_norm, d_inv.get(), d_scores.get());
    if (!finishKernel(execution)) return false;
    auto scores = readbackStorage(count);
    if (!d_scores.download(scores) || !finiteValues(scores)) return false;
    if (execution) execution->completed |= static_cast<unsigned>(GpuKernel::pq_cosine);
    out.swap(scores);
    return true;
} catch (const std::bad_alloc&) {
    if (execution) execution->recordError("host_allocation", "out_of_memory");
    return false;
}

bool CudaBackend::nearestCentroids(const std::vector<float>& query,
                                   const std::vector<float>& centroids,
                                   std::size_t nlist,
                                   std::size_t dimensions,
                                   std::size_t nprobe,
                                   std::vector<std::pair<std::size_t, float>>& out) try {
    out.clear();
    if (query.size() != dimensions || !hasShape(centroids.size(), nlist, dimensions) ||
        nlist == 0 || nprobe == 0 || nlist > out.max_size() ||
        !finiteValues(query) || !finiteValues(centroids)) return false;
    int device = -1;
    unsigned int grid = 0;
    if (!launchConfig(blocksFor(nlist), blockSize, device, grid)) return false;

    std::vector<float> distances;
    {
        DeviceBuffer<float> d_centroids(device), d_query(device), d_distances(device);
        if (!d_centroids.upload(centroids) || !d_query.upload(query) ||
            !d_distances.allocate(nlist)) return false;
        beforeLaunch();
        centroidDistanceKernel<<<grid, blockSize>>>(d_query.get(), d_centroids.get(),
                                                    nlist, dimensions, d_distances.get());
        if (!finishKernel()) return false;
        distances = readbackStorage(nlist);
        if (!d_distances.download(distances)) return false;
    }
    if (!validDistances(distances)) return false;

    std::vector<std::pair<std::size_t, float>> all;
    all.reserve(nlist);
    for (std::size_t i = 0; i < nlist; ++i) all.push_back({i, distances[i]});
    nprobe = std::min(nprobe, nlist);
    const auto closer = [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second < b.second;
        return a.first < b.first;
    };
    if (nprobe < all.size()) {
        std::nth_element(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(nprobe),
                         all.end(), closer);
    }
    all.resize(nprobe);
    std::sort(all.begin(), all.end(), closer);
    out.swap(all);
    return true;
} catch (const std::bad_alloc&) {
    return false;
}

bool CudaBackend::pqScan(const std::vector<std::uint8_t>& codes,
                         const std::vector<std::uint32_t>& doc_ids,
                         std::size_t m,
                         std::size_t ks,
                         const std::vector<float>& distance_table,
                         std::size_t top_k,
                         std::vector<SearchHit>& out) try {
    out.clear();
    const std::size_t count = doc_ids.size();
    if (top_k == 0 || count == 0 || count > out.max_size() ||
        !hasShape(codes.size(), count, m) || !hasShape(distance_table.size(), m, ks) ||
        !validCodes(codes, ks) || !validDistances(distance_table)) return false;
    int device = -1;
    unsigned int grid = 0;
    if (!launchConfig(blocksFor(count), blockSize, device, grid)) return false;

    std::vector<float> distances;
    {
        DeviceBuffer<std::uint8_t> d_codes(device);
        DeviceBuffer<float> d_table(device), d_dist(device);
        if (!d_codes.upload(codes) || !d_table.upload(distance_table) ||
            !d_dist.allocate(count)) return false;
        beforeLaunch();
        pqDistanceKernel<<<grid, blockSize>>>(d_codes.get(), count, m, ks,
                                              d_table.get(), d_dist.get());
        if (!finishKernel()) return false;
        distances = readbackStorage(count);
        if (!d_dist.download(distances)) return false;
    }
    if (!validDistances(distances)) return false;

    std::vector<SearchHit> hits;
    hits.reserve(count);
    for (std::size_t i = 0; i < count; ++i) hits.push_back({doc_ids[i], distances[i]});
    const std::size_t keep = std::min(top_k, hits.size());
    if (keep < hits.size()) {
        std::nth_element(hits.begin(), hits.begin() + static_cast<std::ptrdiff_t>(keep), hits.end(),
                         [](const SearchHit& a, const SearchHit& b) {
                             if (a.score != b.score) return a.score < b.score;
                             return a.doc_id < b.doc_id;
                         });
    }
    hits.resize(keep);
    std::sort(hits.begin(), hits.end(), [](const SearchHit& a, const SearchHit& b) {
        if (a.score != b.score) return a.score < b.score;
        return a.doc_id < b.doc_id;
    });
    for (auto& h : hits) h.score = 1.0f / (1.0f + h.score);
    out.swap(hits);
    return true;
} catch (const std::bad_alloc&) {
    return false;
}

bool CudaBackend::pqScanGrouped(const std::vector<std::uint8_t>& codes,
                                const std::vector<std::uint32_t>& doc_ids,
                                const std::vector<std::uint32_t>& group_ids,
                                std::size_t groups,
                                std::size_t m,
                                std::size_t ks,
                                const std::vector<float>& distance_tables,
                                std::size_t top_k,
                                std::vector<SearchHit>& out) try {
    out.clear();
    const std::size_t count = doc_ids.size();
    if (top_k == 0 || count == 0 || count > out.max_size() || groups == 0 ||
        groups - 1 > std::numeric_limits<std::uint32_t>::max() ||
        !hasShape(codes.size(), count, m) || group_ids.size() != count ||
        distance_tables.size() % groups != 0 ||
        !hasShape(distance_tables.size() / groups, m, ks) || !validCodes(codes, ks) ||
        !validDistances(distance_tables) ||
        !std::all_of(group_ids.begin(), group_ids.end(),
                     [groups](auto group) { return group < groups; })) return false;
    int device = -1;
    unsigned int grid = 0;
    if (!launchConfig(blocksFor(count), blockSize, device, grid)) return false;

    std::vector<float> distances;
    {
        DeviceBuffer<std::uint8_t> d_codes(device);
        DeviceBuffer<std::uint32_t> d_groups(device);
        DeviceBuffer<float> d_tables(device), d_dist(device);
        if (!d_codes.upload(codes) || !d_groups.upload(group_ids) ||
            !d_tables.upload(distance_tables) || !d_dist.allocate(count)) return false;
        beforeLaunch();
        pqGroupedDistanceKernel<<<grid, blockSize>>>(d_codes.get(), d_groups.get(), count, m,
                                                     ks, d_tables.get(), d_dist.get());
        if (!finishKernel()) return false;
        distances = readbackStorage(count);
        if (!d_dist.download(distances)) return false;
    }
    if (!validDistances(distances)) return false;

    std::vector<SearchHit> hits;
    hits.reserve(count);
    for (std::size_t i = 0; i < count; ++i) hits.push_back({doc_ids[i], distances[i]});
    const std::size_t keep = std::min(top_k, hits.size());
    if (keep == 0) return true;
    if (keep < hits.size()) {
        std::nth_element(hits.begin(), hits.begin() + static_cast<std::ptrdiff_t>(keep), hits.end(),
                         [](const SearchHit& a, const SearchHit& b) {
                             if (a.score != b.score) return a.score < b.score;
                             return a.doc_id < b.doc_id;
                         });
    }
    hits.resize(keep);
    std::sort(hits.begin(), hits.end(), [](const SearchHit& a, const SearchHit& b) {
        if (a.score != b.score) return a.score < b.score;
        return a.doc_id < b.doc_id;
    });
    for (auto& h : hits) h.score = 1.0f / (1.0f + h.score);
    out.swap(hits);
    return true;
} catch (const std::bad_alloc&) {
    return false;
}

bool CudaBackend::flatCosineFP16(const std::vector<std::uint16_t>& half_vectors,
                                 const std::vector<std::uint32_t>& doc_ids,
                                 const std::vector<std::uint8_t>& deleted,
                                 const std::vector<float>& query,
                                 std::size_t dimensions,
                                 std::size_t top_k,
                                 std::vector<SearchHit>& out, SearchExecution* execution
#ifdef MSE_GPU_FLAT_RESIDENCY
                                 , GpuFlatGeneration* generation
#endif
                                 ) try {
    out.clear();
    const std::size_t count = doc_ids.size();
    if (top_k == 0 || count == 0 || count > out.max_size() ||
        !hasShape(half_vectors.size(), count, dimensions) ||
        deleted.size() != count || query.size() != dimensions ||
        !finiteValues(query)) return false;
#ifdef MSE_GPU_FLAT_RESIDENCY
    // Large repositories retain the one-shot path to bound persistent memory per owner.
    constexpr std::size_t maxResidentBytes = 256u * 1024u * 1024u;
    const bool resident = generation && deleted.size() <= maxResidentBytes &&
        half_vectors.size() <= (maxResidentBytes - deleted.size()) / sizeof(std::uint16_t);
#else
    constexpr bool resident = false;
#endif
    if (!resident && !finiteLiveHalfRows(half_vectors, deleted, dimensions)) return false;
    int device = -1;
    unsigned int grid = 0;
    const bool warp_rows = dimensions == 128 || dimensions == 384;
    const auto rows_per_block = warp_rows ? blockSize / 32 : 1u;
    const auto blocks = count / rows_per_block + (count % rows_per_block != 0);
    if (!launchConfig(blocks, rows_per_block, device, grid, execution)) return false;

    double query_norm = 0.0;
    for (const float value : query) query_norm += static_cast<double>(value) * value;

    std::vector<float> scores;
    {
        DeviceBuffer<__half> d_vectors(device, execution);
        DeviceBuffer<std::uint32_t> d_ids(device, execution);
        DeviceBuffer<std::uint8_t> d_deleted(device, execution);
        DeviceBuffer<float> d_query(device, execution), d_scores(device, execution);
        const __half* vectors = nullptr;
        const unsigned char* tombstones = nullptr;
#ifdef MSE_GPU_FLAT_RESIDENCY
        std::shared_ptr<FlatDeviceRows> lease;
        if (resident) {
            lease = acquireRows(*generation, half_vectors, deleted, dimensions, device, execution);
            if (!lease) return false;
            vectors = reinterpret_cast<const __half*>(lease->storage);
            tombstones = lease->storage + half_vectors.size() * sizeof(std::uint16_t);
        } else
#endif
        {
            if (!d_vectors.upload(half_vectors) || !d_ids.upload(doc_ids) || !d_deleted.upload(deleted))
                return false;
            vectors = d_vectors.get();
            tombstones = d_deleted.get();
        }
        if (!d_query.upload(query) || !d_scores.allocate(count)) return false;
        if (execution) execution->attempted |= static_cast<unsigned>(GpuKernel::flat_cosine);
        beforeLaunch();
        if (warp_rows)
            flatWarpCosineKernel<<<grid, blockSize>>>(vectors, tombstones, d_query.get(),
                    query_norm, count, dimensions, d_scores.get());
        else
            flatCosineKernel<<<grid, blockSize>>>(vectors, d_ids.get(), tombstones,
                    d_query.get(), query_norm, count, dimensions, d_scores.get());
        if (!finishKernel(execution)) return false;
        scores = readbackStorage(count);
        if (!d_scores.download(scores)) return false;
    }

    std::vector<SearchHit> hits;
    hits.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (deleted[i]) continue;
        if (!std::isfinite(scores[i])) return false;
        hits.push_back({doc_ids[i], scores[i]});
    }
    const std::size_t keep = std::min(top_k, hits.size());
    if (keep < hits.size()) {
        std::nth_element(hits.begin(), hits.begin() + static_cast<std::ptrdiff_t>(keep), hits.end(),
                         [](const SearchHit& a, const SearchHit& b) {
                             if (a.score != b.score) return a.score > b.score;
                             return a.doc_id < b.doc_id;
                         });
    }
    hits.resize(keep);
    std::sort(hits.begin(), hits.end(), [](const SearchHit& a, const SearchHit& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.doc_id < b.doc_id;
    });
    if (execution) execution->completed |= static_cast<unsigned>(GpuKernel::flat_cosine);
    out.swap(hits);
    return true;
} catch (const std::bad_alloc&) {
    if (execution) execution->recordError("host_allocation", "out_of_memory");
    return false;
}

} // namespace mse
