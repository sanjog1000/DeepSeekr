#include "gpu/cuda_backend.hpp"
#include "vector/flat_index.hpp"
#ifdef MSE_GPU_FLAT_RESIDENCY
#include "gpu/ivfpq_cosine.hpp"
#include <cuda_runtime_api.h>
#endif
#include <atomic>
#include <filesystem>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <thread>

using namespace mse;

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

static void checkGpu(bool ok, const SearchExecution& ex, const char* message) {
    if (ok) return;
    std::cerr << message << " outcome=" << name(ex.outcome)
              << " reason=" << name(ex.reason) << " attempted=" << ex.attempted
              << " completed=" << ex.completed << " stage=" << (ex.error_stage ? ex.error_stage : "-")
              << " detail=" << (ex.error_detail ? ex.error_detail : "-")
              << " cleanup=" << (ex.cleanup_error ? ex.cleanup_error : "-") << '\n';
    throw std::runtime_error(message);
}

static std::uint32_t top(const FlatIndex& index, const std::vector<float>& query) {
    SearchExecution ex(ExecutionPolicy::gpu_required);
    const auto hits = index.search(query, 1, ex);
    checkGpu(hits.size() == 1 && ex.completed == 1 && ex.attempted == 1 &&
             ex.outcome == GpuDisposition::gpu && !ex.cleanup_error, ex, "Flat result or operation mask");
    return hits.front().doc_id;
}

#ifdef MSE_GPU_FLAT_RESIDENCY
static void checkScratch(float first, float second) {
    SearchExecution ex(ExecutionPolicy::gpu_required);
    std::vector<float> scores;
    checkGpu(gpu_ivfpq::centroidCosineKeys({first, second}, {1, 0, 0, 1}, {1, 1}, scores, &ex),
             ex, "centroid workspace");
    check(scores == std::vector<float>{first, second}, "centroid scores");
    checkGpu(gpu_ivfpq::residualCosineScores({0, 1}, {0, 0}, 1, 2, {first, second}, {0}, 1,
                                           {1, 1}, scores, &ex),
             ex, "residual workspace");
    check(scores == std::vector<float>{first, second} && ex.attempted == 6 && ex.completed == 6 &&
          !ex.cleanup_error, "residual scores or operation mask");
}
#endif

int main(int argc, char** argv) try {
    check(argc == 2 || (argc == 3 && std::string_view(argv[2]) == "--reset"),
          "expected scratch snapshot path and optional --reset");
    SearchExecution probe(ExecutionPolicy::gpu_required);
    if (CudaBackend::probe(probe) != GpuAvailability::available) {
        std::cout << "CUDA device unavailable: " << name(probe.availability) << '\n';
        return 77;
    }
    const std::vector<float> query{1, 0, 0};
    VectorRepository first(3), second(3);
    check(first.add(17, query) && first.add(91, {0,1,0}), "first model");
    check(second.add(27, query) && second.add(93, {0,1,0}), "second model");
    check(second.save(argv[1]), "snapshot save");
    FlatIndex a(first), b(second);
    check(top(a, query) == 17 && top(b, query) == 27, "independent models");
    if (argc == 3) {
#ifdef MSE_GPU_FLAT_RESIDENCY
        checkScratch(1, 0);
        const auto result = cudaDeviceReset();
        if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorName(result));
        check(top(a, query) == 17 && top(b, query) == 27, "Flat mirrors after reset");
        checkScratch(0, 1);
        std::cout << "PASS Flat mirrors and IVF-PQ workspace after quiescent device reset\n";
        return 0;
#else
        throw std::runtime_error("reset test requires resident CUDA buffers");
#endif
    }
    check(first.remove(17) && top(a, query) == 91, "tombstone");
    check(first.add(107, query) && top(a, query) == 107, "append");
    VectorRepository copy(first);
    FlatIndex c(copy);
    check(top(c, query) == 107 && copy.remove(107) && top(c, query) == 91 &&
          top(a, query) == 107, "copy independence");
    std::atomic<bool> start{false};
    auto reader = [&] {
        while (!start.load()) std::this_thread::yield();
        for (int i=0; i<40; ++i) {
            const auto id = top(a, query);
            check(id == 107 || id == 27, "mixed model generation");
        }
    };
    auto r1 = std::async(std::launch::async, reader);
    auto r2 = std::async(std::launch::async, reader);
    start.store(true);
    for (int i=0; i<8; ++i) {
        CudaBackend::invalidateCaches();
        check(first.load(argv[1]), "concurrent reload");
    }
    r1.get();
    r2.get();
    check(top(a,query)==27, "new generation");
    first.clear();
    check(first.add(33,{0,1}) && top(a,{0,1})==33, "dimension replacement");
    check(first.remove(33), "all deleted");
    SearchExecution empty(ExecutionPolicy::gpu_required);
    check(a.search({0,1},1,empty).empty() && empty.completed==1 && !empty.cleanup_error,
          "deleted-only repository");
    std::cout << "PASS independent models, concurrent reload, invalidation, tombstones, copies, dimensions, teardown\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
