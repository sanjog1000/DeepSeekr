#include <utility>
#include "gpu/cuda_backend.hpp"
#include "fault_hooks.hpp"
#include "vector/ivf_pq_index.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>


namespace {
using mse::CudaBackend;
using mse::SearchHit;
using mse::cuda_test::Hooks;
using mse::cuda_test::Stage;
using Bytes = std::vector<std::uint8_t>;
using Ids = std::vector<std::uint32_t>;
using Floats = std::vector<float>;
using Centroids = std::vector<std::pair<std::size_t, float>>;

class Observe {
public:
    explicit Observe(Hooks& hooks) : previous_(mse::cuda_test::activeHooks) {
        mse::cuda_test::activeHooks = &hooks;
    }
    ~Observe() { mse::cuda_test::activeHooks = previous_; }
    Observe(const Observe&) = delete;
    Observe& operator=(const Observe&) = delete;
private:
    Hooks* previous_;
};

void require(bool condition, const char* detail) {
    if (!condition) throw std::runtime_error(detail);
}

void cudaRequire(cudaError_t status, const char* action) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
    }
}

void released(const Hooks& hooks, int expected) {
    require(hooks.allocations == expected, "unexpected allocation count");
    require(hooks.releases == expected && hooks.releaseFailures == 0, "device release mismatch");
}

void centroidOracle(const Floats& model) {
    const Floats q{2, 1};
    const std::size_t rows = model.size() / q.size();
    Centroids expected;
    for (std::size_t row = 0; row < rows; ++row) {
        float distance = 0;
        for (std::size_t d = 0; d < q.size(); ++d) {
            const float delta = q[d] - model[row * q.size() + d];
            distance += delta * delta;
        }
        expected.emplace_back(row, distance);
    }
    std::sort(expected.begin(), expected.end(), [](const auto& a, const auto& b) {
        return a.second < b.second;
    });
    Centroids result;
    require(CudaBackend::nearestCentroids(q, model, rows, q.size(), rows, result),
            "centroid CUDA call failed");
    require(result == expected, "centroid ID or squared distance differs from oracle");
}

void pqOracle(const Bytes& codes, const Ids& ids, const Ids& groupIds, std::size_t groups,
              std::size_t m, std::size_t ks, const Floats& tables, std::size_t k) {
    std::vector<SearchHit> expected, result;
    for (std::size_t row = 0; row < ids.size(); ++row) {
        const auto group = groupIds.empty() ? 0 : groupIds.at(row);
        float distance = 0;
        for (std::size_t sub = 0; sub < m; ++sub) {
            distance += tables.at((group * m + sub) * ks + codes.at(row * m + sub));
        }
        expected.push_back({ids[row], distance});
    }
    std::sort(expected.begin(), expected.end(), [](const SearchHit& a, const SearchHit& b) {
        return a.score < b.score || (a.score == b.score && a.doc_id < b.doc_id);
    });
    expected.resize(std::min(k, expected.size()));
    const bool ok = groupIds.empty() ? CudaBackend::pqScan(codes, ids, m, ks, tables, k, result)
        : CudaBackend::pqScanGrouped(codes, ids, groupIds, groups, m, ks, tables, k, result);
    require(ok && result.size() == expected.size(), "PQ CUDA result count differs from oracle");
    for (std::size_t i = 0; i < result.size(); ++i) {
        require(result[i].doc_id == expected[i].doc_id, "PQ document ID or ordering mismatch");
        require(std::abs(result[i].score - 1.0f / (1.0f + expected[i].score)) <= 1e-7f,
                "PQ ADC score differs from oracle");
    }
}

void rejectedCodes() {
    Hooks hooks;
    Observe observe(hooks);
    for (std::size_t ks : {1, 2, 255}) {
        const Floats table(2 * ks, 1);
        for (const auto invalid : {static_cast<std::uint8_t>(ks), std::uint8_t{255}}) {
            for (const auto& codes : {Bytes{invalid, 0}, Bytes{0, invalid}}) {
                std::vector<SearchHit> result{{42, 1}};
                require(!CudaBackend::pqScan(codes, {17}, 2, ks, table, 1, result) && result.empty(),
                        "generic PQ accepted an invalid code or returned stale output");
                result = {{42, 1}};
                require(!CudaBackend::pqScanGrouped(codes, {17}, {0}, 1, 2, ks, table, 1, result) &&
                        result.empty(), "grouped PQ accepted an invalid code or returned stale output");
            }
        }
    }
    const auto huge = std::numeric_limits<std::size_t>::max();
    std::vector<SearchHit> result;
    require(!CudaBackend::pqScan({}, {}, 1, 1, {0}, 1, result), "empty scan accepted");
    require(!CudaBackend::pqScan({0}, {17}, 0, 1, {}, 1, result), "zero m accepted");
    require(!CudaBackend::pqScan({0}, {17}, 1, 0, {}, 1, result), "zero ks accepted");
    require(!CudaBackend::pqScan({0}, {17}, 1, 257, Floats(257), 1, result), "ks=257 accepted");
    require(!CudaBackend::pqScan({0}, {17}, 1, 2, {0}, 1, result), "short LUT accepted");
    require(!CudaBackend::pqScan({0}, {17}, 2, 1, {0, 0}, 1, result), "short codes accepted");
    require(!CudaBackend::pqScan({0, 0}, {17, 18}, huge / 2 + 2, 2, {0, 0}, 1, result),
            "overflowing code shape accepted");
    require(!CudaBackend::pqScan({0}, {17}, 1, 1, {0}, 0, result), "zero top-K accepted");
    released(hooks, 0);
    require(hooks.kernels == 0, "invalid codes reached a kernel");
}

void rejectedGroups() {
    Hooks hooks;
    Observe observe(hooks);
    const Ids ids{17, 25};
    for (const auto& groups : {Ids{}, Ids{0}, Ids{0, 1, 0}, Ids{0, 2},
                              Ids{0, std::numeric_limits<std::uint32_t>::max()}}) {
        std::vector<SearchHit> result{{42, 1}};
        require(!CudaBackend::pqScanGrouped({0, 0}, ids, groups, 2, 1, 1, {0, 0}, 2, result)
                && result.empty(), "invalid group accepted or stale output");
    }
    std::vector<SearchHit> result;
    require(!CudaBackend::pqScanGrouped({0, 0}, ids, {0, 1}, 2, 1, 1, {0}, 2, result),
            "short grouped table accepted");
    require(!CudaBackend::pqScanGrouped({0, 0}, ids, {0, 0}, 0, 1, 1, {}, 2, result),
            "zero groups accepted");
    require(!CudaBackend::pqScanGrouped({}, {}, {}, 1, 1, 1, {0}, 2, result),
            "empty grouped candidates accepted");
    require(!CudaBackend::pqScanGrouped({0, 0}, ids, {0, 0},
            std::numeric_limits<std::size_t>::max(), 1, 2, {0, 0}, 2, result),
            "overflowing grouped table shape accepted");
    require(!CudaBackend::pqScanGrouped({0, 0}, ids, {0, 1}, 2,
            std::numeric_limits<std::size_t>::max() / 2 + 2, 2, {0, 0, 0, 0}, 2, result),
            "overflowing grouped strides accepted");
    released(hooks, 0);
    require(hooks.kernels == 0, "invalid group IDs reached a kernel");
}

void validPq() {
    Hooks hooks;
    Observe observe(hooks);
    for (std::size_t ks : {1, 2, 255, 256}) {
        const auto last = static_cast<std::uint8_t>(ks - 1);
        Floats tables(4 * ks);
        for (std::size_t i = 0; i < tables.size(); ++i) tables[i] = static_cast<float>(i);
        pqOracle({last, last, 0, last, 0, last}, {41, 17, 9}, {}, 1, 2, ks,
                 Floats(tables.begin(), tables.begin() + 2 * ks), 2);
        pqOracle({last, last}, {41}, {0}, 1, 2, ks,
                 Floats(tables.begin(), tables.begin() + 2 * ks), 1);
        pqOracle({last, last, 0, last}, {41, 17}, {0, 1}, 2, 2, ks, tables, 5);
    }
    // 257 candidates exercise a partial final block with non-consecutive IDs.
    Ids ids(257);
    for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<std::uint32_t>(2 * i + 1);
    pqOracle(Bytes(ids.size(), 255), ids, Ids(ids.size(), 1), 2, 1, 256, Floats(512, 2), 5);
    released(hooks, 48);
    require(hooks.kernels == 13, "expected 13 synchronized PQ kernels");
}

void flatMapping() {
    Hooks hooks;
    Observe observe(hooks);
    std::vector<SearchHit> result;
    require(CudaBackend::flatCosineFP16({0x3c00, 0, 0xbc00, 0, 0x3c00, 0},
            {80, 4, 17}, {0, 0, 1}, {1, 0}, 2, 3, result), "Flat CUDA failed");
    require(result.size() == 2 && result[0].doc_id == 80 && result[0].score == 1 &&
            result[1].doc_id == 4 && result[1].score == -1, "FP16, ID or tombstone regression");
    released(hooks, 5);
    require(hooks.kernels == 1, "Flat kernel did not synchronize");
}

void centroidIdentity() {
    Hooks hooks;
    Observe observe(hooks);
    Floats model{2, 1, 8, 1};
    const auto* address = model.data();
    centroidOracle(model);
    model[0] = 9;
    model[2] = 2;
    require(model.data() == address, "in-place fixture reallocated");
    centroidOracle(model);
    // Transfer the allocation to a new model owner deterministically.
    Floats anotherOwner(std::move(model));
    require(anotherOwner.data() == address, "owner transfer did not retain address");
    anotherOwner[0] = 2;
    anotherOwner[2] = 11;
    CudaBackend::invalidateCaches();
    centroidOracle(anotherOwner);
    Floats fresh{4, 1, 13, 1};
    for (int i = 0; i < 16; ++i) centroidOracle(fresh);
    released(hooks, 57);
    require(hooks.kernels == 19, "repeated queries failed to execute");

    // Exercise allocator recycling when it occurs without relying on allocator policy.
    std::uintptr_t previous = 0;
    bool reused = false;
    for (int i = 0; i < 16 && !reused; ++i) {
        Floats temporary{2, 1, 14.0f + i, 1};
        const auto current = reinterpret_cast<std::uintptr_t>(temporary.data());
        reused = current == previous;
        centroidOracle(temporary);
        previous = current;
    }
    std::cout << (reused ? "PASS" : "NOT TESTED") << " CENT-RECYCLE allocator address reuse\n";
    require(hooks.allocations == hooks.releases && hooks.releaseFailures == 0,
            "allocator recycling fixture leaked device buffers");
}

struct Gate {
    std::promise<void> arrived, release;
    std::future<void> arrival = arrived.get_future();
    std::future<void> resume = release.get_future();

    static void pause(void* data) {
        auto& gate = *static_cast<Gate*>(data);
        gate.arrived.set_value();
        gate.resume.wait();
    }
};

template<class First, class Second>
void overlap(First first, Second second) {
    Gate gate;
    auto pending = std::async(std::launch::async, [&] {
        Hooks hooks;
        hooks.pause = &Gate::pause;
        hooks.pauseArgument = &gate;
        Observe observe(hooks);
        first(hooks);
    });
    try {
        require(gate.arrival.wait_for(std::chrono::seconds(15)) == std::future_status::ready,
                "first caller did not reach the post-upload gate");
        second();
    } catch (...) {
        gate.release.set_value();
        pending.wait();
        throw;
    }
    gate.release.set_value();
    pending.get();
}

void centroidOverlap() {
    const Floats a{2, 1, 8, 1};
    const Floats b{11, 1, 2, 1, 18, 1};
    for (const Floats* model : {&a, &b}) {
        overlap([&](const Hooks& hooks) {
            centroidOracle(a);
            released(hooks, 3);
            require(hooks.kernels == 1, "first query missed CUDA");
        }, [&] {
            CudaBackend::invalidateCaches();
            centroidOracle(*model);
            Hooks failure;
            failure.fault = Stage::Allocate;
            failure.failOn = 2;
            Observe observe(failure);
            Centroids out{{0, 99}};
            require(!CudaBackend::nearestCentroids({2, 1}, *model, model->size() / 2, 2, 1, out) &&
                    out.empty(), "overlapping upload failure returned results");
            released(failure, 1);
            CudaBackend::invalidateCaches();
        });
    }
}

void cosineIndexInstances() {
    mse::VectorRepository repoA(2), repoB(2);
    require(repoA.add(3, {1, 2}) && repoB.add(11, {8, 9}), "fixture insertion failed");
    mse::IVFPQIndex indexA(repoA, 1, 1, 1, 1, 1, 1, 2, false);
    mse::IVFPQIndex indexB(repoB, 1, 1, 1, 1, 1, 1, 2, false);
    require(indexA.train() && indexB.train(), "independent cosine fixtures failed to train");
    require(!indexA.setExactRerankBudget(9) && !indexB.setExactRerankBudget(4097),
            "out-of-range exact candidate budget accepted");
    require(indexA.setExactRerankBudget(10) && indexB.setExactRerankBudget(10),
            "valid exact candidate budget rejected");

    const auto check = [](const mse::IVFPQIndex& index, const Floats& query,
                          std::uint32_t document, const Hooks& hooks) {
        mse::SearchExecution execution(mse::ExecutionPolicy::gpu_required);
        const auto hits = index.search(query, 1, execution);
        require(hits.size() == 1 && hits[0].doc_id == document &&
                std::abs(hits[0].score - 1.0f) <= 1e-6f,
                "cosine index document or score mismatch");
        released(hooks, 4);
        const auto centroid = static_cast<unsigned>(mse::GpuKernel::centroid_cosine);
        require(hooks.kernels == 1 && execution.outcome == mse::GpuDisposition::gpu &&
                execution.attempted == centroid && execution.completed == centroid,
                "singleton must complete cosine routing and use exact reranking");
    };
    overlap([&](const Hooks& hooks) { check(indexA, {1, 2}, 3, hooks); }, [&] {
        Hooks hooks;
        Observe observe(hooks);
        require(indexB.train(), "index B retrain failed");
        check(indexB, {8, 9}, 11, hooks);
    });
}

void resourceFaults() {
    struct Fault { Stage stage; int call; int allocs; int kernels; const char* id; };
    const Fault faults[] = {
        {Stage::Allocate, 1, 0, 0, "FAULT-01 first allocation"},
        {Stage::Allocate, 3, 2, 0, "FAULT-02 later allocation"},
        {Stage::HostAllocation, 1, 4, 1, "FAULT-03 host bad_alloc"},
        {Stage::Upload, 2, 2, 0, "FAULT-04 H2D failure"},
        {Stage::Download, 1, 4, 1, "FAULT-05 D2H failure"},
        {Stage::Execution, 1, 4, 1, "FAULT-06 simulated execution failure after real synchronization"},
    };
    for (const auto& fault : faults) {
        Hooks hooks;
        hooks.fault = fault.stage;
        hooks.failOn = fault.call;
        Observe observe(hooks);
        std::vector<SearchHit> result{{42, 1}};
        require(!CudaBackend::pqScanGrouped({0, 1}, {51, 29}, {0, 1}, 2, 1, 2,
                                           {0, 1, 2, 3}, 2, result) && result.empty(),
                "fault published results or failed to return false");
        require(hooks.matches == fault.call, "fault injection point was not reached");
        released(hooks, fault.allocs);
        require(hooks.kernels == fault.kernels, "unexpected kernel activity on failure");
        std::cout << "PASS " << fault.id << " allocations=" << hooks.allocations
                  << " releases=" << hooks.releases << " kernels=" << hooks.kernels << '\n';
    }
    // The same exception path exists in each API and must unwind its own buffers.
    for (int operation = 0; operation < 3; ++operation) {
        Hooks hooks;
        hooks.fault = Stage::HostAllocation;
        Observe observe(hooks);
        Centroids centroids{{0, 99}};
        std::vector<SearchHit> hits{{42, 1}};
        bool ok = false;
        if (operation == 0) {
            ok = CudaBackend::nearestCentroids({1}, {1}, 1, 1, 1, centroids);
            require(centroids.empty(), "centroid exception retained output");
        } else if (operation == 1) {
            ok = CudaBackend::pqScan({0}, {42}, 1, 1, {0}, 1, hits);
            require(hits.empty(), "PQ exception retained output");
        } else {
            ok = CudaBackend::flatCosineFP16({0x3c00}, {42}, {0}, {1}, 1, 1, hits);
            require(hits.empty(), "Flat exception retained output");
        }
        require(!ok && hooks.matches == 1 && hooks.kernels == 1, "unwind path was not exercised");
        released(hooks, operation == 2 ? 5 : 3);
    }
}

void run(const char* id, void (*test)()) {
    std::cout << "RUN " << id << std::endl;
    test();
    std::cout << "PASS " << id << '\n';
}
} // namespace

int main(int argc, char** argv) try {
    require(argc == 2, "expected --validation, --gpu, --no-device, --reset or --multi-device");
    const std::string mode = argv[1];
    if (mode == "--validation") {
        run("PQ-REJECT", rejectedCodes);
        run("GROUP-REJECT", rejectedGroups);
        return 0;
    }
    if (mode == "--no-device") {
        require(!CudaBackend::available(), "CUDA_VISIBLE_DEVICES=-1 did not hide devices");
        Centroids out{{0, 99}};
        require(!CudaBackend::nearestCentroids({1}, {1}, 1, 1, 1, out) && out.empty(),
                "unavailable device returned a result");
        CudaBackend::invalidateCaches();
        std::cout << "PASS DEVICE-NONE valid input rejected with empty output\n";
        return 0;
    }
    require(mode == "--gpu" || mode == "--reset" || mode == "--multi-device", "unknown test mode");
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status != cudaSuccess || devices == 0) {
        std::cout << "BLOCKED CUDA device unavailable: " << cudaGetErrorString(status) << '\n';
        return 77;
    }
    if (mode == "--gpu") {
        run("PQ-REJECT", rejectedCodes);
        run("GROUP-REJECT", rejectedGroups);
        run("PQ-VALID", validPq);
        run("FLAT-MAPPING", flatMapping);
        run("CENT-IDENTITY", centroidIdentity);
        run("CENT-OVERLAP", centroidOverlap);
        run("COSINE-INDEX-INSTANCES", cosineIndexInstances);
        run("FAULTS-AND-UNWIND", resourceFaults);
    } else if (mode == "--reset") {
        Floats model{2, 1, 9, 1};
        centroidOracle(model);
        cudaRequire(cudaDeviceReset(), "cudaDeviceReset with no in-flight calls");
        model[0] = 9;
        model[2] = 2;
        centroidOracle(model);
        std::cout << "PASS DEVICE-RESET fresh upload after context reinitialization\n";
    } else {
        if (devices < 2) {
            std::cout << "NOT TESTED DEVICE-ALTERNATE requires two visible CUDA devices\n";
            return 77;
        }
        Floats model{2, 1, 9, 1};
        for (int ordinal : {0, 1, 0, 1}) {
            cudaRequire(cudaSetDevice(ordinal), "select test device");
            std::swap(model[0], model[2]);
            centroidOracle(model);
            int current = -1;
            cudaRequire(cudaGetDevice(&current), "read selected device");
            require(current == ordinal, "backend changed the selected device");
        }
        std::cout << "PASS DEVICE-ALTERNATE device 0/1/0/1\n";
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
}
