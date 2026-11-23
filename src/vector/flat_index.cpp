#include "vector/flat_index.hpp"
#include "common/binary_io.hpp"
#include "gpu/cuda_backend.hpp"

#include <algorithm>
#include <atomic>
#include <array>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <fstream>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>
#include <utility>
#include <vector>

namespace mse {
namespace {

// Avoid multiplying worker teams when the caller concurrently issues several
// exhaustive Flat searches. One eligible search may use internal parallelism;
// concurrent eligible searches safely fall back to the serial scan path.
constexpr std::size_t kFlatParallelMinRows = 8192U;
constexpr std::size_t kFlatParallelTargetRowsPerWorker = 4096U;
constexpr std::size_t kFlatParallelMaxTopK = 256U;
constexpr std::size_t kFlatParallelWorkerCap = 8U;
std::atomic_flag flatParallelScanActive = ATOMIC_FLAG_INIT;

class ParallelScanLease {
public:
    explicit ParallelScanLease(bool requested) noexcept {
        if (requested)
            owns_ = !flatParallelScanActive.test_and_set(std::memory_order_acquire);
    }
    ParallelScanLease(const ParallelScanLease&) = delete;
    ParallelScanLease& operator=(const ParallelScanLease&) = delete;

    ~ParallelScanLease() {
        if (owns_) flatParallelScanActive.clear(std::memory_order_release);
    }
    bool owns() const noexcept { return owns_; }

private:
    bool owns_ = false;
};

// The scan lease gives one query exclusive access to this pool.
// Other callers scan serially on their own threads. The pool waits idle
// between queries.
class FlatScanPool {
public:
    FlatScanPool() {
        const auto reported = std::thread::hardware_concurrency();
        const auto count = std::min<std::size_t>(kFlatParallelWorkerCap,
                                                reported ? reported : 1U);
        try {
            for (std::size_t id = 1; id < count; ++id)
                threads_.emplace_back([this, id] { work(id); });
        } catch (...) {
            stop();
            throw;
        }
    }
    ~FlatScanPool() { stop(); }

    void run(std::size_t count, std::function<void(std::size_t)> task) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            task_ = std::move(task);
            count_ = count;
            pending_ = count - 1;
            errors_.fill(nullptr);
            ++generation_;
        }
        ready_.notify_all();
        try { task_(0); } catch (...) { errors_[0] = std::current_exception(); }
        {
            std::unique_lock<std::mutex> lock(mutex_);
            done_.wait(lock, [&] { return pending_ == 0; });
            task_ = {};
        }
        for (std::size_t id = 0; id < count; ++id)
            if (errors_[id]) std::rethrow_exception(errors_[id]);
    }

private:
    void stop() noexcept {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        for (auto& thread : threads_) if (thread.joinable()) thread.join();
    }
    void work(std::size_t id) {
        std::size_t seen = 0;
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            ready_.wait(lock, [&] { return stopping_ || generation_ != seen; });
            if (stopping_) return;
            seen = generation_;
            if (id >= count_) continue;
            lock.unlock();
            try { task_(id); } catch (...) { errors_[id] = std::current_exception(); }
            lock.lock();
            if (--pending_ == 0) done_.notify_one();
        }
    }
    std::mutex mutex_;
    std::condition_variable ready_, done_;
    std::vector<std::thread> threads_;
    std::function<void(std::size_t)> task_;
    std::array<std::exception_ptr, kFlatParallelWorkerCap> errors_{};
    std::size_t generation_ = 0, pending_ = 0, count_ = 0;
    bool stopping_ = false;
};

} // namespace

bool FlatIndex::add(std::uint32_t doc_id, const std::vector<float>& vector) {
    return repository_.add(doc_id, vector);
}

bool FlatIndex::remove(std::uint32_t doc_id) {
    return repository_.remove(doc_id);
}

std::vector<SearchHit> FlatIndex::search(const std::vector<float>& query, std::size_t top_k) const {
    if (!use_gpu_) return searchCpu(query, top_k);
    SearchExecution execution(ExecutionPolicy::gpu_preferred);
    return search(query, top_k, execution);
}

std::vector<SearchHit> FlatIndex::search(const std::vector<float>& query, std::size_t top_k,
                                        SearchExecution& execution) const {
#ifdef MSE_GPU_FLAT_RESIDENCY
    std::shared_lock<std::shared_mutex> gpu_read;
    if (execution.wantsGpu()) gpu_read = repository_.gpu_generation_.read();
#endif
    execution.index = "flat";
    execution.outcome = GpuDisposition::cpu;
    if (query.empty() || (repository_.dimensions() && query.size() != repository_.dimensions()) ||
        !std::all_of(query.begin(), query.end(), [](float value) { return std::isfinite(value); })) {
        execution.invalidate();
        return {};
    }
    if (!execution.wantsGpu()) return searchCpu(query, top_k);
    if (top_k == 0 || repository_.size() == 0) {
        execution.rejectGpu(GpuIssue::no_work);
        return {};
    }
    if (CudaBackend::probe(execution) == GpuAvailability::available) {
        std::vector<SearchHit> gpu_result;
        if (CudaBackend::flatCosineFP16(repository_.rawHalfData(), repository_.rawDocIds(),
                                      repository_.rawDeleted(), query, repository_.dimensions(),
                                      top_k, gpu_result, &execution
#ifdef MSE_GPU_FLAT_RESIDENCY
                                      , &repository_.gpu_generation_
#endif
                                      ) && !execution.cleanup_error) {
            execution.outcome = GpuDisposition::gpu;
            return gpu_result;
        }
    }
    execution.rejectGpu(execution.availability == GpuAvailability::available
        ? GpuIssue::operation_failed : GpuIssue::unavailable);
    return execution.rejected() ? std::vector<SearchHit>{} : searchCpu(query, top_k);
}

std::vector<SearchHit> FlatIndex::searchCpu(const std::vector<float>& query, std::size_t top_k) const {
    if (query.empty() || top_k == 0 || repository_.size() == 0) return {};
    if (query.size() != repository_.dimensions()) return {};

    struct Worse {
        bool operator()(const SearchHit& a, const SearchHit& b) const {
            if (a.score != b.score) return a.score > b.score;
            return a.doc_id < b.doc_id;
        }
    };

    const auto scorer = repository_.prepareCosineQuery(query);
    const std::size_t rowCount = repository_.size();

    // Row ranges can be scored independently. Each worker keeps its local
    // top-k because a row outside that set cannot reach the global top-k.
    // Use the serial scan for small ranges or large k, where dispatch and
    // merging can outweigh the scan itself. Each row keeps the same scoring
    // and tie-breaking rules in both paths.
    const unsigned reportedThreads = std::thread::hardware_concurrency();
    const std::size_t availableThreads = reportedThreads == 0 ? 1U : reportedThreads;
    const std::size_t sizeBound =
        (rowCount + kFlatParallelTargetRowsPerWorker - 1U) /
        kFlatParallelTargetRowsPerWorker;
    const bool finiteQuery = std::all_of(query.begin(), query.end(), [](float value) {
        return std::isfinite(value);
    });
    if (!finiteQuery) return {};
    const bool parallelEligible = rowCount >= kFlatParallelMinRows &&
                                  top_k <= kFlatParallelMaxTopK;
    const std::size_t desiredWorkers = parallelEligible
        ? std::max<std::size_t>(1U, std::min<std::size_t>(
              kFlatParallelWorkerCap, std::min(availableThreads, sizeBound)))
        : 1U;
    const ParallelScanLease parallelLease(desiredWorkers > 1U);
    const std::size_t workerCount = parallelLease.owns() ? desiredWorkers : 1U;

    auto scanRange = [&](std::size_t begin, std::size_t end) {
        std::vector<SearchHit> heapStorage;
        heapStorage.reserve(std::min(top_k, end - begin));
        std::priority_queue<SearchHit, std::vector<SearchHit>, Worse> heap(
            Worse{}, std::move(heapStorage));

        for (std::size_t row = begin; row < end; ++row) {
            const std::uint32_t id = repository_.docIdAt(row);
            float score = 0.0f;
            // Flat scans repository rows directly: avoid ID hash lookups and
            // reuse the query norm across the whole scan.
            if (!scorer.scoreLiveAtRow(row, score)) continue;
            const SearchHit hit{id, score};
            if (heap.size() < top_k) heap.push(hit);
            else if (score > heap.top().score ||
                     (score == heap.top().score && id < heap.top().doc_id)) {
                heap.pop();
                heap.push(hit);
            }
        }

        std::vector<SearchHit> hits;
        hits.reserve(heap.size());
        while (!heap.empty()) {
            hits.push_back(heap.top());
            heap.pop();
        }
        std::sort(hits.begin(), hits.end(), [](const SearchHit& a, const SearchHit& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.doc_id < b.doc_id;
        });
        return hits;
    };

    if (workerCount == 1U) return scanRange(0, rowCount);

    std::vector<std::vector<SearchHit>> partialResults(workerCount);
    const std::size_t baseRowsPerWorker = rowCount / workerCount;
    const std::size_t extraRows = rowCount % workerCount;
    const auto rangeFor = [&](std::size_t worker) {
        const std::size_t begin = worker * baseRowsPerWorker + std::min(worker, extraRows);
        const std::size_t length = baseRowsPerWorker + (worker < extraRows ? 1U : 0U);
        return std::pair<std::size_t, std::size_t>{begin, begin + length};
    };

    static FlatScanPool pool;
    pool.run(workerCount, [&](std::size_t worker) {
        const auto range = rangeFor(worker);
        partialResults[worker] = scanRange(range.first, range.second);
    });

    std::vector<SearchHit> mergedStorage;
    mergedStorage.reserve(std::min(top_k, rowCount));
    std::priority_queue<SearchHit, std::vector<SearchHit>, Worse> merged(
        Worse{}, std::move(mergedStorage));
    for (const auto& localHits : partialResults) {
        for (const SearchHit& hit : localHits) {
            if (merged.size() < top_k) merged.push(hit);
            else if (hit.score > merged.top().score ||
                     (hit.score == merged.top().score && hit.doc_id < merged.top().doc_id)) {
                merged.pop();
                merged.push(hit);
            }
        }
    }

    std::vector<SearchHit> result;
    result.reserve(merged.size());
    while (!merged.empty()) {
        result.push_back(merged.top());
        merged.pop();
    }
    std::sort(result.begin(), result.end(), [](const SearchHit& a, const SearchHit& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.doc_id < b.doc_id;
    });
    return result;
}

bool FlatIndex::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    BinaryWriter w(out);
    const std::uint32_t magic = 0x464C5432u; // FLT2
    if (!w.write(magic)) return false;
    const std::uint64_t n = repository_.size();
    if (!w.write(n)) return false;
    for (std::size_t i = 0; i < repository_.size(); ++i) {
        const std::uint32_t id = repository_.docIdAt(i);
        if (!w.write(id)) return false;
    }
    return static_cast<bool>(out);
}

bool FlatIndex::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    BinaryReader r(in);
    std::uint32_t magic = 0;
    std::uint64_t n = 0;
    if (!r.read(magic) || magic != 0x464C5432u || !r.read(n)) return false;
    // Flat is backed directly by VectorRepository; ensure file is structurally sane.
    if (n != repository_.size() || n > 100000000ULL) return false;
    for (std::uint64_t i = 0; i < n; ++i) {
        std::uint32_t id = 0;
        if (!r.read(id) || id != repository_.docIdAt(static_cast<std::size_t>(i))) return false;
    }
    return true;
}

} // namespace mse
