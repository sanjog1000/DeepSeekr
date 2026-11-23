#include "vector/vector_repository.hpp"
#include "vector/flat_index.hpp"
#include "vector/hnsw_index.hpp"
#include "vector/ivf_index.hpp"
#include "vector/flat_pq_index.hpp"
#include "vector/ivf_pq_index.hpp"
#include "mse_build_info.hpp"
#include "gpu/cuda_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

using namespace mse;
using Clock = std::chrono::steady_clock;

static std::vector<float> makeVector(std::size_t d, std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(d);
    double n = 0.0;
    for (float& x : v) { x = dist(rng); n += static_cast<double>(x) * x; }
    const float inv = 1.0f / static_cast<float>(std::sqrt(n));
    for (float& x : v) x *= inv;
    return v;
}

static bool parseUnsigned(const char* text, std::size_t& output) {
    if (!text || !*text) return false;
    for (const char* p = text; *p; ++p) {
        if (*p < '0' || *p > '9') return false;
    }
    try {
        const unsigned long long parsed = std::stoull(text);
        if (parsed > static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max())) return false;
        output = static_cast<std::size_t>(parsed);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

static bool envSize(const char* name, std::size_t fallback, std::size_t minimum,
                    std::size_t maximum, std::size_t& output) {
    const char* value = std::getenv(name);
    if (!value || !*value) {
        output = fallback;
        return true;
    }
    // Reject signs, trailing characters, overflow and silent fallback. A typo
    // in benchmark configuration must not quietly change the experiment.
    for (const char* p = value; *p; ++p) {
        if (*p < '0' || *p > '9') {
            std::cerr << "Invalid " << name << "='" << value << "': expected an unsigned integer.\n";
            return false;
        }
    }
    try {
        const unsigned long long parsed = std::stoull(value);
        if (parsed < minimum || parsed > maximum) {
            std::cerr << "Invalid " << name << "='" << value << "': expected ["
                      << minimum << ", " << maximum << "].\n";
            return false;
        }
        output = static_cast<std::size_t>(parsed);
        return true;
    } catch (const std::exception&) {
        std::cerr << "Invalid " << name << "='" << value << "': integer overflow.\n";
        return false;
    }
}

static bool readFloats(const std::string& path, std::size_t count, std::vector<float>& values) {
    if (count > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max()) / sizeof(float)) return false;
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    values.resize(count);
    if (count != 0) in.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(count * sizeof(float)));
    return static_cast<bool>(in) && in.peek() == std::char_traits<char>::eof();
}

static bool readGroundTruth(const std::string& path, std::size_t count, std::vector<std::int32_t>& ids) {
    if (count > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max()) / sizeof(std::int32_t)) return false;
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    ids.resize(count);
    if (count != 0) in.read(reinterpret_cast<char*>(ids.data()), static_cast<std::streamsize>(count * sizeof(std::int32_t)));
    return static_cast<bool>(in) && in.peek() == std::char_traits<char>::eof();
}

static std::vector<std::string> selectedIndexes() {
    const char* value = std::getenv("MSE_WHICH");
    if (!value || !*value) return {"flat", "hnsw", "ivfflat", "flatpq", "ivfpq"};
    std::vector<std::string> result;
    const std::set<std::string> allowed{"flat", "hnsw", "ivfflat", "flatpq", "ivfpq"};
    std::string list(value);
    std::size_t start = 0;
    while (start <= list.size()) {
        const auto end = list.find(',', start);
        const std::string item = list.substr(start, end == std::string::npos ? std::string::npos : end - start);
        if (item.empty()) {
            std::cerr << "Invalid MSE_WHICH: empty index name in '" << list << "'.\n";
            return {};
        }
        if (allowed.find(item) == allowed.end()) {
            std::cerr << "Invalid MSE_WHICH index '" << item
                      << "'. Allowed: flat,hnsw,ivfflat,flatpq,ivfpq.\n";
            return {};
        }
        if (std::find(result.begin(), result.end(), item) != result.end()) {
            std::cerr << "Duplicate index '" << item << "' in MSE_WHICH.\n";
            return {};
        }
        result.push_back(item);
        if (end == std::string::npos) break;
        start = end + 1;
    }
    return result;
}

static double percentileLinear(const std::vector<double>& sortedValues, double p) {
    if (sortedValues.empty()) return 0.0;
    if (sortedValues.size() == 1) return sortedValues.front();
    const double position = p * static_cast<double>(sortedValues.size() - 1);
    const auto lower = static_cast<std::size_t>(std::floor(position));
    const auto upper = static_cast<std::size_t>(std::ceil(position));
    const double fraction = position - static_cast<double>(lower);
    return sortedValues[lower] + fraction * (sortedValues[upper] - sortedValues[lower]);
}

static double medianOf(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return percentileLinear(values, 0.5);
}

static bool allFinite(const std::vector<float>& values) {
    return std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); });
}

static const char* platformName() {
#if defined(_WIN32)
    return "Windows";
#elif defined(__APPLE__)
    return "macOS";
#elif defined(__linux__)
    return "Linux";
#else
    return "unknown";
#endif
}

static const char* architectureName() {
#if defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    return "aarch64";
#elif defined(__i386__) || defined(_M_IX86)
    return "x86";
#else
    return "unknown";
#endif
}

struct TrialStats {
    double buildMs = 0.0;
    double recall10 = 0.0;
    double candidateRecall10 = -1.0;
    double p50Ms = 0.0;
    double p95Ms = 0.0;
    double p99Ms = 0.0;
    double meanMs = 0.0;
    double serialQps = 0.0;
};

static int runFileBenchmark(int argc, char** argv) {
    if (argc != 7) {
        std::cerr << "Usage: ann_benchmark BASE.f32 QUERIES.f32 GT.i32 N D NQ\n"
                  << "GT.i32 contains NQ * 10 zero-based int32 IDs; float files are raw float32.\n";
        return 2;
    }

    std::size_t n = 0, d = 0, nq = 0;
    if (!parseUnsigned(argv[4], n) || !parseUnsigned(argv[5], d) || !parseUnsigned(argv[6], nq)) {
        std::cerr << "N, D and NQ must be unsigned integer values with no trailing characters.\n";
        return 2;
    }
    constexpr std::size_t k = 10;
    if (n == 0 || d == 0 || nq == 0 ||
        n > std::numeric_limits<std::size_t>::max() / d ||
        nq > std::numeric_limits<std::size_t>::max() / d ||
        nq > std::numeric_limits<std::size_t>::max() / k ||
        n >= std::numeric_limits<std::uint32_t>::max()) {
        std::cerr << "Invalid benchmark dimensions.\n";
        return 2;
    }

    std::size_t trials = 0, requestedWarmups = 0, nlist = 0, nprobe = 0;
    std::size_t pq_m = 0, pq_ks = 0, pq_train_samples = 0, pq_train_iterations = 0;
    std::size_t ivf_train_samples = 0, ivf_train_iterations = 0;
    std::size_t flatpq_shortlist = 0, ivfpq_shortlist = 0;
    std::size_t hnsw_m = 0, hnsw_ef_construction = 0, hnsw_ef_search = 0;
    if (!envSize("MSE_TRIALS", 3, 1, 100, trials) ||
        !envSize("MSE_WARMUP_QUERIES", nq, 0, 1000000, requestedWarmups) ||
        !envSize("NLIST", 256, 1, 1000000, nlist) ||
        !envSize("NPROBE", 64, 1, 1000000, nprobe) ||
        !envSize("MSE_PQ_M", 64, 1, 4096, pq_m) ||
        !envSize("MSE_PQ_KS", 256, 1, 256, pq_ks) ||
        !envSize("MSE_PQ_TRAIN_SAMPLES", 16384, 256, 1000000, pq_train_samples) ||
        !envSize("MSE_PQ_TRAIN_ITERS", 20, 2, 100, pq_train_iterations) ||
        !envSize("MSE_IVF_TRAIN_SAMPLES", 16384, 256, 1000000, ivf_train_samples) ||
        !envSize("MSE_IVF_TRAIN_ITERS", 20, 2, 100, ivf_train_iterations) ||
        !envSize("MSE_FLATPQ_SHORTLIST", 512, 10, 10000000, flatpq_shortlist) ||
        !envSize("MSE_IVFPQ_SHORTLIST", 8192, 10, 10000000, ivfpq_shortlist) ||
        !envSize("MSE_HNSW_M", 16, 2, 512, hnsw_m) ||
        !envSize("MSE_HNSW_EF_CONSTRUCTION", 100, 8, 100000, hnsw_ef_construction) ||
        !envSize("MSE_HNSW_EF_SEARCH", 128, 8, 1000000, hnsw_ef_search)) {
        return 2;
    }
    float candidateScanFraction = 0.85f;
    if (const char* value = std::getenv("MSE_IVF_SCAN_FRACTION")) {
        try {
            std::size_t consumed = 0;
            const float parsed = std::stof(value, &consumed);
            if (consumed != std::string(value).size() || !std::isfinite(parsed) || parsed < 0.05f || parsed > 1.0f) {
                std::cerr << "Invalid MSE_IVF_SCAN_FRACTION='" << value << "': expected [0.05, 1.0].\n";
                return 2;
            }
            candidateScanFraction = parsed;
        } catch (const std::exception&) {
            std::cerr << "Invalid MSE_IVF_SCAN_FRACTION='" << value << "'.\n";
            return 2;
        }
    }
    if (nprobe > nlist) {
        std::cerr << "NPROBE=" << nprobe << " must not exceed NLIST=" << nlist << ".\n";
        return 2;
    }
    const std::size_t warmupQueries = std::min(requestedWarmups, nq);
    const auto selected = selectedIndexes();
    if (selected.empty()) return 2;

    const char* gpu_setting = std::getenv("MSE_BENCHMARK_GPU_REQUIRED");
    const bool gpu_required = gpu_setting != nullptr;
    if (gpu_required) {
        if (std::string(gpu_setting) != "1" ||
            std::any_of(selected.begin(), selected.end(), [](const std::string& index) {
                return index != "flat" && index != "ivfpq";
            })) {
            std::cerr << "Set MSE_BENCHMARK_GPU_REQUIRED=1 with MSE_WHICH=flat,ivfpq or either route.\n";
            return 2;
        }
        SearchExecution probe(ExecutionPolicy::gpu_required);
        if (CudaBackend::probe(probe) != GpuAvailability::available) {
            std::cerr << "GPU benchmark unavailable: " << name(probe.availability) << '\n';
            return 2;
        }
    }

    std::vector<float> base, queries;
    std::vector<std::int32_t> groundTruth;
    if (!readFloats(argv[1], n * d, base) ||
        !readFloats(argv[2], nq * d, queries) ||
        !readGroundTruth(argv[3], nq * k, groundTruth)) {
        std::cerr << "Could not read exact-size benchmark inputs. Check paths, dimensions and binary formats.\n";
        return 2;
    }
    if (!allFinite(base) || !allFinite(queries)) {
        std::cerr << "Benchmark inputs contain NaN or infinity.\n";
        return 2;
    }
    for (std::size_t qi = 0; qi < nq; ++qi) {
        std::unordered_set<std::int32_t> seen;
        seen.reserve(k);
        for (std::size_t j = 0; j < k; ++j) {
            const auto id = groundTruth[qi * k + j];
            if (id < 0 || static_cast<std::size_t>(id) >= n) {
                std::cerr << "Ground-truth ID out of range at query " << qi << ": " << id << ".\n";
                return 2;
            }
            if (!seen.insert(id).second) {
                std::cerr << "Duplicate ground-truth ID at query " << qi << ": " << id << ".\n";
                return 2;
            }
        }
    }

    std::cout << std::fixed << std::setprecision(6);
    std::cout << std::unitbuf;
    std::ofstream latencyFile;
    if (const char* path = std::getenv("MSE_LATENCIES_FILE")) {
        latencyFile.open(path);
        if (!latencyFile) {
            std::cerr << "Cannot open latency output file.\n";
            return 2;
        }
        latencyFile << "index,trial,query,latency_ms\n" << std::setprecision(12);
    }
    const std::string effectiveBuildType =
        (std::string(MSE_CMAKE_BUILD_CONFIG).empty() ?
         (std::string(MSE_CMAKE_CONFIGURED_BUILD_TYPE).empty() ? "multi-config/unspecified" : MSE_CMAKE_CONFIGURED_BUILD_TYPE) :
         std::string(MSE_CMAKE_BUILD_CONFIG));
    std::cout << "META,retrieval_policy=" << (gpu_required ? "gpu_required" : "cpu_only")
              << ",pq_ks=" << pq_ks << '\n';
    std::cout << "META,compiler_id=" << MSE_CMAKE_COMPILER_ID
              << ",compiler_version=" << MSE_CMAKE_COMPILER_VERSION
              << ",build_type=" << std::quoted(effectiveBuildType)
              << ",generator=" << std::quoted(MSE_CMAKE_GENERATOR)
              << ",platform=" << platformName()
              << ",architecture=" << architectureName()
              << ",native_simd=" << (MSE_ENABLE_NATIVE_SIMD ? "on" : "off")
              << ",cuda_cmake_option=" << (MSE_ENABLE_CUDA_OPTION ? "on" : "off")
#ifdef MSE_HAS_CUDA
              << ",cuda_backend_compiled=on"
#else
              << ",cuda_backend_compiled=off"
#endif
              << '\n';
    std::cout << "META,base_file=" << std::quoted(argv[1])
              << ",queries_file=" << std::quoted(argv[2])
              << ",ground_truth_file=" << std::quoted(argv[3])
              << ",n=" << n << ",d=" << d << ",nq=" << nq << ",k=" << k
              << ",nlist=" << nlist << ",nprobe=" << nprobe
              << ",pq_m=" << pq_m << ",pq_train_samples=" << pq_train_samples
              << ",hnsw_m=" << hnsw_m << ",hnsw_ef_construction=" << hnsw_ef_construction
              << ",hnsw_ef_search=" << hnsw_ef_search
              << ",hnsw_neighbor_selection=diversity_with_degree_fill"
              << ",ivf_train_samples=" << ivf_train_samples
              << ",ivf_train_iterations=" << ivf_train_iterations
              << ",pq_train_iterations=" << pq_train_iterations
              << ",flatpq_shortlist=" << flatpq_shortlist
              << ",ivfpq_shortlist=" << ivfpq_shortlist
              << ",ivf_candidate_scan_fraction=" << candidateScanFraction
              << ",trials=" << trials << ",warmup_queries_per_trial=" << warmupQueries
              << ",warmup_policy=first_queries_before_each_trial"
              << ",threading=serial_outer_query_loop"
              << ",flat_scan_policy=auto_parallel_rows_when_n_ge_8192_and_top_k_le_256_and_finite_query"
              << ",flat_parallel_worker_cap=8"
              << ",flat_parallel_rows_per_worker_target=4096"
              << ",flat_parallel_guard=single_active_team"
              << ",flat_worker_lifecycle=persistent_sleeping_process_pool"
              << ",recall_denominator=nq*k_per_trial"
              << ",percentile_method=linear_interpolation_(n-1)*p"
              << ",query_timing=search_call_only"
              << ",candidate_coverage_diagnostic=separate_pass_after_timed_queries"
              << ",index_build_timing=training_or_graph_build_only_repository_load_excluded"
              << ",flat_build_ms_semantics=no_separate_index_build_not_measured_as_zero"
              << '\n';
    std::cout << "META,configured_global_cxx_flags=" << std::quoted(MSE_CMAKE_CXX_FLAGS)
              << ",configured_release_cxx_flags=" << std::quoted(MSE_CMAKE_CXX_FLAGS_RELEASE)
              << ",configured_relwithdebinfo_cxx_flags=" << std::quoted(MSE_CMAKE_CXX_FLAGS_RELWITHDEBINFO)
              << ",configured_debug_cxx_flags=" << std::quoted(MSE_CMAKE_CXX_FLAGS_DEBUG)
              << '\n';

    const auto loadStart = Clock::now();
    VectorRepository repo(d);
    for (std::size_t i = 0; i < n; ++i) {
        const auto begin = base.begin() + static_cast<std::ptrdiff_t>(i * d);
        if (!repo.add(static_cast<std::uint32_t>(i + 1),
                      std::vector<float>(begin, begin + static_cast<std::ptrdiff_t>(d)))) {
            std::cerr << "Failed adding vector " << i << ".\n";
            return 3;
        }
    }
    const double repositoryLoadMs = std::chrono::duration<double, std::milli>(Clock::now() - loadStart).count();
    std::cout << "RESULT,repository,load_ms=" << repositoryLoadMs << ",vectors=" << n
              << ",dimensions=" << d << ",load_excluded_from_index_build_ms=true\n";

    auto measure = [&](const std::string& name, auto&& makeIndex, auto&& buildIndex,
                       auto&& searchIndex, auto&& candidateRecallIndex,
                       bool hasSeparateBuild) -> bool {
        std::vector<TrialStats> results;
        results.reserve(trials);

        for (std::size_t trial = 1; trial <= trials; ++trial) {
            auto index = makeIndex();
            double buildMs = 0.0;
            if (hasSeparateBuild) {
                const auto t0 = Clock::now();
                const bool ok = buildIndex(*index);
                const auto t1 = Clock::now();
                buildMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
                if (!ok) {
                    std::cerr << name << " build/train failed on trial " << trial << ".\n";
                    return false;
                }
            } else if (!buildIndex(*index)) {
                std::cerr << name << " initialization failed on trial " << trial << ".\n";
                return false;
            }

            // The warm-up policy is deterministic and configurable. Set
            // MSE_WARMUP_QUERIES=0 to disable the explicit query warm-up pass.
            for (std::size_t qi = 0; qi < warmupQueries; ++qi) {
                const auto begin = queries.begin() + static_cast<std::ptrdiff_t>(qi * d);
                const std::vector<float> query(begin, begin + static_cast<std::ptrdiff_t>(d));
                (void)searchIndex(*index, query);
            }

            std::vector<double> latencies;
            latencies.reserve(nq);
            std::size_t hits = 0;
            double candidateRecallTotal = 0.0;
            std::size_t candidateRecallQueries = 0;
            for (std::size_t qi = 0; qi < nq; ++qi) {
                const auto begin = queries.begin() + static_cast<std::ptrdiff_t>(qi * d);
                const std::vector<float> query(begin, begin + static_cast<std::ptrdiff_t>(d));
                const auto t0 = Clock::now();
                const auto found = searchIndex(*index, query);
                const auto t1 = Clock::now();
                latencies.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

                std::unordered_set<std::uint32_t> returned;
                returned.reserve(found.size());
                for (const auto& hit : found) {
                    if (hit.doc_id != 0) returned.insert(hit.doc_id - 1);
                }
                for (std::size_t j = 0; j < k; ++j) {
                    if (returned.find(static_cast<std::uint32_t>(groundTruth[qi * k + j])) != returned.end()) ++hits;
                }
            }

            // Export only after all timed searches; file I/O cannot interrupt
            // an individual query or change the between-query cache protocol.
            if (latencyFile.is_open()) {
                for (std::size_t qi = 0; qi < latencies.size(); ++qi)
                    latencyFile << name << ',' << trial << ',' << qi << ',' << latencies[qi] << '\n';
                latencyFile.flush();
                if (!latencyFile) return false;
            }

            // Run candidate-coverage diagnostics only after every timed query in
            // this trial. Calling the diagnostic immediately before search can
            // warm list IDs and repository metadata, biasing the latency results.
            if (name == "MSE-IVF-PQ" || name == "MSE-FlatPQ" || name == "MSE-IVF-Flat") {
                for (std::size_t qi = 0; qi < nq; ++qi) {
                    const auto begin = queries.begin() + static_cast<std::ptrdiff_t>(qi * d);
                    const std::vector<float> query(begin, begin + static_cast<std::ptrdiff_t>(d));
                    std::vector<std::uint32_t> exact_ids;
                    exact_ids.reserve(k);
                    for (std::size_t j = 0; j < k; ++j) {
                        exact_ids.push_back(static_cast<std::uint32_t>(groundTruth[qi * k + j]) + 1U);
                    }
                    const double candidate_recall = candidateRecallIndex(*index, query, exact_ids);
                    if (candidate_recall >= 0.0 && std::isfinite(candidate_recall)) {
                        candidateRecallTotal += candidate_recall;
                        ++candidateRecallQueries;
                    }
                }
            }

            std::vector<double> sortedLatencies = latencies;
            std::sort(sortedLatencies.begin(), sortedLatencies.end());
            const double mean = std::accumulate(latencies.begin(), latencies.end(), 0.0) /
                                static_cast<double>(latencies.size());
            TrialStats stats;
            stats.buildMs = buildMs;
            stats.recall10 = static_cast<double>(hits) / static_cast<double>(nq * k);
            stats.candidateRecall10 = candidateRecallQueries == 0
                ? -1.0 : candidateRecallTotal / static_cast<double>(candidateRecallQueries);
            stats.p50Ms = percentileLinear(sortedLatencies, 0.50);
            stats.p95Ms = percentileLinear(sortedLatencies, 0.95);
            stats.p99Ms = percentileLinear(sortedLatencies, 0.99);
            stats.meanMs = mean;
            stats.serialQps = mean > 0.0 ? 1000.0 / mean : 0.0;
            results.push_back(stats);

            std::cout << "TRIAL," << name << ",trial=" << trial
                      << ",build_ms=";
            if (hasSeparateBuild) std::cout << buildMs;
            else std::cout << "NA";
            std::cout << ",recall10=" << stats.recall10
                      << ",candidate_recall10=";
            if (stats.candidateRecall10 >= 0.0) std::cout << stats.candidateRecall10;
            else std::cout << "NA";
            std::cout
                      << ",p50_ms=" << stats.p50Ms
                      << ",p95_ms=" << stats.p95Ms
                      << ",p99_ms=" << stats.p99Ms
                      << ",mean_query_ms=" << stats.meanMs
                      << ",serial_qps=" << stats.serialQps
                      << ",measured_queries=" << nq
                      << ",warmup_queries=" << warmupQueries << '\n';
        }

        std::vector<double> buildValues, recalls, candidateRecalls, p50Values, p95Values, p99Values, qpsValues;
        buildValues.reserve(results.size()); recalls.reserve(results.size());
        p50Values.reserve(results.size()); p95Values.reserve(results.size());
        p99Values.reserve(results.size()); qpsValues.reserve(results.size());
        for (const auto& item : results) {
            if (hasSeparateBuild) buildValues.push_back(item.buildMs);
            recalls.push_back(item.recall10);
            if (item.candidateRecall10 >= 0.0) candidateRecalls.push_back(item.candidateRecall10);
            p50Values.push_back(item.p50Ms);
            p95Values.push_back(item.p95Ms);
            p99Values.push_back(item.p99Ms);
            qpsValues.push_back(item.serialQps);
        }
        const auto minOf = [](std::vector<double> values) {
            return *std::min_element(values.begin(), values.end());
        };
        const auto maxOf = [](std::vector<double> values) {
            return *std::max_element(values.begin(), values.end());
        };
        const double recallMean = std::accumulate(recalls.begin(), recalls.end(), 0.0) /
                                  static_cast<double>(recalls.size());
        std::cout << "SUMMARY," << name << ",trials=" << trials
                  << ",build_ms_semantics=" << (hasSeparateBuild ? "measured" : "not_applicable")
                  << ",build_ms_median=";
        if (hasSeparateBuild) std::cout << medianOf(buildValues);
        else std::cout << "NA";
        if (hasSeparateBuild) {
            std::cout << ",build_ms_min=" << minOf(buildValues)
                      << ",build_ms_max=" << maxOf(buildValues);
        }
        std::cout << ",recall10_mean=" << recallMean
                  << ",candidate_recall10_mean=";
        if (candidateRecalls.empty()) std::cout << "NA";
        else std::cout << (std::accumulate(candidateRecalls.begin(), candidateRecalls.end(), 0.0) /
                           static_cast<double>(candidateRecalls.size()));
        std::cout
                  << ",p50_ms_median=" << medianOf(p50Values)
                  << ",p50_ms_min=" << minOf(p50Values)
                  << ",p50_ms_max=" << maxOf(p50Values)
                  << ",p95_ms_median=" << medianOf(p95Values)
                  << ",p99_ms_median=" << medianOf(p99Values)
                  << ",serial_qps_median=" << medianOf(qpsValues) << '\n';
        return true;
    };

    const auto wants = [&](const char* name) {
        return std::find(selected.begin(), selected.end(), name) != selected.end();
    };

    const auto search_cpu = [](auto& index, const auto& query) { return index.search(query, 10); };
    const auto search_gpu = [](auto& index, const auto& query) {
        SearchExecution execution(ExecutionPolicy::gpu_required);
        auto hits = index.search(query, 10, execution);
        if (execution.outcome != GpuDisposition::gpu || execution.completed == 0 || execution.cleanup_error) {
            throw std::runtime_error(std::string("GPU benchmark query failed: ") + name(execution.reason));
        }
        return hits;
    };
    if (wants("flat")) {
        const auto run_flat = [&](const auto& search) {
            return measure("MSE-Flat",
                [&]() { return std::make_unique<FlatIndex>(repo, false); },
                [](auto&) { return true; }, search,
                [](auto&, const auto&, const auto&) { return -1.0; }, false);
        };
        if (!(gpu_required ? run_flat(search_gpu) : run_flat(search_cpu))) return 4;
    }
    if (wants("hnsw")) {
        const bool ok = measure("MSE-HNSW",
            [&]() { return std::make_unique<HNSWIndex>(repo, hnsw_m, hnsw_ef_construction, hnsw_ef_search); },
            [](auto& index) { return index.buildFromRepository(); },
            [](auto& index, const auto& query) { return index.search(query, 10); },
            [](auto&, const auto&, const auto&) { return -1.0; }, true);
        if (!ok) return 4;
    }
    if (wants("ivfflat")) {
        const bool ok = measure("MSE-IVF-Flat",
            [&]() { return std::make_unique<IVFIndex>(repo, nlist, nprobe, ivf_train_samples, ivf_train_iterations, candidateScanFraction); },
            [](auto& index) { return index.train(); },
            [](auto& index, const auto& query) { return index.search(query, 10); },
            [](auto& index, const auto& query, const auto& exact_ids) { return index.candidateRecallAtK(query, exact_ids); }, true);
        if (!ok) return 5;
    }
    if (wants("flatpq")) {
        const bool ok = measure("MSE-FlatPQ",
            [&]() { return std::make_unique<FlatPQIndex>(repo, pq_m, pq_ks, pq_train_samples, pq_train_iterations, flatpq_shortlist); },
            [](auto& index) { return index.train(); },
            [](auto& index, const auto& query) { return index.search(query, 10); },
            [](auto& index, const auto& query, const auto& exact_ids) { return index.candidateRecallAtK(query, exact_ids); }, true);
        if (!ok) return 6;
    }
    if (wants("ivfpq")) {
        const auto run_ivfpq = [&](const auto& search) {
            return measure("MSE-IVF-PQ",
                [&]() {
                    return std::make_unique<IVFPQIndex>(repo, nlist, nprobe, pq_m, pq_ks,
                        ivf_train_samples, pq_train_samples, pq_train_iterations, false,
                        ivf_train_iterations, ivfpq_shortlist, candidateScanFraction);
                },
                [](auto& index) { return index.train(); }, search,
                [](auto& index, const auto& query, const auto& exact_ids) {
                    return index.candidateRecallAtK(query, exact_ids);
                }, true);
        };
        if (!(gpu_required ? run_ivfpq(search_gpu) : run_ivfpq(search_cpu))) return 7;
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1) {
        try {
            return runFileBenchmark(argc, argv);
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 2;
        }
    }

    // No-argument smoke benchmark only; do not use this toy workload for the
    // published 100k benchmark or for target-vs-achieved comparisons.
    constexpr std::size_t N = 2000;
    constexpr std::size_t D = 128;
    std::mt19937 rng(42);
    VectorRepository repo(D);
    for (std::uint32_t i = 1; i <= N; ++i) repo.add(i, makeVector(D, rng));

    FlatIndex flat(repo);
    HNSWIndex hnsw(repo, 16, 80, 64);
    IVFIndex ivf(repo, 32, 4, 512, 3);
    FlatPQIndex fpq(repo, 16, 16, 512, 3);
    IVFPQIndex ipq(repo, 32, 4, 16, 16, 512, 512, 3);
    hnsw.buildFromRepository();
    ivf.train();
    fpq.train();
    ipq.train();

    const auto q = makeVector(D, rng);
    auto timed = [&](const char* name, auto&& fn) {
        const auto t0 = Clock::now();
        const auto result = fn();
        const auto t1 = Clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::cout << name << ": " << ms << " ms, top=" << (result.empty() ? 0 : result.front().doc_id) << '\n';
        return result;
    };

    const auto exact = timed("Flat", [&] { return flat.search(q, 20); });
    const auto h = timed("HNSW", [&] { return hnsw.search(q, 20); });
    const auto v = timed("IVF-Flat", [&] { return ivf.search(q, 20); });
    const auto p = timed("FlatPQ", [&] { return fpq.search(q, 20); });
    const auto ip = timed("IVF-PQ", [&] { return ipq.search(q, 20); });

    auto recallAt20 = [&](const std::vector<SearchHit>& approx) {
        std::unordered_set<std::uint32_t> truth;
        for (const auto& hit : exact) truth.insert(hit.doc_id);
        std::size_t hits = 0;
        for (const auto& hit : approx) if (truth.find(hit.doc_id) != truth.end()) ++hits;
        return static_cast<double>(hits) / std::max<std::size_t>(1, exact.size());
    };
    std::cout << "Recall@20 HNSW=" << recallAt20(h)
              << " IVF=" << recallAt20(v)
              << " FlatPQ=" << recallAt20(p)
              << " IVF-PQ=" << recallAt20(ip) << '\n';
    return 0;
}
