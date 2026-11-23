// Calibration only. Use independent queries and confirm the chosen profile
// with ann_benchmark's independent-build trials on held-out queries.
#include "vector/hnsw_index.hpp"
#include "vector/ivf_index.hpp"
#include "vector/ivf_pq_index.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>

using namespace mse;
using Clock = std::chrono::steady_clock;
template<class T> static std::vector<T> read(const std::string& path, std::size_t count) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || static_cast<std::size_t>(file.tellg()) != count * sizeof(T))
        throw std::runtime_error("Wrong input size: " + path);
    std::vector<T> data(count);
    file.seekg(0);
    file.read(reinterpret_cast<char*>(data.data()), count * sizeof(T));
    if (!file) throw std::runtime_error("Read failed: " + path);
    return data;
}

int main(int argc, char** argv) try {
    if (argc != 8) {
        std::cerr << "Usage: cpu_tune BASE QUERY GT N D NQ CACHE_DIRECTORY\n";
        return 2;
    }
    const auto n = std::stoull(argv[4]), d = std::stoull(argv[5]), nq = std::stoull(argv[6]);
    if (!n || !d || !nq || d % 64 || n > 10000000 || d > 65536 || nq > 1000000)
        throw std::runtime_error("Invalid tuning dimensions");
    const auto base = read<float>(argv[1], n * d);
    const auto queries = read<float>(argv[2], nq * d);
    const auto gt = read<std::int32_t>(argv[3], nq * 10);
    for (auto value : queries) if (!std::isfinite(value)) throw std::runtime_error("Nonfinite query");
    for (auto id : gt) if (id < 0 || static_cast<std::size_t>(id) >= n) throw std::runtime_error("Bad GT ID");
    VectorRepository repo(d);
    for (std::size_t i = 0; i < n; ++i)
        if (!repo.add(i + 1, {base.begin() + i * d, base.begin() + (i + 1) * d}))
            throw std::runtime_error("Bad base vector");
    std::cout << std::unitbuf << std::fixed << std::setprecision(6);
    std::filesystem::create_directories(argv[7]);
    auto evaluate = [&](auto& index, const std::string& parameters) {
        for (std::size_t qi = 0; qi < std::min<std::size_t>(100, nq); ++qi)
            index.search({queries.begin() + qi * d, queries.begin() + (qi + 1) * d}, 10);
        std::vector<double> times;
        std::size_t hits = 0;
        for (std::size_t qi = 0; qi < nq; ++qi) {
            const std::vector<float> q(queries.begin() + qi * d, queries.begin() + (qi + 1) * d);
            const auto start = Clock::now();
            const auto found = index.search(q, 10);
            times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
            for (std::size_t j = 0; j < 10; ++j)
                if (std::any_of(found.begin(), found.end(), [&](auto hit) {
                    return hit.doc_id == static_cast<std::uint32_t>(gt[qi * 10 + j]) + 1;
                })) ++hits;
        }
        std::sort(times.begin(), times.end());
        auto percentile = [&](double p) {
            const double x = (times.size() - 1) * p;
            const auto lo = static_cast<std::size_t>(x), hi = static_cast<std::size_t>(std::ceil(x));
            return times[lo] + (times[hi] - times[lo]) * (x - lo);
        };
        std::cout << "TUNE," << index.name() << ',' << parameters
                  << ",recall10=" << double(hits) / (nq * 10)
                  << ",p50_ms=" << percentile(.50) << ",p95_ms=" << percentile(.95)
                  << ",p99_ms=" << percentile(.99) << '\n';
    };
    // A fresh cache directory belongs to exactly one dataset/build. Never
    // reuse it across corpora or graph-construction implementations.
    auto prepare = [&](auto& index, auto build, const std::string& file) {
        const auto path = std::string(argv[7]) + '/' + file;
        std::cout << "BUILD," << index.name() << '\n';
        if (std::filesystem::exists(path)) {
            if (!index.load(path)) throw std::runtime_error("Cache load failed");
        } else {
            if (!build() || !index.save(path)) throw std::runtime_error("Build/save failed");
        }
    };
    HNSWIndex hnsw(repo, 16, 100, 128);
    prepare(hnsw, [&] { return hnsw.buildFromRepository(); }, "hnsw.idx");
    for (std::size_t ef : {64, 128, 256, 512, 1024}) {
        hnsw.setEfSearch(ef);
        evaluate(hnsw, "ef_search=" + std::to_string(ef));
    }
    IVFIndex ivf(repo, 256, 64, 16384, 20);
    prepare(ivf, [&] { return ivf.train(); }, "ivfflat.idx");
    for (float fraction : {.05f, .10f, .25f, .50f, .85f}) {
        ivf.setSearchParameters(8, fraction);
        evaluate(ivf, "nprobe=8,scan_fraction=" + std::to_string(fraction));
    }
    IVFPQIndex pq(repo, 256, 64, 64, 256, 16384, 16384, 20, false, 20, 8192);
    prepare(pq, [&] { return pq.train(); }, "ivfpq.idx");
    for (float fraction : {.05f, .10f, .25f, .50f, .85f}) {
        pq.setCpuSearchParameters(8, fraction, 8192);
        evaluate(pq, "nprobe=8,scan_fraction=" + std::to_string(fraction) + ",shortlist=8192");
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 2;
}
