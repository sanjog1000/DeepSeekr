#include "vector/ann_manager.hpp"
#include "vector/flat_index.hpp"
#include "vector/flat_pq_index.hpp"
#include "vector/hnsw_index.hpp"
#include "vector/ivf_pq_index.hpp"
#include "vector/half.hpp"
#include "common/cpu_pq_scan.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <thread>

using namespace mse;

template<class Actual, class Expected, class Tolerance>
static bool finiteClose(Actual actual, Expected expected, Tolerance tolerance) {
    return std::isfinite(actual) && std::isfinite(expected) && std::isfinite(tolerance) &&
           std::fabs(actual - expected) <= tolerance;
}

static bool same(const std::vector<SearchHit>& a, const std::vector<SearchHit>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i].doc_id != b[i].doc_id || !finiteClose(a[i].score, b[i].score, 1e-7f)) return false;
    return true;
}

int main() {
    for (const float invalid : {std::numeric_limits<float>::quiet_NaN(),
                                std::numeric_limits<float>::infinity(),
                                -std::numeric_limits<float>::infinity()}) {
        if (same({{1, invalid}}, {{1, invalid}}) || same({{1, 1}}, {{1, invalid}}) ||
            finiteClose(invalid, 1.0, 2e-6) || finiteClose(1.0f, invalid, 2e-6)) return 24;
    }
    if (!finiteClose(0.0f, 1e-7f, 1e-7f) ||
        finiteClose(0.0f, std::nextafter(1e-7f, 1.0f), 1e-7f)) return 25;
    VectorRepository representable(1);
    if (representable.add(1, {1e10f}) || representable.add(1, {1e-20f}) ||
        representable.size() != 0 || !representable.add(1, {1.0f})) return 16;
    std::mt19937 rng(71);
    std::uniform_real_distribution<float> dist(-1, 1);
    for (std::size_t m : {1U, 7U, 8U, 9U, 16U, 64U}) {
        std::vector<float> table(m * 256);
        std::vector<std::uint8_t> code(m);
        for (auto& value : table) value = dist(rng);
        for (auto& value : code) value = static_cast<std::uint8_t>(rng());
        double reference = .37, magnitude = .37;
        for (std::size_t sub = 0; sub < m; ++sub) {
            const auto value = table[sub * 256 + code[sub]];
            reference += value;
            magnitude += std::fabs(value);
        }
        float actual = 0;
        if (!cpuPQDot(code.data(), table.data(), m, 256, .37f, actual) ||
            !finiteClose(actual, reference, 2e-6 * magnitude)) return 22;
    }
    const std::uint8_t badCode = 16;
    float invalidDot = 0, table16[16]{};
    if (cpuPQDot(&badCode, table16, 1, 16, 0, invalidDot)) return 23;
    // Exercise SIMD lanes and scalar tails with cancellation and extreme but
    // finite query magnitudes, compared to the independent scalar API.
    for (std::size_t d : {1U, 7U, 8U, 9U, 31U, 128U, 129U, 4096U}) {
        VectorRepository repo(d);
        std::vector<float> v(d), q(d);
        for (auto& x : v) x = dist(rng);
        if (!repo.add(1000000007U, v)) return 1;
        for (float scale : {1e-30f, 1.0f, 1e30f}) {
            for (auto& x : q) x = dist(rng) * scale;
            const auto scorer = repo.prepareCosineQuery(q);
            float actual = 0;
            if (!scorer.scoreLiveAtRow(0, actual) ||
                !finiteClose(actual, repo.cosine(1000000007U, q), 1e-7f)) return 2;
            bool live = false;
            if (scorer.scoreIncludingDeletedAtRow(0, &live) != actual || !live) return 3;
        }
    }

    VectorRepository repo(33);
    for (std::uint32_t i = 0; i < 13000; ++i) {
        std::vector<float> v(33);
        for (auto& x : v) x = dist(rng);
        if (!repo.add(101 + i * 7, v)) return 4;
    }
    repo.remove(801);
    FlatIndex flat(repo, false);
    std::vector<std::vector<float>> queries(4, std::vector<float>(33));
    std::vector<std::vector<SearchHit>> expected(4);
    for (std::size_t qi = 0; qi < queries.size(); ++qi) {
        for (auto& x : queries[qi]) x = dist(rng);
        std::vector<SearchHit> all;
        for (std::size_t row = 0; row < repo.size(); ++row) {
            const auto id = repo.docIdAt(row);
            if (repo.contains(id)) all.push_back({id, repo.cosine(id, queries[qi])});
        }
        std::sort(all.begin(), all.end(), [](auto a, auto b) {
            return a.score != b.score ? a.score > b.score : a.doc_id < b.doc_id;
        });
        all.resize(10);
        expected[qi] = std::move(all);
    }
    // Alternate pooled and serial paths from concurrent callers. The pool must
    // finish its callbacks before any query's captured scratch goes out of scope.
    std::atomic<bool> ok{true};
    std::vector<std::thread> callers;
    for (std::size_t t = 0; t < 4; ++t) callers.emplace_back([&, t] {
        for (int repeat = 0; repeat < 20; ++repeat)
            if (!same(flat.search(queries[t], 10), expected[t])) ok = false;
    });
    for (auto& thread : callers) thread.join();
    if (!ok) return 5;
    for (int repeat = 0; repeat < 20; ++repeat)
        if (!same(flat.search(queries[0], 10), expected[0])) return 6;
    auto invalidQuery = queries[0];
    invalidQuery[0] = std::numeric_limits<float>::quiet_NaN();
    if (!flat.search(invalidQuery, 10).empty() || !flat.search({1.0f}, 10).empty()) return 14;

    // More selected candidates than top_k*256: exercise real PQ shortlist
    // truncation rather than the exact-rerank fast path used by tiny fixtures.
    IVFPQIndex compressed(repo, 32, 4, 3, 16, 512, 512, 4, false, 4, 10, .5f);
    if (!compressed.train()) return 17;
    const auto compressedHits = compressed.search(queries[0], 10);
    if (compressedHits.size() != 10) return 18;
    for (std::size_t i = 0; i < compressedHits.size(); ++i) {
        if (!finiteClose(compressedHits[i].score, repo.cosine(compressedHits[i].doc_id, queries[0]), 1e-7f))
            return 19;
        for (std::size_t j = 0; j < i; ++j)
            if (compressedHits[i].doc_id == compressedHits[j].doc_id) return 20;
    }
    const auto compressedPath = (std::filesystem::current_path() / "regression_ivfpq.idx").string();
    if (!compressed.save(compressedPath) || !compressed.load(compressedPath) ||
        !same(compressedHits, compressed.search(queries[0], 10))) return 21;
    std::filesystem::remove(compressedPath);
    std::filesystem::remove(compressedPath + ".codebook");

    // The profile must widen the actual shortlist within the loaded index
    // and round-trip the existing model and repository bytes.
    const auto profileDir = std::filesystem::current_path() / "ivfpq-profile";
    std::filesystem::create_directories(profileDir);
    if (!repo.save((profileDir / "vectors.fp16").string()) ||
        !compressed.save((profileDir / "ivf_pq.idx").string())) return 26;

    SearchConfig profile;
    profile.use_gpu = profile.use_hnsw = profile.use_ivf_flat = profile.use_flat_pq = false;
    profile.ivf_nlist = 32;
    profile.ivf_nprobe = 4;
    profile.pq_m = 3;
    profile.pq_ks = 16;
    profile.ivf_candidate_scan_fraction = .5f;
    profile.explicit_candidate_budgets = true;
    profile.ann_candidate_top_k = 10;
    profile.exact_rerank_budget = 192;
    ANNManager standard(profile);
    profile.ivf_pq_profile = IVFPQProfile::high_recall;
    ANNManager highRecall(profile);
    if (!standard.load(profileDir.string()) || !highRecall.load(profileDir.string()) ||
        !highRecall.save((profileDir / "opt-in").string())) return 27;
    const auto bytes = [](const std::filesystem::path& file) {
        std::ifstream input(file, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(input), {});
    };
    for (const auto* file : {"vectors.fp16", "ivf_pq.idx", "ivf_pq.idx.codebook"}) {
        const auto original = bytes(profileDir / file);
        if (original.empty() || original != bytes(profileDir / "opt-in" / file)) return 28;
    }
    bool changed = false;
    for (const auto& query : queries) {
        if (!compressed.setExactRerankBudget(192)) return 29;
        const auto low = standard.search(query, 10);
        if (low.size() != 10 || !same(low, compressed.search(query, 10))) return 30;
        if (!compressed.setExactRerankBudget(high_recall_ivf_pq_rerank_floor)) return 31;
        const auto high = highRecall.search(query, 10);
        if (high.size() != 10 || !same(high, compressed.search(query, 10))) return 32;
        for (const auto& hit : high)
            if (!repo.contains(hit.doc_id) || !finiteClose(hit.score, repo.cosine(hit.doc_id, query), 1e-7f)) return 33;
        changed = changed || !same(low, high);
    }
    if (!changed || !highRecall.search(invalidQuery, 10).empty()) return 34;

    VectorRepository small(16);
    for (std::uint32_t i = 0; i < 96; ++i) {
        std::vector<float> v(16);
        for (auto& x : v) x = dist(rng);
        if (!small.add(11 + 1000000 * i, v)) return 7;
    }
    std::vector<float> q;
    small.copyVector(11, q);
    FlatPQIndex pq(small, 4, 16, 256, 3);
    if (!pq.train() || pq.add(11, q)) return 8;
    const auto pqHits = pq.search(q, 10);
    const auto pqPath = (std::filesystem::current_path() / "regression_flatpq.idx").string();
    if (!pq.save(pqPath) || !pq.load(pqPath) || pq.add(11, q) ||
        !same(pqHits, pq.search(q, 10))) return 9;
    std::filesystem::remove(pqPath);
    std::filesystem::remove(pqPath + ".codebook");
    FlatPQIndex invalid(small, 0, 16);
    if (invalid.train()) return 10;

    HNSWIndex hnsw(small, 8, 32, 128);
    if (!hnsw.buildFromRepository()) return 11;
    auto invalidGraphQuery = q;
    invalidGraphQuery[0] = std::numeric_limits<float>::infinity();
    if (!hnsw.search(invalidGraphQuery, 10).empty()) return 15;
    const auto graphPath = (std::filesystem::current_path() / "regression_hnsw.idx").string();
    const auto before = hnsw.search(q, 10);
    if (!hnsw.save(graphPath) || !hnsw.load(graphPath) || !hnsw.load(graphPath) ||
        !same(before, hnsw.search(q, 10))) return 12;
    std::filesystem::remove(graphPath);
    small.remove(before.front().doc_id);
    for (auto hit : hnsw.search(q, 10)) if (!small.contains(hit.doc_id)) return 13;
    std::cout << "CPU SIMD, concurrent Flat pool, sparse-ID HNSW reload, FlatPQ uniqueness: passed\n";
}
