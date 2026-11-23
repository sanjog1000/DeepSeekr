#include "vector/ann_manager.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace fs = std::filesystem;
using namespace mse;

// Only this single-threaded test executable replaces operator new. Arm the
// counter around add alone, and leave it disarmed while checking the result.
static long fail_after = -1;
void* operator new(std::size_t size) {
    if (fail_after == 0) {
        fail_after = -1;
        throw std::bad_alloc();
    }
    if (fail_after > 0) --fail_after;
    if (void* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

static void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

using Bytes = std::map<std::string, std::string>;
static Bytes snapshot(const ANNManager& manager, const fs::path& dir) {
    require(manager.save(dir.string()), "cannot save fixture");
    Bytes result;
    for (const auto& f : fs::directory_iterator(dir)) {
        std::ifstream in(f.path(), std::ios::binary);
        require(bool(in), "cannot read component");
        result.emplace(f.path().filename().string(), std::string(std::istreambuf_iterator<char>(in), {}));
    }
    return result;
}

static void compare(const std::vector<SearchHit>& left, const std::vector<SearchHit>& right) {
    require(left.size() == right.size(), "result count");
    for (std::size_t i = 0; i < left.size(); ++i)
        require(left[i].doc_id == right[i].doc_id && left[i].score == right[i].score, "ordered hits");
}

int main() try {
    VectorRepository shaped(3);
    require(!shaped.setDimensions(0) && shaped.dimensions() == 3,
            "rejected shape preserves empty repository width");
    for (auto invalid : {0.f, std::numeric_limits<float>::quiet_NaN(), 1e10f, 1e-20f}) {
        VectorRepository repository;
        require(!repository.add(13, {invalid, invalid}) && !repository.dimensions() &&
                !repository.size() && repository.add(13, {1}), "first-row retry");
    }
    const std::vector<float> first{1, 0};
    for (long n = 0; n < 32; ++n) {
        VectorRepository repository;
        fail_after = n;
        try {
            bool ok = repository.add(13, first);
            fail_after = -1;
            require(ok, "first-row allocation control");
            break;
        } catch (const std::bad_alloc&) {
            fail_after = -1;
            require(!repository.dimensions() && !repository.containsStored(13) &&
                    repository.rawDocIds().empty() && repository.rawHalfData().empty() &&
                    repository.rawDeleted().empty() && repository.add(13, {1}), "first-row allocation rollback");
            require(n != 31, "first-row sweep did not terminate");
        }
    }
    SearchConfig cfg;
    cfg.use_gpu = false;
    cfg.hnsw_m = cfg.pq_m = cfg.ivf_nlist = 2;
    cfg.pq_ks = 4;
    const std::vector<float> v{1.f, .25f, -.75f, .5f};
    const auto dir = fs::current_path() / "atomic-insert-fixture";
    ANNManager seed(cfg);
    for (unsigned i = 1; i <= 24; ++i)
        require(seed.add(3*i, {std::sin(float(i)), std::cos(float(i)), float(i%7), .5f}), "seed add");
    require(seed.trainCompressedIndexes() && seed.remove(6) && seed.save((dir/"seed").string()), "seed model");
    ANNManager control(cfg);
    require(control.load((dir/"seed").string()), "control load");
    const auto before = snapshot(control, dir/"reference");
    const auto hits = control.search(v, 16);
    require(control.add(500, v), "reference add");
    const auto accepted = snapshot(control, dir/"accepted");
    const auto accepted_hits = control.search(v, 16);
    for (long n = 0; ; ++n) {
        require(n < 4096, "allocation sweep did not terminate");
        ANNManager trial(cfg);
        require(trial.load((dir/"seed").string()), "trial load");
        bool allocation_failed = false;
        fail_after = n;
        try {
            const bool ok = trial.add(500, v);
            fail_after = -1;
            require(ok, "unexpected index rejection");
        } catch (const std::bad_alloc&) {
            fail_after = -1;
            allocation_failed = true;
        }
        if (allocation_failed) {
            require(!trial.repository().containsStored(500) && trial.repository().size() == 24 &&
                    !trial.repository().contains(6) && trial.repository().containsStored(6), "row rollback");
            require(snapshot(trial, dir/"failed") == before, "serialized state changed on failure");
            compare(trial.search(v, 16), hits);
            ANNManager restored(cfg);
            require(restored.load((dir/"failed").string()), "post-failure reload");
            compare(restored.search(v, 16), hits);
            require(trial.add(500, v), "same-ID retry");
        }
        require(snapshot(trial, dir/"trial") == accepted, "retry changed model or graph RNG");
        compare(trial.search(v, 16), accepted_hits);
        if (!allocation_failed) {
            std::cout << "all-index allocation failures checked: " << n << '\n';
            break;
        }
    }

    // The replacement indexes must all allocate before the existing rows,
    // tombstones and trained model can be discarded.
    ANNManager reset(cfg);
    require(reset.load((dir/"seed").string()), "reset fixture");
    auto* const repository = &reset.repository();
    long reset_failures = 0;
    for (;; ++reset_failures) {
        require(reset_failures < 32, "reset allocation sweep did not terminate");
        fail_after = reset_failures;
        try {
            reset.clear();
            fail_after = -1;
        } catch (const std::bad_alloc&) {
            fail_after = -1;
            require(&reset.repository() == repository &&
                    snapshot(reset, dir/"reset-failed") == before, "failed clear changed state");
            compare(reset.search(v, 16), hits);
            continue;
        }
        break;
    }
    require(reset_failures > 0 && &reset.repository() == repository && !reset.isTrained() &&
            !repository->dimensions() && !repository->size() && reset.add(6, v),
            "successful clear did not reset the model or row store");
    std::cout << "index replacement allocation failures checked: " << reset_failures << '\n';

    // Start with a full first hash table under this STL. HNS2 writes its
    // iteration order, so comparing only the graph's search results misses
    // a failed insertion that rehashes before a later allocation throws.
    SearchConfig graph_cfg = cfg;
    graph_cfg.use_ivf_flat = graph_cfg.use_flat_pq = graph_cfg.use_ivf_pq = false;
    std::unordered_map<std::uint32_t, int> shape;
    shape.emplace(1, 0);
    const auto full = static_cast<std::uint32_t>(shape.bucket_count());
    const auto seed_graph = [&](ANNManager& graph) {
        for (std::uint32_t i = 1; i <= full; ++i) require(graph.add(i, v), "graph growth seed");
    };
    ANNManager graph_control(graph_cfg);
    seed_graph(graph_control);
    const auto old_graph = snapshot(graph_control, dir/"graph-control");
    require(graph_control.add(full+1, v), "graph growth control");
    const auto new_graph = snapshot(graph_control, dir/"graph-control");
    for (long n = 0; ; ++n) {
        require(n < 4096, "graph growth sweep did not terminate");
        ANNManager graph(graph_cfg);
        seed_graph(graph);
        fail_after = n;
        try {
            const bool ok = graph.add(full+1, v);
            fail_after = -1;
            require(ok, "graph growth rejected");
        } catch (const std::bad_alloc&) {
            fail_after = -1;
            require(!graph.repository().containsStored(full+1) &&
                    snapshot(graph, dir/"graph-growth") == old_graph, "rehash changed serialized state");
            require(graph.add(full+1, v) && snapshot(graph, dir/"graph-growth") == new_graph,
                    "rehash retry changed graph");
            continue;
        }
        require(snapshot(graph, dir/"graph-growth") == new_graph, "graph growth changed model");
        std::cout << "graph growth at " << full << " rows: " << n << " allocation failures checked\n";
        break;
    }

    // The public standalone repository can be replaced independently of its
    // manager. Leave a duplicate graph ID to force a real false return.
    ANNManager stale(cfg);
    require(stale.add(7, v), "duplicate fixture");
    stale.repository().clear();
    require(!stale.add(7, v) && !stale.repository().containsStored(7) &&
            !stale.repository().size() && !stale.repository().dimensions(), "index false rollback");
    require(stale.add(8, {1}), "fresh width after rejected index update");
    // Keep the trained indexes but replace their public row store. HNSW can
    // accept a new ID; the trained IVF index rejects the changed row width.
    ANNManager wrong_width(cfg);
    require(wrong_width.load((dir/"seed").string()), "width fixture");
    wrong_width.repository().clear();
    const auto prior = snapshot(wrong_width, dir/"width-before");
    require(!wrong_width.add(777, {1}) && !wrong_width.repository().containsStored(777) &&
            !wrong_width.repository().dimensions(), "late index rejection");
    require(snapshot(wrong_width, dir/"width-after") == prior, "late rejection changed an earlier index");
    std::cout << "first row, tombstones, index rejection, retry and round trip passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
