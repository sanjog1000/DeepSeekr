#include "search_engine.hpp"
#include "common/snapshot_publication.hpp"
#include "common/snapshot_integrity.hpp"
#include <atomic>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <type_traits>

using namespace mse;
template<class T, class = void> struct exposesAnn : std::false_type {};
template<class T> struct exposesAnn<T, std::void_t<decltype(std::declval<T&>().ann())>> : std::true_type {};
template<class T, class = void> struct exposesBM25 : std::false_type {};
template<class T> struct exposesBM25<T, std::void_t<decltype(std::declval<T&>().bm25())>> : std::true_type {};
static_assert(!exposesAnn<SearchEngine>::value && !exposesBM25<SearchEngine>::value);

int main() try {
    SearchConfig cfg;
    cfg.use_gpu = cfg.use_hnsw = cfg.use_ivf_flat = cfg.use_flat_pq = cfg.use_ivf_pq = false;
    cfg.use_flat_semantic = true;
    const auto root = std::filesystem::current_path() / "reload-readers" / snapshot::generation();
    // The test owns its scratch directories. Use fresh immutable generations.
    const auto name = [&](unsigned id) { return (root / std::to_string(id)).string(); };
    for (unsigned id : {11u, 17u}) {
        SearchEngine seed(cfg);
        if (seed.initializeEmptyEmbeddingStore(0) || !seed.initializeEmptyEmbeddingStore(2) ||
            !seed.addDocument(id, std::to_string(id), {"alpha"}) || !seed.addEmbedding(id, {1,0}) ||
            seed.initializeEmptyEmbeddingStore(1) || !seed.saveState(name(id))) return 1;
    }
    SearchEngine engine(cfg);
    if (!engine.loadState(name(11))) return 2;
    std::atomic<bool> stop{false}, ok{true};
    std::atomic<unsigned> seen{0};
    const PageRankGraph graph;
    const bool available = engine.cudaAvailable();
    std::vector<std::thread> readers;
    for (int t=0; t<4; ++t) readers.emplace_back([&] {
        while (!stop.load()) {
            SearchExecution execution(ExecutionPolicy::cpu_only);
            const auto pair = engine.compareSemanticSearch({1,0}, 1, execution);
            const auto hits = engine.search({"alpha"}, {1,0}, graph, 1);
            if (pair.exact.size()!=1 || pair.approximate.size()!=1 ||
                pair.exact[0].doc_id!=pair.approximate[0].doc_id ||
                pair.exact[0].score!=pair.approximate[0].score ||
                hits.size()!=1 || hits[0].document.url!=std::to_string(hits[0].document.id) ||
                engine.embeddingDimensions()!=2 || engine.cudaAvailable()!=available) ok=false;
            ++seen;
            std::this_thread::yield();
        }
    });
    while (seen.load()<4) std::this_thread::yield();
    for (unsigned n=0; n<40; ++n) {
        const auto id = n%2 ? 11u : 17u;
        if (!engine.loadState(name(id)) || engine.loadState(name(999)) || engine.maxDocumentId()!=id) ok=false;
    }
    stop=true;
    for (auto& thread: readers) thread.join();
    std::cout << "40 reloads, 40 rejected loads, reader iterations " << seen.load() << '\n';
    return ok ? 0 : 3;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 4;
}
