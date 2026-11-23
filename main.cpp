#include "search_engine.hpp"
#include "text/text_processor.hpp"
#include "crawler/crawler.hpp"
#include "embedding/embedding_client.hpp"
#include "embedding/embedding_pipeline.hpp"
#include "ranking/page_rank.hpp"
#include "gpu/application_execution.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>

using namespace mse;

namespace {

void printResults(const std::vector<SearchResult>& results) {
    if (results.empty()) {
        std::cout << "No results.\n";
        return;
    }
    std::cout << "\nTop results:\n";
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        std::cout << (i + 1) << ". " << r.document.url
                  << "  score=" << r.score
                  << "  semantic=" << r.semantic_score
                  << "  pagerank=" << r.page_rank << '\n';
    }
}

} // namespace

int main(int argc, char** argv) {
    SearchConfig search_config;
    search_config.ivf_nlist = 4096;
    search_config.ivf_nprobe = 16;
    search_config.pq_m = 64;
    search_config.pq_ks = 256;
    search_config.use_hnsw = true;
    // The default ANN route uses HNSW and IVF-PQ. Flat remains available
    // as an explicit semantic route. IVF-Flat and FlatPQ stay in the benchmarks.
    search_config.use_ivf_flat = false;
    search_config.use_flat_pq = false;
    search_config.use_ivf_pq = true;
    search_config.use_gpu = false;
    ExecutionPolicy gpu_policy;
    try {
        gpu_policy = configuredExecutionPolicy(ExecutionPolicy::gpu_preferred);
        search_config.use_flat_semantic = configuredFlatSemanticRoute();
        search_config.ivf_pq_profile = configuredIVFPQProfile();
    } catch (const std::invalid_argument& error) {
        std::cerr << error.what() << '\n';
        return 2;
    }

    CrawlerConfig crawler_config;
    crawler_config.worker_threads = 32;
    crawler_config.max_pages = 1000000;

    const std::string state_dir = argc > 1 ? argv[1] : "state";
    const std::string embedding_endpoint = argc > 2 ? argv[2] : "http://127.0.0.1:8000/embed";
    std::filesystem::create_directories(state_dir);

    std::cout << "=============================================\n";
    std::cout << "   MODERN C++17 CUDA SEARCH ENGINE v2.0\n";
    std::cout << "=============================================\n";

    TextProcessor processor;
    SearchEngine engine(search_config);
    PageRankGraph graph;
    WebCrawler crawler(crawler_config);
    EmbeddingPipeline embedding_pipeline;

    const auto save_state = [&]() {
        if (!engine.saveState(state_dir + "/engine")) {
            std::cerr << "Engine snapshot was not published. Generations are immutable; choose a new state directory. Existing sidecars were preserved.\n";
            return false;
        }
        const bool ok = graph.save(state_dir + "/pagerank.bin") && crawler.saveState(state_dir + "/crawler.bin");
        if (!ok) std::cerr << "Snapshot sidecar save failed; use a new directory for recovery.\n";
        return ok;
    };

    const bool engine_loaded = engine.loadState(state_dir + "/engine");
    const bool graph_loaded = graph.load(state_dir + "/pagerank.bin");
    const bool crawler_loaded = crawler.loadState(state_dir + "/crawler.bin");
    if (!crawler_loaded) crawler.setNextDocumentId(engine.maxDocumentId() + 1);

    std::cout << "Execution policy: " << name(gpu_policy) << '\n';
    std::cout << "Documents: " << engine.documentCount() << ", semantic vectors: " << engine.semanticDocumentCount() << '\n';

    // Send embedding jobs to the configured HTTP service.
    // Lexical retrieval can still serve queries when embeddings are unavailable.
    embedding_pipeline.start(engine, embedding_endpoint, 8);
    // Reuse one HTTP client for interactive queries instead of constructing a
    // fresh libcurl handle wrapper on every query.
    EmbeddingHttpClient query_embedder(embedding_endpoint, 10);

    if ((!engine_loaded || !graph_loaded) && std::filesystem::exists(state_dir + "/engine")) {
        std::cerr << "Existing snapshot is incomplete or incompatible; restore a trusted generation or select a new state directory.\n";
        embedding_pipeline.stop();
        return 1;
    }
    if (!engine_loaded || !graph_loaded) {
        std::cout << "No complete state snapshot. Starting crawler...\n";
        crawler.setMaxPages(std::min<std::size_t>(crawler_config.max_pages, 1000000));
        crawler.crawl("https://en.wikipedia.org/wiki/Search_engine",
                      "en.wikipedia.org", engine, processor, graph, &embedding_pipeline);

        // Drain embedding jobs before training the static compressed snapshot.
        while (embedding_pipeline.pending() != 0) {
            std::cout << "Embedding queue: " << embedding_pipeline.pending() << '\r' << std::flush;
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
        std::cout << '\n';
        embedding_pipeline.stop();

        std::cout << "Training HNSW / IVF / FlatPQ / IVF-PQ indexes...\n";
        if (!engine.trainIndexes()) {
            std::cerr << "Warning: one or more semantic indexes could not be trained.\n";
        }

        graph.calculate(30, 0.85);
        save_state();

        // Restart the live embedding worker for documents added after startup.
        embedding_pipeline.start(engine, embedding_endpoint, 8);
    }

    unsigned long request_id = 0;
    while (true) {
        std::cout << "\nSearch > ";
        std::string query;
        if (!std::getline(std::cin, query)) break;
        if (query == "exit" || query == "quit") break;
        if (query == ":save") {
            graph.calculate(10, 0.85);
            const bool ok = save_state();
            std::cout << (ok ? "State saved.\n" : "State save failed.\n");
            continue;
        }
        if (query.rfind(":crawl ", 0) == 0) {
            std::size_t pages = 0;
            try { pages = static_cast<std::size_t>(std::stoull(query.substr(7))); } catch (...) { pages = 0; }
            if (pages == 0) {
                std::cout << "Use :crawl <pages>.\n";
                continue;
            }
            crawler.setMaxPages(pages);
            crawler.crawl("https://en.wikipedia.org/wiki/Search_engine",
                          "en.wikipedia.org", engine, processor, graph, &embedding_pipeline);
            continue;
        }
        if (query.empty()) continue;
        ++request_id;

        const std::string normalized = processor.normalize(query);
        const auto tokens = processor.tokenize(normalized);

        std::vector<float> query_embedding;
        const auto embedding_status = query_embedder.queryStatus(query, query_embedding);
        if (embedding_status == EmbeddingStatus::invalid_vector) {
            std::cerr << "[semantic] invalid_semantic_query\n";
            continue;
        }
        if (embedding_status == EmbeddingStatus::unavailable) {
            if (gpu_policy == ExecutionPolicy::gpu_required) {
                std::cerr << "[semantic] embedding_unavailable\n";
                continue;
            }
            std::cout << "[semantic] embedding service unavailable; using lexical retrieval.\n";
        }

        const auto begin = std::chrono::steady_clock::now();
        SearchExecution execution(gpu_policy);
        const auto results = engine.search(tokens, query_embedding, graph, 20, nullptr, &execution);
        const auto end = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(end - begin).count();
        logGpuIssue(std::cerr, execution, std::to_string(request_id));
        if (execution.rejected()) {
            std::cerr << "[semantic] " << name(execution.reason) << '\n';
            continue;
        }
        std::cout << "Semantic execution: ";
        writeExecution(std::cout, execution, results.empty());
        std::cout << '\n';
        printResults(results);
        std::cout << "Search time (C++ retrieval/fusion only): " << ms << " ms\n";
    }

    embedding_pipeline.stop();
    graph.calculate(10, 0.85);
    save_state();
    return 0;
}
