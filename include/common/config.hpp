#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace mse {

enum class IVFPQProfile { standard, high_recall };

inline constexpr std::size_t high_recall_ivf_pq_rerank_floor = 1536;

struct SearchConfig {
    // Apply the explicit candidate limits only for callers that opt in.
    bool explicit_candidate_budgets = false;
    std::size_t ann_candidate_top_k = 256;
    std::size_t fusion_top_k = 512;
    std::size_t exact_rerank_budget = 1024;
    float fixed_lexical_weight = -1.0f;
    std::size_t lexical_top_k = 256;
    std::size_t semantic_top_k = 256;
    std::size_t final_top_k = 20;
    std::size_t hnsw_ef_search = 128;
    std::size_t hnsw_m = 24;
    std::size_t hnsw_ef_construction = 160;
    std::size_t ivf_nlist = 4096;
    std::size_t ivf_nprobe = 64;
    float ivf_candidate_scan_fraction = 0.85f;
    std::size_t pq_m = 64;
    std::size_t pq_ks = 256;
    std::size_t pq_train_samples = 16384;
    std::size_t pq_kmeans_iterations = 20;
    // Legacy shared value retained for source compatibility.
    std::size_t pq_rerank_candidates = 8192;
    // FlatPQ's all-corpus scan needs a smaller shortlist; IVF-PQ probes a
    // restricted candidate set and benefits from a larger exact-rerank pool.
    std::size_t flat_pq_rerank_candidates = 512;
    std::size_t ivf_pq_rerank_candidates = 8192;
    std::size_t ivf_train_samples = 16384;
    std::size_t ivf_kmeans_iterations = 20;
    float page_rank_weight = 0.08f;
    int rrf_k = 60;
    bool use_hnsw = true;
    bool use_ivf_flat = true;
    bool use_flat_pq = true;
    bool use_ivf_pq = true;
    bool use_gpu = true;
    bool use_rerank = true;
    std::size_t rerank_top_k = 64;
    bool use_flat_semantic = false;
    IVFPQProfile ivf_pq_profile = IVFPQProfile::standard;
};

struct EmbeddingConfig {
    std::string model_name = "Qwen/Qwen3-Embedding-8B";
    std::size_t dimensions = 4096;
    bool normalized = true;
    std::string mode = "external";
};

struct CrawlerConfig {
    // Explicit opt-in for trusted local fixtures/intranet crawling. Default denies private peers.
    bool allow_private_addresses = false;
    int worker_threads = 32;
    std::size_t max_pages = 1000000;
    std::size_t max_frontier = 2000000;
    long connect_timeout_seconds = 5;
    long request_timeout_seconds = 15;
    long low_speed_limit = 512;
    long low_speed_time_seconds = 10;
    std::size_t max_html_bytes = 8 * 1024 * 1024;
    std::string user_agent = "MSEngine/2.0 (+https://example.org/bot)";
};

} // namespace mse
