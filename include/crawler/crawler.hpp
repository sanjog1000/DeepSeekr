#pragma once

#include "common/config.hpp"
#include "crawler/http_client.hpp"
#include "crawler/robots.hpp"
#include "crawler/html_parser.hpp"
#include "search_engine.hpp"
#include "text/text_processor.hpp"
#include "ranking/page_rank.hpp"
#include "embedding/embedding_pipeline.hpp"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <algorithm>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mse {

class WebCrawler {
public:
    explicit WebCrawler(const CrawlerConfig& config = CrawlerConfig());
    ~WebCrawler();

    void crawl(const std::string& seed_url,
               const std::string& allowed_host,
               SearchEngine& engine,
               TextProcessor& processor,
               PageRankGraph& graph,
               EmbeddingPipeline* embedding_pipeline = nullptr);

    bool saveState(const std::string& path) const;
    bool loadState(const std::string& path);

    void setMaxPages(std::size_t pages) noexcept { config_.max_pages = pages; }
    void setNextDocumentId(std::uint32_t next_id) noexcept { next_id_ = std::max<std::uint32_t>(1, next_id); }

    std::size_t pagesCrawled() const noexcept;
    std::size_t pendingUrls() const noexcept;

private:
    CrawlerConfig config_;
    HttpClient http_;

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<std::string> frontier_;
    std::unordered_set<std::string> queued_or_seen_;
    std::unordered_set<std::string> completed_;
    std::unordered_map<std::string, std::uint32_t> url_to_id_;
    std::uint32_t next_id_ = 1;

    std::size_t pages_crawled_ = 0;
    std::size_t fetches_started_ = 0;
    std::size_t active_fetches_ = 0;
    bool stop_ = false;
    bool running_ = false;
    bool finished_ = false;
    std::string allowed_host_;
    RobotsRules robots_;

    std::uint32_t getOrCreateIdLocked(const std::string& url);
    bool allowedUrl(const std::string& url) const;
    void worker(SearchEngine& engine,
                TextProcessor& processor,
                PageRankGraph& graph,
                EmbeddingPipeline* embedding_pipeline);
};

} // namespace mse
