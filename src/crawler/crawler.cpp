#include "crawler/crawler.hpp"
#include "common/binary_io.hpp"

#include <curl/curl.h>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace mse {
namespace {

std::string hostOnly(const std::string& url) {
    const std::size_t scheme = url.find("://");
    if (scheme == std::string::npos) return "";
    std::size_t start = scheme + 3;
    const std::size_t slash = url.find('/', start);
    const std::size_t q = url.find('?', start);
    std::size_t end = std::min(slash == std::string::npos ? url.size() : slash,
                               q == std::string::npos ? url.size() : q);
    std::string hostport = url.substr(start, end - start);
    const std::size_t at = hostport.rfind('@');
    if (at != std::string::npos) hostport.erase(0, at + 1);
    if (!hostport.empty() && hostport.front() == '[') return hostport;
    const std::size_t colon = hostport.find(':');
    if (colon != std::string::npos) hostport.erase(colon);
    for (char& c : hostport) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return hostport;
}


} // namespace

WebCrawler::WebCrawler(const CrawlerConfig& config)
    : config_(config), http_(config_) {
    curl_global_init(CURL_GLOBAL_DEFAULT);
}

WebCrawler::~WebCrawler() {
    curl_global_cleanup();
}

std::uint32_t WebCrawler::getOrCreateIdLocked(const std::string& url) {
    auto it = url_to_id_.find(url);
    if (it != url_to_id_.end()) return it->second;
    const std::uint32_t id = next_id_++;
    url_to_id_.emplace(url, id);
    return id;
}

bool WebCrawler::allowedUrl(const std::string& url) const {
    if (hostOnly(url) != allowed_host_) return false;
    return robots_.allows(url);
}

void WebCrawler::worker(SearchEngine& engine,
                        TextProcessor& processor,
                        PageRankGraph& graph,
                        EmbeddingPipeline* embedding_pipeline) {
    for (;;) {
        std::string url;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [&] {
                return stop_ || !frontier_.empty() || (active_fetches_ == 0 && finished_);
            });
            if (stop_) return;
            if (frontier_.empty()) {
                if (active_fetches_ == 0) { finished_ = true; cv_.notify_all(); return; }
                continue;
            }
            if (fetches_started_ >= config_.max_pages) {
                finished_ = true;
                stop_ = true;
                cv_.notify_all();
                return;
            }
            url = std::move(frontier_.front());
            frontier_.pop_front();
            ++fetches_started_;
            ++active_fetches_;
        }

        const HttpResponse response = http_.get(url);
        bool indexed = false;
        std::vector<std::string> links;
        std::string text;
        std::vector<std::string> tokens;
        if (response.status >= 200 && response.status < 300 && !response.body.empty()) {
            const std::string content_type = response.content_type;
            const bool html = content_type.empty() || content_type.find("text/html") != std::string::npos || content_type.find("application/xhtml+xml") != std::string::npos;
            if (html) {
                const std::string canonical_url = response.final_url.empty() ? url : response.final_url;
                links = HtmlParser::extractLinks(response.body, canonical_url);
                text = processor.stripHtml(response.body);
                tokens = processor.tokenize(processor.normalize(text));

                std::uint32_t current_id = 0;
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    current_id = getOrCreateIdLocked(canonical_url);
                }
                if (!tokens.empty() && engine.addDocument(current_id, canonical_url, tokens)) {
                    indexed = true;
                    if (embedding_pipeline) embedding_pipeline->enqueue(current_id, text);
                }

                // Add graph edges outside the engine's lock, but serialize graph mutation itself.
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    for (const auto& link : links) {
                        if (!allowedUrl(link)) continue;
                        const auto target_id = getOrCreateIdLocked(link);
                        graph.addEdge(current_id, target_id);
                        if (queued_or_seen_.insert(link).second && frontier_.size() < config_.max_frontier && completed_.find(link) == completed_.end()) {
                            frontier_.push_back(link);
                        }
                    }
                    completed_.insert(canonical_url);
                }
            }
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (indexed) ++pages_crawled_;
            if (active_fetches_ > 0) --active_fetches_;
            if (pages_crawled_ >= config_.max_pages) finished_ = true;
            if (frontier_.empty() && active_fetches_ == 0) finished_ = true;
        }
        cv_.notify_all();
    }
}

void WebCrawler::crawl(const std::string& seed_url,
                       const std::string& allowed_host,
                       SearchEngine& engine,
                       TextProcessor& processor,
                       PageRankGraph& graph,
                       EmbeddingPipeline* embedding_pipeline) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (running_) return;
        running_ = true;
        stop_ = false;
        finished_ = false;
        pages_crawled_ = 0;
        fetches_started_ = 0;
        active_fetches_ = 0;
        allowed_host_ = allowed_host;
        if (frontier_.empty()) frontier_.push_back(seed_url);
        queued_or_seen_.insert(seed_url);
    }

    const std::string robots_url = "https://" + allowed_host_ + "/robots.txt";
    const auto robots_response = http_.get(robots_url);
    if (robots_response.status >= 200 && robots_response.status < 400)
        robots_.load(robots_response.body, "*");
    else
        robots_.load("", "*");

    std::vector<std::thread> workers;
    const int n = std::max(1, config_.worker_threads);
    workers.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) workers.emplace_back(&WebCrawler::worker, this, std::ref(engine), std::ref(processor), std::ref(graph), embedding_pipeline);
    for (auto& t : workers) if (t.joinable()) t.join();

    {
        std::lock_guard<std::mutex> lock(mutex_);
        running_ = false;
        cv_.notify_all();
    }
}

bool WebCrawler::saveState(const std::string& path) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    BinaryWriter w(out);
    const std::uint32_t magic = 0x43525732u; // CRW2
    if (!w.write(magic) || !w.write(next_id_)) return false;

    const std::uint64_t map_n = url_to_id_.size();
    if (!w.write(map_n)) return false;
    for (const auto& kv : url_to_id_) if (!w.write(kv.second) || !w.writeString(kv.first)) return false;

    const std::uint64_t completed_n = completed_.size();
    if (!w.write(completed_n)) return false;
    for (const auto& url : completed_) if (!w.writeString(url)) return false;

    const std::uint64_t queue_n = frontier_.size();
    if (!w.write(queue_n)) return false;
    for (const auto& url : frontier_) if (!w.writeString(url)) return false;
    return static_cast<bool>(out);
}

bool WebCrawler::loadState(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    BinaryReader r(in);
    std::uint32_t magic = 0, next = 0;
    if (!r.read(magic) || magic != 0x43525732u || !r.read(next)) return false;

    std::unordered_map<std::string, std::uint32_t> loaded_map;
    std::uint64_t n = 0;
    if (!r.read(n) || n > 100000000ULL) return false;
    loaded_map.reserve(static_cast<std::size_t>(n * 1.3) + 1);
    for (std::uint64_t i = 0; i < n; ++i) {
        std::uint32_t id = 0; std::string url;
        if (!r.read(id) || id == 0 || !r.readString(url) || url.empty()) return false;
        if (!loaded_map.emplace(std::move(url), id).second) return false;
    }

    std::unordered_set<std::string> loaded_completed;
    if (!r.read(n) || n > 100000000ULL) return false;
    loaded_completed.reserve(static_cast<std::size_t>(n * 1.3) + 1);
    for (std::uint64_t i = 0; i < n; ++i) {
        std::string url;
        if (!r.readString(url) || url.empty()) return false;
        loaded_completed.insert(std::move(url));
    }

    std::deque<std::string> loaded_frontier;
    if (!r.read(n) || n > 100000000ULL) return false;
    for (std::uint64_t i = 0; i < n; ++i) {
        std::string url;
        if (!r.readString(url) || url.empty()) return false;
        loaded_frontier.push_back(std::move(url));
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (running_) return false;
    url_to_id_.swap(loaded_map);
    completed_.swap(loaded_completed);
    frontier_.swap(loaded_frontier);
    queued_or_seen_ = completed_;
    for (const auto& u : frontier_) queued_or_seen_.insert(u);
    next_id_ = next;
    return true;
}

std::size_t WebCrawler::pagesCrawled() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return pages_crawled_;
}

std::size_t WebCrawler::pendingUrls() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return frontier_.size();
}

} // namespace mse
