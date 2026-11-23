#pragma once

#include "embedding/embedding_client.hpp"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace mse { class SearchEngine; }

namespace mse {

class EmbeddingPipeline {
public:
    EmbeddingPipeline() = default;
    ~EmbeddingPipeline();

    // The engine is borrowed until stop returns.
    bool start(SearchEngine& engine,
               const std::string& endpoint,
               std::size_t batch_size = 8);
    void enqueue(std::uint32_t doc_id, std::string text);
    void stop();
    std::size_t pending() const;

private:
    struct Job {
        std::uint32_t doc_id;
        std::string text;
        std::size_t attempts = 0;
    };

    SearchEngine* engine_ = nullptr;
    std::unique_ptr<EmbeddingHttpClient> client_;
    std::size_t batch_size_ = 8;
    // Serialize start and stop, including join. The worker only uses mutex_.
    std::mutex lifecycle_mutex_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<Job> queue_;
    std::size_t active_jobs_ = 0;
    std::thread worker_;
    bool running_ = false;
    bool stopping_ = false;

    void workerLoop();
};

} // namespace mse
