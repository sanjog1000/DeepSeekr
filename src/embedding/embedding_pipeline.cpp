#include "embedding/embedding_pipeline.hpp"
#include "search_engine.hpp"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <utility>

namespace mse {

EmbeddingPipeline::~EmbeddingPipeline() { stop(); }

bool EmbeddingPipeline::start(SearchEngine& engine,
                              const std::string& endpoint,
                              std::size_t batch_size) {
    std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
    std::lock_guard<std::mutex> lock(mutex_);
    if (running_) return false;
    auto client = std::make_unique<EmbeddingHttpClient>(endpoint, 120);
    // The new worker waits for mutex_ while the initial state is published.
    worker_ = std::thread(&EmbeddingPipeline::workerLoop, this);
    engine_ = &engine;
    client_ = std::move(client);
    batch_size_ = std::clamp<std::size_t>(batch_size, 1, 128);
    active_jobs_ = 0;
    stopping_ = false;
    running_ = true;
    return true;
}

void EmbeddingPipeline::enqueue(std::uint32_t doc_id, std::string text) {
    if (doc_id == 0 || text.empty()) return;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!running_ || stopping_) return;
        if (queue_.size() >= 100000) {
            std::cerr << "Embedding queue is full; dropping document " << doc_id << ".\n";
            return;
        }
        queue_.push_back({doc_id, std::move(text), 0});
    }
    cv_.notify_one();
}

void EmbeddingPipeline::stop() {
    std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!running_) return;
        stopping_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    std::lock_guard<std::mutex> lock(mutex_);
    running_ = false;
    stopping_ = false;
    queue_.clear();
    engine_ = nullptr;
    client_.reset();
}

std::size_t EmbeddingPipeline::pending() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return queue_.size() + active_jobs_;
}

void EmbeddingPipeline::workerLoop() {
    for (;;) {
        std::vector<Job> batch_jobs;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
            if (queue_.empty() && stopping_) break;
            const std::size_t n = std::min(batch_size_, queue_.size());
            for (std::size_t i = 0; i < n; ++i) {
                batch_jobs.push_back(std::move(queue_.front()));
                queue_.pop_front();
            }
            active_jobs_ += n;
        }

        std::vector<std::string> texts;
        texts.reserve(batch_jobs.size());
        for (const auto& job : batch_jobs) texts.push_back(job.text);

        std::vector<std::vector<float>> embeddings;
        if (!client_ || !client_->embedBatch(texts, embeddings) || embeddings.size() != batch_jobs.size()) {
            bool retrying = false;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                active_jobs_ -= batch_jobs.size();
                for (auto& job : batch_jobs) {
                    ++job.attempts;
                    if (!stopping_ && job.attempts < 3 && queue_.size() < 100000) {
                        queue_.push_back(std::move(job));
                        retrying = true;
                    } else {
                        std::cerr << "Embedding failed for document " << job.doc_id
                                  << " after " << job.attempts << " attempt(s).\n";
                    }
                }
            }
            cv_.notify_all();
            if (retrying) std::this_thread::sleep_for(std::chrono::milliseconds(200));
            continue;
        }

        for (std::size_t i = 0; i < batch_jobs.size(); ++i) {
            if (!engine_ || !engine_->addEmbedding(batch_jobs[i].doc_id, embeddings[i])) {
                std::cerr << "Could not store embedding for document "
                          << batch_jobs[i].doc_id << ".\n";
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            active_jobs_ -= batch_jobs.size();
        }
        cv_.notify_all();
    }
}

} // namespace mse
