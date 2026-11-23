#include "embedding/embedding_pipeline.hpp"
#include "search_engine.hpp"

#include <atomic>
#include <thread>

int main() {
    mse::SearchEngine engine;
    mse::EmbeddingPipeline pipeline;

    for (int cycle = 0; cycle < 32; ++cycle) {
        std::atomic<int> starts{0};
        const auto start = [&] {
            if (pipeline.start(engine, "http://127.0.0.1:8000/embed")) ++starts;
        };
        std::thread first_start(start);
        std::thread second_start(start);
        first_start.join();
        second_start.join();
        if (starts != 1 || pipeline.pending() != 0) return 1;

        std::thread first_stop([&] { pipeline.stop(); });
        std::thread second_stop([&] { pipeline.stop(); });
        first_stop.join();
        second_stop.join();
        if (pipeline.pending() != 0) return 2;
    }
    return 0;
}