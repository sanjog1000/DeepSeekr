#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mse {

enum class EmbeddingStatus { ok, unavailable, invalid_vector };

class EmbeddingHttpClient {
public:
    explicit EmbeddingHttpClient(std::string endpoint = "http://127.0.0.1:8000/embed",
                                 long timeout_seconds = 30,
                                 std::string expected_identity = "",
                                 std::string query_prefix = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:");

    bool embed(const std::string& text, std::vector<float>& embedding) const;
    bool embedQuery(const std::string& query, std::vector<float>& embedding) const;
    EmbeddingStatus queryStatus(const std::string& query, std::vector<float>& embedding) const;
    bool embedBatch(const std::vector<std::string>& texts,
                    std::vector<std::vector<float>>& embeddings) const;

    const std::string& endpoint() const noexcept { return endpoint_; }

private:
    std::string endpoint_;
    long timeout_seconds_;
    std::string expected_identity_;
    std::string query_prefix_;

    EmbeddingStatus requestBatch(const std::vector<std::string>& texts,
                                 std::vector<std::vector<float>>& embeddings) const;
    bool post(const std::vector<std::uint8_t>& body,
              std::vector<std::uint8_t>& response) const;
};

} // namespace mse
