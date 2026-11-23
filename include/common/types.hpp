#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mse {

struct Document {
    uint32_t id = 0;
    std::string url;
};

struct Posting {
    uint32_t doc_id = 0;
    uint32_t term_frequency = 0;
};

struct SearchResult {
    Document document;
    double score = 0.0;
    double lexical_score = 0.0;
    double semantic_score = 0.0;
    double rrf_score = 0.0;
    double page_rank = 0.0;
};

struct SearchHit {
    uint32_t doc_id = 0;
    float score = 0.0f;
};

struct TextDocument {
    uint32_t id = 0;
    std::string url;
    std::string text;
    std::vector<std::string> tokens;
};

} // namespace mse
