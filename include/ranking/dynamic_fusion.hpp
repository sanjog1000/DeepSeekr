#pragma once

#include "common/types.hpp"

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace mse {

struct FusionInput {
    std::vector<SearchHit> lexical;
    std::vector<SearchHit> semantic;
    float lexical_coverage = 0.0f;
    float average_query_idf = 0.0f;
    float semantic_confidence = 0.0f;
};

class DynamicFusion {
public:
    explicit DynamicFusion(int rrf_k = 60, float page_rank_weight = 0.08f, float lexical_weight = -1.0f)
        : rrf_k_(rrf_k), page_rank_weight_(page_rank_weight),fixed_lexical_weight_(lexical_weight) {}

    std::vector<SearchHit> fuse(const FusionInput& input,
                                const std::unordered_map<std::uint32_t, double>& page_rank,
                                std::size_t top_k) const;

private:
    int rrf_k_;
    float page_rank_weight_;
    float fixed_lexical_weight_;
};

} // namespace mse
