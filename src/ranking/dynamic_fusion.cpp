#include "ranking/dynamic_fusion.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace mse {

std::vector<SearchHit> DynamicFusion::fuse(const FusionInput& input,
                                           const std::unordered_map<std::uint32_t, double>& page_rank,
                                           std::size_t top_k) const {
    if (top_k == 0) return {};

    // Query-adaptive weights: rare/high-information lexical terms get more
    // lexical authority; broad semantic queries get more semantic authority.
    const float rarity = std::max(0.0f, std::min(1.0f, input.average_query_idf / 5.0f));
    const float coverage = std::max(0.0f, std::min(1.0f, input.lexical_coverage));
    const float semantic_conf = std::max(0.0f, std::min(1.0f, input.semantic_confidence));

    float lexical_weight = 0.30f + 0.40f * rarity + 0.20f * coverage;
    lexical_weight *= 0.75f + 0.25f * (1.0f - semantic_conf);
    lexical_weight = std::max(0.20f, std::min(0.85f, lexical_weight));
    if(fixed_lexical_weight_>=0.0f && fixed_lexical_weight_<=1.0f)lexical_weight=fixed_lexical_weight_;
    float semantic_weight = 1.0f - lexical_weight;
    if (input.semantic.empty()) {
        lexical_weight = 1.0f;
        semantic_weight = 0.0f;
    }
    if (input.lexical.empty() && !input.semantic.empty()) {
        lexical_weight = 0.0f;
        semantic_weight = 1.0f;
    }

    struct Aggregate {
        double lexical_rrf = 0.0;
        double semantic_rrf = 0.0;
    };
    std::unordered_map<std::uint32_t, Aggregate> aggregate;
    aggregate.reserve(input.lexical.size() + input.semantic.size() + 1);

    for (std::size_t i = 0; i < input.lexical.size(); ++i) {
        const double r = 1.0 / static_cast<double>(rrf_k_ + static_cast<int>(i) + 1);
        auto& a = aggregate[input.lexical[i].doc_id];
        a.lexical_rrf += r;
    }
    for (std::size_t i = 0; i < input.semantic.size(); ++i) {
        const double r = 1.0 / static_cast<double>(rrf_k_ + static_cast<int>(i) + 1);
        auto& a = aggregate[input.semantic[i].doc_id];
        a.semantic_rrf += r;
    }

    std::vector<SearchHit> result;
    result.reserve(aggregate.size());
    for (const auto& kv : aggregate) {
        double pr = 0.0;
        auto pr_it = page_rank.find(kv.first);
        if (pr_it != page_rank.end() && std::isfinite(pr_it->second)) pr = std::max(0.0, pr_it->second);

        const double fused = lexical_weight * kv.second.lexical_rrf + semantic_weight * kv.second.semantic_rrf;
        const double rank_prior = 1.0 + static_cast<double>(page_rank_weight_) * std::log1p(pr * 1000.0);
        const double score = fused * rank_prior;
        if (std::isfinite(score) && score > 0.0) result.push_back({kv.first, static_cast<float>(score)});
    }

    std::sort(result.begin(), result.end(), [](const SearchHit& a, const SearchHit& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.doc_id < b.doc_id;
    });
    if (result.size() > top_k) result.resize(top_k);
    return result;
}

} // namespace mse
