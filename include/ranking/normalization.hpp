#pragma once

#include "common/types.hpp"
#include <algorithm>
#include <vector>

namespace mse {

inline float minmaxNormalize(float value, const std::vector<SearchHit>& hits) {
    if (hits.empty()) return 0.0f;
    float lo = hits.front().score, hi = hits.front().score;
    for (const auto& h : hits) {
        lo = std::min(lo, h.score);
        hi = std::max(hi, h.score);
    }
    if (hi <= lo) return 1.0f;
    return (value - lo) / (hi - lo);
}

} // namespace mse
