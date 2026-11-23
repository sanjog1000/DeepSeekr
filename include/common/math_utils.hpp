#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace mse {

inline float clamp01(float x) {
    return std::max(0.0f, std::min(1.0f, x));
}

inline bool finite(float x) {
    return std::isfinite(x) != 0;
}

inline bool finite(double x) {
    return std::isfinite(x) != 0;
}

inline float l2_norm(const float* x, std::size_t n) {
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        sum += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
    return static_cast<float>(std::sqrt(sum));
}

inline float dot_product(const float* a, const float* b, std::size_t n) {
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(sum);
}

} // namespace mse
