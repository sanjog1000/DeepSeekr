#pragma once

#include <cstddef>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace mse::simd {

static inline float squaredL2(const float* a, const float* b, std::size_t n) noexcept {
#if defined(__AVX2__)
    std::size_t i = 0;
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        const __m256 va = _mm256_loadu_ps(a + i);
        const __m256 vb = _mm256_loadu_ps(b + i);
        const __m256 diff = _mm256_sub_ps(va, vb);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(diff, diff));
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, acc);
    float sum = lanes[0] + lanes[1] + lanes[2] + lanes[3] +
                lanes[4] + lanes[5] + lanes[6] + lanes[7];
    for (; i < n; ++i) {
        const float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
#else
    float sum = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        const float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
#endif
}

static inline float dot(const float* a, const float* b, std::size_t n) noexcept {
#if defined(__AVX2__)
    std::size_t i = 0;
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, acc);
    float sum = lanes[0] + lanes[1] + lanes[2] + lanes[3] +
                lanes[4] + lanes[5] + lanes[6] + lanes[7];
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (std::size_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

} // namespace mse::simd
