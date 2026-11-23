#pragma once

#include <cstddef>
#include <cstdint>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace mse {

// CPU-only ADC dot scan. The common 256-codeword case can gather eight
// independent lookup values together. Exact cosine reranking remains in the
// repository scorer; this reduction changes only the approximate PQ score's
// floating-point summation order.
static inline bool cpuPQDot(const std::uint8_t* code, const float* table,
                     std::size_t m, std::size_t ks, float initial,
                     float& result) noexcept {
    result = initial;
    std::size_t sub = 0;
#if defined(__AVX2__)
    if (ks == 256) {
        __m256 sum = _mm256_setzero_ps();
        const __m256i offsets = _mm256_setr_epi32(0, 256, 512, 768, 1024, 1280, 1536, 1792);
        for (; sub + 8 <= m; sub += 8) {
            const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + sub));
            const __m256i indices = _mm256_add_epi32(_mm256_cvtepu8_epi32(bytes), offsets);
            sum = _mm256_add_ps(sum, _mm256_i32gather_ps(table + sub * 256, indices, 4));
        }
        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, sum);
        result += ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) +
                  ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    }
#endif
    for (; sub < m; ++sub) {
        const auto value = static_cast<std::size_t>(code[sub]);
        if (value >= ks) return false;
        result += table[sub * ks + value];
    }
    return true;
}

} // namespace mse
