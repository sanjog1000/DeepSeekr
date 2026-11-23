#pragma once

#include <cstdint>
#include <cstring>

namespace mse {

inline std::uint16_t floatToHalf(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::uint32_t mantissa = bits & 0x007fffffu;
    const int exponent = static_cast<int>((bits >> 23) & 0xffu) - 127;

    if (exponent > 15) return static_cast<std::uint16_t>(sign | 0x7c00u); // inf
    if (exponent < -14) {
        if (exponent < -24) return static_cast<std::uint16_t>(sign);
        const std::uint32_t m = (mantissa | 0x00800000u) >> static_cast<unsigned>(-exponent - 14 + 13);
        return static_cast<std::uint16_t>(sign | m);
    }

    const std::uint32_t half_exp = static_cast<std::uint32_t>(exponent + 15) << 10;
    const std::uint32_t half_mantissa = mantissa >> 13;
    return static_cast<std::uint16_t>(sign | half_exp | half_mantissa);
}

inline float halfToFloat(std::uint16_t h) {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000u)) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1fu;
    const std::uint32_t mant = h & 0x03ffu;
    std::uint32_t bits = 0;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            std::uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03ffu;
            bits = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

} // namespace mse
