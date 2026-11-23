#pragma once

#include <cstddef>
#include <limits>

namespace mse::cuda_detail {

constexpr unsigned int blockSize = 256;

constexpr std::size_t blocksFor(std::size_t count) noexcept {
    return count / blockSize + (count % blockSize != 0);
}

constexpr bool validGrid(std::size_t blocks, std::size_t deviceLimit,
                         std::size_t threadsPerBlock) noexcept {
    if (blocks == 0 || blocks > deviceLimit || threadsPerBlock == 0 ||
        blocks > std::numeric_limits<unsigned int>::max()) return false;

    // Bound the last possible lane, including padded lanes in a partial block.
    const auto lastLane = threadsPerBlock - 1;
    return blocks - 1 <= (std::numeric_limits<std::size_t>::max() - lastLane) /
                            threadsPerBlock;
}

template<class T>
constexpr bool fitsBytes(std::size_t count) noexcept {
    return count != 0 && count <= std::numeric_limits<std::size_t>::max() / sizeof(T);
}

} // namespace mse::cuda_detail
