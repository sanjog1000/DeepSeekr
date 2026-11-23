#pragma once

#include <memory>
#include <mutex>
#include <shared_mutex>

namespace mse {

struct FlatDeviceRows;

// Sole owner of a repository's current GPU generation. Copies and assignments
// of the host repository never inherit the source's device mirror.
struct GpuFlatGeneration {
    GpuFlatGeneration() = default;
    GpuFlatGeneration(const GpuFlatGeneration&) noexcept {}
    GpuFlatGeneration(GpuFlatGeneration&& other) noexcept { other.rows.reset(); }
    GpuFlatGeneration& operator=(const GpuFlatGeneration&) noexcept { rows.reset(); return *this; }
    GpuFlatGeneration& operator=(GpuFlatGeneration&& other) noexcept {
        rows.reset();
        other.rows.reset();
        return *this;
    }

    std::shared_lock<std::shared_mutex> read() const {
        return std::shared_lock<std::shared_mutex>(access);
    }
    std::unique_lock<std::shared_mutex> beginMutation() {
        std::unique_lock<std::shared_mutex> lock(access);
        rows.reset();
        return lock;
    }

    mutable std::shared_mutex access;
    std::mutex initialization;
    std::shared_ptr<FlatDeviceRows> rows;
};
} // namespace mse
