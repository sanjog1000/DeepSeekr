#pragma once

namespace mse::cuda_test {

enum class Stage { None, Allocate, Upload, Download, HostAllocation, Execution };

struct Hooks {
    Stage fault = Stage::None;
    int failOn = 1;
    int matches = 0;
    int allocations = 0;
    int releases = 0;
    int releaseFailures = 0;
    int kernels = 0;
    void (*pause)(void*) = nullptr;
    void* pauseArgument = nullptr;
};

// The fault-enabled CUDA target supplies one provider per linked program.
extern thread_local Hooks* activeHooks;

inline bool failAt(Stage stage) noexcept {
    return activeHooks && activeHooks->fault == stage &&
           ++activeHooks->matches == activeHooks->failOn;
}
inline void recordAllocation() noexcept {
    if (activeHooks) ++activeHooks->allocations;
}
inline void recordRelease(bool success) noexcept {
    if (!activeHooks) return;
    if (success) ++activeHooks->releases;
    else ++activeHooks->releaseFailures;
}
inline void recordKernel() noexcept {
    if (activeHooks) ++activeHooks->kernels;
}
inline void beforeLaunch() {
    if (!activeHooks || !activeHooks->pause) return;
    const auto pause = activeHooks->pause;
    activeHooks->pause = nullptr;
    pause(activeHooks->pauseArgument);
}

} // namespace mse::cuda_test
