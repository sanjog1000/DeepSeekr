#include "fault_hooks.hpp"

#include <cstdlib>
#include <string_view>

namespace mse::cuda_test {
namespace {
Hooks fromEnvironment() {
    Hooks hooks;
    const auto* value = std::getenv("DEEPSEEKR_TEST_CUDA_FAULT");
    if (!value) return hooks;
    const std::string_view stage(value);
    if (stage == "allocation") hooks.fault = Stage::Allocate;
    if (stage == "execution") hooks.fault = Stage::Execution;
    if (stage == "pq_download") {
        hooks.fault = Stage::Download;
        hooks.failOn = 2;
    }
    return hooks;
}
thread_local Hooks configured = fromEnvironment();
}
thread_local Hooks* activeHooks = configured.fault == Stage::None ? nullptr : &configured;
}
