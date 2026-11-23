#pragma once

#include <initializer_list>
#include <stdexcept>
#include <string_view>

namespace mse {

enum class ExecutionPolicy { cpu_only, gpu_preferred, gpu_required };
enum class GpuAvailability { unchecked, not_compiled, runtime_unavailable, no_device, unsupported_device, available };
enum class GpuKernel : unsigned { flat_cosine = 1, centroid_cosine = 2, pq_cosine = 4 };
enum class GpuDisposition { not_applicable, cpu, gpu, cpu_fallback, failed, invalid };
enum class GpuIssue { none, unsupported_index, unavailable, operation_failed, no_work, invalid_query };

inline const char* name(ExecutionPolicy policy) noexcept {
    switch (policy) {
        case ExecutionPolicy::cpu_only: return "cpu_only";
        case ExecutionPolicy::gpu_preferred: return "gpu_preferred";
        case ExecutionPolicy::gpu_required: return "gpu_required";
    }
    return "unknown";
}

inline ExecutionPolicy parseExecutionPolicy(std::string_view value) {
    for (auto policy : {ExecutionPolicy::cpu_only, ExecutionPolicy::gpu_preferred, ExecutionPolicy::gpu_required})
        if (value == name(policy)) return policy;
    throw std::invalid_argument("Expected cpu_only, gpu_preferred or gpu_required");
}

inline const char* name(GpuAvailability availability) noexcept {
    switch (availability) {
        case GpuAvailability::unchecked: return "unchecked";
        case GpuAvailability::not_compiled: return "not_compiled";
        case GpuAvailability::runtime_unavailable: return "runtime_unavailable";
        case GpuAvailability::no_device: return "no_device";
        case GpuAvailability::unsupported_device: return "unsupported_device";
        case GpuAvailability::available: return "available";
    }
    return "unknown";
}

inline const char* name(GpuDisposition outcome) noexcept {
    switch (outcome) {
        case GpuDisposition::not_applicable: return "not_applicable";
        case GpuDisposition::cpu: return "cpu";
        case GpuDisposition::gpu: return "gpu";
        case GpuDisposition::cpu_fallback: return "cpu_fallback";
        case GpuDisposition::failed: return "failed";
        case GpuDisposition::invalid: return "invalid";
    }
    return "unknown";
}

inline const char* name(GpuIssue reason) noexcept {
    switch (reason) {
        case GpuIssue::none: return "none";
        case GpuIssue::unsupported_index: return "gpu_unsupported_index";
        case GpuIssue::unavailable: return "gpu_unavailable";
        case GpuIssue::operation_failed: return "gpu_operation_failed";
        case GpuIssue::no_work: return "gpu_no_work";
        case GpuIssue::invalid_query: return "invalid_semantic_query";
    }
    return "unknown";
}

// Use a fresh instance per request, owned by the caller. Pass only stable
// strings such as literals or CUDA runtime names for the borrowed fields.
// Index names must be safe JSON string values. Device and error details are local.
struct SearchExecution {
    explicit SearchExecution(ExecutionPolicy requested) noexcept : policy(requested) {}

    ExecutionPolicy policy;
    GpuDisposition outcome = GpuDisposition::not_applicable;
    GpuIssue reason = GpuIssue::none;
    GpuAvailability availability = GpuAvailability::unchecked;
    const char* index = "none";
    unsigned attempted = 0;
    unsigned completed = 0;
    int device = -1;
    const char* error_stage = nullptr;
    const char* error_detail = nullptr;
    const char* cleanup_error = nullptr;

    bool wantsGpu() const noexcept { return policy != ExecutionPolicy::cpu_only; }
    bool rejected() const noexcept {
        return outcome == GpuDisposition::failed || outcome == GpuDisposition::invalid;
    }
    void rejectGpu(GpuIssue issue) noexcept {
        reason = issue;
        outcome = policy == ExecutionPolicy::gpu_required ? GpuDisposition::failed : GpuDisposition::cpu_fallback;
    }
    void invalidate() noexcept {
        reason = GpuIssue::invalid_query;
        outcome = GpuDisposition::invalid;
    }
    void recordError(const char* stage, const char* detail) noexcept {
        if (!error_stage) {
            error_stage = stage;
            error_detail = detail;
        }
    }
};

} // namespace mse
