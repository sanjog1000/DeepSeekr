#pragma once

#include "common/config.hpp"
#include "gpu/search_execution.hpp"

#include <cstdlib>
#include <ostream>
#include <stdexcept>
#include <string_view>

namespace mse {

inline ExecutionPolicy configuredExecutionPolicy(ExecutionPolicy default_policy) {
    const auto* setting = std::getenv("DEEPSEEKR_GPU_POLICY");
    return setting ? parseExecutionPolicy(setting) : default_policy;
}

inline bool configuredFlatSemanticRoute() {
    const auto* setting = std::getenv("DEEPSEEKR_SEMANTIC_ROUTE");
    if (!setting || std::string_view(setting) == "ann") return false;
    if (std::string_view(setting) == "flat") return true;
    throw std::invalid_argument("DEEPSEEKR_SEMANTIC_ROUTE must be ann or flat");
}

inline IVFPQProfile configuredIVFPQProfile() {
    const auto* setting = std::getenv("DEEPSEEKR_IVFPQ_PROFILE");
    if (!setting || std::string_view(setting) == "standard") return IVFPQProfile::standard;
    if (std::string_view(setting) == "high_recall") return IVFPQProfile::high_recall;
    throw std::invalid_argument("DEEPSEEKR_IVFPQ_PROFILE must be standard or high_recall");
}

inline void writeExecution(std::ostream& out, const SearchExecution& execution, bool empty) {
    out << "{\"requested\":\"" << name(execution.policy)
        << "\",\"outcome\":\"" << name(execution.outcome)
        << "\",\"index\":\"" << execution.index
        << "\",\"availability\":\"" << name(execution.availability)
        << "\",\"reason\":\"" << name(execution.reason)
        << "\",\"attempted_kernels\":" << execution.attempted
        << ",\"completed_kernels\":" << execution.completed
        << ",\"empty\":" << (empty ? "true" : "false") << '}';
}

inline void logGpuIssue(std::ostream& out, const SearchExecution& execution, std::string_view request) {
    if (execution.reason != GpuIssue::unavailable && execution.reason != GpuIssue::operation_failed) return;
    out << "gpu request=" << request << " index=" << execution.index
        << " outcome=" << name(execution.outcome) << " availability=" << name(execution.availability)
        << " device=" << execution.device;
    if (execution.error_stage) out << " stage=" << execution.error_stage << " detail=" << execution.error_detail;
    if (execution.cleanup_error) out << " cleanup=" << execution.cleanup_error;
    out << '\n';
}

} // namespace mse
