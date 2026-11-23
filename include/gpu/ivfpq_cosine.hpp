#pragma once

#include "gpu/search_execution.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mse::gpu_ivfpq {

// Synchronous operations. False means invalid input or unavailable/failed
// execution, with out empty. Outputs must not alias inputs. No CPU fallback
// occurs here. Inputs must remain immutable until the operation returns.
//
// Routing outputs q·c / ||c|| by list ID, leaving the common query norm
// out of the key. Centers with cached norm <= 1e-12 have a placeholder
// score of zero and must rank after all other centers, using the norm flag.
bool centroidCosineKeys(const std::vector<float>& query,
                        const std::vector<float>& centroids,
                        const std::vector<float>& centroid_norms,
                        std::vector<float>& out, SearchExecution* execution = nullptr);

// Input row i and output row i refer to the same candidate. The CPU model
// supplies OPQ dot contributions, the centroid dot for each group, and
// the inverse norm of each full residual reconstruction. A zero inverse
// norm yields score zero. A well-shaped empty batch uses the CUDA device-count
// predicate and runs no kernel. Use the policy probe to qualify the current device.
bool residualCosineScores(const std::vector<std::uint8_t>& codes,
                          const std::vector<std::size_t>& group_by_row,
                          std::size_t m, std::size_t ks,
                          const std::vector<float>& dot_table,
                          const std::vector<float>& centroid_dots,
                          float query_inverse_norm,
                          const std::vector<float>& reconstructed_inverse_norms,
                          std::vector<float>& out, SearchExecution* execution = nullptr);

} // namespace mse::gpu_ivfpq
