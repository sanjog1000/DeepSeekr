#pragma once

#include "common/simd.hpp"
#include "gpu/ivfpq_cosine.hpp"
#include "vector/vector_repository.hpp"

#include <algorithm>
#include <new>
#include <stdexcept>
#include <utility>

namespace mse::gpu_ivfpq {

using RankedLists = std::vector<std::pair<std::size_t, float>>;

inline bool route(const std::vector<float>& query, const std::vector<float>& centers,
                  const std::vector<float>& norms, RankedLists& out,
                  SearchExecution* execution = nullptr) try {
    out.clear();
    std::vector<float> keys;
    if (norms.size() > out.max_size() ||
        !centroidCosineKeys(query, centers, norms, keys, execution)) return false;
    RankedLists ranked;
    ranked.reserve(keys.size());
    for (std::size_t i = 0; i < keys.size(); ++i) ranked.emplace_back(i, keys[i]);
    std::sort(ranked.begin(), ranked.end(), [&](const auto& a, const auto& b) {
        const bool a_valid = norms[a.first] > 1e-12f;
        const bool b_valid = norms[b.first] > 1e-12f;
        if (a_valid != b_valid) return a_valid;
        if (a_valid && a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });
    out.swap(ranked);
    return true;
} catch (const std::bad_alloc&) {
    if (execution) execution->recordError("host_allocation", "out_of_memory");
    return false;
}

// This consumes only CPU model state: the builder and loader enforce one
// stored membership per document across the entire index. The caller decides
// probe coverage and rerank budget before this function is invoked.
inline bool scoreSelected(const VectorRepository& repository,
                          const std::vector<float>& query,
                          const std::vector<float>& centroids,
                          const RankedLists& lists,
                          const std::vector<std::vector<std::uint32_t>>& list_ids,
                          const std::vector<std::vector<std::uint8_t>>& list_codes,
                          const std::vector<std::vector<float>>& list_inverse_norms,
                          std::size_t m, std::size_t ks, const std::vector<float>& table,
                          float query_inv, std::vector<SearchHit>& out,
                          SearchExecution* execution = nullptr) try {
    out.clear();
    const auto dim = query.size();
    if (!m || !dim || centroids.size() % dim ||
        centroids.size() / dim != list_ids.size() ||
        list_ids.size() != list_codes.size() || list_ids.size() != list_inverse_norms.size())
        return false;
    std::vector<std::uint8_t> codes;
    std::vector<std::size_t> groups;
    std::vector<float> dots, inverse_norms;
    std::vector<std::uint32_t> ids;
    std::size_t capacity = 0;
    for (const auto& selected : lists) {
        if (selected.first >= list_ids.size()) return false;
        const auto n = list_ids[selected.first].size();
        if (n > ids.max_size() - capacity) return false;
        capacity += n;
    }
    if (capacity > codes.max_size() / m) return false;
    ids.reserve(capacity);
    groups.reserve(capacity);
    inverse_norms.reserve(capacity);
    codes.reserve(capacity * m);
    dots.reserve(lists.size());
    const auto& tombstones = repository.rawDeleted();
    for (const auto& selected : lists) {
        const auto list = selected.first;
        const auto& rows = list_ids[list];
        const auto& list_code = list_codes[list];
        const auto& norms = list_inverse_norms[list];
        if (list_code.size() % m || list_code.size() / m != rows.size() ||
            norms.size() != rows.size()) return false;
        // Copy consecutive live memberships as contiguous ranges. Input order
        // and the correspondence between IDs, codes and inverse norms are exact.
        const auto first = ids.size();
        std::size_t begin = 0;
        auto append = [&](std::size_t end) {
            if (begin == end) return;
            ids.insert(ids.end(), rows.begin() + begin, rows.begin() + end);
            codes.insert(codes.end(), list_code.begin() + begin * m, list_code.begin() + end * m);
            inverse_norms.insert(inverse_norms.end(), norms.begin() + begin, norms.begin() + end);
        };
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto row = repository.rowOf(rows[i]);
            if (row >= tombstones.size()) return false;
            if (tombstones[row]) {
                append(i);
                begin = i + 1;
            }
        }
        append(rows.size());
        const auto live = ids.size() - first;
        if (live) {
            groups.insert(groups.end(), live, dots.size());
            dots.push_back(simd::dot(query.data(), centroids.data() + list * dim, dim));
        }
    }
    std::vector<float> scores;
    if (!residualCosineScores(codes, groups, m, ks, table, dots, query_inv,
                              inverse_norms, scores, execution)) return false;
    std::vector<SearchHit> hits;
    hits.reserve(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) hits.push_back({ids[i], scores[i]});
    out.swap(hits);
    return true;
} catch (const std::bad_alloc&) {
    if (execution) execution->recordError("host_allocation", "out_of_memory");
    return false;
} catch (const std::length_error&) {
    if (execution) execution->recordError("host_allocation", "length_error");
    return false;
}

} // namespace mse::gpu_ivfpq
