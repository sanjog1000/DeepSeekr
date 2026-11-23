#include "search_engine.hpp"
#include "text/text_processor.hpp"
#include "ranking/page_rank.hpp"
#include "vector/product_quantizer.hpp"
#include "vector/half.hpp"
#include "vector/ivf_index.hpp"
#include "vector/ivf_pq_index.hpp"
#include "vector/flat_index.hpp"
#include "vector/flat_pq_index.hpp"
#include "vector/hnsw_index.hpp"
#include "lexical/bm25.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <unordered_set>

using namespace mse;

static float referenceCosineFromStoredHalf(const VectorRepository& repository,
                                           std::uint32_t doc_id,
                                           const std::vector<float>& query,
                                           bool include_deleted = false) {
    const auto& ids = repository.rawDocIds();
    const auto& deleted = repository.rawDeleted();
    const auto& half = repository.rawHalfData();
    const std::size_t dimensions = repository.dimensions();
    if (query.size() != dimensions) return 0.0f;
    std::size_t row = ids.size();
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] == doc_id) { row = i; break; }
    }
    if (row == ids.size() || (!include_deleted && deleted[row] != 0)) return 0.0f;

    double dot = 0.0, query_norm2 = 0.0, vector_norm2 = 0.0;
    const std::size_t base = row * dimensions;
    for (std::size_t i = 0; i < dimensions; ++i) {
        const double value = static_cast<double>(halfToFloat(half[base + i]));
        dot += value * query[i];
        query_norm2 += static_cast<double>(query[i]) * query[i];
        vector_norm2 += value * value;
    }
    if (query_norm2 <= 0.0 || vector_norm2 <= 0.0) return 0.0f;
    return static_cast<float>(dot / (std::sqrt(query_norm2) * std::sqrt(vector_norm2)));
}

int main() {
    TextProcessor tp;
    const auto tokens = tp.tokenize(tp.normalize(tp.stripHtml("<h1>CUDA Search</h1><script>bad()</script> fast GPU retrieval")));
    if (tokens.size() < 5 || tokens[2] != "fast" || tokens[3] != "gpu" ||
        tokens[4] != "retrieval") return 1;

    // CPU PQ/OPQ regression: train with the new full-subvector CPU trainer,
    // then round-trip its learned Givens rotations and codebooks. This catches
    // serialization drift that would silently change approximate rankings.
    std::vector<std::vector<float>> opq_samples(96, std::vector<float>(16));
    for (std::size_t i = 0; i < opq_samples.size(); ++i) {
        double norm2 = 0.0;
        for (std::size_t d = 0; d < opq_samples[i].size(); ++d) {
            const float value = std::sin(static_cast<float>((i + 1) * (d + 3) * 0.071)) +
                                0.35f * std::cos(static_cast<float>((i + 5) * (d + 1) * 0.037));
            opq_samples[i][d] = value;
            norm2 += static_cast<double>(value) * value;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(norm2));
        for (float& value : opq_samples[i]) value *= inv;
    }
    ProductQuantizer cpu_opq(16, 4, 16);
    if (!cpu_opq.trainCPU(opq_samples, 6, true) || !cpu_opq.hasOPQRotation()) return 69;
    std::vector<std::uint8_t> opq_codes;
    if (!cpu_opq.encode(opq_samples.front(), opq_codes)) return 70;
    float opq_norm = 0.0f;
    if (!cpu_opq.reconstructedNorm(opq_codes, opq_norm) || !(opq_norm > 0.0f)) return 71;
    const auto opq_path = (std::filesystem::temp_directory_path() / "mse_cpu_opq_roundtrip.pq").string();
    std::filesystem::remove(opq_path);
    if (!cpu_opq.save(opq_path)) return 72;
    ProductQuantizer loaded_opq;
    if (!loaded_opq.load(opq_path) || !loaded_opq.hasOPQRotation()) return 73;
    std::vector<std::uint8_t> loaded_opq_codes;
    if (!loaded_opq.encode(opq_samples.front(), loaded_opq_codes) || loaded_opq_codes != opq_codes) return 74;
    float loaded_opq_norm = 0.0f;
    if (!loaded_opq.reconstructedNorm(loaded_opq_codes, loaded_opq_norm) ||
        std::fabs(loaded_opq_norm - opq_norm) > 1e-6f) return 75;
    std::filesystem::remove(opq_path);

    BM25Index bm25;
    if (!bm25.addDocument(1, {"shared", "removed"})) return 11;
    if (!bm25.addDocument(2, {"shared", "live"})) return 12;
    if (!bm25.removeDocument(1)) return 13;
    const auto lexical_hits = bm25.search({"shared"}, 5);
    if (lexical_hits.size() != 1 || lexical_hits.front().doc_id != 2 ||
        !(bm25.termIdf("shared") > 0.0)) return 14;

    VectorRepository hnsw_repository(2);
    if (!hnsw_repository.add(1, {1.0f, 0.0f}) ||
        !hnsw_repository.add(2, {-1.0f, 0.0f})) return 15;
    HNSWIndex hnsw(hnsw_repository, 2, 16, 8);
    if (!hnsw.add(1, {1.0f, 0.0f}) ||
        !hnsw.add(2, {-1.0f, 0.0f}) ||
        !hnsw.remove(1)) return 16;
    const auto hnsw_hits = hnsw.search({1.0f, 0.0f}, 1);
    if (hnsw_hits.size() != 1 || hnsw_hits.front().doc_id != 2) return 17;
    const auto hnsw_path = (std::filesystem::temp_directory_path() / "mse_hnsw_deleted.idx").string();
    if (!hnsw.save(hnsw_path)) return 21;
    HNSWIndex loaded_hnsw(hnsw_repository, 2, 16, 8);
    if (!loaded_hnsw.load(hnsw_path) ||
        loaded_hnsw.search({1.0f, 0.0f}, 1).empty()) return 22;
    std::filesystem::remove(hnsw_path);

    // P3/P6 regression: batch builds release their temporary pruning-score
    // caches, and both the built and deserialized indexes must still support
    // later incremental insertion without corrupting adjacency/score alignment.
    VectorRepository hnsw_incremental_repository(2);
    if (!hnsw_incremental_repository.add(101, {1.0f, 0.0f}) ||
        !hnsw_incremental_repository.add(102, {0.0f, 1.0f}) ||
        !hnsw_incremental_repository.add(103, {0.8f, 0.2f})) return 25;
    HNSWIndex hnsw_incremental(hnsw_incremental_repository, 4, 16, 8);
    if (!hnsw_incremental.buildFromRepository() ||
        !hnsw_incremental_repository.add(104, {-1.0f, 0.0f}) ||
        !hnsw_incremental.add(104, {-1.0f, 0.0f})) return 26;
    const auto incremental_hits = hnsw_incremental.search({-1.0f, 0.0f}, 4);
    if (std::none_of(incremental_hits.begin(), incremental_hits.end(),
                     [](const SearchHit& hit) { return hit.doc_id == 104; })) return 27;
    // Repeated post-build inserts force lazy-cache map growth/rehashing.
    for (std::uint32_t id = 106; id < 130; ++id) {
        const float angle = static_cast<float>(id) * 0.071f;
        const std::vector<float> added{std::cos(angle), std::sin(angle)};
        if (!hnsw_incremental_repository.add(id, added) ||
            !hnsw_incremental.add(id, added)) return 31;
    }

    const auto hnsw_incremental_path =
        (std::filesystem::temp_directory_path() / "mse_hnsw_incremental_cache.idx").string();
    if (!hnsw_incremental.save(hnsw_incremental_path)) return 28;
    HNSWIndex loaded_incremental(hnsw_incremental_repository, 4, 16, 8);
    if (!loaded_incremental.load(hnsw_incremental_path) ||
        !hnsw_incremental_repository.add(105, {0.0f, -1.0f}) ||
        !loaded_incremental.add(105, {0.0f, -1.0f})) return 29;
    const auto loaded_incremental_hits = loaded_incremental.search({0.0f, -1.0f}, 5);
    if (std::none_of(loaded_incremental_hits.begin(), loaded_incremental_hits.end(),
                     [](const SearchHit& hit) { return hit.doc_id == 105; })) return 30;
    std::filesystem::remove(hnsw_incremental_path);

    VectorRepository flat_repository(2);
    if (!flat_repository.add(1, {10.0f, 0.0f}) ||
        !flat_repository.add(2, {0.0f, 2.0f})) return 18;
    FlatIndex cpu_flat(flat_repository, false);
    FlatIndex selectable_flat(flat_repository, true);
    const auto cpu_flat_hits = cpu_flat.search({2.0f, 1.0f}, 2);
    const auto selectable_flat_hits = selectable_flat.search({2.0f, 1.0f}, 2);
    if (cpu_flat_hits.size() != selectable_flat_hits.size()) return 19;
    for (std::size_t i = 0; i < cpu_flat_hits.size(); ++i) {
        if (cpu_flat_hits[i].doc_id != selectable_flat_hits[i].doc_id ||
            std::fabs(cpu_flat_hits[i].score - selectable_flat_hits[i].score) > 1e-4f) return 20;
    }
    // Cached row norms and batch reranking must preserve scalar cosine scores.
    std::vector<float> batch_scores;
    const std::vector<std::uint32_t> batch_ids{1, 2, 9999};
    flat_repository.cosineBatch(batch_ids, {2.0f, 1.0f}, batch_scores);
    if (batch_scores.size() != batch_ids.size() ||
        std::fabs(batch_scores[0] - flat_repository.cosine(1, {2.0f, 1.0f})) > 1e-7f ||
        std::fabs(batch_scores[1] - flat_repository.cosine(2, {2.0f, 1.0f})) > 1e-7f ||
        batch_scores[2] != 0.0f) return 24;

    // P2 scoring regression: compare prepared scoring and F16C/scalar conversion
    // against an independent implementation of the pre-P2 stored-FP16 cosine
    // formula. A 128-D vector exercises multiple F16C conversion blocks.
    VectorRepository scoring_repository(128);
    for (std::uint32_t id = 1; id <= 37; ++id) {
        std::vector<float> vector(128);
        double norm2 = 0.0;
        for (std::size_t d = 0; d < vector.size(); ++d) {
            vector[d] = std::sin(static_cast<float>((id * 17 + d * 5) * 0.019)) +
                        0.35f * std::cos(static_cast<float>((id * 3 + d * 13) * 0.031));
            norm2 += static_cast<double>(vector[d]) * vector[d];
        }
        const float inv_norm = static_cast<float>(1.0 / std::sqrt(norm2));
        for (float& value : vector) value *= inv_norm;
        if (!scoring_repository.add(id, vector)) return 50;
    }
    std::vector<float> scoring_query(128);
    double scoring_query_norm2 = 0.0;
    for (std::size_t d = 0; d < scoring_query.size(); ++d) {
        scoring_query[d] = std::sin(static_cast<float>((d + 9) * 0.047)) -
                           0.2f * std::cos(static_cast<float>((d + 2) * 0.023));
        scoring_query_norm2 += static_cast<double>(scoring_query[d]) * scoring_query[d];
    }
    const float scoring_query_inv_norm = static_cast<float>(1.0 / std::sqrt(scoring_query_norm2));
    for (float& value : scoring_query) value *= scoring_query_inv_norm;
    const auto prepared_query = scoring_repository.prepareCosineQuery(scoring_query);
    for (std::size_t row = 0; row < scoring_repository.size(); ++row) {
        const std::uint32_t id = scoring_repository.docIdAt(row);
        float by_id = 0.0f, by_row = 0.0f;
        if (!prepared_query.scoreLive(id, by_id) ||
            !prepared_query.scoreLiveAtRow(row, by_row)) return 51;
        const float reference = referenceCosineFromStoredHalf(scoring_repository, id, scoring_query);
        if (std::fabs(by_id - reference) > 1e-7f ||
            std::fabs(by_row - reference) > 1e-7f ||
            std::fabs(scoring_repository.cosine(id, scoring_query) - reference) > 1e-7f) return 52;
    }
    if (!scoring_repository.remove(7)) return 53;
    float deleted_score = 0.0f;
    bool deleted_is_live = true;
    if (prepared_query.scoreLive(7, deleted_score) || deleted_score != 0.0f) return 54;
    const float deleted_including = prepared_query.scoreIncludingDeleted(7, &deleted_is_live);
    if (deleted_is_live ||
        std::fabs(deleted_including - referenceCosineFromStoredHalf(
            scoring_repository, 7, scoring_query, true)) > 1e-7f) return 55;

    std::vector<std::uint32_t> all_scoring_ids;
    all_scoring_ids.reserve(scoring_repository.size());
    for (std::size_t row = 0; row < scoring_repository.size(); ++row)
        all_scoring_ids.push_back(scoring_repository.docIdAt(row));
    std::vector<float> batch_reference_scores;
    scoring_repository.cosineBatch(all_scoring_ids, scoring_query, batch_reference_scores);
    if (batch_reference_scores.size() != all_scoring_ids.size()) return 59;
    for (std::size_t row = 0; row < all_scoring_ids.size(); ++row) {
        const float reference = referenceCosineFromStoredHalf(
            scoring_repository, all_scoring_ids[row], scoring_query);
        if (std::fabs(batch_reference_scores[row] - reference) > 1e-7f) return 60;
    }

    float missing_score = -1.0f;
    if (prepared_query.scoreLive(99999, missing_score) || missing_score != 0.0f ||
        prepared_query.scoreIncludingDeleted(99999) != 0.0f) return 56;

    // Flat top-k order must match a separate reference sort of stored-FP16
    // cosine scores, including the live-document filter.
    std::vector<SearchHit> reference_flat_hits;
    for (std::size_t row = 0; row < scoring_repository.size(); ++row) {
        const std::uint32_t id = scoring_repository.docIdAt(row);
        if (scoring_repository.rawDeleted()[row] != 0) continue;
        reference_flat_hits.push_back({id, referenceCosineFromStoredHalf(
            scoring_repository, id, scoring_query)});
    }
    std::sort(reference_flat_hits.begin(), reference_flat_hits.end(),
              [](const SearchHit& a, const SearchHit& b) {
                  if (a.score != b.score) return a.score > b.score;
                  return a.doc_id < b.doc_id;
              });
    const auto scored_flat_hits = FlatIndex(scoring_repository, false).search(scoring_query, 10);
    if (scored_flat_hits.size() != 10 || reference_flat_hits.size() < 10) return 57;
    for (std::size_t i = 0; i < scored_flat_hits.size(); ++i) {
        if (scored_flat_hits[i].doc_id != reference_flat_hits[i].doc_id ||
            std::fabs(scored_flat_hits[i].score - reference_flat_hits[i].score) > 1e-7f) return 58;
    }

    // P7 regression: force Flat's parallel scan path, validate exact top-k
    // ordering against an exhaustive reference sort, and cover ties/tombstones.
    VectorRepository flat_parallel_repository(4);
    for (std::uint32_t i = 0; i < 9000; ++i) {
        std::vector<float> vector(4);
        if (i < 12) {
            vector = {1.0f, 0.0f, 0.0f, 0.0f};
        } else {
            vector = {
                std::sin(static_cast<float>(i) * 0.013f),
                std::cos(static_cast<float>(i) * 0.017f),
                std::sin(static_cast<float>(i) * 0.071f),
                std::cos(static_cast<float>(i) * 0.029f)};
        }
        if (!flat_parallel_repository.add(i + 1U, vector)) return 65;
    }
    if (!flat_parallel_repository.remove(5)) return 66;
    const std::vector<float> parallel_query{1.0f, 0.0f, 0.0f, 0.0f};
    const auto parallel_scorer = flat_parallel_repository.prepareCosineQuery(parallel_query);
    std::vector<SearchHit> parallel_reference;
    parallel_reference.reserve(flat_parallel_repository.size());
    for (std::size_t row = 0; row < flat_parallel_repository.size(); ++row) {
        float score = 0.0f;
        if (parallel_scorer.scoreLiveAtRow(row, score))
            parallel_reference.push_back({flat_parallel_repository.docIdAt(row), score});
    }
    std::sort(parallel_reference.begin(), parallel_reference.end(),
              [](const SearchHit& a, const SearchHit& b) {
                  if (a.score != b.score) return a.score > b.score;
                  return a.doc_id < b.doc_id;
              });
    const auto parallel_hits = FlatIndex(flat_parallel_repository, false).search(parallel_query, 10);
    if (parallel_hits.size() != 10 || parallel_reference.size() < parallel_hits.size()) return 67;
    for (std::size_t i = 0; i < parallel_hits.size(); ++i) {
        if (parallel_hits[i].doc_id != parallel_reference[i].doc_id ||
            parallel_hits[i].score != parallel_reference[i].score) return 68;
    }

    // Probing all IVF-Flat lists must match exhaustive Flat after deletion,
    // after appending a row to a trained index, and after rebuilding the
    // row cache on load.
    VectorRepository ivf_flat_repository(8);
    for (std::uint32_t i = 0; i < 96; ++i) {
        std::vector<float> vector(8);
        double norm2 = 0.0;
        for (std::size_t d = 0; d < vector.size(); ++d) {
            vector[d] = std::sin(static_cast<float>((i * 23 + d * 7 + 3) * 0.037)) +
                        0.4f * std::cos(static_cast<float>((i * 11 + d * 19 + 1) * 0.021));
            norm2 += static_cast<double>(vector[d]) * vector[d];
        }
        const float inv_norm = static_cast<float>(1.0 / std::sqrt(norm2));
        for (float& value : vector) value *= inv_norm;
        if (!ivf_flat_repository.add(100 + 3 * i, vector)) return 61;
    }
    std::vector<float> ivf_flat_query(8);
    double ivf_flat_qnorm2 = 0.0;
    for (std::size_t d = 0; d < ivf_flat_query.size(); ++d) {
        ivf_flat_query[d] = std::sin(static_cast<float>((d + 5) * 0.19)) +
                             0.25f * std::cos(static_cast<float>((d + 2) * 0.41));
        ivf_flat_qnorm2 += static_cast<double>(ivf_flat_query[d]) * ivf_flat_query[d];
    }
    const float ivf_flat_qinv = static_cast<float>(1.0 / std::sqrt(ivf_flat_qnorm2));
    for (float& value : ivf_flat_query) value *= ivf_flat_qinv;
    IVFIndex ivf_flat_index(ivf_flat_repository, 8, 8, 96, 4);
    if (!ivf_flat_index.train()) return 62;
    auto ivfFlatMatchesExhaustive = [&](const IVFIndex& candidate) {
        const auto expected = FlatIndex(ivf_flat_repository, false).search(ivf_flat_query, 10);
        const auto actual = candidate.search(ivf_flat_query, 10);
        if (actual.size() != expected.size()) return false;
        for (std::size_t i = 0; i < expected.size(); ++i) {
            if (actual[i].doc_id != expected[i].doc_id ||
                std::fabs(actual[i].score - expected[i].score) > 1e-7f) return false;
        }
        return true;
    };
    if (!ivfFlatMatchesExhaustive(ivf_flat_index)) return 63;
    if (!ivf_flat_index.remove(130) || !ivfFlatMatchesExhaustive(ivf_flat_index)) return 64;

    std::vector<float> appended_vector(8);
    double appended_norm2 = 0.0;
    for (std::size_t d = 0; d < appended_vector.size(); ++d) {
        appended_vector[d] = std::cos(static_cast<float>((d + 8) * 0.27)) -
                              0.3f * std::sin(static_cast<float>((d + 1) * 0.13));
        appended_norm2 += static_cast<double>(appended_vector[d]) * appended_vector[d];
    }
    const float appended_inv_norm = static_cast<float>(1.0 / std::sqrt(appended_norm2));
    for (float& value : appended_vector) value *= appended_inv_norm;
    if (!ivf_flat_repository.add(10001, appended_vector) ||
        !ivf_flat_index.add(10001, appended_vector) ||
        !ivfFlatMatchesExhaustive(ivf_flat_index)) return 65;

    const auto ivf_flat_path = (std::filesystem::temp_directory_path() / "mse_cpu_ivfflat_rowcache.idx").string();
    std::filesystem::remove(ivf_flat_path);
    if (!ivf_flat_index.save(ivf_flat_path)) return 66;
    IVFIndex loaded_ivf_flat(ivf_flat_repository, 8, 8, 96, 4);
    if (!loaded_ivf_flat.load(ivf_flat_path) ||
        !ivfFlatMatchesExhaustive(loaded_ivf_flat)) return 67;
    std::filesystem::remove(ivf_flat_path);

    // Exercise the CPU IVF-PQ path explicitly, independent of the
    // engine's GPU setting.
    VectorRepository pq_repository(8);
    for (std::uint32_t i = 1; i <= 64; ++i) {
        std::vector<float> vector(8);
        double norm2 = 0.0;
        for (std::size_t d = 0; d < vector.size(); ++d) {
            vector[d] = std::sin(static_cast<float>((i * 13 + d * 7) * 0.071)) +
                        std::cos(static_cast<float>((i * 5 + d * 11) * 0.037));
            norm2 += static_cast<double>(vector[d]) * vector[d];
        }
        const float inv_norm = static_cast<float>(1.0 / std::sqrt(norm2));
        for (float& value : vector) value *= inv_norm;
        if (!pq_repository.add(i, vector)) return 30;
    }
    std::vector<float> pq_query(8);
    double pq_query_norm2 = 0.0;
    for (std::size_t d = 0; d < pq_query.size(); ++d) {
        pq_query[d] = std::sin(static_cast<float>((d + 1) * 0.29)) +
                       std::cos(static_cast<float>((d + 2) * 0.11));
        pq_query_norm2 += static_cast<double>(pq_query[d]) * pq_query[d];
    }
    const float pq_query_inv_norm = static_cast<float>(1.0 / std::sqrt(pq_query_norm2));
    for (float& value : pq_query) value *= pq_query_inv_norm;

    FlatIndex pq_exact_index(pq_repository, false);
    IVFPQIndex cpu_pq_full(pq_repository, 8, 8, 2, 8, 64, 64, 3, false, 3);
    if (!cpu_pq_full.train()) return 31;
    const auto pq_exact_hits = pq_exact_index.search(pq_query, 10);

    // The shortlist covers this entire fixture, so reranking must match
    // exhaustive cosine. Recheck after loading to catch drift in cached
    // reconstruction norms. Comparing scores also catches errors that happen
    // to leave the order intact.
    FlatPQIndex cpu_flat_pq(pq_repository, 2, 8, 64, 6, 64);
    if (!cpu_flat_pq.train()) return 76;
    const auto flat_pq_hits = cpu_flat_pq.search(pq_query, 10);
    if (flat_pq_hits.size() != pq_exact_hits.size()) return 77;
    for (std::size_t i = 0; i < pq_exact_hits.size(); ++i) {
        if (flat_pq_hits[i].doc_id != pq_exact_hits[i].doc_id ||
            std::fabs(flat_pq_hits[i].score - pq_exact_hits[i].score) > 1e-5f) return 78;
    }
    const auto flat_pq_path = (std::filesystem::temp_directory_path() / "mse_cpu_flatpq_roundtrip.idx").string();
    std::filesystem::remove(flat_pq_path);
    std::filesystem::remove(flat_pq_path + ".codebook");
    if (!cpu_flat_pq.save(flat_pq_path)) return 79;
    FlatPQIndex loaded_flat_pq(pq_repository, 2, 8, 64, 6, 64);
    if (!loaded_flat_pq.load(flat_pq_path)) return 80;
    const auto loaded_flat_pq_hits = loaded_flat_pq.search(pq_query, 10);
    if (loaded_flat_pq_hits.size() != flat_pq_hits.size()) return 81;
    for (std::size_t i = 0; i < flat_pq_hits.size(); ++i) {
        if (loaded_flat_pq_hits[i].doc_id != flat_pq_hits[i].doc_id ||
            std::fabs(loaded_flat_pq_hits[i].score - flat_pq_hits[i].score) > 1e-5f) return 82;
    }
    std::filesystem::remove(flat_pq_path);
    std::filesystem::remove(flat_pq_path + ".codebook");

    const auto pq_full_hits = cpu_pq_full.search(pq_query, 10);
    if (pq_full_hits.size() != pq_exact_hits.size()) return 32;
    for (std::size_t i = 0; i < pq_exact_hits.size(); ++i) {
        if (pq_full_hits[i].doc_id != pq_exact_hits[i].doc_id ||
            std::fabs(pq_full_hits[i].score - pq_exact_hits[i].score) > 1e-5f) return 33;
    }

    // Exercise approximate cosine shortlist + exact reranking, and ensure its
    // returned scores are the repository's exact cosine scores.
    IVFPQIndex cpu_pq_partial(pq_repository, 8, 2, 2, 8, 64, 64, 3, false, 3);
    if (!cpu_pq_partial.train()) return 34;
    const auto pq_partial_hits = cpu_pq_partial.search(pq_query, 10);
    if (pq_partial_hits.empty() || pq_partial_hits.size() > 10) return 35;
    std::vector<std::uint32_t> pq_truth_ids;
    pq_truth_ids.reserve(pq_exact_hits.size());
    for (const auto& hit : pq_exact_hits) pq_truth_ids.push_back(hit.doc_id);
    const double pq_candidate_recall = cpu_pq_partial.candidateRecallAtK(pq_query, pq_truth_ids);
    if (!(pq_candidate_recall >= 0.0 && pq_candidate_recall <= 1.0)) return 43;
    std::unordered_set<std::uint32_t> pq_seen;
    for (std::size_t i = 0; i < pq_partial_hits.size(); ++i) {
        if (!pq_seen.insert(pq_partial_hits[i].doc_id).second) return 36;
        if (std::fabs(pq_partial_hits[i].score -
                      pq_repository.cosine(pq_partial_hits[i].doc_id, pq_query)) > 1e-5f) return 37;
        if (i > 0 && (pq_partial_hits[i - 1].score < pq_partial_hits[i].score ||
            (pq_partial_hits[i - 1].score == pq_partial_hits[i].score &&
             pq_partial_hits[i - 1].doc_id > pq_partial_hits[i].doc_id))) return 38;
    }

    const auto pq_path = (std::filesystem::temp_directory_path() / "mse_cpu_ivfpq_regression.idx").string();
    std::filesystem::remove(pq_path);
    std::filesystem::remove(pq_path + ".codebook");
    if (!cpu_pq_partial.save(pq_path)) return 39;
    IVFPQIndex cpu_pq_loaded(pq_repository, 8, 1, 2, 8, 64, 64, 3, false, 3);
    if (!cpu_pq_loaded.load(pq_path)) return 40;
    const auto pq_loaded_hits = cpu_pq_loaded.search(pq_query, 10);
    if (pq_loaded_hits.size() != pq_partial_hits.size()) return 41;
    for (std::size_t i = 0; i < pq_partial_hits.size(); ++i) {
        if (pq_loaded_hits[i].doc_id != pq_partial_hits[i].doc_id ||
            std::fabs(pq_loaded_hits[i].score - pq_partial_hits[i].score) > 1e-5f) return 42;
    }
    std::filesystem::remove(pq_path);
    std::filesystem::remove(pq_path + ".codebook");

    // Exercise shortlist truncation with more than 256 probed candidates.
    // This is deliberately larger than the tiny test above, where the minimum
    // shortlist contains every candidate and reranking would be exhaustive.
    VectorRepository pq_shortlist_repository(8);
    for (std::uint32_t i = 1; i <= 2048; ++i) {
        std::vector<float> vector(8);
        double norm2 = 0.0;
        for (std::size_t d = 0; d < vector.size(); ++d) {
            vector[d] = std::sin(static_cast<float>((i * 19 + d * 3) * 0.043)) +
                        std::cos(static_cast<float>((i * 7 + d * 17) * 0.029));
            norm2 += static_cast<double>(vector[d]) * vector[d];
        }
        const float inv_norm = static_cast<float>(1.0 / std::sqrt(norm2));
        for (float& value : vector) value *= inv_norm;
        if (!pq_shortlist_repository.add(i, vector)) return 44;
    }
    std::vector<float> shortlist_query(8);
    double shortlist_query_norm2 = 0.0;
    for (std::size_t d = 0; d < shortlist_query.size(); ++d) {
        shortlist_query[d] = std::sin(static_cast<float>((d + 4) * 0.23)) +
                             std::cos(static_cast<float>((d + 3) * 0.17));
        shortlist_query_norm2 += static_cast<double>(shortlist_query[d]) * shortlist_query[d];
    }
    const float shortlist_inv_norm = static_cast<float>(1.0 / std::sqrt(shortlist_query_norm2));
    for (float& value : shortlist_query) value *= shortlist_inv_norm;
    IVFPQIndex cpu_pq_shortlist(pq_shortlist_repository, 4, 3, 2, 16, 2048, 1024, 3, false, 8);
    if (!cpu_pq_shortlist.train()) return 45;
    const auto shortlist_hits = cpu_pq_shortlist.search(shortlist_query, 10);
    if (shortlist_hits.size() != 10) return 46;
    std::unordered_set<std::uint32_t> shortlist_seen;
    for (std::size_t i = 0; i < shortlist_hits.size(); ++i) {
        if (!shortlist_seen.insert(shortlist_hits[i].doc_id).second) return 47;
        if (std::fabs(shortlist_hits[i].score -
                      pq_shortlist_repository.cosine(shortlist_hits[i].doc_id, shortlist_query)) > 1e-5f) return 48;
        if (i > 0 && (shortlist_hits[i - 1].score < shortlist_hits[i].score ||
            (shortlist_hits[i - 1].score == shortlist_hits[i].score &&
             shortlist_hits[i - 1].doc_id > shortlist_hits[i].doc_id))) return 49;
    }
    const auto shortlist_truth = FlatIndex(pq_shortlist_repository, false).search(shortlist_query, 10);
    std::vector<std::uint32_t> shortlist_truth_ids;
    shortlist_truth_ids.reserve(shortlist_truth.size());
    for (const auto& hit : shortlist_truth) shortlist_truth_ids.push_back(hit.doc_id);
    const double shortlist_candidate_recall =
        cpu_pq_shortlist.candidateRecallAtK(shortlist_query, shortlist_truth_ids);
    if (!(shortlist_candidate_recall >= 0.0 && shortlist_candidate_recall <= 1.0)) return 50;

    SearchConfig cfg;
    cfg.ivf_nlist = 4;
    cfg.ivf_nprobe = 2;
    cfg.pq_m = 2;
    cfg.pq_ks = 4;
    cfg.pq_train_samples = 32;
    cfg.ivf_train_samples = 64;
    cfg.pq_kmeans_iterations = 2;
    cfg.ivf_kmeans_iterations = 2;

    SearchEngine engine(cfg);
    for (std::uint32_t i = 1; i <= 32; ++i) {
        std::vector<std::string> words = {"cuda", "gpu", i % 2 ? "search" : "retrieval", "engine"};
        if (!engine.addDocument(i, "https://example.org/" + std::to_string(i), words)) return 2;
        std::vector<float> v(8, 0.0f);
        v[i % 8] = 1.0f;
        v[(i + 1) % 8] = 0.5f;
        if (!engine.addEmbedding(i, v)) return 3;
    }

    PageRankGraph graph;
    for (std::uint32_t i = 1; i <= 32; ++i) graph.addNode(i);
    for (std::uint32_t i = 1; i < 32; ++i) graph.addEdge(i, i + 1);
    graph.calculate(10, 0.85);

    if (!engine.trainIndexes()) return 4;
    const auto results = engine.search({"cuda", "search"}, std::vector<float>{1,0,0,0,0,0,0,0}, graph, 5);
    if (results.empty()) return 5;
    if (!engine.removeDocument(32)) return 23;

    const std::string dir = "smoke_state";
    std::filesystem::remove_all(dir);
    if (!engine.saveState(dir + "/engine")) return 6;
    if (!graph.save(dir + "/pagerank.bin")) return 7;

    SearchEngine loaded(cfg);
    PageRankGraph loadedGraph;
    if (!loaded.loadState(dir + "/engine")) return 8;
    if (!loadedGraph.load(dir + "/pagerank.bin")) return 9;
    if (loaded.documentCount() != engine.documentCount()) return 10;

    std::filesystem::remove_all(dir);
    std::cout << "smoke_test: PASS\n";
    return 0;
}
