#include "vector/hnsw_index.hpp"
#include "add_transaction.hpp"
#include "common/binary_io.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <queue>
#include <unordered_set>

namespace mse {

HNSWIndex::HNSWIndex(VectorRepository& repository,
                     std::size_t m,
                     std::size_t ef_construction,
                     std::size_t ef_search)
    : repository_(repository), M_(std::max<std::size_t>(2, m)),
      ef_construction_(std::max<std::size_t>(8, ef_construction)),
      ef_search_(std::max<std::size_t>(8, ef_search)) {}

int HNSWIndex::randomLevel() {
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng_);
    if (r <= 0.0f) r = std::numeric_limits<float>::min();
    const float mult = 1.0f / std::log(static_cast<float>(M_));
    return static_cast<int>(-std::log(r) * mult);
}

bool HNSWIndex::setEfSearch(std::size_t ef) {
    if (ef < 8) return false;
    ef_search_ = ef;
    return true;
}

float HNSWIndex::similarity(std::uint32_t a, std::uint32_t b) const {
    std::vector<float> va, vb;
    repository_.copyVector(a, va);
    repository_.copyVector(b, vb);
    if (va.empty() || vb.empty()) return -1.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < va.size(); ++i) {
        dot += static_cast<double>(va[i]) * vb[i];
        na += static_cast<double>(va[i]) * va[i];
        nb += static_cast<double>(vb[i]) * vb[i];
    }
    if (na <= 0.0 || nb <= 0.0) return -1.0f;
    return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

void HNSWIndex::prune(std::uint32_t id, int layer) {
    auto it = nodes_.find(id);
    if (it == nodes_.end() || layer < 0 ||
        layer >= static_cast<int>(it->second.neighbors.size())) return;

    auto scoreIt = neighbor_scores_.find(id);
    const auto cacheIsAligned = [&]() {
        return scoreIt != neighbor_scores_.end() &&
               scoreIt->second.size() == it->second.neighbors.size() &&
               scoreIt->second[static_cast<std::size_t>(layer)].size() ==
                   it->second.neighbors[static_cast<std::size_t>(layer)].size();
    };
    if (!cacheIsAligned()) {
        ensureNeighborScores(id);
        it = nodes_.find(id);
        scoreIt = neighbor_scores_.find(id);
        if (it == nodes_.end() || !cacheIsAligned()) return;
    }

    auto& list = it->second.neighbors[static_cast<std::size_t>(layer)];
    auto& scores = scoreIt->second[static_cast<std::size_t>(layer)];
    // connect() prevents duplicates and self-links; load() rejects them and
    // validates every neighbor ID. Therefore the hot prune path needs no
    // temporary hash set or repeated graph-membership lookups.
    const std::size_t cap = layer == 0 ? 2 * M_ : M_;
    if (list.size() <= cap) return;

    struct RankedNeighbor {
        float score;
        std::uint32_t id;
    };
    const auto better = [](const RankedNeighbor& a, const RankedNeighbor& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.id < b.id;
    };

    // Degree is normally at most 2*M+1 (33 for the default M=16). A small
    // stack buffer avoids a heap allocation on every high-degree prune.
    std::array<RankedNeighbor, 128> local{};
    std::vector<RankedNeighbor> overflow;
    RankedNeighbor* ranked = local.data();
    if (list.size() > local.size()) {
        overflow.reserve(list.size());
        for (std::size_t i = 0; i < list.size(); ++i) overflow.push_back({scores[i], list[i]});
        ranked = overflow.data();
    } else {
        for (std::size_t i = 0; i < list.size(); ++i) local[i] = {scores[i], list[i]};
    }
    std::sort(ranked, ranked + list.size(), better);
    std::vector<SearchHit> candidates;
    candidates.reserve(list.size());
    for (std::size_t i = 0; i < list.size(); ++i)
        candidates.push_back({ranked[i].id, ranked[i].score});
    const auto selected = diverseNeighbors(candidates, cap);
    list.resize(cap);
    scores.resize(cap);
    for (std::size_t i = 0; i < cap; ++i) {
        list[i] = selected[i].doc_id;
        scores[i] = selected[i].score;
    }
}

std::vector<SearchHit> HNSWIndex::diverseNeighbors(
    const std::vector<SearchHit>& ranked, std::size_t limit) const {
    // Retaining only the nearest edges erases useful routes between clusters.
    // Prefer a neighbor if none of the already selected neighbors is closer to
    // it than the source is, then fill any spare degree from rejected entries.
    std::vector<SearchHit> selected, rejected;
    selected.reserve(std::min(limit, ranked.size()));
    std::vector<float> vector;
    for (const auto& candidate : ranked) {
        if (selected.size() == limit) break;
        repository_.copyVector(candidate.doc_id, vector);
        const auto scorer = repository_.prepareCosineQuery(vector);
        bool diverse = !vector.empty();
        for (const auto& accepted : selected) {
            if (scorer.scoreIncludingDeleted(accepted.doc_id) > candidate.score) {
                diverse = false;
                break;
            }
        }
        if (diverse) selected.push_back(candidate);
        else rejected.push_back(candidate);
    }
    for (const auto& candidate : rejected) {
        if (selected.size() == limit) break;
        selected.push_back(candidate);
    }
    return selected;
}

void HNSWIndex::connect(std::uint32_t a, std::uint32_t b, int layer, float similarity,
                        AddTransaction* transaction) {
    if (a == b) return;
    auto ia = nodes_.find(a), ib = nodes_.find(b);
    if (ia == nodes_.end() || ib == nodes_.end()) return;
    if (layer < 0 || layer >= static_cast<int>(ia->second.neighbors.size()) ||
        layer >= static_cast<int>(ib->second.neighbors.size())) return;

    if (transaction) {
        // a is the newly inserted node. Pruning b can change this level;
        // lazy score reconstruction can change every level of its cache.
        auto& edges = ib->second.neighbors[layer];
        transaction->record([&edges, saved = edges]() mutable noexcept { edges.swap(saved); });
        const auto cache = neighbor_scores_.find(b);
        if (cache == neighbor_scores_.end()) {
            transaction->record([this, b]() noexcept { neighbor_scores_.erase(b); });
        } else {
            auto& scores = cache->second;
            transaction->record([&scores, saved = scores]() mutable noexcept { scores.swap(saved); });
        }
    }
    const auto cacheAligned = [&](std::uint32_t id, const Node& node) {
        const auto cached = neighbor_scores_.find(id);
        return cached != neighbor_scores_.end() &&
               cached->second.size() == node.neighbors.size() &&
               cached->second[static_cast<std::size_t>(layer)].size() ==
                   node.neighbors[static_cast<std::size_t>(layer)].size();
    };
    if (!cacheAligned(a, ia->second)) ensureNeighborScores(a);
    if (!cacheAligned(b, ib->second)) ensureNeighborScores(b);
    // ensureNeighborScores() may insert into and rehash neighbor_scores_, so
    // acquire both iterators only after all lazy insertions have completed.
    auto scoresA = neighbor_scores_.find(a);
    auto scoresB = neighbor_scores_.find(b);
    if (scoresA == neighbor_scores_.end() || scoresB == neighbor_scores_.end() ||
        scoresA->second.size() != ia->second.neighbors.size() ||
        scoresB->second.size() != ib->second.neighbors.size()) return;
    auto& al = ia->second.neighbors[layer];
    auto& bl = ib->second.neighbors[layer];
    auto& as = scoresA->second[layer];
    auto& bs = scoresB->second[layer];
    const auto addOrUpdate = [](std::vector<std::uint32_t>& ids,
                                std::vector<float>& scores,
                                std::uint32_t neighbor,
                                float score) {
        const auto found = std::find(ids.begin(), ids.end(), neighbor);
        if (found == ids.end()) {
            ids.push_back(neighbor);
            scores.push_back(score);
        } else {
            const auto index = static_cast<std::size_t>(found - ids.begin());
            if (scores.size() < ids.size()) scores.resize(ids.size(), 0.0f);
            scores[index] = score;
        }
    };
    addOrUpdate(al, as, b, similarity);
    addOrUpdate(bl, bs, a, similarity);
    prune(a, layer);
    prune(b, layer);
}

void HNSWIndex::ensureNeighborScores(std::uint32_t doc_id) {
    auto it = nodes_.find(doc_id);
    if (it == nodes_.end()) return;
    Node& node = it->second;
    auto inserted = neighbor_scores_.try_emplace(doc_id);
    auto& cached = inserted.first->second;
    if (inserted.second || cached.size() != node.neighbors.size()) {
        cached.resize(node.neighbors.size());
    }

    bool aligned = true;
    for (std::size_t layer = 0; layer < node.neighbors.size(); ++layer) {
        if (cached[layer].size() != node.neighbors[layer].size()) {
            aligned = false;
            break;
        }
    }
    if (aligned) return;

    for (std::size_t layer = 0; layer < node.neighbors.size(); ++layer) {
        cached[layer].assign(node.neighbors[layer].size(), 0.0f);
    }

    std::vector<float> source;
    repository_.copyVector(doc_id, source);
    if (source.empty()) return;
    const auto scorer = repository_.prepareCosineQuery(source);
    for (std::size_t layer = 0; layer < node.neighbors.size(); ++layer) {
        const auto& ids = node.neighbors[layer];
        auto& scores = cached[layer];
        for (std::size_t i = 0; i < ids.size(); ++i) {
            scores[i] = scorer.scoreIncludingDeleted(ids[i]);
        }
    }
}

std::vector<SearchHit> HNSWIndex::searchLayerPrepared(const std::vector<float>& query,
                                              const VectorRepository::CosineQuery& scorer,
                                              std::uint32_t entry,
                                              int layer,
                                              std::size_t ef,
                                              bool reserve_query_workspace) const {
    if (query.empty() || entry == 0 || ef == 0) return {};
    auto entry_it = nodes_.find(entry);
    if (entry_it == nodes_.end() || layer < 0 ||
        layer >= static_cast<int>(entry_it->second.neighbors.size())) return {};

    using ScoredId = std::pair<float, std::uint32_t>;
    // Query traversal reserves heap storage up front to avoid repeated growth.
    // During construction, let the heaps grow on demand so each traversal
    // allocates only what it uses.
    std::vector<ScoredId> candidateStorage;
    std::vector<ScoredId> bestStorage;
    if (reserve_query_workspace) {
        candidateStorage.reserve(std::max<std::size_t>(ef * 4 + 16, 512));
        bestStorage.reserve(ef + 1);
    }
    std::priority_queue<ScoredId, std::vector<ScoredId>, std::less<ScoredId>> candidates(
        std::less<ScoredId>{}, std::move(candidateStorage));
    std::priority_queue<ScoredId, std::vector<ScoredId>, std::greater<ScoredId>> best(
        std::greater<ScoredId>{}, std::move(bestStorage));
    // Rows are dense even when document IDs are sparse. Reuse one stamp table
    // per calling thread instead of allocating a hash node for every visited
    // neighbor on every query/insertion. No mutable index state is shared.
    struct Visits {
        std::vector<std::uint32_t> stamps;
        std::uint32_t epoch = 0;
    };
    static thread_local Visits visited;
    if (visited.stamps.size() < repository_.size())
        visited.stamps.resize(repository_.size(), 0);
    if (++visited.epoch == 0) {
        std::fill(visited.stamps.begin(), visited.stamps.end(), 0);
        ++visited.epoch;
    }
    const auto visit = [&](std::size_t row) {
        if (row >= repository_.size() || visited.stamps[row] == visited.epoch) return false;
        visited.stamps[row] = visited.epoch;
        return true;
    };

    bool entryLive = false;
    const float entryScore = scorer.scoreIncludingDeleted(entry, &entryLive);
    candidates.push({entryScore, entry});
    if (entryLive) best.push({entryScore, entry});
    visit(repository_.rowOf(entry));

    while (!candidates.empty()) {
        const auto [score, id] = candidates.top();
        candidates.pop();
        const bool live = repository_.contains(id);
        // Deleted nodes remain navigable even when their score is below the
        // retained live set; traversing them preserves paths through tombstones.
        if (live && best.size() >= ef && score < best.top().first) continue;

        const auto it = nodes_.find(id);
        if (it == nodes_.end() || layer >= static_cast<int>(it->second.neighbors.size())) continue;
        for (const std::uint32_t neighborId : it->second.neighbors[layer]) {
            const std::size_t neighborRow = repository_.rowOf(neighborId);
            if (!visit(neighborRow)) continue;
            // Load validates adjacency IDs, and connect() links only existing nodes.
            // That invariant lets traversal skip a separate graph lookup.
            // The prepared scorer returns cosine and liveness in one
            // repository lookup.
            bool neighborLive = false;
            const float neighborScore = scorer.scoreIncludingDeletedAtRow(neighborRow, &neighborLive);
            if (!neighborLive) {
                candidates.push({neighborScore, neighborId});
            } else if (best.size() < ef || neighborScore > best.top().first) {
                candidates.push({neighborScore, neighborId});
                best.push({neighborScore, neighborId});
                if (best.size() > ef) best.pop();
            }
        }
    }

    std::vector<SearchHit> result;
    result.reserve(best.size());
    while (!best.empty()) {
        result.push_back({best.top().second, best.top().first});
        best.pop();
    }
    std::sort(result.begin(), result.end(), [](const SearchHit& a, const SearchHit& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.doc_id < b.doc_id;
    });
    return result;
}

bool HNSWIndex::add(std::uint32_t doc_id, const std::vector<float>& vector) {
    return insertNode(doc_id, vector, nullptr);
}

bool HNSWIndex::insertNode(std::uint32_t doc_id, const std::vector<float>& vector,
                           AddTransaction* transaction) {
    if (!repository_.contains(doc_id)) return false;
    if (nodes_.find(doc_id) != nodes_.end()) return false;

    if (transaction) {
        // HNS2 serializes map iteration order. Erasing a node after a rehash
        // cannot restore those bytes. Keep the original table until commit at
        // growth boundaries; ordinary insertions only journal touched edges.
        const double capacity = nodes_.bucket_count() * static_cast<double>(nodes_.max_load_factor());
        if (!nodes_.empty() && nodes_.size() + 1 > capacity) {
            auto original = std::make_shared<decltype(nodes_)>(nodes_);
            transaction->record([this, original]() noexcept { nodes_.swap(*original); });
            nodes_.swap(*original);
        }
        transaction->record([this, doc_id, rng = rng_, entry = entry_point_,
                             level = max_level_]() noexcept {
            nodes_.erase(doc_id);
            neighbor_scores_.erase(doc_id);
            rng_ = rng;
            entry_point_ = entry;
            max_level_ = level;
        });
    }
    const int new_level = randomLevel();
    Node node;
    node.doc_id = doc_id;
    node.level = new_level;
    node.neighbors.resize(static_cast<std::size_t>(new_level + 1));
    nodes_.emplace(doc_id, std::move(node));
    neighbor_scores_[doc_id].resize(static_cast<std::size_t>(new_level + 1));

    if (entry_point_ == 0) {
        entry_point_ = doc_id;
        max_level_ = new_level;
        return true;
    }

    const int old_max_level = max_level_;
    std::uint32_t current = entry_point_;
    // Prepare once per inserted vector: graph search may score thousands of
    // neighbors, and the query norm is invariant for the whole insertion.
    const auto scorer = repository_.prepareCosineQuery(vector);
    float current_best = scorer.scoreIncludingDeleted(current);

    // Greedy descent through layers above the new node.
    for (int layer = old_max_level; layer > new_level; --layer) {
        bool changed = true;
        while (changed) {
            changed = false;
            const auto it = nodes_.find(current);
            if (it == nodes_.end() || layer >= static_cast<int>(it->second.neighbors.size())) break;
            for (const auto n : it->second.neighbors[layer]) {
                const float score = scorer.scoreIncludingDeleted(n);
                if (score > current_best) {
                    current_best = score;
                    current = n;
                    changed = true;
                }
            }
        }
    }

    const int connect_high = std::min(new_level, old_max_level);
    std::vector<float> stored_vector;
    repository_.copyVector(doc_id, stored_vector);
    if (stored_vector.empty()) {
        nodes_.erase(doc_id);
        neighbor_scores_.erase(doc_id);
        return false;
    }
    const auto edgeScorer = repository_.prepareCosineQuery(stored_vector);
    for (int layer = connect_high; layer >= 0; --layer) {
        const std::size_t ef = std::min(ef_construction_, nodes_.size());
        const auto candidates = searchLayerPrepared(vector, scorer, current, layer, ef);
        const auto neighbors = diverseNeighbors(candidates, M_);
        for (const auto& neighbor : neighbors) {
            const float edgeSimilarity = edgeScorer.scoreIncludingDeleted(neighbor.doc_id);
            connect(doc_id, neighbor.doc_id, layer, edgeSimilarity, transaction);
        }
        if (!candidates.empty()) current = candidates.front().doc_id;
    }

    if (new_level > old_max_level) {
        entry_point_ = doc_id;
        max_level_ = new_level;
    }
    return true;
}

bool HNSWIndex::remove(std::uint32_t doc_id) {
    if (!repository_.remove(doc_id)) return false;
    // Tombstone is retained; neighbor references remain safe and are filtered on search.
    return true;
}

std::vector<SearchHit> HNSWIndex::search(const std::vector<float>& query, std::size_t top_k) const {
    if (query.empty() || top_k == 0 || entry_point_ == 0 || nodes_.empty()) return {};
    if (query.size() != repository_.dimensions() ||
        !std::all_of(query.begin(), query.end(), [](float x) { return std::isfinite(x); })) return {};
    auto entry_it = nodes_.find(entry_point_);
    if (entry_it == nodes_.end()) return {};

    std::uint32_t current = entry_point_;
    const auto scorer = repository_.prepareCosineQuery(query);
    float current_best = scorer.scoreIncludingDeleted(current);
    for (int layer = max_level_; layer >= 1; --layer) {
        bool changed = true;
        while (changed) {
            changed = false;
            auto it = nodes_.find(current);
            if (it == nodes_.end() || layer >= static_cast<int>(it->second.neighbors.size())) break;
            for (const auto n : it->second.neighbors[layer]) {
                const float s = scorer.scoreIncludingDeleted(n);
                if (s > current_best) {
                    current = n;
                    current_best = s;
                    changed = true;
                }
            }
        }
    }

    const std::size_t ef = std::max(top_k, ef_search_);
    auto result = searchLayerPrepared(query, scorer, current, 0, ef, true);
    result.erase(std::remove_if(result.begin(), result.end(), [&](const SearchHit& h) {
        return !repository_.contains(h.doc_id);
    }), result.end());
    if (result.size() > top_k) result.resize(top_k);
    return result;
}

bool HNSWIndex::buildFromRepository() {
    nodes_.clear();
    neighbor_scores_.clear();
    neighbor_scores_.rehash(0);
    entry_point_ = 0;
    max_level_ = -1;
    for (std::size_t i = 0; i < repository_.size(); ++i) {
        const auto id = repository_.docIdAt(i);
        if (repository_.contains(id)) {
            std::vector<float> v;
            repository_.copyVector(id, v);
            if (!v.empty() && !add(id, v)) return false;
        }
    }
    // Search uses IDs only. Release all edge-score caches after batch build;
    // future incremental inserts populate them lazily only for touched nodes.
    neighbor_scores_.clear();
    neighbor_scores_.rehash(0);
    return true;
}

bool HNSWIndex::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    BinaryWriter w(out);
    const std::uint32_t magic = 0x484E5332u; // HNS2
    if (!w.write(magic)) return false;
    const std::uint64_t n = nodes_.size();
    if (!w.write(M_) || !w.write(ef_construction_) || !w.write(ef_search_) ||
        !w.write(entry_point_) || !w.write(max_level_) || !w.write(n)) return false;
    for (const auto& kv : nodes_) {
        if (!w.write(kv.first) || !w.write(kv.second.level)) return false;
        const std::uint64_t levels = kv.second.neighbors.size();
        if (!w.write(levels)) return false;
        for (const auto& list : kv.second.neighbors) {
            const std::uint64_t m = list.size();
            if (!w.write(m)) return false;
            for (auto id : list) if (!w.write(id)) return false;
        }
    }
    return static_cast<bool>(out);
}

bool HNSWIndex::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    BinaryReader r(in);
    std::uint32_t magic = 0;
    std::size_t m = 0, efc = 0, efs = 0;
    std::uint32_t entry = 0;
    int max_level = -1;
    std::uint64_t n = 0;
    if (!r.read(magic) || magic != 0x484E5332u || !r.read(m) || !r.read(efc) || !r.read(efs) ||
        !r.read(entry) || !r.read(max_level) || !r.read(n)) return false;
    if (n > repository_.size() || m < 2 || m > 65536 || efc > 10000000 || efs > 10000000 ||
        max_level < -1 || max_level > 64 || !r.hasElements(n, 16)) return false;

    std::unordered_map<std::uint32_t, Node> loaded;
    loaded.reserve(static_cast<std::size_t>(n));
    for (std::uint64_t i = 0; i < n; ++i) {
        std::uint32_t id = 0;
        int level = 0;
        std::uint64_t levels = 0;
        if (!r.read(id) || !r.read(level) || !r.read(levels) || id == 0 || level < 0 || level > 64 ||
            level > max_level || levels != static_cast<std::uint64_t>(level) + 1 || !r.hasElements(levels, 8)) return false;
        Node node;
        node.doc_id = id;
        node.level = level;
        node.neighbors.resize(static_cast<std::size_t>(levels));
        for (std::size_t layer = 0; layer < node.neighbors.size(); ++layer) {
            auto& list = node.neighbors[layer];
            std::uint64_t sz = 0;
            if (!r.read(sz) || sz > m * 4 + 1024 || !r.hasElements(sz, 4)) return false;
            list.resize(static_cast<std::size_t>(sz));
            std::unordered_set<std::uint32_t> unique_neighbors;
            unique_neighbors.reserve(list.size());
            for (auto& neighbor : list) {
                if (!r.read(neighbor) || neighbor == 0 || neighbor == id ||
                    !unique_neighbors.insert(neighbor).second) return false;
            }
        }
        if (!loaded.emplace(id, std::move(node)).second) return false;
    }
    for (const auto& kv : loaded) {
        if (!repository_.containsStored(kv.first)) return false;
        for (std::size_t layer=0; layer<kv.second.neighbors.size(); ++layer)
            for (auto n_id : kv.second.neighbors[layer]) {
                const auto found=loaded.find(n_id);
                if (found==loaded.end() || found->second.level < static_cast<int>(layer)) return false;
            }
    }
    if ((entry == 0 && !loaded.empty()) ||
        (entry != 0 && loaded.find(entry) == loaded.end())) return false;
    if ((entry != 0 && loaded.at(entry).level != max_level) ||
        (entry == 0 && max_level != -1) || in.peek() != std::char_traits<char>::eof()) return false;

    M_ = std::max<std::size_t>(2, m);
    ef_construction_ = std::max<std::size_t>(8, efc);
    ef_search_ = std::max<std::size_t>(8, efs);
    entry_point_ = entry;
    max_level_ = max_level;
    neighbor_scores_.clear();
    neighbor_scores_.rehash(0);
    nodes_.swap(loaded);
    return true;
}

} // namespace mse
