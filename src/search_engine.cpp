#include "search_engine.hpp"
#include "gpu/cuda_backend.hpp"
#include "common/binary_io.hpp"
#include "common/snapshot_integrity.hpp"
#include "common/snapshot_publication.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <unordered_set>
#include <chrono>

namespace mse {

SearchEngine::SearchEngine(const SearchConfig& config)
    : config_(config),
      bm25_(1.2f, 0.75f, 0.0f),
      ann_(std::make_unique<ANNManager>(config_)),
      fusion_(config_.rrf_k, config_.page_rank_weight,config_.fixed_lexical_weight) {}

bool SearchEngine::addDocument(std::uint32_t doc_id,
                               const std::string& url,
                               const std::vector<std::string>& tokens) {
    if (doc_id == 0 || url.empty() || tokens.empty()) return false;
    std::unique_lock<std::shared_mutex> lock(mutex_);
    if (urls_.find(doc_id) != urls_.end()) return false;
    if (!bm25_.addDocument(doc_id, tokens)) return false;
    urls_.emplace(doc_id, url);
    current_id_ = std::max(current_id_, doc_id);
    return true;
}

bool SearchEngine::addEmbedding(std::uint32_t doc_id, const std::vector<float>& embedding) {
    if (doc_id == 0 || embedding.empty()) return false;
    std::unique_lock<std::shared_mutex> lock(mutex_);
    if (urls_.find(doc_id) == urls_.end()) return false;
    return ann_->add(doc_id, embedding);
}

bool SearchEngine::removeDocument(std::uint32_t doc_id) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    auto it = urls_.find(doc_id);
    if (it == urls_.end()) return false;
    if (!bm25_.removeDocument(doc_id)) return false;
    ann_->remove(doc_id);
    urls_.erase(it);
    return true;
}

std::vector<SearchResult> SearchEngine::search(const std::vector<std::string>& query_tokens,
                                               const std::vector<float>& query_embedding,
                                               const PageRankGraph& web,
                                               std::size_t top_k, SearchTimings* timings,
                                               SearchExecution* execution) const {
    using Clock=std::chrono::steady_clock;
    const auto elapsed=[](Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();};
    if(timings)*timings={};
    if (query_tokens.empty() || top_k == 0) return {};
    if (config_.explicit_candidate_budgets && (top_k>200 || config_.lexical_top_k>4096 || config_.semantic_top_k>4096 ||
        config_.fusion_top_k>8192 || config_.rerank_top_k>4096)) return {};
    std::shared_lock<std::shared_mutex> lock(mutex_);

    const auto semantic_scorer = ann_->repository().prepareCosineQuery(query_embedding);
    const std::size_t lexical_k = config_.explicit_candidate_budgets ? config_.lexical_top_k : std::max(config_.lexical_top_k, top_k * 8);
    auto phase=Clock::now();
    const auto lexical = bm25_.search(query_tokens, lexical_k);
    if(timings){timings->bm25_ms=elapsed(phase);timings->lexical_candidates=lexical.size();}
    std::vector<SearchHit> semantic;
    phase=Clock::now();
    if (!query_embedding.empty()) {
        semantic = ann_->search(query_embedding, config_.explicit_candidate_budgets ? config_.semantic_top_k : std::max(config_.semantic_top_k, top_k * 8), execution);
        if (execution && execution->rejected()) return {};
    }

    if(timings){timings->ann_ms=elapsed(phase);timings->semantic_candidates=semantic.size();}
    phase=Clock::now();

    std::size_t found_terms = 0;
    double idf_sum = 0.0;
    for (const auto& q : query_tokens) {
        const double idf = bm25_.termIdf(q);
        if (idf > 0.0) { ++found_terms; idf_sum += idf; }
    }
    std::unordered_map<std::uint32_t, double> pr;
    pr.reserve(lexical.size() + semantic.size() + 1);
    std::unordered_set<std::uint32_t> ids;
    ids.reserve(lexical.size() + semantic.size() + 1);
    for (const auto& h : lexical) ids.insert(h.doc_id);
    for (const auto& h : semantic) ids.insert(h.doc_id);
    for (const auto id : ids) pr.emplace(id, web.score(id));

    FusionInput fi;
    fi.lexical = lexical;
    fi.semantic = semantic;
    fi.lexical_coverage = static_cast<float>(found_terms) / query_tokens.size();
    fi.average_query_idf = found_terms == 0 ? 0.0f : static_cast<float>(idf_sum / found_terms);
    fi.semantic_confidence = query_embedding.empty() ? 0.0f : 1.0f;

    auto fused = fusion_.fuse(fi, pr, config_.explicit_candidate_budgets ? config_.fusion_top_k : std::max(top_k * 4, config_.rerank_top_k));
    if(timings){timings->fusion_ms=elapsed(phase);timings->fused_candidates=fused.size();}
    phase=Clock::now();

    if (config_.use_rerank && !query_embedding.empty() && !fused.empty()) {
        const std::size_t rerank_n = std::min(config_.rerank_top_k, fused.size());
        std::vector<std::pair<std::uint32_t, float>> semantic_scores;
        semantic_scores.reserve(rerank_n);
        for (std::size_t i = 0; i < rerank_n; ++i) {
            float s = 0.0f;
            semantic_scorer.scoreLive(fused[i].doc_id, s);
            semantic_scores.push_back({fused[i].doc_id, s});
        }
        for (std::size_t i = 0; i < rerank_n; ++i) {
            // Legacy blend: cosine can dominate the smaller raw RRF terms.
            // The validated CPU application disables it except for explicit ablations.
            fused[i].score = 0.82f * fused[i].score + 0.18f * std::max(-1.0f, std::min(1.0f, semantic_scores[i].second));
        }
        std::sort(fused.begin(), fused.end(), [](const SearchHit& a, const SearchHit& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.doc_id < b.doc_id;
        });
    }

    if(timings)timings->rerank_ms=elapsed(phase);
    if (fused.size() > top_k) fused.resize(top_k);
    std::vector<SearchResult> out;
    out.reserve(fused.size());
    for (const auto& h : fused) {
        auto it = urls_.find(h.doc_id);
        if (it == urls_.end()) continue;
        SearchResult r;
        r.document = {h.doc_id, it->second};
        r.score = h.score;
        float semantic_score = 0.0f;
        if (!query_embedding.empty()) semantic_scorer.scoreLive(h.doc_id, semantic_score);
        r.semantic_score = semantic_score;
        r.page_rank = web.score(h.doc_id);
        out.push_back(std::move(r));
    }
    return out;
}

std::vector<SearchHit> SearchEngine::exactSemanticSearch(const std::vector<float>& query, std::size_t top_k) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return ann_->exactSearch(query, top_k);
}

bool SearchEngine::trainIndexes() {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    return ann_->trainCompressedIndexes();
}

bool SearchEngine::rebuildIndexes() {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    return ann_->rebuildAllIndexes();
}

std::size_t SearchEngine::documentCount() const noexcept {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return urls_.size();
}

std::size_t SearchEngine::semanticDocumentCount() const noexcept {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    const auto& repository=ann_->repository();
    return static_cast<std::size_t>(std::count(repository.rawDeleted().begin(),repository.rawDeleted().end(),std::uint8_t{0}));
}

std::uint32_t SearchEngine::maxDocumentId() const noexcept {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return current_id_;
}

bool SearchEngine::cudaAvailable() const noexcept {
    return CudaBackend::available();
}

std::size_t SearchEngine::embeddingDimensions() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return ann_->repository().dimensions();
}

bool SearchEngine::initializeEmptyEmbeddingStore(std::size_t dimensions) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    auto& repository = ann_->repository();
    return dimensions > 0 && repository.size() == 0 && repository.setDimensions(dimensions);
}

SearchEngine::SemanticComparison SearchEngine::compareSemanticSearch(
    const std::vector<float>& query, std::size_t top_k, SearchExecution& execution) const {
    // Both sides of a recall measurement must see the same loaded generation.
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return {ann_->exactSearch(query, top_k), ann_->search(query, top_k, &execution)};
}

bool SearchEngine::saveDocuments(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    BinaryWriter w(out);
    const std::uint32_t magic = 0x444F4333u; // DOC3 requires generation.manifest
    const std::uint64_t n = urls_.size();
    if (!w.write(magic) || !w.write(current_id_) || !w.write(n)) return false;
    for (const auto& kv : urls_) if (!w.write(kv.first) || !w.writeString(kv.second)) return false;
    return static_cast<bool>(out);
}

bool SearchEngine::loadDocuments(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    BinaryReader r(in);
    std::uint32_t magic = 0, current = 0;
    std::uint64_t n = 0;
    if (!r.read(magic) || (magic != 0x444F4332u && magic != 0x444F4333u) || !r.read(current) || !r.read(n) || n > 100000000ULL || !r.hasElements(n, 13)) return false;
    std::unordered_map<std::uint32_t, std::string> loaded;
    loaded.reserve(static_cast<std::size_t>(n * 1.3) + 1);
    for (std::uint64_t i = 0; i < n; ++i) {
        std::uint32_t id = 0; std::string url;
        if (!r.read(id) || id == 0 || !r.readString(url) || url.empty() || !loaded.emplace(id, std::move(url)).second) return false;
    }
    if (in.peek() != std::char_traits<char>::eof()) return false;
    for (const auto& kv : loaded) if (kv.first > current) return false;
    std::unique_lock<std::shared_mutex> lock(mutex_);
    urls_.swap(loaded);
    current_id_ = current;
    return true;
}

bool SearchEngine::saveState(const std::string& directory,std::string* error) const {
    if(error)error->clear();
    std::shared_lock<std::shared_mutex> lock(mutex_);
    // Generations are immutable: publish a new directory with one same-volume rename.
    // Never overwrite an active generation; callers select a new destination.
    namespace fs = std::filesystem;
    fs::path target(directory), staging;
    try {
        if(target.empty() || target.filename().empty())throw std::runtime_error("Snapshot destination must name a new generation directory");
        if (fs::exists(target))throw std::runtime_error("Snapshot destination already exists; choose a new generation");
        fs::create_directories(target.parent_path().empty() ? fs::path(".") : target.parent_path());
        for (int attempt = 0; attempt < 16; ++attempt) {
            staging = target.string() + ".pending-" + snapshot::generation();
            if (fs::create_directory(staging)) break;
            staging.clear();
        }
        if (staging.empty())throw std::runtime_error("Unable to reserve snapshot staging directory");
        snapshot::WriterLease lease(staging/"writer.lease");
        const auto base = staging.string();
        if (!saveDocuments(base + "/documents.bin") || !bm25_.save(base + "/bm25.bin") ||
            !ann_->save(base + "/ann") || !snapshot::write(staging, config_)) {
            throw std::runtime_error("Snapshot component serialization failed");
        }
        for(const auto& name:snapshot::inventory(config_))snapshot::syncFile(staging/name);
        snapshot::syncFile(staging/"generation.manifest");
        snapshot::syncDirectory(staging/"ann");
        lease.close();
        fs::remove(staging/"writer.lease");
        snapshot::syncDirectory(staging);
        snapshot::publishNoReplace(staging,target);
        snapshot::syncDirectory(target.parent_path().empty()?fs::path("."):target.parent_path());
        return true;
    } catch (const std::exception& failure) {
        if(error)*error=failure.what();
        if (!staging.empty()) { std::error_code ec; fs::remove_all(staging, ec); }
        return false;
    }
}

bool SearchEngine::loadState(const std::string& directory,std::string* error) {
    if(error)error->clear();
    const auto fail=[&](const std::string& message){if(error)*error=message;return false;};
    try {
        if (!snapshot::verify(directory, config_)) return fail("Snapshot generation, writer lease, inventory or integrity validation failed");
        SearchEngine loaded(config_);
        if (!loaded.loadDocuments(directory + "/documents.bin"))return fail("Document store parsing failed");
        if (!loaded.bm25_.load(directory + "/bm25.bin"))return fail("BM25 store parsing failed");
        if (!loaded.ann_->load(directory + "/ann"))return fail("ANN store shape, membership or payload validation failed");
        if (loaded.urls_.size() != loaded.bm25_.documentCount()) return fail("Document and BM25 live counts differ");
        for (const auto& kv : loaded.urls_) if (!loaded.bm25_.containsDocument(kv.first)) return fail("Document and BM25 live identities differ");
        const auto& repo = loaded.ann_->repository();
        for (std::size_t row = 0; row < repo.size(); ++row) {
            const auto id = repo.docIdAt(row);
            if (repo.contains(id) && !loaded.urls_.count(id)) return fail("Live vector has no corresponding document");
        }
        std::unique_lock<std::shared_mutex> lock(mutex_);
        ann_.swap(loaded.ann_);
        std::swap(bm25_, loaded.bm25_);
        urls_.swap(loaded.urls_);
        std::swap(current_id_, loaded.current_id_);
        return true;
    } catch (const std::exception& failure) { return fail(failure.what()); }
}

} // namespace mse
