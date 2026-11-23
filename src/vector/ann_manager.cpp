#include "vector/ann_manager.hpp"
#include "add_transaction.hpp"
#include "gpu/cuda_backend.hpp"

#include <filesystem>
#include <algorithm>
#include <unordered_map>
#include <thread>
#include <stdexcept>

namespace mse {

ANNManager::ANNManager(const SearchConfig& config) : config_(config) {
    resetIndexes(false);
}

void ANNManager::resetIndexes(bool clear_repository) {
    auto flat = std::make_unique<FlatIndex>(*repository_, config_.use_gpu);
    auto hnsw = std::make_unique<HNSWIndex>(*repository_, config_.hnsw_m,
        config_.hnsw_ef_construction, config_.hnsw_ef_search);
    auto ivf = std::make_unique<IVFIndex>(*repository_, config_.ivf_nlist,
        config_.ivf_nprobe, config_.ivf_train_samples, config_.ivf_kmeans_iterations,
        config_.ivf_candidate_scan_fraction);
    auto flat_pq = std::make_unique<FlatPQIndex>(*repository_, config_.pq_m, config_.pq_ks,
        config_.pq_train_samples, config_.pq_kmeans_iterations, config_.flat_pq_rerank_candidates);
    const auto rerank_floor = config_.ivf_pq_profile == IVFPQProfile::high_recall
        ? high_recall_ivf_pq_rerank_floor : 0;
    auto ivf_pq = std::make_unique<IVFPQIndex>(*repository_, config_.ivf_nlist,
        config_.ivf_nprobe, config_.pq_m, config_.pq_ks, config_.ivf_train_samples,
        config_.pq_train_samples, config_.pq_kmeans_iterations, config_.use_gpu,
        config_.ivf_kmeans_iterations, std::max(config_.ivf_pq_rerank_candidates, rerank_floor),
        config_.ivf_candidate_scan_fraction);
    if (config_.explicit_candidate_budgets) {
        if (!ivf_pq->setExactRerankBudget(config_.exact_rerank_budget))
            throw std::invalid_argument("Invalid CPU rerank budget");
        if (rerank_floor > config_.exact_rerank_budget)
            ivf_pq->setExactRerankBudget(rerank_floor);
    }

    if (clear_repository) {
        // Match the initial unshaped repository and keep external references valid.
        flat_pq->pq_ = ProductQuantizer{};
        ivf_pq->pq_ = ProductQuantizer{};
        repository_->clear();
    }
    flat_.swap(flat);
    hnsw_.swap(hnsw);
    ivf_.swap(ivf);
    flat_pq_.swap(flat_pq);
    ivf_pq_.swap(ivf_pq);
}

void ANNManager::clear() {
    resetIndexes(true);
}

bool ANNManager::add(std::uint32_t doc_id, const std::vector<float>& vector) {
#ifdef MSE_GPU_FLAT_RESIDENCY
    // Flat readers must not cache a provisional row that is later rolled back.
    auto gpu_write = repository_->gpu_generation_.beginMutation();
#endif
    const auto width = repository_->dimensions();
    if (!repository_->appendRow(doc_id, vector)) return false;
    AddTransaction transaction(*repository_, width);
    if (config_.use_hnsw && !hnsw_->insertNode(doc_id, vector, &transaction)) return false;
    if (config_.use_ivf_flat && ivf_->trained() && !ivf_->assign(doc_id, &transaction)) return false;
    if (config_.use_flat_pq && flat_pq_->trained() && !flat_pq_->encodeAndAppend(doc_id, &transaction)) return false;
    if (config_.use_ivf_pq && ivf_pq_->trained() && !ivf_pq_->encodeIntoList(doc_id, &transaction)) return false;
    transaction.commit();
    return true;
}

bool ANNManager::remove(std::uint32_t doc_id) {
    return repository_->remove(doc_id);
}

bool ANNManager::trainCompressedIndexes() {
    bool ok = true;
    // Train from the shared row store before publishing a new generation.
    if (config_.use_ivf_flat) ok = ivf_->train() && ok;
    if (config_.use_flat_pq) ok = flat_pq_->train() && ok;
    if (config_.use_ivf_pq) ok = ivf_pq_->train() && ok;
    if (config_.use_hnsw) {
        hnsw_ = std::make_unique<HNSWIndex>(*repository_, config_.hnsw_m, config_.hnsw_ef_construction, config_.hnsw_ef_search);
        ok = hnsw_->buildFromRepository() && ok;
    }
    return ok;
}

bool ANNManager::rebuildAllIndexes() {
    if (config_.use_ivf_flat && !ivf_->train()) return false;
    if (config_.use_flat_pq && !flat_pq_->train()) return false;
    if (config_.use_ivf_pq && !ivf_pq_->train()) return false;
    if (config_.use_hnsw) {
        hnsw_ = std::make_unique<HNSWIndex>(*repository_, config_.hnsw_m, config_.hnsw_ef_construction, config_.hnsw_ef_search);
        if (!hnsw_->buildFromRepository()) return false;
    }
    return true;
}

std::vector<SearchHit> ANNManager::search(const std::vector<float>& query, std::size_t top_k,
                                         SearchExecution* execution) const {
    if (query.empty() || top_k == 0) return {};
    if(config_.explicit_candidate_budgets && (top_k>4096 || config_.ann_candidate_top_k>4096 || config_.ann_candidate_top_k<top_k)) return {};
    const auto route_k=config_.explicit_candidate_budgets ? config_.ann_candidate_top_k : std::max(top_k*2,config_.semantic_top_k);
    if (config_.use_flat_semantic) {
        auto hits = execution ? flat_->search(query, route_k, *execution) : flat_->search(query, route_k);
        if (hits.size() > top_k) hits.resize(top_k);
        return hits;
    }

    // Combine the IVF-PQ and HNSW ranks when both lists have hits.
    // IVF-PQ can run on CUDA, while HNSW traverses the graph on the CPU.
    std::vector<SearchHit> a, b;
    if (config_.use_ivf_pq && ivf_pq_->trained()) {
        a = execution ? ivf_pq_->search(query, route_k, *execution) : ivf_pq_->search(query, route_k);
    } else if (execution) {
        execution->index = config_.use_hnsw ? "hnsw" : "none";
        execution->outcome = GpuDisposition::cpu;
        if (execution->wantsGpu()) execution->rejectGpu(GpuIssue::unsupported_index);
    }
    if (execution && execution->rejected()) return {};
    if (config_.use_hnsw) b = hnsw_->search(query, route_k);

    if (a.empty()) return b.empty() ? std::vector<SearchHit>{} : std::vector<SearchHit>(b.begin(), b.begin() + std::min(top_k, b.size()));
    if (b.empty()) return std::vector<SearchHit>(a.begin(), a.begin() + std::min(top_k, a.size()));

    std::unordered_map<std::uint32_t, float> fused;
    fused.reserve(a.size() + b.size());
    const int rk = 60;
    for (std::size_t i = 0; i < a.size(); ++i) fused[a[i].doc_id] += 0.55f / static_cast<float>(rk + i + 1);
    for (std::size_t i = 0; i < b.size(); ++i) fused[b[i].doc_id] += 0.45f / static_cast<float>(rk + i + 1);

    std::vector<SearchHit> result;
    result.reserve(fused.size());
    for (const auto& kv : fused) result.push_back({kv.first, kv.second});
    std::sort(result.begin(), result.end(), [](const SearchHit& x, const SearchHit& y) {
        if (x.score != y.score) return x.score > y.score;
        return x.doc_id < y.doc_id;
    });
    if (result.size() > top_k) result.resize(top_k);
    return result;
}

std::vector<SearchHit> ANNManager::exactSearch(const std::vector<float>& query,
                                               std::size_t top_k) const {
    return flat_->search(query, top_k);
}

bool ANNManager::save(const std::string& directory) const {
    std::filesystem::create_directories(directory);
    if (!repository_->save(directory + "/vectors.fp16")) return false;
    if (config_.use_hnsw && !hnsw_->save(directory + "/hnsw.idx")) return false;
    if (config_.use_ivf_flat && !ivf_->save(directory + "/ivf_flat.idx")) return false;
    if (config_.use_flat_pq && !flat_pq_->save(directory + "/flat_pq.idx")) return false;
    if (config_.use_ivf_pq && !ivf_pq_->save(directory + "/ivf_pq.idx")) return false;
    return true;
}

bool ANNManager::load(const std::string& directory) {
    try {
        ANNManager loaded(config_);
        if (!loaded.loadValidated(directory)) return false;
        // Index references follow the repository allocation, whose address stays stable.
        repository_.swap(loaded.repository_); flat_.swap(loaded.flat_);
        hnsw_.swap(loaded.hnsw_); ivf_.swap(loaded.ivf_);
        flat_pq_.swap(loaded.flat_pq_); ivf_pq_.swap(loaded.ivf_pq_);
        return true;
    } catch (const std::exception&) { return false; }
}

bool ANNManager::loadValidated(const std::string& directory) {
    if (!repository_->load(directory + "/vectors.fp16")) return false;
    resetIndexes(false);

    if (config_.use_hnsw && !hnsw_->load(directory + "/hnsw.idx")) return false;
    if (config_.use_ivf_flat && !ivf_->load(directory + "/ivf_flat.idx")) return false;
    if (config_.use_flat_pq && !flat_pq_->load(directory + "/flat_pq.idx")) return false;
    if (config_.use_ivf_pq && !ivf_pq_->load(directory + "/ivf_pq.idx")) return false;
    return true;
}

bool ANNManager::isTrained() const noexcept {
    return (!config_.use_ivf_pq || ivf_pq_->trained()) &&
           (!config_.use_ivf_flat || ivf_->trained()) &&
           (!config_.use_flat_pq || flat_pq_->trained());
}

bool ANNManager::cudaAvailable() const noexcept {
    return CudaBackend::available();
}

} // namespace mse
