#include "ranking/page_rank.hpp"
#include "common/binary_io.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <unordered_set>

namespace mse {

void PageRankGraph::clear() {
    outgoing_.clear();
    out_degree_.clear();
    incoming_.clear();
    ranks_.clear();
}

void PageRankGraph::addNode(std::uint32_t id) {
    if (id == 0) return;
    out_degree_.try_emplace(id, 0);
}

void PageRankGraph::addEdge(std::uint32_t from, std::uint32_t to) {
    if (from == 0 || to == 0 || from == to) return;
    addNode(from);
    addNode(to);

    auto& links = outgoing_[from];
    if (std::find(links.begin(), links.end(), to) != links.end()) return;
    links.push_back(to);
    out_degree_[from] = static_cast<std::uint32_t>(links.size());
    incoming_[to].push_back(from);
}

void PageRankGraph::removeEdge(std::uint32_t from, std::uint32_t to) {
    auto it = outgoing_.find(from);
    if (it == outgoing_.end()) return;
    auto& links = it->second;
    const auto old_size = links.size();
    links.erase(std::remove(links.begin(), links.end(), to), links.end());
    if (links.size() == old_size) return;
    out_degree_[from] = static_cast<std::uint32_t>(links.size());

    auto in_it = incoming_.find(to);
    if (in_it != incoming_.end()) {
        auto& in = in_it->second;
        in.erase(std::remove(in.begin(), in.end(), from), in.end());
    }
}

bool PageRankGraph::removeNode(std::uint32_t id) {
    if(!out_degree_.count(id))return false;
    auto incoming=incoming_.find(id);
    if(incoming!=incoming_.end()) {
        const auto sources=incoming->second;
        for(auto source:sources)removeEdge(source,id);
    }
    auto outgoing=outgoing_.find(id);
    if(outgoing!=outgoing_.end()) {
        const auto targets=outgoing->second;
        for(auto target:targets)removeEdge(id,target);
    }
    incoming_.erase(id);outgoing_.erase(id);out_degree_.erase(id);ranks_.erase(id);
    return true;
}

void PageRankGraph::calculate(std::size_t iterations, double damping) {
    if (out_degree_.empty()) {
        ranks_.clear();
        return;
    }
    if (!(damping >= 0.0 && damping <= 1.0) || !std::isfinite(damping)) damping = 0.85;

    const double n = static_cast<double>(out_degree_.size());
    ranks_.clear();
    ranks_.reserve(out_degree_.size());
    for (const auto& kv : out_degree_) ranks_[kv.first] = 1.0 / n;

    for (std::size_t iter = 0; iter < iterations; ++iter) {
        std::unordered_map<std::uint32_t, double> next;
        next.reserve(ranks_.size());
        double dangling = 0.0;
        for (const auto& kv : out_degree_) {
            if (kv.second == 0) dangling += ranks_[kv.first];
        }

        const double base = (1.0 - damping) / n + damping * dangling / n;
        for (const auto& kv : out_degree_) {
            const std::uint32_t id = kv.first;
            double incoming_sum = 0.0;
            auto it = incoming_.find(id);
            if (it != incoming_.end()) {
                for (const auto src : it->second) {
                    const auto d = out_degree_.find(src);
                    if (d != out_degree_.end() && d->second > 0) {
                        incoming_sum += ranks_[src] / static_cast<double>(d->second);
                    }
                }
            }
            next[id] = base + damping * incoming_sum;
        }
        ranks_.swap(next);
    }
}

double PageRankGraph::score(std::uint32_t id) const {
    auto it = ranks_.find(id);
    return it == ranks_.end() ? 0.0 : it->second;
}

std::uint32_t PageRankGraph::maxNodeId() const {
    std::uint32_t result = 0;
    for (const auto& kv : out_degree_) result = std::max(result, kv.first);
    return result;
}

bool PageRankGraph::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    BinaryWriter w(out);
    const std::uint32_t magic = 0x50524732u; // PRG2
    if (!w.write(magic)) return false;

    const std::uint64_t n = out_degree_.size();
    if (!w.write(n)) return false;
    for (const auto& kv : out_degree_) {
        if (!w.write(kv.first) || !w.write(kv.second)) return false;
    }

    const std::uint64_t edges = [&]() {
        std::uint64_t count = 0;
        for (const auto& kv : outgoing_) count += kv.second.size();
        return count;
    }();
    if (!w.write(edges)) return false;
    for (const auto& kv : outgoing_) {
        for (const auto to : kv.second) {
            if (!w.write(kv.first) || !w.write(to)) return false;
        }
    }

    const std::uint64_t rank_n = ranks_.size();
    if (!w.write(rank_n)) return false;
    for (const auto& kv : ranks_) {
        if (!w.write(kv.first) || !w.write(kv.second)) return false;
    }
    return static_cast<bool>(out);
}

bool PageRankGraph::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    BinaryReader r(in);
    std::uint32_t magic = 0;
    if (!r.read(magic) || magic != 0x50524732u) return false;

    PageRankGraph loaded;
    std::uint64_t n = 0;
    if (!r.read(n) || n > 100000000ULL) return false;
    for (std::uint64_t i = 0; i < n; ++i) {
        std::uint32_t id = 0, degree = 0;
        if (!r.read(id) || !r.read(degree) || id == 0) return false;
        loaded.addNode(id);
        loaded.out_degree_[id] = degree;
    }

    std::uint64_t e = 0;
    if (!r.read(e) || e > 1000000000ULL) return false;
    for (std::uint64_t i = 0; i < e; ++i) {
        std::uint32_t from = 0, to = 0;
        if (!r.read(from) || !r.read(to) || from == 0 || to == 0 || from == to) return false;
        auto& links = loaded.outgoing_[from];
        if (std::find(links.begin(), links.end(), to) != links.end()) return false;
        links.push_back(to);
        loaded.incoming_[to].push_back(from);
    }

    for (const auto& kv : loaded.out_degree_) {
        const auto it = loaded.outgoing_.find(kv.first);
        const auto actual = it == loaded.outgoing_.end() ? 0ULL : it->second.size();
        if (actual != kv.second) return false;
    }

    std::uint64_t rank_n = 0;
    if (!r.read(rank_n) || rank_n > n) return false;
    for (std::uint64_t i = 0; i < rank_n; ++i) {
        std::uint32_t id = 0;
        double value = 0.0;
        if (!r.read(id) || !r.read(value) || id == 0 || !std::isfinite(value)) return false;
        if (!loaded.ranks_.emplace(id, value).second) return false;
    }

    *this = std::move(loaded);
    return true;
}

} // namespace mse
