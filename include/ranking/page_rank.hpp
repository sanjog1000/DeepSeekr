#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mse {

class PageRankGraph {
public:
    void clear();
    void addNode(std::uint32_t id);
    void addEdge(std::uint32_t from, std::uint32_t to);
    void removeEdge(std::uint32_t from, std::uint32_t to);
    bool removeNode(std::uint32_t id);

    void calculate(std::size_t iterations = 30, double damping = 0.85);
    double score(std::uint32_t id) const;
    std::uint32_t maxNodeId() const;
    std::size_t nodeCount() const noexcept { return out_degree_.size(); }

    bool save(const std::string& path) const;
    bool load(const std::string& path);

private:
    std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> outgoing_;
    std::unordered_map<std::uint32_t, std::uint32_t> out_degree_;
    std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> incoming_;
    std::unordered_map<std::uint32_t, double> ranks_;
};

} // namespace mse
