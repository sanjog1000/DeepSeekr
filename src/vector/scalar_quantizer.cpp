#include "vector/scalar_quantizer.hpp"
#include "common/binary_io.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>

namespace mse {

bool ScalarQuantizer8::train(const std::vector<std::vector<float>>& samples) {
    if (samples.empty() || samples.front().empty()) return false;
    const std::size_t d = samples.front().size();
    min_.assign(d, 0.0f);
    max_.assign(d, 0.0f);
    for (std::size_t j = 0; j < d; ++j) {
        min_[j] = samples.front()[j];
        max_[j] = samples.front()[j];
    }
    for (const auto& v : samples) {
        if (v.size() != d) return false;
        for (std::size_t j = 0; j < d; ++j) {
            if (!std::isfinite(v[j])) return false;
            min_[j] = std::min(min_[j], v[j]);
            max_[j] = std::max(max_[j], v[j]);
        }
    }
    trained_ = true;
    return true;
}

bool ScalarQuantizer8::encode(const std::vector<float>& input, std::vector<std::uint8_t>& output) const {
    if (!trained_ || input.size() != min_.size()) return false;
    output.resize(input.size());
    for (std::size_t j = 0; j < input.size(); ++j) {
        const float range = max_[j] - min_[j];
        if (range <= 1e-12f) output[j] = 0;
        else {
            const float t = std::max(0.0f, std::min(1.0f, (input[j] - min_[j]) / range));
            output[j] = static_cast<std::uint8_t>(std::lround(t * 255.0f));
        }
    }
    return true;
}

float ScalarQuantizer8::dequantize(std::size_t dimension, std::uint8_t code) const {
    if (!trained_ || dimension >= min_.size()) return 0.0f;
    return min_[dimension] + (static_cast<float>(code) / 255.0f) * (max_[dimension] - min_[dimension]);
}

bool ScalarQuantizer8::decode(const std::vector<std::uint8_t>& input, std::vector<float>& output) const {
    if (!trained_ || input.size() != min_.size()) return false;
    output.resize(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) output[i] = dequantize(i, input[i]);
    return true;
}

bool ScalarQuantizer8::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    BinaryWriter w(out);
    const std::uint32_t magic = 0x53513832u;
    const std::uint8_t trained = trained_ ? 1 : 0;
    const std::uint64_t d = min_.size();
    if (!w.write(magic) || !w.write(trained) || !w.write(d)) return false;
    if (d) {
        out.write(reinterpret_cast<const char*>(min_.data()), static_cast<std::streamsize>(d * sizeof(float)));
        out.write(reinterpret_cast<const char*>(max_.data()), static_cast<std::streamsize>(d * sizeof(float)));
    }
    return static_cast<bool>(out);
}

bool ScalarQuantizer8::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    BinaryReader r(in);
    std::uint32_t magic = 0; std::uint8_t trained = 0; std::uint64_t d = 0;
    if (!r.read(magic) || magic != 0x53513832u || !r.read(trained) || !r.read(d) || d == 0 || d > 100000) return false;
    std::vector<float> minv(static_cast<std::size_t>(d)), maxv(static_cast<std::size_t>(d));
    in.read(reinterpret_cast<char*>(minv.data()), static_cast<std::streamsize>(d * sizeof(float)));
    in.read(reinterpret_cast<char*>(maxv.data()), static_cast<std::streamsize>(d * sizeof(float)));
    if (!in) return false;
    min_.swap(minv); max_.swap(maxv); trained_ = trained != 0; return true;
}

} // namespace mse
