#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mse {

class ScalarQuantizer8 {
public:
    bool train(const std::vector<std::vector<float>>& samples);
    bool encode(const std::vector<float>& input, std::vector<std::uint8_t>& output) const;
    bool decode(const std::vector<std::uint8_t>& input, std::vector<float>& output) const;
    float dequantize(std::size_t dimension, std::uint8_t code) const;
    bool trained() const noexcept { return trained_; }
    std::size_t dimensions() const noexcept { return min_.size(); }

    bool save(const std::string& path) const;
    bool load(const std::string& path);

private:
    bool trained_ = false;
    std::vector<float> min_;
    std::vector<float> max_;
};

} // namespace mse
