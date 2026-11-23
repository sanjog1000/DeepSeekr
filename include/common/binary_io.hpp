#pragma once

#include <cstdint>
#include <istream>
#include <ostream>
#include <string>
#include <limits>

namespace mse {

class BinaryWriter {
public:
    explicit BinaryWriter(std::ostream& out) : out_(out) {}

    template <typename T>
    bool write(const T& value) {
        out_.write(reinterpret_cast<const char*>(&value), sizeof(T));
        return static_cast<bool>(out_);
    }

    bool writeString(const std::string& value, std::uint64_t max_bytes = 64ULL * 1024ULL * 1024ULL) {
        const std::uint64_t n = static_cast<std::uint64_t>(value.size());
        if (n > max_bytes) return false;
        if (!write(n)) return false;
        if (n != 0) out_.write(value.data(), static_cast<std::streamsize>(n));
        return static_cast<bool>(out_);
    }

private:
    std::ostream& out_;
};

class BinaryReader {
public:
    explicit BinaryReader(std::istream& in) : in_(in) {}

    // Persistence readers use seekable files. Check available bytes before any
    // allocation derived from a file count; division avoids count*width overflow.
    bool hasElements(std::uint64_t count, std::uint64_t width) {
        if (width == 0 || !in_) return false;
        const auto pos = in_.tellg();
        if (pos < 0) return false;
        in_.seekg(0, std::ios::end);
        const auto end = in_.tellg();
        in_.seekg(pos);
        return in_ && end >= pos && end <= std::streampos(1024ULL*1024ULL*1024ULL) && count <= static_cast<std::uint64_t>(end-pos)/width;
    }

    template <typename T>
    bool read(T& value) {
        in_.read(reinterpret_cast<char*>(&value), sizeof(T));
        return static_cast<bool>(in_);
    }

    bool readString(std::string& value, std::uint64_t max_bytes = 64ULL * 1024ULL * 1024ULL) {
        std::uint64_t n = 0;
        if (!read(n)) return false;
        if (n > max_bytes || n > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) || !hasElements(n, 1)) return false;
        value.resize(static_cast<std::size_t>(n));
        if (n != 0 && !in_.read(value.data(), static_cast<std::streamsize>(n))) return false;
        return true;
    }

private:
    std::istream& in_;
};

inline constexpr std::uint32_t kFileVersion = 2;

} // namespace mse
