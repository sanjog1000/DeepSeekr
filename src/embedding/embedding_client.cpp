#include "embedding/embedding_client.hpp"

#include <curl/curl.h>
#include <cstring>
#include <limits>
#include <cmath>
#include <algorithm>
#include <cctype>

namespace mse {
namespace {

std::size_t identityHeader(char* data, std::size_t size, std::size_t count, void* user) {
    if (size && count > std::numeric_limits<std::size_t>::max()/size) return 0;
    const auto n=size*count;
    if(n>16384) return 0;
    try {
    std::string line(data,n),key="x-embedding-identity:";
    std::string lower=line;
    std::transform(lower.begin(),lower.end(),lower.begin(),[](unsigned char c){return static_cast<char>(std::tolower(c));});
    if(lower.compare(0,key.size(),key)==0) {
        const auto begin=line.find_first_not_of(" \t",key.size()),end=line.find_last_not_of(" \t\r\n");
        if(begin==std::string::npos || end<begin) return 0;
        *static_cast<std::string*>(user)=line.substr(begin,end-begin+1);
    }
    return n;
    }catch(...){return 0;}
}

std::size_t writeBytes(void* data, std::size_t size, std::size_t count, void* user) {
    if (size && count > std::numeric_limits<std::size_t>::max()/size) return 0;
    const std::size_t bytes = size * count;
    auto* out = static_cast<std::vector<std::uint8_t>*>(user);
    const auto* begin = static_cast<const std::uint8_t*>(data);
    if (bytes > 64*1024*1024 - std::min<std::size_t>(out->size(),64*1024*1024)) return 0;
    try { out->insert(out->end(), begin, begin + bytes); } catch (...) { return 0; }
    return bytes;
}

void appendU32(std::vector<std::uint8_t>& buffer, std::uint32_t value) {
    buffer.push_back(static_cast<std::uint8_t>(value & 0xffu));
    buffer.push_back(static_cast<std::uint8_t>((value >> 8) & 0xffu));
    buffer.push_back(static_cast<std::uint8_t>((value >> 16) & 0xffu));
    buffer.push_back(static_cast<std::uint8_t>((value >> 24) & 0xffu));
}

bool readU32(const std::vector<std::uint8_t>& b, std::size_t& p, std::uint32_t& value) {
    if (p + 4 > b.size()) return false;
    value = static_cast<std::uint32_t>(b[p]) |
            (static_cast<std::uint32_t>(b[p + 1]) << 8) |
            (static_cast<std::uint32_t>(b[p + 2]) << 16) |
            (static_cast<std::uint32_t>(b[p + 3]) << 24);
    p += 4;
    return true;
}

} // namespace

EmbeddingHttpClient::EmbeddingHttpClient(std::string endpoint, long timeout_seconds,
                                         std::string expected_identity, std::string query_prefix)
    : endpoint_(std::move(endpoint)), timeout_seconds_(timeout_seconds),
      expected_identity_(std::move(expected_identity)),query_prefix_(std::move(query_prefix)) {}

bool EmbeddingHttpClient::post(const std::vector<std::uint8_t>& body,
                               std::vector<std::uint8_t>& response) const {
    response.clear();
    if (body.size() > 8*1024*1024) return false;
    CURL* curl = curl_easy_init();
    if (!curl) return false;

    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/octet-stream");
    headers = curl_slist_append(headers, "Accept: application/octet-stream");
    if(!expected_identity_.empty()) {
        if(expected_identity_.size()!=64 || expected_identity_.find_first_not_of("0123456789abcdef")!=std::string::npos) {curl_slist_free_all(headers);curl_easy_cleanup(curl);return false;}
        headers=curl_slist_append(headers,("X-Embedding-Identity: "+expected_identity_).c_str());
    }
    std::string response_identity;
    curl_easy_setopt(curl,CURLOPT_HEADERFUNCTION,identityHeader);
    curl_easy_setopt(curl,CURLOPT_HEADERDATA,&response_identity);

    curl_easy_setopt(curl, CURLOPT_URL, endpoint_.c_str());
    curl_easy_setopt(curl, CURLOPT_PROTOCOLS_STR, "http,https");
    curl_easy_setopt(curl, CURLOPT_PROXY, "");
    curl_easy_setopt(curl, CURLOPT_POST, 1L);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body.data());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(body.size()));
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, writeBytes);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 3L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, timeout_seconds_);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl, CURLOPT_TCP_KEEPALIVE, 1L);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 0L);

    const CURLcode rc = curl_easy_perform(curl);
    long http_code = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_code);
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
    return rc == CURLE_OK && http_code == 200 && (expected_identity_.empty() || response_identity==expected_identity_);
}

bool EmbeddingHttpClient::embedBatch(const std::vector<std::string>& texts,
                                     std::vector<std::vector<float>>& embeddings) const {
    return requestBatch(texts, embeddings) == EmbeddingStatus::ok;
}

EmbeddingStatus EmbeddingHttpClient::requestBatch(const std::vector<std::string>& texts,
                                                   std::vector<std::vector<float>>& embeddings) const {
    embeddings.clear();
    if (texts.empty() || texts.size() > 4096) return EmbeddingStatus::unavailable;

    std::vector<std::uint8_t> body;
    body.reserve(8);
    body.push_back('M'); body.push_back('S'); body.push_back('E'); body.push_back('1');
    appendU32(body, static_cast<std::uint32_t>(texts.size()));
    for (const auto& text : texts) {
        if (text.size() > 8*1024*1024-4 || body.size() > 8*1024*1024-4-text.size()) return EmbeddingStatus::unavailable;
        appendU32(body, static_cast<std::uint32_t>(text.size()));
        body.insert(body.end(), text.begin(), text.end());
    }

    std::vector<std::uint8_t> response;
    if (!post(body, response) || response.size() < 12) return EmbeddingStatus::unavailable;
    if (response[0] != 'E' || response[1] != 'M' || response[2] != 'B' || response[3] != '1') return EmbeddingStatus::unavailable;

    std::size_t p = 4;
    std::uint32_t rows = 0, dimensions = 0;
    if (!readU32(response, p, rows) || !readU32(response, p, dimensions)) return EmbeddingStatus::unavailable;
    if (rows != texts.size() || dimensions == 0 || dimensions > 65536) return EmbeddingStatus::unavailable;
    const std::size_t total_floats = static_cast<std::size_t>(rows) * dimensions;
    if (total_floats != (response.size() - p) / sizeof(float) || (response.size()-p)%sizeof(float)) return EmbeddingStatus::unavailable;
    std::vector<std::vector<float>> loaded(rows, std::vector<float>(dimensions));
    for (std::size_t r = 0; r < rows; ++r) {
        std::memcpy(loaded[r].data(), response.data() + p, dimensions * sizeof(float));
        p += dimensions * sizeof(float);
        for (float x : loaded[r]) if (!std::isfinite(x)) return EmbeddingStatus::invalid_vector;
        if(!expected_identity_.empty()) {
            double norm=0;for(float x:loaded[r])norm+=static_cast<double>(x)*x;
            if(dimensions!=384 || std::abs(norm-1.0)>0.001)return EmbeddingStatus::invalid_vector;
        }
    }
    embeddings.swap(loaded);
    return EmbeddingStatus::ok;
}

EmbeddingStatus EmbeddingHttpClient::queryStatus(const std::string& query,
                                                  std::vector<float>& embedding) const {
    std::vector<std::vector<float>> batch;
    const auto status = requestBatch({query_prefix_ + query}, batch);
    if (status != EmbeddingStatus::ok) return status;
    if (std::none_of(batch.front().begin(), batch.front().end(), [](float x) { return x != 0; }))
        return EmbeddingStatus::invalid_vector;
    embedding = std::move(batch.front());
    return EmbeddingStatus::ok;
}

bool EmbeddingHttpClient::embedQuery(const std::string& query, std::vector<float>& embedding) const {
    return embed(query_prefix_ + query, embedding);
}

bool EmbeddingHttpClient::embed(const std::string& text, std::vector<float>& embedding) const {
    std::vector<std::vector<float>> batch;
    if (!embedBatch({text}, batch) || batch.empty()) return false;
    embedding = std::move(batch.front());
    return true;
}

} // namespace mse
