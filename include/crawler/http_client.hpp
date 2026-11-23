#pragma once

#include "common/config.hpp"

#include <cstddef>
#include <string>

namespace mse {

struct HttpResponse {
    long status = 0;
    std::string content_type;
    std::string final_url;
    std::string body;
};

class HttpClient {
public:
    explicit HttpClient(const CrawlerConfig& config = CrawlerConfig());
    HttpResponse get(const std::string& url) const;

private:
    CrawlerConfig config_;
};

} // namespace mse
