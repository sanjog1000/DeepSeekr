#pragma once

#include <string>
#include <vector>

namespace mse {

class HtmlParser {
public:
    static std::vector<std::string> extractLinks(const std::string& raw_html,
                                                 const std::string& base_url,
                                                 std::size_t max_links = 50000);

private:
    static std::string resolveUrl(const std::string& href, const std::string& base_url);
    static std::string normalizePath(const std::string& path);
    static std::string decodeEntities(std::string value);
};

} // namespace mse
