#pragma once

#include <string>
#include <unordered_set>
#include <vector>

namespace mse {

class TextProcessor {
public:
    TextProcessor();

    std::string stripHtml(const std::string& raw_html) const;
    std::string normalize(const std::string& text) const;
    std::vector<std::string> tokenize(const std::string& normalized_text) const;

    std::vector<std::string> process(const std::string& raw_html) const;

private:
    std::unordered_set<std::string> stopwords_;
};

} // namespace mse
