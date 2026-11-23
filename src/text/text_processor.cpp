#include "text/text_processor.hpp"

#include <cctype>
#include <sstream>

namespace mse {

TextProcessor::TextProcessor()
    : stopwords_({
        "a", "an", "and", "are", "as", "at", "be", "by", "for",
        "from", "in", "is", "it", "of", "on", "or", "that", "the",
        "this", "to", "was", "were", "with", "you", "your"
      }) {}

std::string TextProcessor::stripHtml(const std::string& raw_html) const {
    std::string clean;
    clean.reserve(raw_html.size() / 2 + 32);

    bool inside_tag = false;
    bool in_script = false;
    bool in_style = false;

    std::size_t i = 0;
    while (i < raw_html.size()) {
        if (!inside_tag && (in_script || in_style)) {
            const std::string end_tag = in_script ? "</script" : "</style";
            bool match = i + end_tag.size() <= raw_html.size();
            for (std::size_t j = 0; match && j < end_tag.size(); ++j) {
                if (std::tolower(static_cast<unsigned char>(raw_html[i + j])) != end_tag[j]) {
                    match = false;
                }
            }
            if (match) {
                const std::size_t close_end = raw_html.find('>', i + end_tag.size());
                if (in_script) in_script = false;
                else in_style = false;
                i = close_end == std::string::npos ? raw_html.size() : close_end + 1;
                clean.push_back(' ');
            } else {
                ++i;
            }
            continue;
        }

        if (!inside_tag && raw_html[i] == '<') {
            // Detect script/style before entering the tag.
            std::size_t p = i + 1;
            while (p < raw_html.size() && std::isspace(static_cast<unsigned char>(raw_html[p]))) ++p;
            std::size_t name_start = p;
            while (p < raw_html.size() && std::isalpha(static_cast<unsigned char>(raw_html[p]))) ++p;
            std::string tag = raw_html.substr(name_start, p - name_start);
            for (char& c : tag) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

            if (tag == "script") in_script = true;
            if (tag == "style") in_style = true;

            inside_tag = true;
            ++i;
            continue;
        }

        if (inside_tag) {
            if (raw_html[i] == '>') {
                inside_tag = false;
                if (!in_script && !in_style) clean.push_back(' ');
                ++i;
                continue;
            }
            ++i;
            continue;
        }

        clean.push_back(raw_html[i]);
        ++i;
    }

    return clean;
}

std::string TextProcessor::normalize(const std::string& text) const {
    std::string result;
    result.reserve(text.size());

    for (unsigned char ch : text) {
        if (std::ispunct(ch)) {
            result.push_back(' ');
        } else if (std::isspace(ch)) {
            result.push_back(' ');
        } else {
            result.push_back(static_cast<char>(std::tolower(ch)));
        }
    }
    return result;
}

std::vector<std::string> TextProcessor::tokenize(const std::string& normalized_text) const {
    std::vector<std::string> tokens;
    std::istringstream stream(normalized_text);
    std::string word;

    while (stream >> word) {
        if (word.size() < 2) continue;
        if (stopwords_.find(word) != stopwords_.end()) continue;
        tokens.push_back(std::move(word));
    }
    return tokens;
}

std::vector<std::string> TextProcessor::process(const std::string& raw_html) const {
    return tokenize(normalize(stripHtml(raw_html)));
}

} // namespace mse
