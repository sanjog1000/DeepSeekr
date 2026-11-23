#include "crawler/robots.hpp"

#include <algorithm>
#include <cctype>

namespace mse {
namespace {

std::string trim(std::string s) {
    std::size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

} // namespace

bool RobotsRules::load(const std::string& text, const std::string& user_agent) {
    rules_.clear();
    loaded_ = true;
    const std::string wanted = lower(user_agent);
    bool applies = false;
    bool saw_specific = false;

    std::size_t start = 0;
    while (start <= text.size()) {
        std::size_t end = text.find('\n', start);
        if (end == std::string::npos) end = text.size();
        std::string line = trim(text.substr(start, end - start));
        if (!line.empty() && line[0] != '#') {
            const std::size_t colon = line.find(':');
            if (colon != std::string::npos) {
                std::string field = lower(trim(line.substr(0, colon)));
                std::string value = trim(line.substr(colon + 1));
                if (field == "user-agent") {
                    const std::string agent = lower(value);
                    applies = (agent == "*" || (!wanted.empty() && agent.find(wanted) != std::string::npos) || wanted.find(agent) != std::string::npos);
                    saw_specific = saw_specific || (agent != "*");
                } else if (field == "disallow" && applies && !value.empty()) {
                    rules_.push_back({value, false});
                } else if (field == "allow" && applies && !value.empty()) {
                    rules_.push_back({value, true});
                }
            }
        }
        if (end == text.size()) break;
        start = end + 1;
    }

    // If a file only has specific user-agent groups, the absence of a matching
    // group means allow-by-default. A wildcard group remains parsed normally.
    (void)saw_specific;
    return true;
}

bool RobotsRules::allows(const std::string& url) const {
    if (!loaded_) return true;
    const auto path_pos = url.find('/', url.find("://") == std::string::npos ? 0 : url.find("://") + 3);
    const std::string path = path_pos == std::string::npos ? "/" : url.substr(path_pos);
    std::size_t best_len = 0;
    bool allowed = true;
    for (const auto& rule : rules_) {
        if (path.rfind(rule.path, 0) == 0 && rule.path.size() >= best_len) {
            best_len = rule.path.size();
            allowed = rule.allow;
        }
    }
    return allowed;
}

} // namespace mse
