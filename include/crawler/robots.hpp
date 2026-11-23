#pragma once

#include <string>
#include <vector>

namespace mse {

class RobotsRules {
public:
    bool load(const std::string& text, const std::string& user_agent = "*");
    bool allows(const std::string& url) const;
    bool loaded() const noexcept { return loaded_; }

private:
    struct Rule {
        std::string path;
        bool allow = false;
    };
    bool loaded_ = false;
    std::vector<Rule> rules_;
};

} // namespace mse
