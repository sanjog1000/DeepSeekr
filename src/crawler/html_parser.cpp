#include "crawler/html_parser.hpp"

#include <algorithm>
#include <cstring>
#include <cctype>
#include <unordered_set>

namespace mse {
namespace {

char lowerChar(char c) { return static_cast<char>(std::tolower(static_cast<unsigned char>(c))); }


std::string trim(std::string s) {
    std::size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

bool isHttpUrl(const std::string& url) {
    std::string x = url;
    for (char& c : x) c = lowerChar(c);
    return x.rfind("http://", 0) == 0 || x.rfind("https://", 0) == 0;
}

} // namespace

std::string HtmlParser::decodeEntities(std::string value) {
    const std::pair<const char*, const char*> replacements[] = {
        {"&amp;", "&"}, {"&quot;", "\""}, {"&#39;", "'"}, {"&lt;", "<"}, {"&gt;", ">"}
    };
    for (const auto& r : replacements) {
        std::size_t pos = 0;
        while ((pos = value.find(r.first, pos)) != std::string::npos) {
            value.replace(pos, std::strlen(r.first), r.second);
            pos += std::strlen(r.second);
        }
    }
    return value;
}

std::string HtmlParser::normalizePath(const std::string& path) {
    const bool absolute = !path.empty() && path.front() == '/';
    std::vector<std::string> parts;
    std::size_t start = 0;
    while (start <= path.size()) {
        std::size_t slash = path.find('/', start);
        if (slash == std::string::npos) slash = path.size();
        const std::string part = path.substr(start, slash - start);
        if (part.empty() || part == ".") {
        } else if (part == "..") {
            if (!parts.empty() && parts.back() != "..") parts.pop_back();
            else if (!absolute) parts.push_back("..");
        } else {
            parts.push_back(part);
        }
        if (slash == path.size()) break;
        start = slash + 1;
    }
    std::string out = absolute ? "/" : "";
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (i) out.push_back('/');
        out += parts[i];
    }
    if (out.empty() && absolute) out = "/";
    return out;
}

std::string HtmlParser::resolveUrl(const std::string& raw_href, const std::string& base_url) {
    std::string href = trim(decodeEntities(raw_href));
    if (href.empty()) return "";
    const std::size_t hash = href.find('#');
    if (hash == 0) return "";
    if (hash != std::string::npos) href.erase(hash);
    if (href.empty()) return "";
    for (char c : href) if (std::isspace(static_cast<unsigned char>(c))) return "";
    if (isHttpUrl(href)) return href;
    if (href.rfind("//", 0) == 0) {
        const auto scheme = base_url.find("://");
        if (scheme == std::string::npos) return "";
        return base_url.substr(0, scheme + 1) + href;
    }
    const std::size_t colon = href.find(':');
    const std::size_t slash = href.find('/');
    const std::size_t query = href.find('?');
    if (colon != std::string::npos && (slash == std::string::npos || colon < slash) && (query == std::string::npos || colon < query)) return "";

    const std::size_t scheme = base_url.find("://");
    if (scheme == std::string::npos) return "";
    const std::size_t authority_end_raw = base_url.find('/', scheme + 3);
    const std::size_t query_end = base_url.find('?', scheme + 3);
    std::size_t authority_end = authority_end_raw;
    if (authority_end == std::string::npos || (query_end != std::string::npos && query_end < authority_end)) authority_end = query_end;
    if (authority_end == std::string::npos) authority_end = base_url.size();
    const std::string origin = base_url.substr(0, authority_end);
    const std::size_t base_query = base_url.find('?', authority_end);
    std::string base_path = base_url.substr(authority_end, base_query == std::string::npos ? std::string::npos : base_query - authority_end);
    if (base_path.empty()) base_path = "/";
    if (href.front() == '?') return origin + base_path + href;

    const std::size_t href_query_pos = href.find('?');
    const std::string href_path = href_query_pos == std::string::npos ? href : href.substr(0, href_query_pos);
    const std::string href_query = href_query_pos == std::string::npos ? "" : href.substr(href_query_pos);
    std::string final_path;
    if (!href_path.empty() && href_path.front() == '/') final_path = normalizePath(href_path);
    else {
        const std::size_t last_slash = base_path.find_last_of('/');
        const std::string directory = last_slash == std::string::npos ? "/" : base_path.substr(0, last_slash + 1);
        final_path = normalizePath(directory + href_path);
    }
    return origin + final_path + href_query;
}

std::vector<std::string> HtmlParser::extractLinks(const std::string& raw_html,
                                                  const std::string& base_url,
                                                  std::size_t max_links) {
    std::vector<std::string> links;
    std::unordered_set<std::string> seen;
    if (raw_html.empty()) return links;

    std::string resolution_base = base_url;
    std::size_t pos = 0;
    while (pos < raw_html.size() && links.size() < max_links) {
        std::size_t tag_start = raw_html.find('<', pos);
        if (tag_start == std::string::npos) break;
        if (raw_html.compare(tag_start, 4, "<!--") == 0) {
            const auto end = raw_html.find("-->", tag_start + 4);
            if (end == std::string::npos) break;
            pos = end + 3;
            continue;
        }
        char quote = 0;
        std::size_t tag_end = tag_start + 1;
        for (; tag_end < raw_html.size(); ++tag_end) {
            const char c = raw_html[tag_end];
            if (quote != 0) { if (c == quote) quote = 0; }
            else if (c == '\'' || c == '"') quote = c;
            else if (c == '>') break;
        }
        if (tag_end >= raw_html.size()) break;
        std::size_t p = tag_start + 1;
        while (p < tag_end && std::isspace(static_cast<unsigned char>(raw_html[p]))) ++p;
        if (p >= tag_end || raw_html[p] == '!' || raw_html[p] == '?') { pos = tag_end + 1; continue; }
        if (raw_html[p] == '/') { pos = tag_end + 1; continue; }

        const std::size_t name_start = p;
        while (p < tag_end && !std::isspace(static_cast<unsigned char>(raw_html[p])) && raw_html[p] != '/' && raw_html[p] != '>') ++p;
        std::string tag = raw_html.substr(name_start, p - name_start);
        for (char& c : tag) c = lowerChar(c);

        if (tag == "script" || tag == "style") {
            const std::string closing = "</" + tag;
            const auto close_pos = raw_html.find(closing, tag_end + 1);
            if (close_pos == std::string::npos) break;
            const auto close_end = raw_html.find('>', close_pos);
            if (close_end == std::string::npos) break;
            pos = close_end + 1;
            continue;
        }

        const bool link_tag = tag == "a" || tag == "area";
        const bool base_tag = tag == "base";
        std::string href;
        while (p < tag_end) {
            while (p < tag_end && (std::isspace(static_cast<unsigned char>(raw_html[p])) || raw_html[p] == '/')) ++p;
            if (p >= tag_end) break;
            const std::size_t attr_start = p;
            while (p < tag_end && !std::isspace(static_cast<unsigned char>(raw_html[p])) && raw_html[p] != '=' && raw_html[p] != '/' && raw_html[p] != '>') ++p;
            if (attr_start == p) { ++p; continue; }
            std::string attr = raw_html.substr(attr_start, p - attr_start);
            for (char& c : attr) c = lowerChar(c);
            while (p < tag_end && std::isspace(static_cast<unsigned char>(raw_html[p]))) ++p;
            if (p < tag_end && raw_html[p] == '=') {
                ++p;
                while (p < tag_end && std::isspace(static_cast<unsigned char>(raw_html[p]))) ++p;
                if (p < tag_end && (raw_html[p] == '\'' || raw_html[p] == '"')) {
                    const char q = raw_html[p++];
                    const std::size_t value_start = p;
                    while (p < tag_end && raw_html[p] != q) ++p;
                    href = raw_html.substr(value_start, p - value_start);
                    if (p < tag_end) ++p;
                } else {
                    const std::size_t value_start = p;
                    while (p < tag_end && !std::isspace(static_cast<unsigned char>(raw_html[p])) && raw_html[p] != '>') ++p;
                    href = raw_html.substr(value_start, p - value_start);
                }
            }
            if (attr == "href") break;
        }

        if (base_tag && !href.empty()) {
            const std::string resolved = resolveUrl(href, base_url);
            if (isHttpUrl(resolved)) resolution_base = resolved;
        } else if (link_tag && !href.empty()) {
            const std::string final_url = resolveUrl(href, resolution_base);
            if (isHttpUrl(final_url) && seen.insert(final_url).second) links.push_back(final_url);
        }
        pos = tag_end + 1;
    }
    return links;
}

} // namespace mse
