#include "crawler/http_client.hpp"
#include "crawler/address_policy.hpp"
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <sys/socket.h>
#include <netinet/in.h>
#endif
#include <curl/curl.h>
#include <algorithm>
#include <chrono>
#include <cctype>
#include <memory>
#include <limits>
#include <climits>
namespace mse {
namespace {
struct Transfer { HttpResponse response; std::string location; std::size_t limit, headers=0; };
std::size_t body(char* p,std::size_t s,std::size_t n,void* user) {
    auto& t=*static_cast<Transfer*>(user);
    if(s && n>std::numeric_limits<std::size_t>::max()/s) return 0;
    n*=s;
    if(n>t.limit-std::min(t.limit,t.response.body.size())) return 0;
    try {t.response.body.append(p,n);} catch(...) {return 0;}
    return n;
}
std::size_t header(char* p,std::size_t s,std::size_t n,void* user) {
    auto& t=*static_cast<Transfer*>(user);
    if(s && n>std::numeric_limits<std::size_t>::max()/s) return 0;
    n*=s;
    if(n>65536-t.headers) return 0;
    t.headers+=n;
    try {
        std::string line(p,n); auto colon=line.find(':');
        if(colon==std::string::npos) return n;
        auto key=line.substr(0,colon);
        for(auto& c:key)c=std::tolower(static_cast<unsigned char>(c));
        auto value=line.substr(colon+1); auto a=value.find_first_not_of(" \t");
        value=a==std::string::npos?"":value.substr(a);
        while(!value.empty() && (value.back()=='\r'||value.back()=='\n'||value.back()==' '||value.back()=='\t'))value.pop_back();
        if(key=="location") {if(!t.location.empty()||value.size()>8192)return 0;t.location=value;}
        if(key=="content-type")t.response.content_type=value;
    } catch(...) {return 0;}
    return n;
}
curl_socket_t openSocket(void* user,curlsocktype purpose,struct curl_sockaddr* address) {
    if(purpose!=CURLSOCKTYPE_IPCXN)return CURL_SOCKET_BAD;
    const auto& cfg=*static_cast<const CrawlerConfig*>(user);
    const unsigned char* bytes=nullptr;std::size_t size=0;
    if(address->family==AF_INET){bytes=reinterpret_cast<const unsigned char*>(&reinterpret_cast<sockaddr_in*>(&address->addr)->sin_addr);size=4;}
    if(address->family==AF_INET6){bytes=reinterpret_cast<const unsigned char*>(&reinterpret_cast<sockaddr_in6*>(&address->addr)->sin6_addr);size=16;}
    if(!bytes || (!cfg.allow_private_addresses && !publicCrawlerAddress(bytes,size)))return CURL_SOCKET_BAD;
    return socket(address->family,address->socktype,address->protocol);
}
std::string part(CURLU* u,CURLUPart p) {
    char* raw=nullptr; if(curl_url_get(u,p,&raw,0)!=CURLUE_OK)return {};
    std::string value(raw);curl_free(raw);
    if(p==CURLUPART_HOST) for(auto& c:value)c=std::tolower(static_cast<unsigned char>(c));
    return value;
}
bool allowed(CURLU* u,const std::string& host,const std::string& previousScheme) {
    auto scheme=part(u,CURLUPART_SCHEME);
    return (scheme=="http"||scheme=="https") && (previousScheme!="https"||scheme=="https") &&
        (host.empty() || part(u,CURLUPART_HOST)==host) && !part(u,CURLUPART_HOST).empty() &&
        part(u,CURLUPART_USER).empty() && part(u,CURLUPART_PASSWORD).empty();
}
}
HttpClient::HttpClient(const CrawlerConfig& config):config_(config) {}
HttpResponse HttpClient::get(const std::string& url) const {
    if(url.size()>8192 || url.find_first_of("\r\n\t\\")!=std::string::npos)return {};
    std::unique_ptr<CURLU,decltype(&curl_url_cleanup)> u(curl_url(),curl_url_cleanup);
    if(!u || curl_url_set(u.get(),CURLUPART_URL,url.c_str(),0)!=CURLUE_OK || !allowed(u.get(),"",""))return {};
    const auto host=part(u.get(),CURLUPART_HOST);
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(config_.request_timeout_seconds);
    for(unsigned hop=0;hop<=5;++hop) {
        const auto current=part(u.get(),CURLUPART_URL), scheme=part(u.get(),CURLUPART_SCHEME);
        auto remaining=std::chrono::duration_cast<std::chrono::milliseconds>(deadline-std::chrono::steady_clock::now()).count();
        if(remaining<=0)return {};
        std::unique_ptr<CURL,decltype(&curl_easy_cleanup)> curl(curl_easy_init(),curl_easy_cleanup);
        if(!curl)return {};
        Transfer t{};t.limit=config_.max_html_bytes;
        curl_easy_setopt(curl.get(),CURLOPT_URL,current.c_str());
        curl_easy_setopt(curl.get(),CURLOPT_PROTOCOLS_STR,"http,https");
        curl_easy_setopt(curl.get(),CURLOPT_FOLLOWLOCATION,0L);
        curl_easy_setopt(curl.get(),CURLOPT_PROXY,""); // direct socket policy; no environment-proxy bypass
        curl_easy_setopt(curl.get(),CURLOPT_OPENSOCKETFUNCTION,openSocket);
        curl_easy_setopt(curl.get(),CURLOPT_OPENSOCKETDATA,&config_);
        curl_easy_setopt(curl.get(),CURLOPT_CONNECTTIMEOUT,config_.connect_timeout_seconds);
        curl_easy_setopt(curl.get(),CURLOPT_TIMEOUT_MS,static_cast<long>(std::min<long long>(remaining,LONG_MAX)));
        curl_easy_setopt(curl.get(),CURLOPT_LOW_SPEED_LIMIT,config_.low_speed_limit);
        curl_easy_setopt(curl.get(),CURLOPT_LOW_SPEED_TIME,config_.low_speed_time_seconds);
        curl_easy_setopt(curl.get(),CURLOPT_WRITEFUNCTION,body);curl_easy_setopt(curl.get(),CURLOPT_WRITEDATA,&t);
        curl_easy_setopt(curl.get(),CURLOPT_HEADERFUNCTION,header);curl_easy_setopt(curl.get(),CURLOPT_HEADERDATA,&t);
        curl_easy_setopt(curl.get(),CURLOPT_USERAGENT,config_.user_agent.c_str());
        curl_easy_setopt(curl.get(),CURLOPT_ACCEPT_ENCODING,"");
        curl_easy_setopt(curl.get(),CURLOPT_NOSIGNAL,1L);
        curl_easy_setopt(curl.get(),CURLOPT_SSL_VERIFYPEER,1L);curl_easy_setopt(curl.get(),CURLOPT_SSL_VERIFYHOST,2L);
        if(curl_easy_perform(curl.get())!=CURLE_OK)return {};
        curl_easy_getinfo(curl.get(),CURLINFO_RESPONSE_CODE,&t.response.status);
        t.response.final_url=current;
        if(t.response.status==301||t.response.status==302||t.response.status==303||t.response.status==307||t.response.status==308) {
            if(hop==5 || t.location.empty() || curl_url_set(u.get(),CURLUPART_URL,t.location.c_str(),0)!=CURLUE_OK || !allowed(u.get(),host,scheme))return {};
            continue;
        }
        return t.response;
    }
    return {};
}
}
