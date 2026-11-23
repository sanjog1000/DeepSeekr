#pragma once
#include "common/config.hpp"
#include <openssl/evp.h>
#include <openssl/rand.h>
#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
namespace mse::snapshot {
inline std::string generation() {
    std::array<unsigned char,16> bytes{};
    if (RAND_bytes(bytes.data(), bytes.size()) != 1) throw std::runtime_error("Snapshot random ID failed");
    std::ostringstream out;
    for (auto b:bytes) out << std::hex << std::setfill('0') << std::setw(2) << unsigned(b);
    return out.str();
}
inline std::set<std::string> inventory(const SearchConfig& c) {
    std::set<std::string> files{"documents.bin","bm25.bin","ann/vectors.fp16"};
    if(c.use_hnsw) files.insert("ann/hnsw.idx");
    if(c.use_ivf_flat) files.insert("ann/ivf_flat.idx");
    if(c.use_flat_pq) {files.insert("ann/flat_pq.idx");files.insert("ann/flat_pq.idx.codebook");}
    if(c.use_ivf_pq) {files.insert("ann/ivf_pq.idx");files.insert("ann/ivf_pq.idx.codebook");}
    return files;
}
inline std::string digest(const std::filesystem::path& path) {
    std::ifstream in(path,std::ios::binary);
    if(!in) throw std::runtime_error("Missing snapshot component");
    std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(),EVP_MD_CTX_free);
    if(!ctx || EVP_DigestInit_ex(ctx.get(),EVP_sha256(),nullptr)!=1) throw std::runtime_error("Digest init failed");
    std::array<char,65536> buffer;
    while(in) {in.read(buffer.data(),buffer.size()); if(in.gcount() && EVP_DigestUpdate(ctx.get(),buffer.data(),in.gcount())!=1) throw std::runtime_error("Digest failed");}
    if(!in.eof()) throw std::runtime_error("Snapshot read failed");
    unsigned char result[EVP_MAX_MD_SIZE]; unsigned n=0;
    if(EVP_DigestFinal_ex(ctx.get(),result,&n)!=1 || n!=32) throw std::runtime_error("Digest final failed");
    std::ostringstream out; for(unsigned i=0;i<n;++i) out<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(result[i]);
    return out.str();
}
inline bool write(const std::filesystem::path& dir,const SearchConfig& c) {
    std::ofstream out(dir/"generation.manifest",std::ios::binary);
    out<<"DEEPSEEKR 1 "<<generation()<<'\n';
    for(const auto& name:inventory(c)) out<<name<<' '<<std::filesystem::file_size(dir/name)<<' '<<digest(dir/name)<<'\n';
    out.flush(); return bool(out);
}
inline bool verify(const std::filesystem::path& dir,const SearchConfig& c) {
    if(std::filesystem::exists(dir/"writer.lease"))return false;
    const auto manifest=dir/"generation.manifest";
    // Legacy stores remain supported via transactional structural/identity checks.
    if(!std::filesystem::exists(manifest)) {
        std::ifstream docs(dir/"documents.bin",std::ios::binary);
        std::uint32_t magic=0;
        return bool(docs.read(reinterpret_cast<char*>(&magic),sizeof(magic))) && magic==0x444F4332u;
    }
    if(std::filesystem::file_size(manifest)>16384) return false;
    std::ifstream in(manifest); std::string signature,id; unsigned version=0;
    if(!(in>>signature>>version>>id) || signature!="DEEPSEEKR" || version!=1 || id.size()!=32 || id.find_first_not_of("0123456789abcdef")!=std::string::npos) return false;
    auto required=inventory(c); std::string name,hash; std::uint64_t bytes=0;
    while(in>>name) {
        if(!(in>>bytes>>hash) || !required.erase(name) || hash.size()!=64 ||
           std::filesystem::is_symlink(dir/name) || std::filesystem::file_size(dir/name)!=bytes || digest(dir/name)!=hash) return false;
    }
    return in.eof() && required.empty();
}
}
