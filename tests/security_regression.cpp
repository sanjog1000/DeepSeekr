#include "search_engine.hpp"
#include "vector/product_quantizer.hpp"
#include "vector/ivf_index.hpp"
#include "common/binary_io.hpp"
#include "common/snapshot_integrity.hpp"
#include "crawler/http_client.hpp"
#include "embedding/embedding_client.hpp"
#include "crawler/address_policy.hpp"
#include "vector/hnsw_index.hpp"
#include <climits>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace mse;
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
void pqTest() {
    ProductQuantizer pq(4,2,2);
    std::vector<std::vector<float>> samples={{1,0,0,0},{0,1,0,0},{0,0,1,0},{0,0,0,1}};
    check(pq.trainCPU(samples,2,false),"PQ train");
    std::vector<float> table,residual,centroid(4,0);
    check(pq.buildDistanceTable(samples[0],table),"LUT");
    check(pq.buildResidualDistanceTable(samples[0],centroid,residual),"residual LUT");
    for (std::uint8_t a:{0,1}) for (std::uint8_t b:{0,1}) {
        check(pq.adcDistance(samples[0],{a,b})==table[a]+table[2+b],"valid ADC equality");
        check(pq.adcResidualDistance(samples[0],centroid,{a,b})==residual[a]+residual[2+b],"valid residual equality");
    }
    for (auto code:std::vector<std::vector<std::uint8_t>>{{},{0},{0,1,0},{2,0},{0,255},{255,255}}) {
        check(std::isinf(pq.adcDistance(samples[0],code)),"invalid ADC must return infinity");
        check(std::isinf(pq.adcResidualDistance(samples[0],centroid,code)),"invalid residual ADC must return infinity");
    }
}
void ivfFile(const std::string& path, std::uint32_t a, std::uint32_t b, bool truncate=false) {
    std::ofstream out(path,std::ios::binary); BinaryWriter w(out);
    w.write(std::uint32_t(0x49564632));w.write(std::uint64_t(2));w.write(std::uint64_t(1));
    w.write(std::uint64_t(1));w.write(std::uint8_t(1));w.write(std::uint64_t(2));
    w.write(1.0f);w.write(0.0f);w.write(std::uint64_t(1));w.write(std::uint64_t(2));w.write(a);
    if (!truncate) w.write(b);
}
void ivfTest() {
    VectorRepository repo(2);repo.add(1,{1,0});repo.add(1007,{0,1});
    IVFIndex index(repo,1,1,8,2,1);
    ivfFile("valid.ivf",1,1007);check(index.load("valid.ivf"),"valid sparse IVF");
    const auto before=index.search({1,0},2);
    for (int variant=0;variant<3;++variant) {
        ivfFile("bad.ivf",1,variant==0?1:variant==1?999:1007,variant==2);
        check(!index.load("bad.ivf"),"invalid IVF accepted");
        const auto after=index.search({1,0},2);
        check(before.size()==after.size(),"failed IVF load replaced state");
        for (std::size_t i=0;i<before.size();++i)
            check(before[i].doc_id==after[i].doc_id && before[i].score==after[i].score,"failed IVF changed ranking");
    }
    repo.remove(1007);check(index.load("valid.ivf"),"stored tombstone rejected");
}
void mixedTest() {
    SearchConfig cfg;cfg.use_gpu=false;cfg.use_hnsw=false;cfg.use_ivf_flat=false;cfg.use_flat_pq=false;cfg.use_ivf_pq=false;
    SearchEngine a(cfg),b(cfg),loaded(cfg);PageRankGraph graph;
    a.addDocument(1,"https://a.invalid/",{"alpha"}); b.addDocument(2,"https://b.invalid/",{"beta"});
    a.initializeEmptyEmbeddingStore(1);b.initializeEmptyEmbeddingStore(1);
    check(a.saveState("generation-a"),"save a");check(b.saveState("generation-b"),"save b");
    check(loaded.loadState("generation-a"),"valid state load");
    std::filesystem::create_directories("mixed/ann");
    std::filesystem::copy_file("generation-a/documents.bin","mixed/documents.bin");
    std::filesystem::copy_file("generation-b/bm25.bin","mixed/bm25.bin");
    std::filesystem::copy_file("generation-a/ann/vectors.fp16","mixed/ann/vectors.fp16");
    check(!loaded.loadState("mixed"),"mixed identities accepted");
    const auto hits=loaded.search({"alpha"},{},graph,10);
    check(hits.size()==1 && hits[0].document.id==1,"failed engine load replaced valid state");
}

void corruptionTest() {
    ProductQuantizer pq(4,2,2);
    const std::vector<std::vector<float>> data={{1,0,1,0},{0,1,0,1},{1,1,0,0}};
    check(pq.trainCPU(data,2,false) && pq.save("good.pq"),"PQ save");
    const auto expected=pq.adcDistance(data[0],{0,1});
    const auto bytes=std::filesystem::file_size("good.pq");
    for(std::uintmax_t n=0;n<bytes;++n) {
        const auto bad="bad-"+std::to_string(n)+".pq";
        std::filesystem::copy_file("good.pq",bad);
        std::filesystem::resize_file(bad,n);
        check(!pq.load(bad),"truncated PQ accepted");
        check(pq.adcDistance(data[0],{0,1})==expected,"failed PQ load changed scoring");
    }
    VectorRepository repo(4);repo.add(1,data[0]);repo.add(7,data[1]);
    HNSWIndex graph(repo,4,16,16);check(graph.buildFromRepository() && graph.save("graph"),"graph save");
    const auto hits=graph.search(data[0],2);
    {std::fstream f("graph",std::ios::in|std::ios::out|std::ios::binary);f.seekp(32);auto value=INT_MAX;f.write(reinterpret_cast<char*>(&value),4);}
    check(!graph.load("graph"),"unbounded graph level accepted");
    check(graph.search(data[0],2)[0].doc_id==hits[0].doc_id,"failed graph load changed results");
    repo.save("vectors");std::filesystem::resize_file("vectors",21);
    check(!repo.load("vectors") && repo.contains(7),"repository load not transactional");
}
void manifestTest() {
    SearchConfig c;c.use_gpu=false;c.use_hnsw=false;c.use_ivf_flat=false;c.use_flat_pq=false;c.use_ivf_pq=false;
    SearchEngine engine(c),loaded(c);PageRankGraph graph;
    engine.addDocument(5,"https://example.invalid/",{"alpha"});engine.initializeEmptyEmbeddingStore(1);
    check(engine.saveState("manifest-good"),"generation save");
    check(!engine.saveState("manifest-good"),"immutable generation overwritten");
    check(loaded.loadState("manifest-good"),"manifest load");
    std::filesystem::copy("manifest-good","manifest-bad",std::filesystem::copy_options::recursive);
    {std::ofstream out("manifest-bad/bm25.bin",std::ios::binary|std::ios::app);out.put('x');}
    check(!loaded.loadState("manifest-bad"),"stale manifest accepted");
    std::filesystem::copy("manifest-good","manifest-missing",std::filesystem::copy_options::recursive);
    std::filesystem::remove("manifest-missing/ann/vectors.fp16");
    check(!loaded.loadState("manifest-missing"),"missing component accepted");
    std::filesystem::copy("manifest-good","manifest-stripped",std::filesystem::copy_options::recursive);
    std::filesystem::remove("manifest-stripped/generation.manifest");
    check(!loaded.loadState("manifest-stripped"),"manifest downgrade accepted");
    std::filesystem::create_directories("manifest-interrupted/ann");
    check(!loaded.loadState("manifest-interrupted"),"interrupted save activated");
    check(loaded.search({"alpha"},{},graph,2)[0].document.id==5,"failed generation load replaced state");
    const unsigned char denied[][4]={{0,1,2,3},{10,1,2,3},{127,0,0,1},{169,254,1,1},{172,16,1,1},{192,168,0,1},{100,64,1,2},{224,0,0,1},{198,18,0,1},{203,0,113,1}};
    for(const auto& a:denied)check(!publicCrawlerAddress(a,4),"reserved peer allowed");
    const unsigned char public4[]={8,8,8,8};check(publicCrawlerAddress(public4,4),"public address rejected");
    unsigned char v6[16]={0};check(!publicCrawlerAddress(v6,16),"unspecified IPv6 allowed");
    v6[0]=0x20;v6[1]=0x01;v6[2]=0x48;v6[3]=0x60;check(publicCrawlerAddress(v6,16),"global IPv6 rejected");
}
int main(int argc,char** argv) {
    try {
        if(argc>2 && std::string(argv[1])=="embed") {
            std::vector<std::vector<float>> output;
            const bool ok=EmbeddingHttpClient(argv[2],2).embedBatch({"valid text"},output);
            std::cout<<(ok?"ok":"rejected")<<' '<<output.size();return 0;
        }
        if(argc>2 && std::string(argv[1])=="fetch") {
            CrawlerConfig cfg;cfg.allow_private_addresses=argc>3 && std::string(argv[3])=="local";
            cfg.max_html_bytes=1024;cfg.request_timeout_seconds=3;
            auto result=HttpClient(cfg).get(argv[2]);std::cout<<result.status<<'\n'<<result.body;return 0;
        }
        const auto old=std::filesystem::current_path();
        const auto dir=std::filesystem::temp_directory_path()/("deepseekr-security-"+snapshot::generation());
        std::filesystem::create_directory(dir);std::filesystem::current_path(dir);
        try {pqTest();ivfTest();mixedTest();corruptionTest();manifestTest();}
        catch(...) {std::filesystem::current_path(old);throw;}
        std::filesystem::current_path(old);std::filesystem::remove_all(dir);
        std::cout<<"security_regression: PASS\n";return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
