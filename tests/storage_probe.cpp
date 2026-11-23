#include "search_engine.hpp"
#include "common/snapshot_integrity.hpp"
#include "common/snapshot_publication.hpp"
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
double ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
mse::SearchConfig config(){mse::SearchConfig c;c.use_gpu=false;c.use_hnsw=false;c.use_ivf_flat=false;c.use_flat_pq=false;c.use_ivf_pq=false;return c;}
bool equal(const std::vector<mse::SearchHit>& a,const std::vector<mse::SearchHit>& b){if(a.size()!=b.size())return false;for(std::size_t i=0;i<a.size();++i)if(a[i].doc_id!=b[i].doc_id || a[i].score!=b[i].score)return false;return true;}
int regression(){
 const auto parent=fs::canonical(fs::temp_directory_path());const auto root=parent/("mse-storage-"+mse::snapshot::generation());fs::create_directory(root);
 mse::SearchEngine engine(config());std::string error;
 if(!engine.addDocument(1,"https://example.test/1",{"alpha"}) || !engine.addEmbedding(1,{1,0}) || !engine.addDocument(2,"https://example.test/2",{"beta"}) || !engine.addEmbedding(2,{0,1}))return 10;
 const auto a=root/"a",b=root/"b";if(!engine.saveState(a.string(),&error))return 11;
 const auto digest=mse::snapshot::digest(a/"documents.bin");
 if(engine.saveState(a.string(),&error) || error.find("already exists")==std::string::npos || mse::snapshot::digest(a/"documents.bin")!=digest)return 12;
 if(!engine.removeDocument(1) || engine.semanticDocumentCount()!=1 || !engine.saveState(b.string(),&error))return 13;
 mse::SearchEngine restored(config());if(!restored.loadState(b.string()) || restored.documentCount()!=1 || restored.semanticDocumentCount()!=1)return 14;
 const auto live=restored.exactSemanticSearch({1,0},10);if(live.size()!=1 || live.front().doc_id!=2)return 14;
 std::ofstream(b/"writer.lease")<<"DEEPSEEKR-PENDING 1\n";
 if(restored.loadState(b.string()) || restored.documentCount()!=1)return 15;fs::remove(b/"writer.lease");
 std::ofstream(b/"documents.bin",std::ios::binary|std::ios::trunc)<<"bad";
 if(restored.loadState(b.string()) || restored.documentCount()!=1)return 16;
 mse::PageRankGraph graph;graph.addEdge(1,2);graph.addEdge(3,2);graph.addEdge(2,4);
 if(!graph.removeNode(2) || graph.removeNode(2) || graph.nodeCount()!=3)return 17;graph.calculate();
 if(graph.score(2)!=0 || std::abs(graph.score(1)-1.0/3)>1e-9)return 18;
 if(fs::canonical(root).parent_path()!=parent || root.filename().string().find("mse-storage-")!=0)return 19;
 fs::remove_all(root);std::cout<<"Storage regression PASS\n";return 0;
}
int scale(const std::string& dest,std::size_t n,std::size_t d){
 if(n==0 || n>1000000 || d==0 || d>4096 || fs::exists(dest))return 2;
 mse::SearchEngine engine(config());std::vector<float> vector(d),query(d);const auto start=Clock::now();
 for(std::size_t i=1;i<=n;++i){
  for(std::size_t j=0;j<d;++j)vector[j]=static_cast<float>(int((i*17+j*13)%257)-128);
  if(!engine.addDocument(static_cast<std::uint32_t>(i),"https://example.test/scale/"+std::to_string(i),{"storage",std::to_string(i)}) || !engine.addEmbedding(static_cast<std::uint32_t>(i),vector))return 3;
 }
 const double build=ms(start);for(std::size_t j=0;j<d;++j)query[j]=static_cast<float>(int((17+j*13)%257)-128);
 const auto before=engine.exactSemanticSearch(query,10);auto t=Clock::now();std::string error;
 if(!engine.saveState(dest,&error)){std::cerr<<error<<'\n';return 4;}const double save=ms(t);
 std::uint64_t bytes=0;for(const auto& p:fs::recursive_directory_iterator(dest))if(p.is_regular_file())bytes+=p.file_size();
 mse::SearchEngine restored(config());t=Clock::now();if(!restored.loadState(dest))return 5;const double load=ms(t);
 t=Clock::now();std::vector<double> latency;
 for(int i=0;i<10;++i){auto q=Clock::now();if(!equal(before,restored.exactSemanticSearch(query,10)))return 6;latency.push_back(ms(q));}
 const double query_total=ms(t);
 std::cout<<"{\"n\":"<<n<<",\"d\":"<<d<<",\"workload\":\"synthetic native documents plus vectors, exact Flat only\",\"build_ms\":"<<build<<",\"snapshot_write_ms\":"<<save<<",\"restore_ms\":"<<load<<",\"snapshot_bytes\":"<<bytes<<",\"queries\":10,\"query_total_ms\":"<<query_total<<",\"roundtrip_ids_scores_equal\":true,\"query_ms\":[";
 for(std::size_t i=0;i<latency.size();++i)std::cout<<(i?",":"")<<latency[i];std::cout<<"]}\n";return 0;
}
int main(int argc,char** argv){
 try{
  if(argc==2 && std::string(argv[1])=="regression")return regression();
  if(argc==5 && std::string(argv[1])=="scale")return scale(argv[2],std::stoull(argv[3]),std::stoull(argv[4]));
  if(argc==3 && std::string(argv[1])=="lease"){fs::create_directory(argv[2]);mse::snapshot::WriterLease lease(fs::path(argv[2])/"writer.lease");std::this_thread::sleep_for(std::chrono::seconds(3));return 0;}
  return 2;
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 9;}
}
