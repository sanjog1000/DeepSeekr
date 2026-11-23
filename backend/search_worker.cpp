// Native worker protocol over stdin/stdout. The gateway handles HTTP and metadata.
#include "search_engine.hpp"
#include "text/text_processor.hpp"
#include "embedding/embedding_client.hpp"
#include "common/binary_io.hpp"
#include "gpu/application_execution.hpp"
#include <curl/curl.h>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <cstdlib>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}
std::string quote(const std::string& value) {
    std::ostringstream out; out << '"';
    const char* hex = "0123456789abcdef";
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c < 32) out << "\\u00" << hex[c >> 4] << hex[c & 15];
        else out << c;
    }
    out << '"'; return out.str();
}
void send(const std::string& value) {
    const auto n = static_cast<std::uint32_t>(value.size());
    char header[4];
    for (int i=0;i<4;++i) header[i]=static_cast<char>((n >> (i*8)) & 255);
    std::cout.write(header,4); std::cout.write(value.data(),n); std::cout.flush();
}
bool receive(std::string& value) {
    unsigned char h[4];
    if (!std::cin.read(reinterpret_cast<char*>(h),4)) return false;
    std::uint32_t n=0;
    for (int i=0;i<4;++i) n |= static_cast<std::uint32_t>(h[i]) << (8*i);
    if (n==0 || n>4096) throw std::runtime_error("Invalid IPC query size");
    value.resize(n);
    if (!std::cin.read(value.data(),n)) throw std::runtime_error("Truncated IPC query");
    return true;
}
}

int main(int argc,char** argv) {
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY); _setmode(_fileno(stdout),_O_BINARY);
#endif
    if (argc < 5) { std::cerr << "Usage: search_worker ingest|serve SNAPSHOT lexical|hybrid ENDPOINT [CORPUS]\n"; return 2; }
    curl_global_init(CURL_GLOBAL_DEFAULT);
    try {
        const std::string command=argv[1], state=argv[2], mode=argv[3], endpoint=argv[4];
        if (mode!="lexical" && mode!="hybrid") throw std::runtime_error("Unknown retrieval mode");
        const bool hybrid=mode=="hybrid";
        const std::string retrieval=(command=="serve" && argc==6)?argv[5]:mode;
        if(retrieval!="lexical" && retrieval!="semantic" && retrieval!="hybrid") throw std::runtime_error("Unknown retrieval policy");
        mse::SearchConfig config;
        config.use_gpu=false;
        const auto gpu_policy = command == "serve"
            ? mse::configuredExecutionPolicy(mse::ExecutionPolicy::cpu_only)
            : mse::ExecutionPolicy::cpu_only;
        const bool execution_metadata = command == "serve" &&
            (gpu_policy != mse::ExecutionPolicy::cpu_only || std::getenv("DEEPSEEKR_GPU_DIAGNOSTICS"));
        if (command == "serve") {
            config.use_flat_semantic = mse::configuredFlatSemanticRoute();
            config.ivf_pq_profile = mse::configuredIVFPQProfile();
        }
        // The other ANN indexes remain available through the benchmark targets.
        config.use_ivf_flat=false; config.use_flat_pq=false;
        config.use_hnsw=hybrid; config.use_ivf_pq=hybrid;
        std::string model_identity;
        std::size_t model_dimension=0;
        if(hybrid) {
            std::ifstream model(command=="ingest" && argc==7 ? argv[6] : state+"/embedding.identity");
            if(!(model>>model_identity>>model_dimension) || model_identity.size()!=64 ||
                model_identity.find_first_not_of("0123456789abcdef")!=std::string::npos || model_dimension!=384)
                throw std::runtime_error("Pinned encoder identity required");
            std::string trailing;if(model>>trailing)throw std::runtime_error("Trailing encoder identity data");
            config.explicit_candidate_budgets=true;
            config.lexical_top_k=retrieval=="semantic"?0:200;
            config.semantic_top_k=200;config.ann_candidate_top_k=256;config.fusion_top_k=400;
            config.ivf_nlist=64;config.ivf_nprobe=16;config.pq_m=48;config.pq_ks=64;
            config.ivf_train_samples=4096;config.pq_train_samples=4096;
            config.use_rerank=std::getenv("DEEPSEEKR_LEGACY_RERANK")!=nullptr;
            // The opt-in weights come from the SciFact training split.
            // RRF puts both ranks on the same scale. Default to dynamic weights
            // because this calibration did not generalize to held-out queries.
            if(!config.use_rerank && std::getenv("DEEPSEEKR_CALIBRATED_RRF")){config.fixed_lexical_weight=0.1f;config.rrf_k=100;}
        }
        mse::SearchEngine engine(config);
        mse::PageRankGraph graph;
        mse::TextProcessor processor;
        std::string load_error;
        mse::EmbeddingHttpClient embedder(endpoint, 5,model_identity,hybrid?"":"Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:");
        if(command=="clone") {
            if(argc!=6 || std::filesystem::exists(argv[5]))throw std::runtime_error("Clone requires a new destination");
            if(!engine.loadState(state+"/engine",&load_error) || !graph.load(state+"/pagerank.bin") ||
                (hybrid && (engine.semanticDocumentCount()!=engine.documentCount() || engine.embeddingDimensions()!=model_dimension)))throw std::runtime_error("Clone source failed validation: "+load_error);
            std::string error;
            if(!engine.saveState(std::string(argv[5])+"/engine",&error) || !graph.save(std::string(argv[5])+"/pagerank.bin"))throw std::runtime_error("Clone failed: "+error);
        } else if (command=="ingest" || command=="update") {
            const bool updating=command=="update";
            const std::string output_state=updating && argc==8?argv[6]:state;
            if ((!updating && ((!hybrid && argc!=6) || (hybrid && argc!=7))) || (updating && argc!=8) || std::filesystem::exists(output_state)) throw std::runtime_error("Import/update requires a new destination and valid arguments");
            if(updating) {
                if(!engine.loadState(state+"/engine",&load_error) || !graph.load(state+"/pagerank.bin") ||
                    (hybrid && (engine.semanticDocumentCount()!=engine.documentCount() || engine.embeddingDimensions()!=model_dimension)))throw std::runtime_error("Update source failed validation: "+load_error);
                std::ifstream removals(argv[7],std::ios::binary);mse::BinaryReader dr(removals);std::uint32_t magic=0;std::uint64_t count=0;
                if(!dr.read(magic) || magic!=0x44454c31u || !dr.read(count) || count>1000000 || !dr.hasElements(count,4))throw std::runtime_error("Invalid deletion batch");
                for(std::uint64_t i=0;i<count;++i){std::uint32_t id=0;if(!dr.read(id) || !engine.removeDocument(id))throw std::runtime_error("Missing/duplicate deletion ID");graph.removeNode(id);}
                if(removals.peek()!=std::char_traits<char>::eof())throw std::runtime_error("Trailing deletion data");
            }
            std::ifstream input(argv[5],std::ios::binary); mse::BinaryReader r(input);
            std::uint32_t magic=0; std::uint64_t count=0;
            if (!r.read(magic) || magic!=0x44534331 || !r.read(count) || (!updating && count==0) || count>1000000)
                throw std::runtime_error("Invalid ingestion corpus");
            std::vector<std::uint32_t> pending_ids;
            std::vector<std::string> pending_texts;
            const auto flush_embeddings=[&]() {
                if(pending_ids.empty())return;
                std::vector<std::vector<float>> vectors;
                if(!embedder.embedBatch(pending_texts,vectors) || vectors.size()!=pending_ids.size())throw std::runtime_error("Embedding batch failed; no publication");
                for(std::size_t j=0;j<vectors.size();++j)
                    if(vectors[j].size()!=model_dimension || !engine.addEmbedding(pending_ids[j],vectors[j]))throw std::runtime_error("Embedding identity/shape failed; no publication");
                pending_ids.clear();pending_texts.clear();
            };
            for (std::uint64_t i=0;i<count;++i) {
                std::uint32_t id=0; std::string url,text;
                if (!r.read(id) || !r.readString(url,8192) || !r.readString(text,8*1024*1024))
                    throw std::runtime_error("Truncated corpus");
                if(updating && id<=engine.maxDocumentId())throw std::runtime_error("Update additions require fresh monotonic IDs");
                const auto tokens=processor.tokenize(processor.normalize(text));
                if (!engine.addDocument(id,url,tokens)) throw std::runtime_error("Document ingestion rejected");
                graph.addNode(id);
                if (hybrid) {
                    pending_ids.push_back(id);pending_texts.push_back(text);
                    if(pending_ids.size()==8)flush_embeddings();
                }
            }
            flush_embeddings();
            if (input.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("Trailing corpus data");
            // The VEC2 loader requires a nonzero dimension even for zero rows.
            // Initialize the shape so a lexical snapshot needs no placeholder
            // vectors.
            if (!hybrid && !updating && !engine.initializeEmptyEmbeddingStore(1)) throw std::runtime_error("Empty vector-store initialization failed");
            if (hybrid && !updating && !engine.trainIndexes()) throw std::runtime_error("Index training failed");
            graph.calculate();
            std::string save_error;
            if (!engine.saveState(output_state+"/engine",&save_error) || !graph.save(output_state+"/pagerank.bin")) throw std::runtime_error("Snapshot save failed: "+save_error);
            std::cerr << "Indexed " << engine.documentCount() << " real documents\n";
        } else if (command=="serve") {
            const auto start=Clock::now();
            if (!engine.loadState(state+"/engine",&load_error) || !graph.load(state+"/pagerank.bin")) throw std::runtime_error("Snapshot load failed; no rebuild attempted: "+load_error);
            if (hybrid && (engine.semanticDocumentCount()!=engine.documentCount() || engine.embeddingDimensions()!=model_dimension)) throw std::runtime_error("Hybrid snapshot has incomplete or incompatible embeddings");
            send("{\"protocol\":2,\"ready\":true,\"documents\":"+std::to_string(engine.documentCount())+",\"startup_ms\":"+std::to_string(ms(start))+"}");
            std::string query;
            while (receive(query)) {
                const auto separator=query.find('\n');
                if(separator==std::string::npos || separator==0 || separator>20 ||
                   !std::all_of(query.begin(),query.begin()+separator,[](char c){return c>='0' && c<='9';}))
                    throw std::runtime_error("Invalid IPC request identity");
                const auto request_id=query.substr(0,separator);
                query.erase(0,separator+1);
                const auto respond=[&](const std::string& payload) {
                    send("{\"request_id\":"+quote(request_id)+","+payload.substr(1));
                };
                const auto begin=Clock::now();
                const auto tokens=processor.tokenize(processor.normalize(query));
                if (tokens.empty()) { respond("{\"error\":\"no_searchable_terms\"}"); continue; }
                std::vector<float> embedding;
                const auto embedding_begin=Clock::now();
                const bool needs_embedding = hybrid && retrieval != "lexical";
                if (needs_embedding) {
                    const auto status = embedder.queryStatus(query, embedding);
                    if (status == mse::EmbeddingStatus::unavailable) {
                        respond("{\"error\":\"embedding_unavailable\"}");
                        continue;
                    }
                    if (status == mse::EmbeddingStatus::invalid_vector ||
                        embedding.size() != engine.embeddingDimensions()) {
                        respond("{\"error\":\"invalid_semantic_query\"}");
                        continue;
                    }
                }
                const double embedding_ms = needs_embedding ? ms(embedding_begin) : 0;
                const auto retrieval_begin=Clock::now();
                mse::SearchTimings phases;
                mse::SearchExecution execution(gpu_policy);
                const auto results=engine.search(tokens,embedding,graph,200,&phases,
                                                 execution_metadata ? &execution : nullptr);
                mse::logGpuIssue(std::cerr, execution, request_id);
                if (execution.rejected()) {
                    respond("{\"error\":" + quote(mse::name(execution.reason)) + "}");
                    continue;
                }
                const double retrieval_ms=ms(retrieval_begin);
                double ann_recall=-1;
                if(!embedding.empty() && std::getenv("DEEPSEEKR_ANN_DIAGNOSTICS")) {
                    // Compare the selected route with the CPU reference in one engine generation.
                    mse::SearchExecution recall_execution(gpu_policy);
                    const auto [exact, approx] = engine.compareSemanticSearch(embedding, 10, recall_execution);
                    std::size_t matches=0;
                    for(const auto& hit:exact)if(std::any_of(approx.begin(),approx.end(),[&](const mse::SearchHit& other){return other.doc_id==hit.doc_id;}))++matches;
                    if (!recall_execution.rejected() &&
                        (execution.outcome != mse::GpuDisposition::gpu ||
                         recall_execution.outcome == mse::GpuDisposition::gpu))
                        ann_recall=exact.empty()?0.0:static_cast<double>(matches)/exact.size();
                }
                std::ostringstream out;
                out.precision(10);
                out << "{\"query\":" << quote(query) << ",\"embedding_ms\":" << embedding_ms
                    << ",\"ann_recall10\":" << ann_recall
                    << ",\"bm25_ms\":" << phases.bm25_ms << ",\"ann_ms\":" << phases.ann_ms << ",\"fusion_ms\":" << phases.fusion_ms << ",\"rerank_ms\":" << phases.rerank_ms
                    << ",\"lexical_candidates\":" << phases.lexical_candidates << ",\"semantic_candidates\":" << phases.semantic_candidates << ",\"fusion_candidates\":" << phases.fused_candidates
                    << ",\"retrieval_ms\":" << retrieval_ms << ",\"worker_ms\":" << ms(begin) << ",\"results\":[";
                bool first=true;
                for (const auto& hit:results) {
                    if (!first) out << ',';
                    first=false;
                    out << "{\"id\":" << hit.document.id << ",\"url\":" << quote(hit.document.url) << ",\"score\":" << hit.score << '}';
                }
                out << "]";
                if (execution_metadata) {
                    out << ",\"execution\":";
                    mse::writeExecution(out, execution, results.empty());
                }
                out << '}'; respond(out.str());
            }
        } else throw std::runtime_error("Unknown command");
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
    curl_global_cleanup(); return 0;
}
