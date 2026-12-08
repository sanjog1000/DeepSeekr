# DeepSeekr

DeepSeekr is a C++17/CUDA hybrid search engine for indexed document collections. It combines CPU approximate nearest-neighbor (ANN) indexes, native CUDA vector search, BM25 and hybrid ranking over persistent snapshot generations, with a Python HTTP gateway and a React frontend.

[CPU benchmarks](#cpu-performance) · [CUDA benchmarks](#cuda-performance) · [High-recall IVF-PQ](#high-recall-ivf-pq) · [Quickstart](#quickstart)

## Search interface

![DeepSeekr search interface](assets/deepseekr-home.png)

*DeepSeekr's local search interface in dark mode.*

## Performance at a glance

| Experiment | Measured result | Operating point |
| --- | --- | --- |
| [Windows CPU index sweep](#matched-five-index-benchmark) | IVF-Flat **0.0624 ms**, HNSW **0.0645 ms** p50 | Native search, 8,192 × 128D, K=10. All five indexes reached 0.99875 Recall@10. |
| [CPU semantic HTTP](#cpu-before-and-after) | **49.64 → 37.83 ms** p50 | 100K Quora vectors, one client, standard profile. Ordered IDs and scores matched. |
| [Historical T4 Flat FP16](#round-7b-flat-fp16) | **11.615 → 4.461 ms** warm p50, **2.60×** speedup | Matched CPU to CUDA, 100K × 384D synthetic fixture, 1.0000 Recall@10. |
| [Historical T4 IVF-PQ](#round-7b-ivf-pq) | **1.356 → 1.136 ms** warm p50 | Matched CPU to CUDA, 100K × 384D synthetic fixture, **0.4550 Recall@10**. |
| [Quora high-recall profile](#high-recall-ivf-pq) | **0.9944 → 0.9989 Recall@10** | 90 independent queries. One-client CPU HTTP p50 rose from 37.83 to 42.41 ms. |

## Architecture

```mermaid
flowchart TD
    User["User / React search"] --> Gateway["Python HTTP gateway"]
    Gateway -->|Framed IPC| Worker["Native C++ worker"]
    Snapshot[("Persisted generation")] --> Worker
    Worker -->|Lexical or hybrid| Lexical["BM25"]
    Worker -->|Semantic or hybrid| Route{"Vector execution policy"}
    Route -->|CPU| Cpu["CPU vector indexes"]
    Route -->|Eligible CUDA route| Gpu["CUDA Flat FP16 or IVF-PQ"]
    Gpu -. Preferred fallback .-> Cpu
    Lexical --> Rank["Ranking and fusion"]
    Cpu --> Rank
    Gpu --> Rank
    Rank --> Results["Ranked hits via gateway to React"]
```

The worker calls the configured encoder for semantic requests. Its default ANN route can combine HNSW and IVF-PQ candidates. Hybrid search uses reciprocal-rank fusion with lexical and semantic ranks and a PageRank signal. The gateway validates the generation, supervises the worker and joins ranked document IDs to metadata before returning results. Offline tools publish new immutable generations for ingestion and bounded updates. [Engine architecture](docs/ARCHITECTURE.md) · [Snapshot operations](docs/STORAGE_GENERATIONS.md)

## CPU performance

### CPU indexes

All five implementations share an FP16 vector repository with cached cosine norms. PQ saves space for candidate codes and still retains the shared FP16 rows for exact reranking.

| Index | Search and storage |
| --- | --- |
| Flat | Exhaustive cosine over live FP16 rows. The exact reference for stored vectors, with no separate index structure. |
| HNSW | Traverses a layered proximity graph and scores visited vectors by cosine. Graph links add memory and construction cost. |
| IVF-Flat | Routes the query to selected centroid lists, then scores their posted rows exactly. The number of probed lists trades scan cost against candidate coverage. |
| FlatPQ | Scans compact product-quantized codes and exactly reranks a shortlist. It carries codes and a trained codebook. |
| IVF-PQ | Scans PQ codes only in selected lists before exact reranking. It carries centroids, postings and codebooks. Both list coverage and shortlist quality affect recall. |

### Matched five-index benchmark

**P4 Windows native search.** An 8,192 × 128D clustered synthetic fixture, 160 held-out queries, K=10 and 640 timed searches per index and build. The four processes per build each warmed all 160 queries, with two alternating ABBA blocks. Both builds used UCRT64 GCC 14.2.0, Release and native SIMD on the same x86-64 host. Lower latency is better.

```mermaid
xychart-beta horizontal
    title "Windows CPU index sweep"
    x-axis ["Flat", "HNSW", "IVF-Flat", "FlatPQ", "IVF-PQ"]
    y-axis "Native p50 (ms)" 0 --> 0.25
    bar [0.1431, 0.0645, 0.0624, 0.1947, 0.0884]
```

| Release index | p50 (ms) | p95 (ms) | p99 (ms) | Recall@10 |
| --- | ---: | ---: | ---: | ---: |
| Flat | 0.1431 | 0.3252 | 0.3889 | 0.99875 |
| HNSW | 0.0645 | 0.1420 | 0.2294 | 0.99875 |
| IVF-Flat | 0.0624 | 0.1418 | 0.2114 | 0.99875 |
| FlatPQ | 0.1947 | 0.3414 | 0.4881 | 0.99875 |
| IVF-PQ | 0.0884 | 0.1944 | 0.2658 | 0.99875 |

Recall uses exact FAISS inner-product neighbors on normalized FP32 input. The engine scores stored FP16 rows, so even Flat can differ from that reference. This sweep used 32 IVF lists, an eight-probe floor, PQ M16/Ks16, HNSW M16/efSearch 128 and a serial outer query loop. Flat's internal row partitioning was eligible at this size, with up to two workers for 8,192 rows under the recorded policy. [Benchmark protocol](BENCHMARKING.md)

### CPU before and after

**P4 Windows semantic HTTP.** The retained P0–P2 worker baseline and release standard profile served the same 100K × 384D Quora generation with the same pinned local CPU encoder. Each operating point used the same 90 held-out texts, with ten control requests first. The chart shows one-client loopback HTTP p50, including encoding, worker IPC and gateway processing. Lower latency is better.

```mermaid
xychart-beta horizontal
    title "Quora CPU semantic HTTP before and after"
    x-axis ["P0-P2 baseline", "Release standard"]
    y-axis "One-client HTTP p50 (ms)" 0 --> 60
    bar [49.64, 37.83]
```

| Build | Clients | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (req/s) | Exact top-10 overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P0–P2 baseline | 1 | 49.64 | 87.29 | 112.51 | 18.35 | 0.9944 |
| Release standard | 1 | 37.83 | 67.65 | 110.21 | 23.26 | 0.9944 |
| P0–P2 baseline | 4 | 187.45 | 274.37 | 344.89 | 20.55 | 0.9944 |
| Release standard | 4 | 162.47 | 285.66 | 358.73 | 21.53 | 0.9944 |

The two builds returned identical ordered IDs and scores. At four clients, p50 fell and throughput rose while p95 and p99 increased. The four-client figures include queueing. The HTTP profiles ran in a fixed process order, so these are observed changes for that run.

The matched native sweep showed a smaller change across builds. Index-level median-of-process p50 changes ranged from −3.0% to +1.8%. In the fixed-affinity follow-up, HNSW median process p95 moved from 0.0928 to 0.0962 ms, and IVF-Flat from 0.0946 to 0.0926 ms. The source uses SIMD cosine scoring, a guarded persistent Flat worker pool, bounded candidate selection and batched exact PQ reranking. The native comparison measures search calls. The HTTP comparison captures the combined application path. [CPU search and reranking protocol](BENCHMARKING.md)

## CUDA performance

Flat FP16 scores live rows with CUDA and can reuse a device-resident copy of the vector generation. IVF-PQ can run centroid routing and residual scoring on CUDA, with reusable scratch storage and exact shortlist reranking on the host. CPU and CUDA IVF-PQ use the same trained model and cosine semantics. HNSW traversal stays on the CPU.

| `DEEPSEEKR_GPU_POLICY` | Behavior |
| --- | --- |
| `cpu_only` | Uses CPU search without probing CUDA. This is the worker default. |
| `gpu_preferred` | Tries eligible CUDA work and falls back to CPU when that work fails or is unavailable. This is the CLI default. |
| `gpu_required` | Requires eligible CUDA work to succeed and returns an error otherwise. |

`DEEPSEEKR_SEMANTIC_ROUTE` selects `ann` or exhaustive `flat`. Lexical requests skip semantic execution. The policy enforces device eligibility and failure handling. It uses no latency estimate. [Execution policy and diagnostics](docs/EXECUTION_POLICY.md)

### Round 7B Flat FP16

**Historical native Release on a Tesla T4 (SM75).** The 100K × 384D synthetic fixture contained 99,601 live rows and used K=10. Both builds and policies used the same archived query workload. The historical report records three alternating matched trials, 20 warmups per policy and 1,002 warm timed samples per configuration. Lower latency is better.

```mermaid
xychart-beta horizontal
    title "T4 Flat FP16 at 100K by 384D"
    x-axis ["Original GPU", "Matched CPU", "Optimized GPU"]
    y-axis "Warm native p50 (ms)" 0 --> 60
    bar [54.698, 11.615, 4.461]
```

| Configuration | p50 (ms) | p95 (ms) | p99 (ms) | Recall@10 |
| --- | ---: | ---: | ---: | ---: |
| Original GPU | 54.698 | 80.313 | 89.849 | 1.0000 |
| Matched CPU | 11.615 | 19.161 | 21.415 | 1.0000 |
| Optimized GPU | 4.461 | 8.336 | 8.750 | 1.0000 |

The optimized GPU delivered a **2.60× warm p50 speedup over the matched CPU** and **12.26× over the original GPU**. The historical profile recorded host-to-device traffic falling from 77,301,536 to 1,536 bytes per query after the optimization, consistent with reusing resident rows. The first optimized GPU request took 420.625 ms in the principal process, illustrating the cost hidden by warm measurements. [Historical T4 source and archive identity](docs/BENCHMARK_HISTORY.md)

### Round 7B IVF-PQ

**Historical native Release on the same T4, 100K × 384D, K=10.** The model used 32 lists, a two-probe floor, an 8% scan floor, M16/Ks16 and a 192-candidate exact rerank cap. **All configurations reached 0.4550 Recall@10.** The comparison establishes a speedup at this low-recall operating point. High-recall IVF-PQ is evaluated separately below. Lower latency is better.

```mermaid
xychart-beta horizontal
    title "T4 IVF-PQ at 100K by 384D"
    x-axis ["Original GPU", "Matched CPU", "Optimized GPU"]
    y-axis "Warm native p50 (ms)" 0 --> 2
    bar [1.778, 1.356, 1.136]
```

| Configuration | p50 (ms) | p95 (ms) | p99 (ms) | Recall@10 |
| --- | ---: | ---: | ---: | ---: |
| Original GPU | 1.778 | 2.511 | 3.237 | 0.4550 |
| Matched CPU | 1.356 | 1.804 | 2.080 | 0.4550 |
| Optimized GPU | 1.136 | 1.453 | 1.703 | 0.4550 |

The optimized GPU delivered a **1.19× warm p50 speedup over the matched CPU** and **1.57× over the original GPU**. The historical quality audit found that at this configuration PQ shortlisting excluded 218 of 400 exact neighbors before reranking. The first optimized GPU request took 224.869 ms in the principal process. [Historical IVF-PQ parameters](docs/BENCHMARK_HISTORY.md)

### Where the GPU helped

These are the ten matched Round 7B CPU and optimized T4 operating points. The chart shows **CPU p50 ÷ GPU p50**. Above the 1× line, CUDA had lower latency. Below it, CPU had lower latency. The frozen fixture is 384D and `PQ` here denotes IVF-PQ.

```mermaid
xychart-beta horizontal
    title "Round 7B CPU and T4 crossover"
    x-axis ["Flat 1.28K", "Flat 10K/128", "Flat 10K/384", "Flat 100K/128", "Flat 100K/384", "PQ 1.28K", "PQ 10K/128", "PQ 10K/384", "PQ 100K/128", "PQ 100K/384"]
    y-axis "CPU p50 / GPU p50 (ratio)" 0 --> 3
    bar [1.94, 0.87, 1.61, 1.23, 2.60, 0.31, 0.59, 0.47, 1.31, 1.19]
    line [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
```

| Round 7B fixture | Index | CPU p50 (ms) | CUDA p50 (ms) | CPU / GPU | Lower p50 | Recall@10 |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| Frozen 1,280 × 384D | Flat FP16 | 0.182 | 0.094 | 1.94× | CUDA | 1.0000 |
| 10K × 128D | Flat FP16 | 0.486 | 0.560 | 0.87× | CPU | 1.0000 |
| 10K × 384D | Flat FP16 | 1.178 | 0.733 | 1.61× | CUDA | 1.0000 |
| 100K × 128D | Flat FP16 | 4.571 | 3.719 | 1.23× | CUDA | 1.0000 |
| 100K × 384D | Flat FP16 | 11.615 | 4.461 | 2.60× | CUDA | 1.0000 |
| Frozen 1,280 × 384D | IVF-PQ | 0.058 | 0.190 | 0.31× | CPU | 1.0000 |
| 10K × 128D | IVF-PQ | 0.160 | 0.272 | 0.59× | CPU | 1.0000 |
| 10K × 384D | IVF-PQ | 0.142 | 0.304 | 0.47× | CPU | 1.0000 |
| 100K × 128D | IVF-PQ | 1.349 | 1.028 | 1.31× | CUDA | 0.6425 |
| 100K × 384D | IVF-PQ | 1.356 | 1.136 | 1.19× | CUDA | 0.4550 |

CUDA led on six of ten warm p50 comparisons. Both 100K Flat scans favored CUDA at full measured recall. CPU led on all three smaller IVF-PQ fixtures. Both 100K IVF-PQ wins came at lower recall than Flat. Native results exclude encoder and HTTP overhead. The historical application run used a separate fixture and a deterministic encoder.

## High-recall IVF-PQ

**P3/P4 Quora CPU study.** The BEIR Quora checkpoint contained 100,000 live 384D MiniLM vectors. The study used 90 independently worded held-out queries and an exhaustive float64 cosine reference over stored FP16 rows. The ten calibration texts were separate from the evaluation set.

Set `DEEPSEEKR_IVFPQ_PROFILE=high_recall` before starting the gateway to increase the worker's IVF-PQ exact shortlist budget from 1,024 to 1,536. Both settings use the same generation and trained model (64 lists, 16-probe floor, 85% scan floor, M48/Ks64). The profile applies to the ANN route. The CLI continues to use its existing larger budget. Restart with `standard` or with the variable unset to restore the default. [Profile behavior](docs/EXECUTION_POLICY.md) · [Pinned CPU encoder](docs/CPU_HYBRID_SEARCH.md)

The recall chart counts missed neighbors out of the same 900 exact top-10 positions. The latency chart uses the corresponding one-client CPU HTTP experiment. Lower is better for both measures.

```mermaid
xychart-beta horizontal
    title "Quora IVF-PQ exact neighbors missed"
    x-axis ["Standard", "High recall"]
    y-axis "Misses out of 900" 0 --> 6
    bar [5, 1]
```

```mermaid
xychart-beta horizontal
    title "Quora CPU semantic HTTP by profile"
    x-axis ["Standard", "High recall"]
    y-axis "One-client HTTP p50 (ms)" 0 --> 50
    bar [37.83, 42.41]
```

| Profile | Exact neighbors found | Recall@10 | Direct CPU IVF-PQ p50 (ms) | CPU HTTP p50 / p95 / p99 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Standard | 895 / 900 | 0.9944 | 6.349 | 37.83 / 67.65 / 110.21 |
| High recall | 899 / 900 | 0.9989 | 9.110 | 42.41 / 71.38 / 85.43 |

The wider shortlist recovered four neighbors. The remaining missed neighbor fell outside the probed lists. The direct CPU measurements time IVF-PQ search calls. The corresponding HTTP top-10 overlaps were also 0.9944 and 0.9989. The result applies to this Quora checkpoint, encoder and query set.

Two historical tuning candidates exceeded 0.99 Recall@10 on the 384D synthetic holdout but fell below 0.75 on Quora. In the later native T4 sweep, the 64-list candidate reached 0.9977 on that synthetic holdout on both devices, with p50 of 1.257 ms on CPU and 1.461 ms on CUDA. Real-data CUDA performance for the Quora high-recall model remains unmeasured in this study.

## Benchmark methodology

- **Latency.** p50, p95 and p99 are the median, 95th and 99th percentiles. The Windows CPU sweep pools per-query samples and interpolates at `(n − 1) × p`. Native search times cover the query search call. Worker IPC and end-to-end HTTP add different costs. HTTP throughput is completed requests over elapsed batch time.
- **Recall.** Recall@10 is the fraction of exact top-ten positions recovered, averaged over queries. The five-index CPU study compares against FAISS FP32 inner product on normalized inputs. The T4 reference and the Quora study use exhaustive cosine over live FP16 rows. The historical 100K synthetic cohort includes 40 deterministic corpus-row queries with live self-matches. The later synthetic holdout used 128 independent queries, and the Quora study used 90 independent texts. Hybrid rank fusion optimizes a different objective from pure cosine overlap.
- **Hardware and build.** Windows comparisons used the same x86-64 machine and native-SIMD GCC 14.2.0 Release builds. The retained Windows records omit the CPU model. Round 7B used one Tesla T4 and native SM75 Release executables, with the CPU policy measured on the same host. The later P4 native T4 session recorded an Intel Xeon at 2.00 GHz with two logical CPUs, GCC 13.3.0 and CUDA 13.0.88.
- **Warm and cold runs.** Each headline comparison uses warmed samples with the recorded query counts and matching configurations. The cold T4 examples are first-query observations. GPU initialization and residency costs depend on the context and data size.
- **Speedup.** Divide the reference p50 by the candidate p50. For Round 7B Flat, `11.615 ÷ 4.461 = 2.60×` against the matched CPU and `54.698 ÷ 4.461 = 12.26×` against the original GPU after rounding. Crossover ratios use the displayed p50s, which are rounded to three decimal places.
- **Scope.** The comparisons describe individual hosts and fixtures. CPU regressions can move with host contention, especially at the tail. GPU benefits vary with scan size, residency and index settings. The seeded reproduction recipe is documented with build flags, warmups and input hashes. [Benchmark reproduction](BENCHMARKING.md) · [Historical T4 summary](docs/BENCHMARK_HISTORY.md)

The retained engineering records below identify the source of each measurement group. The commands and public methodology are in the linked guides above.

| Measurement | Retained record |
| --- | --- |
| Windows five-index sweep | P4 `search-*.csv`, `cpu-search-summary.json` and `P4_PERFORMANCE_REGRESSION.md` |
| Quora CPU HTTP and direct recall | P4 `application-summary.json` and P3 `release-summary.json`, summarized in `P3_RECALL_QUALITY_REPORT.md` and `P4_PERFORMANCE_REGRESSION.md` |
| Historical native T4 | `round7b-native.md`, `round7b-acceptance.md` and `round6q-historical.md`, accepted Round 6 source `b8a91d8…` |
| Later native T4 and Windows qualification | `P4_CPU_CUDA_QUALIFICATION.md` and `FINAL_RELEASE_READINESS.md`, release manifest `32f42b9…` |

## Correctness and validation

| Qualification | Recorded result |
| --- | --- |
| Latest retained Windows release-copy checks | **7/7** portable CTests, **7/7** native-SIMD CTests, **51/51** Python gateway/worker tests, **23/23** frontend unit tests and **14/14** desktop/mobile Chromium tests. Snapshot replay matched **2,000** ordered hits and scores across all five CPU indexes. |
| Native Linux T4 qualification | **9/9** ordinary CTests and **3/3** CUDA fault CTests. Covered ordered CPU/GPU parity on synthetic queries, score tolerance, residency and context reset, hidden-device fallback and required-policy rejection. Concurrent worker checks and injected allocation, execution and PQ download failures exercised recovery. |
| Sanitizers on the native Linux host | CUDA Compute Sanitizer memcheck with leak checking, initcheck, racecheck and synccheck passed. Host ASan and UBSan passed. TSan passed **7/7** with a fixed process layout after four startup mapping errors in the initial run. |
| Generation integrity | Validated immutable publication and transactional load, rejected generations with concurrent readers, and checked ANN insertion rollback and snapshot compatibility. |

The Windows release-copy run exercised the CPU and CUDA-stub policies. The Windows CUDA toolkit lacked a supported host compiler configuration, so that run omitted native CUDA. The native results came from the separate Linux/T4 qualification. [Execution qualification procedures](docs/EXECUTION_POLICY.md) · [Generation validation](docs/STORAGE_GENERATIONS.md)

## Quickstart

Install CMake 3.21+, a C++17 compiler, libcurl and OpenSSL Crypto development libraries, and their runtime dependencies. Use matching libraries for the compiler toolchain on MinGW. For the web app, use Python 3.10+ and a Node.js version accepted by the frontend lockfile, such as Node.js 22.12+ on the 22.x line.

### Build and run the local search app

```sh
cmake -S . -B .build/cpu -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=OFF -DENABLE_NATIVE_SIMD=OFF
cmake --build .build/cpu --config Release --parallel
ctest --test-dir .build/cpu -C Release --output-on-failure
npm --prefix frontend ci
npm --prefix frontend run build
python -m backend.server --worker .build/cpu/search_worker --snapshot state/rfc
```

Use the generated worker path for your platform and generator, including `.exe` on Windows or a `Release` subdirectory if applicable. The gateway verifies the bundled **24-RFC lexical snapshot** at startup. The lexical path runs without an embedding model or crawler. Try **TCP congestion control** in the browser. [Open the local search app](http://127.0.0.1:8080)

For corpus import and hybrid retrieval, see the [web app guide](docs/WEB_APP.md) and the [pinned MiniLM setup](docs/CPU_HYBRID_SEARCH.md).

### Optional CUDA build

Install the CUDA Toolkit and a supported host compiler. The command below targets the T4. Set the architecture for your device. CMake reports CPU-stub selection if it cannot find a CUDA compiler.

```sh
cmake -S . -B .build/cuda -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build .build/cuda --config Release --parallel
ctest --test-dir .build/cuda -C Release --output-on-failure
```

Use the CUDA build's `search_worker` with a hybrid generation and choose a GPU policy for vector requests. Native SIMD targets the build host's instruction set when enabled. `-DBUILD_TESTING=OFF` omits test targets. [CUDA and Colab setup](COLAB_SETUP.md) · [Private deployment guide](docs/DEPLOYMENT_OPERATIONS.md)

### Gateway and browser tests

From the repository root, stop the local gateway so Playwright can launch its own instance. With the frontend built, run the following in a POSIX shell. In PowerShell, use `$env:DEEPSEEKR_WORKER` with your generated worker path.

```sh
export DEEPSEEKR_WORKER=.build/cpu/search_worker
python -B -m unittest discover -s tests -v
npm --prefix frontend test
(cd frontend && npx playwright install chromium)
npm --prefix frontend run test:e2e
```

Keep builds in `.build/` and generated datasets, snapshots and reports in `.work/`. [Frontend development and test configuration](docs/WEB_APP.md)

## Repository map

| Path | Contents |
| --- | --- |
| `include/` and `src/` | Native search, ranking, vector indexes, persistence, CUDA and crawler implementation |
| `backend/` and `frontend/` | Python gateway, native worker entry point, offline generation tools and React UI |
| `tests/`, `benchmarks/` and `scripts/` | Regression tests, benchmark drivers, workload generation and encoder services |
| `corpus/rfc/` and `state/rfc/` | RFC source corpus and provenance, plus the bundled lexical snapshot |
| `docs/` | Architecture, execution, benchmarking history, storage and operations |

## Limitations

- CUDA startup and device residency consume time and memory. Warm single-host measurements establish fixture-level results. Multi-device execution, real-data native service latency under sustained load and deployment-scale HNSW memory and tail latency remain open.
- Approximate retrieval quality depends on the corpus, encoder and candidate budgets. Semantic and hybrid deployments need independently obtained model artifacts that match the snapshot identity.
- Load trusted snapshots. File hashes check integrity against the manifest. The manifest provides no signature or source authentication. Whole-generation save and restore scale with the collection, and tombstones consume storage. Windows power-loss durability remains unverified. [Storage guarantees](docs/STORAGE_GENERATIONS.md)
- Standalone BM25 insertion and in-place multi-index training retain partial-update exception boundaries if a later allocation or training step fails. Offline generation publication stages changes separately. [Generation operations](docs/STORAGE_GENERATIONS.md)

## License and attribution

DeepSeekr is licensed under the Apache License 2.0. See [LICENSE](LICENSE).

The bundled RFC documents were sourced from the RFC Editor and retain their separate applicable terms, including applicable IETF Trust provisions. The provenance manifest lists the source URLs and hashes. [RFC provenance](corpus/rfc/sources.json) · [RFC Editor usage terms](https://www.rfc-editor.org/series/rfc-use/)

Independently obtained model artifacts and third-party dependencies retain their respective licenses.
