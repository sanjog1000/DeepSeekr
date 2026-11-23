# DeepSeekr

DeepSeekr is a C++17 search engine for lexical, semantic, and hybrid retrieval.
It combines BM25 and FP16-backed vector search with optional CUDA acceleration.
The React application uses a Python HTTP gateway, which serves the UI and
supervises a native search worker.

## Retrieval and storage

- **Lexical search** uses BM25 over tokenized text. Hybrid search combines
  lexical and semantic ranks with reciprocal-rank fusion and a PageRank signal.
- **Vector search** uses a shared FP16 row store and cached cosine norms.
  The application supports exhaustive Flat search or an ANN route that
  combines HNSW and trained IVF-PQ. IVF-Flat and FlatPQ are available through
  the native library and benchmark.
- **CUDA** can score Flat FP16 rows and run the IVF-PQ centroid and residual
  scoring stages. HNSW, BM25, fusion, and exact shortlist reranking run on the
  CPU. The worker defaults to `cpu_only`. See the
  [execution policy guide](docs/EXECUTION_POLICY.md) for GPU selection and fallback.
- **Persistence** uses validated generations. Import or update into a new
  directory, then point a restarted gateway at it. Keep an earlier generation
  for rollback. The bundled starter snapshot contains 24 RFCs and supports
  lexical search without an encoder.

## Build and run the starter app

Use CMake 3.21+, a C++17 toolchain, libcurl and OpenSSL Crypto development
libraries, and their runtime dependencies. With MinGW, keep the compiler, link
libraries, and DLLs in the same toolchain. If CMake does not find OpenSSL,
pass the toolchain prefix as `-DOPENSSL_ROOT_DIR=<prefix>`. The gateway uses the Python 3.10+
standard library. For the frontend, use Node.js 22.12+ in the 22.x line, or
Node.js 24+, with npm. Run from the repository root.

```sh
cmake -S . -B .build/cpu -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=OFF -DENABLE_NATIVE_SIMD=OFF
cmake --build .build/cpu --config Release --parallel
ctest --test-dir .build/cpu -C Release --output-on-failure
npm --prefix frontend ci
npm --prefix frontend run build
python -m backend.server --worker .build/cpu/search_worker --snapshot state/rfc
```

On Windows use the generated `search_worker.exe`. Multi-configuration
generators may place the worker in a `Release/` subdirectory. Open
[the search app](http://127.0.0.1:8080). The gateway validates the snapshot
at startup and listens on loopback by default.

For native CUDA, use a toolkit and supported host compiler that can emit code
for your GPU. Configure a fresh build with `-DENABLE_CUDA=ON` and choose
`-DCMAKE_CUDA_ARCHITECTURES` explicitly. The retained Tesla T4 qualification
used architecture `75` with CUDA 13.0.88 on Linux. Check the configure output
and confirm the native backend was built. CMake can select the CPU stub when
compiler discovery fails. Use host-native SIMD only when the deployment CPU
supports the ISA selected at build time.

## Tests and operational guides

Set `DEEPSEEKR_WORKER` to the built worker's absolute path before running the
Python suite. Create the ignored `.work` directory first for the API test
report. Run frontend unit tests independently of the worker.

```sh
python -B -m unittest discover -s tests -v
npm --prefix frontend test
```

The [web app guide](docs/WEB_APP.md) covers the browser tests, corpus import,
and development server. Use the [pinned CPU encoder](docs/CPU_HYBRID_SEARCH.md)
to build a hybrid generation. The
[storage guide](docs/STORAGE_GENERATIONS.md) covers offline updates and
recovery. The legacy interactive CLI can start an external crawl when state
is missing. Use the gateway and bundled snapshot for the offline demo.

## Benchmarks and limits

The [benchmark guide](BENCHMARKING.md) describes seeded synthetic inputs,
per-query latency, Recall@10, trial settings, and serial rate reporting.
[Historical results](docs/BENCHMARK_HISTORY.md) distinguish native T4 timings
from CPU retrieval quality on Quora and from HTTP latency. Neither GPU latency
nor recall carries over automatically to another scale, model, or corpus.
Multi-device execution and production-scale memory, latency, and recovery
limits have limited qualification. See [private deployment](docs/DEPLOYMENT_OPERATIONS.md)
for the supported local operating model.

## Repository layout

| Path | Contents |
| --- | --- |
| `include/`, `src/` | Native engine, index implementations, storage, and CUDA backend |
| `backend/` | Native worker adapter, HTTP gateway, and offline generation tools |
| `frontend/` | React UI, TypeScript tests, and browser tests |
| `tests/`, `benchmarks/`, `scripts/` | Regression tests, benchmark drivers, and tooling |
| `corpus/rfc/`, `state/rfc/` | RFC source provenance, corpus, and immutable lexical snapshot |
| `docs/`, `deploy/` | Architecture, operating guides, and private deployment examples |

Keep generated state, model files, and benchmark inputs under `.work/` and
builds under `.build/`. The [RFC source manifest](corpus/rfc/sources.json)
records the original source URLs and checksums.


## License

DeepSeekr's original source code and project documentation are
licensed under the Apache License, Version 2.0.

See the [LICENSE](LICENSE) file for the complete terms.

### Third-party content

The bundled starter corpus contains 24 Request for Comments (RFC)
documents published by the RFC Editor. These documents retain
their original authorship, copyright notices, and applicable
IETF Trust licensing terms.

The RFC documents are not relicensed under DeepSeekr's
Apache-2.0 license.

Original RFC URLs and SHA-256 checksums are recorded in
[corpus/rfc/sources.json](corpus/rfc/sources.json).

RFC redistribution and reuse are subject to the
[IETF Trust Legal Provisions](https://trustee.ietf.org/documents/trust-legal-provisions/tlp-5/).

External model weights, dependencies, and other third-party
artifacts remain subject to their respective licenses.
