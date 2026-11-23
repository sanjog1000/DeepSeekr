# Reproducible CPU ANN benchmarking

The file benchmark measures Flat, HNSW, IVF-Flat, FlatPQ and IVF-PQ. See
[the historical T4 summary](docs/BENCHMARK_HISTORY.md) for the CUDA baseline.

## 1. Build the exact target you intend to measure

Use a separate build directory so an older build cannot accidentally supply the executable. On Linux:

```bash
cmake -S . -B .build/cpu-bench \
  -DENABLE_CUDA=OFF \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_NATIVE_SIMD=ON \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build .build/cpu-bench -j2
ctest --test-dir .build/cpu-bench --output-on-failure
```

`CMakeLists.txt` defaults single-configuration generators to `Release` only when the caller has not supplied a build type. It does not override an explicit `Debug`, `RelWithDebInfo`, or `MinSizeRel` selection. Multi-configuration generators must be built with `--config Release`.

`ENABLE_NATIVE_SIMD=ON` enables `-march=native` on GCC/Clang or `/arch:AVX2` on MSVC for the core library. This is appropriate when measuring performance on the same machine, but results are not directly comparable across different CPU models or different SIMD settings. Set it to `OFF` if you specifically need a more portable instruction baseline, and do not mix those results with native-SIMD results.

## 2. Recreate the seeded 100k x 128 workload

The binary data files are intentionally not committed to the source archive. Generate the same clustered synthetic-workload recipe used by the project's Colab benchmark notebook:

```bash
python -m pip install -r scripts/benchmark_requirements.txt
python scripts/generate_ann_benchmark_data.py \
  --n 100000 --d 128 --nq 200 --k 10 --seed 1 \
  --output-dir .work/benchmark-100k
```

This creates:

- `base_100000.f32`: 100,000 row-major FP32 vectors.
- `queries_100000.f32`: 200 row-major FP32 query vectors.
- `ground_truth_100000.i32`: exact top-10 IDs from FAISS `IndexFlatIP`, stored as zero-based int32 values.
- `data_manifest.json`: generation parameters, dependency versions, file sizes, and SHA-256 hashes.

The data generator mirrors the seeded NumPy recipe (NumPy `default_rng`, clustered vectors, sigma 0.6 noise, L2 normalization, seed 1) and uses exact FAISS inner-product ground truth. Keep the manifest with benchmark output. If the generated file hashes differ between environments, treat those workloads as different until explained.

## 3. Run repeated CPU trials with warm-up

```bash
python scripts/run_cpu_benchmark.py \
  --build-dir .build/cpu-bench \
  --base .work/benchmark-100k/base_100000.f32 \
  --queries .work/benchmark-100k/queries_100000.f32 \
  --ground-truth .work/benchmark-100k/ground_truth_100000.i32 \
  --n 100000 --d 128 --nq 200 \
  --nlist 256 --nprobe 16 \
  --indexes flat,hnsw,ivfflat,flatpq,ivfpq \
  --trials 3 --warmup-queries 200
```

Each independent trial builds/trains its index (where applicable), executes the configured number of unmeasured warm-up queries (200 by default, covering the full query set), then measures all 200 queries. The index is reconstructed for every trial. Repository loading is reported separately and excluded from index build time. Query-vector construction and recall calculation are excluded from each search-call timer.

The output is printed as `META`, `RESULT`, `TRIAL`, and `SUMMARY` records. The runner also writes `benchmark_stdout.txt`, `benchmark_stderr.txt`, and `run_manifest.json` beneath `.work/benchmarks/`. The manifest records the command and settings, machine/OS/CPU information where available, the CMake cache, representative compile commands, input sizes, and SHA-256 hashes. Do not publish a result without keeping this manifest.

`MSE_TRIALS` defaults to 3 and `MSE_WARMUP_QUERIES` defaults to `NQ`, so all 200 queries are warmed once before each trial. Invalid numeric environment values fail instead of silently falling back to a different configuration. The `MSE_WHICH`, `NLIST`, and `NPROBE` settings are also emitted in the benchmark metadata.

For `MSE-IVF-PQ`, each `TRIAL` and `SUMMARY` also reports `candidate_recall10`. This is the fraction of exact ground-truth top-10 IDs found in the selected IVF lists *before* PQ approximation and shortlist reranking. The diagnostic runs in a separate pass after all timed queries for a trial, not immediately before each measured search. This avoids pre-warming list IDs or repository metadata for the query being timed and does not inflate reported p50/p95/p99 query latency. Read it together with `recall10`: low candidate recall indicates the main loss is coarse routing/list coverage; high candidate recall but low final recall points toward PQ scoring or shortlist selection. A perfect candidate recall does not mean the approximate ranker is correct.

The CPU IVF-PQ path uses cosine-aware centroid routing, estimates cosine similarity against the reconstructed PQ vector, then exact-reranks up to `max(128, 4 * top_k)` candidates with a batch FP16-backed cosine scorer that computes the query norm once and uses cached squared norms of database vectors. Cached inverse reconstructed-vector norms avoid per-candidate divisions. Candidate codes are referenced in-place instead of copied into a per-query flattened buffer, and scratch buffers are reused across probed lists. When all IVF lists are probed, the CPU path deliberately uses exact repository scoring over the full candidate set; this is a correctness invariant, not the expected approximate-search latency mode. CUDA searches use the same trained model. See [execution policy](docs/EXECUTION_POLICY.md).

## 4. Reproduce the no-query-warm-up protocol separately

For a separate result intended to mirror a one-pass, no-warm-up measurement, run:

```bash
python scripts/run_cpu_benchmark.py \
  --build-dir .build/cpu-bench \
  --base .work/benchmark-100k/base_100000.f32 \
  --queries .work/benchmark-100k/queries_100000.f32 \
  --ground-truth .work/benchmark-100k/ground_truth_100000.i32 \
  --n 100000 --d 128 --nq 200 \
  --indexes flat,ivfflat,ivfpq --trials 1 --warmup-queries 0
```

This reproduces the old *absence of an explicit query warm-up pass* only; it does not guarantee cold CPU caches or cold process state, especially when multiple trials run in one process. It does not make results identical if the compiler flags, machine, parameters, input hashes, or timing implementation differ. Keep this result separate from the warmed repeated-trial baseline; do not combine the two.

## 5. Output semantics and fair comparisons

- **Ground truth:** the raw ground-truth file must contain exactly `NQ * 10` zero-based IDs in `[0, N)`, with uniqueness within each query's top ten. Non-finite input values, invalid IDs, duplicate IDs, wrong file sizes, unknown index names, and invalid `NPROBE > NLIST` fail validation.
- **Recall@10:** total exact-neighbor hits divided by `NQ * 10` for each trial. MSE stores database vectors as FP16; ground truth is computed on the generated FP32 vectors. This is intentional, but precision needs to be disclosed.
- **Percentiles:** p50, p95, and p99 use linear interpolation at `(n - 1) * p`, matching NumPy's default linear percentile method. Per-trial values are reported; the summary reports the median across trials.
- **QPS:** `serial_qps` is `1000 / mean measured search-call latency`. It is a serial latency-derived rate, not a concurrent throughput test.
- **Build time:** repository loading is excluded. HNSW reports graph construction; IVF/PQ indexes report training/construction. Flat has no separate index build phase, so its build time is `NA` in the new output rather than a misleading measured zero.
- **Threads:** The outer query loop runs serially, but `FlatIndex` internally parallelizes large exhaustive scans when `N >= 8192`, `top_k <= 256`, and query values are finite. It uses up to eight row-partition workers (bounded by reported hardware concurrency and roughly one worker per 4,096 rows); a process-wide lease prevents concurrent Flat calls from each creating a separate worker team. Smaller scans and high-`top_k` searches stay serial. The benchmark metadata records this policy explicitly. `serial_qps` remains `1000 / mean query latency`; for Flat it is a latency-derived rate for a single outer query loop, **not** a single-core throughput number. For external-library comparisons, disclose internal worker counts and compare single-thread and parallel results separately.
- **Hardware/compiler:** native SIMD is host-specific. Compare target and achieved values only when the CPU model, compiler, build type, flags, thread policy, data hashes, index parameters, and timing protocol match. Record any differences explicitly.
- **No undocumented expectations:** the benchmark reports measurements; it does not guarantee or encode target thresholds. A missing historical target file or notebook must not be replaced by guessed values.

## Matched CPU and CUDA runs

Build a native CUDA Release executable. Use the same executable, input files,
index parameters, warmups and number of trials for both policies. Keep the
per-query latency CSVs and build metadata. This file workload can be
generated at 100,000 × 384D by passing `--n 100000 --d 384` to the generator.

On a POSIX shell, select the two CUDA-capable routes for each run.

    export MSE_WHICH=flat,ivfpq
    unset MSE_BENCHMARK_GPU_REQUIRED
    MSE_LATENCIES_FILE=.work/cpu.csv .build/cuda/ann_benchmark BASE.f32 QUERIES.f32 GT.i32 100000 384 200
    MSE_BENCHMARK_GPU_REQUIRED=1 MSE_LATENCIES_FILE=.work/gpu.csv .build/cuda/ann_benchmark BASE.f32 QUERIES.f32 GT.i32 100000 384 200

Substitute the generated file paths. For Windows, set the equivalent
environment variables and use the generated executable path.
`MSE_PQ_KS` can select an explicit codebook size, up to 256. The default
file-benchmark value is 256. Record it with the model parameters.
The GPU-required run fails if CUDA cannot execute an eligible query.
The [historical Round 7B measurements](docs/BENCHMARK_HISTORY.md) used a
separate archived fixture and driver.
