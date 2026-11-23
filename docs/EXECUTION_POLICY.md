# CPU and CUDA execution policy

The worker defaults to `cpu_only`. The CLI defaults to `gpu_preferred`.
Set `DEEPSEEKR_GPU_POLICY` to override either default.
Set `DEEPSEEKR_SEMANTIC_ROUTE=flat` for exhaustive FP16 cosine, or `ann` for
the configured ANN route. CUDA accelerates Flat FP16 and the IVF-PQ part
of ANN. Lexical requests skip semantic work.

| Policy | Behavior |
| --- | --- |
| `cpu_only` | Run semantic retrieval on the CPU without probing CUDA |
| `gpu_preferred` | Try CUDA on an eligible route and restart on CPU if CUDA work fails or is unavailable |
| `gpu_required` | Require eligible GPU work and return a failure when it cannot complete |

`DEEPSEEKR_GPU_DIAGNOSTICS=1` includes execution metadata in CPU-only replies.
GPU requests report policy, outcome, index, availability, reason, and
attempted and completed masks. Flat uses bit 1. IVF-PQ uses bit 2 for
centroid routing and bit 4 for residual scoring. An exact-rerank shortcut
can complete with mask 2. Full CUDA IVF-PQ work uses mask 6. Device ordinals
and CUDA runtime details stay in local diagnostics.

| HTTP response | Condition |
| --- | --- |
| 400 `no_searchable_terms` | Query contains no searchable words |
| 502 `invalid_semantic_query` | Decoded vector fails the semantic contract |
| 503 `embedding_unavailable` | Encoder unavailable or its identity or framing is incompatible |
| 503 `gpu_unsupported_index`, `gpu_unavailable`, `gpu_operation_failed`, `gpu_no_work` | GPU-required work cannot complete |
| 503 `protocol_error` | Invalid worker frame, result, error code or correlation. The gateway retires the channel |
| 503 `unavailable` | Worker channel unavailable or recovering |
| 504 `timeout` | Worker deadline elapsed. The gateway retires the channel |

`embedding_failures` counts explicit encoder-unavailable replies.
`DEEPSEEKR_LEGACY_RERANK` and `DEEPSEEKR_CALIBRATED_RRF` are presence-based
compatibility switches. Unset them to disable them. The legacy reranker
takes precedence when both are set.

## IVF-PQ recall profile

Set `DEEPSEEKR_IVFPQ_PROFILE=high_recall` before starting the CLI or the
web gateway. The gateway passes the setting to its worker. The default
`standard` keeps the existing budgets and favors lower exact-rerank cost.
In the worker, high recall raises the IVF-PQ exact-rerank budget from
1,024 to 1,536. The standalone CLI already uses a larger budget and
retains it. Both settings use the same cosine scoring path on CPU and CUDA.

The execution policy does no timing-based device selection. On the ANN route,
HNSW and exact shortlist reranking stay on CPU even when CUDA work succeeds.

The recall profile applies to the ANN route. Flat, lexical retrieval, HNSW,
fusion, list scans, and quantizer training keep their existing settings.
The exact rerank budget is runtime configuration, so the same snapshot
loads under either profile. To compare profiles, start two processes
against the same immutable generation. To roll back, unset the variable
and restart the CLI or gateway.

Increasing the shortlist can recover eligible neighbors that PQ ranked
below the previous cutoff. List coverage and model quality still limit
recall. Evaluate on held-out queries at the intended collection size and
check semantic and hybrid latency before using the profile as a deployment
default.

Changing the number of IVF lists, PQ subquantizers or codebook size calls
for a rebuild. Preserve the prior generation, train and publish into a
fresh destination through the normal ingestion workflow, then verify its
manifest, retrieval quality and latency before promotion. Point serving
back at the previous generation to roll back. The Round 6Q model variants
and the Round 7B benchmark settings are historical benchmark configurations.

## CUDA qualification

Enable CUDA and set SM75 for the T4. `ENABLE_GPU_PQ_WORKSPACE` controls packed
workspace reuse. `ENABLE_GPU_FLAT_RESIDENCY` controls device residency on
CUDA 12 or newer. Both default to enabled where supported.

Use a separate build with `-DMSE_ENABLE_CUDA_FAULT_TESTS=ON` and
`-DBUILD_TESTING=ON`. CTest covers validation, device hiding, fault recovery,
lifetime and device reset where supported. A skipped hardware case leaves
that gate open.

    python -B tests/gpu/application.py --worker .build/cuda/search_worker --work .work/gpu-app --expect gpu

Use `--expect no_device` to hide hardware from a native worker, or
`--expect not_compiled` for the stub. With a fault-enabled native build,
use a fresh work directory and repeat with each of `--fault allocation`,
`--fault execution` and `--fault pq_download`.
