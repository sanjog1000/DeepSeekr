# Historical retrieval benchmarks

## Round 7B native Tesla T4

The principal 100,000-vector workload used 384D rows, K=10 and the archived
Round 7B fixture with 40 original queries. The matched CPU policy ran on the
host of the same Linux Colab session as the Tesla T4 (SM75, driver 580.82.07,
15,360 MiB). The host CPU model is unspecified in the retained summary.
Each cell used three alternating trials, 20 warmups and 1,002 timed samples.
The table reports warm native search-call p50 in milliseconds.

| Route | Matched CPU | Original GPU | Optimized GPU | Recall@10 |
| --- | ---: | ---: | ---: | ---: |
| Flat FP16 | 11.615 | 54.698 | 4.461 | 1.0000 |
| IVF-PQ | 1.356 | 1.778 | 1.136 | 0.4550 |

The matched CPU Flat p50 was 2.60 times the optimized GPU p50 on this workload.
IVF-PQ used 32 lists, 16 subquantizers with 16 codewords each, a probe floor
of 2, an 8% scan floor and a rerank cap of 192. Its **0.4550 Recall@10**
defines the operating point of the latency comparison. Small-workload,
cold-start and HTTP results had different trade-offs. Native search
timings exclude HTTP admission, embedding inference and worker IPC.

The optimized source was the accepted Round 6 production identity
`b8a91d8bf3df73f3c757358f34c3003c586d4f67a007ce85e6f9e3a2af40a43c`.
The executable SHA-256 was
`b9dd6141939e56565723d9ac2088f9f74b9980cfdafd5433fb2fe72e673a6447`.
The retained native evidence archive SHA-256 was
`766060ad8118e76281088199fb039b825109d0f5a4b6a6d4f277d55e02d7fcd8`.
These measurements predate this repository refinement.

## P3 held-out Quora recall

On the Windows native-SIMD CPU test host (GCC 14.2.0), P3 evaluated
100,000 live 384D Quora vectors from the pinned MiniLM encoder, with 90
held-out queries at K=10. The independent reference exhaustively ranked
the stored FP16 rows by cosine. Against that reference the standard IVF-PQ
profile reached **0.9944 Recall@10** and the opt-in
`DEEPSEEKR_IVFPQ_PROFILE=high_recall` reached **0.9989**. The two profiles
share the trained model and raise only the application's IVF-PQ exact-rerank
budget from 1,024 to 1,536. Direct CPU search-call p50 in that study was
6.349 ms and 9.110 ms respectively. Host load and trial order limit the
precision of cost comparisons. These recall and timing values apply to the
tested corpus, model and CPU configuration.

P4 separately measured the same 90 semantic queries through the CPU HTTP
service, including local encoder and worker IPC. One-client p50 was 37.83 ms
under standard and 42.41 ms under high recall. Four-client HTTP trials also
included queueing. Hybrid rank fusion has a different retrieval objective
from exact cosine.

## P4 native qualification

The subsequent Linux T4 qualification used SM75, driver 580.82.07, CUDA
13.0.88 and GCC 13.3.0. It compiled and exercised both native CUDA routes,
including ordered synthetic parity, residency and context lifetimes, device
hiding, fault injection and Compute Sanitizer. The accepted source manifest
SHA-256 was `32f42b918e94f4c25e066871647ca0ada62c8687aa1287cef1524c0a6d6dbc6f`.
The native evidence archive SHA-256 was
`14569e774e7872bd352e800870719d836e91e3828460c10d4184b56b86743e9a`.
Real-data native deployment latency, deployment-scale GPU memory peaks and
multi-device behavior remain unqualified. For a new matched workload use
[the benchmark protocol](../BENCHMARKING.md).
