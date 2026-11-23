# DeepSeekr architecture

## Request path

The React client calls the Python gateway over HTTP. The gateway validates
admission, query bounds and timeouts, then sends a length-prefixed request
to `search_worker` over its stdin/stdout pipes. The worker loads one validated
generation and returns ranked document IDs, scores, and timing fields. The
gateway checks request correlation and joins the results to snapshot metadata
for titles, URLs and text snippets. A failed frame or timed-out worker retires
the channel before it can accept another request. A supervisor can restart
the worker against the same generation.

Lexical mode tokenizes the query and runs BM25. Semantic requests require a
hybrid generation and a compatible local encoder. A hybrid request obtains
an embedding through the encoder's MSE1/EMB1 binary protocol, retrieves
lexical and semantic candidates, and combines their ranks with the PageRank
signal. The native engine also exposes an optional exact semantic blend.
Public HTTP behavior, policies and errors are described in the
[execution policy guide](EXECUTION_POLICY.md).

## Native indexes and execution

One `VectorRepository` owns the FP16 rows, document IDs, tombstones and cached
cosine norms. Flat scores live rows exhaustively and provides the exact
reference over those stored rows. Large CPU Flat scans can partition row
ranges across a process-local worker pool. HNSW uses graph traversal over
shared rows, including navigable tombstones. IVF-Flat uses coarse centroids
to pick postings, then scores their rows with exact cosine. FlatPQ scores
quantized candidates and reranks a shortlist against the row store. IVF-PQ
adds coarse list routing, quantized residual scoring and exact reranking.
The application ANN route fuses HNSW and trained IVF-PQ when both return hits.
Training and rebuilding are explicit maintenance operations.

`cpu_only` uses CPU retrieval without probing CUDA. `gpu_preferred` attempts
CUDA on an eligible route and can restart the affected search on CPU.
`gpu_required` surfaces a failure when the requested semantic GPU work cannot
complete. The policy does no timing-based device selection. Lexical mode has
no semantic work to offload.

Flat can cache validated FP16 rows and tombstone flags for the active CUDA
context. An in-flight search pins the mirrored generation. Mutation invalidates
that mirror under the device-generation write guard. For IVF-PQ the CPU and
CUDA routes share one trained cosine model. CUDA can route to centroids and
score residual codes. The implementation checks context and allocation
identity before reusing device workspace. The GPU entry points are synchronous,
and callers coordinate external context reset with active users. HNSW
traversal and exact reranking still run on the host.

## Generations and synchronization

`SearchEngine` owns BM25, the ANN manager and native document metadata. A
shared lock guards query access and an exclusive lock guards writes. Load
validates a private generation before swapping the active state.
`compareSemanticSearch` holds a shared lock through the exact reference and
selected route. Results are owned by the caller. The supplied PageRank graph
must stay live and stable through query scoring. Callers using standalone
indexes own synchronization and keep the repository and any borrowed query
buffers alive for their prepared scorers.

ANN insertion stages one repository row and records inverse operations before
mutating its indexes. Growth of the HNSW node table can temporarily retain a
second table so a rollback preserves serialized traversal order. The embedding
pipeline borrows the engine until its worker has stopped and joined. The
standalone lexical insertion and in-place multi-index maintenance paths
have narrower failure guarantees than offline publication.

A native generation stores document, BM25 and ANN components and a native
inventory for DOC3. The web snapshot adds document metadata, PageRank and an
outer checksum manifest. Hybrid snapshots include the model identity. Offline
tools build a new directory and publish it with same-volume no-replace
semantics. Readers stay pinned to their current generation until restarted
against another path. Hashes validate consistency within a trusted snapshot.
See [generation operations](STORAGE_GENERATIONS.md) for platform and durability
limits.
