# Local operation and private deployment

Run the gateway on loopback. For a hybrid generation the launcher can own
the encoder and worker together.

    python -m backend.launch --worker .build/cpu/search_worker --snapshot .work/rfc-hybrid --model-dir .work/models/all-MiniLM-L6-v2 --port 8088

Add `--check` to verify startup and shut down the owned processes.
`GET /api/health` reports readiness, generation, and recovery counters.
The supervised worker recovers in a bounded window using the same snapshot.

A private deployment can use `deploy/nginx-private.conf.example` with
operator-provided TLS and credentials. Configure the host and origin
allowlists and protect the gateway port with OS or network policy.
`DEEPSEEKR_API_TOKEN` can require a bearer token for API routes. Keep
credentials out of source and static assets.

Validate each immutable generation before switching the gateway. Keep a
verified previous generation for rollback. Check readiness and a known
query after each switch. Revalidate the toolchain and runtime dependencies
and exercise backup and restore on the target filesystem. See
[storage operations](STORAGE_GENERATIONS.md).
