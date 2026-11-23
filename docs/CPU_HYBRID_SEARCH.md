# Pinned local CPU embeddings

Hybrid snapshots use `sentence-transformers/all-MiniLM-L6-v2` at revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Install the encoder dependencies
in an isolated environment.

```sh
python -m pip install -r scripts/requirements-cpu-embedding.txt
```

Fetch the files listed in the [pinned identity manifest](../deploy/minilm-l6-v2.identity.json)
from that revision. Copy the manifest into the model directory as
`identity.json`. The encoder checks file SHA-256, tokenizer settings, pooling,
normalization, and dimension. The gateway checks that the live encoder
matches the identity saved at ingestion.

In one terminal, start the encoder on loopback. In a second terminal, import
into a fresh snapshot directory. Use `search_worker.exe` or the appropriate
configuration subdirectory where your build requires it.

```sh
python scripts/cpu_embedding_server.py --model-dir .work/models/all-MiniLM-L6-v2 --port 8000
```

```sh
python -m backend.ingest --source corpus/rfc/documents.jsonl --snapshot .work/rfc-hybrid --worker .build/cpu/search_worker --mode hybrid --endpoint http://127.0.0.1:8000/embed --model sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41
```

For a supervised local service, the launcher reads the model identity from the
snapshot and owns its own loopback encoder. The foreground encoder used during
import can stop after the import completes.

```sh
python -m backend.launch --worker .build/cpu/search_worker --snapshot .work/rfc-hybrid --model-dir .work/models/all-MiniLM-L6-v2
```

The launcher defaults to port 8088. If you run `backend.server` directly with a
separate encoder, set `DEEPSEEKR_MODEL` to the exact `model@revision` value used
at ingest and set `DEEPSEEKR_EMBEDDING_ENDPOINT` if the encoder uses a different
port. See the [execution policy guide](EXECUTION_POLICY.md).