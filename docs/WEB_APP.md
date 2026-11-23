# Build and run the web app

Build the worker and frontend using the [README](../README.md).

    python -m backend.server --worker .build/cpu/search_worker --snapshot state/rfc

Use the generated executable path on Windows or a multi-config build.
`--static` or `DEEPSEEKR_STATIC` selects the frontend build directory.
The default is `frontend/dist`. For local development, run
`npm --prefix frontend run dev`. Vite proxies `/api` to port 8080.

The sample corpus is at `corpus/rfc/documents.jsonl`. Its source URLs and
hashes are in `corpus/rfc/sources.json`. Use a fresh output directory to
fetch the original RFCs or build a new generation.

    python scripts/fetch_rfc_corpus.py --output .work/rfc-originals
    python -m backend.ingest --source corpus/rfc/documents.jsonl --snapshot .work/rfc-import --worker .build/cpu/search_worker

Input is UTF-8 JSONL with a unique positive uint32 `id`, unique HTTP(S)
`url`, `title`, and `content`. See the
[pinned encoder setup](CPU_HYBRID_SEARCH.md) for hybrid retrieval.

From the release root, create `.work` for the API test report, set
`DEEPSEEKR_WORKER` to the absolute executable path, and run
`python -B -m unittest discover -s tests -v`. Two native-helper tests expect
Windows-style `storage_probe.exe` and `security_regression.exe` names next to
the worker. On Linux, create those aliases in an isolated test build directory. Run `npm --prefix frontend test` for unit tests.
After building the frontend, run `npx playwright install chromium` from
`frontend/` using the CLI installed by `npm ci`. Then run
`npm --prefix frontend run test:e2e` from the repository root with
`DEEPSEEKR_WORKER` still set. The test runner starts its own loopback gateway. Set
`PLAYWRIGHT_BROWSERS_PATH` to an ignored directory if desired. Reports
and screenshots go to `.work/playwright` by default. Choose a new
`DEEPSEEKR_PLAYWRIGHT_OUTPUT` to retain a previous run.
