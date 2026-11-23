# Authorized offline crawling and indexing

Use the opt-in Python acquisition path; it never runs from search requests.
Only crawl a seed origin you are explicitly authorized to access. Run the crawler with a maintained Python/OpenSSL runtime. Regression
tests use controlled loopback fixtures. The private-address test exception is
for those fixtures.

```powershell
python -m backend.crawl --seed https://AUTHORIZED-HOST/ --checkpoint NEW-crawl.db --export NEW-corpus.jsonl --max-pages 100
python -m backend.ingest --source NEW-corpus.jsonl --snapshot NEW-generation --worker VALIDATED-search-worker
```

The first command authorizes only the exact scheme/host/port. Redirects cannot
expand it. Public DNS answers are checked before a direct connection; no second
lookup or environment proxy is used. Robots is rechecked and unknown failure
statuses fail closed. Responses accept explicit HTML/XHTML/plain-text MIME only,
UTF-8 replacement decoding and NFC normalized visible text. Canonical HTML hints
cannot expand authorization. Sequential requests honor at least 250 ms spacing and
integer robots crawl-delay, with at most three attempts and bounded backoff. Long robots
delays over 60 seconds stop this bounded local run. This parser is conservative,
not a browser DOM renderer or universal boilerplate/language classifier.

Transfer limits are 2 MiB per body, 64 KiB aggregate headers, five seconds after DNS,
six redirect attempts. Synchronous OS DNS resolution itself can exceed the
transfer deadline; no hard DNS cancellation is claimed. A socket interrupt timer
bounds slow headers/body after connection. Checkpoint text is capped at 128 MiB,
default frontier of 1,000 URLs, a maximum frontier of 20,000, and up to 10,000 completed pages. SQLite FULL
synchronous commits preserve attempts/documents/frontier together. Killed-writer
tests establish rollback/reopen behavior, not hardware power-loss certification.

Resume with the same seed/checkpoint and a NEW export path. Each invocation
rechecks robots. Failed terminal URLs stay failed until explicit --recrawl;
transient errors retry within the attempt bound. --recrawl resets completed and
failed URL attempts and uses saved ETag/Last-Modified conditional headers. HTTP 304 is
accepted only with existing content. Review state counts before ingesting:
successful documents may be exported even if other pages failed. Failed fetches
do not silently remove previously stored content, but failed rows are excluded
from the current export. No remote deletions are inferred automatically.

Exports deduplicate normalized content hashes in deterministic first-seen ID
order. They use exclusive destination creation; a failed/partial export must not
be passed to the importer. The importer validates the entire corpus before
publishing a NEW immutable search generation; it does not consume crawl SQLite
state. Interrupted model/indexing/publication leaves accepted generations intact.
Use --mode hybrid/--endpoint/--model with the pinned local encoder for real
semantic imports ([encoder setup](CPU_HYBRID_SEARCH.md)). Corpus-local IDs are not existing
generation IDs: use backend.generations with fresh IDs above the native high
water mark for appends. Never overlay snapshots or reuse deleted IDs.

Source text, multilingual encodings,
near duplicates, long-document passage semantics and large metadata remain
limitations. Native legacy crawler state is not interchangeable with this path.
