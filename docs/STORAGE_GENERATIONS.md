# Immutable native generations and bounded offline updates

Snapshots remain DOC3 with the existing component formats, sorted generation
inventory/SHA256 and transactional load. New saves require a new destination.
They flush every native component and the manifest before an atomic no-replace
rename. Windows uses MoveFileEx without replacement; Linux uses renameat2 with
RENAME_NOREPLACE. File-flush failures fail publication. Directory fsync is not
provided by the Windows path. Linux requires a filesystem supporting the
no-replace rename and directory synchronization used by the publisher.
Process-interruption tests do not establish power-loss or hostile-writer safety.

`saveState(path,&error)` and `loadState(path,&error)` provide optional diagnostics;
existing source callers may omit the pointer. Rebuild native callers after this
API change. State activation still swaps only after all native components and
cross-identities validate. SHA256 inventories detect content changes; they are
not signatures authenticating a maliciously replaced manifest.

Use an isolated offline process to derive a NEW generation:

```powershell
python -m backend.generations --base state/rfc --destination .work/rfc-doc3-new --worker .build/cpu/search_worker.exe
```

Without `--operations`, this clones/migrates a structurally validated trusted
legacy snapshot into DOC3. The original is read-only. New integrity hashes do
not retrospectively prove legacy data provenance. Hybrid snapshots require the
verified model identity sidecars; unidentified legacy hybrid snapshots must be
re-ingested from trusted documents. Hybrid cloning does not need live inference.

For append/delete, supply a JSON array (up to 4,096 operations in a 16 MiB CLI file):

```json
[
  {"op":"delete","id":6455},
  {"op":"add","document":{"id":10000,"url":"https://example.test/replacement","title":"Replacement","content":"Replacement document text."}}
]
```

```powershell
python -m backend.generations --base state/rfc --destination .work/rfc-next --worker .build/cpu/search_worker.exe --operations update.json
```

An added ID must exceed the native store's highest-ever ID, including tombstones;
IDs are never reused. Additions sort by ID. Replacement means explicitly deleting
the old ID and adding a fresh ID; URLs must be unique among the resulting live
documents. Deletions remove PageRank vertices/edges and hide native vector rows.
Hybrid updates require the matching CPU encoder endpoint (`--endpoint`) and only
embed added documents. Existing trained HNSW/IVF-PQ are appended, not retrained.
Any failed batch/model/identity/native save leaves the old generation intact.
The new outer manifest records parent identity, additions/deletions, current
metadata hash and model identity. It is validated and flushed before publication.

Readers remain pinned to their original generation. Restart a gateway with the
new path when choosing to activate it. No shared active pointer is changed and
no public service is exposed by these tools. Concurrent publication to the same
destination has one winner; losers cannot replace its complete directory.

Updates maintain indexes incrementally and publish a whole immutable snapshot.
Save and restore take O(N) work, and tombstones consume storage. The historical
one-million-row test used synthetic native storage and exact Flat search. It
provides no deployment-capacity figure for the web app or semantic ANN.

Input limits include a 16 MiB JSONL line, 256 MiB source corpus or serialized
metadata, 8 MiB native document content and a 1,024-character title. CPU
embedding limits each text to 32 KiB and each batch to eight rows. The pinned
encoder uses a 256-token limit. Native loaders cap individual components at 1 GiB.

Inventory and interrupted staging management:

```powershell
python -m backend.snapshots inspect .work/rfc-next
python -m backend.snapshots quarantine path/to/native-generation-parent
```

The native writer holds an exclusive `writer.lease` while staging. A generation
with that marker cannot activate. Quarantine operates only on directly contained
`*.pending-<32 hex digits>` directories carrying the exact known marker, inactive leases
and files at least 24 hours old. It checks containment and moves to a new unique
`quarantine/` name; it never recursively deletes anything. Active, young,
unmarked and linked staging is retained. Original older pending directories are
unmanaged and need explicit inspection. A failed/interrupted save is recovered
by continuing to use the prior valid generation and regenerating the intended
update; quarantine retains interrupted bytes for inspection, not write-resume.

Historical checks exercised native CPU storage on Windows and Linux. The
Windows path flushes files, with no directory fsync. Power-interruption,
network filesystem and hostile-writer behavior remain outside those checks.
