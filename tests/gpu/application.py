"""Exercise the real gateway, native worker, snapshot loader and encoder protocol."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import threading
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from backend.ingest import ingest, sha
from backend.server import BoundedHTTPServer, SearchApplication

DIMENSION = 384
MODEL = "deepseekr-test-encoder"
IDENTITY = {
    "dimension": DIMENSION, "model": MODEL, "revision": "a" * 40,
    "query_prefix": "", "document_prefix": "", "normalization": "l2",
    "max_length": 256, "pooling": "attention-mask-mean", "files": {},
}
IDENTITY["identity_sha256"] = hashlib.sha256(
    json.dumps(IDENTITY, sort_keys=True, separators=(",", ":")).encode()
).hexdigest()
MODEL_SPEC = MODEL + "@" + IDENTITY["revision"]
ROW = struct.Struct("<" + "f" * DIMENSION)


def vector(group, row):
    rng = random.Random(group * 65537 + row)
    values = [rng.uniform(-.015, .015) for _ in range(DIMENSION)]
    values[group] += 1.0
    norm = math.sqrt(sum(x*x for x in values))
    return ROW.pack(*(x/norm for x in values))


class Encoder(BaseHTTPRequestHandler):
    query_failure = None
    def log_message(self, *_):
        pass

    def send_bytes(self, data):
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Embedding-Identity", IDENTITY["identity_sha256"])
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/identity":
            self.send_bytes(json.dumps(IDENTITY).encode())
        else:
            self.send_error(404)

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path != "/embed" or body[:4] != b"MSE1":
            self.send_error(400)
            return
        count = struct.unpack_from("<I", body, 4)[0]
        if self.query_failure == "unavailable":
            self.send_error(503)
            return
        if self.query_failure == "framing":
            self.send_bytes(b"invalid encoder frame")
            return
        if self.query_failure == "width":
            self.send_bytes(struct.pack("<4sIIf", b"EMB1", count, 1, 1.0))
            return
        if self.query_failure:
            value = {"zero": 0.0, "nan": math.nan, "infinity": math.inf, "norm": 2.0}[self.query_failure]
            payload = ROW.pack(value, *([0.0] * (DIMENSION - 1)))
            self.send_bytes(struct.pack("<4sII", b"EMB1", count, DIMENSION) + payload * count)
            return
        start = 8
        result = bytearray(struct.pack("<4sII", b"EMB1", count, DIMENSION))
        for _ in range(count):
            length = struct.unpack_from("<I", body, start)[0]
            start += 4
            group, row = map(int, body[start:start + length].decode().split()[-2:])
            start += length
            result.extend(vector(group, row))
        self.send_bytes(result)


@contextmanager
def serve(server):
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@contextmanager
def application(worker, snapshot, endpoint, policy, route="ann", mode="hybrid",
                diagnostics=True, hidden=False, fault=None):
    with patch.dict(os.environ):
        os.environ["DEEPSEEKR_GPU_POLICY"] = policy
        os.environ["DEEPSEEKR_SEMANTIC_ROUTE"] = route
        for name in ("DEEPSEEKR_GPU_DIAGNOSTICS", "DEEPSEEKR_ANN_DIAGNOSTICS",
                     "DEEPSEEKR_LEGACY_RERANK", "DEEPSEEKR_CALIBRATED_RRF", "DEEPSEEKR_TEST_CUDA_FAULT"):
            os.environ.pop(name, None)
        if diagnostics:
            os.environ["DEEPSEEKR_GPU_DIAGNOSTICS"] = "1"
        if hidden:
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        if fault:
            os.environ["DEEPSEEKR_TEST_CUDA_FAULT"] = fault
        app = SearchApplication(worker, snapshot, endpoint, MODEL_SPEC, timeout=30, retrieval_mode=mode)
        try:
            with serve(BoundedHTTPServer(("127.0.0.1", 0), app, rate=10000)) as address:
                yield address
        finally:
            try:
                # Stop supervision and send EOF after HTTP admission is closed.
                # Let the worker and any sanitizer wrapper emit exit evidence.
                app.worker.closing.set()
                app.worker.process.stdin.close()
                assert app.worker.process.wait(timeout=30) == 0, "worker shutdown failed"
            finally:
                app.worker.close()


def search(address, query, **params):
    suffix = urlencode({"q": query, **params})
    try:
        with urlopen(address + "/api/search?" + suffix, timeout=35) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.load(error)


def check_success(address, query, outcome, index, kernels=0, availability=None):
    status, reply = search(address, query, limit=20)
    assert status == 200, reply
    execution = reply["execution"]
    assert (execution["outcome"], execution["index"], execution["completed_kernels"]) == (
        outcome, index, kernels), execution
    if availability:
        assert execution["availability"] == availability, execution
    if outcome == "gpu":
        assert execution["attempted_kernels"] == kernels, execution
    assert execution["empty"] == (not reply["results"]), reply
    ids = [hit["id"] for hit in reply["results"]]
    assert len(ids) == len(set(ids)), ids
    assert all(math.isfinite(hit["score"]) and hit["url"].endswith("/" + str(hit["id"]))
               for hit in reply["results"]), ids
    print(json.dumps({"mode": reply["mode"], "query": query, "execution": execution,
                      "ids": ids, "total": reply["pagination"]["total"]}), flush=True)
    return reply["results"]


def check_error(address, query, status, code):
    result, body = search(address, query)
    assert result == status and body.get("error", {}).get("code") == code, body
    assert "results" not in body and "cudaError" not in json.dumps(body), body
    print(json.dumps({"http": status, "error": code}), flush=True)


def fixture(work, worker, endpoint):
    snapshot = work / "snapshot"
    if snapshot.is_dir():
        return snapshot
    corpus = work / "documents.jsonl"
    with corpus.open("w", encoding="utf-8") as out:
        for group in range(64):
            for row in range(22):
                doc = 10001 + 37 * (group * 22 + row)
                payload = {"id": doc, "url": f"https://example.test/{doc}",
                           "title": f"Fixture {doc}", "content": f"catalog protocol {group} {row}"}
                out.write(json.dumps(payload) + "\n")
    ingest(corpus, snapshot, worker, "hybrid", endpoint, MODEL_SPEC)
    return snapshot


def check_cli(args, endpoint, query):
    for route, mask in (("ann", 2), ("flat", 1)):
        reference = []
        for policy in ("cpu_only", "gpu_preferred", "gpu_required"):
            env = {**os.environ, "DEEPSEEKR_GPU_POLICY": policy, "DEEPSEEKR_SEMANTIC_ROUTE": route}
            if args.expect == "no_device":
                env["CUDA_VISIBLE_DEVICES"] = "-1"
            cmd = [str(args.cli), str(args.cli_snapshot), endpoint]
            process = subprocess.run(cmd, input=query + "\nexit\n", capture_output=True,
                                     text=True, env=env, timeout=30, check=True)
            match = re.search(r"Semantic execution: (\{.*\})", process.stdout)
            urls = re.findall(r"\d+\. (https://example.test/\d+)", process.stdout)
            if policy == "gpu_required" and args.expect != "gpu":
                assert not match and not urls and "[semantic] gpu_unavailable" in process.stderr
                print(json.dumps({"cli": route, "policy": policy, "error": "gpu_unavailable"}))
                continue
            assert match and urls, process.stdout + process.stderr
            execution = json.loads(match[1])
            expected = ("cpu" if policy == "cpu_only" else
                        "gpu" if args.expect == "gpu" else "cpu_fallback")
            assert execution["outcome"] == expected
            assert execution["completed_kernels"] == (mask if expected == "gpu" else 0)
            if policy == "cpu_only":
                reference = urls
            elif expected == "cpu_fallback":
                assert reference == urls
            print(json.dumps({"cli": route, "policy": policy, "execution": execution, "urls": urls}))


def check_encoder_errors(args, snapshot, endpoint, query):
    failure_codes = {
        "zero": (502, "invalid_semantic_query"),
        "nan": (502, "invalid_semantic_query"),
        "infinity": (502, "invalid_semantic_query"),
        "norm": (502, "invalid_semantic_query"),
        "width": (502, "invalid_semantic_query"),
        "framing": (503, "embedding_unavailable"),
        "unavailable": (503, "embedding_unavailable"),
    }
    with application(args.worker, snapshot, endpoint, "cpu_only") as address:
        for failure, (status, code) in failure_codes.items():
            with patch.object(Encoder, "query_failure", failure):
                check_error(address, query, status, code)
        check_success(address, query, "cpu", "ivf_pq")
    if args.cli:
        for failure in ("zero", "nan", "infinity", "unavailable"):
            env = {**os.environ, "DEEPSEEKR_GPU_POLICY": "gpu_required"}
            cmd = [str(args.cli), str(args.cli_snapshot), endpoint]
            with patch.object(Encoder, "query_failure", failure):
                process = subprocess.run(cmd, input=query + "\nexit\n", capture_output=True,
                                         text=True, env=env, timeout=30, check=True)
            code = failure_codes[failure][1]
            assert f"[semantic] {code}" in process.stderr and "Top results:" not in process.stdout
            print(json.dumps({"cli": failure, "error": code}))


def run(args):
    args.work.mkdir(parents=True, exist_ok=True)
    query = "catalog protocol 5 3"
    routes = ("ann",) if args.fault == "pq_download" else ("ann", "flat")
    with serve(ThreadingHTTPServer(("127.0.0.1", 0), Encoder)) as endpoint:
        snapshot = fixture(args.work, args.ingest_worker or args.worker, endpoint + "/embed")
        endpoint += "/embed"
        initial = {str(p.relative_to(snapshot)): sha(p) for p in snapshot.rglob("*") if p.is_file()}
        for route in routes:
            index = "flat" if route == "flat" else "ivf_pq"
            mask = 1 if route == "flat" else 6
            for mode in (("hybrid",) if args.quick else ("hybrid", "semantic")):
                def start(policy, **options):
                    return application(args.worker, snapshot, endpoint, policy, route, mode, **options)

                if args.fault:
                    with start("gpu_preferred", fault=args.fault) as address:
                        # Second-call recovery also establishes the availability of
                        # the GPU and keeps the initial failure observable.
                        completed = 2 if args.fault == "pq_download" else 0
                        fallback = check_success(address, query, "cpu_fallback", index, completed, "available")
                        check_success(address, query, "gpu", index, mask, "available")
                    with start("cpu_only") as address:
                        assert fallback == check_success(address, query, "cpu", index)
                    with start("gpu_required", fault=args.fault) as address:
                        check_error(address, query, 503, "gpu_operation_failed")
                        check_success(address, query, "gpu", index, mask, "available")
                    continue

                if not args.quick:
                    with start("cpu_only", diagnostics=False) as address:
                        status, legacy = search(address, query, limit=20)
                        assert status == 200 and "execution" not in legacy, legacy
                    with start("cpu_only") as address:
                        cpu = check_success(address, query, "cpu", index, availability="unchecked")
                        assert cpu == legacy["results"]
                    if args.baseline and route == "ann":
                        with application(args.baseline, snapshot, endpoint, "cpu_only", mode=mode) as address:
                            status, original = search(address, query, limit=20)
                            assert status == 200 and original["results"] == cpu
                if args.expect != "gpu":
                    with start("gpu_preferred", hidden=args.expect == "no_device") as address:
                        assert check_success(address, query, "cpu_fallback", index,
                                             availability=args.expect) == cpu
                    with start("gpu_required", hidden=args.expect == "no_device") as address:
                        check_error(address, "the and", 400, "no_searchable_terms")
                        check_error(address, query, 503, "gpu_unavailable")
                        check_error(address, query, 503, "gpu_unavailable")
                else:
                    with start("gpu_required") as address:
                        gpu = check_success(address, query, "gpu", index, mask, "available")
                        if not args.quick:
                            assert len(gpu) == len(cpu)
                            assert len({h["id"] for h in gpu} & {h["id"] for h in cpu}) >= 18
                    if args.quick:
                        continue
                    with start("gpu_preferred") as address:
                        assert check_success(address, query, "gpu", index, mask, "available") == gpu
                if mode == "hybrid":
                    # Distinct texts hit one framed channel concurrently and must
                    # return the correlated request, status and unique IDs.
                    policy = "gpu_required" if args.expect == "gpu" else "gpu_preferred"
                    with start(policy, hidden=args.expect == "no_device") as address:
                        queries = [f"catalog protocol {g} 3" for g in range(4, 12)]
                        with ThreadPoolExecutor(max_workers=4) as clients:
                            replies = list(clients.map(lambda q: search(address, q), queries))
                        for q, (status, reply) in zip(queries, replies):
                            assert status == 200 and reply["query"] == q, reply
                            assert reply["execution"]["outcome"] == (
                                "gpu" if args.expect == "gpu" else "cpu_fallback"), reply
                        print(json.dumps({"concurrent_http": len(replies), "policy": policy, "route": route}))

        if not args.quick and not args.fault:
            with application(args.worker, snapshot, endpoint, "gpu_required", mode="lexical") as address:
                assert check_success(address, "unknownterm", "not_applicable", "none") == []
                status, response = search(address, query, gpu_policy="gpu_required")
                assert status == 400 and response["error"]["code"] == "invalid_parameters"
            check_encoder_errors(args, snapshot, endpoint, query)
            if args.cli:
                check_cli(args, endpoint, query)
        after = {str(p.relative_to(snapshot)): sha(p) for p in snapshot.rglob("*") if p.is_file()}
        assert initial == after, "request mutated snapshot"
        print("PASS application qualification and snapshot preservation", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--ingest-worker", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--cli-snapshot", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--expect", choices=("gpu", "no_device", "not_compiled"), required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--fault", choices=("allocation", "execution", "pq_download"))
    args = parser.parse_args()
    if args.quick and args.expect != "gpu":
        parser.error("--quick requires visible GPU")
    if bool(args.cli) != bool(args.cli_snapshot):
        parser.error("--cli and --cli-snapshot must be supplied together")
    run(args)
