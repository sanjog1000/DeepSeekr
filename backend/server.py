"""Bounded loopback HTTP gateway to a persistent native DeepSeekr worker.

Run: python -m backend.server --worker build-api/search_worker.exe --snapshot state/rfc
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
import hashlib
import gzip
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import struct
import subprocess
import threading
import time
import sys
import uuid
from types import MappingProxyType
from urllib.parse import parse_qs, unquote, urlsplit

from .ingest import safe_url, sha
from .http_limits import BoundedHeadersMixin
from .operations import Operations


class APIError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def read_exact(stream, count):
    chunks = bytearray()
    while len(chunks) < count:
        part = stream.read(count-len(chunks))
        if not part:
            raise EOFError('Native worker closed its output')
        chunks.extend(part)
    return bytes(chunks)


def read_frame(stream):
    size, = struct.unpack('<I', read_exact(stream, 4))
    if size > 4*1024*1024:
        raise ValueError('Oversized native worker reply')
    return json.loads(read_exact(stream, size))


def load_snapshot(snapshot):
    snapshot = Path(snapshot).resolve()
    if (snapshot/'manifest.json').stat().st_size > 1024*1024 or (snapshot/'metadata.json').stat().st_size > 256*1024*1024:
        raise ValueError('Snapshot sidecar exceeds resource limit')
    manifest = json.loads((snapshot/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('version') != 1 or manifest.get('mode') not in ('lexical', 'hybrid'):
        raise ValueError('Unsupported snapshot manifest')
    required = {'metadata.json', 'engine/documents.bin', 'engine/bm25.bin', 'engine/ann/vectors.fp16', 'pagerank.bin'}
    if manifest['mode'] == 'hybrid':
        required |= {'engine/ann/hnsw.idx', 'engine/ann/ivf_pq.idx', 'engine/ann/ivf_pq.idx.codebook', 'embedding.json', 'embedding.identity'}
    if not isinstance(manifest.get('files'), dict) or len(manifest['files']) > 64 or not required.issubset(manifest['files']):
        raise ValueError('Incomplete snapshot manifest')
    for name, expected in manifest['files'].items():
        path = (snapshot/name).resolve()
        if not path.is_relative_to(snapshot) or sha(path) != expected:
            raise ValueError(f'Snapshot integrity failure: {name}')
    if manifest['mode']=='hybrid':
        from .semantic import validate_identity
        spec=validate_identity(json.loads((snapshot/'embedding.json').read_text(encoding='utf-8')))
        if (manifest.get('embedding_identity')!=spec['identity_sha256'] or manifest['model']!=spec['model']+'@'+spec['revision']
            or (snapshot/'embedding.identity').read_text(encoding='ascii').split()!=[spec['identity_sha256'],str(spec['dimension'])]):
            raise ValueError('Mixed semantic generation')
    documents = json.loads((snapshot/'metadata.json').read_text(encoding='utf-8'))
    metadata = {}
    for doc in documents:
        if (not isinstance(doc, dict) or any(not isinstance(doc.get(key), str) for key in ('url','title','content','content_sha256'))
                or len(doc['content'].encode()) > 8*1024*1024 or len(doc['title']) > 1024 or type(doc['id']) is not int or not 0 < doc['id'] < 2**32 or doc['id'] in metadata
                or not safe_url(doc['url']) or not doc['title'] or not doc['content']
                or hashlib.sha256(doc['content'].encode()).hexdigest() != doc['content_sha256']):
            raise ValueError('Invalid document metadata')
        metadata[doc['id']] = doc
    # A stale sidecar can have the right count. Match each ID and URL
    # against the native document table in both DOC2 and DOC3.
    with (snapshot/'engine/documents.bin').open('rb') as stream:
        magic, current, count = struct.unpack('<IIQ', read_exact(stream, 16))
        if magic not in (0x444F4332, 0x444F4333) or count != len(metadata) or count != manifest['documents']:
            raise ValueError('Native document-store count mismatch')
        seen = set()
        for _ in range(count):
            ident, size = struct.unpack('<IQ', read_exact(stream, 12))
            if size > 8192:
                raise ValueError('Invalid native URL length')
            url = read_exact(stream, size).decode('utf-8')
            if ident in seen or ident not in metadata or metadata[ident]['url'] != url:
                raise ValueError('Native ID/URL metadata mismatch')
            seen.add(ident)
        if stream.read(1):
            raise ValueError('Trailing native document data')
    return manifest, metadata


class NativeWorker:
    def __init__(self, executable, snapshot, mode, endpoint, startup_timeout=30, retrieval_mode=None):
        self.lock = threading.Lock()
        self.command = [str(Path(executable).resolve()), 'serve', str(Path(snapshot).resolve()), mode, endpoint]
        if retrieval_mode is not None:self.command.append(retrieval_mode)
        self.closing = threading.Event()
        self.generation = 0
        self.next_request_id = 0
        self.restarts = 0
        self.restart_failures = 0
        self.embedding_failures = 0
        self.restart_after = 0.0
        self.restart_window = []
        self.snapshot_signature = sha(Path(snapshot)/"manifest.json")
        self.last_error = ''
        self._start(startup_timeout)
        self.expected_documents = self.ready.get('documents')
        self.supervisor = threading.Thread(target=self._supervise, name='native-supervisor', daemon=True)
        self.supervisor.start()

    def _start(self, timeout):
        self.available = False
        self.reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix='native-read')
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None)
        try:
            ready = self.reader.submit(read_frame, self.process.stdout).result(timeout=timeout)
            if not isinstance(ready, dict) or ready.get('ready') is not True or (hasattr(self, 'expected_documents') and ready.get('documents') != self.expected_documents):
                raise ValueError('Worker readiness mismatch')
            self.ready = ready
            self.protocol = ready.get('protocol', 1)
            self.generation += 1
            self.last_error = ''
            self.available = True
        except Exception:
            self._dispose()
            raise

    def _dispose(self):
        self.available = False
        if self.alive:
            self.process.kill()
        self.process.wait(timeout=3)
        self.reader.shutdown(wait=True, cancel_futures=True)
        for stream in (self.process.stdin, self.process.stdout):
            if stream:
                stream.close()

    def _supervise(self):
        failures = 0
        while not self.closing.wait(.25):
            if self.alive or time.monotonic() < self.restart_after:
                continue
            if not self.lock.acquire(timeout=.05):
                continue
            try:
                if self.closing.is_set() or self.alive:
                    continue
                now = time.monotonic()
                self.restart_window = [stamp for stamp in self.restart_window if now-stamp < 60]
                if len(self.restart_window) >= 5:
                    self.restart_after = self.restart_window[0]+60
                    continue
                self.restart_window.append(now)
                try:
                    self._dispose()
                    if sha(Path(self.command[2])/'manifest.json') != self.snapshot_signature:
                        raise ValueError('Snapshot generation changed')
                    load_snapshot(self.command[2])
                    self._start(5)
                    self.restarts += 1
                    failures = 0
                    print(json.dumps({'event':'worker_restarted','generation':self.generation,'restarts':self.restarts}),file=sys.stderr,flush=True)
                except Exception:
                    failures += 1
                    self.restart_failures += 1
                    self.last_error = 'restart_failed'
                    self.restart_after = time.monotonic()+min(30, .5*2**min(failures,6))
            finally:
                self.lock.release()

    @property
    def alive(self):
        return self.process.poll() is None

    def _invalidate_channel(self):
        # Called with the request lock held, before the process exits.
        self.available = False
        if self.alive:
            self.process.kill()

    def search(self, query, timeout):
        start = time.perf_counter()
        if not self.lock.acquire(timeout=timeout):
            raise APIError(503, 'busy', 'Search queue is busy. Please retry.')
        try:
            queue_ms = (time.perf_counter()-start)*1000
            remaining = timeout - queue_ms/1000
            if not self.available or not self.alive or remaining <= 0:
                raise APIError(503, 'unavailable', 'Search worker is recovering. Please retry.')
            request_id = None
            if getattr(self, 'protocol', 1) == 2:
                self.next_request_id += 1
                request_id = str(self.next_request_id)
            raw = ((request_id+'\n'+query) if request_id else query).encode('utf-8')
            self.process.stdin.write(struct.pack('<I', len(raw))+raw)
            self.process.stdin.flush()
            future = self.reader.submit(read_frame, self.process.stdout)
            try:
                result = future.result(timeout=remaining)
            except FutureTimeout:
                # Invalidate the complete channel before another request can use it.
                self._invalidate_channel()
                self.process.wait()
                raise APIError(504, 'timeout', 'Search exceeded its deadline. Please retry.')
            if not isinstance(result, dict):
                self._invalidate_channel()
                raise APIError(503, 'protocol_error', 'Invalid search worker response.')
            if request_id is not None and result.get('request_id') != request_id:
                self._invalidate_channel()
                raise APIError(503, 'protocol_error', 'Search worker response mismatch.')
            if result.get('error') == 'no_searchable_terms':
                raise APIError(400, 'no_searchable_terms', 'Enter at least one searchable word.')
            gpu_errors = {
                'gpu_unsupported_index': 'The selected semantic index has no eligible GPU route.',
                'gpu_unavailable': 'The required GPU backend is unavailable.',
                'gpu_operation_failed': 'The required GPU operation failed.',
                'gpu_no_work': 'The selected index has no eligible GPU work.',
            }
            error = result.get('error')
            if isinstance(error, str) and error in gpu_errors:
                raise APIError(503, error, gpu_errors[error])
            if error == 'invalid_semantic_query':
                raise APIError(502, error, 'The semantic index rejected the query embedding.')
            if error == 'embedding_unavailable':
                self.embedding_failures = getattr(self, 'embedding_failures', 0) + 1
                raise APIError(503, 'embedding_unavailable', 'The required query embedding service is unavailable or incompatible.')
            if 'error' in result:
                self._invalidate_channel()
                raise APIError(503, 'protocol_error', 'Unrecognized search worker error.')
            if result.get('query') != query:
                self._invalidate_channel()
                raise APIError(503, 'protocol_error', 'Search worker response mismatch.')
            def number(value):
                return type(value) is int or (type(value) is float and math.isfinite(value))

            hits = result.get('results')
            if (not isinstance(hits, list) or
                    any(not isinstance(h, dict) or type(h.get('id')) is not int or
                        not isinstance(h.get('url'), str) or not number(h.get('score')) for h in hits) or
                    any(not number(result.get(k)) for k in ('embedding_ms', 'retrieval_ms', 'worker_ms'))):
                self._invalidate_channel()
                raise APIError(503, 'protocol_error', 'Invalid search worker result.')
            result['queue_ms'] = queue_ms
            return result
        except ValueError as exc:
            self._invalidate_channel()
            raise APIError(503, 'protocol_error', 'Invalid search worker frame.') from exc
        except (BrokenPipeError, EOFError, OSError) as exc:
            self._invalidate_channel()
            raise APIError(503, 'unavailable', 'Search worker is recovering. Please retry.') from exc
        finally:
            self.lock.release()

    def close(self):
        self.closing.set()
        self.supervisor.join(timeout=7)
        with self.lock:
            self._dispose()


WORD = re.compile(r'\w+')
QUERY_WORD = re.compile(r'\w{2,}')
STOP_WORDS = frozenset({'the', 'and', 'for', 'how', 'what', 'does', 'with', 'are'})

def query_terms(query):
    return set(QUERY_WORD.findall(query.casefold())) - STOP_WORDS

def first_token_offsets(content, budget):
    """First original Unicode character offset per folded token, or full fallback.
    Estimated memory includes dictionary capacity, strings and integer values.
    Never keep a partial map: an omitted term could change the first passage.
    """
    offsets = {}
    key_bytes = 0
    for word in WORD.finditer(content):
        if len(word.group()) > 4096:
            return None, 0
        token = word.group().casefold()
        if token not in offsets:
            key_bytes += sys.getsizeof(token) + sys.getsizeof(word.start())
            offsets[token] = word.start()
            used = sys.getsizeof(offsets) + key_bytes
            if used > budget:
                return None, 0
    return MappingProxyType(offsets), sys.getsizeof(offsets)+key_bytes

def snippet(content, query, size=260, deadline=None, *, offsets=None, terms=None):
    # Snippets are contiguous slices of the stored document text.
    if terms is None:
        terms = query_terms(query)
    anchor = 0
    if offsets is not None:
        positions = [offsets[term] for term in terms if term in offsets]
    else:
        first = {}
        for index, word in enumerate(WORD.finditer(content)):
            if deadline is not None and index % 2048 == 0 and time.perf_counter() > deadline:
                raise APIError(504, 'request_timeout', 'Preparing search results exceeded the request deadline.')
            token = word.group().casefold()
            if token in terms:
                first.setdefault(token, word.start())
                if len(first) == len(terms): break
        positions = list(first.values())
    if positions:
        # Choose the earliest window covering the most distinct query terms.
        # First offsets retain original Unicode coordinates and bounded cache.
        positions.sort()
        anchor = max(positions, key=lambda p: (sum(max(0,p-70) <= x < max(0,p-70)+size for x in positions), -p))
    start = max(0, anchor-70)
    if start:
        boundary = content.find(' ', start, start+40)
        if boundary >= 0:
            start = boundary+1
    end = min(len(content), start+size)
    text = ' '.join(content[start:end].split())
    return ('…' if start else '')+text+('…' if end < len(content) else '')


class SearchApplication:
    def __init__(self, worker, snapshot, endpoint='http://127.0.0.1:8000/embed', model='', timeout=8, retrieval_mode=None):
        start = time.perf_counter()
        self.manifest, self.documents = load_snapshot(snapshot)
        self.mode=retrieval_mode or self.manifest['mode']
        if self.mode not in ('lexical','semantic','hybrid') or (self.manifest['mode']=='lexical' and self.mode!='lexical'):
            raise ValueError('Retrieval mode incompatible with snapshot')
        if self.manifest['mode'] == 'hybrid' and (not model or model != self.manifest['model']):
            raise ValueError('DEEPSEEKR_MODEL must match the hybrid snapshot model')
        if self.manifest['mode']=='hybrid':
            from .semantic import service_identity
            if service_identity(endpoint)['identity_sha256']!=self.manifest['embedding_identity']:
                raise ValueError('Live encoder does not match snapshot')
        self.worker = NativeWorker(worker, snapshot, self.manifest['mode'], endpoint,retrieval_mode=retrieval_mode)
        if self.worker.ready['documents'] != len(self.documents):
            self.worker.close(); raise ValueError('Worker metadata count mismatch')
        self.snippet_offsets = {}
        self.snippet_index_bytes = 0
        budget = 32*1024*1024
        for ident, doc in self.documents.items():
            if budget-self.snippet_index_bytes < 1024:
                break
            offsets, used = first_token_offsets(doc['content'], budget-self.snippet_index_bytes-128)
            if offsets is not None:
                self.snippet_offsets[ident] = (doc['content'], offsets)
                self.snippet_index_bytes += used + 128
        self.timeout = timeout
        self.startup_ms = (time.perf_counter()-start)*1000
        self.snapshot_id = sha(Path(snapshot)/'manifest.json')[:16]

    def health(self):
        if not self.worker.alive or not self.worker.available:
            raise APIError(503, 'unavailable', 'Search worker is recovering. Please retry.')
        return {'status': 'ok', 'mode': self.mode, 'documents': len(self.documents),
                'snapshot': self.snapshot_id, 'startup_ms': self.startup_ms,
                'native_load_ms': self.worker.ready['startup_ms'], 'ranking_window': 200,
                'worker_generation': self.worker.generation, 'worker_restarts': self.worker.restarts,
                'embedding_failures': self.worker.embedding_failures,
                'worker_restart_failures': self.worker.restart_failures, 'ready': True}

    def search(self, query, page, limit, deadline=None):
        begin = time.perf_counter()
        query = query.strip()
        if not query or len(query.encode()) > 1024 or any(ord(c) < 32 or ord(c) == 127 for c in query):
            raise APIError(400, 'invalid_query', 'Query must contain 1–1024 UTF-8 bytes without control characters.')
        if not 1 <= limit <= 20 or not 1 <= page or (page-1)*limit >= 200:
            raise APIError(400, 'invalid_pagination', 'Limit must be 1–20 and the page must fall within the first 200 results.')
        remaining = self.timeout if deadline is None else min(self.timeout, deadline-time.perf_counter())
        if remaining <= 0:
            raise APIError(504, 'request_timeout', 'Request deadline exceeded.')
        request_deadline = begin+remaining
        terms = query_terms(query)
        ipc_begin = time.perf_counter()
        reply = self.worker.search(query, remaining)
        ipc_ms = (time.perf_counter()-ipc_begin)*1000
        snippet_ms = 0.0
        metadata_ms = 0.0
        hits = reply['results']; total = len(hits); offset = (page-1)*limit
        results = []
        for rank, hit in enumerate(hits[offset:offset+limit], offset+1):
            if time.perf_counter() >= request_deadline:
                raise APIError(504, 'request_timeout', 'Preparing search results exceeded the request deadline.')
            metadata_begin = time.perf_counter()
            doc = self.documents.get(hit['id'])
            if not doc or hit['url'] != doc['url']:
                raise APIError(503, 'metadata_mismatch', 'Snapshot metadata does not match the index.')
            metadata_ms += (time.perf_counter()-metadata_begin)*1000
            cached = self.snippet_offsets.get(doc['id'])
            offsets = cached[1] if cached and cached[0] is doc['content'] else None
            snippet_begin = time.perf_counter()
            passage = snippet(doc['content'], query, deadline=request_deadline, offsets=offsets, terms=terms)
            snippet_ms += (time.perf_counter()-snippet_begin)*1000
            results.append({'id': doc['id'], 'rank': rank, 'score': hit['score'], 'title': doc['title'],
                            'url': doc['url'], 'snippet': passage})
        response = {'query': query, 'mode': self.mode, 'snapshot': self.snapshot_id, 'results': results,
                'pagination': {'page': page, 'limit': limit, 'total': total, 'total_scope': 'ranking_window',
                               'window': 200, 'pages': (total+limit-1)//limit, 'has_next': offset+limit < total},
                'timing': {'retrieval_ms': reply['retrieval_ms'], 'embedding_ms': reply['embedding_ms'],
                           'bm25_ms': reply.get('bm25_ms',0), 'ann_ms': reply.get('ann_ms',0),
                           'fusion_ms': reply.get('fusion_ms',0), 'rerank_ms': reply.get('rerank_ms',0),
                           'worker_ms': reply['worker_ms'], 'queue_ms': reply['queue_ms'],
                           'snippet_ms': snippet_ms, 'metadata_ms': metadata_ms, 'ipc_roundtrip_ms': ipc_ms,
                           'application_ms': (time.perf_counter()-begin)*1000}}
        if 'execution' in reply:
            response['execution'] = reply['execution']
        return response


class BoundedHTTPServer(HTTPServer):
    allow_reuse_address = True
    request_queue_size = 64

    def __init__(self, address, app, static=None, origins=(), hosts=(), concurrency=16, queue_capacity=16, token='', rate=120):
        self.operations = Operations(token,rate)
        self.app, self.static = app, Path(static).resolve() if static else None
        self.static_assets = {}
        if self.static:
            budget = 16*1024*1024
            for candidate in self.static.rglob('*'):
                if len(self.static_assets) >= 128:
                    break
                path = candidate.resolve()
                if not path.is_relative_to(self.static) or not path.is_file():
                    continue
                size = path.stat().st_size
                if size > min(budget, 8*1024*1024):
                    continue
                raw = path.read_bytes()
                packed = gzip.compress(raw, compresslevel=6, mtime=0) if size >= 512 else raw
                self.static_assets[path] = (raw, packed if len(packed)<len(raw) else None,
                                            'W/"'+hashlib.sha256(raw).hexdigest()+'"')
                budget -= len(raw)
        self.origins = set(origins)
        self.hosts = set(hosts) | {'localhost', '127.0.0.1'}
        if not 1 <= concurrency <= 64 or not 0 <= queue_capacity <= 64:
            raise ValueError('Invalid HTTP capacity')
        self.slots = threading.BoundedSemaphore(concurrency+queue_capacity)
        self.reject_slots = threading.BoundedSemaphore(8)
        self.reject_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='http-reject')
        self.metrics_lock = threading.Lock()
        self.metrics = {'admitted':0, 'rejected':0, 'dropped':0, 'active':0}
        self.accepted_at = {}
        self.pool = ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix='http')
        super().__init__(address, Handler)

    def process_request(self, request, address):
        admitted = self.slots.acquire(blocking=False)
        with self.metrics_lock:
            self.metrics['admitted' if admitted else 'rejected'] += 1
            self.accepted_at[request] = time.monotonic()
        if admitted:
            self.pool.submit(self.run_request, request, address, False)
        elif self.reject_slots.acquire(False):
            self.reject_pool.submit(self.run_request, request, address, True)
        else:
            with self.metrics_lock:
                self.metrics['dropped'] += 1
                self.accepted_at.pop(request, None)
            self.shutdown_request(request)

    def run_request(self, request, address, rejected=False):
        with self.metrics_lock:
            self.metrics['active'] += 1
        try:
            request.settimeout(5)
            (RejectedHandler if rejected else Handler)(request, address, self)
        except (OSError, TimeoutError, ValueError):
            pass
        finally:
            self.shutdown_request(request)
            with self.metrics_lock:
                self.metrics['active'] -= 1
                self.accepted_at.pop(request, None)
            (self.reject_slots if rejected else self.slots).release()

    def server_close(self):
        super().server_close()
        self.pool.shutdown(wait=True, cancel_futures=False)
        self.reject_pool.shutdown(wait=True, cancel_futures=False)


class Handler(BoundedHeadersMixin, BaseHTTPRequestHandler):
    server_version = 'DeepSeekr'
    sys_version = ''

    def log_message(self, fmt, *args):
        # Do not write sensitive search queries/URLs into access logs.
        return

    def send_payload(self, status, value, begin, content_type='application/json; charset=utf-8', *, cache_control='no-store', content_encoding=None, vary_encoding=False, etag=None):
        serialization_begin = time.perf_counter()
        payload = json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode() if isinstance(value, dict) else value
        serialization_ms = (time.perf_counter()-serialization_begin)*1000
        if len(payload) > 8*1024*1024:
            status = 413
            payload = b'{"error":{"code":"response_too_large","message":"Response exceeds the 8 MiB limit."}}'
            content_type = 'application/json; charset=utf-8'
        elapsed = (time.perf_counter()-begin)*1000
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(payload)))
        self.send_header('Cache-Control', cache_control)
        request_id = getattr(self, 'request_id', None) or uuid.uuid4().hex
        self.send_header('X-Request-ID', request_id)
        if status == 429: self.send_header('Retry-After', '60')
        if status == 401: self.send_header('WWW-Authenticate', 'Bearer')
        if content_encoding:
            self.send_header('Content-Encoding', content_encoding)
        if etag:
            self.send_header('ETag', etag)
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.send_header('Server-Timing', f'http;dur={elapsed:.3f}, serialize;dur={serialization_ms:.3f}')
        origin = self.headers.get('Origin')
        if origin in self.server.origins:
            self.send_header('Access-Control-Allow-Origin', origin)
        vary = (['Accept-Encoding'] if vary_encoding else []) + (['Origin'] if origin in self.server.origins else [])
        if vary:
            self.send_header('Vary', ', '.join(vary))
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            route = 'api' if self.path.startswith('/api/') else 'static'
            self.server.operations.record(request_id,status,(time.perf_counter()-begin)*1000,route)

    def check_request(self):
        self.request_id = uuid.uuid4().hex
        if len(self.path) > 8192:
            raise APIError(414, 'uri_too_long', 'Request URI is too long.')
        host = self.headers.get('Host', '')
        if not re.fullmatch(r'[A-Za-z0-9.-]+(?::[0-9]{1,5})?', host) or host.split(':')[0].lower() not in self.server.hosts:
            raise APIError(403, 'host_not_allowed', 'Host is not allowed.')
        if self.headers.get('Origin') and self.headers['Origin'] not in self.server.origins:
            raise APIError(403, 'origin_not_allowed', 'Origin is not allowed.')
        if self.headers.get('Transfer-Encoding') or self.headers.get('Content-Length', '0') != '0':
            raise APIError(400, 'unexpected_body', 'This API does not accept request bodies.')
        if len(self.headers.get_all('Authorization', [])) > 1:
            raise APIError(400, 'invalid_authorization', 'Provide one authorization header.')
        if self.path.startswith('/api/'):
            status = self.server.operations.authorize(self.client_address[0],self.headers.get('Authorization',''))
            if status == 401: raise APIError(401,'authentication_required','Authentication required.')
            if status == 429: raise APIError(429,'rate_limited','Request quota exceeded. Please retry later.')

    def do_GET(self):
        begin = time.perf_counter()
        try:
            self.check_request()
            with self.server.metrics_lock:
                admitted_at = self.server.accepted_at.get(self.connection, time.monotonic())
            admission_ms = (time.monotonic()-admitted_at)*1000
            if admission_ms > getattr(self.server.app, 'timeout', 8)*1000:
                raise APIError(503, 'busy', 'Request admission deadline exceeded.')
            parsed = urlsplit(self.path)
            if parsed.scheme or parsed.netloc or parsed.fragment or re.search(r'%(?![0-9a-fA-F]{2})', parsed.query):
                raise APIError(400, 'invalid_request', 'Malformed request URL.')
            if parsed.path == '/api/health':
                value = self.server.app.health()
                with self.server.metrics_lock:
                    value['http'] = {**self.server.metrics, 'queued': max(0,len(self.server.accepted_at)-self.server.metrics['active'])}
                value['operations'] = self.server.operations.snapshot()
            elif parsed.path == '/api/search':
                params = parse_qs(parsed.query, keep_blank_values=True, encoding='utf-8', errors='strict', max_num_fields=5)
                if set(params)-{'q', 'page', 'limit'} or any(len(v)!=1 for v in params.values()) or 'q' not in params:
                    raise APIError(400, 'invalid_parameters', 'Provide one q and optional page/limit parameters.')
                page, limit = params.get('page', ['1'])[0], params.get('limit', ['10'])[0]
                if not re.fullmatch(r'[0-9]{1,4}', page) or not re.fullmatch(r'[0-9]{1,2}', limit):
                    raise APIError(400, 'invalid_pagination', 'Page and limit must be positive integers.')
                value = self.server.app.search(params['q'][0], int(page), int(limit), deadline=time.perf_counter()+self.server.app.timeout-admission_ms/1000)
                elapsed = (time.perf_counter()-begin)*1000
                value['timing']['admission_ms'] = admission_ms
                value['timing']['http_overhead_ms'] = max(0, elapsed-value['timing']['application_ms'])
                value['timing']['request_ms'] = elapsed
            elif re.fullmatch(r'/api/documents/[0-9]{1,10}', parsed.path):
                ident = int(parsed.path.rsplit('/', 1)[1])
                doc = self.server.app.documents.get(ident)
                if doc is None:
                    raise APIError(404, 'document_not_found', 'Document not found.')
                if len(doc['content'].encode()) > 8*1024*1024:
                    raise APIError(413, 'document_too_large', 'Document exceeds the response limit.')
                value = {'document': doc}
            elif parsed.path.startswith('/api/'):
                raise APIError(404, 'not_found', 'Endpoint not found.')
            else:
                return self.serve_static(parsed.path, begin)
            self.send_payload(200, value, begin)
        except APIError as exc:
            self.send_payload(exc.status, {'error': {'code': exc.code, 'message': exc.message}}, begin)
        except (ValueError, UnicodeError):
            self.send_payload(400, {'error': {'code': 'invalid_request', 'message': 'Malformed request.'}}, begin)
        except Exception:
            self.send_payload(500, {'error': {'code': 'internal_error', 'message': 'Request could not be completed.'}}, begin)

    def serve_static(self, path, begin):
        root = self.server.static
        if not root:
            raise APIError(404, 'not_found', 'Frontend not built or static directory not configured.')
        decoded = unquote(path, errors='strict')
        target = (root / decoded.lstrip('/')).resolve()
        if not target.is_relative_to(root) or '\\' in decoded or '\x00' in decoded:
            raise APIError(404, 'not_found', 'File not found.')
        if path in ('/', '/search'):
            target = root/'index.html'
        if not target.is_file():
            raise APIError(404, 'not_found', 'File not found.')
        kind = mimetypes.guess_type(target.name)[0] or 'application/octet-stream'
        if target.suffix == '.js':
            kind = 'text/javascript'
        cached = self.server.static_assets.get(target)
        if cached:
            raw, packed, etag = cached
        else:
            if target.stat().st_size > 8*1024*1024:
                raise APIError(413, 'asset_too_large', 'Asset exceeds response limit.')
            raw, packed, etag = target.read_bytes(), None, None
        relative = target.relative_to(root).as_posix()
        immutable = bool(re.fullmatch(r'assets/[A-Za-z0-9._-]+-[A-Za-z0-9_-]{8,}\.(?:js|css|woff2?)', relative))
        cache = 'public, max-age=31536000, immutable' if immutable else 'no-cache'
        if etag and self.headers.get('If-None-Match') == etag:
            return self.send_payload(304, b'', begin, kind, cache_control=cache, vary_encoding=True, etag=etag)
        qualities = {}
        for item in self.headers.get('Accept-Encoding', '').lower().split(','):
            parts = item.strip().split(';')
            try:
                q = float(parts[1].strip().removeprefix('q=')) if len(parts)==2 else 1.0
            except ValueError:
                q = 0
            qualities[parts[0]] = q if 0 <= q <= 1 else 0
        compressed = packed is not None and qualities.get('gzip', qualities.get('*', 0)) > 0
        self.send_payload(200, packed if compressed else raw, begin, kind, cache_control=cache,
                          content_encoding='gzip' if compressed else None, vary_encoding=True, etag=etag)

    def do_OPTIONS(self):
        begin = time.perf_counter()
        try:
            self.check_request()
            if self.headers.get('Access-Control-Request-Method', 'GET') != 'GET' or self.headers.get('Access-Control-Request-Headers'):
                raise APIError(403, 'cors_rejected', 'Only simple GET requests are allowed.')
            self.send_response(204)
            self.send_header('Access-Control-Allow-Origin', self.headers.get('Origin', ''))
            self.send_header('Access-Control-Allow-Methods', 'GET')
            self.send_header('Vary', 'Origin')
            self.end_headers()
        except APIError as exc:
            self.send_payload(exc.status, {'error': {'code': exc.code, 'message': exc.message}}, begin)

    def do_POST(self):
        # Drain only a small, declared rejected body so close does not reset the
        # connection before clients receive the 405 response (notably on Windows).
        length = self.headers.get('Content-Length', '0')
        if length.isascii() and length.isdecimal() and len(length) <= 5 and int(length) <= 8192:
            self.deadline_input.deadline = time.monotonic()+1
            try:
                self.rfile.read(int(length))
            except (OSError, TimeoutError):
                pass
        self.send_payload(405, {'error': {'code': 'method_not_allowed', 'message': 'Only GET is supported.'}}, time.perf_counter())

    do_PUT = do_POST
    do_DELETE = do_POST
    do_PATCH = do_POST
    do_HEAD = do_POST
    do_TRACE = do_POST


class RejectedHandler(Handler):
    def do_GET(self):
        self.send_payload(503, {'error':{'code':'busy','message':'Search capacity is full. Please retry.'}},time.perf_counter())
    do_OPTIONS = do_GET
    do_POST = do_GET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', default=os.getenv('DEEPSEEKR_WORKER', 'build-api/search_worker.exe' if os.name=='nt' else 'build-api/search_worker'))
    parser.add_argument('--snapshot', default=os.getenv('DEEPSEEKR_SNAPSHOT', 'state/rfc'))
    parser.add_argument('--host', default=os.getenv('DEEPSEEKR_HOST', '127.0.0.1'))
    parser.add_argument('--port', type=int, default=int(os.getenv('DEEPSEEKR_PORT', '8080')))
    parser.add_argument('--static', default=os.getenv('DEEPSEEKR_STATIC', 'frontend/dist'))
    parser.add_argument('--retrieval-mode',choices=['lexical','semantic','hybrid'],default=None)
    args = parser.parse_args()
    if args.host not in ('127.0.0.1','localhost'):
        parser.error('Gateway must bind loopback; use an operator-configured TLS proxy for private access')
    app = SearchApplication(args.worker, args.snapshot, os.getenv('DEEPSEEKR_EMBEDDING_ENDPOINT', 'http://127.0.0.1:8000/embed'),
                            os.getenv('DEEPSEEKR_MODEL', ''), float(os.getenv('DEEPSEEKR_TIMEOUT', '8')),args.retrieval_mode)
    origins = os.getenv('DEEPSEEKR_ORIGINS', f'http://localhost:{args.port},http://127.0.0.1:{args.port},http://localhost:5173,http://127.0.0.1:5173').split(',')
    hosts = os.getenv('DEEPSEEKR_ALLOWED_HOSTS', 'localhost,127.0.0.1').split(',')
    try:
        server = BoundedHTTPServer((args.host, args.port), app, args.static, origins, hosts,
                                  token=os.getenv('DEEPSEEKR_API_TOKEN',''),rate=int(os.getenv('DEEPSEEKR_RATE_PER_MINUTE','120')))
    except Exception:
        app.worker.close()
        raise
    print(json.dumps({'listening': f'http://{args.host}:{server.server_port}', **app.health()}), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close(); app.worker.close()


if __name__ == '__main__':
    main()
