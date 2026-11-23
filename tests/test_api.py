"""Real native-worker/HTTP integration tests; no substitute search implementation."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import statistics
import struct
import subprocess
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from backend.ingest import ingest
from backend.server import BoundedHTTPServer, SearchApplication, load_snapshot, snippet

ROOT = Path(__file__).resolve().parents[1]
WORKER = Path(os.getenv('DEEPSEEKR_WORKER', ROOT/'build-api'/('search_worker.exe' if os.name=='nt' else 'search_worker')))
SNAPSHOT = Path(os.getenv('DEEPSEEKR_SNAPSHOT', ROOT/'state/rfc'))
QUERIES = [
    ('How does the User Datagram Protocol checksum work?', 768),
    ('How do domain name resolvers use authoritative name servers?', 1034),
    ('What is the DNS resource record wire format?', 1035),
    ('How should Internet timestamps represent a time zone offset?', 3339),
    ('How are relative URI references resolved?', 3986),
    ('How does SMTP transfer mail between servers?', 5321),
    ('What is the format of an email message header?', 5322),
    ('How does the PATCH method modify an HTTP resource?', 5789),
    ('How does HKDF extract and expand key material?', 5869),
    ('How do cookies use the Set-Cookie header?', 6265),
    ('How does a WebSocket opening handshake work?', 6455),
    ('How does OAuth authorization code grant work?', 6749),
    ('How does Strict-Transport-Security protect a host?', 6797),
    ('What are the registered JWT claims?', 7519),
    ('How does PKCE use a code verifier?', 7636),
    ('How does IPv6 handle extension headers?', 8200),
    ('How are JSON strings and numbers represented?', 8259),
    ('How does TLS 1.3 perform the handshake?', 8446),
    ('How do QUIC streams support multiplexing?', 9000),
    ('What do HTTP request methods mean?', 9110),
    ('How does an HTTP cache determine freshness?', 9111),
    ('How does HTTP/1.1 chunked transfer coding work?', 9112),
    ('How does TCP manage a connection state?', 9293),
    ('How does robots.txt control crawler access?', 9309),
]


class APITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = SearchApplication(WORKER, SNAPSHOT)
        # This suite measures bulk correctness/throughput. Quota boundaries are
        # independently exercised with small explicit limits in test_operations.
        cls.server = BoundedHTTPServer(('127.0.0.1', 0), cls.app, ROOT/'frontend/dist', ['http://localhost:5173'], rate=10000)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True); cls.thread.start()
        cls.url = f'http://127.0.0.1:{cls.server.server_port}'
        cls.measurements = []

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown(); cls.server.server_close(); cls.thread.join(); cls.app.worker.close()
        output = ROOT/'.work/api'; output.mkdir(exist_ok=True)
        (output/'api-validation.json').write_text(json.dumps({'startup_ms': cls.app.startup_ms,
            'native_load_ms': cls.app.worker.ready['startup_ms'], 'queries': cls.measurements}, indent=2), encoding='utf-8')

    def get(self, path, headers=None):
        begin = time.perf_counter()
        try:
            with urlopen(Request(self.url+path, headers=headers or {}), timeout=15) as response:
                body = response.read()
                return response.status, json.loads(body), (time.perf_counter()-begin)*1000, response.headers
        except HTTPError as exc:
            return exc.code, json.loads(exc.read()), (time.perf_counter()-begin)*1000, exc.headers

    def search(self, q, **params):
        return self.get('/api/search?'+urlencode({'q': q, **params}))

    def test_01_health(self):
        status, result, _, headers = self.get('/api/health')
        self.assertEqual(status, 200); self.assertEqual(result['documents'], 24)
        self.assertEqual(result['mode'], 'lexical'); self.assertIn('Server-Timing', headers)

    def test_02_diverse_real_queries_and_metadata(self):
        for query, expected in QUERIES:
            with self.subTest(query=query):
                status, result, elapsed, _ = self.search(query, limit=20)
                self.assertEqual(status, 200)
                self.assertIn(expected, [hit['id'] for hit in result['results'][:10]])
                scores = [hit['score'] for hit in result['results']]
                self.assertEqual(scores, sorted(scores, reverse=True))
                for hit in result['results']:
                    original = self.app.documents[hit['id']]
                    self.assertEqual(hit['title'], original['title']); self.assertEqual(hit['url'], original['url'])
                    passage = hit['snippet'].strip('…')
                    self.assertIn(passage, ' '.join(original['content'].split()))
                    code, detail, _, _ = self.get(f"/api/documents/{hit['id']}")
                    self.assertEqual(code, 200); self.assertEqual(detail['document'], original)
                self.measurements.append({'query': query, 'expected': expected, 'top_ids': [r['id'] for r in result['results'][:5]],
                                          'client_http_ms': elapsed, **result['timing']})

    def test_03_deterministic_pagination(self):
        _, full, _, _ = self.search('protocol connection security', limit=20)
        _, first, _, _ = self.search('protocol connection security', limit=5)
        _, second, _, _ = self.search('protocol connection security', page=2, limit=5)
        combined = first['results']+second['results']
        self.assertEqual(combined, full['results'][:10])
        self.assertEqual(len({r['id'] for r in combined}), len(combined))
        _, again, _, _ = self.search('protocol connection security', page=2, limit=5)
        self.assertEqual(again['results'], second['results'])

    def test_04_validation_empty_errors_and_security(self):
        for path in ('/api/search', '/api/search?q=', '/api/search?q=the+and', '/api/search?q=a',
                     '/api/search?q=x&page=-1', '/api/search?q=x&limit=99', '/api/search?q=x&page=201',
                     '/api/search?q=x&q=y', '/api/search?q=%ZZ', '/api/search?q=%ff',
                     '/api/search?q=%00', '/api/search?q=x&other=1'):
            self.assertEqual(self.get(path)[0], 400, path)
        self.assertEqual(self.search('x'*1025)[0], 400)
        status, empty, _, _ = self.search('zzzznonexistentterm')
        self.assertEqual(status, 200); self.assertEqual(empty['results'], [])
        self.assertEqual(self.get('/api/documents/999999')[0], 404)
        self.assertEqual(self.get('/api/missing')[0], 404)
        self.assertEqual(self.get('/api/health', {'Host': 'evil.example'})[0], 403)
        self.assertEqual(self.get('/api/health', {'Origin': 'https://evil.example'})[0], 403)
        status, _, _, headers = self.get('/api/health', {'Origin': 'http://localhost:5173'})
        self.assertEqual(status, 200); self.assertEqual(headers['Access-Control-Allow-Origin'], 'http://localhost:5173')
        self.assertEqual(headers['X-Content-Type-Options'], 'nosniff')
        with self.assertRaises(HTTPError) as caught:
            urlopen(Request(self.url+'/api/search', data=b'{}', method='POST'))
        self.assertEqual(caught.exception.code, 405)
        _, injected, _, _ = self.search('<script>alert(1)</script> WebSocket')
        self.assertTrue(injected['results'])

    def test_05_concurrent_queries_and_no_snapshot_mutation(self):
        before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in SNAPSHOT.rglob('*') if p.is_file()}
        with ThreadPoolExecutor(max_workers=8) as pool:
            replies = list(pool.map(lambda q: self.search(q, limit=5), [q for q, _ in QUERIES]*2))
        for index, (status, result, elapsed, _) in enumerate(replies):
            self.assertEqual(status, 200)
            self.assertEqual(result['query'], QUERIES[index % len(QUERIES)][0])
        times = sorted(item[2] for item in replies)
        self.measurements.append({'concurrent_requests': len(replies), 'clients': 8,
                                  'client_http_p50_ms': statistics.median(times), 'client_http_p95_ms': times[int(len(times)*.95)]})
        after = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in SNAPSHOT.rglob('*') if p.is_file()}
        self.assertEqual(before, after)


class SnapshotTests(unittest.TestCase):
    def test_hybrid_import_fails_without_a_real_embedding_service(self):
        original = json.loads((ROOT/'corpus/rfc/documents.jsonl').read_text(encoding='utf-8').splitlines()[0])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'real-document.jsonl'
            path.write_text(json.dumps(original), encoding='utf-8')
            target = Path(temp)/'hybrid'
            # Reject an incompatible encoder before starting the native importer.
            with self.assertRaisesRegex(ValueError,'embedding service unavailable'):
                ingest(path, target, WORKER, 'hybrid', 'http://127.0.0.1:1/embed', 'Qwen/Qwen3-Embedding-0.6B')
            self.assertFalse(target.exists())

    def test_import_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'bad.jsonl'
            path.write_text(json.dumps({'id': 1, 'url': 'javascript:alert(1)', 'title': 'bad', 'content': 'bad'}))
            with self.assertRaises(ValueError):
                ingest(path, Path(temp)/'snapshot', WORKER)
            self.assertFalse((Path(temp)/'snapshot').exists())

    def test_missing_snapshot_fails_without_rebuild(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):
                SearchApplication(WORKER, temp)
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_snippet_is_plain_source_text(self):
        content = 'Intro. ' + 'ordinary words '*30 + 'WebSocket uses a handshake <script>literal</script>.'
        self.assertIn('WebSocket', snippet(content, 'WebSocket'))


if __name__ == '__main__':
    unittest.main(verbosity=2)
