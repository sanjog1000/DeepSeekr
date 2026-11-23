"""Owned-loopback security regressions; no external crawling/model download."""
import importlib.util
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.request import urlopen
from backend.server import BoundedHTTPServer

ROOT=Path(__file__).resolve().parents[1]
BINARY=Path(os.environ['DEEPSEEKR_WORKER']).with_name('security_regression.exe')
spec=importlib.util.spec_from_file_location('embedding_protocol',ROOT/'scripts/embedding_server.py')
embedding=importlib.util.module_from_spec(spec);spec.loader.exec_module(embedding)

class App:
    documents={}
    def health(self):return {'status':'ok'}

class Fixture(BaseHTTPRequestHandler):
    calls=[]
    payload=b'EMB1'+struct.pack('<IIff',1,2,1,0)
    def log_message(self,*args):pass
    def do_GET(self):
        self.calls.append(self.path)
        if self.path=='/redirect':
            self.send_response(302);self.send_header('Location','/ok');self.end_headers()
        elif self.path=='/cross':
            self.send_response(302);self.send_header('Location',f'http://localhost:{self.server.server_port}/forbidden');self.end_headers()
        elif self.path=='/scheme':
            self.send_response(302);self.send_header('Location','file:///private');self.end_headers()
        elif self.path=='/loop':
            self.send_response(302);self.send_header('Location','/loop');self.end_headers()
        else:
            self.send_response(200);self.end_headers();self.wfile.write(b'x'*2048 if self.path=='/large' else b'actual content')
    def do_POST(self):
        self.rfile.read(int(self.headers['Content-Length']))
        self.send_response(200);self.end_headers();self.wfile.write(self.payload)

class SecurityBoundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gateway=BoundedHTTPServer(('127.0.0.1',0),App(),concurrency=2)
        cls.fixture=HTTPServer(('127.0.0.1',0),Fixture)
        cls.threads=[]
        for server in (cls.gateway,cls.fixture):
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();cls.threads.append(thread)
    @classmethod
    def tearDownClass(cls):
        for server in (cls.gateway,cls.fixture):server.shutdown();server.server_close()
        for thread in cls.threads:thread.join()
    def raw(self,data):
        with socket.create_connection(self.gateway.server_address,timeout=4) as sock:
            sock.sendall(data);return sock.recv(4096)
    def test_valid_and_duplicate_framing(self):
        good=b'GET /api/health HTTP/1.1\r\nHost: localhost\r\n\r\n'
        self.assertIn(b'200 OK',self.raw(good))
        for headers in (b'Host: localhost\r\nHost: localhost',b'Host: localhost\r\nContent-Length: 0\r\nContent-Length: 0'):
            self.assertIn(b'400',self.raw(b'GET /api/health HTTP/1.1\r\n'+headers+b'\r\n\r\n'))
        self.assertIn(b'431',self.raw(b'GET /api/health HTTP/1.1\r\nHost: localhost\r\n'+b'X: a\r\n'*65+b'\r\n'))
    def test_absolute_header_deadline(self):
        sockets=[socket.create_connection(self.gateway.server_address,timeout=4) for _ in range(2)]
        start=time.monotonic()
        try:
            for sock in sockets:sock.sendall(b'GET /api/health HTTP/1.1\r\nHost: localhost\r\nX: ')
            for _ in range(15):
                for sock in sockets:
                    try:sock.sendall(b'a')
                    except OSError:pass
                time.sleep(.2)
            with urlopen(f'http://127.0.0.1:{self.gateway.server_port}/api/health',timeout=3) as reply:
                self.assertEqual(reply.status,200)
            self.assertLess(time.monotonic()-start,5)
        finally:
            for sock in sockets:sock.close()
    def native(self,mode,path,local=False):
        return subprocess.check_output([str(BINARY),mode,f'http://127.0.0.1:{self.fixture.server_port}{path}',*(['local'] if local else [])],timeout=10).decode().replace('\r\n','\n')
    def test_crawler_redirect_and_actual_peer(self):
        Fixture.calls=[]
        self.assertTrue(self.native('fetch','/ok').startswith('0'))
        self.assertEqual(Fixture.calls,[]) # prohibited resolved peer never connected
        self.assertIn('200\nactual content',self.native('fetch','/redirect',True))
        for path in ('/cross','/scheme','/large','/loop'):
            self.assertTrue(self.native('fetch',path,True).startswith('0'),path)
        self.assertNotIn('/forbidden',Fixture.calls)
        self.assertLessEqual(Fixture.calls.count('/loop'),6)
    def test_embedding_client_shape_and_finite_outputs(self):
        for payload,expected in ((b'EMB1'+struct.pack('<IIff',1,2,1,0),'ok 1'),
                                 (b'EMB1'+struct.pack('<IIff',1,2,float('nan'),0),'rejected 0'),
                                 (b'EMB1'+struct.pack('<II',1,0),'rejected 0'),
                                 (b'EMB1'+struct.pack('<II',1,0xffffffff),'rejected 0'),
                                 (b'EMB1'+struct.pack('<IIf',1,2,1),'rejected 0')):
            Fixture.payload=payload;self.assertEqual(self.native('embed','/embed'),expected)
    def test_invalid_cli_snapshot_fails_closed_without_crawling(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'engine').mkdir()
            sidecar=root/'pagerank.bin';sidecar.write_bytes(b'preserve-invalid-fixture')
            reply=subprocess.run([str(BINARY.with_name('search_engine.exe')),str(root)],capture_output=True,timeout=5)
            self.assertNotEqual(reply.returncode,0)
            self.assertIn(b'restore a trusted generation',reply.stderr)
            self.assertEqual(sidecar.read_bytes(),b'preserve-invalid-fixture')

    def test_new_generation_import_roundtrip(self):
        import tempfile
        from backend.ingest import ingest
        from backend.server import SearchApplication
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'corpus.jsonl'
            source.write_text(json.dumps({'id':5,'title':'Real test fixture','url':'https://example.invalid/','content':'Protocol alpha document'})+'\n',encoding='utf-8')
            target=Path(directory)/'snapshot'
            ingest(source,target,os.environ['DEEPSEEKR_WORKER'])
            app=SearchApplication(os.environ['DEEPSEEKR_WORKER'],target)
            try:
                self.assertEqual(app.search('alpha',1,10)['results'][0]['id'],5)
            finally:
                app.worker.close()

    def test_embedding_request_framing(self):
        good=b'MSE1'+struct.pack('<II',1,4)+b'text'
        self.assertEqual(embedding.parse_embedding_request(good),['text'])
        for bad in (b'',b'MSE1',b'MSE1'+struct.pack('<I',0xffffffff),good[:-1],good+b'x',b'MSE1'+struct.pack('<II',1,0xffffffff)):
            with self.assertRaises((ValueError,UnicodeError)):embedding.parse_embedding_request(bad)
if __name__=='__main__':unittest.main()
