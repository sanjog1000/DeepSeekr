import contextlib
import io
import json
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request,urlopen
from backend.operations import Operations
from backend.server import BoundedHTTPServer

class App:
    def health(self): return {'status':'ok'}

class OperationTests(unittest.TestCase):
    def test_disk_full_publication_preserves_base(self):
        import errno,os,tempfile
        from pathlib import Path
        from unittest.mock import patch
        from backend.generations import derive_generation
        from backend.ingest import sha
        from backend.server import load_snapshot
        base=Path(__file__).resolve().parents[1]/'state/rfc'
        before=sha(base/'manifest.json')
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'failed'
            with patch('backend.generations.flush_generation',side_effect=OSError(errno.ENOSPC,'Injected no space')):
                with self.assertRaises(OSError):derive_generation(base,target,os.environ['DEEPSEEKR_WORKER'])
            self.assertFalse(target.exists())
            self.assertEqual(sha(base/'manifest.json'),before)
            self.assertEqual(len(load_snapshot(base)[1]),24)
    def test_bounded_quota_and_expiry(self):
        op=Operations('x'*32,rate=2,clients=1)
        self.assertEqual(op.authorize('a','bad',0),401)
        self.assertEqual(op.authorize('a','Bearer '+'x'*32,1),200)
        self.assertEqual(op.authorize('a','Bearer '+'x'*32,2),429)
        self.assertEqual(op.authorize('b','Bearer '+'x'*32,2),429)
        self.assertEqual(op.authorize('b','Bearer '+'x'*32,61),200)
        self.assertEqual(len(op.clients),1)
        with self.assertRaises(ValueError): Operations('short')
        with contextlib.redirect_stderr(io.StringIO()):
            for i in range(2100): op.record(str(i),200,1,'api')
        self.assertEqual(op.snapshot()['latency_window'],2048)
    def test_real_http_auth_rate_request_id_and_log_privacy(self):
        capture=io.StringIO()
        with contextlib.redirect_stderr(capture):
            server=BoundedHTTPServer(('127.0.0.1',0),App(),token='s'*32,rate=3)
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                url=f'http://127.0.0.1:{server.server_port}/api/health'
                def get(token=''):
                    req=Request(url,headers={'Authorization':token})
                    try: return urlopen(req,timeout=3)
                    except HTTPError as exc: return exc
                with get() as r:self.assertEqual(r.code,401);self.assertEqual(r.headers['WWW-Authenticate'],'Bearer')
                ids=[]
                for _ in range(2):
                    with get('Bearer '+'s'*32) as r:
                        self.assertEqual(r.status,200);ids.append(r.headers['X-Request-ID']);self.assertIn('operations',json.load(r))
                self.assertNotEqual(*ids)
                with get('Bearer '+'s'*32) as r:self.assertEqual(r.code,429);self.assertEqual(r.headers['Retry-After'],'60')
            finally:server.shutdown();server.server_close();thread.join()
        logs=capture.getvalue();self.assertNotIn('s'*32,logs);self.assertNotIn('Authorization',logs)
        for line in logs.splitlines():self.assertEqual(json.loads(line)['event'],'http_request')

if __name__=='__main__':unittest.main()
