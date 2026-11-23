"""Worker lifecycle, correlation and bounded HTTP rejection regression."""
from concurrent.futures import ThreadPoolExecutor
import http.client
import os
from pathlib import Path
import threading
import time
import unittest
from backend.server import SearchApplication, BoundedHTTPServer, APIError

ROOT=Path(__file__).resolve().parents[1]
class ReliabilityTests(unittest.TestCase):
    def test_crash_restart_and_generation_correlated_requests(self):
        app=SearchApplication(os.environ['DEEPSEEKR_WORKER'],ROOT/'state/rfc')
        supervisor=app.worker.supervisor
        try:
            old=app.worker.generation
            self.assertEqual(app.worker.protocol,2)
            app.worker.process.kill();app.worker.process.wait()
            deadline=time.monotonic()+6
            while time.monotonic()<deadline and (app.worker.generation==old or not app.worker.available):
                time.sleep(.05)
            self.assertGreater(app.worker.generation,old)
            self.assertTrue(app.health()['ready'])
            queries=['WebSocket','TLS handshake','HTTP methods','DNS resolver']*8
            with ThreadPoolExecutor(max_workers=8) as pool:
                replies=list(pool.map(lambda q:app.search(q,1,5),queries))
            self.assertEqual([r['query'] for r in replies],queries)
            self.assertEqual(app.worker.restarts,1)
        finally:
            app.worker.close()
        self.assertFalse(supervisor.is_alive())
        self.assertFalse(app.worker.alive)

    def test_bounded_overload_delivers_http_rejection(self):
        release=threading.Event();entered=threading.Event()
        class App:
            timeout=2
            def health(self):
                entered.set();release.wait(1)
                return {'status':'ok'}
        server=BoundedHTTPServer(('127.0.0.1',0),App(),concurrency=1,queue_capacity=0)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        def call():
            conn=http.client.HTTPConnection(*server.server_address,timeout=4)
            try:
                conn.request('GET','/api/health');reply=conn.getresponse();reply.read();return reply.status
            finally:conn.close()
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                first=pool.submit(call);self.assertTrue(entered.wait(2))
                rejected=list(pool.map(lambda _:call(),range(3)))
                release.set();self.assertEqual(first.result(),200)
            self.assertEqual(rejected,[503]*3)
            self.assertEqual(server.metrics['dropped'],0)
        finally:
            release.set();server.shutdown();server.server_close();thread.join()
if __name__=='__main__':unittest.main()
