"""Owned fixture acquisition only; no internet access."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from backend.crawl import Crawl, Policy, canonical, normalize


class Fixture(BaseHTTPRequestHandler):
    calls=[]
    def log_message(self,*a): pass
    def do_GET(self):
        self.calls.append((self.path,self.headers.get('If-None-Match')))
        status=200; mime='text/html'; body=b''
        if self.path=='/robots.txt': mime='text/plain'; body=b'User-agent: *\nDisallow: /denied'
        elif self.path=='/': body=b'<title>Owned fixture</title><nav>noise</nav><p>Protocol alpha</p><a href="/second#x">second</a><a href="/copy">copy</a><a href="/denied">denied</a><a href="/cross">cross</a><a href="/big">big</a><a href="/mime">mime</a><a href="/retry">retry</a>'
        elif self.path in ('/second','/copy'): body=b'<title>Second</title><script>evil</script><p>Beta evidence</p>'
        elif self.path=='/cross': status=302
        elif self.path=='/big': body=b'x'*4097
        elif self.path=='/mime': mime='image/png'; body=b'invalid'
        elif self.path=='/retry' and sum(p=='/retry' for p,_ in self.calls)==1: status=503
        else: body=b'<p>Recovered content</p>'
        if self.headers.get('If-None-Match')=='"v1"': status=304; body=b''
        self.send_response(status); self.send_header('Content-Type',mime); self.send_header('ETag','"v1"')
        if self.path=='/cross': self.send_header('Location',f'http://localhost:{self.server.server_port}/secret')
        self.end_headers(); self.wfile.write(body)


class CrawlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=HTTPServer(('127.0.0.1',0),Fixture)
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start()
        cls.url=f'http://127.0.0.1:{cls.server.server_port}/'
    @classmethod
    def tearDownClass(cls): cls.server.shutdown();cls.server.server_close();cls.thread.join()
    def test_normalization_and_policy(self):
        self.assertEqual(canonical('HTTP://EXAMPLE.COM:80/a#b'),'http://example.com/a')
        for url in ['file:///a','http://user:x@example.com/','http://example.com/\\x']:
            with self.assertRaises(ValueError): canonical(url)
        with self.assertRaises(ValueError): Policy(self.url).fetch(self.url)
        with self.assertRaises(ValueError): Policy('http://localhost/',fixture=True)
        title,text,_=normalize('<TITLE>Café</TITLE><nav>ignore</nav><p>Café text &amp; facts</p>'.encode(),'text/html',self.url)
        self.assertEqual(title,'Café');self.assertEqual(text,'Café text & facts')
    def test_restart_dedup_conditional_and_failures(self):
        Fixture.calls=[]
        with tempfile.TemporaryDirectory() as folder:
            db=Path(folder)/'crawl.db'
            def open_crawl(): return Crawl(db,Policy(self.url,fixture=True,delay=0,limit=4096),max_pages=20,max_frontier=20)
            c=open_crawl();c.run(budget=1);c.db.close()  # durable interruption boundary
            c=open_crawl()
            try:
                result=c.run();self.assertEqual(result['states']['done'],4)
                target=Path(folder)/'a.jsonl';self.assertEqual(c.export(target),3)
                duplicate=Path(folder)/'b.jsonl';c.export(duplicate);self.assertEqual(target.read_bytes(),duplicate.read_bytes())
                self.assertNotIn('/denied',[p for p,_ in Fixture.calls]);self.assertNotIn('/secret',[p for p,_ in Fixture.calls])
                self.assertEqual(c.db.execute('select state from urls where url=?',(self.url+'big',)).fetchone()[0],'failed')
                c.recrawl();c.run()
                self.assertIn(('/second','"v1"'),Fixture.calls)
                with self.assertRaises(FileExistsError): c.export(target)
                with self.assertRaises(ValueError): Crawl(db,Policy(self.url+'other',fixture=True))
            finally:c.db.close()
    def test_killed_checkpoint_writer_rolls_back_uncommitted_content(self):
        with tempfile.TemporaryDirectory() as folder:
            db=Path(folder)/'crash.db'
            code=('from backend.crawl import Crawl,Policy;import sys,time;'
                  'c=Crawl(sys.argv[1],Policy(sys.argv[2],fixture=True,delay=0),20,20);'
                  'c.run(budget=1);c.db.execute("update urls set content=\'uncommitted\'");'
                  'print("READY",flush=True);time.sleep(10)')
            child=subprocess.Popen([sys.executable,'-c',code,str(db),self.url],stdout=subprocess.PIPE)
            try:
                self.assertEqual(child.stdout.readline().strip(),b'READY')
                child.kill();child.wait(timeout=3)
            finally:
                if child.poll() is None:child.kill();child.wait()
                child.stdout.close()
            c=Crawl(db,Policy(self.url,fixture=True,delay=0,limit=4096),20,20)
            try:
                self.assertNotEqual(c.db.execute('select content from urls where id=1').fetchone()[0],'uncommitted')
                self.assertGreater(c.run()['states']['done'],1)
            finally:c.db.close()


if __name__=='__main__': unittest.main()
