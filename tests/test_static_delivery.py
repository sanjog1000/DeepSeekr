import gzip
import http.client
from pathlib import Path
import tempfile
import threading
import unittest
from backend.server import BoundedHTTPServer

class StaticDeliveryTests(unittest.TestCase):
    def test_compression_cache_variation_and_api_privacy(self):
        class App:
            timeout=2
            def health(self):return {'status':'ok'}
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'assets').mkdir()
            content=b'const example = "source";\n'*200
            (root/'assets/index-Abcdef12.js').write_bytes(content)
            (root/'index.html').write_bytes(b'<html>test</html>')
            server=BoundedHTTPServer(('127.0.0.1',0),App(),root)
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            def get(path,headers={}):
                conn=http.client.HTTPConnection(*server.server_address,timeout=3)
                try:
                    conn.request('GET',path,headers=headers);r=conn.getresponse()
                    return r.status,dict(r.getheaders()),r.read()
                finally:conn.close()
            try:
                status,headers,body=get('/assets/index-Abcdef12.js',{'Accept-Encoding':'gzip'})
                self.assertEqual(status,200);self.assertEqual(gzip.decompress(body),content)
                self.assertIn('immutable',headers['Cache-Control']);self.assertIn('Accept-Encoding',headers['Vary'])
                self.assertEqual(get('/assets/index-Abcdef12.js',{'Accept-Encoding':'gzip;q=0'})[2],content)
                self.assertEqual(get('/assets/index-Abcdef12.js',{'Accept-Encoding':'*;q=1,gzip;q=0'})[2],content)
                self.assertEqual(get('/assets/index-Abcdef12.js',{'If-None-Match':headers['ETag']})[0],304)
                self.assertEqual(get('/')[1]['Cache-Control'],'no-cache')
                self.assertEqual(get('/api/health')[1]['Cache-Control'],'no-store')
                self.assertEqual(get('/../secret')[0],404)
            finally:server.shutdown();server.server_close();thread.join()
if __name__=='__main__':unittest.main()
