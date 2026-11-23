"""Model-free failure fixtures; real model checks live in Stage5 evidence runner."""
import json, math, os, struct, tempfile, time, unittest
from pathlib import Path
from scripts.cpu_embedding_server import IsolatedEncoder,identity
from backend.semantic import validate_identity

def hang_encoder(conn,folder):
    conn.send(('ready',identity(folder)));conn.recv();time.sleep(30)
def nan_encoder(conn,folder):
    conn.send(('ready',identity(folder)));conn.recv();conn.send(('vectors',struct.pack('<384f',*([float('nan')]*384))))

class CpuSemantics(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.folder=Path(self.temp.name)
        spec={'model':'security-fixture-NOT-a-semantic-model','revision':'a'*40,'dimension':384,'max_length':256,'pooling':'attention-mask-mean','normalization':'l2','query_prefix':'','document_prefix':'','threads':1,'batch_size':1,'files':{'onnx/model.onnx':__import__('hashlib').sha256(b'fixture').hexdigest(),'tokenizer.json':__import__('hashlib').sha256(b'fixture').hexdigest()}}
        (self.folder/'onnx').mkdir();(self.folder/'onnx/model.onnx').write_bytes(b'fixture');(self.folder/'tokenizer.json').write_bytes(b'fixture')
        spec['identity_sha256']=__import__('hashlib').sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        (self.folder/'identity.json').write_text(json.dumps(spec));self.spec=spec
    def tearDown(self):self.temp.cleanup()
    def test_timeout_terminates_process_and_restarts_boundedly(self):
        enc=IsolatedEncoder(self.folder,.05,target=hang_encoder);pid=enc.process.pid
        start=time.monotonic()
        try:
            with self.assertRaises(TimeoutError):enc.encode(['input'])
            self.assertLess(time.monotonic()-start,3);self.assertIsNone(enc.process)
            with self.assertRaises(TimeoutError):enc.encode(['retry'])
            self.assertIsNone(enc.process)
        finally:enc.close()
    def test_nonfinite_output_terminates_process(self):
        enc=IsolatedEncoder(self.folder,1,target=nan_encoder)
        try:
            with self.assertRaises(ValueError):enc.encode(['input'])
            self.assertIsNone(enc.process)
        finally:enc.close()
    def test_oversize_and_empty_rejected_before_inference(self):
        enc=IsolatedEncoder(self.folder,1,target=hang_encoder)
        try:
            for texts in [[],['x']*9,['x'*32769]]:
                with self.assertRaises(ValueError):enc.encode(texts)
        finally:enc.close()
    def test_revision_or_dimension_change_without_new_digest_rejected(self):
        for field,value in [('revision','b'*40),('dimension',768),('query_prefix','wrong')]:
            altered=dict(self.spec);altered[field]=value
            with self.assertRaises(ValueError):validate_identity(altered)
    def test_file_corruption_and_load_failure(self):
        (self.folder/'onnx/model.onnx').write_bytes(b'corrupt')
        with self.assertRaises(ValueError):identity(self.folder)
        with self.assertRaises(ValueError):IsolatedEncoder(self.folder)
if __name__=='__main__':unittest.main()
