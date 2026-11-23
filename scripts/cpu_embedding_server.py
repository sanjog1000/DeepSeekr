#!/usr/bin/env python3
"""Pinned local ONNX encoder. One killable inference process; no network model loads."""
import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import struct
import sys
import threading
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.embedding_server import EmbeddingServer, parse_embedding_request
from backend.http_limits import BoundedHeadersMixin
from http.server import BaseHTTPRequestHandler

def identity(folder):
    folder=Path(folder).resolve()
    raw=json.loads((folder/'identity.json').read_text(encoding='utf-8'))
    expected=raw.pop('identity_sha256')
    if hashlib.sha256(json.dumps(raw,sort_keys=True,separators=(',',':')).encode()).hexdigest()!=expected:
        raise ValueError('Model identity digest mismatch')
    if (raw['dimension']!=384 or raw['max_length']!=256 or raw['pooling']!='attention-mask-mean'
        or raw['normalization']!='l2' or raw['query_prefix'] or raw['document_prefix']
        or not 1<=raw['threads']<=4 or not 1<=raw['batch_size']<=8
        or len(raw['revision'])!=40 or not {'onnx/model.onnx','tokenizer.json'}.issubset(raw['files'])):
        raise ValueError('Unsupported model configuration')
    for name,digest in raw['files'].items():
        path=(folder/name).resolve()
        if not path.is_relative_to(folder) or path.stat().st_size>100*1024*1024:raise ValueError('Invalid model file')
        h=hashlib.sha256()
        with path.open('rb') as f:
            for b in iter(lambda:f.read(1048576),b''):h.update(b)
        if h.hexdigest()!=digest:raise ValueError('Model file hash mismatch')
    raw['identity_sha256']=expected
    return raw

def inference_child(connection,folder):
    try:
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer
        spec=identity(folder)
        opts=ort.SessionOptions();opts.intra_op_num_threads=spec['threads'];opts.inter_op_num_threads=1
        opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        session=ort.InferenceSession(str(Path(folder)/'onnx/model.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
        tokenizer=Tokenizer.from_file(str(Path(folder)/'tokenizer.json'))
        tokenizer.enable_truncation(max_length=spec['max_length']);tokenizer.enable_padding(pad_id=0,pad_token='[PAD]')
        connection.send(('ready',spec))
        while True:
            texts=connection.recv();result=[]
            for start in range(0,len(texts),spec['batch_size']):
                enc=tokenizer.encode_batch(texts[start:start+spec['batch_size']])
                inputs={'input_ids':np.array([e.ids for e in enc],dtype=np.int64),'attention_mask':np.array([e.attention_mask for e in enc],dtype=np.int64),'token_type_ids':np.array([e.type_ids for e in enc],dtype=np.int64)}
                hidden=session.run(None,{i.name:inputs[i.name] for i in session.get_inputs()})[0]
                mask=inputs['attention_mask'][...,None].astype(np.float32)
                pooled=(hidden*mask).sum(axis=1)/np.maximum(mask.sum(axis=1),1)
                norms=np.linalg.norm(pooled,axis=1,keepdims=True)
                if pooled.shape!=(len(enc),384) or not np.isfinite(pooled).all() or (norms<1e-12).any():raise ValueError('Invalid model output')
                result.append((pooled/norms).astype('<f4'))
            connection.send(('vectors',np.concatenate(result).tobytes()))
    except (EOFError,BrokenPipeError):pass
    except Exception:
        try:connection.send(('error','Encoder failed'))
        except (EOFError,BrokenPipeError):pass
    finally:connection.close()

class IsolatedEncoder:
    def __init__(self,folder,timeout=3.0,target=inference_child,startup_timeout=30):
        if not .01<=timeout<=30:raise ValueError('Invalid inference timeout')
        self.folder=str(folder);self.timeout=timeout;self.target=target;self.startup_timeout=startup_timeout
        self.process=None;self.connection=None;self.lock=threading.Lock();self.spec=identity(folder)
        self._start()
    def _start(self):
        parent,child=mp.get_context('spawn').Pipe()
        self.connection=parent;self.process=mp.get_context('spawn').Process(target=self.target,args=(child,self.folder),daemon=True)
        self.process.start();child.close()
        if not parent.poll(self.startup_timeout):self.close();raise TimeoutError('Encoder startup deadline')
        kind,spec=parent.recv()
        if kind!='ready' or spec!=self.spec:self.close();raise ValueError('Encoder identity mismatch')
    def close(self):
        if self.process is not None:
            if self.process.is_alive():self.process.terminate()
            self.process.join(1)
            if self.process.is_alive():self.process.kill();self.process.join(1)
            if self.process.is_alive():raise RuntimeError('Encoder process failed to stop')
            self.process.close();self.process=None
        if self.connection is not None:self.connection.close();self.connection=None
    def encode(self,texts):
        if not 1<=len(texts)<=8 or sum(len(t.encode()) for t in texts)>256*1024 or any(len(t.encode())>32768 for t in texts):
            raise ValueError('Input exceeds CPU encoder limits')
        if not self.lock.acquire(False):raise ValueError('Encoder busy')
        try:
            if self.process is None:self._start()
            self.connection.send(texts)
            if not self.connection.poll(self.timeout):raise TimeoutError('Inference deadline')
            kind,data=self.connection.recv()
            if kind!='vectors' or not isinstance(data,bytes) or len(data)!=len(texts)*384*4:raise ValueError('Malformed encoder output')
            values=struct.unpack('<'+'f'*(len(data)//4),data)
            import math
            if not all(math.isfinite(x) for x in values):raise ValueError('Nonfinite encoder output')
            for i in range(len(texts)):
                if abs(sum(x*x for x in values[i*384:(i+1)*384])-1)>.001:raise ValueError('Unnormalized output')
            return data
        except Exception:
            self.close();raise
        finally:self.lock.release()

class Handler(BoundedHeadersMixin,BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        if self.path!='/identity':self.send_error(404);return
        body=json.dumps(self.server.encoder.spec,sort_keys=True).encode()
        self.send_response(200);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
    def do_POST(self):
        try:
            if self.path!='/embed':raise ValueError('Endpoint')
            length=self.headers.get('Content-Length','')
            if (not length.isascii() or not length.isdecimal() or len(length)>7 or not 8<=int(length)<=256*1024
                or self.headers.get('Transfer-Encoding') or self.headers.get('X-Embedding-Identity')!=self.server.encoder.spec['identity_sha256']):raise ValueError('Incompatible request')
            body=self.rfile.read(int(length))
            if len(body)!=int(length):raise ValueError('Incomplete body')
            texts=parse_embedding_request(body)
            data=self.server.encoder.encode(texts)
            payload=b'EMB1'+struct.pack('<II',len(texts),384)+data
            self.send_response(200);self.send_header('Content-Type','application/octet-stream');self.send_header('X-Embedding-Identity',self.server.encoder.spec['identity_sha256'])
            self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
        except TimeoutError:self.send_error(504,'Inference timed out; process terminated')
        except Exception:self.send_error(400,'Embedding request rejected')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model-dir',required=True);p.add_argument('--port',type=int,default=8000);p.add_argument('--timeout',type=float,default=3)
    args=p.parse_args();encoder=IsolatedEncoder(args.model_dir,args.timeout)
    server=EmbeddingServer(('127.0.0.1',args.port),Handler);server.encoder=encoder
    print(json.dumps({'ready':True,'port':server.server_port,'identity':encoder.spec['identity_sha256']}),flush=True)
    try:server.serve_forever()
    finally:server.server_close();encoder.close()
if __name__=='__main__':main()
