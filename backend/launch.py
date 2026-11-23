"""Foreground supervised local deployment with private CPU encoder and cleanup."""
import argparse
import json
import os
import signal
import threading
from .server import BoundedHTTPServer,SearchApplication,load_snapshot


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker',required=True);p.add_argument('--snapshot',required=True)
    p.add_argument('--model-dir');p.add_argument('--port',type=int,default=8088)
    p.add_argument('--static',default='frontend/dist')
    p.add_argument('--check',action='store_true',help='Validate startup and close owned resources immediately')
    a=p.parse_args();manifest,_=load_snapshot(a.snapshot)
    if manifest['mode']=='hybrid' and not a.model_dir:p.error('Hybrid snapshot requires pinned --model-dir')
    encoder=embedding=app=web=None;thread=None
    try:
        endpoint='http://127.0.0.1:8000/embed'
        if manifest['mode']=='hybrid':
            from scripts.cpu_embedding_server import IsolatedEncoder,EmbeddingServer,Handler
            encoder=IsolatedEncoder(a.model_dir)
            embedding=EmbeddingServer(('127.0.0.1',0),Handler);embedding.encoder=encoder
            thread=threading.Thread(target=embedding.serve_forever,daemon=True);thread.start()
            endpoint=f'http://127.0.0.1:{embedding.server_port}/embed'
        app=SearchApplication(a.worker,a.snapshot,endpoint,manifest.get('model',''))
        web=BoundedHTTPServer(('127.0.0.1',a.port),app,a.static,
                              origins=(f'http://127.0.0.1:{a.port}',f'http://localhost:{a.port}'),
                              token=os.getenv('DEEPSEEKR_API_TOKEN',''),rate=int(os.getenv('DEEPSEEKR_RATE_PER_MINUTE','120')))
        print(json.dumps({'event':'deployment_ready','host':'127.0.0.1','port':web.server_port,**app.health()}),flush=True)
        if a.check:return
        def stop(*_):raise KeyboardInterrupt
        signal.signal(signal.SIGTERM,stop)
        try:web.serve_forever()
        except KeyboardInterrupt:pass
    finally:
        if web:web.server_close()
        if app:app.worker.close()
        if embedding:embedding.shutdown();embedding.server_close()
        if thread:thread.join(timeout=5)
        if encoder:encoder.close()


if __name__=='__main__':main()
