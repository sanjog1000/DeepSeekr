"""Offline importer: JSONL documents -> native engine state + verified metadata.
Never invoked from a search request. Uses only Python's standard library.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from urllib.parse import urlsplit
from .publication import publish_new,flush_generation


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def safe_url(url):
    try:
        value = urlsplit(url)
        return (value.scheme in ('http', 'https') and bool(value.hostname)
                and not value.username and not value.password
                and not any(ord(c) <= 32 or ord(c) == 127 for c in url)
                and '\\' not in url and len(url) <= 8192)
    except ValueError:
        return False


def ingest(source, destination, worker, mode='lexical', endpoint='http://127.0.0.1:8000/embed', model=''):
    destination = Path(destination).resolve()
    if destination.exists():
        raise ValueError('Destination exists; select a new snapshot directory')
    if mode == 'hybrid' and not model:
        raise ValueError('Hybrid mode requires --model identifying the embedding model')
    spec=None
    if mode=='hybrid':
        from .semantic import service_identity
        spec=service_identity(endpoint)
        if model!=spec['model']+'@'+spec['revision']:
            raise ValueError('Pinned model must match the live encoder model@revision')
    documents, ids, urls = [], set(), set()
    total_bytes=0
    with Path(source).open('rb') as stream:
        while True:
            line=stream.readline(16*1024*1024+1)
            if not line:break
            total_bytes+=len(line)
            if len(line)>16*1024*1024 or total_bytes>256*1024*1024:
                raise ValueError('Import exceeds 16 MiB line /256 MiB corpus memory policy')
            doc = json.loads(line)
            if not isinstance(doc, dict):
                raise ValueError('Each JSONL row must be a document object')
            ident = doc.get('id')
            if type(ident) is not int or not 0 < ident < 2**32 or ident in ids:
                raise ValueError('Document IDs must be unique positive uint32 values')
            for field in ('title', 'url', 'content'):
                if not isinstance(doc.get(field), str) or not doc[field].strip():
                    raise ValueError('Each document needs title, url and content strings')
            if not safe_url(doc['url']) or doc['url'] in urls:
                raise ValueError('Document URLs must be unique safe HTTP(S) URLs')
            if len(doc['content'].encode()) > 8*1024*1024 or len(doc['title']) > 1024:
                raise ValueError('Document too large')
            doc = {k: doc[k] for k in ('id', 'url', 'title', 'content')}
            doc['content_sha256'] = hashlib.sha256(doc['content'].encode()).hexdigest()
            documents.append(doc); ids.add(ident); urls.add(doc['url'])
    if not documents or len(documents) > 1000000:
        raise ValueError('Corpus must contain 1..1000000 documents')
    metadata_payload=json.dumps(documents,ensure_ascii=False).encode()
    if len(metadata_payload)>256*1024*1024:
        raise ValueError('Serialized metadata exceeds256MiB generation policy')
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Stage on the destination volume so the finished snapshot can be renamed
    # atomically. The cleanup below owns only this private staging directory.
    staging = Path(tempfile.mkdtemp(prefix='.deepseekr-import-', dir=destination.parent))
    try:
        corpus = staging / 'corpus.bin'
        with corpus.open('wb') as out:
            out.write(struct.pack('<IQ', 0x44534331, len(documents)))
            for doc in documents:
                out.write(struct.pack('<I', doc['id']))
                for value in (doc['url'], doc['content']):
                    raw = value.encode(); out.write(struct.pack('<Q', len(raw))); out.write(raw)
        snapshot = staging / 'snapshot'
        command=[str(Path(worker).resolve()), 'ingest', str(snapshot), mode, endpoint, str(corpus)]
        if spec:
            identity_file=staging/'embedding.identity'
            identity_file.write_text(spec['identity_sha256']+' '+str(spec['dimension'])+'\n',encoding='ascii')
            command.append(str(identity_file))
        subprocess.run(command, check=True)
        if spec:
            if service_identity(endpoint)!=spec:raise ValueError('Encoder generation changed during ingestion')
            (snapshot/'embedding.json').write_text(json.dumps(spec,sort_keys=True),encoding='utf-8')
            shutil.copyfile(identity_file,snapshot/'embedding.identity')
        (snapshot/'metadata.json').write_bytes(metadata_payload)
        files = {p.relative_to(snapshot).as_posix(): sha(p) for p in snapshot.rglob('*') if p.is_file()}
        manifest = {'version': 1, 'mode': mode, 'model': model, 'documents': len(documents),
                    'source_sha256': sha(source), 'worker_sha256': sha(worker), 'files': files}
        if spec:manifest['embedding_identity']=spec['identity_sha256']
        (snapshot/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        from .server import load_snapshot
        load_snapshot(snapshot)
        flush_generation(snapshot)
        publish_new(snapshot, destination)
    finally:
        shutil.rmtree(staging)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--snapshot', required=True)
    parser.add_argument('--worker', required=True)
    parser.add_argument('--mode', choices=['lexical', 'hybrid'], default='lexical')
    parser.add_argument('--endpoint', default='http://127.0.0.1:8000/embed')
    parser.add_argument('--model', default='')
    args = parser.parse_args()
    print(json.dumps(ingest(args.source, args.snapshot, args.worker, args.mode, args.endpoint, args.model), indent=2))


if __name__ == '__main__':
    main()
