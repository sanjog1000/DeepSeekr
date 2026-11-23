"""Offline immutable-generation clone/migration and bounded append/delete updates."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from .ingest import safe_url,sha
from .publication import flush_generation,publish_new
from .semantic import service_identity

def derive_generation(base,destination,worker,operations=None,endpoint='http://127.0.0.1:8000/embed'):
    from .server import load_snapshot
    base=Path(base).resolve();destination=Path(destination).absolute();worker=Path(worker).resolve()
    if destination.exists():raise ValueError('Destination exists; choose a NEW generation')
    manifest,metadata=load_snapshot(base);base_signature=sha(base/'manifest.json')
    spec=None
    if manifest['mode']=='hybrid':
        spec=json.loads((base/'embedding.json').read_text(encoding='utf-8'))
        if operations is not None and service_identity(endpoint)!=spec:raise ValueError('Encoder generation incompatible with update')
    with (base/'engine/documents.bin').open('rb') as stream:current=struct.unpack('<IIQ',stream.read(16))[1]
    deleted=[];additions=[];added_bytes=0
    if operations is not None:
        if not isinstance(operations,list) or not 1<=len(operations)<=4096:raise ValueError('Update requires1..4096operations')
        for operation in operations:
            if not isinstance(operation,dict):raise ValueError('Invalid update operation')
            if operation.get('op')=='delete':
                ident=operation.get('id')
                if type(ident)is not int or ident not in metadata or ident in deleted:raise ValueError('Missing/duplicate deletion ID')
                deleted.append(ident)
            elif operation.get('op')=='add':
                doc=operation.get('document')
                if not isinstance(doc,dict) or any(not isinstance(doc.get(k),str) or not doc[k].strip() for k in ['url','title','content']):raise ValueError('Invalid added document')
                ident=doc.get('id')
                if type(ident)is not int or not current<ident<2**32:raise ValueError('Added IDs must be fresh and greater than all previous IDs')
                if len(doc['content'].encode())>8*1024*1024 or len(doc['title'])>1024 or not safe_url(doc['url']):raise ValueError('Added document exceeds policy')
                added_bytes+=len(doc['content'].encode())
                if added_bytes>256*1024*1024:raise ValueError('Update exceeds256MiB content policy')
                additions.append({k:doc[k] for k in ['id','url','title','content']})
            else:raise ValueError('Unknown update operation')
        additions.sort(key=lambda d:d['id'])
        if len({d['id'] for d in additions})!=len(additions):raise ValueError('Duplicate added ID')
    merged={i:d for i,d in metadata.items() if i not in deleted};urls={d['url'] for d in merged.values()}
    for doc in additions:
        if doc['url'] in urls:raise ValueError('Duplicate live URL')
        doc['content_sha256']=hashlib.sha256(doc['content'].encode()).hexdigest();merged[doc['id']]=doc;urls.add(doc['url'])
    encoded=json.dumps([merged[i] for i in sorted(merged)],ensure_ascii=False).encode()
    if len(encoded)>256*1024*1024 or len(merged)>1000000:raise ValueError('Updated metadata exceeds generation policy')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.deepseekr-derive-',dir=destination.parent) as tmp:
        temp=Path(tmp);snapshot=temp/'snapshot'
        if operations is None:
            subprocess.run([str(worker),'clone',str(base),manifest['mode'],endpoint,str(snapshot)],check=True)
        else:
            corpus=temp/'delta.bin'
            with corpus.open('wb') as out:
                out.write(struct.pack('<IQ',0x44534331,len(additions)))
                for doc in additions:
                    out.write(struct.pack('<I',doc['id']))
                    for text in [doc['url'],doc['content']]:
                        raw=text.encode();out.write(struct.pack('<Q',len(raw)));out.write(raw)
            removals=temp/'deletions.bin';removals.write_bytes(struct.pack('<IQ',0x44454c31,len(deleted))+b''.join(struct.pack('<I',i) for i in deleted))
            subprocess.run([str(worker),'update',str(base),manifest['mode'],endpoint,str(corpus),str(snapshot),str(removals)],check=True)
            if spec and service_identity(endpoint)!=spec:raise ValueError('Encoder changed during update')
        (snapshot/'metadata.json').write_bytes(encoded)
        for name in ['embedding.json','embedding.identity']:
            if spec:shutil.copyfile(base/name,snapshot/name)
        if sha(base/'manifest.json')!=base_signature:raise ValueError('Source generation changed during derive')
        load_snapshot(base)
        new=dict(manifest);new.update({'documents':len(merged),'worker_sha256':sha(worker),'parent_manifest_sha256':base_signature,'parent_source_sha256':manifest.get('source_sha256'),'source_sha256':hashlib.sha256(encoded).hexdigest(),'source_format':'canonical merged metadata JSON','operation':'migration' if operations is None else 'append-delete','delta':{'added_ids':[d['id'] for d in additions],'deleted_ids':deleted},'files':{p.relative_to(snapshot).as_posix():sha(p) for p in snapshot.rglob('*') if p.is_file()}})
        (snapshot/'manifest.json').write_text(json.dumps(new,indent=2),encoding='utf-8')
        load_snapshot(snapshot)
        flush_generation(snapshot);publish_new(snapshot,destination)
    return new

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',required=True);p.add_argument('--destination',required=True);p.add_argument('--worker',required=True);p.add_argument('--operations');p.add_argument('--endpoint',default='http://127.0.0.1:8000/embed');a=p.parse_args()
    operations=None
    if a.operations:
        path=Path(a.operations)
        if path.stat().st_size>16*1024*1024:p.error('Operation file exceeds16MiB')
        operations=json.loads(path.read_text(encoding='utf-8'))
    print(json.dumps(derive_generation(a.base,a.destination,a.worker,operations,a.endpoint),indent=2))
if __name__=='__main__':main()
