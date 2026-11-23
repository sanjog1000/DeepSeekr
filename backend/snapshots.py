"""Read-only generation inventory; reversible quarantine of inactive owned staging."""
import argparse
import json
import os
from pathlib import Path
import re
import time
import uuid
from .ingest import sha
from .publication import publish_new

PENDING=re.compile(r'.+\.pending-[0-9a-f]{32}\Z')
MARKER=b'DEEPSEEKR-PENDING 1\n'

def inspect_generation(directory):
    directory=Path(directory).resolve()
    if (directory/'writer.lease').exists():return {'kind':'staging','activation_allowed':False}
    if (directory/'manifest.json').is_file():
        from .server import load_snapshot
        manifest,documents=load_snapshot(directory)
        return {'kind':'application','documents':len(documents),'mode':manifest['mode'],'identity':sha(directory/'manifest.json'),'integrity':'outer hashes and metadata identity verified; native activation still requires native loader'}
    path=directory/'generation.manifest'
    if not path.is_file():return {'kind':'legacy-or-incomplete','integrity':'not attested; trusted legacy requires native structural validation'}
    if path.stat().st_size>16384:raise ValueError('Oversized native manifest')
    lines=path.read_text(encoding='ascii').splitlines();head=lines[0].split()
    if len(head)!=3 or head[:2]!=['DEEPSEEKR','1'] or not re.fullmatch('[0-9a-f]{32}',head[2]) or not 3<=len(lines)-1<=16:raise ValueError('Invalid native generation manifest')
    seen=set();total=0
    for line in lines[1:]:
        name,size,digest=line.split();p=(directory/name).resolve()
        if name in seen or not p.is_relative_to(directory) or p.is_symlink() or not re.fullmatch('[0-9a-f]{64}',digest):raise ValueError('Invalid native inventory')
        seen.add(name);size=int(size)
        if not 0<=size<=1024**3 or p.stat().st_size!=size or sha(p)!=digest:raise ValueError('Native generation integrity failure')
        total+=size
    if not {'documents.bin','bm25.bin','ann/vectors.fp16'}.issubset(seen):raise ValueError('Missing native components')
    return {'kind':'engine-doc3','generation':head[2],'components':len(seen),'bytes':total,'integrity':'inventory hashes verified; configuration/structural checks remain native loader responsibility'}

def quarantine_stale(root,min_age_hours=24):
    root=Path(root).resolve()
    if min_age_hours<24:raise ValueError('Stale staging requires at least24hours')
    results=[]
    for candidate in sorted(root.iterdir()):
        if not PENDING.fullmatch(candidate.name):continue
        record={'path':str(candidate)};results.append(record)
        if candidate.is_symlink() or candidate.resolve().parent!=root or not candidate.is_dir():record['status']='linked-or-invalid';continue
        marker=candidate/'writer.lease'
        if not marker.is_file() or marker.is_symlink():record['status']='unmanaged-retained';continue
        try:
            with marker.open('r+b') as stream:
                if os.name!='nt':
                    import fcntl
                    fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
                if stream.read(128)!=MARKER:record['status']='unknown-marker-retained';continue
                files=list(candidate.rglob('*'))
                if len(files)>64 or any(p.is_symlink() or not p.resolve().is_relative_to(candidate.resolve()) for p in files):record['status']='unsafe-retained';continue
                newest=max([candidate.stat().st_mtime,*[p.stat().st_mtime for p in files]])
                if time.time()-newest<min_age_hours*3600:record['status']='young-retained';continue
            # Windows prevents directory rename while the exclusive lease is open.
            # Unique staging names are never reused by writers. No file is deleted.
            quarantine=root/'quarantine'
            if quarantine.is_symlink() or not quarantine.resolve().is_relative_to(root):raise ValueError('Unsafe quarantine directory')
            quarantine.mkdir(exist_ok=True)
            destination=quarantine/(candidate.name+'-'+uuid.uuid4().hex)
            publish_new(candidate,destination);record.update(status='quarantined',destination=str(destination))
        except (PermissionError,BlockingIOError):record['status']='active-retained'
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['inspect','quarantine']);p.add_argument('path');a=p.parse_args()
    print(json.dumps(inspect_generation(a.path) if a.action=='inspect' else quarantine_stale(a.path),indent=2))
if __name__=='__main__':main()
