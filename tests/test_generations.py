import json,os,shutil,struct,subprocess,tempfile,time,unittest,uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from backend.generations import derive_generation
from backend.ingest import sha
from backend.server import SearchApplication,load_snapshot
from backend.snapshots import inspect_generation,quarantine_stale

ROOT=Path(__file__).resolve().parents[1]
WORKER=Path(os.environ['DEEPSEEKR_WORKER'])
BASE=ROOT/'state/rfc'

class Generations(unittest.TestCase):
    def test_legacy_migration_is_new_doc3_and_preserves_source(self):
        before={p.relative_to(BASE).as_posix():sha(p) for p in BASE.rglob('*') if p.is_file()}
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'migrated';derive_generation(BASE,dest,WORKER)
            self.assertEqual(struct.unpack('<I',(dest/'engine/documents.bin').read_bytes()[:4])[0],0x444f4333)
            self.assertEqual(inspect_generation(dest)['documents'],24)
            app=SearchApplication(WORKER,dest)
            try:self.assertIn(6455,[r['id'] for r in app.search('WebSocket handshake',1,20)['results']])
            finally:app.worker.close()
        self.assertEqual(before,{p.relative_to(BASE).as_posix():sha(p) for p in BASE.rglob('*') if p.is_file()})
    def test_append_delete_and_old_reader_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'next';app=SearchApplication(WORKER,BASE)
            try:
                with (BASE/'engine/documents.bin').open('rb') as f:current=struct.unpack('<IIQ',f.read(16))[1]
                ident=current+1
                doc={'id':ident,'url':'https://example.test/append','title':'Generation append validation','content':'Generationappendvalidation WebSocket opening handshake upgraded protocol.'}
                derive_generation(BASE,dest,WORKER,[{'op':'delete','id':6455},{'op':'add','document':doc}])
                new=SearchApplication(WORKER,dest)
                try:
                    self.assertEqual(new.search('Generationappendvalidation',1,10)['results'][0]['id'],ident)
                    self.assertNotIn(6455,[r['id'] for r in new.search('WebSocket',1,20)['results']])
                    self.assertIn(6455,[r['id'] for r in app.search('WebSocket',1,20)['results']])
                    self.assertEqual(load_snapshot(dest)[0]['delta']['deleted_ids'],[6455])
                finally:new.worker.close()
            finally:app.worker.close()
    def test_failed_updates_leave_no_destination(self):
        cases=[[{'op':'delete','id':999999999}],[{'op':'delete','id':6455},{'op':'delete','id':6455}],[{'op':'add','document':{'id':1,'url':'https://example.test/reuse','title':'reuse','content':'reuse'}}],[{'op':'unknown'}]]
        with tempfile.TemporaryDirectory() as tmp:
            for i,ops in enumerate(cases):
                dest=Path(tmp)/str(i)
                with self.assertRaises(ValueError):derive_generation(BASE,dest,WORKER,ops)
                self.assertFalse(dest.exists())
    def test_concurrent_writers_publish_exactly_one_complete_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'generation'
            def clone(_):
                try:derive_generation(BASE,target,WORKER);return True
                except (OSError,ValueError):return False
            with ThreadPoolExecutor(max_workers=2) as pool:success=list(pool.map(clone,range(2)))
            self.assertEqual(sum(success),1);self.assertEqual(len(load_snapshot(target)[1]),24)
    def test_corrupt_native_source_not_published_even_if_outer_hash_updated(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'bad';derive_generation(BASE,source,WORKER)
            path=source/'engine/ann/vectors.fp16';raw=bytearray(path.read_bytes());raw[-1]^=1;path.write_bytes(raw)
            manifest=json.loads((source/'manifest.json').read_text());manifest['files']['engine/ann/vectors.fp16']=sha(path);(source/'manifest.json').write_text(json.dumps(manifest))
            target=Path(tmp)/'should-not-exist'
            with self.assertRaises(subprocess.CalledProcessError):derive_generation(source,target,WORKER)
            self.assertFalse(target.exists())
    def test_active_staging_retained_then_stale_staging_quarantined(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);pending=root/('engine.pending-'+uuid.uuid4().hex)
            child=subprocess.Popen([str(WORKER.with_name('storage_probe.exe')),'lease',str(pending)])
            try:
                deadline=time.monotonic()+2
                while not (pending/'writer.lease').exists() and time.monotonic()<deadline:time.sleep(.01)
                self.assertEqual(inspect_generation(pending)['kind'],'staging')
                self.assertEqual(quarantine_stale(root)[0]['status'],'active-retained')
                self.assertTrue(pending.exists())
                self.assertEqual(child.wait(timeout=5),0)
                old=time.time()-48*3600
                for p in [*pending.rglob('*'),pending]:os.utime(p,(old,old))
                result=quarantine_stale(root)[0]
                self.assertEqual(result['status'],'quarantined');self.assertFalse(pending.exists())
                self.assertTrue((Path(result['destination'])/'writer.lease').exists())
            finally:
                if child.poll()is None:child.kill();child.wait()
if __name__=='__main__':unittest.main()
