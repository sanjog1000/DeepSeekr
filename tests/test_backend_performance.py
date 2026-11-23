"""Correctness equivalence and resource bounds for measured request-path fixes."""
import hashlib
import json
from pathlib import Path
import random
import tempfile
import tracemalloc
import unittest
from backend.server import snippet, first_token_offsets, query_terms
from backend.ingest import sha

class BackendOptimizationTests(unittest.TestCase):
    def test_passages_identical_for_real_corpus_and_unicode(self):
        root=Path(__file__).resolve().parents[1]
        documents=json.loads((root/'state/rfc/metadata.json').read_text(encoding='utf-8'))
        queries=[q for q,_ in json.loads((root/'tests/query_cases.json').read_text(encoding='utf-8'))]
        contents=[d['content'] for d in documents]+[
            'Intro '*70+'Straße İstanbul Σίσυφος café 東京 _wire_ ẞ',
            'ß ss ssß σ ς İ i\u0307 Протокол', '', 'No matching terms.']
        queries+=['STRASSE','ss','İstanbul café','ΣΊΣΥΦΟΣ','the and','nonexistent','東京','ẞ','wire']
        for content in contents:
            offsets,_=first_token_offsets(content,32*1024*1024)
            self.assertIsNotNone(offsets)
            for query in queries:
                self.assertEqual(snippet(content,query),snippet(content,query,offsets=offsets,terms=query_terms(query)))
    def test_tiny_budget_falls_back_completely(self):
        content=' '.join('token'+str(i) for i in range(10000))
        offsets,used=first_token_offsets(content,100)
        self.assertIsNone(offsets);self.assertEqual(used,0)
        self.assertIn('token9999',snippet(content,'token9999',offsets=offsets))
    def test_streaming_hash_matches_and_bounds_temporary_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'large'
            path.write_bytes(b'')
            self.assertEqual(sha(path),hashlib.sha256(b'').hexdigest())
            block=b'12345678'*131072;expected=hashlib.sha256()
            with path.open('wb') as out:
                for _ in range(32):out.write(block);expected.update(block)
            tracemalloc.start()
            self.assertEqual(sha(path),expected.hexdigest())
            _,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
            self.assertLess(peak,3*1024*1024)
if __name__=='__main__':unittest.main()
