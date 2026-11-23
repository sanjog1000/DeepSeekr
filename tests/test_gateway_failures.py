"""Failure-path coverage; dependency mocks are confined to these tests."""
from concurrent.futures import TimeoutError
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock

from backend.server import APIError, NativeWorker, load_snapshot

ROOT = Path(__file__).resolve().parents[1]


class FailureTests(unittest.TestCase):
    def worker(self):
        worker = NativeWorker.__new__(NativeWorker)
        worker.lock = threading.Lock(); worker.process = Mock()
        worker.process.poll.return_value = None
        worker.reader = Mock()
        worker.available = True
        return worker

    def test_deadline_kills_channel_before_reuse(self):
        worker = self.worker()
        worker.reader.submit.return_value.result.side_effect = TimeoutError()
        with self.assertRaises(APIError) as caught:
            worker.search('WebSocket', 1)
        self.assertEqual(caught.exception.status, 504)
        worker.process.kill.assert_called_once(); worker.process.wait.assert_called_once()
        self.assertFalse(worker.lock.locked())
        worker.process.poll.return_value = 1
        with self.assertRaises(APIError) as unavailable:
            worker.search('TLS', 1)
        self.assertEqual(unavailable.exception.code, 'unavailable')

    def test_queue_deadline_does_not_touch_worker(self):
        worker = self.worker(); worker.lock.acquire()
        try:
            with self.assertRaises(APIError) as caught:
                worker.search('WebSocket', .001)
            self.assertEqual(caught.exception.code, 'busy')
            worker.process.stdin.write.assert_not_called()
        finally:
            worker.lock.release()

    def test_embedding_failure_never_changes_to_lexical(self):
        worker = self.worker()
        worker.reader.submit.return_value.result.return_value = {'error': 'embedding_unavailable'}
        with self.assertRaises(APIError) as caught:
            worker.search('WebSocket', 1)
        self.assertEqual(caught.exception.status, 503)
        self.assertEqual(caught.exception.code, 'embedding_unavailable')

    def test_classified_replies_allow_the_next_correlated_request(self):
        for code, status in (
            ('invalid_semantic_query', 502), ('no_searchable_terms', 400),
            ('embedding_unavailable', 503), ('gpu_unsupported_index', 503),
            ('gpu_unavailable', 503), ('gpu_operation_failed', 503), ('gpu_no_work', 503),
        ):
            with self.subTest(code=code):
                worker = self.worker()
                worker.protocol, worker.next_request_id, worker.embedding_failures = 2, 0, 0
                worker.reader.submit.return_value.result.side_effect = [
                    {'request_id': '1', 'error': code},
                    {'request_id': '2', 'query': 'next', 'results': [], 'embedding_ms': 0,
                     'retrieval_ms': 0, 'worker_ms': 0},
                ]
                with self.assertRaises(APIError) as caught:
                    worker.search('first', 1)
                self.assertEqual((caught.exception.status, caught.exception.code), (status, code))
                self.assertEqual(worker.embedding_failures, int(code == 'embedding_unavailable'))
                self.assertEqual(worker.search('next', 1)['request_id'], '2')
                worker.process.kill.assert_not_called()

    def test_protocol_failures_discard_channel_without_counting_embedding(self):
        for reply in [[], None, {'error': 'private diagnostic'}, {'error': []},
                      {'query': 'terms', 'error': None}, {'query': 'terms', 'results': [None]},
                      {'query': 'terms'}, {'request_id': 'wrong', 'error': 'embedding_unavailable'}]:
            with self.subTest(reply=reply):
                worker = self.worker()
                worker.protocol, worker.next_request_id = 2, 0
                if isinstance(reply, dict):
                    reply.setdefault('request_id', '1')
                worker.reader.submit.return_value.result.return_value = reply
                with self.assertRaises(APIError) as caught:
                    worker.search('terms', 1)
                self.assertEqual((caught.exception.status, caught.exception.code), (503, 'protocol_error'))
                self.assertEqual(getattr(worker, 'embedding_failures', 0), 0)
                worker.process.kill.assert_called_once()
                # poll() can still say the killed channel is alive.
                with self.assertRaises(APIError) as retired:
                    worker.search('next', 1)
                self.assertEqual(retired.exception.code, 'unavailable')
                self.assertEqual(worker.process.stdin.write.call_count, 1)

    def test_malformed_frame_and_closed_pipe_are_distinct(self):
        for failure, code in [(ValueError('frame'), 'protocol_error'), (EOFError(), 'unavailable')]:
            with self.subTest(code=code):
                worker = self.worker()
                worker.reader.submit.return_value.result.side_effect = failure
                with self.assertRaises(APIError) as caught:
                    worker.search('terms', 1)
                self.assertEqual((caught.exception.status, caught.exception.code), (503, code))
                worker.process.kill.assert_called_once()
                self.assertEqual(getattr(worker, 'embedding_failures', 0), 0)

    def test_query_mismatch_invalidates_worker(self):
        worker = self.worker()
        worker.reader.submit.return_value.result.return_value = {'query': 'another query'}
        with self.assertRaises(APIError) as caught:
            worker.search('WebSocket', 1)
        self.assertEqual(caught.exception.code, 'protocol_error')
        worker.process.kill.assert_called_once()

    def test_metadata_tampering_is_detected_even_with_updated_file_hash(self):
        import shutil
        with tempfile.TemporaryDirectory() as temp:
            snapshot = Path(temp)/'snapshot'; shutil.copytree(ROOT/'state/rfc', snapshot)
            metadata = json.loads((snapshot/'metadata.json').read_text(encoding='utf-8'))
            metadata[0]['url'] = 'https://example.org/wrong-document'
            raw = json.dumps(metadata).encode(); (snapshot/'metadata.json').write_bytes(raw)
            manifest = json.loads((snapshot/'manifest.json').read_text())
            manifest['files']['metadata.json'] = hashlib.sha256(raw).hexdigest()
            (snapshot/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'ID/URL metadata mismatch'):
                load_snapshot(snapshot)

    def test_corrupt_snapshot_fails_closed(self):
        import shutil
        with tempfile.TemporaryDirectory() as temp:
            snapshot = Path(temp)/'snapshot'; shutil.copytree(ROOT/'state/rfc', snapshot)
            (snapshot/'engine/bm25.bin').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'integrity failure'):
                load_snapshot(snapshot)

    def test_lexical_snapshot_contains_no_invented_embeddings(self):
        import struct
        raw = (ROOT/'state/rfc/engine/ann/vectors.fp16').read_bytes()
        magic, rows, dimensions = struct.unpack('<IQQ', raw)
        self.assertEqual(magic, 0x56454332); self.assertEqual(rows, 0); self.assertEqual(dimensions, 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
