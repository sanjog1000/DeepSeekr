#!/usr/bin/env python3
"""Local GPU embedding server for the C++ search engine.

Protocol:
request = b'MSE1' + uint32_le(row_count) + repeated(uint32_le(byte_len) + UTF-8 bytes)
response = b'EMB1' + uint32_le(row_count) + uint32_le(dim) + float32 row-major data
"""

import argparse
import struct
from http.server import BaseHTTPRequestHandler, HTTPServer
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.http_limits import BoundedHeadersMixin

MAX_BODY = 8*1024*1024
MAX_RESPONSE = 64*1024*1024

def parse_embedding_request(body):
    if len(body) < 8 or len(body) > MAX_BODY or body[:4] != b'MSE1':
        raise ValueError('Invalid embedding frame')
    rows, = struct.unpack_from('<I', body, 4)
    if not 1 <= rows <= 4096:
        raise ValueError('Invalid embedding row count')
    pos, texts = 8, []
    for _ in range(rows):
        if pos+4 > len(body):
            raise ValueError('Truncated embedding frame')
        size, = struct.unpack_from('<I', body, pos)
        pos += 4
        if size > len(body)-pos:
            raise ValueError('Truncated embedding text')
        texts.append(body[pos:pos+size].decode('utf-8'))
        pos += size
    if pos != len(body):
        raise ValueError('Trailing embedding data')
    return texts

class EmbeddingServer(HTTPServer):
    request_queue_size = 8
    def __init__(self, address, handler):
        self.slot = threading.BoundedSemaphore(1)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='embedding')
        super().__init__(address, handler)
    def process_request(self, request, address):
        if not self.slot.acquire(False):
            request.close()
            return
        self.pool.submit(self.run_request, request, address)
    def run_request(self, request, address):
        try:
            self.finish_request(request, address)
        except (OSError, ValueError, TimeoutError):
            pass
        finally:
            self.shutdown_request(request)
            self.slot.release()
    def server_close(self):
        super().server_close()
        self.pool.shutdown(wait=True)





class Embedder:
    def __init__(self, model_name: str, device: str, dtype: str, max_length: int, batch_size: int):
        self.device = torch.device(device)
        self.dtype = getattr(torch, dtype)
        self.max_length = max_length
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        try:
            self.model = AutoModel.from_pretrained(model_name, torch_dtype=self.dtype, attn_implementation="flash_attention_2")
        except Exception:
            self.model = AutoModel.from_pretrained(model_name, torch_dtype=self.dtype)
        self.model.to(self.device)
        self.model.eval()
        self.dimension = int(getattr(self.model.config, "hidden_size", 0) or getattr(self.model.config, "text_config", {}).get("hidden_size", 0))
        if self.dimension <= 0:
            raise RuntimeError("Could not determine embedding dimension")

    def encode(self, texts):
        outputs = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            tok = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            tok = {k: v.to(self.device) for k, v in tok.items()}
            hidden = self.model(**tok).last_hidden_state
            # Qwen3-Embedding uses last-token pooling. With left padding,
            # the final token is the correct pooled representation.
            if bool((tok["attention_mask"][:, -1].sum() == tok["attention_mask"].shape[0])):
                pooled = hidden[:, -1]
            else:
                lengths = tok["attention_mask"].sum(dim=1) - 1
                pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths]
            pooled = F.normalize(pooled.float(), p=2, dim=1)
            outputs.append(pooled.cpu())
        return torch.cat(outputs, dim=0)


class Handler(BoundedHeadersMixin, BaseHTTPRequestHandler):
    embedder = None

    def log_message(self, fmt, *args):
        return

    def do_POST(self):
        if self.path != "/embed":
            self.send_response(404)
            self.end_headers()
            return
        try:
            raw_length = self.headers.get("Content-Length", "")
            if (not raw_length.isascii() or not raw_length.isdecimal() or len(raw_length)>10 or
                    self.headers.get('Transfer-Encoding') or not 8 <= int(raw_length) <= MAX_BODY):
                raise ValueError("Invalid Content-Length")
            body = self.rfile.read(int(raw_length))
            if len(body) != int(raw_length):
                raise ValueError("Incomplete body")
            texts = parse_embedding_request(body)
            rows = len(texts)
            dimension = self.embedder.dimension
            if not 1 <= dimension <= 65536 or rows*dimension*4+12 > MAX_RESPONSE:
                raise ValueError("Embedding response exceeds limit")
            start = time.monotonic()
            vectors = self.embedder.encode(texts).to(torch.float32).numpy()
            if time.monotonic()-start > 30 or vectors.shape != (rows, dimension) or not __import__('numpy').isfinite(vectors).all():
                raise ValueError("Invalid embedding output or deadline")
            payload = bytearray(b"EMB1")
            payload += struct.pack("<II", rows, vectors.shape[1])
            payload += vectors.tobytes(order="C")

            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except Exception:
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b"Embedding request failed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-Embedding-8B")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--instruction", default="Given a web search query, retrieve relevant passages that answer the query")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    global torch, F, AutoModel, AutoTokenizer
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer
    Embedder.encode = torch.inference_mode()(Embedder.encode)
    if not 1 <= args.batch_size <= 64 or not 1 <= args.max_length <= 8192:
        parser.error('Invalid inference batch/sequence limits')
    Handler.embedder = Embedder(args.model, args.device, args.dtype, args.max_length, args.batch_size)
    print(f"Embedding server ready: {args.model} dim={Handler.embedder.dimension} on {args.device}")
    if args.host not in ('127.0.0.1', 'localhost'):
        parser.error('Embedding service must bind loopback')
    server = EmbeddingServer((args.host, args.port), Handler)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
