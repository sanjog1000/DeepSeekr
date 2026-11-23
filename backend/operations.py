"""Bounded in-memory operational controls; never retain queries or tokens."""
from collections import Counter, deque
import hmac
import json
import sys
import threading
import time


class Operations:
    def __init__(self, token='', rate=120, clients=4096):
        if token and (len(token) < 32 or not token.isascii() or any(ord(c)<=32 or ord(c)>=127 for c in token)):
            raise ValueError('API token must contain 32+ printable ASCII characters')
        if not 1 <= rate <= 10000 or not 1 <= clients <= 4096:
            raise ValueError('Invalid request quota')
        self.token, self.rate, self.capacity = token, rate, clients
        self.clients, self.status = {}, Counter()
        self.latencies = deque(maxlen=2048)
        self.lock = threading.Lock()
        self.started = time.monotonic()

    def authorize(self, address, authorization, now=None):
        now = time.monotonic() if now is None else now
        # Charge invalid credentials too, so brute-force failures are bounded.
        with self.lock:
            if address not in self.clients:
                self.clients = {k:v for k,v in self.clients.items() if now-v[0] < 60}
                if len(self.clients) >= self.capacity: return 429
                self.clients[address] = [now,0]
            slot = self.clients[address]
            if now-slot[0] >= 60: slot[:] = [now,0]
            slot[1] += 1
            if slot[1] > self.rate: return 429
        if self.token and not hmac.compare_digest(authorization.encode('utf-8'), ('Bearer '+self.token).encode('ascii')):
            return 401
        return 200

    def record(self, request_id, status, elapsed, route):
        with self.lock:
            self.status[str(status)] += 1
            self.latencies.append(elapsed)
        try:
            print(json.dumps(dict(event='http_request',request_id=request_id,status=status,duration_ms=round(elapsed,3),route=route)),file=sys.stderr,flush=True)
        except OSError: pass  # unavailable logging must not rewrite a sent response

    def snapshot(self):
        with self.lock:
            values = sorted(self.latencies)
            return {'uptime_seconds':time.monotonic()-self.started,'status_counts':dict(self.status),
                    'latency_window':len(values),'latency_capacity':2048,
                    'latency_ms':{k:values[int((len(values)-1)*p)] if values else None for k,p in [('p50',.5),('p95',.95),('p99',.99)]},
                    'quota_clients':len(self.clients),'quota_per_minute':self.rate}
