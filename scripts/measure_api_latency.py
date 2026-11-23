"""Measure process-to-ready, first query, warm HTTP and concurrent HTTP separately."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def percentile(values, p):
    ordered = sorted(values); position = (len(values)-1)*p
    lower = int(position); upper = min(len(values)-1, lower+1)
    return ordered[lower]+(ordered[upper]-ordered[lower])*(position-lower)


def main():
    begin = time.perf_counter()
    process = subprocess.Popen([sys.executable, '-m', 'backend.server', '--port', '0'], cwd=ROOT,
                               stdout=subprocess.PIPE, text=True, encoding='utf-8')
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            ready = json.loads(pool.submit(process.stdout.readline).result(timeout=30))
        cold = (time.perf_counter()-begin)*1000
        base = ready['listening']
        cases = json.loads((ROOT/'tests/query_cases.json').read_text())

        def request(query):
            start = time.perf_counter()
            with urlopen(base+'/api/search?'+urlencode({'q': query}), timeout=15) as response:
                value = json.load(response)
            if value['query'] != query or not value['results']:
                raise ValueError('Unexpected measured search response')
            return {'query': query, 'client_http_ms': (time.perf_counter()-start)*1000, **value['timing']}

        first = request(cases[0][0])
        warm = [request(query) for query, _ in cases]
        with ThreadPoolExecutor(max_workers=8) as pool:
            concurrent = list(pool.map(request, [query for query, _ in cases]*2))
        result = {'process_spawn_to_listening_ms': cold, 'startup': ready, 'first_query': first,
                  'warm': {'count': len(warm), 'client_http_p50_ms': statistics.median(r['client_http_ms'] for r in warm),
                           'client_http_p95_ms': percentile([r['client_http_ms'] for r in warm], .95)},
                  'concurrent': {'clients': 8, 'requests': len(concurrent),
                                 'client_http_p50_ms': statistics.median(r['client_http_ms'] for r in concurrent),
                                 'client_http_p95_ms': percentile([r['client_http_ms'] for r in concurrent], .95)},
                  'warm_queries': warm, 'concurrent_queries': concurrent}
        output = ROOT/'integration-results/api-latency.json'; output.parent.mkdir(exist_ok=True)
        output.write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps({k:v for k,v in result.items() if not k.endswith('_queries')}, indent=2))
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait()
        process.stdout.close()


if __name__ == '__main__':
    main()
