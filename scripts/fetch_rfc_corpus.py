"""Download genuine RFC Editor source documents, preserving hashes for replay.
Existing downloads are verified/reused; use the bundled corpus for offline replay.
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

SOURCES = {
    768: 'User Datagram Protocol', 1034: 'Domain Names - Concepts and Facilities',
    1035: 'Domain Names - Implementation and Specification',
    3339: 'Date and Time on the Internet: Timestamps',
    3986: 'Uniform Resource Identifier (URI): Generic Syntax',
    5321: 'Simple Mail Transfer Protocol', 5322: 'Internet Message Format',
    5789: 'PATCH Method for HTTP', 5869: 'HMAC-based Extract-and-Expand Key Derivation Function (HKDF)',
    6265: 'HTTP State Management Mechanism', 6455: 'The WebSocket Protocol',
    6749: 'The OAuth 2.0 Authorization Framework', 6797: 'HTTP Strict Transport Security (HSTS)',
    7519: 'JSON Web Token (JWT)', 7636: 'Proof Key for Code Exchange by OAuth Public Clients',
    8200: 'Internet Protocol, Version 6 (IPv6) Specification',
    8259: 'The JavaScript Object Notation (JSON) Data Interchange Format',
    8446: 'The Transport Layer Security (TLS) Protocol Version 1.3',
    9000: 'QUIC: A UDP-Based Multiplexed and Secure Transport',
    9110: 'HTTP Semantics', 9111: 'HTTP Caching', 9112: 'HTTP/1.1',
    9293: 'Transmission Control Protocol (TCP)', 9309: 'Robots Exclusion Protocol',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='corpus/rfc')
    args = parser.parse_args()
    folder = Path(args.output); folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder/'sources.json'
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    documents, provenance = [], {}
    for ident, title in SOURCES.items():
        url = f'https://www.rfc-editor.org/rfc/rfc{ident}.txt'
        path = folder/f'rfc{ident}.txt'
        if path.exists():
            raw = path.read_bytes()
            if str(ident) in previous and hashlib.sha256(raw).hexdigest() != previous[str(ident)]['sha256']:
                raise ValueError(f'Cached RFC {ident} hash mismatch')
        else:
            request = urllib.request.Request(url, headers={'User-Agent': 'DeepSeekr-corpus-import/1.0'})
            with urllib.request.urlopen(request, timeout=30) as response:
                raw = response.read(8*1024*1024+1)
            if len(raw) > 8*1024*1024 or not any(marker in raw[:5000] for marker in (b'Request for Comments', b'RFC 768')):
                raise ValueError(f'Unexpected RFC content: {url}')
            path.write_bytes(raw)
        content = raw.decode('utf-8').replace('\r\n', '\n')
        documents.append({'id': ident, 'title': f'RFC {ident}: {title}', 'url': url, 'content': content})
        provenance[str(ident)] = {'url': url, 'file': path.name, 'sha256': hashlib.sha256(raw).hexdigest()}
        print(f'RFC {ident}: {len(raw)} bytes', flush=True)
    (folder/'documents.jsonl').write_text(''.join(json.dumps(doc, ensure_ascii=False)+'\n' for doc in documents), encoding='utf-8')
    manifest_path.write_text(json.dumps(provenance, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
