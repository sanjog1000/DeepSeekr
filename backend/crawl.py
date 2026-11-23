"""Explicit-origin, bounded offline acquisition. Export feeds backend.ingest;
no crawl or indexing is triggered by an HTTP search request.
"""
import argparse
import hashlib
from html.parser import HTMLParser
import http.client
import ipaddress
import json
from pathlib import Path
import socket
import sqlite3
import ssl
import time
import threading
import unicodedata
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser
from .ingest import safe_url


def canonical(url, base=''):
    url = urljoin(base, url)
    if not safe_url(url):
        raise ValueError('Unsafe URL')
    p = urlsplit(url)
    host = p.hostname.encode('idna').decode('ascii').lower()
    if ':' in host:
        host = '[' + host + ']'
    port = p.port or (443 if p.scheme == 'https' else 80)
    authority = host + ((':' + str(port)) if port != (443 if p.scheme == 'https' else 80) else '')
    return urlunsplit((p.scheme, authority, p.path or '/', p.query, ''))


def origin(url):
    p = urlsplit(canonical(url))
    return p.scheme, p.netloc


class Policy:
    def __init__(self, seed, fixture=False, delay=.25, limit=2*1024*1024, timeout=5):
        self.seed = canonical(seed)
        self.origin = origin(seed)
        self.fixture = fixture
        self.delay, self.limit, self.timeout = delay, limit, timeout
        self.last = 0
        if fixture and urlsplit(self.seed).hostname != '127.0.0.1':
            raise ValueError('Fixture exception only permits literal 127.0.0.1')

    def check(self, url):
        url = canonical(url)
        if origin(url) != self.origin:
            raise ValueError('Origin not authorized')
        return url

    def fetch(self, url, etag='', modified=''):
        deadline = time.monotonic() + self.timeout
        for hop in range(6):
            url = self.check(url)
            time.sleep(max(0, self.delay - (time.monotonic() - self.last)))
            p = urlsplit(url)
            # Resolve once, validate ALL answers, connect directly to the chosen
            # peer. No second DNS lookup, proxy environment, or redirect library.
            answers = socket.getaddrinfo(p.hostname, p.port or (443 if p.scheme == 'https' else 80), type=socket.SOCK_STREAM)
            if not answers or any(not ipaddress.ip_address(a[4][0]).is_global for a in answers) and not self.fixture:
                raise ValueError('Non-public DNS answer')
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise TimeoutError('Fetch deadline')
            family, kind, proto, _, address = answers[0]
            sock = socket.socket(family, kind, proto)
            conn = http.client.HTTPConnection(p.hostname, p.port, timeout=remaining)
            timer = None
            try:
                sock.settimeout(remaining)
                sock.connect(address)
                if p.scheme == 'https':
                    sock.settimeout(max(.001,deadline-time.monotonic()))
                    sock = ssl.create_default_context().wrap_socket(sock, server_hostname=p.hostname)
                def interrupt(active=sock):
                    try: active.shutdown(socket.SHUT_RDWR)
                    except OSError: pass
                timer = threading.Timer(max(0,deadline-time.monotonic()), interrupt)
                timer.daemon = True
                timer.start()
                conn.sock = sock
                headers = {'User-Agent': 'DeepSeekrResearch/1.0', 'Accept-Encoding': 'identity', 'Connection': 'close'}
                if etag: headers['If-None-Match'] = etag
                if modified: headers['If-Modified-Since'] = modified
                self.last = time.monotonic()
                conn.request('GET', urlunsplit(('', '', p.path, p.query, '')), headers=headers)
                response = conn.getresponse()
                if sum(len(k)+len(v) for k,v in response.getheaders()) > 65536:
                    raise ValueError('Headers too large')
                if response.status in (301,302,303,307,308):
                    if hop == 5 or not response.getheader('Location'):
                        raise ValueError('Redirect limit')
                    url = self.check(urljoin(url, response.getheader('Location')))
                    continue
                if response.getheader('Content-Encoding', 'identity').lower() != 'identity':
                    raise ValueError('Encoded response not accepted')
                data = bytearray()
                while True:
                    remaining = deadline-time.monotonic()
                    if remaining <= 0: raise TimeoutError('Fetch deadline')
                    sock.settimeout(remaining)
                    chunk = response.read1(min(65536, self.limit+1-len(data)))
                    if not chunk: break
                    data.extend(chunk)
                    if len(data) > self.limit: raise ValueError('Body too large')
                return response.status, dict((k.lower(),v) for k,v in response.getheaders()), bytes(data), url
            finally:
                if timer: timer.cancel()
                conn.close()
                sock.close()
        raise ValueError('Redirect limit')


class DocumentParser(HTMLParser):
    def __init__(self, base):
        super().__init__(convert_charrefs=True)
        self.base, self.links, self.text, self.title = base, [], [], []
        self.hidden, self.in_title = [], False

    def handle_starttag(self, tag, attrs):
        if tag in ('script','style','nav','footer','header','noscript','template'):
            self.hidden.append(tag)
        if tag == 'title': self.in_title = True
        if tag == 'a' and not self.hidden and len(self.links) < 1024:
            href = dict(attrs).get('href', '')
            try: self.links.append(canonical(href, self.base))
            except ValueError: pass
        if tag in ('p','div','br','li','section','h1','h2'): self.text.append('\n')

    def handle_endtag(self, tag):
        if tag in self.hidden:
            self.hidden = self.hidden[:self.hidden.index(tag)]
        if tag == 'title': self.in_title = False

    def handle_data(self, data):
        if self.in_title: self.title.append(data)
        elif not self.hidden: self.text.append(data)


def normalize(raw, mime, url):
    text = raw.decode('utf-8', errors='replace')
    if mime in ('text/html','application/xhtml+xml'):
        parser = DocumentParser(url); parser.feed(text)
        title, text, links = ' '.join(parser.title), ' '.join(parser.text), parser.links
    elif mime == 'text/plain': title, links = urlsplit(url).path, []
    else: raise ValueError('Unsupported MIME')
    text = unicodedata.normalize('NFC', ' '.join(text.split()))
    title = unicodedata.normalize('NFC', ' '.join(title.split()))[:1024] or url
    if not text: raise ValueError('Empty document')
    return title, text, links


class Crawl:
    def __init__(self, database, policy, max_pages=100, max_frontier=1000):
        if not 1 <= max_pages <= 10000 or not max_pages <= max_frontier <= 20000:
            raise ValueError('Invalid crawl bounds')
        self.policy, self.max_pages, self.max_frontier = policy, max_pages, max_frontier
        db = sqlite3.connect(database)
        try:
            db.execute('pragma synchronous=FULL')
            with db:
                db.execute('create table if not exists settings (origin text primary key)')
                db.execute('create table if not exists urls (id integer primary key, url text unique, state text default "pending", tries integer default 0, title text, content text, digest text, etag text, modified text, error text)')
                recorded = db.execute('select origin from settings').fetchone()
                if recorded and recorded[0] != policy.seed:
                    raise ValueError('Checkpoint seed differs')
                db.execute('insert or ignore into settings values (?)', (policy.seed,))
                db.execute('insert or ignore into urls(url) values (?)', (policy.seed,))
        except BaseException:
            db.close()
            raise
        self.db = db

    def run(self, budget=None):
        # Robots is rechecked on every resume. Network errors and denied origins
        # fail closed. Redirected robots must obey the same exact-origin policy.
        status, _, raw, _ = self.policy.fetch(urljoin(self.policy.seed, '/robots.txt'))
        robots = RobotFileParser()
        if status == 404: robots.parse([])
        elif status == 200: robots.parse(raw.decode('utf-8',errors='replace').splitlines())
        else: raise ValueError('Robots unavailable')
        crawl_delay = robots.crawl_delay('DeepSeekrResearch')
        if crawl_delay is not None:
            if crawl_delay > 60: raise ValueError('Robots delay exceeds local run budget')
            self.policy.delay = max(self.policy.delay, crawl_delay)
        count, start = 0, time.perf_counter()
        while count < (budget if budget is not None else self.max_pages):
            if self.db.execute('select count(*) from urls where state="done"').fetchone()[0] >= self.max_pages: break
            row = self.db.execute('select id,url,tries,etag,modified,content from urls where state="pending" and tries<3 order by id limit 1').fetchone()
            if not row: break
            ident,url,tries,etag,modified,old = row
            # Commit claim first: an interrupted fetch retries at most three times.
            self.db.execute('update urls set tries=tries+1 where id=?',(ident,)); self.db.commit()
            try:
                self.policy.check(url)
                if not robots.can_fetch('DeepSeekrResearch', url): raise ValueError('Robots denied')
                if tries: time.sleep(min(2, .1*2**tries))
                status, headers, raw, final = self.policy.fetch(url,etag or '',modified or '')
                if status == 304 and old:
                    with self.db: self.db.execute('update urls set state="done",error=null where id=?',(ident,))
                else:
                    if status != 200: raise OSError('Fetch status '+str(status))
                    title,content,links = normalize(raw,headers.get('content-type','').split(';')[0].lower().strip(),final)
                    digest = hashlib.sha256(content.encode()).hexdigest()
                    with self.db:
                        retained = self.db.execute('select coalesce(sum(length(cast(content as blob))),0) from urls where id<>?',(ident,)).fetchone()[0]
                        if retained + len(content.encode()) > 128*1024*1024:
                            raise ValueError('Checkpoint content exceeds 128 MiB')
                        self.db.execute('update urls set state="done",title=?,content=?,digest=?,etag=?,modified=?,error=null where id=?',(title,content,digest,headers.get('etag','')[:1024],headers.get('last-modified','')[:1024],ident))
                        capacity = self.max_frontier-self.db.execute('select count(*) from urls').fetchone()[0]
                        for link in dict.fromkeys(links):
                            if capacity <= 0: break
                            try: self.policy.check(link)
                            except ValueError: continue
                            cursor=self.db.execute('insert or ignore into urls(url) values (?)',(link,)); capacity -= cursor.rowcount
            except (OSError, ValueError, http.client.HTTPException) as exc:
                with self.db: self.db.execute('update urls set state=?,error=? where id=?',('failed' if tries+1>=3 or isinstance(exc,ValueError) else 'pending',type(exc).__name__,ident))
            count += 1
        return {'attempts':count,'seconds':time.perf_counter()-start,'states':dict(self.db.execute('select state,count(*) from urls group by state'))}

    def recrawl(self):
        with self.db: self.db.execute('update urls set state="pending",tries=0 where state in ("done","failed")')

    def export(self, destination):
        # Exclusive destination: partial exports are never ingested automatically.
        # Keep the lowest assigned ID for each normalized content hash.
        seen=set(); count=0
        with Path(destination).open('x',encoding='utf-8') as out:
            for ident,url,title,content,digest in self.db.execute('select id,url,title,content,digest from urls where state="done" order by id'):
                if digest in seen: continue
                seen.add(digest); count+=1
                out.write(json.dumps(dict(id=ident,url=url,title=title,content=content),ensure_ascii=False)+'\n')
        return count


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',required=True,help='Exact origin operator is authorized to crawl')
    p.add_argument('--checkpoint',required=True); p.add_argument('--export',required=True)
    p.add_argument('--max-pages',type=int,default=100); p.add_argument('--recrawl',action='store_true')
    a=p.parse_args(); crawl=Crawl(a.checkpoint,Policy(a.seed),a.max_pages)
    try:
        if a.recrawl: crawl.recrawl()
        result=crawl.run(); result['exported']=crawl.export(a.export); print(json.dumps(result))
    finally: crawl.db.close()


if __name__=='__main__': main()
