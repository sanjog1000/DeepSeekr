import { useEffect, useRef, useState, type FormEvent } from 'react';
import { getJSON, sourceURL, queryError, type Health, type SearchResponse, type Mode } from './api';
import { DocumentPreview, Highlight, SearchIcon } from './SearchContent';

function locationState() {
  const params = new URLSearchParams(window.location.search);
  const page = Number(params.get('page') || 1);
  return { query: params.get('q') || '', page: Number.isInteger(page) && page > 0 && page <= 20 ? page : 1 };
}
const modes: Record<Mode, { label: string; description: string }> = {
  hybrid: { label: 'Hybrid', description: 'Combines keyword and meaning-based retrieval.' },
  lexical: { label: 'Keyword', description: 'Finds documents that match your query terms.' },
  semantic: { label: 'Semantic', description: 'Finds documents by meaning, beyond exact words.' },
};

export function App() {
  const [route, setRoute] = useState(locationState);
  const [input, setInput] = useState(route.query);
  const [health, setHealth] = useState<Health | null>(null);
  const [healthChecked, setHealthChecked] = useState(false);
  const [data, setData] = useState<SearchResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [validation, setValidation] = useState('');
  const [retry, setRetry] = useState(0);
  const [clientMs, setClientMs] = useState(0);
  const heading = useRef<HTMLHeadingElement>(null);
  const searchInput = useRef<HTMLInputElement>(null);
  const submitted = useRef(false);
  const locked = useRef(false);
  const requestId = useRef(0);
  const hasQuery = route.query.length > 0;
  const mode = data?.mode || health?.mode;

  useEffect(() => {
    let disposed = false;
    let abort: AbortController | null = null;
    let timer: number | undefined;
    const refresh = () => {
      abort?.abort(); clearTimeout(timer);
      const current = new AbortController(); abort = current;
      const currentTimer = window.setTimeout(() => current.abort(), 10000); timer = currentTimer;
      getJSON<Health>('/api/health', current.signal)
        .then(value => { if (!disposed && abort === current && !current.signal.aborted) setHealth(value); })
        .catch(() => { if (!disposed && abort === current) setHealth(null); })
        .finally(() => { if (!disposed && abort === current) setHealthChecked(true); clearTimeout(currentTimer); });
    };
    refresh();
    const interval = window.setInterval(refresh, 30000);
    return () => { disposed = true; abort?.abort(); clearTimeout(timer); clearInterval(interval); };
  }, [retry]);

  useEffect(() => {
    const onPop = () => {
      requestId.current++; locked.current = false; submitted.current = true;
      const state = locationState(); setData(null); setError(''); setValidation(''); setRoute(state); setInput(state.query); setRetry(v => v+1);
    };
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, []);

  useEffect(() => {
    document.title = hasQuery ? `${route.query} — DeepSeekr` : 'DeepSeekr — Search your collection';
    if (!hasQuery) { setData(null); setError(''); setLoading(false); locked.current = false; return; }
    const invalid = queryError(route.query);
    if (invalid) { setError(invalid); setData(null); setLoading(false); locked.current = false; return; }
    const id = ++requestId.current;
    const abort = new AbortController();
    let active = true; let timedOut = false;
    const timer = window.setTimeout(() => { timedOut = true; abort.abort(); }, 12000);
    const begin = performance.now();
    setLoading(true); setError(''); setData(null); locked.current = true;
    const params = new URLSearchParams({ q: route.query, page: String(route.page), limit: '10' });
    getJSON<SearchResponse>(`/api/search?${params}`, abort.signal)
      .then(value => {
        if (!active || abort.signal.aborted || id !== requestId.current) return;
        setData(value); setClientMs(performance.now()-begin);
      })
      .catch(reason => {
        if (active && id === requestId.current && (!abort.signal.aborted || timedOut))
          setError(timedOut ? 'Search took too long. Please try again.' : reason instanceof Error ? reason.message : 'Search is unavailable. Please try again.');
      })
      .finally(() => {
        if (active && id === requestId.current) { setLoading(false); locked.current = false; }
        clearTimeout(timer);
      });
    return () => { active = false; abort.abort(); clearTimeout(timer); };
  }, [route.query, route.page, retry, hasQuery]);

  useEffect(() => {
    if (!loading && hasQuery && (data || error) && submitted.current) { heading.current?.focus(); submitted.current = false; }
  }, [loading, hasQuery, data, error]);

  function navigate(query: string, page = 1) {
    requestId.current++; locked.current = !!query;
    const params = new URLSearchParams({ q: query, page: String(page) });
    window.history.pushState({}, '', query ? `/search?${params}` : '/');
    submitted.current = true;
    setData(null); setError(''); setValidation(''); setLoading(!!query); setRoute({ query, page }); setInput(query);
    if (!query) { searchInput.current?.focus(); return; }
    window.scrollTo({ top: 0, behavior: 'instant' });
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    const query = input.trim(); const invalid = queryError(query);
    if (invalid) { setValidation(invalid); searchInput.current?.focus(); return; }
    if (locked.current && route.query === query && route.page === 1) return;
    if (route.query === query && route.page === 1) { locked.current = true; submitted.current = true; setValidation(''); setRetry(value => value+1); }
    else navigate(query);
  }

  return <div className={`app ${hasQuery ? 'results-view' : 'home-view'}`}>
    <a href="#main" className="skip-link">Skip to content</a>
    <header className="site-header">
      <a className="wordmark" href="/" onClick={event => { event.preventDefault(); navigate(''); }} aria-label="DeepSeekr home">
        <span className="brand-symbol" aria-hidden="true"><SearchIcon/></span>DeepSeekr<span className="brand-dot">.</span>
      </a>
      <span className="header-note" role="status"><span aria-hidden="true" className={health ? 'status-dot' : 'status-dot offline'}/>{health ? 'Index connected' : healthChecked ? 'Index unavailable' : 'Connecting to index'}</span>
    </header>
    <main id="main" tabIndex={-1}>
      {!hasQuery && <section className="hero" aria-labelledby="hero-title">
        <div className="eyebrow">YOUR COLLECTION, WITHIN REACH</div>
        <h1 id="hero-title">Find your next <span>insight.</span></h1>
        <p>Search indexed documents. Find the words, follow the meaning.</p>
      </section>}
      <div className="search-dock">
        <div className="search-area">
          <form role="search" onSubmit={submit} className="search-form" noValidate>
            <label htmlFor="query" className="sr-only">Search indexed documents</label>
            <SearchIcon/>
            <input id="query" ref={searchInput} type="search" value={input} onChange={event => { setInput(event.target.value); setValidation(''); }}
              placeholder="Search your collection" maxLength={1024} autoComplete="off" required aria-invalid={!!validation} aria-describedby={validation ? 'query-error' : undefined}/>
            <button type="submit" disabled={loading && input.trim() === route.query} aria-label="Search">Search <span aria-hidden="true">→</span></button>
          </form>
          {validation && <p id="query-error" className="query-error" role="alert">{validation}</p>}
          <div className="search-tools">
            <span className="active-mode">{mode ? <><span className="mode-tag">{modes[mode].label}</span><span className="mode-description">{modes[mode].description}</span></> : 'Retrieval details appear when connected.'}</span>
            <details className="mode-details"><summary>Search modes</summary><div className="mode-explanation">
              <h2>How this collection is searched</h2>
              <p>The connected service sets the retrieval mode. Changing modes requires server configuration.</p>
              <dl>{(Object.keys(modes) as Mode[]).map(key => <div key={key}><dt>{modes[key].label}{key === mode ? ' · Active' : ''}</dt><dd>{modes[key].description}</dd></div>)}</dl>
            </div></details>
          </div>
        </div>
      </div>
      {!hasQuery && <section className="index-card" aria-labelledby="collection-heading">
        <div className="collection-icon" aria-hidden="true">▤</div>
        <div><h2 id="collection-heading">Your indexed collection</h2><p>{health ? `${health.documents.toLocaleString()} documents · ${modes[health.mode].label} retrieval` : 'Collection details appear when the API is connected.'}</p><p className="collection-scope">Search covers this index, rather than the entire web.</p></div>
        {!health && healthChecked && <button className="text-button" onClick={() => setRetry(v => v+1)}>Reconnect</button>}
      </section>}
      {hasQuery && <section className="results" aria-labelledby="results-heading" aria-busy={loading}>
        <div className="results-heading-row"><h1 id="results-heading" tabIndex={-1} ref={heading}>{loading ? 'Searching your collection' : error ? 'Search unavailable' : `Results for “${route.query}”`}</h1></div>
        <div aria-live="polite" role="status" className="result-status">
          {loading ? 'Finding relevant documents…' : data ? `${data.pagination.total}${data.pagination.total === data.pagination.window ? '+' : ''} results in this ranking window · ${clientMs.toFixed(0)} ms in browser` : ''}
        </div>
        {loading && <div className="skeletons" aria-hidden="true">{[1,2,3].map(key => <div className="skeleton" key={key}><i/><i/><i/></div>)}</div>}
        {error && <div role="alert" className="state-card"><span className="state-icon" aria-hidden="true">!</span><h2>We couldn’t complete that search</h2><p>{error}</p><button className="secondary-button" onClick={() => { submitted.current = true; setRetry(value => value+1); }}>Try again</button></div>}
        {data && data.results.length === 0 && <div className="state-card"><SearchIcon/><h2>No documents found</h2><p>Try fewer words or a broader question. Search covers only the documents in this index.</p>
          {route.page > 1 && <button className="secondary-button" onClick={() => navigate(route.query)}>Back to first page</button>}</div>}
        {data && data.results.length > 0 && <>
          <ol className="result-list" start={(route.page-1)*10+1}>{data.results.map(result => {
            const source = sourceURL(result.url);
            const constructed = source?.hostname === 'scifact.apps.allenai.org';
            return <li key={`${data.snapshot}-${result.id}`} data-document-id={result.id}><article>
              <div className="source-line"><span className="source-monogram" aria-hidden="true">{constructed ? 'S' : source?.hostname[0]?.toUpperCase() || 'D'}</span><span>{constructed ? 'SciFact · Indexed document' : source?.hostname || 'Indexed document'}</span><span className="result-rank"><span className="sr-only">Result </span>{String(result.rank).padStart(2, '0')}</span></div>
              {constructed ? <DocumentPreview result={result}/> : <h2>{source ? <a href={source.href} rel="noopener noreferrer">{result.title}<span aria-hidden="true"> ↗</span></a> : result.title}</h2>}
              {constructed ? <p className="source-path">Record {result.id} · Publication link unverified</p> : source && <p className="source-path">{source.hostname}{source.pathname}</p>}
              <p className="snippet">{result.snippet ? <Highlight text={result.snippet} query={route.query}/> : 'No excerpt is available for this document.'}</p>
            </article></li>;
          })}</ol>
          <nav className="pagination" aria-label="Search result pages">
            <button disabled={route.page === 1 || loading} onClick={() => navigate(route.query, route.page-1)}>← Previous</button>
            <span>Page <strong>{route.page}</strong> of {data.pagination.pages}</span>
            <button disabled={!data.pagination.has_next || loading} onClick={() => navigate(route.query, route.page+1)}>Next →</button>
          </nav>
          <details className="timing-details"><summary>About these results</summary><p>Results come from your indexed documents. Pagination covers up to {data.pagination.window} ranked matches, not a count of the entire web. Retrieval mode: {modes[data.mode].label}. Highlighting shows exact query words in the excerpt; it does not explain the ranking.</p><p>API {data.timing.request_ms.toFixed(2)} ms · C++ retrieval {data.timing.retrieval_ms.toFixed(2)} ms · Embeddings {data.timing.embedding_ms.toFixed(2)} ms. Browser time includes network and JSON parsing, before rendering.</p><p>Snapshot: <code>{data.snapshot}</code>. Indexed text may differ from the current publication.</p></details>
        </>}
      </section>}
    </main>
    <footer><span>DeepSeekr <span className="footer-separator">/</span> A clearer path to knowledge.</span><span>Built around your indexed documents.</span></footer>
  </div>;
}
