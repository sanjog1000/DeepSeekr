
import { useEffect, useRef, useState, type FormEvent } from 'react';
import { queryError } from './api';
import { SearchResults } from './SearchResults';
import { Collection, ConnectionStatus, Icon, modes, SearchMetrics, SearchSettings } from './WorkspaceUI';
import { useConnection, useSearch, useTheme } from './useWorkspace';

export function App() {
  const { route, state, navigate, changeLimit, retry } = useSearch();
  const { connection, reconnect } = useConnection();
  const { theme, toggleTheme } = useTheme();
  const [input, setInput] = useState(route.query);
  const [validation, setValidation] = useState('');
  const queryInput = useRef<HTMLInputElement>(null);
  const resultsHeading = useRef<HTMLHeadingElement>(null);
  const focusResults = useRef(false);
  const hasQuery = !!route.query;
  const data = state.status === 'ready' ? state.data : null;
  const health = connection.status === 'connected' ? connection.health : null;
  const mode = data?.mode ?? health?.mode;
  const offline = connection.status === 'unavailable' || connection.status === 'error';
  const duplicate = state.status === 'loading' && input.trim() === route.query && route.page === 1;

  useEffect(() => {
    setInput(route.query);
    setValidation('');
  }, [route.query]);

  useEffect(() => {
    if (focusResults.current && (state.status === 'ready' || state.status === 'error')) {
      resultsHeading.current?.focus({ preventScroll: true });
      focusResults.current = false;
    }
  }, [state.status]);

  useEffect(() => {
    function focusSearch(event: KeyboardEvent) {
      if (event.defaultPrevented || event.key !== '/' || event.ctrlKey || event.metaKey || !event.altKey || event.shiftKey ||
          event.target instanceof HTMLElement && event.target.closest('input, textarea, select, [contenteditable], details[open]')) return;
      event.preventDefault();
      queryInput.current?.focus();
    }
    window.addEventListener('keydown', focusSearch);
    return () => window.removeEventListener('keydown', focusSearch);
  }, []);

  function submit(event: FormEvent) {
    event.preventDefault();
    const query = input.trim();
    const error = queryError(query);
    if (error) {
      setValidation(error);
      queryInput.current?.focus();
      return;
    }
    if (offline || duplicate) return;
    setInput(query);
    setValidation('');
    focusResults.current = true;
    navigate({ query, page: 1, limit: route.limit });
    window.scrollTo({ top: 0, behavior: 'instant' });
  }

  function goToPage(page: number) {
    focusResults.current = true;
    navigate({ ...route, page });
    window.scrollTo({ top: 0, behavior: 'instant' });
  }

  return <div className={hasQuery ? 'app results-view' : 'app home-view'}>
    <a href="#main" className="skip-link">Skip to content</a>
    <header className="site-header">
      <div className="header-inner">
        <a className="wordmark" href="/" aria-label="DeepSeekr home" onClick={event => {
          if (event.button || event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return;
          event.preventDefault();
          focusResults.current = false;
          setInput('');
          setValidation('');
          navigate({ ...route, query: '', page: 1 });
          queryInput.current?.focus();
        }}>
          <span className="brand-symbol"><Icon name="search"/></span>DeepSeekr
        </a>
        <div className="header-actions">
          <ConnectionStatus connection={connection}/>
          <button type="button" className="theme-button" aria-label="Dark theme" aria-pressed={theme === 'dark'} onClick={toggleTheme}>
            <Icon name={theme === 'dark' ? 'moon' : 'sun'}/><span aria-hidden="true">Theme</span>
          </button>
        </div>
      </div>
    </header>
    <main id="main" className="workspace" tabIndex={-1}>
      {!hasQuery && <div className="intro">
        <p className="intro-kicker">DEEPSEEKR / DOCUMENT RETRIEVAL</p><h1>Search your collection<span aria-hidden="true">.</span></h1>
        <p>Find documents in a local index using lexical, semantic or hybrid retrieval.</p>
      </div>}
      <div className="workspace-grid">
        <div className="work-column">
          <div className="search-workbench">
            <form role="search" className="search-form" onSubmit={submit} noValidate>
              <label htmlFor="query" className="sr-only">Search indexed documents</label>
              <Icon name="search"/>
              <input id="query" ref={queryInput} type="search" value={input} onChange={event => { setInput(event.target.value); setValidation(''); }}
                placeholder="Enter a keyword or question" maxLength={1024} autoComplete="off" required aria-keyshortcuts="Alt+/"
                aria-invalid={!!validation} aria-describedby={validation ? 'query-error' : offline ? 'search-offline' : undefined}/>
              <kbd title="Focus search with Alt and slash" aria-hidden="true">Alt /</kbd>
              <button type="submit" disabled={offline || duplicate} aria-label="Search">Search <Icon name="arrow"/></button>
            </form>
            <SearchSettings mode={mode} execution={data?.execution} limit={route.limit} onChange={limit => { focusResults.current = false; changeLimit(limit); }}>
              <div className="retrieval-context">{mode ? <><span className="mode-tag">{modes[mode].label}</span><span className="mode-description">{modes[mode].description}</span></> :
                <span className="mode-description">{offline ? 'Retrieval mode unavailable' : 'Checking retrieval mode'}</span>}</div>
            </SearchSettings>
          </div>
          {validation && <p id="query-error" className="query-error" role="alert">{validation}</p>}
          {offline && <p id="search-offline" className="offline-note"><Icon name="alert"/> Search is unavailable. <button type="button" onClick={reconnect}>Reconnect</button></p>}

        </div>
        <aside className="workspace-aside" aria-label="Collection and search details">
          <Collection connection={connection}/>
          {state.status === 'ready' && <SearchMetrics data={state.data} browserMs={state.browserMs} activeSnapshot={health?.snapshot}/>}
        </aside>
        <div className="results-column">          {hasQuery && <SearchResults route={route} state={state} heading={resultsHeading} pageChange={goToPage} retry={() => {
            focusResults.current = true;
            if (offline) reconnect();
            retry();
          }}/>}</div>
      </div>
      {!hasQuery && <section className="engine-overview" aria-labelledby="engine-title">
        <div className="engine-intro"><h2 id="engine-title">Native retrieval. Clear results.</h2><p>A native C++17 engine with CPU and CUDA retrieval paths.</p></div>
        <dl><div><dt>Three ways to retrieve</dt><dd>Lexical matching, semantic similarity and hybrid ranking.</dd></div>
        <div><dt>Persistent collections</dt><dd>Search stored documents. Inspect the indexed text behind each match.</dd></div>
        <div><dt>Execution in view</dt><dd>Inspect the reported route and request timings alongside your results.</dd></div></dl>
      </section>}
    </main><footer className="project-footer"><span>DeepSeekr <span>Native document retrieval</span></span><a href="https://github.com/sanjog1000/DeepSeekr" target="_blank" rel="noopener noreferrer">Source on GitHub ↗</a></footer>
  </div>;
}
