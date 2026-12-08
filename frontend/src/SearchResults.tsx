
import type { RefObject } from 'react';
import { sourceURL, type Result } from './api';
import { DocumentPreview, Highlight } from './SearchContent';
import { type SearchRoute, type SearchState } from './useWorkspace';
import { Score } from './DisplayDetails';
import { Icon, StateCard } from './WorkspaceUI';

function SearchResult({ result, query }: { result: Result; query: string }) {
  const source = sourceURL(result.url);
  const title = result.title?.trim() || 'Untitled document';
  const collectionName = source?.hostname === 'scifact.apps.allenai.org' ? 'SciFact'
    : source?.hostname === 'huggingface.co' && source.pathname === '/datasets/BeIR/quora' &&
      source.hash === '#corpus-' + result.id ? 'BEIR Quora' : '';

  return <li data-document-id={result.id}>
    <article className="result-row">
      <span className="result-rank"><span className="sr-only">Rank </span>{String(result.rank).padStart(2, '0')}</span>
      <div className="result-body">
        <div className="source-line"><Icon name="document"/><span>{collectionName ? collectionName + ' · Indexed document' : source?.hostname || 'Indexed document'}</span></div>
        {collectionName ? <DocumentPreview result={result} title={title}/> :
          <h2>{source ? <a href={source.href} rel="noopener noreferrer"><span>{title}</span><Icon name="external"/></a> : title}</h2>}
        <p className={result.snippet?.trim() === title.trim() ? "snippet sr-only" : "snippet"}>{result.snippet?.trim() ? <Highlight text={result.snippet} query={query}/> : 'No excerpt is available for this document.'}</p>
        <dl className="result-metadata">
          <div><dt>Document ID</dt><dd>{result.id}</dd></div>
          <div className="score-slot"><dt className="sr-only">Score details</dt><dd><Score value={result.score}/></dd></div>
          {!!source && !collectionName && <div className="source-path"><dt className="sr-only">Source path</dt><dd>{source.pathname}</dd></div>}
        </dl>
      </div>
    </article>
  </li>;
}

export function SearchResults({ route, state, heading, pageChange, retry }: {
  route: SearchRoute;
  state: SearchState;
  heading: RefObject<HTMLHeadingElement | null>;
  pageChange: (page: number) => void;
  retry: () => void;
}) {
  const loading = state.status === 'loading';
  const data = state.status === 'ready' ? state.data : null;
  const first = data?.results[0]?.rank;
  const last = data?.results.at(-1)?.rank;
  const range = !data || first === undefined ? '0 results' :
    (first === last ? String(first) : first + '–' + last) + ' of ' + data.pagination.total + ' in the ranking window';

  return <>
    <p className="result-status sr-only" role="status">{loading ? 'Finding relevant documents…' : data ? range : ''}</p>
    <section className="results" aria-labelledby="results-heading" aria-busy={loading}>
      <div className="results-heading-row">
        <h1 id="results-heading" tabIndex={-1} ref={heading}>{loading ? 'Searching your collection' : 'Results for “' + route.query + '”'}</h1>
        {data && <span className="result-range">{range}</span>}
      </div>
      {loading && <div className="skeletons" aria-hidden="true">
        {[1, 2, 3].map(key => <div className="skeleton" key={key}><i/><i/><i/></div>)}
      </div>}
      {state.status === 'error' && <StateCard kind="error" title="Search could not finish">
        <p>{state.message}</p><button type="button" className="secondary-button" onClick={retry}>Try again</button>
      </StateCard>}
      {data && !data.results.length && <StateCard kind="empty" title="No documents found">
        <p>Try fewer words, a broader term, or a phrase you expect in this collection.</p>
        {route.page > 1 && <button type="button" className="secondary-button" onClick={() => pageChange(1)}>Back to first page</button>}
      </StateCard>}
      {data && data.results.length > 0 && <>
        <ol className="result-list" start={first} role="list">
          {data.results.map(result => <SearchResult key={data.snapshot + '-' + result.id} result={result} query={route.query}/>)}
        </ol>
        <nav className="pagination" aria-label="Search result pages">
          <button type="button" className="secondary-button" disabled={route.page === 1} onClick={() => pageChange(route.page - 1)}>← Previous</button>
          <span>Page {route.page} of {data.pagination.pages}</span>
          <button type="button" className="secondary-button" disabled={!data.pagination.has_next} onClick={() => pageChange(route.page + 1)}>Next →</button>
        </nav>
      </>}
    </section>
  </>;
}
