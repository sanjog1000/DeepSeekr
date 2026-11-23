import { Fragment, useEffect, useId, useState } from 'react';
import { getJSON, type IndexedDocument, type Result } from './api';

export function SearchIcon() {
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true"><circle cx="10.8" cy="10.8" r="6.8"/><path d="m16 16 4.5 4.5"/></svg>;
}

// Literal complete Unicode tokens only. Never parse document/query text as HTML.
export function Highlight({ text, query }: { text: string; query: string }) {
  const terms = new Set((query.match(/[\p{L}\p{N}\p{M}_]+/gu) || []).map(term => term.toLowerCase()));
  return <>{text.split(/([\p{L}\p{N}\p{M}_]+)/u).map((part, i) => terms.has(part.toLowerCase()) ? <mark key={i}>{part}</mark> : <Fragment key={i}>{part}</Fragment>)}</>;
}

function DocumentText({ id }: { id: number }) {
  const [data, setData] = useState<IndexedDocument | null>(null);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const abort = new AbortController(); let active = true; let timedOut = false;
    setData(null); setError('');
    const timer = window.setTimeout(() => { timedOut = true; abort.abort(); }, 12000);
    getJSON<{ document: IndexedDocument }>(`/api/documents/${id}`, abort.signal)
      .then(value => { if (active && !abort.signal.aborted) setData(value.document); })
      .catch(reason => { if (active && (!abort.signal.aborted || timedOut)) setError(timedOut ? 'The document took too long to load. Please retry.' : reason.message); })
      .finally(() => clearTimeout(timer));
    return () => { active = false; abort.abort(); clearTimeout(timer); };
  }, [id, attempt]);
  return <div className="document-preview">
    <h3>Indexed document</h3><p>This is the text stored in the collection. The publication link has not been verified.</p>
    {!data && !error && <p role="status">Loading indexed text…</p>}
    {error && <div role="alert"><p>{error}</p><button className="secondary-button" onClick={() => setAttempt(v => v+1)}>Retry document</button></div>}
    {data && <div className="document-text" role="region" aria-label="Indexed document text" tabIndex={0}>{data.content || 'This record has no stored text.'}</div>}
  </div>;
}

export function DocumentPreview({ result }: { result: Result }) {
  const [open, setOpen] = useState(false); const id = useId();
  return <><h2><button className="document-toggle" aria-expanded={open} aria-controls={id} onClick={() => setOpen(v => !v)}>
    {result.title}{' '}<span className="document-hint">{open ? 'Close indexed text −' : 'Read indexed text +'}</span>
  </button></h2><div id={id} hidden={!open}>{open && <DocumentText id={result.id}/>}</div></>;
}
