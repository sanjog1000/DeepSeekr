import { Fragment, useEffect, useId, useRef, useState } from 'react';
import { getJSON, type IndexedDocument, type Result } from './api';

// Presentation only. Keep short technical terms and tokenize punctuation suffixes literally.
const commonWords = new Set('a an the i me my we our you your he she it its they their how what when where why who which can could would should do does did is are was were be been being to of in on at by for from with and or but as than that this these those have has had am'.split(' '));
const tokens = /[\p{L}\p{N}\p{M}_]+(?:\+\+|#)?/gu;
export function Highlight({ text, query }: { text: string; query: string }) {
  const terms = new Set((query.match(tokens) || []).map(term => term.toLowerCase()).filter(term => !commonWords.has(term)));
  return <>{text.split(/([\p{L}\p{N}\p{M}_]+(?:\+\+|#)?)/u).map((part, i) => terms.has(part.toLowerCase()) ? <mark key={i}>{part}</mark> : <Fragment key={i}>{part}</Fragment>)}</>;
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
    <h3>Indexed document</h3><p>Text stored in the collection for this record.</p>
    {!data && !error && <p role="status">Loading indexed text…</p>}
    {error && <div role="alert"><p>{error}</p><button className="secondary-button" onClick={() => setAttempt(v => v+1)}>Retry document</button></div>}
    {data && <div className="document-text" role="region" aria-label="Indexed document text" tabIndex={0}>{data.content || 'This record has no stored text.'}</div>}
  </div>;
}

export function DocumentPreview({ result, title }: { result: Result; title: string }) {
  const [open, setOpen] = useState(false); const id = useId();
  const trigger = useRef<HTMLButtonElement>(null);
  return <><h2>{title}</h2><button ref={trigger} className="document-toggle" aria-label={(open ? 'Close indexed text for ' : 'Read indexed text for ') + title} aria-expanded={open} aria-controls={id} onClick={() => setOpen(v => !v)}>
    {open ? 'Close indexed text −' : 'Read indexed text +'}
  </button><div id={id} hidden={!open} onKeyDown={event => {
    if (event.key === 'Escape') { setOpen(false); trigger.current?.focus(); }
  }}>{open && <DocumentText id={result.id}/>}</div></>;
}
