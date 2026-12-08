
import { useId, useRef, useState, type ReactNode } from 'react';

export function Disclosure({ label, children, className = '' }: { label: ReactNode; children: ReactNode; className?: string }) {
  const id = useId();
  const [open, setOpen] = useState(false);
  const trigger = useRef<HTMLButtonElement>(null);
  return <div className={'disclosure ' + className} onKeyDown={event => {
    if (event.key === 'Escape' && open) {
      event.stopPropagation();
      setOpen(false);
      trigger.current?.focus();
    }
  }}>
    <button type="button" className="disclosure-toggle" ref={trigger} aria-expanded={open} aria-controls={id} onClick={() => setOpen(!open)}>
      {label}<span aria-hidden="true">{open ? '−' : '+'}</span>
    </button>
    <div id={id} hidden={!open} className="disclosure-content">{children}</div>
  </div>;
}

export function CopyValue({ value, label }: { value: string; label: string }) {
  const [feedback, setFeedback] = useState('');
  const field = useRef<HTMLInputElement>(null);
  async function copy() {
    try {
      if (!navigator.clipboard?.writeText) throw new Error('Clipboard unavailable');
      await navigator.clipboard.writeText(value);
      setFeedback('Copied ' + label.toLowerCase() + '.');
    } catch {
      setFeedback('Copy unavailable. Select the value and copy it manually.');
      field.current?.focus();
      field.current?.select();
    }
  }
  return <div className="copy-value">
    <label><span>{label}</span><input ref={field} readOnly value={value}/></label>
    <button type="button" className="secondary-button" onClick={copy} aria-label={'Copy ' + label.toLowerCase()}>Copy</button>
    <span className="copy-status" role="status">{feedback}</span>
  </div>;
}

export function formatScore(value: unknown): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return 'Unavailable';
  const magnitude = Math.abs(value);
  if (magnitude >= 1e7 || magnitude > 0 && magnitude < 1e-4) {
    return value.toExponential(5).replace(/\.?0+e/, 'e');
  }
  return Number(value.toPrecision(6)).toString();
}

export function Score({ value }: { value: number }) {
  return <Disclosure className="score-details" label={<span>Retrieval score <strong>{formatScore(value)}</strong></span>}>
    <CopyValue value={String(value)} label="Full retrieval score"/>
    <p>Scores use the service’s ranking scale. Compare them within this result set.</p>
  </Disclosure>;
}

export function indexLabel(value: string) {
  const labels: Record<string, string> = { ivf_pq: 'IVF-PQ', hnsw: 'HNSW', flat: 'Flat', flat_pq: 'FlatPQ', ivf: 'IVF-Flat' };
  return Object.hasOwn(labels, value) ? labels[value] : value;
}