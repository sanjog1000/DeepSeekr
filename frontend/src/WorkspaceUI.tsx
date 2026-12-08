
import { useId, useRef, useState, type ReactNode } from 'react';
import type { Execution, Mode, SearchResponse } from './api';
import { CopyValue, Disclosure, indexLabel } from './DisplayDetails';
import type { Connection } from './useWorkspace';

const paths = {
  search: <><circle cx="10.8" cy="10.8" r="6.3"/><path d="m15.5 15.5 4.2 4.2"/></>,
  arrow: <path d="M4.5 12h14m-5-5 5 5-5 5"/>,
  external: <path d="M7 17 17 7M8 7h9v9"/>,
  sun: <><circle cx="12" cy="12" r="3.8"/><path d="M12 2.5v2m0 15v2m9-9h-2m-14 0H3m15.4-6.4-1.4 1.4M7 17l-1.4 1.4m12.8 0L17 17M7 7 5.6 5.6"/></>,
  moon: <path d="M19.8 14.6A8 8 0 0 1 9.4 4.2a8 8 0 1 0 10.4 10.4Z"/>,
  settings: <><path d="M4 7h16M4 17h16"/><circle cx="9" cy="7" r="2.2" className="icon-knob"/><circle cx="15" cy="17" r="2.2" className="icon-knob"/></>,
  layers: <path d="m12 3.5 8.5 4.2-8.5 4.2-8.5-4.2 8.5-4.2ZM3.5 12l8.5 4.2 8.5-4.2M3.5 16.3l8.5 4.2 8.5-4.2"/>,
  document: <><path d="M7 3.5h7l4 4V20H7a1 1 0 0 1-1-1V4.5a1 1 0 0 1 1-1Z"/><path d="M14 3.5V8h4M9 12h6m-6 4h6"/></>,
  activity: <path d="M3.5 12h4l2.5-6 4 12 2.5-6h4"/>,
  alert: <><circle cx="12" cy="12" r="8.5"/><path d="M12 7.5v5m0 3.5h.01"/></>,
  chevron: <path d="m8 10 4 4 4-4"/>,
};

export function Icon({ name }: { name: keyof typeof paths }) {
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[name]}</svg>;
}

export const modes: Record<Mode, { label: string; description: string }> = {
  lexical: { label: 'Lexical', description: 'Matches query terms in indexed documents.' },
  semantic: { label: 'Semantic', description: 'Uses vector similarity to find related documents.' },
  hybrid: { label: 'Hybrid', description: 'Combines lexical and semantic rankings.' },
};

const statusLabels: Record<Connection['status'], string> = {
  checking: 'Connecting',
  connected: 'Connected',
  unavailable: 'Unavailable',
  error: 'Service error',
};

export function ConnectionStatus({ connection }: { connection: Connection }) {
  return <span className={'header-note status-' + connection.status} role="status">
    <span className="status-dot" aria-hidden="true"/>{statusLabels[connection.status]}
  </span>;
}

export function SearchSettings({ limit, onChange, children, mode, execution }: { limit: number; onChange: (value: number) => void; children: ReactNode; mode?: Mode; execution?: Execution }) {
  const [open, setOpen] = useState(false);
  const control = useRef<HTMLButtonElement>(null);
  const id = useId();
  return <div className="search-settings" onKeyDown={event => {
    if (event.key === 'Escape' && open) {
      event.preventDefault();
      setOpen(false);
      control.current?.focus();
    }
  }}>
    <div className="search-tools">{children}
      <button className="settings-toggle" type="button" ref={control} aria-expanded={open} aria-controls={id} onClick={() => setOpen(value => !value)}>
        <Icon name="settings"/> Search settings <Icon name="chevron"/>
      </button>
    </div>
    <div className="settings-content" id={id} hidden={!open}>
      <h2 className="settings-heading">Search preferences</h2><div className="limit-field">
        <label htmlFor="result-limit">Results per page</label>
        <select id="result-limit" value={limit} onChange={event => onChange(Number(event.target.value))}>
          {Array.from({ length: 20 }, (_, index) => index + 1).map(value => <option key={value}>{value}</option>)}
        </select>
      </div>
      <h2 className="settings-heading engine-heading">Active engine configuration <span>Server controlled</span></h2><dl className="collection-data"><div><dt>Retrieval mode</dt><dd>{mode ? modes[mode].label : 'Unavailable'}</dd></div>{execution && <><div><dt>Semantic index</dt><dd>{indexLabel(execution.index)}</dd></div><div><dt>Requested policy</dt><dd>{policies[execution.requested]}</dd></div></>}</dl><p className="settings-note">The connected server sets retrieval mode, semantic index, profile and execution policy.</p>
      <Disclosure label="About retrieval modes"><dl className="mode-guide">
        {Object.values(modes).map(mode => <div key={mode.label}><dt>{mode.label}</dt><dd>{mode.description}</dd></div>)}
      </dl></Disclosure>
    </div>
  </div>;
}
export function Collection({ connection }: { connection: Connection }) {
  const health = connection.status === 'connected' ? connection.health : null;
  return <section className="side-panel collection-panel" aria-label="Active collection">
    {health ? <>
      <div className="collection-count"><strong>{health.documents.toLocaleString()}</strong><span>indexed documents</span></div>
      <p className="collection-mode">{modes[health.mode].label} retrieval</p>
      <Disclosure label="Collection details">
        <CopyValue value={health.snapshot} label="Snapshot ID"/>
        <p>This identifier records the collection generation reported by the gateway.</p>
      </Disclosure>
    </> : <div className="collection-message"><h2>Active collection</h2><p>{connection.status === 'checking' ? 'Checking the local search service…' : 'Collection information is unavailable. Reconnect to the local search service.'}</p></div>}
  </section>;
}

const policies = { cpu_only: 'CPU only', gpu_preferred: 'Prefer CUDA', gpu_required: 'Require CUDA' };
const outcomes = { not_applicable: 'No vector execution', cpu: 'CPU', gpu: 'CUDA', cpu_fallback: 'CPU fallback', failed: 'Failed', invalid: 'Invalid query' };
const availability = { unchecked: 'Unchecked', not_compiled: 'CUDA support absent', runtime_unavailable: 'Runtime unavailable', no_device: 'No CUDA device', unsupported_device: 'Unsupported device', available: 'Available' };
const reasons: Record<string, string> = {
  gpu_unsupported_index: 'Index has no eligible CUDA route',
  gpu_unavailable: 'CUDA backend unavailable',
  gpu_operation_failed: 'CUDA operation failed',
  gpu_no_work: 'No eligible CUDA work',
  invalid_semantic_query: 'Invalid query embedding',
};

function ExecutionDetails({ execution }: { execution: Execution }) {
  return <>
    <div><dt>Requested policy</dt><dd>{policies[execution.requested]}</dd></div>
    <div><dt>Vector execution</dt><dd>{outcomes[execution.outcome]}</dd></div>
    <div><dt>CUDA availability</dt><dd>{availability[execution.availability]}</dd></div>
    {execution.index !== 'none' && <div><dt>Semantic index</dt><dd><code>{indexLabel(execution.index)}</code></dd></div>}
    {Object.hasOwn(reasons, execution.reason) && <div><dt>Reason</dt><dd>{reasons[execution.reason]}</dd></div>}
  </>;
}

export function SearchMetrics({ data, browserMs, activeSnapshot }: { data: SearchResponse; browserMs: number; activeSnapshot?: string }) {
  return <section className="side-panel metrics" aria-label="Search details">
    <Disclosure label={<span>Search details <small>{data.execution ? outcomes[data.execution.outcome] + ' · ' : ''}{data.timing.request_ms.toFixed(1)} ms gateway</small></span>}>
    <h3>Retrieval</h3><dl className="collection-data"><div><dt>Mode</dt><dd>{modes[data.mode].label}</dd></div>
      {data.snapshot !== activeSnapshot && <div><dt>Response snapshot</dt><dd><code>{data.snapshot}</code></dd></div>}
      <div><dt>Returned on page</dt><dd>{data.results.length}</dd></div>
      <div><dt>Ranking window</dt><dd>{data.pagination.total} / {data.pagination.window}</dd></div>
    </dl><h3>Timing</h3><dl className="collection-data">
      <div><dt>Gateway request</dt><dd>{data.timing.request_ms.toFixed(2)} ms</dd></div>
      <div><dt>Native retrieval</dt><dd>{data.timing.retrieval_ms.toFixed(2)} ms</dd></div>
      {data.mode !== 'lexical' && <div><dt>Query embedding</dt><dd>{data.timing.embedding_ms.toFixed(2)} ms</dd></div>}
      <div><dt>Browser request</dt><dd>{browserMs.toFixed(1)} ms</dd></div>
    </dl>{data.execution && <><h3>Execution</h3><dl className="collection-data"><ExecutionDetails execution={data.execution}/></dl></>}
    <p className="panel-note">Browser timing includes the network and response parsing. Timings have different measurement boundaries.</p></Disclosure>
  </section>;
}

export function StateCard({ kind, title, children }: { kind: 'empty' | 'error'; title: string; children: ReactNode }) {
  return <div className={'state-card state-' + kind} role={kind === 'error' ? 'alert' : undefined}>
    <span className="state-icon"><Icon name={kind === 'error' ? 'alert' : 'search'}/></span>
    <div><h2>{title}</h2>{children}</div>
  </div>;
}
