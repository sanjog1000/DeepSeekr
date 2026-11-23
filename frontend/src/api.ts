export type Mode = 'lexical' | 'semantic' | 'hybrid';
export type Result = { id: number; rank: number; title: string; url: string; snippet: string; score: number };
export type IndexedDocument = { id: number; title: string; url: string; content: string };
export type SearchResponse = {
  query: string; mode: Mode; snapshot: string; results: Result[];
  pagination: { page: number; limit: number; total: number; pages: number; has_next: boolean; window: number; total_scope: string };
  timing: { retrieval_ms: number; embedding_ms: number; request_ms: number };
};
export type Health = { status: string; mode: Mode; documents: number; snapshot: string };

export function queryError(query: string): string {
  if (!query.trim()) return 'Enter a word or question to search your collection.';
  if (/[\u0000-\u001f\u007f]/.test(query)) return 'Remove control characters from your search.';
  if (new TextEncoder().encode(query).length > 1024) return 'Shorten your search to 1,024 UTF-8 bytes or fewer.';
  return '';
}

const invalid = () => new Error('The search service returned an invalid response. Please try again.');
const record = (value: unknown): value is Record<string, unknown> => !!value && typeof value === 'object' && !Array.isArray(value);
const text = (value: unknown, max = 8192): value is string => typeof value === 'string' && value.length > 0 && value.length <= max;
const count = (value: unknown, max: number): value is number => Number.isInteger(value) && (value as number) >= 0 && (value as number) <= max;
const duration = (value: unknown) => typeof value === 'number' && Number.isFinite(value) && value >= 0;

export function validateResponse(path: string, value: unknown): void {
  if (!record(value)) throw invalid();
  const url = new URL(path, window.location.origin);
  if (/^\/api\/documents\/[0-9]{1,10}$/.test(url.pathname)) {
    const doc = value.document;
    if (!record(doc) || doc.id !== Number(url.pathname.split('/').pop()) || !count(doc.id, 2**32-1) ||
        !text(doc.title, 1024) || !text(doc.url) || typeof doc.content !== 'string' ||
        new TextEncoder().encode(doc.content).length > 8*1024*1024) throw invalid();
    return;
  }
  if (url.pathname === '/api/health') {
    if (value.status !== 'ok' || !['lexical', 'semantic', 'hybrid'].includes(String(value.mode)) ||
        !count(value.documents, 1000000) || !text(value.snapshot, 128)) throw invalid();
    return;
  }
  if (url.pathname !== '/api/search' || !text(value.query, 1024) ||
      value.query !== (url.searchParams.get('q') || '').trim() ||
      !['lexical', 'semantic', 'hybrid'].includes(String(value.mode)) || !text(value.snapshot, 128) ||
      !Array.isArray(value.results) || !record(value.pagination) || !record(value.timing)) throw invalid();
  const p = value.pagination;
  if (!count(p.page, 200) || p.page < 1 || !count(p.limit, 20) || p.limit < 1 ||
      p.page !== Number(url.searchParams.get('page') || 1) || p.limit !== Number(url.searchParams.get('limit') || 10) ||
      p.window !== 200 || p.total_scope !== 'ranking_window' || !count(p.total, 200) ||
      p.pages !== Math.ceil(p.total / p.limit) || p.has_next !== (p.page * p.limit < p.total) ||
      (p.page - 1) * p.limit >= 200 || value.results.length > Math.min(p.limit, Math.max(0, p.total - (p.page-1)*p.limit)) ||
      !['retrieval_ms', 'embedding_ms', 'request_ms'].every(key => duration((value.timing as Record<string, unknown>)[key]))) throw invalid();
  const ids = new Set<number>();
  value.results.forEach((hit: unknown, index: number) => {
    if (!record(hit) || !count(hit.id, 2**32-1) || hit.id < 1 || ids.has(hit.id) ||
        hit.rank !== ((p.page as number)-1)*(p.limit as number)+index+1 ||
        !text(hit.title, 1024) || !text(hit.url) || typeof hit.snippet !== 'string' || hit.snippet.length > 4096 ||
        typeof hit.score !== 'number' || !Number.isFinite(hit.score)) throw invalid();
    ids.add(hit.id);
  });
}

export async function getJSON<T>(path: string, signal: AbortSignal): Promise<T> {
  let response: Response;
  try { response = await fetch(path, { signal, headers: { Accept: 'application/json' } }); }
  catch (error) {
    if (signal.aborted) throw error;
    throw new Error('Cannot connect to search right now. Please try again.');
  }
  let data: unknown;
  try { data = await response.json(); }
  catch { throw invalid(); }
  if (!record(data)) throw invalid();
  if (!response.ok) {
    // Only known public messages/codes. Never expose arbitrary server details.
    const messages: Record<string, string> = {
      invalid_query: 'Use at least one searchable word, with no control characters and at most 1,024 UTF-8 bytes.',
      no_searchable_terms: 'Enter at least one searchable word.',
      invalid_pagination: 'That page is outside the available results. Start a new search.',
      unavailable: 'The required service is unavailable. Please try again.',
      embedding_unavailable: 'Meaning-based search is unavailable. Please retry; the mode has not changed.',
      request_timeout: 'Search took too long. Please try again.',
      timeout: 'Search took too long. Please try again.',
      busy: 'Search is busy right now. Please try again shortly.',
      rate_limited: 'Too many requests. Please wait a minute before trying again.',
      document_not_found: 'This indexed document is no longer available.',
    };
    const code = record(data.error) && typeof data.error.code === 'string' ? data.error.code : '';
    const message = messages[code] || (response.status === 429 ? messages.rate_limited : response.status === 504 ? messages.request_timeout : 'Search is unavailable. Please try again.');
    throw new Error(message);
  }
  validateResponse(path, data);
  return data as T;
}

export function sourceURL(value: string): URL | null {
  try {
    const url = new URL(value);
    return value.length <= 8192 && !/[\u0000-\u0020\u007f\\]/.test(value) && ['http:', 'https:'].includes(url.protocol) && !url.username && !url.password ? url : null;
  } catch { return null; }
}
