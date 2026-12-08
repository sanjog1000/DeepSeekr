import { render, screen, waitFor, fireEvent } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, it, expect, vi } from 'vitest';
import { App } from './App';
import { sourceURL } from './api';

// API-boundary fixtures used only in unit tests. Browser E2E uses the real engine.
const result = { id: 6455, rank: 1, score: .02, title: 'RFC 6455: The WebSocket Protocol',
  url: 'https://www.rfc-editor.org/rfc/rfc6455.txt', snippet: 'The WebSocket Protocol enables two-way communication.' };
function mockAPI(options: { empty?: boolean; error?: boolean; pending?: boolean; unsafe?: boolean } = {}) {
  const fetcher = vi.fn(async (url: string) => {
    if (url === '/api/health') return { ok: true, json: async () => ({ status: 'ok', mode: 'lexical', documents: 24, snapshot: 'test' }) };
    if (options.pending) return new Promise(() => {});
    if (options.error) return { ok: false, json: async () => ({ error: { code: 'unavailable', message: 'The required service is unavailable.' } }) };
    const params = new URLSearchParams(url.split('?')[1]);
    const page = Number(params.get('page'));
    return { ok: true, json: async () => ({ query: params.get('q'), mode: 'lexical', snapshot: 'test',
      results: options.empty ? [] : [{ ...result, id: page === 2 ? 9110 : 6455,
        url: options.unsafe ? 'javascript:alert(1)' : result.url, rank: page === 2 ? 11 : 1 }],
      pagination: { page, limit: 10, total: options.empty ? 0 : 15, pages: options.empty ? 0 : 2, has_next: !options.empty && page === 1, window: 200, total_scope: 'ranking_window' },
      timing: { retrieval_ms: .4, embedding_ms: 0, request_ms: 1.2 } }) };
  });
  vi.stubGlobal('fetch', fetcher); return fetcher;
}

describe('DeepSeekr interface', () => {
  it('renders the homepage and real API collection count', async () => {
    mockAPI(); render(<App/>);
    expect(screen.getByRole('heading', { name: /Search your collection/ })).toBeInTheDocument();
    expect(await screen.findByText('24', { exact: true })).toBeInTheDocument();
    expect(screen.getByRole('searchbox')).toHaveAccessibleName('Search indexed documents');
  });
  it('submits with Enter and renders source metadata', async () => {
    const fetcher = mockAPI(); render(<App/>);
    await userEvent.type(screen.getByRole('searchbox'), 'WebSocket handshake{Enter}');
    const link = await screen.findByRole('link', { name: /RFC 6455/ });
    expect(link).toHaveAttribute('href', result.url);
    expect(link.closest('article')?.querySelector('.snippet')?.textContent).toBe(result.snippet);
    expect(window.location.pathname).toBe('/search');
    expect(fetcher.mock.calls.some(([url]) => url.includes('q=WebSocket+handshake'))).toBe(true);
  });
  it('restores a query from the URL', async () => {
    mockAPI(); window.history.replaceState({}, '', '/search?q=WebSocket&page=1'); render(<App/>);
    expect(await screen.findByRole('link', { name: /RFC 6455/ })).toBeInTheDocument();
    expect(screen.getByRole('searchbox')).toHaveValue('WebSocket');
  });
  it('shows loading while the API is pending', async () => {
    mockAPI({ pending: true }); window.history.replaceState({}, '', '/search?q=hello'); render(<App/>);
    expect(await screen.findByText('Finding relevant documents…')).toBeInTheDocument();
    expect(screen.getByRole('region', { name: 'Searching your collection' })).toHaveAttribute('aria-busy', 'true');
  });
  it('shows empty results without inventing links', async () => {
    mockAPI({ empty: true }); window.history.replaceState({}, '', '/search?q=unmatched'); render(<App/>);
    expect(await screen.findByRole('heading', { name: 'No documents found' })).toBeInTheDocument();
    expect(screen.queryByRole('link', { name: /RFC/ })).not.toBeInTheDocument();
  });
  it('shows an API error and retries', async () => {
    const fetcher = mockAPI({ error: true }); window.history.replaceState({}, '', '/search?q=hello'); render(<App/>);
    expect(await screen.findByRole('alert')).toHaveTextContent('The required service is unavailable.');
    const before = fetcher.mock.calls.length;
    await userEvent.click(screen.getByRole('button', { name: 'Try again' }));
    await waitFor(() => expect(fetcher.mock.calls.length).toBeGreaterThan(before));
  });
  it('changes pages and preserves the query', async () => {
    mockAPI(); window.history.replaceState({}, '', '/search?q=protocol'); render(<App/>);
    await screen.findByRole('link', { name: /RFC/ });
    expect(screen.getByRole('button', { name: /Previous/ })).toBeDisabled();
    await userEvent.click(screen.getByRole('button', { name: /Next/ }));
    await waitFor(() => expect(screen.getByRole('button', { name: /Next/ })).toBeDisabled());
    expect(window.location.search).toContain('page=2'); expect(screen.getByRole('searchbox')).toHaveValue('protocol');
  });
  it('handles browser navigation', async () => {
    mockAPI(); render(<App/>); window.history.pushState({}, '', '/search?q=protocol');
    fireEvent.popState(window);
    await screen.findByRole('link', { name: /RFC/ });
    expect(screen.getByRole('searchbox')).toHaveValue('protocol');
  });
  it('never turns an unsafe source URL into a clickable link', async () => {
    mockAPI({ unsafe: true }); window.history.replaceState({}, '', '/search?q=protocol'); render(<App/>);
    await screen.findByRole('heading', { name: /RFC 6455/ });
    expect(screen.queryByRole('link', { name: /RFC 6455/ })).not.toBeInTheDocument();
    expect(sourceURL('javascript:alert(1)')).toBeNull(); expect(sourceURL('https://user:secret@example.org')).toBeNull();
  });
  it('renders query markup as plain text', async () => {
    mockAPI(); window.history.replaceState({}, '', '/search?q=%3Cscript%3Eevil%3C%2Fscript%3E'); render(<App/>);
    await screen.findByRole('link', { name: /RFC/ });
    expect(document.querySelector('main script')).toBeNull();
    expect(screen.getByRole('heading', { name: /Results for/ }).textContent).toContain('<script>evil</script>');
  });
  it('shows a useful connection error', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')));
    window.history.replaceState({}, '', '/search?q=protocol'); render(<App/>);
    expect(await screen.findByRole('alert')).toHaveTextContent('Cannot connect to search right now.');
  });
});
