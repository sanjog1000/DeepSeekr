
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { expect, it, vi } from 'vitest';
import { App } from './App';

const health = { status: 'ok', mode: 'hybrid', documents: 24, snapshot: 'test' };
const execution = {
  requested: 'gpu_preferred', outcome: 'cpu_fallback', index: 'ivf_pq', availability: 'not_compiled',
  reason: 'gpu_unavailable', attempted_kernels: 0, completed_kernels: 0, empty: false,
};

function fixture() {
  const fetcher = vi.fn(async (path: string) => {
    const params = new URL(path, 'http://localhost').searchParams;
    const page = Number(params.get('page'));
    const limit = Number(params.get('limit'));
    const total = 14;
    return { ok: true, json: async () => path === '/api/health' ? health : {
      query: params.get('q'), mode: 'hybrid', snapshot: 'test',
      results: [{ id: 1000001, rank: (page - 1) * limit + 1, score: 0.0123456789 }],
      pagination: { page, limit, total, pages: Math.ceil(total / limit), has_next: page * limit < total, window: 200, total_scope: 'ranking_window' },
      timing: { retrieval_ms: .7, embedding_ms: 1.1, request_ms: 3 }, execution,
    } };
  });
  vi.stubGlobal('fetch', fetcher);
  return fetcher;
}

it('submits the selected page size, returns to page one, and closes settings with Escape', async () => {
  const fetcher = fixture();
  const user = userEvent.setup();
  window.history.replaceState({}, '', '/search?q=protocol&page=2');
  render(<App/>);
  await screen.findByRole('heading', { name: 'Untitled document' });
  const settings = screen.getByText('Search settings');
  await user.click(settings);
  const limit = screen.getByRole('combobox', { name: 'Results per page' });
  await user.selectOptions(limit, '5');
  await waitFor(() => expect(fetcher).toHaveBeenCalledWith('/api/search?q=protocol&page=1&limit=5', expect.anything()));
  expect(window.location.search).toBe('?q=protocol&page=1&limit=5');
  expect(limit).toHaveFocus();
  await user.keyboard('{Escape}');
  expect(settings).toHaveFocus();
  expect(limit).not.toBeVisible();
  expect(window.localStorage.getItem('deepseekr.page-size')).toBe('5');
});

it('applies and restores the chosen dark theme', async () => {
  fixture();
  const user = userEvent.setup();
  const first = render(<App/>);
  await screen.findByText('Connected');
  await user.click(screen.getByRole('button', { name: 'Dark theme' }));
  expect(document.documentElement).toHaveAttribute('data-theme', 'dark');
  first.unmount();
  render(<App/>);
  await screen.findByText('Connected');
  expect(screen.getByRole('button', { name: 'Dark theme' })).toHaveAttribute('aria-pressed', 'true');
});

it('handles sparse results and distinguishes requested CUDA policy from a confirmed CPU fallback', async () => {
  fixture();
  window.history.replaceState({}, '', '/search?q=protocol');
  render(<App/>);
  expect(await screen.findByRole('heading', { name: 'Untitled document' })).toBeVisible();
  expect(screen.getByText('No excerpt is available for this document.')).toBeVisible();
  await userEvent.click(screen.getByRole('button', { name: /Retrieval score/ }));
  expect(screen.getByLabelText('Full retrieval score')).toHaveValue('0.0123456789');
  await userEvent.click(screen.getByRole('button', { name: /Search details/ }));
  expect(screen.getByText('Prefer CUDA', { selector: '.metrics dd' })).toBeVisible();
  expect(screen.getByText('CPU fallback', { selector: '.metrics dd' })).toBeVisible();
  expect(screen.getByText('CUDA support absent', { selector: '.metrics dd' })).toBeVisible();
  expect(screen.getByText('CUDA backend unavailable', { selector: '.metrics dd' })).toBeVisible();
});

it('reconnects after a failed health request and re-enables search', async () => {
  const fetcher = fixture();
  fetcher.mockRejectedValueOnce(new TypeError('Network failure'));
  render(<App/>);
  expect(await screen.findByText('Unavailable', { selector: '.header-note' })).toBeVisible();
  expect(screen.getByRole('button', { name: /^Search$/ })).toBeDisabled();
  await userEvent.click(screen.getByRole('button', { name: 'Reconnect' }));
  expect(await screen.findByText('Connected')).toBeVisible();
  expect(screen.getByRole('button', { name: /^Search$/ })).toBeEnabled();
});
