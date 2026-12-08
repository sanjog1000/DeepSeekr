
import { useCallback, useEffect, useState } from 'react';
import { getJSON, queryError, ServiceError, searchParams, type Health, type SearchResponse } from './api';

export const defaultLimit = 10;
const limitKey = 'deepseekr.page-size';
const themeKey = 'deepseekr.theme';
type Theme = 'light' | 'dark';

function readPreference(key: string) {
  try { return window.localStorage.getItem(key); }
  catch { return null; }
}

function savePreference(key: string, value: string) {
  try { window.localStorage.setItem(key, value); }
  catch { /* Storage may be disabled. The current session still works. */ }
}

export function useTheme() {
  const [preference, setPreference] = useState(() => {
    const value = readPreference(themeKey);
    return value === 'light' || value === 'dark' ? value : null;
  });
  const [system, setSystem] = useState<Theme>(() => window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
  const theme = preference ?? system;

  useEffect(() => {
    const media = window.matchMedia?.('(prefers-color-scheme: dark)');
    const update = () => setSystem(media?.matches ? 'dark' : 'light');
    media?.addEventListener('change', update);
    return () => media?.removeEventListener('change', update);
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.querySelector('meta[name="theme-color"]')?.setAttribute('content', theme === 'dark' ? '#0d141b' : '#f4f7fa');
  }, [theme]);

  function toggleTheme() {
    const next = theme === 'dark' ? 'light' : 'dark';
    setPreference(next);
    savePreference(themeKey, next);
  }

  return { theme, toggleTheme };
}

export type Connection =
  | { status: 'checking' | 'unavailable' | 'error' }
  | { status: 'connected'; health: Health };

export function useConnection() {
  const [connection, setConnection] = useState<Connection>({ status: 'checking' });
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let current: AbortController | undefined;
    let deadline: number | undefined;

    function check() {
      current?.abort();
      window.clearTimeout(deadline);
      const controller = new AbortController();
      current = controller;
      const timer = window.setTimeout(() => {
        controller.abort();
        if (current === controller) setConnection({ status: 'unavailable' });
      }, 10000);
      deadline = timer;
      getJSON<Health>('/api/health', controller.signal)
        .then(health => {
          if (current === controller && !controller.signal.aborted) setConnection({ status: 'connected', health });
        })
        .catch(error => {
          if (current !== controller) return;
          const offline = controller.signal.aborted || error instanceof ServiceError && error.kind === 'unavailable';
          setConnection({ status: offline ? 'unavailable' : 'error' });
        })
        .finally(() => window.clearTimeout(timer));
    }

    check();
    const poll = window.setInterval(check, 30000);
    return () => {
      const previous = current;
      current = undefined;
      previous?.abort();
      window.clearTimeout(deadline);
      window.clearInterval(poll);
    };
  }, [attempt]);

  const reconnect = useCallback(() => {
    setConnection({ status: 'checking' });
    setAttempt(value => value + 1);
  }, []);

  return { connection, reconnect };
}

export type SearchRoute = { query: string; page: number; limit: number };

function validLimit(value: string | null) {
  const limit = Number(value);
  return value && /^[0-9]{1,2}$/.test(value) && limit >= 1 && limit <= 20 ? limit : defaultLimit;
}

function locationState(): SearchRoute {
  const params = new URLSearchParams(window.location.search);
  const query = params.get('q') || '';
  const limit = validLimit(query ? params.get('limit') : readPreference(limitKey));
  const page = Number(params.get('page') || 1);
  return { query, limit, page: Number.isInteger(page) && page > 0 && (page - 1) * limit < 200 ? page : 1 };
}

export type SearchState =
  | { status: 'idle' | 'loading' }
  | { status: 'error'; message: string }
  | { status: 'ready'; data: SearchResponse; browserMs: number };

export function useSearch() {
  const [route, setRoute] = useState(locationState);
  const [outcome, setOutcome] = useState<{ route: SearchRoute; state: SearchState }>();
  const state: SearchState = !route.query ? { status: 'idle' }
    : outcome?.route === route ? outcome.state : { status: 'loading' };

  useEffect(() => {
    function onPopState() { setRoute(locationState()); }
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  useEffect(() => {
    document.title = route.query ? route.query + ' — DeepSeekr' : 'DeepSeekr — Search your collection';
    if (!route.query) return;
    const validation = queryError(route.query);
    if (validation) {
      setOutcome({ route, state: { status: 'error', message: validation } });
      return;
    }

    const controller = new AbortController();
    let active = true;
    let expired = false;
    const timer = window.setTimeout(() => {
      expired = true;
      controller.abort();
      if (active) setOutcome({ route, state: { status: 'error', message: 'Search took too long. Please try again.' } });
    }, 12000);
    const start = performance.now();
    getJSON<SearchResponse>('/api/search?' + searchParams(route), controller.signal)
      .then(data => {
        if (active && !controller.signal.aborted) {
          setOutcome({ route, state: { status: 'ready', data, browserMs: performance.now() - start } });
        }
      })
      .catch(error => {
        if (active && !expired && !controller.signal.aborted) {
          setOutcome({ route, state: { status: 'error', message: error instanceof Error ? error.message : 'Search is unavailable. Please try again.' } });
        }
      })
      .finally(() => window.clearTimeout(timer));
    return () => {
      active = false;
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [route]);

  function navigate(next: SearchRoute) {
    const url = next.query ? '/search?' + searchParams(next, next.limit !== defaultLimit) : '/';
    if (window.location.pathname + window.location.search !== url) window.history.pushState({}, '', url);
    setRoute(next);
  }

  function changeLimit(limit: number) {
    if (limit === route.limit) return;
    savePreference(limitKey, String(limit));
    navigate({ ...route, limit, page: 1 });
  }

  return { route, state, navigate, changeLimit, retry: () => setRoute({ ...route }) };
}
