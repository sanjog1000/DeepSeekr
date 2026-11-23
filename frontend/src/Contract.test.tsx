import { render, screen } from '@testing-library/react';
import { describe, it, expect, vi } from 'vitest';
import { App } from './App';
import { ErrorBoundary } from './ErrorBoundary';
import { validateResponse } from './api';

const path = '/api/search?q=protocol&page=1&limit=10';
const valid = { query:'protocol', mode:'lexical', snapshot:'test', results:[],
  pagination:{page:1,limit:10,total:0,pages:0,has_next:false,window:200,total_scope:'ranking_window'},
  timing:{retrieval_ms:1,embedding_ms:0,request_ms:2} };

describe('runtime API contract', () => {
  it('accepts the published empty-response contract', () => expect(() => validateResponse(path, valid)).not.toThrow());
  it('rejects missing, wrong and inconsistent fields', () => {
    const cases: unknown[] = [{}, null, [], {...valid, results:{}}, {...valid, query:'other'},
      {...valid, pagination:{...valid.pagination,total:1,pages:0}},
      {...valid, timing:{...valid.timing,request_ms:NaN}},
      {...valid, timing:{...valid.timing,request_ms:'fast'}},
      {...valid, results:[{id:0,rank:1,score:Infinity,title:'x',url:'https://x.invalid',snippet:'x'}]}];
    for (const value of cases) expect(() => validateResponse(path,value)).toThrow(/invalid response/);
    expect(() => validateResponse('/api/health',{status:'ok',mode:'lexical',documents:'24',snapshot:'x'})).toThrow();
  });
  it('shows a recoverable error for malformed HTTP 200', async () => {
    window.history.replaceState({},'',path);
    vi.stubGlobal('fetch',vi.fn().mockResolvedValue({ok:true,json:async()=>({})}));
    render(<App/>);
    expect(await screen.findByRole('alert')).toHaveTextContent('invalid response');
    expect(screen.getByRole('button',{name:'Try again'})).toBeInTheDocument();
  });
  it('contains rendering exceptions without exposing the stack', () => {
    function Broken(): never { throw new Error('PRIVATE STACK DETAIL'); }
    const log=vi.spyOn(console,'error').mockImplementation(()=>{});
    render(<ErrorBoundary><Broken/></ErrorBoundary>);
    expect(screen.getByRole('alert')).toHaveTextContent('Search is temporarily unavailable');
    expect(screen.queryByText('PRIVATE STACK DETAIL')).not.toBeInTheDocument();
    log.mockRestore();
  });
});
