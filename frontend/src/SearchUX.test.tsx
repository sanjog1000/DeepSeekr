import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, it, expect, vi } from 'vitest';
import { App } from './App';
import { Highlight } from './SearchContent';
import { getJSON, queryError, validateResponse } from './api';

const hit = { id: 1, rank: 1, title: 'Indexed scientific document', url: 'https://scifact.apps.allenai.org/abstracts/1', snippet: 'Cancer cells and cellular structures.', score: .03 };
const payload = (query: string, mode = 'hybrid') => ({query, mode, snapshot:'immutable',results:[hit],pagination:{page:1,limit:10,total:1,pages:1,has_next:false,window:200,total_scope:'ranking_window'},timing:{retrieval_ms:1,embedding_ms:2,request_ms:3}});
const health = {status:'ok',mode:'hybrid',documents:5183,snapshot:'immutable'};
function api() {
  const fetcher = vi.fn(async (url: string) => ({ok:true,json:async()=>url==='/api/health'?health:url.startsWith('/api/documents/')?{document:{id:1,title:hit.title,url:hit.url,content:'Literal <script> text\nOriginal document.'}}:payload(new URL(url,'http://localhost').searchParams.get('q') || '')}));
  vi.stubGlobal('fetch',fetcher); return fetcher;
}
describe('search UX contracts',()=>{
  it('validates UTF-8 bytes, control characters and whitespace without rejecting Unicode',()=>{
    expect(queryError('  ')).toMatch(/Enter a word/);expect(queryError('漢'.repeat(342))).toMatch(/UTF-8/);
    expect(queryError('a\u0000b')).toMatch(/control/);expect(queryError('漢'.repeat(341))).toBe('');expect(queryError('café cafe\u0301 😀')).toBe('');
  });
  it('preserves literal snippet text and highlights only complete Unicode tokens',()=>{
    const text='Cancer cells cellular café cafe\u0301 😀 <script>test</script>';
    const {container}=render(<Highlight text={text} query={'cells café cafe\u0301'}/>);
    expect(container.textContent).toBe(text);expect([...container.querySelectorAll('mark')].map(e=>e.textContent)).toEqual(['cells','café','cafe\u0301']);expect(container.querySelector('script')).toBeNull();
  });
  it('does not send whitespace or oversized Unicode queries',async()=>{
    const fetcher=api();render(<App/>);const input=screen.getByRole('searchbox');
    fireEvent.change(input,{target:{value:' '}});fireEvent.submit(screen.getByRole('search'));expect(await screen.findByRole('alert')).toHaveTextContent('Enter a word');
    fireEvent.change(input,{target:{value:'漢'.repeat(400)}});fireEvent.submit(screen.getByRole('search'));expect(await screen.findByRole('alert')).toHaveTextContent('UTF-8');
    expect(fetcher.mock.calls.every(([url])=>url==='/api/health')).toBe(true);
  });
  it('shows the verified mode and explains the server capability without fake controls',async()=>{
    api();render(<App/>);expect(await screen.findByText('Hybrid',{selector:'.mode-tag'})).toBeInTheDocument();
    await userEvent.click(screen.getByText('Search settings'));expect(screen.getByText(/The connected server sets retrieval mode/)).toBeVisible();expect(screen.queryByRole('radio')).toBeNull();
  });
  it('opens real indexed text on demand and closes it with correct semantics',async()=>{
    const fetcher=api();window.history.replaceState({},'','/search?q=cancer');render(<App/>);
    const toggle=await screen.findByRole('button',{name:'Read indexed text for '+hit.title});expect(toggle).toHaveAttribute('aria-expanded','false');
    expect(fetcher.mock.calls.some(([url])=>url.startsWith('/api/documents'))).toBe(false);
    await userEvent.click(toggle);const reader=await screen.findByRole('region',{name:'Indexed document text'});expect(reader.textContent).toContain('Literal <script> text');expect(reader.querySelector('script')).toBeNull();
    await userEvent.click(toggle);expect(screen.queryByRole('region',{name:'Indexed document text'})).toBeNull();expect(toggle).toHaveAttribute('aria-expanded','false');
  });
  it('validates document identity and content before rendering',()=>{
    expect(()=>validateResponse('/api/documents/1',{document:{id:2,title:'x',url:'https://x.org',content:'text'}})).toThrow();
    expect(()=>validateResponse('/api/documents/1',{document:{id:1,title:'x',url:'https://x.org',content:null}})).toThrow();
  });
  it('rejects arbitrary backend error details',async()=>{
    vi.stubGlobal('fetch',vi.fn().mockResolvedValue({ok:false,status:503,json:async()=>({error:{message:'SECRET C:/private/stack'}})}));
    await expect(getJSON('/api/search?q=x',new AbortController().signal)).rejects.toThrow('Search is unavailable. Please try again.');
  });
  it('ignores a superseded search even when the fetch mock ignores cancellation',async()=>{
    let oldResolve: (value: unknown)=>void=()=>{};
    vi.stubGlobal('fetch',vi.fn((url:string)=>url==='/api/health'?Promise.resolve({ok:true,json:async()=>health}):url.includes('q=old')?new Promise(resolve=>{oldResolve=resolve}):Promise.resolve({ok:true,json:async()=>payload('new','lexical')})));
    window.history.replaceState({},'','/search?q=old');render(<App/>);await screen.findByText('Finding relevant documents…');
    fireEvent.change(screen.getByRole('searchbox'),{target:{value:'new'}});fireEvent.submit(screen.getByRole('search'));
    await screen.findByRole('heading',{name:'Results for “new”'});oldResolve({ok:true,json:async()=>payload('old')});
    await waitFor(()=>expect(screen.getByRole('heading',{name:'Results for “new”'})).toBeInTheDocument());expect(screen.getByText('Lexical',{selector:'.mode-tag'})).toBeInTheDocument();
  });
});
