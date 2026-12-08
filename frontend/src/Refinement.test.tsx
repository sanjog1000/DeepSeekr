
import {render,screen} from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import {expect,it,vi} from 'vitest';
import {CopyValue,formatScore,Score,indexLabel} from './DisplayDetails';
import {Highlight} from './SearchContent';
it('formats six significant digits without changing raw precision',async()=>{
 for(const [value,display] of [[.01510240044,'0.0151024'],[-.01510240044,'-0.0151024'],[0,'0'],[1e-20,'1e-20'],[1e20,'1e+20'],[NaN,'Unavailable'],[Infinity,'Unavailable'],[undefined,'Unavailable']] as const)expect(formatScore(value)).toBe(display);
 render(<Score value={.01510240044}/>);
 await userEvent.click(screen.getByRole('button',{name:/Retrieval score/}));
 expect(screen.getByLabelText('Full retrieval score')).toHaveValue('0.01510240044');
});
it('copies the exact snapshot and announces success',async()=>{
 const user=userEvent.setup();
 const copy=vi.spyOn(navigator.clipboard,'writeText').mockResolvedValue();
 render(<CopyValue value="00abc123456789ff" label="Snapshot ID"/>);
 await user.click(screen.getByRole('button',{name:'Copy snapshot id'}));
 expect(copy).toHaveBeenCalledWith('00abc123456789ff');
 expect(screen.getByRole('status')).toHaveTextContent('Copied snapshot id.');
});
it('offers selectable text when clipboard access fails',async()=>{
 const user=userEvent.setup();
 vi.spyOn(navigator.clipboard,'writeText').mockRejectedValue(new Error('denied'));
 render(<CopyValue value="exact-identifier" label="Snapshot ID"/>);
 await user.click(screen.getByRole('button',{name:'Copy snapshot id'}));
 expect(screen.getByLabelText('Snapshot ID')).toHaveFocus();
 expect(screen.getByRole('status')).toHaveTextContent('copy it manually');
});
it('suppresses function words and preserves technical, Unicode and literal text',()=>{
 const text='How can I use C C++ R AI Go HTTP café <script> Python Python?';
 const {container}=render(<Highlight text={text} query="how can i C++ R AI go http café <script> Python"/>);
 expect(container.textContent).toBe(text);
 expect([...container.querySelectorAll('mark')].map(el=>el.textContent)).toEqual(['C++','R','AI','Go','HTTP','café','script','Python','Python']);
 expect(container.querySelector('script')).toBeNull();
});
it('leaves empty and common-only queries unhighlighted',()=>{
 const {container,rerender}=render(<Highlight text="how can I" query=""/>);
 expect(container.querySelector('mark')).toBeNull();
 rerender(<Highlight text="how can I" query="how can I"/>);
 expect(container.querySelector('mark')).toBeNull();
});
it('formats known runtime indexes and preserves unknown public names',()=>{
 expect(indexLabel('ivf_pq')).toBe('IVF-PQ');
 expect(indexLabel('hnsw')).toBe('HNSW');
 expect(indexLabel('future_index')).toBe('future_index');
});
it('selects the exact value when the clipboard API is absent',async()=>{
 const user=userEvent.setup();
 Object.defineProperty(navigator,'clipboard',{configurable:true,value:undefined});
 render(<CopyValue value="00123abc" label="Snapshot ID"/>);
 await user.click(screen.getByRole('button',{name:'Copy snapshot id'}));
 const input=screen.getByLabelText('Snapshot ID') as HTMLInputElement;
 expect(input).toHaveFocus();
 expect(input.selectionStart).toBe(0);
 expect(input.selectionEnd).toBe(8);
 expect(screen.getByRole('status')).toHaveTextContent('copy it manually');
});
it('returns focus when score details close with Escape',async()=>{
 const user=userEvent.setup();
 render(<Score value={-.00000123456789}/>);
 const trigger=screen.getByRole('button',{name:/Retrieval score/});
 await user.click(trigger);
 await user.click(screen.getByLabelText('Full retrieval score'));
 await user.keyboard('{Escape}');
 expect(trigger).toHaveFocus();
 expect(trigger).toHaveAttribute('aria-expanded','false');
 expect(screen.getByLabelText('Full retrieval score')).not.toBeVisible();
});
