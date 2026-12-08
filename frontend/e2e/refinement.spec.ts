import {test, expect} from '@playwright/test';

test('snapshot and score disclosures copy exact values and recover keyboard focus', async ({page,context}) => {
  await context.grantPermissions(['clipboard-read','clipboard-write']);
  await page.goto('/search?q=protocol&page=1&limit=5');
  await expect(page.locator('.result-list li')).toHaveCount(5);
  const collection = page.getByRole('button',{name:'Collection details'});
  await expect(page.getByLabel('Snapshot ID',{exact:true})).toBeHidden();
  await collection.focus(); await page.keyboard.press('Enter');
  const snapshot = page.getByLabel('Snapshot ID',{exact:true});
  const value = await snapshot.inputValue();
  await page.getByRole('button',{name:'Copy snapshot id'}).click();
  expect(await page.evaluate(()=>navigator.clipboard.readText())).toBe(value);
  await page.keyboard.press('Escape'); await expect(collection).toBeFocused();
  const row=page.locator('.result-list li').first();
  const score=row.getByRole('button',{name:/Retrieval score/});
  await score.focus(); await page.keyboard.press('Enter');
  const raw=await row.getByLabel('Full retrieval score',{exact:true}).inputValue();
  await row.getByRole('button',{name:'Copy full retrieval score'}).click();
  expect(await page.evaluate(()=>navigator.clipboard.readText())).toBe(raw);
  await page.keyboard.press('Escape'); await expect(score).toBeFocused();
  await expect(row.getByLabel('Full retrieval score',{exact:true})).toBeHidden();
  const details=page.getByRole('button',{name:/Search details/});
  await details.focus();await page.keyboard.press('Enter');
  await expect(page.getByText('Gateway request',{exact:true})).toBeVisible();
  await page.keyboard.press('Escape');await expect(details).toBeFocused();
});

const fixture={
 query:'protocol',mode:'hybrid',snapshot:'controlled-ui',
 results:[{id:1,rank:1,title:'Protocol document',snippet:'Protocol document',score:.012345678901}],
 pagination:{page:1,limit:5,total:1,pages:1,has_next:false,window:200,total_scope:'ranking_window'},
 timing:{retrieval_ms:1,embedding_ms:2,request_ms:4},
};

test('controlled supported CUDA metadata is distinct from requested policy',async({page})=>{
 await page.route('**/api/search?**',r=>r.fulfill({json:{...fixture,execution:{
  requested:'gpu_preferred',outcome:'gpu',index:'ivf_pq',availability:'available',reason:'none',attempted_kernels:1,completed_kernels:1,empty:false,
 }}}));
 await page.goto('/search?q=protocol&page=1&limit=5');
 await page.getByRole('button',{name:/Search details/}).click();
 await expect(page.locator('.metrics dd').getByText('CUDA',{exact:true})).toBeVisible();
 await expect(page.locator('.metrics dd').getByText('Prefer CUDA',{exact:true})).toBeVisible();
 await expect(page.locator('.metrics dd').getByText('Available',{exact:true})).toBeVisible();
 await page.getByRole('button',{name:'Search settings'}).click();
 await expect(page.getByText('Server controlled',{exact:true})).toBeVisible();
 await expect(page.getByRole('combobox')).toHaveCount(1);
 await expect(page.locator('.snippet')).toHaveClass('snippet sr-only');
 await expect(page.locator('h2').getByText('Protocol document',{exact:true})).toBeVisible();
});

test('missing required timing is recoverable while absent execution metadata remains supported',async({page})=>{
 let malformed=true;
 await page.route('**/api/search?**',r=>r.fulfill({json:malformed?{...fixture,timing:{retrieval_ms:1}}:fixture}));
 await page.goto('/search?q=protocol&page=1&limit=5');
 await expect(page.getByRole('alert')).toContainText('invalid response');
 malformed=false;await page.getByRole('button',{name:'Try again'}).click();
 await expect(page.locator('.result-list li')).toHaveCount(1);
 await page.getByRole('button',{name:/Search details/}).click();
 await expect(page.getByText('Native retrieval',{exact:true})).toBeVisible();
 await expect(page.getByText('Vector execution',{exact:true})).toHaveCount(0);
});

test('skip link stays outside the visible viewport until focused after scrolling',async({page})=>{
 await page.goto('/search?q=protocol&page=1&limit=5');
 await expect(page.locator('.result-list li')).toHaveCount(5);
 await page.getByRole('button',{name:/Next/}).scrollIntoViewIfNeeded();
 const skip=page.getByRole('link',{name:'Skip to content'});
 const rect=await skip.boundingBox();expect(rect!.y+rect!.height).toBeLessThan(0);
 await skip.focus();
 const focused=await skip.boundingBox();expect(focused!.y).toBeGreaterThanOrEqual(0);
 await page.keyboard.press('Enter');await expect(page.locator('main')).toBeFocused();
});