import { test, expect } from '@playwright/test';

test('malformed success is recoverable and keeps the page', async ({page}) => {
  await page.route('**/api/search?**',route=>route.fulfill({status:200,contentType:'application/json',body:'{}'}));
  await page.goto('/search?q=protocol');
  await expect(page.getByRole('alert')).toContainText('invalid response');
  await expect(page.getByRole('searchbox')).toBeVisible();
  await expect(page.getByRole('button',{name:'Try again'})).toBeVisible();
});

test('changed query cancels stale reply without a blank page', async ({page}) => {
  await page.route('**/api/search?**',async route=>{
    const params=new URL(route.request().url()).searchParams;
    const query=params.get('q');
    if(query==='old query') await new Promise(resolve=>setTimeout(resolve,500));
    try { await route.fulfill({status:200,contentType:'application/json',body:JSON.stringify({
      query,mode:'lexical',snapshot:'test',results:[],
      pagination:{page:1,limit:10,total:0,pages:0,has_next:false,window:200,total_scope:'ranking_window'},
      timing:{retrieval_ms:1,embedding_ms:0,request_ms:2}})}); } catch { /* cancelled private fixture */ }
  });
  await page.goto('/');
  await page.getByRole('searchbox').fill('old query');await page.getByRole('searchbox').press('Enter');
  await expect(page.locator('#results-heading')).toContainText('Searching');
  await page.getByRole('searchbox').fill('new query');await page.getByRole('searchbox').press('Enter');
  await expect(page.locator('#results-heading')).toHaveText('Results for “new query”');
  await page.waitForTimeout(600);
  await expect(page.locator('#results-heading')).toHaveText('Results for “new query”');
});

test('invalid health reports a service error and disables search', async ({page}) => {
  await page.route('**/api/health',route=>route.fulfill({status:200,contentType:'application/json',body:'{}'}));
  await page.goto('/');
  await expect(page.locator('.header-note')).toContainText('Service error');
  await expect(page.getByRole('button', { name: 'Search', exact: true })).toBeDisabled();
});
