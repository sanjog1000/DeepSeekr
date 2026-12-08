import { test, expect } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';

const cases: [string, number][] = JSON.parse(fs.readFileSync(path.resolve(process.env.DEEPSEEKR_PROJECT_ROOT ?? '..', 'tests/query_cases.json'), 'utf8'));

test('homepage, Enter submission, source links and responsive layout', async ({ page }, info) => {
  await page.goto('/');
  await expect(page.getByRole('heading', { name: /Search your collection/ })).toBeVisible();
  await expect(page.getByText('24', { exact: true })).toBeVisible();
  await page.getByRole('searchbox').fill('WebSocket handshake');
  await page.getByRole('searchbox').press('Enter');
  await expect(page.locator('li[data-document-id="6455"] a')).toBeVisible();
  await expect(page.locator('li[data-document-id="6455"] a')).toHaveAttribute('href', 'https://www.rfc-editor.org/rfc/rfc6455.txt');
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.screenshot({ path: info.outputPath('results.png'), fullPage: true });
  await page.getByRole('link', { name: 'DeepSeekr home' }).click();
  await expect(page.getByRole('heading', { name: /Search your collection/ })).toBeVisible();
  await page.screenshot({ path: info.outputPath('home.png'), fullPage: true });
});

test('24 real natural-language queries render metadata from the running C++ engine', async ({ page, request }, info) => {
  const measurements = [];
  for (const [query, expected] of cases) {
    const response = await request.get(`/api/search?${new URLSearchParams({ q: query, limit: '10' })}`);
    expect(response.ok()).toBe(true);
    const body = await response.json();
    expect(body.results.some((r: { id: number }) => r.id === expected)).toBe(true);
    const begin = Date.now();
    await page.goto(`/search?${new URLSearchParams({ q: query })}`);
    await expect(page.locator('.result-list li')).toHaveCount(body.results.length);
    for (const hit of body.results) {
      const row = page.locator(`li[data-document-id="${hit.id}"]`);
      await expect(row.locator('h2 a')).toHaveText(hit.title);
      await expect(row.locator('h2 a')).toHaveAttribute('href', hit.url);
      await expect(row.locator('.snippet')).toHaveText(hit.snippet);
      await row.getByRole('button', { name: /Retrieval score/ }).click();
      await expect(row.getByLabel('Full retrieval score', {exact:true})).toHaveValue(String(hit.score));
    }
    measurements.push({ query, browser_navigation_to_render_ms: Date.now()-begin, api: body.timing });
  }
  fs.mkdirSync(info.outputDir, { recursive: true });
  fs.writeFileSync(info.outputPath('e2e-latency.json'), JSON.stringify(measurements, null, 2));
});

test('pagination, reload, back navigation and empty results', async ({ page }) => {
  await page.goto('/search?q=protocol');
  await expect(page.locator('.result-list li')).toHaveCount(10);
  const first = await page.locator('.result-list li').evaluateAll(rows => rows.map(row => row.getAttribute('data-document-id')));
  await page.getByRole('button', { name: /Next/ }).click();
  await expect(page).toHaveURL(/page=2/);
  await expect(page.getByText('Page 2', { exact: false })).toBeVisible();
  const second = await page.locator('.result-list li').evaluateAll(rows => rows.map(row => row.getAttribute('data-document-id')));
  expect(second.every(id => !first.includes(id))).toBe(true);
  await page.reload(); await expect(page.getByText('Page 2', { exact: false })).toBeVisible();
  await page.goBack(); await expect(page.getByRole('button', { name: /Previous/ })).toBeDisabled();
  await page.getByRole('searchbox').fill('zzzznonexistentterm'); await page.getByRole('searchbox').press('Enter');
  await expect(page.getByRole('heading', { name: 'No documents found' })).toBeVisible();
});

test('keyboard access, plain query rendering and visible API errors', async ({ page }) => {
  await page.goto('/');
  await page.keyboard.press('Tab'); await expect(page.getByRole('link', { name: 'Skip to content' })).toBeFocused();
  await page.getByRole('searchbox').fill('<script>alert(1)</script> WebSocket');
  await page.getByRole('searchbox').press('Enter');
  await expect(page.locator('.result-list')).toBeVisible();
  expect(await page.locator('main script').count()).toBe(0);
  await page.getByRole('searchbox').fill('the and'); await page.getByRole('searchbox').press('Enter');
  await expect(page.getByRole('alert')).toContainText('searchable word');
  await expect(page.getByRole('button', { name: 'Try again' })).toBeVisible();
});

test('page size is applied through the real gateway and restored on reload', async ({ page }) => {
  await page.goto('/search?q=protocol');
  await expect(page.locator('.result-list li')).toHaveCount(10);
  await page.getByText('Search settings').click();
  const request = page.waitForRequest(req => new URL(req.url()).searchParams.get('limit') === '5');
  await page.getByRole('combobox', { name: 'Results per page' }).selectOption('5');
  await request;
  await expect(page.locator('.result-list li')).toHaveCount(5);
  await expect(page).toHaveURL(/page=1&limit=5/);
  await page.reload();
  await expect(page.locator('.result-list li')).toHaveCount(5);
});
