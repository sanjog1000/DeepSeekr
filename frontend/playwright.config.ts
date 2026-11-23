import path from 'node:path';
import { defineConfig, devices } from '@playwright/test';

const root = path.resolve(process.env.DEEPSEEKR_PROJECT_ROOT ?? '..');
const output = path.resolve(root, process.env.DEEPSEEKR_PLAYWRIGHT_OUTPUT ?? '.work/playwright');
const port = Number(process.env.DEEPSEEKR_PORT ?? 8080);
const baseURL = 'http://127.0.0.1:' + port;

export default defineConfig({
  testDir: './e2e',
  outputDir: path.join(output, 'results'),
  fullyParallel: false,
  workers: 1,
  retries: 0,
  reporter: [['list'], ['json', { outputFile: path.join(output, 'report.json') }]],
  use: { baseURL, trace: 'retain-on-failure' },
  projects: [
    { name: 'desktop', use: { ...devices['Desktop Chrome'] } },
    { name: 'mobile', use: { ...devices['Pixel 7'] } },
  ],
  webServer: {
    command: 'python -B -m backend.server',
    cwd: root,
    url: baseURL + '/api/health',
    reuseExistingServer: false,
    timeout: 30000,
    env: { DEEPSEEKR_RATE_PER_MINUTE: '10000' },
  },
});
