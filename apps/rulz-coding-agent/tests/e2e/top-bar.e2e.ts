// The project's top bar fits the window at every size: nothing cut off at the right, nothing over anything else.
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { _electron as electron, type ElectronApplication, type Page } from 'playwright-core'
import { firstWindow, windowArgs } from '../helpers/e2eWindow'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import type { RulzApi } from '@shared/ipc'
import { fakeToolConfig } from '../helpers/fakeTools'
import { startMockRulz } from '../helpers/mockRulz'

const appRoot = resolve(__dirname, '../..')
const base = mkdtempSync(join(tmpdir(), 'rulz-agent-bar-'))
const userData = join(base, 'userData')
const projectsDir = join(base, 'projects')
const shots = join(appRoot, 'test-results')

let app: ElectronApplication
let page: Page
let mock: Awaited<ReturnType<typeof startMockRulz>>

beforeAll(async () => {
  for (const d of [userData, projectsDir, shots]) mkdirSync(d, { recursive: true })
  writeFileSync(join(userData, 'settings.json'), JSON.stringify({ projectsDir, firstRunDone: true }))
  mock = await startMockRulz({})
  app = await electron.launch({
    executablePath: (await import('electron')).default as unknown as string,
    args: [...windowArgs(), '--disable-gpu', appRoot],
    env: {
      ...process.env,
      RULZ_AGENT_USER_DATA: userData,
      RULZ_AGENT_CANDIDATES: mock.url,
      RULZ_AGENT_MCP_CONFIG: fakeToolConfig(base),
      ELECTRON_RENDERER_URL: ''
    } as Record<string, string>
  })
  page = await firstWindow(app)
  const status = () => page.evaluate(() => (globalThis as unknown as { rulz: RulzApi }).rulz.invoke('server:status').then((c) => c.status))
  while ((await status()) !== 'connected') await page.waitForTimeout(200)
  await page.evaluate(() => (globalThis as unknown as { rulz: RulzApi }).rulz.invoke('projects:create', 'Video Upscaler With Subtitles', null))
  await page.reload()
  await page.getByRole('button', { name: 'Run my app' }).waitFor()
})

afterAll(async () => {
  await app?.close().catch(() => undefined)
  await mock?.close()
  rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 })
})

describe('top bar', () => {
  // The page's own width (the window's inside); 960 is the app's smallest window, 1360 its first size.
  it.each([940, 1100, 1279, 1280, 1344, 1500, 1600, 1839, 1840, 1920, 2560])('fits at %i px', async (width) => {
    await page.setViewportSize({ width, height: 860 })
    await page.waitForTimeout(150)
    const measure = (status?: string) =>
      page.locator('header').evaluate((header: any, status) => {
        const model = header.querySelector('[aria-label="Change the AI model"]')
        const parts = [...model.children]
        if (status) parts.at(-2).textContent = status
        const right = (e: any): number => e.getBoundingClientRect().right
        return {
          buttons: [...header.querySelectorAll('button')].map((b: any) => ({ name: String(b.getAttribute('aria-label') ?? b.textContent).trim(), left: b.getBoundingClientRect().left as number, right: right(b) })),
          // What is inside the model button can stick out of it when it is squeezed.
          model: Math.max(...parts.map(right)) - right(model),
          name: header.querySelector('.truncate').getBoundingClientRect().width as number,
          /** "Ready" in full, not "R…". */
          statusCut: parts.at(-2).scrollWidth > parts.at(-2).clientWidth
        }
      }, status)
    const bar = await measure()
    await page.screenshot({ path: join(shots, `top-bar-${width}.png`) })
    expect(bar.buttons.map((b) => b.name)).toEqual(expect.arrayContaining(['Run my app', 'Coding practice', 'Settings']))
    for (const [i, b] of bar.buttons.entries()) {
      expect(b.right, `${b.name} is cut off`).toBeLessThanOrEqual(width)
      if (i) expect(b.left, `${b.name} covers ${bar.buttons[i - 1].name}`).toBeGreaterThanOrEqual(bar.buttons[i - 1].right)
    }
    expect(bar.model, 'the model button spills over').toBeLessThanOrEqual(0)
    expect(bar.statusCut, 'the status is cut short').toBe(false)
    // Text on the buttons only where it fits; without it they keep their name for screen readers.
    expect(await page.getByText('Reverse engineering', { exact: true }).isVisible()).toBe(width >= 1840)
    await page.getByRole('button', { name: 'Reverse engineering', exact: true }).waitFor()
    expect(bar.name, 'room for the project name').toBeGreaterThan(60)
    const long = await measure('Your code goes to OpenRouter')
    expect(long.model, 'a long status spills over').toBeLessThanOrEqual(0)
    expect(long.buttons.at(-1)!.right).toBeLessThanOrEqual(width)
    await measure('Ready')
  })
})
