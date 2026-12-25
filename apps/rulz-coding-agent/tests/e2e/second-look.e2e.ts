// In the real window: "Second look" on a finished task shows a status line with Stop, then a report with its findings;
// "Fix these" starts a normal task; an unfinished review never reads like all is well. Fits the narrowest window.
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { _electron as electron, type ElectronApplication, type Page } from 'playwright-core'
import { afterAll, beforeAll, expect, it } from 'vitest'
import type { RulzApi } from '@shared/ipc'
import { REVIEW_SYSTEM } from '../../src/main/agent/secondLook'
import { firstWindow, windowArgs } from '../helpers/e2eWindow'
import { fakeToolConfig } from '../helpers/fakeTools'
import { startMockRulz, type MockRequest, type MockTurn } from '../helpers/mockRulz'

const appRoot = resolve(__dirname, '../..')
const base = mkdtempSync(join(tmpdir(), 'rulz-agent-look-'))
const userData = join(base, 'userData')
const projectsDir = join(base, 'projects')
const shots = join(appRoot, 'test-results')

let app: ElectronApplication
let page: Page
let mock: Awaited<ReturnType<typeof startMockRulz>>

const state = () => page.evaluate(() => (globalThis as unknown as { rulz: RulzApi }).rulz.invoke('projects:current'))
const box = () => page.getByLabel('What should I build or change?')
const card = () => page.getByTestId('second-look')
const send = () => page.getByRole('button', { name: 'Send', exact: true })
const ended = async (tasks: number): Promise<void> => {
  await expect.poll(async () => { const s = await state(); return !s!.running && s!.tasks.length }, { timeout: 30_000 }).toBe(tasks)
}
const shot = (name: string) => page.screenshot({ path: join(shots, `second-look-${name}.png`) })
/** Nothing may stick out of the narrowest window. */
const fits = async (): Promise<void> => {
  expect(await page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')).toBe(true)
}

const write = (files: [string, string][]): MockTurn => ({
  content: 'Writing the files.',
  toolCalls: files.map(([path, content]) => ({ name: 'write_file', args: { path, content, summary: `Writing ${path}` } }))
})
const reviews: MockTurn[] = [
  {
    content:
      "Done: a page with the shop name and a price list in app.js.\n\n- **Bug:** `app.js` adds the prices as text, so two apples cost 22 instead of 4.\n- **Missing:** there is no button to empty the basket.\n\nFINDINGS: 2",
    delay: 2500
  },
  { content: 'Done: the prices are numbers now.\n\nThe page looks', finish: 'length' },
  { content: 'Done: the prices are numbers now and the button is there.\nFINDINGS: 0' }
]
const builds: MockTurn[] = [
  write([['app.js', "const total = '2' + '2'\n"], ['.env', 'KEY=not-for-the-model\n']]),
  { content: 'I made the price list.' },
  write([['app.js', 'const total = 2 + 2\n']]),
  { content: 'I fixed both.' }
]

beforeAll(async () => {
  for (const d of [userData, projectsDir, shots]) mkdirSync(d, { recursive: true })
  writeFileSync(join(userData, 'settings.json'), JSON.stringify({ projectsDir, firstRunDone: true }))
  let built = 0
  let looked = 0
  mock = await startMockRulz({ turns: (req: MockRequest) => (req.body.messages?.[0]?.content === REVIEW_SYSTEM ? reviews[looked++] : builds[built++]) ?? { content: 'Done.' } })
  app = await electron.launch({
    executablePath: (await import('electron')).default as unknown as string,
    args: [...windowArgs(), '--disable-gpu', appRoot],
    env: { ...process.env, RULZ_AGENT_USER_DATA: userData, RULZ_AGENT_CANDIDATES: mock.url, RULZ_AGENT_MCP_CONFIG: fakeToolConfig(base), ELECTRON_RENDERER_URL: '' } as Record<string, string>
  })
  page = await firstWindow(app)
  await page.setViewportSize({ width: 940, height: 860 })
  const status = () => page.evaluate(() => (globalThis as unknown as { rulz: RulzApi }).rulz.invoke('server:status').then((c) => c.status))
  while ((await status()) !== 'connected') await page.waitForTimeout(200)
  await page.evaluate(() => (globalThis as unknown as { rulz: RulzApi }).rulz.invoke('projects:create', 'Shop', null))
  await page.reload()
  await page.getByRole('button', { name: 'Run my app' }).waitFor()
})

afterAll(async () => {
  await app?.close().catch(() => undefined)
  await mock?.close()
  rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 })
})

it('looks at a finished task, shows the report, and "Fix these" starts a task', async () => {
  await box().fill('make me a price list for my fruit stall')
  await send().click()
  await ended(1)
  const button = page.getByRole('button', { name: 'Second look', exact: true })
  await button.waitFor()
  await button.hover()
  await page.getByRole('tooltip').getByText('I read what I changed once more').first().waitFor()
  await shot('button')
  await button.click()

  await page.getByText('Taking a second look…').waitFor()
  await box().fill('and add pears')
  expect(await send().isDisabled()).toBe(true)
  expect(await page.getByRole('button', { name: 'Undo last task', exact: true }).isDisabled()).toBe(true)
  await page.getByRole('button', { name: 'Stop the second look' }).waitFor()
  await fits()
  await shot('running')

  await card().getByText('2 possible problems').waitFor()
  await card().getByText('adds the prices as text').waitFor()
  await card().getByText('.env').waitFor()
  expect(await card().innerText()).not.toContain('FINDINGS')
  expect((await state())!.tasks).toHaveLength(1)
  expect(await send().isDisabled()).toBe(false)
  await box().fill('')
  await fits()
  await shot('findings')

  await card().getByRole('button', { name: 'Fix these' }).click()
  await ended(2)
  await page.getByText('Fix what the second look found', { exact: true }).first().waitFor()
  // The report stays with its task; its buttons go, as the files moved on.
  expect(await card().getByRole('button', { name: 'Fix these' }).count()).toBe(0)
  expect(mock.requests.filter((r) => r.body.messages?.[0]?.content === REVIEW_SYSTEM)).toHaveLength(1)
  expect(JSON.stringify(mock.requests.map((r) => (r.body.messages?.[0]?.content === REVIEW_SYSTEM ? r.body.messages : [])))).not.toContain('not-for-the-model')
})

it('shows an unfinished review as not finished, and "Look again" replaces it', async () => {
  await page.getByRole('button', { name: 'Second look', exact: true }).click()
  const latest = card().last()
  await latest.getByText('Not finished', { exact: true }).waitFor()
  await latest.getByText("So I can't say whether the work is right.").waitFor()
  expect(await latest.innerText()).not.toContain('The page looks')
  expect(await latest.innerText()).not.toMatch(/nothing wrong|Nothing found/)
  await fits()
  await shot('incomplete')

  await latest.getByRole('button', { name: 'Look again' }).click()
  await latest.getByText("I found nothing wrong by reading the code. I didn't run the app.").first().waitFor()
  expect(await card().count()).toBe(2)
  await shot('nothing-found')
})
