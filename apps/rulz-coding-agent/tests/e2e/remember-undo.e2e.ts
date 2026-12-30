// In the real window: "Remember this" fills in the notes without saving by itself, "Undo last task" names and undoes the
// last task that changed something, and a task that ends while the window is in the back flashes the taskbar button.
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { _electron as electron, type ElectronApplication, type Page } from 'playwright-core'
import { afterAll, beforeAll, expect, it } from 'vitest'
import type { RulzApi } from '@shared/ipc'
import { firstWindow, windowArgs } from '../helpers/e2eWindow'
import { fakeToolConfig } from '../helpers/fakeTools'
import { startMockRulz } from '../helpers/mockRulz'
import { pressUndo } from '../helpers/pressUndo'

const appRoot = resolve(__dirname, '../..')
const base = mkdtempSync(join(tmpdir(), 'rulz-agent-remember-'))
const userData = join(base, 'userData')
const projectsDir = join(base, 'projects')
const root = join(projectsDir, 'Shop')

let app: ElectronApplication
let page: Page
let mock: Awaited<ReturnType<typeof startMockRulz>>

/** Calls the app the way its own screen does. */
const state = () => page.evaluate(() => (globalThis as unknown as { rulz: RulzApi }).rulz.invoke('projects:current'))
const send = async (text: string, tasks: number): Promise<void> => {
  await page.getByLabel('What should I build or change?').fill(text)
  await page.getByRole('button', { name: 'Send', exact: true }).click()
  await expect.poll(async () => { const s = await state(); return !s!.running && s!.tasks.length }, { timeout: 30_000 }).toBe(tasks)
}

beforeAll(async () => {
  for (const d of [userData, projectsDir]) mkdirSync(d, { recursive: true })
  writeFileSync(join(userData, 'settings.json'), JSON.stringify({ projectsDir, firstRunDone: true }))
  mock = await startMockRulz({
    turns: [
      { content: 'I will make the page.', toolCalls: [{ name: 'write_file', args: { path: 'index.html', content: '<h1>Shop</h1>', summary: 'Making the page' } }] },
      { content: 'Your page is ready.' },
      { content: 'It is a shop page.' }
    ]
  })
  app = await electron.launch({
    executablePath: (await import('electron')).default as unknown as string,
    args: [...windowArgs(), '--disable-gpu', appRoot],
    env: { ...process.env, RULZ_AGENT_USER_DATA: userData, RULZ_AGENT_CANDIDATES: mock.url, RULZ_AGENT_MCP_CONFIG: fakeToolConfig(base), ELECTRON_RENDERER_URL: '' } as Record<string, string>
  })
  page = await firstWindow(app)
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

it('"Remember this" adds the message to the notes, and only Save keeps it', async () => {
  await send('use blue, not purple', 1)
  expect(existsSync(join(root, 'index.html'))).toBe(true)
  const open = async (): Promise<void> => {
    await page.getByText('use blue, not purple', { exact: true }).last().hover()
    await page.getByRole('button', { name: 'Remember this' }).click()
  }
  const box = page.getByRole('textbox', { name: 'Things to always remember' })
  await open()
  await expect.poll(() => box.inputValue()).toBe('use blue, not purple')
  await page.getByRole('button', { name: 'Cancel' }).click()
  expect((await state())!.memory).toBe('')
  await open()
  await box.fill('Use blue.\nuse blue, not purple')
  await page.getByRole('button', { name: 'Save', exact: true }).click()
  await expect.poll(async () => (await state())!.memory).toBe('Use blue.\nuse blue, not purple')
  await open()
  await page.getByText('That is already in your list.').waitFor()
  await box.fill('x'.repeat(4000))
  await page.getByRole('button', { name: 'Cancel' }).click()
  // Changed notes are not dropped without a question.
  await page.getByRole('button', { name: 'Discard' }).click()
  await box.waitFor({ state: 'detached' })
})

it('a task that ends behind another window flashes the taskbar button; in front it does not', async () => {
  const flashes = (focused: boolean): Promise<void> =>
    app.evaluate(({ BrowserWindow }, focused) => {
      const win = BrowserWindow.getAllWindows()[0] as unknown as { isFocused: () => boolean; flashFrame: (on: boolean) => void }
      const g = globalThis as unknown as { flashed: boolean[] }
      g.flashed = []
      win.isFocused = () => focused
      win.flashFrame = (on) => void g.flashed.push(on)
    }, focused)
  await flashes(false)
  await send('what is this?', 2)
  const seen = await app.evaluate(() => (globalThis as unknown as { flashed: boolean[] }).flashed)
  // Nothing at all in background mode (RULZ_BACKGROUND), where the owner is not to be disturbed.
  expect(seen.includes(true)).toBe(!process.env.RULZ_BACKGROUND)
})

it('"Undo last task" passes over the question and undoes the task that made the page', async () => {
  const tasks = (await state())!.tasks
  expect(tasks[1].unchanged).toBe(true)
  await page.getByRole('button', { name: 'Undo last task', exact: true }).click()
  await page.getByRole('dialog').getByText('use blue, not purple').waitFor()
  await pressUndo(page)
  await expect.poll(() => existsSync(join(root, 'index.html')), { timeout: 15_000 }).toBe(false)
  // Undo still notes how the files are now, for "Bring it back", before it marks the tasks.
  await expect.poll(async () => (await state())!.tasks.map((t) => !!t.undone), { timeout: 15_000 }).toEqual([true, true])
})
