// In the real window: "Bring it back" on the newest Undo notice returns the work, undo after undo, also after the app
// was closed; it refuses when a file was edited by hand; and deleting an undone request says what is lost, before.
import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { _electron as electron, type ElectronApplication, type Page } from 'playwright-core'
import { afterAll, beforeAll, expect, it } from 'vitest'
import type { RulzApi } from '@shared/ipc'
import { firstWindow, windowArgs } from '../helpers/e2eWindow'
import { fakeToolConfig } from '../helpers/fakeTools'
import { startMockRulz, type MockTurn } from '../helpers/mockRulz'

const appRoot = resolve(__dirname, '../..')
const base = mkdtempSync(join(tmpdir(), 'rulz-agent-back-'))
const userData = join(base, 'userData')
const projectsDir = join(base, 'projects')
const root = join(projectsDir, 'Shop')
const shots = join(appRoot, 'test-results')
/** A git before the real one, which can be made slow at the end of bringing back, or missing (not on Windows). */
const bin = join(base, 'bin')
const onWindows = process.platform === 'win32'
/** The app doesn't take a git from the temporary folder, and our stand-in is in there: the app gets another one. */
const ownTmp = join(base, 'tmp')
const gitIs = (how: 'slow' | 'gone' | 'normal'): void => writeFileSync(join(bin, 'how'), how)

let app: ElectronApplication
let page: Page
let mock: Awaited<ReturnType<typeof startMockRulz>>

const write = (path: string, content: string): MockTurn => ({ toolCalls: [{ name: 'write_file', args: { path, content, summary: `Writing ${path}` } }] })
const state = () => page.evaluate(() => (globalThis as unknown as { rulz: RulzApi }).rulz.invoke('projects:current'))
const has = (): boolean[] => ['index.html', 'prices.js'].map((f) => existsSync(join(root, f)))
const undone = async (): Promise<boolean[]> => (await state())!.tasks.map((t) => !!t.undone)
const send = async (text: string, tasks: number): Promise<void> => {
  await page.getByLabel('What should I build or change?').fill(text)
  await page.getByRole('button', { name: 'Send', exact: true }).click()
  await expect.poll(async () => { const s = await state(); return !s!.running && s!.tasks.length }, { timeout: 30_000 }).toBe(tasks)
}
const back = () => page.getByRole('button', { name: 'Bring it back' })
const undo = async (): Promise<void> => {
  // The files are back a moment before the tasks are: count only when the last "Bring it back" is done.
  await expect.poll(() => page.locator('button[aria-busy="true"]').count(), { timeout: 15_000 }).toBe(0)
  const before = (await undone()).filter(Boolean).length
  await page.getByRole('button', { name: 'Undo last task', exact: true }).click()
  await page.getByRole('dialog').getByRole('button', { name: 'Undo', exact: true }).click()
  await expect.poll(async () => (await undone()).filter(Boolean).length, { timeout: 15_000 }).toBeGreaterThan(before)
  await back().waitFor()
}
const shot = async (name: string): Promise<void> => {
  // Nothing may stick out of the narrowest window.
  expect(await page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')).toBe(true)
  await page.screenshot({ path: join(shots, `bring-back-${name}.png`) })
}

async function start(): Promise<void> {
  app = await electron.launch({
    executablePath: (await import('electron')).default as unknown as string,
    args: [...windowArgs(), '--disable-gpu', appRoot],
    env: { ...process.env, ...(onWindows ? {} : { PATH: `${bin}:${process.env.PATH}`, TMPDIR: ownTmp }), RULZ_AGENT_USER_DATA: userData, RULZ_AGENT_CANDIDATES: mock.url, RULZ_AGENT_MCP_CONFIG: fakeToolConfig(base), ELECTRON_RENDERER_URL: '' } as Record<string, string>
  })
  page = await firstWindow(app)
  await page.setViewportSize({ width: 940, height: 860 })
  const status = () => page.evaluate(() => (globalThis as unknown as { rulz: RulzApi }).rulz.invoke('server:status').then((c) => c.status))
  while ((await status()) !== 'connected') await page.waitForTimeout(200)
}
const openProject = async (channel: 'projects:create' | 'projects:open'): Promise<void> => {
  await page.evaluate(
    ([ch, path]) => {
      const { rulz } = globalThis as unknown as { rulz: RulzApi }
      return ch === 'projects:create' ? rulz.invoke('projects:create', 'Shop', null) : rulz.invoke('projects:open', path)
    },
    [channel, root] as const
  )
  await page.reload()
  await page.getByRole('button', { name: 'Run my app' }).waitFor()
}

beforeAll(async () => {
  for (const d of [userData, projectsDir, shots, bin]) mkdirSync(d, { recursive: true })
  if (!onWindows) {
    mkdirSync(ownTmp, { recursive: true })
    const real = execFileSync('which', ['git'], { encoding: 'utf8' }).trim()
    const script = `#!/bin/sh\nhow=$(cat "${bin}/how")\n[ "$how" = gone ] && exit 127\ncase "$how $*" in "slow "*--mixed*) sleep 1;; esac\nexec "${real}" "$@"\n`
    writeFileSync(join(bin, 'git'), script, { mode: 0o755 })
    gitIs('normal')
  }
  writeFileSync(join(userData, 'settings.json'), JSON.stringify({ projectsDir, firstRunDone: true }))
  mock = await startMockRulz({
    turns: [write('index.html', '<h1>Shop</h1>'), { content: 'Your page is ready.' }, write('prices.js', 'const apples = 2\n'), { content: 'The prices are in.' }, { content: 'You have no orders page.' }, write('orders.html', 'x'), { content: 'Done.' }]
  })
  await start()
  await openProject('projects:create')
})

afterAll(async () => {
  await app?.close().catch(() => undefined)
  await mock?.close()
  rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 })
})

it('returns what Undo removed; a double click does it once and the button shows it is busy', async () => {
  await send('make a page for my shop', 1)
  await send('add the prices', 2)
  expect(await back().count()).toBe(0)
  await undo()
  expect(has()).toEqual([true, false])
  await back().hover()
  await page.getByRole('tooltip').getByText('I put back exactly what this undo took away').first().waitFor()
  await shot('button')
  // The state of the button is written down as it changes: the work can be back within a moment.
  await page.evaluate(() => {
    const g = globalThis as unknown as { seen: string[]; document: { body: object; querySelectorAll: (s: string) => Iterable<{ textContent: string; disabled: boolean }> }; MutationObserver: new (fn: () => void) => { observe: (n: object, o: object) => void } }
    g.seen = []
    new g.MutationObserver(() => {
      for (const b of g.document.querySelectorAll('button[aria-busy="true"]')) {
        if (b.disabled) g.seen.push(b.textContent.trim())
        for (const u of g.document.querySelectorAll('button[aria-label="Undo last task"]')) g.seen.push(u.disabled ? 'Undo waits' : 'Undo is open')
      }
    }).observe(g.document.body, { subtree: true, childList: true, attributes: true })
  })
  await back().dblclick()
  await expect.poll(async () => await undone(), { timeout: 15_000 }).toEqual([false, false])
  expect(has()).toEqual([true, true])
  await page.getByText('Brought back: "add the prices".').waitFor()
  const seen = await page.evaluate(() => (globalThis as unknown as { seen: string[] }).seen)
  expect(seen).toContain('Bringing it back…')
  // Pressed in the middle, Undo would be about an older task.
  expect(seen).toContain('Undo waits')
  expect(seen).not.toContain('Undo is open')
  await expect.poll(() => back().count()).toBe(0)
  expect((await state())!.timeline.filter((i) => i.kind === 'notice' && i.text.startsWith('Brought back'))).toHaveLength(1)
  await shot('back')
})

it('undo twice, close the app, open it again, and bring both back, newest first', async () => {
  await undo()
  await undo()
  expect(has()).toEqual([false, false])
  expect(await back().count()).toBe(1)
  await app.close()
  await start()
  await openProject('projects:open')
  await back().click()
  await expect.poll(has, { timeout: 15_000 }).toEqual([true, false])
  await expect.poll(undone).toEqual([false, true])
  // Now the older undo has the button.
  await expect.poll(() => back().isEnabled()).toBe(true)
  await back().click()
  await expect.poll(has, { timeout: 15_000 }).toEqual([true, true])
  await expect.poll(undone).toEqual([false, false])
  await expect.poll(() => back().count()).toBe(0)
})

it('refuses after an edit by hand, names the file and leaves it', async () => {
  await undo()
  writeFileSync(join(root, 'index.html'), '<h1>My own words</h1>')
  await back().click()
  await page.getByText(/These files changed after the undo: index\.html/).waitFor()
  await page.waitForTimeout(600)
  await shot('refused')
  expect(readFileSync(join(root, 'index.html'), 'utf8')).toBe('<h1>My own words</h1>')
  expect(has()).toEqual([true, false])
  expect(await undone()).toEqual([false, true])
  writeFileSync(join(root, 'index.html'), '<h1>Shop</h1>')
  await back().click()
  await expect.poll(has, { timeout: 15_000 }).toEqual([true, true])
  await expect.poll(() => back().count()).toBe(0)
})

it('a question keeps the button; deleting an undone request says first that its work can not come back', async () => {
  await undo()
  await page.evaluate((path) => (globalThis as unknown as { rulz: RulzApi }).rulz.invoke('task:start', path, 'is there an orders page?', undefined, 'ask'), root)
  await expect.poll(async () => { const s = await state(); return !s!.running && s!.tasks.length }, { timeout: 30_000 }).toBe(3)
  await undo()
  expect(has()).toEqual([false, false])
  const ask = async (text: string): Promise<void> => {
    await page.getByText(text, { exact: true }).last().hover()
    await page.locator('[data-task-request]').filter({ hasText: text }).getByRole('button', { name: 'Delete this request and my replies to it' }).click()
    await page.getByRole('dialog').getByText('This removes the request').waitFor()
  }
  const warning = page.getByRole('dialog').getByText('You undid this request, and right now you can still bring its work back')
  await ask('is there an orders page?')
  expect(await warning.count()).toBe(0)
  await page.getByRole('dialog').getByRole('button', { name: 'Cancel' }).click()
  await ask('make a page for my shop')
  await warning.waitFor()
  expect(await warning.innerText()).toContain('neither can you bring back what you undid before that')
  await shot('delete')
  await page.getByRole('dialog').getByRole('button', { name: 'Cancel' }).click()
  expect(await back().count()).toBe(1)

  await ask('add the prices')
  await warning.waitFor()
  expect(await warning.innerText()).not.toContain('neither')
  await page.getByRole('dialog').getByRole('button', { name: 'Delete', exact: true }).click()
  await expect.poll(async () => (await state())!.undos!.length).toBe(1)
  // While git still lets go of the deleted work the button says to wait, and is pressed again.
  await expect.poll(async () => {
    if (!has()[0] && (await back().count())) await back().click()
    return has()
  }, { timeout: 15_000, interval: 500 }).toEqual([true, false])
  await expect.poll(() => back().count()).toBe(0)
})

it.skipIf(onWindows)('closing the app right when the files are back waits until the project knows it too', async () => {
  await undo()
  expect(has()).toEqual([false, false])
  gitIs('slow')
  await back().click()
  await expect.poll(() => has()[0], { timeout: 15_000, interval: 20 }).toBe(true)
  expect(await undone()).toEqual([true, true, true])
  await app.close()
  gitIs('normal')
  await start()
  await openProject('projects:open')
  expect(has()).toEqual([true, false])
  expect((await undone())[0]).toBe(false)
  expect(await back().count()).toBe(0)
})

it.skipIf(onWindows)('while git is not found there is no button, but the delete still says what is lost', async () => {
  await undo()
  await app.close()
  gitIs('gone')
  await start()
  await openProject('projects:open')
  await expect.poll(async () => (await state())!.undos?.at(-1)?.noGit).toBe(true)
  await expect.poll(() => back().count()).toBe(0)
  await page.getByText('make a page for my shop', { exact: true }).last().hover()
  await page.locator('[data-task-request]').filter({ hasText: 'make a page for my shop' }).getByRole('button', { name: 'Delete this request and my replies to it' }).click()
  await page.getByRole('dialog').getByText('once I find Git for Windows again you can bring its work back').waitFor()
  await shot('delete-no-git')
  await page.getByRole('dialog').getByRole('button', { name: 'Cancel' }).click()
  await app.close()
  gitIs('normal')
  await start()
  await openProject('projects:open')
  await back().click()
  await expect.poll(has, { timeout: 15_000 }).toEqual([true, false])
  await expect.poll(() => back().count()).toBe(0)
})

it('the button goes as soon as a new task starts', async () => {
  await undo()
  await send('make an orders page', 4)
  expect(await back().count()).toBe(0)
})
