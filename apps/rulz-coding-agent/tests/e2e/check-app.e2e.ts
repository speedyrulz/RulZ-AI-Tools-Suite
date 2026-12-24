// check_app in the real app: the mock model tries out a small real Electron app that lies in the project, with the
// question to the owner, no, yes, being asked again, a step that fails, Stop in the middle and quitting in the middle.
// This opens windows on the screen, also in background mode (RULZ_BACKGROUND): what is tried out is always visible,
// because the owner has to see what is being clicked. The app's own window stays out of the way as in every other test.
import { chmodSync, copyFileSync, existsSync, linkSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { _electron as electron, type ElectronApplication, type Page } from 'playwright-core'
import { afterAll, afterEach, beforeAll, expect, it } from 'vitest'
import type { RulzApi } from '@shared/ipc'
import { writeApp } from '../helpers/desktopApps'
import { firstWindow, windowArgs } from '../helpers/e2eWindow'
import { fakeToolConfig } from '../helpers/fakeTools'
import { startMockRulz, type MockRequest } from '../helpers/mockRulz'

const appRoot = resolve(__dirname, '../..')
const base = realpathSync.native(mkdtempSync(join(tmpdir(), 'rulz-agent-check-app-')))
const userData = join(base, 'userData')
const projectsDir = join(base, 'projects')
const root = join(projectsDir, 'Shopping')
const shots = join(appRoot, 'test-results')

let app: ElectronApplication
let page: Page
let mock: Awaited<ReturnType<typeof startMockRulz>>

/**
 * Electron in the project's own folder, where npm puts it (one outside is refused): hard links, or copies on another
 * drive. Chromium refuses to run as root with its sandbox on (this test in a container), so there it is a small script
 * that adds the switch for that.
 */
function installElectron(to: string): void {
  const real = realpathSync.native(process.env.REAL_ELECTRON ?? (createRequire(import.meta.url)('electron') as string))
  const dist = join(to, 'node_modules', 'electron', 'dist')
  if (process.platform === 'linux' && process.getuid?.() === 0) {
    mkdirSync(dist, { recursive: true })
    writeFileSync(join(dist, 'electron'), `#!/bin/sh\nexec '${real}' --no-sandbox "$@"\n`)
    chmodSync(join(dist, 'electron'), 0o755)
    return
  }
  const from = process.platform === 'darwin' ? resolve(dirname(real), '../../..') : dirname(real)
  const copy = (a: string, b: string): void => {
    mkdirSync(b, { recursive: true })
    for (const e of readdirSync(a, { withFileTypes: true })) {
      const [x, y] = [join(a, e.name), join(b, e.name)]
      if (e.isDirectory()) copy(x, y)
      else
        try {
          linkSync(x, y)
        } catch {
          copyFileSync(x, y)
        }
    }
  }
  copy(from, dist)
}

/** The tried-out app writes the number of its process in a file in the project. */
const seen = new Set<number>()
const pids = (): number[] => {
  const file = join(root, 'pids')
  if (existsSync(file)) for (const l of readFileSync(file, 'utf8').trim().split('\n')) seen.add(Number(l))
  return [...seen]
}
const alive = (pid: number): boolean => {
  try {
    process.kill(pid, 0)
    return process.platform !== 'linux' || !/^\d+ \(.*\) Z/.test(readFileSync(`/proc/${pid}/stat`, 'utf8'))
  } catch {
    return false
  }
}
const folders = (): string[] => readdirSync(realpathSync.native(tmpdir())).filter((f) => /^rulz-app-check-[0-9a-f]{32}$/.test(f))

const state = () => page.evaluate(() => (globalThis as unknown as { rulz: RulzApi }).rulz.invoke('projects:current'))
const lastTask = async () => (await state())!.tasks.at(-1)!
const send = async (text: string): Promise<void> => {
  await page.getByLabel('What should I build or change?').fill(text)
  await page.getByRole('button', { name: 'Send', exact: true }).click()
}
const ended = async (tasks: number): Promise<void> => {
  await expect.poll(async () => { const s = await state(); return !s!.running && s!.tasks.length }, { timeout: 60_000 }).toBe(tasks)
}
const question = () => page.getByRole('dialog', { name: 'Is this OK?' })
const answer = async (name: 'Allow' | 'Don’t allow'): Promise<void> => {
  await question().waitFor({ timeout: 30_000 })
  // The buttons take no press in the first moment.
  await page.waitForTimeout(800)
  await question().getByRole('button', { name, exact: true }).click()
  await question().waitFor({ state: 'hidden' })
}
/** The tool results the model has been sent. */
const told = (r: MockRequest): string[] => (r.body.messages ?? []).filter((m) => m.role === 'tool').map((m) => m.content)
const lastTold = (): string => told(mock.requests.at(-1)!).at(-1)!

const tryIt = (actions: unknown[], more: Record<string, unknown> = {}) => ({ name: 'check_app', args: { actions: JSON.stringify(actions), wait_seconds: 0, summary: 'Trying out the shopping list', ...more } })
const ADD = [{ do: 'type', target: 'New item', text: 'milk' }, { do: 'click', target: 'Add' }, { do: 'reload' }]

beforeAll(async () => {
  for (const d of [userData, projectsDir, shots]) mkdirSync(d, { recursive: true })
  writeApp(projectsDir, 'Shopping', {
    main: "app.whenReady().then(() => { win = open() })\nipcMain.handle('documents', () => app.getPath('documents'))\n",
    body:
      '<h1>Shopping list</h1><input placeholder="New item"><button id="add">Add</button><ul></ul>' +
      "<script>const show = () => { document.querySelector('ul').innerHTML = ''; for (const t of JSON.parse(localStorage.items || '[]')) { const li = document.createElement('li'); li.textContent = 'To buy: ' + t; document.querySelector('ul').append(li) } }\n" +
      "document.querySelector('#add').onclick = () => { localStorage.items = JSON.stringify([...JSON.parse(localStorage.items || '[]'), document.querySelector('input').value]); show() }\nshow()</script>"
  })
  writeFileSync(join(root, '.gitignore'), 'node_modules\n')
  installElectron(root)
  // Hands-off: the level that asks the least.
  writeFileSync(join(userData, 'settings.json'), JSON.stringify({ projectsDir, firstRunDone: true, approval: 'handsoff' }))
  mock = await startMockRulz({
    vision: true,
    turns: [
      { content: 'I will try it out.', toolCalls: [tryIt(ADD)] },
      { content: 'You did not allow it, so I could not try it out.' },
      { content: 'I will try it out.', toolCalls: [tryIt(ADD, { screenshot: true })] },
      { content: 'Now a button that is not there.', toolCalls: [tryIt([{ do: 'click', target: 'Remove' }, { do: 'click', target: 'Add' }])] },
      { content: 'Adding works. There is no way to remove an item yet.' },
      { content: 'Once more, slowly.', toolCalls: [tryIt([{ do: 'click', target: 'Add' }, { do: 'wait', seconds: 10 }, { do: 'wait', seconds: 10 }])] },
      { content: 'And again.', toolCalls: [tryIt([{ do: 'wait', seconds: 10 }, { do: 'wait', seconds: 10 }])] }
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
  await page.evaluate((path) => (globalThis as unknown as { rulz: RulzApi }).rulz.invoke('projects:open', path), root)
  await page.reload()
  await page.getByRole('button', { name: 'Run my app' }).waitFor()
})

afterEach(() => {
  expect(pids().filter(alive)).toEqual([])
  expect(folders()).toEqual([])
})

afterAll(async () => {
  await app?.close().catch(() => undefined)
  await mock?.close()
  rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 })
})

it('asks before the app opens, says what happens, and a no means it never starts', async () => {
  await page.setViewportSize({ width: 940, height: 760 })
  await send('try out my app')
  await question().waitFor({ timeout: 30_000 })
  await question().getByText('Open your app on the screen and click and type in it').waitFor()
  await question().getByText(/Found: .*your Documents folder.* The empty data folder does not protect everything/).waitFor()
  expect(await question().getByRole('button').allTextContents()).not.toContain('Allow for this task')
  await page.waitForTimeout(700)
  await page.screenshot({ path: join(shots, 'check-app-question-940.png') })
  await question().getByRole('button', { name: 'Show details' }).click()
  await question().getByText('2. click "Add"').waitFor()
  await page.screenshot({ path: join(shots, 'check-app-question-details-940.png') })
  const box = (await question().boundingBox())!
  expect(box.x).toBeGreaterThanOrEqual(0)
  expect(box.x + box.width).toBeLessThanOrEqual(940)
  await answer('Don’t allow')
  await ended(1)
  expect(pids()).toEqual([])
  expect((await lastTask()).steps[0]).toMatchObject({ tool: 'check_app', status: 'skipped' })
  expect(lastTold()).toMatch(/The owner did not allow this/)
})

it('tries it out after a yes, brings a picture back, and asks again for the next time', async () => {
  await send('try again')
  await answer('Allow')
  // The second one, whose first step fails.
  await answer('Allow')
  await ended(2)
  expect(pids()).toHaveLength(2)
  const [first, second] = told(mock.requests.at(-1)!).slice(-2)
  expect(first).toContain('1. type "milk" in field (text) "New item": done')
  expect(first).toContain('3. reload the window: done')
  expect(first).toContain('+ To buy: milk')
  expect(first).toContain('No errors in the app.')
  expect(first).toContain('Screenshot taken')
  expect(JSON.stringify(mock.requests.at(-2)!.body.messages)).toMatch(/data:image\/(?:png|jpeg);base64,.{500}/)
  expect(second).toMatch(/1\. click "Remove": failed: There is no button, link or field called "Remove" in the window/)
  expect(second).toContain('2. click "Add": not run')
  // Each time an empty data folder.
  expect(second).not.toContain('To buy: milk')
  const task = await lastTask()
  expect(task.steps.map((s) => s.status)).toEqual(['done', 'error'])
  expect(task.steps[0].output).toContain('2. click button "Add": worked')
  expect(task.steps[1].output).toContain('1. click "Remove": didn\'t work (There is no button, link or field called "Remove" in the window)')
  // What the app wrote into the project belongs to the task.
  expect(task.files.map((f) => f.path)).toEqual(['pids'])
  await page.setViewportSize({ width: 1200, height: 800 })
  for (const b of await page.getByRole('button', { name: /Trying out the shopping list/ }).all()) await b.click()
  await page.screenshot({ path: join(shots, 'check-app-steps.png') })
})

it('Stop in the middle ends the app, and only then the task; meanwhile "Run my app" waits', async () => {
  await send('slowly')
  await answer('Allow')
  await expect.poll(() => pids().filter(alive).length, { timeout: 30_000 }).toBe(1)
  await page.waitForTimeout(1500)
  await expect(page.evaluate((path) => (globalThis as unknown as { rulz: RulzApi }).rulz.invoke('run:start', path), root)).rejects.toThrow(/trying out your app right now/)
  await page.getByRole('button', { name: 'Stop', exact: true }).first().click()
  await ended(3)
  expect(pids().filter(alive)).toEqual([])
  expect(await lastTask()).toMatchObject({ outcome: 'stopped', steps: [{ status: 'skipped', output: expect.stringMatching(/^This was stopped before it was finished/) }] })
})

it('quitting in the middle ends the app too', async () => {
  await send('again')
  await answer('Allow')
  await expect.poll(() => pids().filter(alive).length, { timeout: 30_000 }).toBe(1)
  await page.waitForTimeout(1000)
  const started = Date.now()
  await app.close()
  expect(Date.now() - started).toBeLessThan(20_000)
  expect(pids().filter(alive)).toEqual([])
})
