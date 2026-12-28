// The bugs of the audit of 23 December 2026 that show in the window: first the real renderer with a made-up window.rulz
// (as in audit-renderer.e2e.ts, built into a temp folder), then the built app for what needs its main process.
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import react from '@vitejs/plugin-react'
import { _electron as electron, type ElectronApplication, type Page } from 'playwright-core'
import { build } from 'vite'
import { afterAll, afterEach, beforeAll, expect, it } from 'vitest'
import { isBackgroundMode } from '../../src/main/backgroundMode'
import { firstWindow, windowArgs } from '../helpers/e2eWindow'
import { startMockRulz } from '../helpers/mockRulz'

const appRoot = resolve(__dirname, '../..')
const base = mkdtempSync(join(tmpdir(), 'rulz-agent-audit23-'))
const out = join(base, 'ui')
let app: ElectronApplication
let page: Page | undefined

// Opens one window per test. In background mode it is far off the screen and never takes the focus (see e2eWindow.ts).
const DRIVER = `const { app, BrowserWindow } = require('electron')
app.setPath('userData', require('path').join(__dirname, 'userData'))
app.on('window-all-closed', () => {})
globalThis.__newWindow = async (background) => {
  await app.whenReady()
  const win = new BrowserWindow({ width: 1400, height: 900, show: false, ...(background ? { x: -30000, y: -30000 } : {}) })
  if (background) win.showInactive()
  else win.show()
  win.loadURL('about:blank')
}
`

beforeAll(async () => {
  const { default: tailwindcss } = await import('@tailwindcss/vite')
  await build({
    root: join(appRoot, 'src/renderer'),
    configFile: false,
    base: './',
    logLevel: 'silent',
    resolve: { alias: { '@shared': join(appRoot, 'src/shared'), '@renderer': join(appRoot, 'src/renderer/src') } },
    plugins: [react(), tailwindcss(), { name: 'file-url', transformIndexHtml: (html) => html.replaceAll(' crossorigin', '') }],
    build: { outDir: out, emptyOutDir: true, minify: false }
  })
  writeFileSync(join(base, 'driver.cjs'), DRIVER)
  const electronPath = (await import('electron')).default as unknown as string
  app = await electron.launch({ executablePath: electronPath, args: [...windowArgs(), join(base, 'driver.cjs')], env: { ...process.env, ELECTRON_RENDERER_URL: '' } as Record<string, string> })
}, 120_000)

afterEach(async () => {
  await page?.close().catch(() => undefined)
  page = undefined
})

afterAll(async () => {
  await app?.close().catch(() => undefined)
  rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 })
})

/** Runs in the page before the app: answers its calls, keeps them in T.calls, and T.emit sends it events. */
const fake = (): void => {
  const w = globalThis as any
  const settings = { serverUrl: '', lastServerUrl: '', apiKey: '', model: 'm1', approval: 'balanced', projectsDir: 'C:\\P', maxSteps: 50, commandTimeoutMin: 10, theme: 'dark', firstRunDone: true, modelSampling: {}, instructions: '', remoteEnabled: false, keepThinkingOpen: false, reRecording: false, modelRental: false, modelCloud: false }
  const listeners: Record<string, ((p: any) => void)[]> = {}
  const task = (id: string, extra: any = {}) => ({ id, title: `Task ${id}`, startedAt: Date.now(), outcome: 'done', steps: [], files: [], snapshot: { kind: 'copy', id }, ...extra })
  const req = (id: string) => ({ kind: 'user', id: `u-${id}`, taskId: id, text: `Request ${id}`, at: Date.now() })
  const state = { project: { path: 'C:\\P\\A', name: 'A', lastOpened: 1 }, timeline: [req('t1')], tasks: [task('t1', { files: [{ path: 'a.txt', change: 'changed' }] })], running: false, prompt: null, notes: [], runCommand: null, memory: '', context: null }
  const other = { ...state, project: { path: 'C:\\P\\B', name: 'B', lastOpened: 2 }, timeline: [], tasks: [], memory: 'notes of B' }
  const load = (model: string) => ({ state: 'ready', config: { contextLength: model === 'm1' ? 11111 : 22222, gpuLayers: 'auto', flashAttention: 'auto', cacheTypeK: 'f16', cacheTypeV: 'f16', useDraft: false }, gpus: [], custom: true, hasDraft: false })
  const idleRun = { running: false, command: null, source: 'none', output: '' }
  const h: Record<string, (...a: any[]) => any> = {
    'settings:get': () => settings,
    'app:info': () => ({ version: '1', userData: '', platform: 'win32', gitInstalled: true }),
    'server:status': () => ({ status: 'connected', url: 'http://x', models: [{ id: 'm1', loaded: true }, { id: 'm2', loaded: false }] }),
    'settings:update': (p) => Object.assign(settings, p) && { ...settings },
    'projects:current': () => state,
    'run:state': () => idleRun,
    'queue:state': (p) => ({ projectPath: p, items: [], state: 'idle' }),
    'models:modes': () => null,
    'models:loadSettings': (m) => load(m),
    'tools:status': () => ({ configured: [], servers: [] }),
    'remote:status': () => ({ enabled: false, state: 'off', addresses: [], clients: [] }),
    'batch:state': () => ({ runs: [], activeId: null, stopping: null }),
    're:overview': () => { throw new Error('none') }
  }
  w.T = { h, calls: [] as any[], settings, state, other, task, req, load, idleRun, emit: (c: string, p: any) => (listeners[c] ?? []).forEach((f) => f(p)) }
  w.rulz = {
    invoke: async (c: string, ...a: any[]) => {
      w.T.calls.push([c, ...a])
      if (!h[c]) throw new Error('no handler ' + c)
      return structuredClone(await h[c](...a))
    },
    on: (c: string, f: any) => { (listeners[c] ??= []).push(f); return () => { listeners[c] = listeners[c].filter((x) => x !== f) } },
    pathForFile: () => ''
  }
}
/** The message box; it is called "Your answer" while a question waits. */
const box = (p: Page) => p.getByRole('textbox', { name: /^(What should I build or change\?|Your answer)$/ })
const open = async (setup?: () => void, ready = true): Promise<Page> => {
  const next = app.waitForEvent('window')
  await app.evaluate(async (_e, background) => (globalThis as any).__newWindow(background), isBackgroundMode())
  page = await next
  page.setDefaultTimeout(10_000)
  await page.addInitScript(fake)
  if (setup) await page.addInitScript(setup)
  await page.goto(pathToFileURL(join(out, 'index.html')).href)
  if (ready) await box(page).waitFor()
  return page
}
const calls = (p: Page, c: string): Promise<any[]> => p.evaluate((x) => (globalThis as any).T.calls.filter((k: any) => k[0] === x), c)

it('a reply with very deep nesting is shown as text and the window stays', async () => {
  const p = await open(() => {
    const T = (globalThis as any).T
    T.state.timeline.push({ kind: 'assistant', id: 'a1', taskId: 't1', text: '- '.repeat(5000) + 'x', at: 1 }, { kind: 'notice', id: 'n1', taskId: 't1', tone: 'info', text: '>'.repeat(3000), at: 2 })
  })
  await p.getByText('- - - - -').waitFor()
  await p.getByText('>>>>>').waitFor()
})

it('an error while drawing the window offers to load it again', async () => {
  const p = await open(() => { (globalThis as any).T.state.timeline = null }, false)
  const reload = p.getByRole('button', { name: 'Reload' })
  await reload.waitFor()
  await p.evaluate(() => { (globalThis as any).before = true })
  await reload.click()
  await p.waitForFunction(() => !(globalThis as any).before)
  await reload.waitFor()
})

it('settings changed on the phone show in the open Settings dialog', async () => {
  const p = await open()
  await p.getByRole('button', { name: 'Settings', exact: true }).click()
  const instructions = p.getByRole('textbox', { name: 'Instructions for every project' })
  await instructions.waitFor()
  await p.evaluate(() => { const T = (globalThis as any).T; T.emit('settings:changed', { ...T.settings, instructions: 'From the phone', theme: 'light' }) })
  await p.waitForFunction(() => !(globalThis as any).document.documentElement.classList.contains('dark'))
  expect(await instructions.inputValue()).toBe('From the phone')
  // An untouched box must not write its old text back.
  await instructions.focus()
  await p.keyboard.press('Escape')
  await instructions.waitFor({ state: 'detached' })
  expect(await calls(p, 'settings:update')).toEqual([])
})

it('a settings box typed in before takes over a change made on the phone, and does not undo it', async () => {
  const p = await open()
  await p.getByRole('button', { name: 'Settings', exact: true }).click()
  await p.getByRole('button', { name: 'Show details' }).click()
  const boxes = [
    ['instructions', p.getByRole('textbox', { name: 'Instructions for every project' })],
    ['serverUrl', p.getByPlaceholder('Find it automatically (ports 1234 and 1235)')],
    ['apiKey', p.getByPlaceholder('None', { exact: true })]
  ] as const
  for (const [key, field] of boxes) {
    await field.fill('mine')
    await field.blur()
    await p.waitForFunction((k) => (globalThis as any).T.settings[k] === 'mine', key)
    await p.evaluate((k) => { const T = (globalThis as any).T; T.settings[k] = 'phone'; T.emit('settings:changed', { ...T.settings }) }, key)
    await p.waitForTimeout(200)
    expect.soft(await field.inputValue()).toBe('phone')
    await field.focus()
    await field.blur()
    // Text still being typed stays, and is saved.
    await field.fill('mine again')
    await p.evaluate((k) => { const T = (globalThis as any).T; T.emit('settings:changed', { ...T.settings, [k]: 'phone 2' }) }, key)
    await p.waitForTimeout(200)
    expect.soft(await field.inputValue()).toBe('mine again')
    await field.blur()
    await p.waitForTimeout(200)
    expect.soft((await calls(p, 'settings:update')).map((c) => c[1]).filter((c) => key in c)).toEqual([{ [key]: 'mine' }, { [key]: 'mine again' }])
  }
})

it('text a settings box could not save stays, and is saved at the next try', async () => {
  const p = await open(() => {
    const T = (globalThis as any).T
    const save = T.h['settings:update']
    T.h['settings:update'] = (patch: any) => {
      if (!T.fixed) throw new Error('disk full')
      return save(patch)
    }
  })
  await p.getByRole('button', { name: 'Settings', exact: true }).click()
  const instructions = p.getByRole('textbox', { name: 'Instructions for every project' })
  await instructions.fill('mine')
  await instructions.blur()
  await p.getByText(/disk full/).waitFor()
  expect(await instructions.inputValue()).toBe('mine')
  await p.evaluate(() => { (globalThis as any).T.fixed = true })
  await instructions.focus()
  await instructions.blur()
  await p.waitForFunction(() => (globalThis as any).T.settings.instructions === 'mine')
})

it('switching projects takes the old conversation off the screen', async () => {
  const p = await open()
  const request = p.getByText('Request t1', { exact: true })
  await request.first().waitFor()
  const shown = await request.count()
  for (const [to, count] of [['other', 0], ['state', shown], ['other', 0], ['state', shown]] as const) {
    await p.evaluate((k) => { const T = (globalThis as any).T; T.emit('project:changed', T[k]) }, to)
    await p.waitForTimeout(300)
    expect(await request.count()).toBe(count)
  }
})

it('typed text stays with its project', async () => {
  const p = await open(() => {
    const T = (globalThis as any).T
    T.h['projects:close'] = () => undefined
    T.h['projects:recent'] = () => [T.state.project]
    T.h['projects:open'] = () => T.state
    T.h['task:start'] = () => undefined
  })
  await box(p).fill('Delete the login page')
  await p.evaluate(() => { const T = (globalThis as any).T; T.emit('project:changed', T.other) })
  await p.waitForTimeout(300)
  expect(await box(p).inputValue()).toBe('')
  await box(p).press('Enter')
  expect(await calls(p, 'task:start')).toEqual([])
  await p.evaluate(() => { const T = (globalThis as any).T; T.emit('project:changed', T.state) })
  await p.waitForTimeout(300)
  expect(await box(p).inputValue()).toBe('Delete the login page')
  await p.getByRole('button', { name: 'Back to your projects' }).click()
  await p.getByRole('button', { name: /C:\\P\\A/ }).click()
  await box(p).waitFor()
  expect(await box(p).inputValue()).toBe('Delete the login page')
  await box(p).press('Enter')
  await p.waitForTimeout(300)
  expect(await calls(p, 'task:start')).toEqual([['task:start', 'C:\\P\\A', 'Delete the login page']])
  expect(await box(p).inputValue()).toBe('')
})

it('a send that finishes after a switch clears only its own project\'s text', async () => {
  const p = await open(() => {
    const T = (globalThis as any).T
    T.h['task:start'] = () => new Promise((d) => { T.started = d })
  })
  await box(p).fill('For A')
  await box(p).press('Enter')
  await p.evaluate(() => { const T = (globalThis as any).T; T.emit('project:changed', T.other) })
  await box(p).fill('For A') // the same words, in the other project
  await p.evaluate(() => (globalThis as any).T.started())
  await p.waitForTimeout(300)
  expect(await box(p).inputValue()).toBe('For A')
  await p.evaluate(() => { const T = (globalThis as any).T; T.emit('project:changed', T.state) })
  await p.waitForTimeout(300)
  expect(await box(p).inputValue()).toBe('')
})

it('a note typed when a question comes is not sent as its answer until Enter is pressed again', async () => {
  const p = await open(() => {
    const T = (globalThis as any).T
    T.state.running = true
    T.h['task:answer'] = () => undefined
  })
  const ask = (id: string) => p.evaluate((q) => (globalThis as any).T.emit('agent:event', { type: 'prompt', projectPath: 'C:\\P\\A', prompt: { kind: 'question', id: q, question: `May I drop ${q}?` } }), id)
  await box(p).fill('Make the header blue')
  await ask('q1')
  await p.getByText('I asked you a question above').waitFor()
  await box(p).press('Enter')
  await p.getByText('read my question first').waitFor()
  expect(await calls(p, 'task:answer')).toEqual([])
  expect(await box(p).inputValue()).toBe('Make the header blue')
  await box(p).press('Enter')
  await p.waitForTimeout(200)
  // An answer typed after the question came goes at once.
  await ask('q2')
  await p.getByText('I asked you a question above').waitFor()
  await box(p).fill('Yes')
  await box(p).press('Enter')
  await p.waitForTimeout(200)
  expect((await calls(p, 'task:answer')).map((c) => [c[2], c[3].text])).toEqual([['q1', 'Make the header blue'], ['q2', 'Yes']])
})

it('a note held back by a question stays when that question is answered on the phone and another one comes', async () => {
  const p = await open(() => { (globalThis as any).T.state.running = true })
  const prompt = (q: string | null) => p.evaluate((id) => (globalThis as any).T.emit('agent:event', { type: 'prompt', projectPath: 'C:\\P\\A', prompt: id && { kind: 'question', id, question: `May I drop ${id}?` } }), q)
  await box(p).fill('a long note')
  await prompt('q1')
  const asked = p.getByText('I asked you a question above')
  await asked.waitFor()
  await box(p).press('Enter')
  await p.getByText('read my question first').waitFor()
  await prompt(null)
  await asked.waitFor({ state: 'detached' })
  await prompt('q2')
  await asked.waitFor()
  await p.waitForTimeout(200)
  expect(await box(p).inputValue()).toBe('a long note')
  // It is not an answer to the new question either, until Enter is pressed again.
  await box(p).press('Enter')
  await p.waitForTimeout(200)
  expect(await calls(p, 'task:answer')).toEqual([])
  expect(await box(p).inputValue()).toBe('a long note')
})

it('a practice task that failed with an error shows the error, not an empty answer', async () => {
  const p = await open(() => {
    const T = (globalThis as any).T
    const item = (taskId: string, extra: any) => ({ taskId, family: 'f', tier: 'easy', attempt: 1, status: 'no-answer', ...extra })
    const run = { id: 'b1', label: 'run one', createdAt: 1, finishedAt: 2, status: 'done', projectPath: 'C:\\P\\A', modelName: 'm1', kitDir: 'C:\\kit', record: false, options: { family: '', onlyUnsolved: false, maxTasks: 0, attempts: 1, minutesPerTask: 0, skills: false }, items: [item('k1', { error: 'The grader broke' }), item('k2', { status: 'wrong', answer: '7', expected: '8' })] }
    T.h['batch:state'] = () => ({ runs: [run], activeId: null, stopping: null })
    T.h['re:overview'] = () => ({ recording: false, sessions: [], goals: [], clonePieces: [], cloneLanguages: [''], practice: { kitDir: 'C:\\kit', tasks: [{ id: 'k1', family: 'f', tier: 'easy', prompt: 'x', binary: 'b', attempts: 0, solved: 0 }] } })
  })
  await p.getByRole('button', { name: 'Reverse engineering' }).click()
  await p.getByRole('button', { name: /^Practice/ }).click()
  await p.getByRole('button', { name: /run one/ }).first().click()
  await p.getByText('The grader broke').waitFor()
  expect(await p.getByText(/^answered /).allTextContents()).toEqual(['answered 7 · expected 8'])
})

it('notes being typed stay when the notes change on the phone, but not in another project', async () => {
  const p = await open(() => { (globalThis as any).T.state.memory = 'old notes' })
  await p.getByRole('button', { name: /notes|remember/i }).first().click()
  const notes = p.getByRole('textbox', { name: 'Things to always remember' })
  expect(await notes.inputValue()).toBe('old notes')
  await notes.fill('My ten minutes of notes')
  await p.evaluate(() => { const T = (globalThis as any).T; T.emit('project:changed', { ...T.state, memory: 'from phone' }) })
  await p.waitForTimeout(300)
  expect(await notes.inputValue()).toBe('My ten minutes of notes')
  await p.evaluate(() => { const T = (globalThis as any).T; T.emit('project:changed', T.other) })
  await p.waitForTimeout(300)
  expect(await notes.inputValue()).toBe('notes of B')
})

it('a project list that cannot be read says so and can be tried again', async () => {
  const p = await open(() => {
    const T = (globalThis as any).T
    T.h['projects:current'] = () => null
    T.h['projects:recent'] = () => {
      if (!T.fixed) throw new Error("Couldn't read recent-projects.json: EBUSY")
      return [T.state.project]
    }
    T.h['projects:forget'] = () => { throw new Error('EBUSY again') }
  }, false)
  await p.getByText(/I could not read your project list: .*EBUSY/).waitFor()
  expect(await p.getByText('No projects yet').count()).toBe(0)
  await p.evaluate(() => { (globalThis as any).T.fixed = true })
  await p.getByRole('button', { name: 'Try again' }).click()
  await p.getByRole('button', { name: /C:\\P\\A/ }).waitFor()
  await p.getByRole('button', { name: /^Remove from this list/ }).click()
  await p.getByText('EBUSY again').waitFor()
})

it('a failed start of the extra tools, "Show in folder" and "Open in browser" say why', async () => {
  const p = await open(() => {
    const T = (globalThis as any).T
    T.state.timeline.push({ kind: 'notice', id: 'n1', taskId: 't1', tone: 'ok', text: 'Zip is ready', reveal: 'C:\\P\\A\\a.zip', at: 2 })
    T.h['run:state'] = () => ({ running: true, command: 'x', source: 'none', output: 'ok', url: 'http://localhost:1' })
    T.h['tools:status'] = () => ({ configured: ['REA'], servers: [] })
    for (const [c, why] of [['tools:start', 'tools broke'], ['shell:showItem', 'folder gone'], ['shell:openUrl', 'no browser']]) T.h[c] = () => { throw new Error(why) }
  })
  await p.getByRole('button', { name: 'Show in folder' }).click()
  await p.getByText('folder gone').waitFor()
  await p.getByRole('button', { name: 'Open in browser' }).click()
  await p.getByText('no browser').waitFor()
  await p.getByRole('button', { name: 'Settings', exact: true }).click()
  await p.getByRole('button', { name: 'Start now' }).click()
  await p.getByText('tools broke').waitFor()
})

it('an example idea is added to typed text, and replaces only another idea', async () => {
  const p = await open(() => { const T = (globalThis as any).T; T.h['projects:current'] = () => T.other })
  const todo = 'Make a simple to-do list desktop app'
  const calc = 'Make a calculator website with big buttons'
  await p.getByRole('button', { name: todo }).click()
  expect(await box(p).inputValue()).toBe(todo)
  await p.getByRole('button', { name: calc }).click()
  expect(await box(p).inputValue()).toBe(calc)
  await box(p).fill('my long text')
  await p.getByRole('button', { name: todo }).click()
  expect(await box(p).inputValue()).toBe(`my long text\n${todo}`)
})

it('a Top K with a fraction is saved as a whole number', async () => {
  const p = await open()
  await p.getByRole('button', { name: 'Settings', exact: true }).click()
  await p.getByRole('button', { name: 'Model settings' }).click()
  const topK = p.getByRole('spinbutton', { name: 'Top K' })
  await topK.fill('40.5')
  await topK.blur()
  await p.waitForTimeout(300)
  expect(await p.evaluate(() => (globalThis as any).T.settings.modelSampling)).toEqual({ m1: { topK: 41 } })
  expect(await topK.inputValue()).toBe('41')
})

it('the built app shows settings changed outside its window, and comes back after its page crashed', async () => {
  const userData = join(base, 'built')
  mkdirSync(userData, { recursive: true })
  writeFileSync(join(userData, 'settings.json'), JSON.stringify({ firstRunDone: true, approval: 'careful', projectsDir: join(base, 'projects') }))
  const mock = await startMockRulz({ turns: () => ({ content: 'Done.' }) })
  const electronPath = (await import('electron')).default as unknown as string
  const built = await electron.launch({
    executablePath: electronPath,
    args: [...windowArgs(), appRoot],
    env: { ...process.env, RULZ_AGENT_USER_DATA: userData, RULZ_AGENT_CANDIDATES: mock.url, ELECTRON_RENDERER_URL: '' } as Record<string, string>
  })
  try {
    const p = await firstWindow(built)
    await p.getByText('Your projects').waitFor()
    // The same handler a phone's request goes through, called outside the window.
    await built.evaluate(({ ipcMain, BrowserWindow }) => {
      const win = BrowserWindow.getAllWindows()[0]
      return (ipcMain as any)._invokeHandlers.get('settings:update')({ sender: win.webContents, senderFrame: win.webContents.mainFrame }, { theme: 'light' })
    })
    await p.waitForFunction(() => !(globalThis as any).document.documentElement.classList.contains('dark'))
    const shown = (): Promise<boolean> =>
      built.evaluate(async ({ BrowserWindow }) => {
        const wc = BrowserWindow.getAllWindows()[0].webContents
        return !wc.isCrashed() && !wc.isLoading() && (await wc.executeJavaScript("document.body.innerText.includes('Your projects')"))
      })
    await built.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0].webContents.forcefullyCrashRenderer())
    await new Promise((r) => setTimeout(r, 500))
    await expect.poll(() => shown().catch(() => false), { timeout: 20_000 }).toBe(true)
  } finally {
    await built.close().catch(() => undefined)
    await mock.close()
  }
})
