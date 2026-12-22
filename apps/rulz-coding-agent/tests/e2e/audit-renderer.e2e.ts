// The real renderer in Electron with a made-up window.rulz (no main process, no model): bugs of the audit of
// 22 December 2026 that only show with real focus, keys and React. Builds into a temp folder, so it needs no `npm run build`.
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import react from '@vitejs/plugin-react'
import { _electron as electron, type ElectronApplication, type Page } from 'playwright-core'
import { build } from 'vite'
import { afterAll, afterEach, beforeAll, expect, it } from 'vitest'
import { isBackgroundMode } from '../../src/main/backgroundMode'
import { windowArgs } from '../helpers/e2eWindow'

const appRoot = resolve(__dirname, '../..')
const base = mkdtempSync(join(tmpdir(), 'rulz-agent-renderer-'))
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
  w.T = { h, calls: [] as any[], settings, state, task, req, load, idleRun, emit: (c: string, p: any) => (listeners[c] ?? []).forEach((f) => f(p)) }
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
const open = async (setup?: () => void): Promise<Page> => {
  const next = app.waitForEvent('window')
  await app.evaluate(async (_e, background) => (globalThis as any).__newWindow(background), isBackgroundMode())
  page = await next
  page.setDefaultTimeout(10_000)
  await page.addInitScript(fake)
  if (setup) await page.addInitScript(setup)
  await page.goto(pathToFileURL(join(out, 'index.html')).href)
  await page.getByRole('textbox', { name: 'What should I build or change?' }).waitFor()
  return page
}
const calls = (p: Page, c: string): Promise<any[]> => p.evaluate((x) => (globalThis as any).T.calls.filter((k: any) => k[0] === x), c)

for (const how of ['Escape', 'outside', 'x']) {
  it(`Settings text is saved when the dialog is closed with ${how}`, async () => {
    const p = await open()
    await p.getByRole('button', { name: 'Settings', exact: true }).click()
    const box = p.getByRole('textbox', { name: 'Instructions for every project' })
    await box.click()
    await p.keyboard.type('Use big text')
    if (how === 'Escape') await p.keyboard.press('Escape')
    else if (how === 'outside') await p.mouse.click(20, 500)
    else await p.getByRole('button', { name: 'Close', exact: true }).click()
    await box.waitFor({ state: 'detached' })
    await p.waitForTimeout(300)
    expect(await calls(p, 'settings:update')).toEqual([['settings:update', { instructions: 'Use big text' }]])
  })
}

it('Run my app shows the "I don\'t know how" panel again after it was closed', async () => {
  const p = await open(() => {
    const T = (globalThis as any).T
    T.h['run:start'] = () => { const s = { ...T.idleRun, unknown: true }; T.emit('run:event', { type: 'state', projectPath: 'C:\\P\\A', state: s }); return s }
  })
  const text = p.getByText("I don't know how to start this app yet.")
  await p.getByRole('button', { name: 'Run my app' }).click()
  await text.waitFor()
  await p.getByRole('button', { name: 'Close', exact: true }).click()
  await text.waitFor({ state: 'detached' })
  await p.getByRole('button', { name: 'Run my app' }).click()
  await p.waitForTimeout(500)
  expect(await calls(p, 'run:start')).toHaveLength(2)
  expect(await text.count()).toBe(1)
})

it('an open diff stays on its own task when the next task starts', async () => {
  const p = await open(() => {
    const T = (globalThis as any).T
    T.h['files:diff'] = (_p: string, id: string, path: string) => ({ path, before: id === 't1' ? 'old line' : null, after: 'new line', binary: false, tooLarge: false })
  })
  await p.getByTitle('a.txt').click()
  await p.getByText('old line').waitFor()
  await p.evaluate(() => {
    const T = (globalThis as any).T
    T.emit('agent:event', { type: 'task-start', projectPath: 'C:\\P\\A', task: T.task('t2', { outcome: 'running', snapshot: undefined }), item: T.req('t2') })
  })
  await p.waitForTimeout(500)
  expect((await calls(p, 'files:diff')).map((c) => c[2])).toEqual(['t1'])
  expect(await p.getByText('old line').count()).toBe(1)
})

it('Esc in "Edit and run again" closes the editor and does not stop the running task', async () => {
  const p = await open(() => { (globalThis as any).T.h['task:stop'] = () => undefined })
  await p.getByText('Request t1').hover()
  await p.getByRole('button', { name: /^Edit and run again/ }).click()
  await p.evaluate(() => {
    const T = (globalThis as any).T
    T.emit('agent:event', { type: 'task-start', projectPath: 'C:\\P\\A', task: T.task('t2', { outcome: 'running' }), item: T.req('t2') })
  })
  await p.getByRole('textbox', { name: 'Edit your request' }).press('Escape')
  await p.waitForTimeout(200)
  expect(await p.getByRole('textbox', { name: 'Edit your request' }).count()).toBe(0)
  expect(await calls(p, 'task:stop')).toEqual([])
})

it('load settings saved for one model do not appear under the model picked meanwhile', async () => {
  const p = await open(() => {
    const T = (globalThis as any).T
    T.h['models:setLoadSettings'] = (m: string, c: any) => new Promise((d) => { T.done = () => d({ ...T.load(m), config: { ...T.load(m).config, ...c } }) })
  })
  await p.getByRole('button', { name: 'Settings', exact: true }).click()
  await p.getByRole('button', { name: 'Model settings' }).click()
  const ctx = p.getByRole('spinbutton', { name: 'Context length' })
  await ctx.fill('12000')
  await p.getByRole('button', { name: 'Save and restart model' }).click()
  await p.getByRole('dialog').getByRole('combobox').first().selectOption('m2')
  await p.waitForTimeout(400)
  expect(await ctx.inputValue()).toBe('22222')
  await p.evaluate(() => (globalThis as any).T.done())
  await p.waitForTimeout(400)
  expect(await ctx.inputValue()).toBe('22222')
})

it('the budget message of one model is not saved for another', async () => {
  const p = await open(() => {
    (globalThis as any).T.settings.modelSampling = { m1: { thinkingBudget: 1024, thinkingBudgetMessage: 'Answer now, m1' }, m2: { thinkingBudget: 2048 } }
  })
  await p.getByRole('button', { name: 'Settings', exact: true }).click()
  await p.getByRole('button', { name: 'Model settings' }).click()
  const msg = p.getByRole('textbox', { name: 'Budget message' })
  await msg.waitFor()
  await p.getByRole('dialog').getByRole('combobox').first().selectOption('m2')
  await p.waitForTimeout(300)
  const shown = await msg.inputValue()
  await msg.focus()
  await p.getByRole('spinbutton', { name: 'Top K' }).focus()
  await p.waitForTimeout(300)
  expect({ shown, saved: await p.evaluate(() => (globalThis as any).T.settings.modelSampling.m2) }).toEqual({ shown: '', saved: { thinkingBudget: 2048 } })
})

it('a second batch run asks again before it goes to a rental; counts follow the run', async () => {
  const p = await open(() => {
    const T = (globalThis as any).T
    T.h['server:status'] = () => ({ status: 'connected', url: 'http://x', models: [{ id: 'm1', loaded: true, rental: { id: 'r', label: 'box' } }] })
    T.settings.modelRental = true
    T.solved = 0
    T.h['re:overview'] = () => ({ recording: false, sessions: [], goals: [], clonePieces: [], cloneLanguages: [''], practice: { kitDir: 'C:\\kit', tasks: [{ id: 'k1', family: 'f', tier: 'easy', prompt: 'x', binary: 'b', attempts: T.solved, solved: T.solved }] } })
    T.h['batch:start'] = () => ({ runs: [T.run('running')], activeId: 'b1', stopping: null })
    T.run = (status: string) => ({ id: 'b1', label: '', createdAt: Date.now(), modelName: 'm1', status, rentalOk: true, options: { skills: false }, items: [{ taskId: 'k1', family: 'f', tier: 'easy', attempt: 1, status: status === 'done' ? 'solved' : 'running' }] })
  })
  await p.getByRole('button', { name: 'Reverse engineering' }).click()
  await p.getByRole('button', { name: /^Practice/ }).click()
  const yes = p.getByRole('switch', { name: 'Yes, run this batch on the rented computer' })
  await yes.click()
  await p.getByRole('button', { name: 'Start batch run' }).click()
  await p.getByText('Batch run is running').waitFor()
  await p.evaluate(() => { const T = (globalThis as any).T; T.solved = 1; T.emit('batch:changed', { runs: [T.run('done')], activeId: null, stopping: null }) })
  await yes.waitFor()
  await p.waitForTimeout(500)
  const got = { yes: await yes.getAttribute('aria-checked'), startOff: await p.getByRole('button', { name: 'Start batch run' }).isDisabled(), tile: await p.getByText(/\d\/1 solved/).textContent() }
  expect(got).toMatchObject({ yes: 'false', startOff: true, tile: expect.stringContaining('1/1 solved') })
})

it('a number and the budget message of Settings are saved when the dialog is closed with Escape', async () => {
  const p = await open(() => {
    ;(globalThis as any).T.settings.modelSampling = { m1: { thinkingBudget: 1024 } }
  })
  const settings = p.getByRole('button', { name: 'Settings', exact: true })
  await settings.click()
  await p.getByRole('button', { name: 'Model settings' }).click()
  const msg = p.getByRole('textbox', { name: 'Budget message' })
  await msg.fill('Time to answer.')
  await msg.press('Escape')
  await msg.waitFor({ state: 'detached' })
  await settings.click()
  await p.getByRole('button', { name: 'Show details' }).click()
  const steps = p.getByRole('dialog').getByRole('spinbutton').and(p.locator('[max="500"]'))
  await steps.fill('900') // out of range: only saved, as the highest allowed, when the box loses focus
  await steps.press('Escape')
  await steps.waitFor({ state: 'detached' })
  expect((await calls(p, 'settings:update')).map((c) => c[1])).toEqual([{ modelSampling: { m1: { thinkingBudget: 1024, thinkingBudgetMessage: 'Time to answer.' } } }, { maxSteps: 500 }])
})

it('the practice kit folder is saved when its dialog is closed with Escape', async () => {
  const p = await open(() => {
    const T = (globalThis as any).T
    T.h['re:overview'] = () => ({ recording: false, sessions: [], goals: [], clonePieces: [], cloneLanguages: [''], practice: { kitDir: 'C:\\kit', tasks: [] } })
    T.h['re:setKit'] = () => undefined
  })
  await p.getByRole('button', { name: 'Reverse engineering' }).click()
  await p.getByRole('button', { name: /^Practice/ }).click()
  const box = p.getByPlaceholder('C:\\path\\to\\practice kit')
  await box.fill('D:\\new kit')
  await box.press('Escape')
  await box.waitFor({ state: 'detached' })
  expect(await calls(p, 're:setKit')).toEqual([['re:setKit', 'D:\\new kit']])
})

it('Escape still closes only the dialog when no box has text to save', async () => {
  const p = await open()
  await p.getByRole('button', { name: 'Settings', exact: true }).click()
  await p.getByRole('dialog').waitFor()
  await p.keyboard.press('Escape')
  await p.getByRole('dialog').waitFor({ state: 'detached' })
  expect(await calls(p, 'settings:update')).toEqual([])
})

it('a failed save of load settings says so when another model is on screen by then', async () => {
  const p = await open(() => {
    const T = (globalThis as any).T
    T.h['models:setLoadSettings'] = () => new Promise((_ok, fail) => { T.fail = () => fail(new Error('out of memory')) })
  })
  await p.getByRole('button', { name: 'Settings', exact: true }).click()
  await p.getByRole('button', { name: 'Model settings' }).click()
  await p.getByRole('spinbutton', { name: 'Context length' }).fill('12000')
  await p.getByRole('button', { name: 'Save and restart model' }).click()
  await p.getByRole('dialog').getByRole('combobox').first().selectOption('m2')
  await p.evaluate(() => (globalThis as any).T.fail())
  await p.getByText('The load settings of m1 were not saved: out of memory').waitFor()
  expect(await p.getByRole('dialog').getByText('out of memory').count()).toBe(0)
})

it('the practice tab stays when the counts cannot be read again after a batch run', async () => {
  const p = await open(() => {
    const T = (globalThis as any).T
    T.h['re:overview'] = () => {
      if (T.down) throw new Error('LLM Suite is closed')
      return { recording: false, sessions: [], goals: [], clonePieces: [], cloneLanguages: [''], practice: { kitDir: 'C:\\kit', tasks: [{ id: 'k1', family: 'f', tier: 'easy', prompt: 'x', binary: 'b', attempts: 0, solved: 0 }] } }
    }
  })
  await p.getByRole('button', { name: 'Reverse engineering' }).click()
  await p.getByRole('button', { name: /^Practice/ }).click()
  await p.getByText('0/1 solved').waitFor()
  await p.evaluate(() => {
    const T = (globalThis as any).T
    T.down = true
    T.emit('batch:changed', { runs: [], activeId: null, stopping: null })
  })
  await p.waitForTimeout(300)
  expect(await p.getByText('0/1 solved').count()).toBe(1)
  await p.getByRole('button', { name: 'Refresh' }).click()
  await p.getByText('LLM Suite is closed').waitFor()
})
