import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { afterEach } from 'vitest'
import type { Answer, AppState, Job } from '@shared/types'
import type { WindowAsk } from '../../src/main/commands'
import { App, type AppDeps, type System } from '../../src/main/app'
import type { EngineSpec } from '../../src/main/engine/host'
import { Setup } from '../../src/main/wangp/pins'
import type { Run, RunResult } from '../../src/main/wangp/run'
import { placesFor } from '../../src/main/wangp/steps'

export const APP_DIR = resolve(__dirname, '../..')
export const ENGINE_CODE = join(APP_DIR, 'engine')
export const setup = new Setup(join(ENGINE_CODE, 'setup'))

const cleanUps: (() => unknown)[] = []
export const later = (run: () => unknown): void => void cleanUps.push(run)
afterEach(async () => {
  for (const run of cleanUps.splice(0).reverse()) await run()
})

export function tempFolder(): string {
  const folder = realpathSync.native(mkdtempSync(join(tmpdir(), 'rulz-upscaler-')))
  later(() => rmSync(folder, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }))
  return folder
}

export function put(path: string, content: string | Buffer = 'x'): string {
  mkdirSync(dirname(path), { recursive: true })
  writeFileSync(path, content)
  return path
}

export async function until<T>(look: () => T | null | undefined | false, ms = 10_000): Promise<T> {
  const end = Date.now() + ms
  for (;;) {
    const found = look()
    if (found) return found
    if (Date.now() > end) throw new Error(`Waited too long for: ${look}`)
    await new Promise((done) => setTimeout(done, 5))
  }
}

export const ran = (stdout = '', code: number | null = 0, more: Partial<RunResult> = {}): RunResult => ({
  code,
  stdout,
  lines: stdout.split('\n').filter(Boolean),
  error: null,
  timedOut: false,
  ...more
})

export const CARD = '0, GPU-aaaa, NVIDIA GeForce RTX 4090, 24564, 591.44, 8.9'
export const TRIED = '@rulz {"python":"3.11.14","torch":"2.10.0+cu130","cuda":"13.0","device":"NVIDIA GeForce RTX 4090","problem":null}'

/** A PC with these cards, where every other program works and says nothing. */
export const pcWith =
  (cards: string | null, other: Run = async (_c, args) => ran(args.includes('-c') ? TRIED : '')): Run =>
  async (command, args, options) =>
    /nvidia-smi/.test(command) ? (cards === null ? ran('', null, { error: new Error('not found') }) : ran(cards)) : other(command, args, options)

/** Starts tests/main/fake-engine.mjs in place of the engine. `how` can be changed for the next start. */
export const fakeEngine =
  (how: Record<string, unknown> = {}) =>
  (spec: EngineSpec): ReturnType<typeof spawn> =>
    spawn(process.execPath, [join(__dirname, 'fake-engine.mjs'), ...spec.args], {
      cwd: spec.cwd,
      env: { ...spec.env, FAKE_ENGINE: JSON.stringify(how) },
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true
    })

/** An engine folder in which the app's own WanGP is installed. */
export function installInto(engineDir: string, change: Record<string, unknown> = {}): string {
  const dir = setup.folderFor('40')
  const places = placesFor(engineDir, dir, setup.pins.uv.version)
  for (const file of setup.pins.wangp.files) put(join(places.root, file), file === 'wgp.py' ? `import os\nWanGP_version = "${setup.pins.wangp.version}"\n` : '{}')
  put(places.python)
  put(join(engineDir, 'state.json'), JSON.stringify({ dir, version: '24.11', commit: setup.pins.wangp.commit, generation: '40', device: 'NVIDIA GeForce RTX 4090', ...change }))
  return places.root
}

/** What a window does with a command from outside. undefined: it never answers. */
export type FakeWindow = (command: WindowAsk['command'], state: AppState) => Answer<unknown> | undefined | Promise<Answer<unknown> | undefined>
/** As little as main needs from the window's view of the project. */
export const fakeView: FakeWindow = (_command, { source }) =>
  source ? { ok: true, value: { frame: 31, file: { name: source.info.name }, boxes: source.project.boxes, problem: null } } : { ok: false, message: 'No video or picture is open. Open one first.' }

export interface TestApp {
  app: App
  /** Commands that went to the window, and what it does with them. null: there is no window. */
  toWindow: WindowAsk['command'][]
  window: { does: FakeWindow | null }
  root: string
  /** What went to the window. */
  sent: AppState[]
  /** Every state there was, also those that were too short to be sent. */
  seen: AppState[]
  /** Every use of Electron, in order: [what, argument]. */
  used: [string, unknown][]
  /** save: gets the suggested path. confirm: the answers to questions, in order; none is no. */
  answers: { save: ((start: string) => string | null) | null; confirm: boolean[]; file: string | null; folder: string | null; openPath: string; binWorks: boolean }
  how: Record<string, unknown>
  ended: Job[]
  state: () => AppState
  call: (name: string, ...args: unknown[]) => Promise<{ ok: boolean; value: unknown; message: string }>
  /** A command from outside. */
  command: (cmd: string, args?: Record<string, unknown>, only?: unknown) => Promise<{ ok: boolean; value: any; message: string; why?: string }>
}

export interface TestAppOptions {
  /** A folder that an app used before, or that the test filled. */
  root?: string
  /** Nothing is installed. */
  bare?: boolean
  how?: Record<string, unknown>
  settings?: Record<string, unknown>
  deps?: Partial<AppDeps>
}

export async function startApp(o: TestAppOptions = {}): Promise<TestApp> {
  const root = o.root ?? tempFolder()
  const engineDir = join(root, 'engine')
  if (!o.bare && !o.root) installInto(engineDir)
  const libraries = join(root, 'System32')
  for (const dll of ['vcruntime140_1.dll', 'msvcp140.dll']) put(join(libraries, dll))
  if (!o.root) put(join(root, 'data', 'settings.json'), JSON.stringify({ licences: { ltx: '2026-11-11', wangp: '2.0' }, ...o.settings }))

  const used: TestApp['used'] = []
  const answers: TestApp['answers'] = { save: null, confirm: [], file: null, folder: null, openPath: '', binWorks: true }
  const how = { ...o.how }
  const sent: AppState[] = []
  const ended: Job[] = []
  const toWindow: TestApp['toWindow'] = []
  const window: TestApp['window'] = { does: fakeView }
  const system: System = {
    pickFile: async (title) => (used.push(['pickFile', title]), answers.file),
    pickFolder: async (title) => (used.push(['pickFolder', title]), answers.folder),
    saveFile: async (_title, start) => (used.push(['saveFile', start]), answers.save?.(start) ?? null),
    confirm: async ({ message }) => (used.push(['confirm', message]), answers.confirm.shift() ?? false),
    openPath: async (path) => (used.push(['openPath', path]), answers.openPath),
    showInFolder: (path) => void used.push(['showInFolder', path]),
    trashItem: async (path) => {
      used.push(['trashItem', path])
      if (!answers.binWorks) throw new Error('in use')
      rmSync(path)
    },
    openLink: async (url) => void used.push(['openLink', url]),
    keepAwake: (reason, on) => void used.push(['keepAwake', `${reason} ${on}`])
  }
  const app = new App({
    version: '0.1.0',
    dataDir: join(root, 'data'),
    folders: { outputDir: join(root, 'out'), engineDir },
    engineCode: ENGINE_CODE,
    installDir: join(root, 'program'),
    system,
    run: pcWith(CARD),
    fetch: () => Promise.reject(new TypeError('no internet in tests')),
    send: (state) => void sent.push(state),
    sendCommand: ({ id, command }) => {
      const { does } = window
      if (!does) return false
      toWindow.push(command)
      // What the window knows is what was sent to it.
      const state = sent.at(-1) ?? app.store.get()
      void Promise.resolve(does(command, state)).then((a) => a && app.calls.commandDone(id, a))
      return true
    },
    quit: () => void used.push(['quit', null]),
    jobEnded: (job) => void ended.push(job),
    host: { spawn: (spec) => fakeEngine(how)(spec) },
    libraries,
    ...o.deps
  })
  const seen: AppState[] = []
  const update = app.store.update.bind(app.store)
  app.store.update = (change) => {
    update(change)
    seen.push(app.store.get())
  }
  later(() => app.shutdown())
  await app.begin()
  await app.calls.commandsReady()
  return {
    app,
    toWindow,
    window,
    root,
    sent,
    seen,
    used,
    answers,
    how,
    ended,
    state: () => app.store.get(),
    call: async (name, ...args) => (await app.calls[name](...args)) as { ok: boolean; value: unknown; message: string },
    command: async (cmd, args = {}, only) => (await app.commands.run({ cmd, args, only })) as { ok: boolean; value: any; message: string }
  }
}

/** Lets an engine that was started with `hold` answer. */
export const release = (a: TestApp): unknown => put(join(a.root, 'engine', 'work', 'go'))

/** A video that the fake engine takes for 240 frames with cuts at 0 and 120. The same name gives the same, unchanged file. */
export function clip(root: string, name = 'clip.mp4'): string {
  const path = join(root, 'clips', name)
  return existsSync(path) ? path : put(path, 'video')
}
