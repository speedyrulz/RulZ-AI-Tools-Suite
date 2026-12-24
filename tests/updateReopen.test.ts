import { execFileSync, type ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { findApp } from '@shared/catalog'
import { readStatusAnswer, trayNames, type ProcInfo } from '@shared/running'
import type { InstalledInfo, JobState } from '@shared/types'
import {
  countRoots,
  FREE_WAIT_MS,
  missedOutcome,
  outsideTray,
  reopenOutcome,
  reopenQuestion,
  trayPortOf,
  whyNotClose,
  type CloseFacts,
  type ReopenEnd,
  type ReopenOutcome
} from '@shared/updateReopen'
import type { ProcessTools } from '../src/main/apps'
import { gitApply, gitPrepare, type GitTools } from '../src/main/gitVersions'
import { Reach } from '../src/main/reach'
import { Store } from '../src/main/store'
import { quitQuestion } from '../src/main/tray'

// The whole of "Update X and open it again" on a fake PC: its programs, trays, clock, git, downloads and setup programs are
// stand-ins, everything between them is the real code. The paths are Windows paths on a drive that does not exist, so
// that this runs on every system; whatever would touch such a path is replaced.

/** What happened, in order. */
let events: string[]
/** The programs of the fake PC, with their file names. */
interface Prog extends ProcInfo {
  name: string
}
let pcs: Prog[]
let clock: number
/** Things that happen by themselves at a time. */
let timeline: { at: number; run: () => void }[]
let hooks: Partial<Record<'download' | 'extract' | 'swap' | 'overlay' | 'setup' | 'step' | 'merge' | 'fetch' | 'launch' | 'status' | 'signal' | 'close', () => void | Promise<void>>>
let codes: { setup: number[]; step: number; merge: number; swapFails: boolean; downloadFails: boolean; overlayFails: boolean }
let git: { head: string; dirty: string | null; detached: boolean; version: string | null }
let missing: string[]
let children: EventEmitter[]
let gone: Set<string>

const pass = (ms: number): void => {
  const until = clock + ms
  for (;;) {
    const next = timeline.filter((t) => t.at <= until).sort((a, b) => a.at - b.at)[0]
    if (!next) break
    timeline = timeline.filter((t) => t !== next)
    clock = Math.max(clock, next.at)
    next.run()
  }
  clock = until
}
const later = (ms: number, run: () => void): void => void timeline.push({ at: clock + ms, run })
/** A program's command, its download and so on end when the job is cancelled, as the real ones do. */
async function doing(name: keyof typeof hooks, signal?: AbortSignal): Promise<void> {
  events.push(name)
  await hooks[name]?.()
  if (signal?.aborted) throw new Error('Cancelled')
}

vi.mock('electron', () => ({ shell: {}, app: { getPath: () => tmpdir() } }))
vi.mock('../src/main/process', async (original) => ({
  ...(await original<typeof import('../src/main/process')>()),
  launchDetached: vi.fn(() => {
    events.push('launch')
    const c = new EventEmitter()
    children.push(c)
    queueMicrotask(() => {
      c.emit('spawn')
      void hooks.launch?.()
    })
    return c as unknown as ChildProcess
  }),
  programsRunningFrom: vi.fn(async (dir: string) => inFolder([dir]).map((p) => p.name)),
  capture: vi.fn(async (_cmd: string, args: string[]) => {
    if (args[0] === '--version') return git.version
    const what = args.slice(2).join(' ')
    if (what.startsWith('status')) return git.dirty ?? ''
    if (what.startsWith('symbolic-ref')) return git.detached ? null : `refs/heads/${findApp(BROWSER)!.branch}`
    if (what === 'rev-parse HEAD') return git.head
    if (what === 'rev-parse --is-shallow-repository') return 'false'
    if (what.startsWith('rev-parse origin/')) return NEW
    return ''
  }),
  runCommand: vi.fn(async (run: string[], o: { signal?: AbortSignal } = {}) => {
    if (run[0] === 'git') {
      if (run[1] === 'fetch') await doing('fetch', o.signal)
      if (run[1] !== 'merge') return 0
      await doing('merge', o.signal)
      if (codes.merge === 0) git.head = run[3]
      return codes.merge
    }
    if (run[1] === '/S') {
      await doing('setup', o.signal)
      return codes.setup.shift() ?? 0
    }
    await doing('step', o.signal)
    return codes.step
  })
}))
vi.mock('../src/main/download', () => ({
  publishedSha256: vi.fn(async () => 'f'.repeat(64)),
  download: vi.fn(async (_url: string, _file: string, o: { signal?: AbortSignal }) => {
    await doing('download', o.signal)
    if (codes.downloadFails) throw new Error('The connection was lost')
  })
}))
vi.mock('../src/main/archive', async (original) => ({
  ...(await original<typeof import('../src/main/archive')>()),
  extractZip: vi.fn(async () => void (await doing('extract'))),
  flattenSingleFolder: vi.fn(async () => undefined),
  exists: vi.fn(async () => true),
  swapInto: vi.fn(async () => {
    await doing('swap')
    if (codes.swapFails) throw new Error('A file is in use')
  }),
  overlay: vi.fn(async () => {
    await doing('overlay')
    if (codes.overlayFails) throw new Error('The disk is full')
  })
}))
vi.mock('../src/main/requirements', async (original) => ({
  ...(await original<typeof import('../src/main/requirements')>()),
  missingRequirements: vi.fn(async () => missing),
  ensureRequirements: vi.fn(async () => void events.push('winget')),
  venvVersion: () => null
}))
vi.mock('../src/main/github', async (original) => ({
  ...(await original<typeof import('../src/main/github')>()),
  latestRelease: vi.fn(async (_repo: string, prefix: string) => releaseNow(prefix)),
  headCommit: vi.fn(async () => ({ sha: NEW, date: null, message: '' })),
  branchSha: vi.fn(async () => NEW),
  commitsSince: vi.fn(async () => 0)
}))
vi.mock('../src/main/shortcuts', async (original) => ({
  ...(await original<typeof import('../src/main/shortcuts')>()),
  foreignShortcutPaths: () => [],
  createShortcut: async () => undefined,
  removeShortcut: async () => undefined
}))

const { AppManager } = await import('../src/main/apps')
const { parseNamedRows } = await import('../src/main/process')
type Manager = InstanceType<typeof AppManager>

const OLD = 'a'.repeat(40)
const NEW = 'b'.repeat(40)
const BROWSER = 'rulz-trainer' // source, tray "RulZ AI Trainer" on 7870, watches a Fleet
const PLAIN = 'llm-trainer' // a browser app without a Fleet
const ZIP = 'image-grid'
const SETUP = 'llm-suite'
const BAT = 'pose-match' // a window app started by a .bat

let newest: string
function releaseNow(prefix: string): object {
  const assets = [`RulZ-Image-Grid-v${newest}-win64.zip`, `RulZ-LLM-Suite-Setup-${newest}.exe`].map((name) => ({ name, url: `https://x/${name}`, size: 1000 }))
  return { tag: `${prefix}${newest}`, name: '', date: null, body: '', url: '', assets }
}

const folder = (id: string): string => `D:\\Apps\\${id}`
function inFolder(dirs: string[]): Prog[] {
  return pcs.filter((p) => dirs.some((d) => p.path.toLowerCase().startsWith(`${d.toLowerCase()}\\`)))
}
function prog(pid: number, ppid: number, path: string, over: Partial<Prog> = {}): Prog {
  return { pid, ppid, path, cmd: path, window: false, created: '', name: path.split('\\').pop()!, ...over }
}

let trays: Map<string, 'ready' | 'old'>
let trayFails: boolean
/** What the app does when it is asked to close. */
let onAsk: 'close' | 'ignore' | (() => void)
let busy: string | null
let statusDown: boolean
/** The next listings fail. */
let listFails: boolean
/** Every way the app was asked or made to end. */
let modes: string[]

const mutexOf = (id: string, port: number): string => trayNames(findApp(id)!.webui!.trayName, port).mutex
/** A browser app as Windows shows it: each Python of the environment starts the PC's own one, outside the folder. */
function openBrowserApp(id = BROWSER, port = 7870, first = 10): void {
  const dir = folder(id)
  pcs.push(
    prog(first, 1, `${dir}\\venv\\Scripts\\pythonw.exe`, { cmd: `"${dir}\\venv\\Scripts\\pythonw.exe" rulz_tray.py --name "X" --port ${port} -- venv\\Scripts\\python.exe app.py --port 9` }),
    prog(first + 1, first, 'C:\\Python\\pythonw.exe'),
    prog(first + 2, first + 1, `${dir}\\venv\\Scripts\\python.exe`, { cmd: 'python.exe app.py' }),
    prog(first + 3, first + 2, 'C:\\Python\\python.exe')
  )
  trays.set(mutexOf(id, port), 'ready')
}
function closeAll(id: string): void {
  const dir = folder(id)
  const ids = new Set(inFolder([dir]).map((p) => p.pid))
  pcs = pcs.filter((p) => !ids.has(p.pid) && !ids.has(p.ppid))
  if (findApp(id)!.webui) trays.clear()
  // The program the launcher itself started ends with it.
  for (const c of children) c.emit('exit', 0)
}
const exeOf = (id: string): string => `${folder(id)}\\${findApp(id)!.launch.target}`
function openWindowApp(id: string, pid = 20): void {
  pcs.push(prog(pid, 1, id === BAT ? `${folder(id)}\\.venv\\Scripts\\pythonw.exe` : exeOf(id), { window: true }))
}
const open = (id: string): void => (findApp(id)!.webui ? openBrowserApp(id, findApp(id)!.webui!.port) : openWindowApp(id))

function ask(id: string): 'signalled' {
  if (onAsk === 'close') closeAll(id)
  else if (onAsk !== 'ignore') onAsk()
  return 'signalled'
}

let current: string
const tools: ProcessTools = {
  list: async (dirs) => (listFails ? null : inFolder(dirs)),
  all: async () => (listFails ? null : pcs.map(({ pid, ppid, created, name }) => ({ pid, ppid, created, name }))),
  act: async (items) => {
    for (const i of items) modes.push(i.mode)
    events.push('close')
    await hooks.close?.()
    ask(current)
    return items.map((i) => ({ pid: i.pid, status: 'done' as const }))
  },
  realpath: (p) => p,
  trays: async (names) => (trayFails ? null : names.map((n) => trays.get(n.mutex) ?? 'gone')),
  signal: async () => {
    modes.push('signal')
    events.push('close')
    await hooks.signal?.()
    return ask(current)
  },
  status: async () => {
    await hooks.status?.()
    return statusDown ? null : readStatusAnswer(200, JSON.stringify({ busy: busy !== null, ...(busy ? { what: busy } : {}) }))
  },
  readSettings: async () => null,
  sleep: async (ms) => {
    pass(ms)
    await new Promise((resolve) => setImmediate(resolve))
  }
}

let dir: string
let store: Store
let jobs: JobState[]
let outcomes: ReopenOutcome[]
let notices: string[]
let m: Manager
let workflow: string | null

async function make(): Promise<Manager> {
  return new AppManager({
    store,
    catalogDir: join(dir, 'catalog'),
    downloadsDir: join(dir, 'downloads'),
    iconsDir: join(dir, 'icons'),
    emitApps: () => undefined,
    emitJob: (j) => {
      if (jobs.at(-1)?.phase !== j.phase) events.push(`(${j.phase})`)
      jobs.push(j)
    },
    emitLog: () => undefined,
    emitReopened: (o) => outcomes.push(o),
    onClosedEarly: (id) => notices.push(id),
    workflowBlocks: async () => workflow,
    reach: new Reach({
      stat: async (p) => {
        if (gone.has(p.replace(/\//g, '\\'))) throw Object.assign(new Error('gone'), { code: 'ENOENT' })
      },
      realpath: async (p) => p,
      statfs: async () => ({ bavail: 1e9, bsize: 4096 })
    }),
    procs: tools
  })
}

async function install(id: string, over: Partial<InstalledInfo> = {}): Promise<void> {
  const source = findApp(id)!.install.kind === 'source'
  await store.setInstalled(id, {
    dir: folder(id),
    launchPath: exeOf(id),
    launchArgs: [],
    version: source ? OLD : 'v1.0.0',
    method: source ? 'git' : findApp(id)!.install.kind === 'zip' ? 'zip' : 'installer',
    managed: true,
    installedAt: '2026-12-01T00:00:00.000Z',
    shortcuts: { desktop: null, startMenu: null },
    components: [],
    needsSetup: false,
    ...over
  })
  await m.refreshLatest(true)
}

/** The app is installed and open, the question asked; returns its id. */
async function question(id: string): Promise<string> {
  current = id
  // What an earlier start of this test would still do.
  timeline = []
  await install(id)
  open(id)
  const i = await m.reopenInfo(id)
  expect(i.refusal).toBeNull()
  expect(i.stop?.canForce).toBe(false)
  events = []
  expect(modes).not.toContain('kill')
  modes = []
  return i.stop!.confirmId!
}
async function until(what: () => boolean): Promise<void> {
  const start = Date.now()
  while (Date.now() - start < 4000 && !what()) await new Promise((resolve) => setImmediate(resolve))
  expect(what()).toBe(true)
}
/** The whole job, to its one message. */
async function run(id: string): Promise<ReopenOutcome> {
  const confirmId = await question(id)
  await m.updateReopen(id, confirmId, true)
  return ended()
}
async function ended(): Promise<ReopenOutcome> {
  await until(() => outcomes.length > 0)
  return outcomes[0]
}
/** What was done to the app, without the job's phases. */
const done = (): string[] => events.filter((e) => !e.startsWith('('))
const reopens = (id: string, ms = 2000): void => {
  hooks.launch = () => later(ms, () => open(id))
}

beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), 'rulz-reopen-'))
  events = []
  pcs = [prog(1, 0, 'C:\\Windows\\explorer.exe')]
  clock = 1_000_000
  timeline = []
  hooks = {}
  codes = { setup: [], step: 0, merge: 0, swapFails: false, downloadFails: false, overlayFails: false }
  git = { head: OLD, dirty: null, detached: false, version: 'git version 2' }
  missing = []
  children = []
  gone = new Set()
  trays = new Map()
  trayFails = false
  onAsk = 'close'
  busy = null
  statusDown = false
  listFails = false
  modes = []
  newest = '1.1.0'
  jobs = []
  outcomes = []
  notices = []
  workflow = null
  vi.spyOn(performance, 'now').mockImplementation(() => clock)
  store = new Store(join(dir, 'data'))
  await store.init()
  m = await make()
})
afterEach(async () => {
  // In every test: the app is only ever asked, nothing is ended by force and nothing is installed with winget.
  expect(modes).not.toContain('kill')
  expect(events).not.toContain('winget')
  vi.restoreAllMocks()
  await rm(dir, { recursive: true, force: true })
})

describe('closes, updates and opens again, in this order', () => {
  it('a browser app from git: everything is fetched while it is open', async () => {
    reopens(BROWSER)
    const o = await run(BROWSER)
    expect(events).toEqual(['(resolving)', 'fetch', '(closing)', 'close', '(installing)', 'merge', '(setup)', 'step', '(shortcuts)', '(opening)', 'launch', '(done)'])
    expect(o).toEqual({ appId: BROWSER, level: 'success', text: 'RulZ AI Trainer was updated and opened again.' })
    expect(store.getInstalled(BROWSER)).toMatchObject({ version: NEW, needsSetup: false })
    expect(jobs.every((j) => j.reopen && j.action === 'update')).toBe(true)
    expect(jobs.map((j) => j.label)).toEqual(expect.arrayContaining(['Closing RulZ AI Trainer…', 'Opening RulZ AI Trainer…']))
  })

  it('a browser app from the source archive', async () => {
    gone.add(`${folder(PLAIN)}\\.git`)
    reopens(PLAIN)
    const o = await run(PLAIN)
    expect(done().slice(0, 4)).toEqual(['close', 'download', 'extract', 'overlay'])
    expect(done().at(-1)).toBe('launch')
    expect(o.level).toBe('success')
  })

  it('a portable app', async () => {
    reopens(ZIP)
    const o = await run(ZIP)
    expect(done()).toEqual(['close', 'download', 'extract', 'swap', 'launch'])
    expect(o.level).toBe('success')
    expect(store.getInstalled(ZIP)!.version).toBe('v1.1.0')
  })

  it('an app with a setup program, also when that one crashes once', async () => {
    codes.setup = [0xc0000005]
    reopens(SETUP)
    const o = await run(SETUP)
    expect(done()).toEqual(['close', 'download', 'setup', 'setup', 'launch'])
    expect(o.level).toBe('success')
  })

  it('a window app that starts from a batch file', async () => {
    reopens(BAT)
    const o = await run(BAT)
    expect(done()).toEqual(['fetch', 'close', 'merge', 'step', 'launch'])
    expect(o.level).toBe('success')
  })

  it('sends one message, after the job, and forgets the question', async () => {
    reopens(ZIP)
    const confirmId = await question(ZIP)
    let phase: string | undefined
    const push = outcomes.push.bind(outcomes)
    outcomes.push = (o) => {
      phase = jobs.at(-1)?.phase
      expect(m.hasActiveJobs()).toBe(false)
      return push(o)
    }
    await m.updateReopen(ZIP, confirmId, true)
    await ended()
    expect(phase).toBe('done')
    expect(outcomes).toHaveLength(1)
    await expect(m.updateReopen(ZIP, confirmId, true)).rejects.toThrow(/Click Update again/)
  })
})

describe('what is refused before anything is closed', () => {
  const refusal = async (id: string): Promise<string> => {
    current = id
    const i = await m.reopenInfo(id)
    expect(i.stop).toBeNull()
    expect(modes).toEqual([])
    return i.refusal!
  }
  const setup = async (id: string, over: Partial<InstalledInfo> = {}): Promise<void> => {
    await install(id, over)
    open(id)
  }

  it('a job that runs in the app', async () => {
    await setup(BROWSER)
    busy = 'training'
    expect(await refusal(BROWSER)).toBe('A job is running in RulZ AI Trainer: training. Update it when the job is done.')
  })
  it('an app that does not say whether a job runs', async () => {
    await setup(BROWSER)
    statusDown = true
    expect(await refusal(BROWSER)).toMatch(/didn't say whether a job is running.*Close RulZ AI Trainer yourself, then click Update/)
  })
  it('a tray that is too old, none, one that can not be looked at, two of them', async () => {
    await setup(BROWSER)
    trays.set(mutexOf(BROWSER, 7870), 'old')
    expect(await refusal(BROWSER)).toMatch(/can't be asked to quit/)
    trays.clear()
    expect(await refusal(BROWSER)).toMatch(/isn't running under its tray icon/)
    trayFails = true
    expect(await refusal(BROWSER)).toMatch(/Couldn't check/)
    trayFails = false
    trays.set(mutexOf(BROWSER, 7870), 'ready')
    openBrowserApp(BROWSER, 7871, 40)
    expect(await refusal(BROWSER)).toMatch(/runs more than once/)
  })
  it('a tray of a copy in another folder', async () => {
    await setup(BROWSER)
    pcs = pcs.map((p) => ({ ...p, cmd: p.cmd.replace('rulz_tray.py', 'other.py') }))
    expect(await refusal(BROWSER)).toMatch(/belongs to a copy of RulZ AI Trainer in another folder/)
  })
  it('a training run that an earlier WebUI left behind: the tray would not end it', async () => {
    await setup(BROWSER)
    pcs.push(prog(90, 77, `${folder(BROWSER)}\\venv\\Scripts\\python.exe`, { cmd: 'python.exe train.py' }))
    expect(await refusal(BROWSER)).toMatch(/would go on running: python\.exe/)
  })
  it('a second copy, another program in the folder, and an app with no window', async () => {
    await setup(ZIP)
    openWindowApp(ZIP, 21)
    expect(await refusal(ZIP)).toMatch(/open more than once/)
    pcs = pcs.filter((p) => p.pid !== 21)
    pcs.push(prog(22, 1, `${folder(ZIP)}\\helper.exe`))
    expect(await refusal(ZIP)).toMatch(/would go on running: helper\.exe/)
    pcs = pcs.filter((p) => p.pid !== 22).map((p) => ({ ...p, window: false }))
    expect(await refusal(ZIP)).toMatch(/has no window/)
  })
  it('a program that the first one started is no second copy', () => {
    expect(countRoots([prog(1, 0, 'a'), prog(2, 1, 'a'), prog(3, 2, 'a')])).toBe(1)
  })
  it('a program of the same name elsewhere, which the setup program would end too', async () => {
    await setup(SETUP)
    pcs.push(prog(60, 1, `E:\\Portable\\${findApp(SETUP)!.launch.target}`))
    expect(await refusal(SETUP)).toMatch(/Another copy of RulZ LLM Suite is open/)
  })
  it('a listing that fails', async () => {
    await setup(ZIP)
    listFails = true
    expect(await refusal(ZIP)).toBeTruthy()
    current = BROWSER
    listFails = false
    await setup(BROWSER)
    listFails = true
    expect(await refusal(BROWSER)).toMatch(/can't tell what runs/)
  })
  it('held, a workflow, unfinished setup, prerequisites, local changes, nothing newer', async () => {
    await setup(BROWSER, { held: true })
    expect(await refusal(BROWSER)).toMatch(/is held/)
    await install(BROWSER, { needsSetup: true })
    expect(await refusal(BROWSER)).toMatch(/Finish setup/)
    await install(BROWSER)
    workflow = 'A workflow uses RulZ AI Trainer.'
    expect(await refusal(BROWSER)).toMatch(/workflow/)
    workflow = null
    missing = ['python']
    expect(await refusal(BROWSER)).toMatch(/needed first\. Close RulZ AI Trainer yourself/)
    missing = []
    git.dirty = ' M app.py'
    expect(await refusal(BROWSER)).toMatch(/Or close RulZ AI Trainer yourself, then click Update/)
    git.dirty = null
    git.detached = true
    expect(await refusal(BROWSER)).toMatch(/Or close/)
    git.detached = false
    git.version = null
    expect(await refusal(BROWSER)).toBe("Git didn't answer, and RulZ AI Trainer was installed with it. Close RulZ AI Trainer yourself, then click Update.")
    git.version = 'git version 2'
    await install(BROWSER, { version: NEW })
    expect(await refusal(BROWSER)).toMatch(/no newer version/)
  })
  it('an app that is not running gets the plain update', async () => {
    await install(ZIP)
    expect(await m.reopenInfo(ZIP)).toMatchObject({ notRunning: true, refusal: null, stop: null })
  })
  it('says which port it comes back on', async () => {
    await install(BROWSER)
    openBrowserApp(BROWSER, 7999)
    const i = await m.reopenInfo(BROWSER)
    expect(i.port).toEqual({ now: 7999, next: 7870 })
    expect(reopenQuestion(findApp(BROWSER)!, i, null).notes[1]).toMatch(/port 7999 now.*on port 7870/)
  })
})

describe('the click', () => {
  it('needs the tick for an app with a window, in the main process too', async () => {
    const id = await question(ZIP)
    await expect(m.updateReopen(ZIP, id, false)).rejects.toThrow('Tick "I saved my work" first.')
    expect(m.hasActiveJobs()).toBe(false)
  })
  it('does not need it for a browser app', async () => {
    const id = await question(BROWSER)
    reopens(BROWSER)
    await m.updateReopen(BROWSER, id, false)
    expect((await ended()).level).toBe('success')
  })
  it('refuses a wrong id, none, one of the Stop dialog and one older than two minutes', async () => {
    const id = await question(ZIP)
    const stop = (await m.stopInfo(ZIP)).confirmId!
    for (const wrong of ['nope', null, stop]) await expect(m.updateReopen(ZIP, wrong, true)).rejects.toThrow(/was not closed\. Click Update again/)
    clock += 120_001
    await expect(m.updateReopen(ZIP, id, true)).rejects.toThrow(/was not closed\. Click Update again/)
    expect(events).toEqual([])
  })
  it('counts once when clicked twice', async () => {
    const id = await question(ZIP)
    reopens(ZIP)
    const clicks = await Promise.allSettled([m.updateReopen(ZIP, id, true), m.updateReopen(ZIP, id, true)])
    expect(clicks.map((c) => c.status).sort()).toEqual(['fulfilled', 'rejected'])
    await ended()
    expect(done().filter((e) => e === 'close')).toHaveLength(1)
  })
  it('leaves the app open when a job started in it since the question', async () => {
    const id = await question(BROWSER)
    hooks.fetch = () => void (busy = 'training')
    await m.updateReopen(BROWSER, id, false)
    expect((await ended()).text).toBe('RulZ AI Trainer was not updated: A job is running in RulZ AI Trainer: training. Update it when the job is done.')
    expect(modes).toEqual([])
  })
  it('leaves the app open when the question ran out while the update was looked up, or another copy came', async () => {
    const id = await question(BROWSER)
    hooks.fetch = () => pass(121_000)
    await m.updateReopen(BROWSER, id, false)
    expect((await ended()).text).toMatch(/Click Update again/)
    expect(modes).toEqual([])
    outcomes = []
    hooks = {}
    const zip = await question(ZIP)
    openWindowApp(ZIP, 21)
    await m.updateReopen(ZIP, zip, true)
    expect((await ended()).text).toMatch(/open more than once/)
    expect(modes).toEqual([])
  })
  it('leaves the app open when the update can not be had', async () => {
    const id = await question(ZIP)
    newest = '1.0.0'
    await m.updateReopen(ZIP, id, true)
    expect((await ended()).text).toMatch(/no newer version/)
    expect(done()).toEqual([])
    expect(jobs.at(-1)).toMatchObject({ phase: 'error', reopen: true })
  })
})

describe('the app does not close', () => {
  it('a window app: not forced, not updated, and told', async () => {
    onAsk = 'ignore'
    const o = await run(ZIP)
    expect(done()).toEqual(['close'])
    expect(modes).toEqual(['close'])
    expect(o.level).toBe('warning')
    expect(o.text).toMatch(/^RulZ Image Grid was not updated: RulZ Image Grid didn't close\. .*still run in its tray.*It may still close later by itself\.$/)
    expect(store.getInstalled(ZIP)!.version).toBe('v1.0.0')
  })
  it('its question is good for nothing afterwards, also not for a Force stop', async () => {
    onAsk = 'ignore'
    const id = await question(ZIP)
    await m.updateReopen(ZIP, id, true)
    await ended()
    expect((await m.stop(ZIP, true, id)).needsConfirm).toBeTruthy()
    await expect(m.updateReopen(ZIP, id, true)).rejects.toThrow(/Click Update again/)
    expect(modes).toEqual(['close'])
  })
  it('a browser app whose tray waits for an answer', async () => {
    onAsk = 'ignore'
    const o = await run(BROWSER)
    expect(done()).toEqual(['fetch', 'close'])
    expect(o.text).toMatch(/may be asking you something.*may still close later/)
  })
  it('it is not known whether it closed', async () => {
    onAsk = () => void (listFails = true)
    const o = await run(ZIP)
    expect(done()).toEqual(['close'])
    expect(o.text).toMatch(/can't be told whether it closed, so it was not opened again/)
  })
  it('a program that holds the folder a moment longer is waited for', async () => {
    reopens(BROWSER)
    onAsk = () => {
      trays.clear()
      later(FREE_WAIT_MS - 3000, () => closeAll(BROWSER))
    }
    expect((await run(BROWSER)).level).toBe('success')
  })
  it('the stop fails after the app closed: a fresh look decides, and it is opened again', async () => {
    const id = await question(BROWSER)
    reopens(BROWSER)
    const stop = m.stop.bind(m)
    vi.spyOn(m, 'stop').mockImplementation(async (...a) => {
      await stop(...a)
      throw new Error('Something broke')
    })
    await m.updateReopen(BROWSER, id, false)
    expect((await ended()).level).toBe('success')
    expect(vi.mocked(m.stop).mock.calls).toEqual([[BROWSER, false, id]])
  })
})

describe('Cancel', () => {
  const cancelAt = (id: string, hook: keyof typeof hooks): void => {
    hooks[hook] = () => m.cancel(id)
  }
  it('while it is looked up: nothing is closed', async () => {
    cancelAt(BROWSER, 'fetch')
    const o = await run(BROWSER)
    expect(done()).toEqual(['fetch'])
    expect(o).toMatchObject({ level: 'info', text: 'The update of RulZ AI Trainer was cancelled. It was not closed.' })
  })
  it('while it closes: opened again once it has closed', async () => {
    reopens(ZIP)
    cancelAt(ZIP, 'close')
    const o = await run(ZIP)
    expect(done()).toEqual(['close', 'launch'])
    expect(jobs.map((j) => j.label)).toContain('Cancelling, waiting for RulZ Image Grid…')
    expect(o).toMatchObject({ level: 'info', text: 'The update of RulZ Image Grid was cancelled. It was opened again.' })
    expect(jobs.at(-1)!.phase).toBe('cancelled')
  })
  it('while it closes, and it does not', async () => {
    onAsk = 'ignore'
    cancelAt(ZIP, 'close')
    const o = await run(ZIP)
    expect(done()).toEqual(['close'])
    expect(o.text).toMatch(/cancelled\. It was already asked to close, and may still close later/)
  })
  it.each(['download', 'extract'] as const)('during the %s: opened again, the files untouched', async (hook) => {
    reopens(ZIP)
    cancelAt(ZIP, hook)
    const o = await run(ZIP)
    expect(done()).not.toContain('swap')
    expect(done().at(-1)).toBe('launch')
    expect(o.text).toMatch(/cancelled\. It was opened again/)
    expect(store.getInstalled(ZIP)!.version).toBe('v1.0.0')
  })
  it('during the setup program or a setup step: not certain, so not opened', async () => {
    cancelAt(SETUP, 'setup')
    let o = await run(SETUP)
    expect(done()).toEqual(['close', 'download', 'setup'])
    expect(o.text).toMatch(/cancelled while its files were being changed, so it was not opened again\. Click Update again/)
    outcomes = []
    cancelAt(BROWSER, 'step')
    o = await run(BROWSER)
    expect(done()).toEqual(['fetch', 'close', 'merge', 'step'])
    expect(o.text).toMatch(/Click Finish setup.*Nothing is watching your Fleet until you open it\.$/)
  })
  it('after the files are in place: too late, the app opens', async () => {
    reopens(ZIP)
    cancelAt(ZIP, 'swap')
    const o = await run(ZIP)
    expect(done().at(-1)).toBe('launch')
    expect(o.level).toBe('success')
    expect(jobs.at(-1)!.phase).toBe('done')
  })
  it('while it opens: the app stays open', async () => {
    hooks.launch = () => {
      m.cancel(ZIP)
      later(500, () => open(ZIP))
    }
    const o = await run(ZIP)
    expect(modes).toEqual(['close'])
    expect(o.level).toBe('success')
  })
  it('while it opens again after a failure: the job still says why it failed', async () => {
    codes.downloadFails = true
    hooks.launch = () => {
      m.cancel(ZIP)
      later(500, () => open(ZIP))
    }
    const o = await run(ZIP)
    expect(o.text).toMatch(/not updated: The connection was lost\. It was opened again/)
    expect(jobs.at(-1)).toMatchObject({ phase: 'error', error: 'The connection was lost' })
  })
})

describe('a failure', () => {
  it('before the files are touched: opened again', async () => {
    reopens(ZIP)
    codes.downloadFails = true
    const o = await run(ZIP)
    expect(done()).toEqual(['close', 'download', 'launch'])
    expect(o).toMatchObject({ level: 'warning', text: 'RulZ Image Grid was not updated: The connection was lost. It was opened again.' })
    expect(jobs.at(-1)).toMatchObject({ phase: 'error', error: 'The connection was lost' })
  })
  it('of the swap: opened again when it was undone, not when the program file is gone', async () => {
    reopens(ZIP)
    codes.swapFails = true
    expect((await run(ZIP)).text).toMatch(/It was opened again/)
    outcomes = []
    closeAll(ZIP)
    hooks.swap = () => void gone.add(exeOf(ZIP))
    const o = await run(ZIP)
    expect(done()).toEqual(['close', 'download', 'extract', 'swap'])
    expect(o.text).toMatch(/while its files were being changed, so it was not opened again/)
  })
  it('of git: opened again when the folder is as before, not when it is changed', async () => {
    reopens(BROWSER)
    codes.merge = 1
    expect((await run(BROWSER)).text).toMatch(/It was opened again/)
    outcomes = []
    closeAll(BROWSER)
    hooks.merge = () => void (git.dirty = ' M app.py')
    expect((await run(BROWSER)).text).toMatch(/not opened again/)
    expect(done()).toEqual(['fetch', 'close', 'merge'])
  })
  it('of a git file that the app wrote while it closed: nothing is moved, and it is opened again', async () => {
    reopens(BROWSER)
    hooks.signal = () => void (git.dirty = ' M settings.json')
    const o = await run(BROWSER)
    expect(done()).toEqual(['fetch', 'close', 'launch'])
    expect(o.text).toMatch(/not updated: Local changes.*It was opened again\.$/)
  })
  it('of a setup program, of the copying and of a setup step: not opened', async () => {
    codes.setup = [2]
    expect((await run(SETUP)).text).toMatch(/exited with code 2\. Click Update again/)
    expect(done().at(-1)).toBe('setup')
    outcomes = []
    codes.step = 1
    expect((await run(BAT)).text).toMatch(/Click Finish setup/)
    expect(done().at(-1)).toBe('step')
    outcomes = []
    gone.add(`${folder(PLAIN)}\\.git`)
    codes.overlayFails = true
    expect((await run(PLAIN)).text).toMatch(/not opened again/)
    expect(done().at(-1)).toBe('overlay')
  })
})

describe('the app is started by someone else meanwhile', () => {
  it.each([
    [ZIP, 'extract', 'swap'],
    [SETUP, 'download', 'setup']
  ] as const)('%s: not updated, and no second start', async (id, hook, never) => {
    hooks[hook] = () => open(id)
    const o = await run(id)
    expect(done()).not.toContain(never)
    expect(done()).not.toContain('launch')
    expect(o.text).toMatch(/was started again while it was being updated\. It is running\.$/)
  })
  it('a git app, between the close and the move of its files', async () => {
    const real = m as unknown as { beforeChange: (...a: unknown[]) => Promise<void> }
    const before = real.beforeChange.bind(m)
    // Directly before the last look: that look is what has to find it.
    vi.spyOn(real, 'beforeChange').mockImplementation(async (...a) => {
      open(BROWSER)
      return before(...a)
    })
    const o = await run(BROWSER)
    expect(done()).toEqual(['fetch', 'close'])
    expect(o.text).toMatch(/was started again while it was being updated\. It is running\.$/)
  })
  it('a copy elsewhere with the same file name: the setup program does not run', async () => {
    reopens(SETUP)
    hooks.download = () => void pcs.push(prog(60, 1, `E:\\Portable\\${findApp(SETUP)!.launch.target}`))
    const o = await run(SETUP)
    expect(done()).toEqual(['close', 'download', 'launch'])
    expect(o.text).toMatch(/It was opened again/)
  })
  it('a listing that fails right before the files are changed counts as running', async () => {
    reopens(ZIP)
    hooks.extract = () => void (listFails = true)
    const o = await run(ZIP)
    expect(done()).not.toContain('swap')
    expect(o.text).toMatch(/^RulZ Image Grid was not updated: Couldn't check/)
  })
})

describe('opening', () => {
  it('a start that ends with an error: updated, but could not be opened, and no second notice', async () => {
    hooks.launch = () => later(500, () => children.at(-1)!.emit('exit', 1))
    const o = await run(BROWSER)
    expect(o.level).toBe('warning')
    expect(o.text).toBe(
      'RulZ AI Trainer was updated, but could not be opened: it ended with an error right after starting (exit code 1). Nothing is watching your Fleet until you open it.'
    )
    expect(jobs.at(-1)!.phase).toBe('done')
    pass(10_000)
    await new Promise((resolve) => setImmediate(resolve))
    expect(notices).toEqual([])
  })
  it('an end with an error after the job is told like that of any start', async () => {
    reopens(BROWSER, 500)
    expect((await run(BROWSER)).level).toBe('success')
    pcs = pcs.slice(0, 1)
    trays.clear()
    children.at(-1)!.emit('exit', 1)
    await until(() => notices.length > 0)
    expect(notices).toEqual([BROWSER])
  })
  it('an end with an error while the job still says "starting" is told when the job is over', async () => {
    // Its starter fails, but something of it still runs: the job can't say that it did not open.
    hooks.launch = () => {
      pcs.push(prog(70, 1, `${folder(BROWSER)}\\venv\\Scripts\\python.exe`, { cmd: 'python.exe -m pip install x' }))
      later(500, () => children.at(-1)!.emit('exit', 1))
      later(20_500, () => void (pcs = pcs.slice(0, 1)))
    }
    expect((await run(BROWSER)).text).toMatch(/still starting/)
    await until(() => notices.length > 0)
    expect(notices).toEqual([BROWSER])
  })
  it('a program file that is gone', async () => {
    hooks.swap = () => void gone.add(exeOf(ZIP))
    const o = await run(ZIP)
    expect(done()).not.toContain('launch')
    expect(o.text).toMatch(/was updated, but could not be opened: .* is missing/)
  })
  it('a first start that installs parts: still starting, no warning', async () => {
    hooks.launch = () => void pcs.push(prog(70, 1, `${folder(BROWSER)}\\venv\\Scripts\\python.exe`, { cmd: 'python.exe -m pip install x' }))
    const o = await run(BROWSER)
    expect(o).toMatchObject({ level: 'info', text: 'RulZ AI Trainer was updated and is still starting.' })
  })
  it('a start that would be dropped as a repeat waits until it is not', async () => {
    const id = await question(ZIP)
    closeAll(ZIP)
    await m.launch(ZIP)
    open(ZIP)
    children.at(-1)!.emit('exit', 0)
    // The close, the download and the swap take no time here: the start would come within moments of that one.
    events = []
    reopens(ZIP)
    const fresh = (await m.reopenInfo(ZIP)).stop?.confirmId ?? id
    await m.updateReopen(ZIP, fresh, true)
    expect((await ended()).level).toBe('success')
    expect(done().filter((e) => e === 'launch')).toHaveLength(1)
  })
})

describe('the launcher quits', () => {
  const marks = async (): Promise<unknown> => JSON.parse(await readFile(join(dir, 'data', 'reopen.json'), 'utf8').catch(() => '{}'))

  it.each(['fetch', 'signal', 'merge', 'step', 'launch'] as const)('at %s: nothing is started any more, and the next start tells of an app left closed', async (hook) => {
    const id = await question(BROWSER)
    let quit: Promise<void> | undefined
    let names: string[] = []
    const now = (): void => {
      names = m.closedJobNames()
      quit = m.cancelAll()
    }
    // (a moment after the start, when Windows has reported it)
    hooks[hook] = hook === 'launch' ? () => later(500, now) : now
    await m.updateReopen(BROWSER, id, false)
    await until(() => !!quit)
    await quit
    await until(() => !m.hasActiveJobs())
    // Before the close and after the start the app is not one that a quit leaves closed.
    const closed = hook !== 'fetch' && hook !== 'launch'
    expect(names).toEqual(closed ? ['RulZ AI Trainer'] : [])
    expect(done().filter((e) => e === 'launch')).toHaveLength(hook === 'launch' ? 1 : 0)
    expect(outcomes).toEqual([])
    expect(Object.keys((await marks()) as object)).toEqual(closed ? [BROWSER] : [])

    // The next launcher.
    pcs = pcs.slice(0, 1)
    trays.clear()
    store = new Store(join(dir, 'data'))
    await store.init()
    const next = await make()
    await next.init()
    const told = await next.missedReopens()
    expect(told.map((o) => o.level)).toEqual(closed ? ['warning'] : [])
    if (closed) expect(told[0].text).toMatch(/was not opened again.*Nothing is watching your Fleet/)
    expect(await next.missedReopens()).toEqual([])
    await until(() => true)
    await next.cancelAll()
    expect(await marks()).toEqual({})
  })

  it('has noted on disk that the app is closed before it is asked to close: a power cut gives no time for it', async () => {
    let kept: unknown
    reopens(ZIP)
    hooks.close = async () => void (kept = await marks())
    await run(ZIP)
    expect(kept).toEqual({ [ZIP]: 'untouched' })
    await until(() => true)
    expect(await marks()).toEqual({})
  })

  it('does not wait for an app that takes its time to close', async () => {
    const id = await question(BROWSER)
    let quit: Promise<void> | undefined
    onAsk = () => void (quit = m.cancelAll())
    await m.updateReopen(BROWSER, id, false)
    await until(() => !!quit)
    await quit
    expect(done()).toEqual(['fetch', 'close'])
    expect(Object.keys((await marks()) as object)).toEqual([BROWSER])
  })

  it('says nothing of an app that runs by then, or for a damaged file', async () => {
    await install(ZIP)
    await writeFile(join(dir, 'data', 'reopen.json'), JSON.stringify({ [ZIP]: 'untouched', nope: 'changing' }))
    openWindowApp(ZIP)
    const next = await make()
    await next.init()
    expect(await next.missedReopens()).toEqual([])
    await next.cancelAll()
  })

  it('asks with the names of the apps that stay closed', () => {
    expect(quitQuestion(['A'], false, ['A']).detail).toContain('A was closed for the update and will not be opened again by itself.')
    expect(quitQuestion(['A', 'B'], true, ['A', 'B']).detail).toContain('A, B were closed for the update and will not be opened again by themselves.')
    expect(quitQuestion(['A'], false, [])).toEqual(quitQuestion(['A'], false))
  })
})

describe('git, in two halves', () => {
  /** A shallow clone that was rolled back: HEAD is the commit of the launcher's own tag, not an ancestor of the branch. */
  function shallow(tag: boolean, dirty = ''): { t: GitTools; ran: string[] } {
    const ran: string[] = []
    const answers: Record<string, string> = {
      'symbolic-ref -q HEAD': 'refs/heads/app/x',
      'rev-parse --is-shallow-repository': 'true',
      'tag --points-at HEAD': tag ? 'app-src-v4.0.0' : '',
      'rev-parse HEAD': OLD,
      'rev-parse origin/app/x': NEW,
      'ls-remote origin refs/tags/app-src-v4.0.0': `${OLD}\trefs/tags/app-src-v4.0.0`,
      'status --porcelain --untracked-files=no': dirty
    }
    return {
      ran,
      t: {
        run: async (step) => {
          ran.push(step.slice(1).join(' '))
          return step[1] === 'merge-base' ? 1 : 0
        },
        capture: async (args) => answers[args.join(' ')] ?? '',
        log: () => undefined
      }
    }
  }
  it('fetches and refuses first, then moves the folder to the fetched commit without the network', async () => {
    const { t, ran } = shallow(true)
    const plan = await gitPrepare(t, 'D:\\x', 'url', 'app/x', 'app-src-v')
    expect(plan).toEqual({ head: OLD, commit: NEW, shallow: true, behind: false })
    expect(ran.some((r) => /^(merge |reset)/.test(r))).toBe(false)
    ran.length = 0
    await gitApply(t, 'D:\\x', 'app/x', plan)
    expect(ran).toEqual([`reset --keep ${NEW}`, 'branch --set-upstream-to=origin/app/x'])
  })
  it("refuses the owner's commits and local changes in the first half", async () => {
    await expect(gitPrepare(shallow(false).t, 'D:\\x', 'url', 'app/x', 'app-src-v')).rejects.toThrow(/commits that are not on the app's branch/)
    const { t, ran } = shallow(true, ' M a.py')
    await expect(gitPrepare(t, 'D:\\x', 'url', 'app/x', 'app-src-v')).rejects.toThrow()
    expect(ran).toEqual([])
  })
})

describe('git for real: a file of the owner that the new version brings too', () => {
  it('is found while the app is open; an ignored one and one of another name are not in the way', async () => {
    const at = join(dir, 'repo')
    const g = (...args: string[]): string =>
      execFileSync('git', ['-c', 'user.name=t', '-c', 'user.email=t@example.test', '-c', 'commit.gpgsign=false', '-c', 'core.autocrlf=false', ...args], { cwd: at, encoding: 'utf8', stdio: 'pipe' }).trim()
    execFileSync('git', ['init', '-q', at])
    g('checkout', '-q', '-b', 'app/x')
    await writeFile(join(at, '.gitignore'), 'out.log\n')
    g('add', '.gitignore')
    g('commit', '-q', '-m', 'one')
    const old = g('rev-parse', 'HEAD')
    for (const f of ['new [1].py', 'out.log']) await writeFile(join(at, f), 'theirs')
    g('add', '-f', '.')
    g('commit', '-q', '-m', 'two')
    g('update-ref', 'refs/remotes/origin/app/x', 'HEAD')
    g('reset', '-q', '--hard', old)
    const t: GitTools = {
      // The fetch has nothing to fetch from here: the branch is there already.
      run: async (step) => {
        if (['remote', 'fetch', 'branch'].includes(step[1])) return 0
        try {
          return void g(...step.slice(1)), 0
        } catch (e) {
          return (e as { status: number }).status
        }
      },
      capture: async (args) => g(...args),
      log: () => undefined
    }
    const prepare = () => gitPrepare(t, at, 'url', 'app/x', 'app-src-v')
    for (const f of ['new [1].py', 'out.log', 'notes.txt']) await writeFile(join(at, f), 'mine')
    await expect(prepare()).rejects.toThrow(/that you already have in .*: new \[1\]\.py\. Move or rename/)
    await rm(join(at, 'new [1].py'))
    const plan = await prepare()
    await gitApply(t, at, 'app/x', plan)
    expect(g('rev-parse', 'HEAD')).toBe(plan.commit)
    expect(await readFile(join(at, 'notes.txt'), 'utf8')).toBe('mine')
  })
})

describe('the pure parts', () => {
  it('reads the list of all processes, or knows nothing', () => {
    expect(parseNamedRows('4,0,,System\r\n8,4,2026-12-24T01:02:03.1234567Z,a, b.exe\r\n')).toEqual([
      { pid: 4, ppid: 0, created: '', name: 'System' },
      { pid: 8, ppid: 4, created: '2026-12-24T01:02:03.1234567Z', name: 'a, b.exe' }
    ])
    expect(parseNamedRows('')).toBeNull()
    expect(parseNamedRows('4,0,,System\r\nGet-CimInstance : failed')).toBeNull()
  })

  const app = findApp(BROWSER)!
  const end = (over: Partial<ReopenEnd>): ReopenEnd => ({ update: 'failed', reason: 'why', files: 'untouched', needsSetup: false, asked: true, app: 'closed', openError: null, ...over })
  const facts = (over: Partial<CloseFacts> = {}): CloseFacts => ({ kind: 'browser', runs: true, left: [], tray: 'ready', busy: null, statusUnknown: false, copies: 0, canClose: false, sameName: false, ...over })

  it('lets an app be closed only when nothing is in doubt', () => {
    expect(whyNotClose('X', facts())).toBeNull()
    expect(whyNotClose('X', facts({ kind: 'window', tray: 'none', copies: 1, canClose: true }))).toBeNull()
    for (const f of [{ runs: null }, { runs: false }, { tray: 'unknown' }, { tray: 'none' }, { busy: 'x' }, { statusUnknown: true }, { left: ['a.exe'] }, { sameName: null }, { sameName: true }] as Partial<CloseFacts>[]) {
      expect(whyNotClose('X', facts(f))).toBeTruthy()
    }
    // An app with a window has no status page: that is what the tick is for.
    expect(whyNotClose('X', facts({ kind: 'window', copies: 1, canClose: true, statusUnknown: true }))).toBeNull()
  })

  it('reads the port of a tray, not the one of its server', () => {
    expect(trayPortOf('pythonw.exe rulz_tray.py --name "A" --port 7870 -- python.exe app.py --port 9000')).toBe(7870)
    expect(trayPortOf('pythonw.exe rulz_tray.py -- python.exe app.py --port 9000')).toBeNull()
    expect(trayPortOf('python.exe app.py --port 7870')).toBeNull()
    expect(outsideTray([prog(1, 0, 'a')], 7870, [])).toBeNull()
  })

  it('asks with what the app stops and, for the Fleet apps, what goes on without it', () => {
    const fleet = reopenQuestion(app, { port: null, space: ['Low space'] }, '10 MB')
    expect(fleet.notes[0]).toContain('(10 MB)')
    expect(fleet.warnings).toEqual([expect.stringMatching(/can't see Fleet runs.*queue, downloads and watches pause, and rented machines keep billing/), 'Low space'])
    expect(reopenQuestion(findApp(PLAIN)!, { port: null, space: [] }, null).warnings).toEqual([])
    expect(reopenQuestion(findApp(ZIP)!, { port: null, space: [] }, null).warnings).toEqual(['Anything it is doing now (an export, a scan, a task) is stopped.'])
  })

  it('never leaves an app closed without a word, and says it of the Fleet too', () => {
    for (const update of ['done', 'failed', 'cancelled'] as const)
      for (const files of ['untouched', 'changing', 'complete'] as const)
        for (const state of ['closed', 'unknown', 'not-opened'] as const) {
          const o = reopenOutcome(app, end({ update, files, app: state }))
          expect(o.level).toBe('warning')
          expect(o.text).toMatch(/not opened again|could not be opened/)
          expect(o.text).toContain('Nothing is watching your Fleet until you open it.')
          expect(reopenOutcome(findApp(ZIP)!, end({ update, files, app: state })).text).not.toContain('Fleet')
        }
    expect(missedOutcome(app, { files: 'changing', needsSetup: false }).text).toMatch(/files were being changed/)
  })
})
