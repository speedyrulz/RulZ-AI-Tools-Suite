import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { findApp } from '@shared/catalog'
import { readStatusAnswer, trayNames, type ProcInfo } from '@shared/running'
import type { InstalledInfo, JobState } from '@shared/types'
import {
  ALL_RUNNING,
  ANSWER_TTL_MS,
  answerOld,
  ASK_ALL_AGAIN,
  endLater,
  firstTicks,
  grantHolds,
  leftClosed,
  planGroups,
  queueOrder,
  updateAllSummary,
  type GrantFacts,
  type LookedAt,
  type UpdateAllPlan,
  type UpdateAllResult,
  type UpdateAllState,
  type UpdateAllSummary
} from '@shared/updateAll'
import { fleetWarning, reopenOutcome, type ReopenEnd, type ReopenOutcome } from '@shared/updateReopen'
import type { ProcessTools } from '../src/main/apps'
import { Reach } from '../src/main/reach'
import { Store } from '../src/main/store'

// "Update all" with open apps, on a fake PC with several of them (as in updateReopen.test.ts, which tests the job of one app
// and all of its ends): programs, trays, clock, git, downloads and setup programs are stand-ins, all between them is real.

const OLD = 'a'.repeat(40)
const NEW = 'b'.repeat(40)
const FLEET = 'rulz-trainer'
const LLM = 'llm-trainer'
const LIB = 'model-library'
const ZIP = 'image-grid'
const SETUP = 'llm-suite'
const WINDOW = 'pose-match'
const name = (id: string): string => findApp(id)!.name

interface Prog extends ProcInfo {
  name: string
}
/** What happened, in order, each with its app: "close llm-trainer". */
let events: string[]
let pcs: Prog[]
let nextPid: number
let clock: number
let timeline: { at: number; run: () => void }[]
let hooks: Record<string, (() => void | Promise<void>) | undefined>
let heads: Record<string, string>
let failing: Set<string>
let children: { id: string; c: EventEmitter }[]
let trays: Map<string, 'ready' | 'old'>
let busy: Record<string, string>
/** Apps whose tray does not quit when it is asked. */
let stubborn: Set<string>
/** Apps that do not come up when they are started. */
let dead: Set<string>
let listFails: boolean
let kills: number
let freshChecks: number
let freeBytes: number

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
const idIn = (text: string): string => /Apps\\([\w-]+)/.exec(text)?.[1] ?? '?'
/** One step of a job; a hook of the same name runs in it, and a listed one fails. */
async function doing(what: string, signal?: AbortSignal): Promise<void> {
  events.push(what)
  await hooks[what]?.()
  if (signal?.aborted) throw new Error('Cancelled')
}

vi.mock('electron', () => ({ shell: {}, app: { getPath: () => tmpdir() } }))
vi.mock('../src/main/process', async (original) => ({
  ...(await original<typeof import('../src/main/process')>()),
  launchDetached: vi.fn((...args: unknown[]) => {
    const id = idIn(args.map((a) => (typeof a === 'string' ? a : Object.values(a as object).join(' '))).join(' '))
    events.push(`launch ${id}`)
    const c = new EventEmitter()
    children.push({ id, c })
    queueMicrotask(() => {
      c.emit('spawn')
      if (dead.has(id)) later(500, () => c.emit('exit', 1))
      else later(2000, () => open(id))
      void hooks[`launch ${id}`]?.()
    })
    return c as unknown as ChildProcess
  }),
  programsRunningFrom: vi.fn(async (dir: string) => inFolder([dir]).map((p) => p.name)),
  capture: vi.fn(async (_cmd: string, args: string[]) => {
    if (args[0] === '--version') return 'git version 2'
    const id = idIn(args[1])
    const what = args.slice(2).join(' ')
    if (what.startsWith('symbolic-ref')) return `refs/heads/${findApp(id)!.branch}`
    if (what === 'rev-parse HEAD') return heads[id] ?? OLD
    if (what === 'rev-parse --is-shallow-repository') return 'false'
    if (what.startsWith('rev-parse origin/')) return NEW
    return ''
  }),
  runCommand: vi.fn(async (run: string[], o: { cwd?: string; signal?: AbortSignal } = {}) => {
    const id = idIn(o.cwd ?? '')
    if (run[0] === 'git') {
      if (run[1] === 'fetch') await doing(`fetch ${id}`, o.signal)
      if (run[1] !== 'merge') return 0
      await doing(`merge ${id}`, o.signal)
      heads[id] = run[3]
      return 0
    }
    if (run[1] === '/S') {
      await doing('setup', o.signal)
      return 0
    }
    events.push(`step ${id}`)
    await hooks[`step ${id}`]?.()
    return failing.has(`step ${id}`) ? 1 : 0
  })
}))
vi.mock('../src/main/download', () => ({
  publishedSha256: vi.fn(async () => 'f'.repeat(64)),
  download: vi.fn(async (_url: string, _file: string, o: { signal?: AbortSignal }) => {
    await doing('download', o.signal)
    if (failing.has('download')) throw new Error('The connection was lost')
  })
}))
vi.mock('../src/main/archive', async (original) => ({
  ...(await original<typeof import('../src/main/archive')>()),
  extractZip: vi.fn(async () => undefined),
  flattenSingleFolder: vi.fn(async () => undefined),
  exists: vi.fn(async () => true),
  swapInto: vi.fn(async () => void (await doing('swap')))
}))
vi.mock('../src/main/requirements', async (original) => ({
  ...(await original<typeof import('../src/main/requirements')>()),
  missingRequirements: vi.fn(async (_refs: unknown, fresh?: boolean) => {
    if (fresh) freshChecks++
    return []
  }),
  ensureRequirements: vi.fn(async () => []),
  venvVersion: () => null
}))
vi.mock('../src/main/github', async (original) => ({
  ...(await original<typeof import('../src/main/github')>()),
  latestRelease: vi.fn(async (_repo: string, prefix: string) => ({
    tag: `${prefix}1.1.0`,
    name: '',
    date: null,
    body: '',
    url: '',
    assets: ['RulZ-Image-Grid-v1.1.0-win64.zip', 'RulZ-LLM-Suite-Setup-1.1.0.exe'].map((n) => ({ name: n, url: `https://x/${n}`, size: 1000 }))
  })),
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
type Manager = InstanceType<typeof AppManager>

const folder = (id: string): string => `D:\\Apps\\${id}`
function inFolder(dirs: string[]): Prog[] {
  return pcs.filter((p) => dirs.some((d) => p.path.toLowerCase().startsWith(`${d.toLowerCase()}\\`)))
}
function prog(ppid: number, path: string, over: Partial<Prog> = {}): Prog {
  const pid = nextPid++
  return { pid, ppid, path, cmd: path, window: false, created: `t${pid}`, name: path.split('\\').pop()!, ...over }
}
const portOf = (id: string): number => findApp(id)!.webui!.port
const mutexOf = (id: string, port = portOf(id)): string => trayNames(findApp(id)!.webui!.trayName, port).mutex
function open(id: string, dir = folder(id)): void {
  if (!findApp(id)!.webui) return void pcs.push(prog(1, id === WINDOW ? `${dir}\\.venv\\Scripts\\pythonw.exe` : `${dir}\\${findApp(id)!.launch.target}`, { window: true }))
  const tray = prog(1, `${dir}\\venv\\Scripts\\pythonw.exe`, { cmd: `pythonw.exe rulz_tray.py --name "X" --port ${portOf(id)} -- python.exe app.py` })
  pcs.push(tray, prog(tray.pid, `${dir}\\venv\\Scripts\\python.exe`, { cmd: 'python.exe app.py' }))
  trays.set(mutexOf(id), 'ready')
}
function close(id: string): void {
  const mine = new Set(inFolder([folder(id)]))
  pcs = pcs.filter((p) => !mine.has(p))
  if (findApp(id)!.webui) trays.delete(mutexOf(id))
  for (const x of children) if (x.id === id) x.c.emit('exit', 0)
}
const isOpen = (id: string): boolean => inFolder([folder(id)]).length > 0

const tools: ProcessTools = {
  list: async (dirs) => (listFails ? null : inFolder(dirs)),
  all: async () => (listFails ? null : pcs.map(({ pid, ppid, created, name: n }) => ({ pid, ppid, created, name: n }))),
  act: async (items) => {
    // Update all never touches an app with a window.
    kills += items.length
    return items.map((i) => ({ pid: i.pid, status: 'done' as const }))
  },
  realpath: (p) => p,
  trays: async (names) => names.map((n) => trays.get(n.mutex) ?? 'gone'),
  signal: async (mutex) => {
    const id = [FLEET, LLM, LIB].find((x) => mutexOf(x) === mutex)!
    events.push(`close ${id}`)
    await hooks[`close ${id}`]?.()
    if (!stubborn.has(id)) close(id)
    return 'signalled'
  },
  status: async (port) => {
    const id = [FLEET, LLM, LIB].find((x) => portOf(x) === port)!
    await hooks[`status ${id}`]?.()
    return readStatusAnswer(200, JSON.stringify({ busy: id in busy, ...(id in busy ? { what: busy[id] } : {}) }))
  },
  readSettings: async () => null,
  sleep: async (ms) => {
    pass(ms)
    await new Promise((resolve) => setImmediate(resolve))
  }
}

let dir: string
let store: Store
let m: Manager
let jobs: JobState[]
let own: ReopenOutcome[]
let spaceToasts: number
let states: UpdateAllState[]
let news: UpdateAllSummary[]
let workflow: Record<string, string>
/** Jobs that ran at the same moment, at most. */
let atOnce: number

async function make(): Promise<Manager> {
  const active = new Set<string>()
  return new AppManager({
    store,
    catalogDir: join(dir, 'catalog'),
    downloadsDir: join(dir, 'downloads'),
    iconsDir: join(dir, 'icons'),
    emitApps: () => undefined,
    emitJob: (j) => {
      if (['done', 'error', 'cancelled'].includes(j.phase)) active.delete(j.appId)
      else active.add(j.appId)
      atOnce = Math.max(atOnce, active.size)
      jobs.push(j)
    },
    emitLog: () => undefined,
    emitSpace: () => void spaceToasts++,
    emitReopened: (o) => own.push(o),
    emitUpdateAll: (s, n) => {
      states.push(s)
      if (n) news.push(n)
    },
    workflowBlocks: async (id) => workflow[id] ?? null,
    reach: new Reach({ stat: async () => undefined, realpath: async (p) => p, statfs: async () => ({ bavail: freeBytes / 4096, bsize: 4096 }) }),
    procs: tools
  })
}

async function install(id: string, over: Partial<InstalledInfo> = {}): Promise<void> {
  const { kind } = findApp(id)!.install
  await store.setInstalled(id, {
    dir: folder(id),
    launchPath: `${folder(id)}\\${findApp(id)!.launch.target}`,
    launchArgs: [],
    version: kind === 'source' ? OLD : 'v1.0.0',
    method: kind === 'source' ? 'git' : kind === 'zip' ? 'zip' : 'installer',
    managed: true,
    installedAt: '2026-12-01T00:00:00.000Z',
    shortcuts: { desktop: null, startMenu: null },
    components: [],
    needsSetup: false,
    ...over
  })
}
/** These are installed and have an update; the ones named in `running` are open. */
async function setup(ids: string[], running: string[] = []): Promise<void> {
  for (const id of ids) await install(id)
  await m.refreshLatest(true)
  running.forEach((id) => open(id))
}
async function until(what: () => boolean): Promise<void> {
  const start = Date.now()
  while (Date.now() - start < 4000 && !what()) await new Promise((resolve) => setImmediate(resolve))
  expect(what()).toBe(true)
}
async function summary(): Promise<UpdateAllSummary> {
  await until(() => news.length > 0)
  expect(news).toHaveLength(1)
  expect(m.hasActiveJobs()).toBe(false)
  return news[0]
}
/** Asks, answers with these ticks and waits for the summary. */
async function updateAll(ticked: string[], before?: (plan: UpdateAllPlan) => void | Promise<void>): Promise<UpdateAllSummary> {
  const plan = await m.updateAll.info()
  events = []
  await before?.(plan)
  m.updateAll.start(plan.id, ticked)
  return summary()
}
const did = (what: string): string[] => events.filter((e) => e.startsWith(`${what} `)).map((e) => e.slice(what.length + 1))
const confirms = (): Map<string, unknown> => (m as unknown as { confirms: Map<string, unknown> }).confirms
const marks = async (): Promise<string[]> => Object.keys(JSON.parse(await readFile(join(dir, 'data', 'reopen.json'), 'utf8').catch(() => '{}')) as object)

beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), 'rulz-updateall-'))
  events = []
  nextPid = 10
  pcs = []
  clock = 1_000_000
  timeline = []
  hooks = {}
  heads = {}
  failing = new Set()
  children = []
  trays = new Map()
  busy = {}
  stubborn = new Set()
  dead = new Set()
  listFails = false
  kills = 0
  freshChecks = 0
  freeBytes = 1e12
  jobs = []
  own = []
  spaceToasts = 0
  states = []
  news = []
  workflow = {}
  atOnce = 0
  vi.spyOn(performance, 'now').mockImplementation(() => clock)
  store = new Store(join(dir, 'data'))
  await store.init()
  m = await make()
})
afterEach(async () => {
  // In every test: no app is forced or closed through its window, no two jobs run at once, and no job has a message of its own.
  expect(kills).toBe(0)
  expect(atOnce).toBeLessThanOrEqual(1)
  vi.restoreAllMocks()
  await rm(dir, { recursive: true, force: true })
})

describe('the question', () => {
  it('is not asked when nothing with an update is open, and the check of that is one look', async () => {
    await setup([ZIP, LLM])
    // Open, but it has no update.
    await install(LIB, { version: NEW })
    open(LIB)
    const plan = await m.updateAll.info()
    expect(plan).toMatchObject({ dialog: false, reopen: [], alone: [] })
    expect(freshChecks).toBe(0)
    // The window goes on by itself then: that plan can't be started here.
    expect(() => m.updateAll.start(plan.id, [])).toThrow(ASK_ALL_AGAIN)
  })

  it('puts each app in its group, with its reason, and closes and remembers nothing', async () => {
    await setup([FLEET, LLM, LIB, ZIP, WINDOW], [FLEET, LLM, LIB, WINDOW])
    busy[LIB] = 'indexing'
    const plan = await m.updateAll.info()
    expect(plan.dialog).toBe(true)
    expect(plan.now.map((a) => a.id)).toEqual([ZIP])
    expect(plan.reopen.map((a) => [a.id, a.ticked, a.warning])).toEqual([
      [FLEET, false, fleetWarning(findApp(FLEET)!)],
      [LLM, true, null]
    ])
    expect(plan.alone.map((a) => a.id).sort()).toEqual([LIB, WINDOW].sort())
    expect(plan.alone.find((a) => a.id === LIB)!.reason).toBe('A job is running in RulZ Model Library: indexing. Update it when the job is done.')
    expect(plan.alone.find((a) => a.id === WINDOW)!.reason).toMatch(/its own window.*Use Update on the app itself\./)
    expect(did('close')).toEqual([])
    expect(confirms().size).toBe(0)
    expect(freshChecks).toBe(1)
    expect(m.hasActiveJobs()).toBe(false)
  })

  it('leaves out held apps and unfinished setups, as Update all always did', async () => {
    await setup([LLM], [LLM])
    await install(FLEET, { held: true })
    await install(LIB, { needsSetup: true })
    await m.refreshLatest(true)
    open(FLEET)
    const plan = await m.updateAll.info()
    expect([...plan.now, ...plan.reopen, ...plan.alone].map((a) => a.id)).toEqual([LLM])
  })

  it('leaves everything alone when it can not be told what runs', async () => {
    await setup([ZIP, LLM])
    listFails = true
    const plan = await m.updateAll.info()
    expect(plan.now).toEqual([])
    expect(plan.alone.map((a) => a.reason)).toEqual([expect.stringMatching(/can't tell whether/), expect.stringMatching(/can't tell whether/)])
  })

  it('still updates an app that lies right on a drive and does not run', async () => {
    await install(ZIP, { dir: 'D:\\Grid', launchPath: 'D:\\Grid\\RulZ Image Grid.exe' })
    await m.refreshLatest(true)
    expect(await m.updateAll.info()).toMatchObject({ dialog: false, now: [{ id: ZIP }] })
    pcs.push(prog(1, 'D:\\Grid\\RulZ Image Grid.exe'))
    expect(await m.updateAll.info()).toMatchObject({ dialog: true, now: [], alone: [{ id: ZIP }] })
  })

  it('says once what a drive is short of, and the updates do not say it again', async () => {
    await setup([ZIP, SETUP, LLM], [LLM])
    freeBytes = 1e8
    const s = await updateAll([LLM], (plan) => expect(plan.space.length).toBe(new Set(plan.space).size))
    expect(s.title).toBe('Updated 3 apps')
    expect(spaceToasts).toBe(0)
  })

  it('a newer look ends the older one', async () => {
    await setup([LLM], [LLM])
    const first = m.updateAll.info()
    const second = m.updateAll.info()
    await expect(first).rejects.toThrow(/stopped/)
    expect((await second).reopen).toHaveLength(1)
  })
})

describe('the queue', () => {
  it('closes, updates and opens the ticked apps, Fleet first, then does the rest, one at a time, with one message', async () => {
    await setup([ZIP, LLM, FLEET], [LLM, FLEET])
    const s = await updateAll([LLM, FLEET])
    expect(events).toEqual([
      ...[FLEET, LLM].flatMap((id) => [`fetch ${id}`, `close ${id}`, `merge ${id}`, `step ${id}`, `launch ${id}`]),
      'download',
      'swap'
    ])
    expect(s).toMatchObject({ level: 'success', title: 'Updated 3 apps', lines: [], notice: 'Every app was updated.' })
    expect([FLEET, LLM].every(isOpen)).toBe(true)
    expect(isOpen(ZIP)).toBe(false)
    expect(store.getInstalled(ZIP)!.version).toBe('v1.1.0')
    expect(own).toEqual([])
    expect(jobs.every((j) => j.batch)).toBe(true)
    expect(states.map((x) => x.running)).toEqual([true, false])
    expect(confirms().size).toBe(0)
  })

  it('names what was left alone, without a warning', async () => {
    await setup([ZIP, LLM, WINDOW], [LLM, WINDOW])
    const s = await updateAll([])
    expect(did('close')).toEqual([])
    expect(s).toMatchObject({ level: 'success', title: 'Updated 1 app' })
    expect(s.lines).toEqual(['Not ticked, so left alone: RulZ LLM Trainer.', expect.stringMatching(/own window: RulZ Pose and Body Match\. Use Update/)])
    expect([LLM, WINDOW].every(isOpen)).toBe(true)
  })

  it('an app that became busy is not closed, and the rest goes on', async () => {
    await setup([LLM, LIB, ZIP], [LLM, LIB])
    hooks[`fetch ${LLM}`] = () => void (busy[LLM] = 'training')
    const s = await updateAll([LLM, LIB])
    expect(did('close')).toEqual([LIB])
    expect(s).toMatchObject({ level: 'warning', title: 'Updated 2 of 3 apps' })
    expect(s.lines).toEqual(['RulZ LLM Trainer was not updated: A job is running in RulZ LLM Trainer: training. Update it when the job is done.'])
    expect(isOpen(LLM)).toBe(true)
  })

  it('nor one whose tray is too old, that a workflow uses, that is held or uninstalled by its turn', async () => {
    const all = [LLM, LIB, FLEET]
    await setup([...all, ZIP], all)
    const s = await updateAll(all, async () => {
      trays.set(mutexOf(LLM), 'old')
      workflow[LIB] = 'A workflow uses RulZ Model Library.'
      await install(FLEET, { held: true })
      await store.setInstalled(ZIP, null)
    })
    expect(did('close')).toEqual([])
    expect(did('launch')).toEqual([])
    expect(s.title).toBe('Updated 0 of 4 apps')
    for (const why of [/LLM Trainer was not updated: .*can't be asked to quit/, /Model Library was not updated: A workflow uses/, /AI Trainer was not updated: It was held/, /Image Grid was not updated: It was uninstalled/])
      expect(s.lines.filter((l) => why.test(l))).toHaveLength(1)
  })

  it('an app that was started again since, on the same port, is another one', async () => {
    await setup([LLM], [LLM])
    const s = await updateAll([LLM], () => {
      close(LLM)
      open(LLM)
    })
    expect(did('close')).toEqual([])
    expect(s.lines[0]).toMatch(/started again or changed since you were asked, so it was not closed/)
  })

  it('nor is one closed that changed since: another version, but still an older one', async () => {
    await setup([LLM], [LLM])
    const s = await updateAll([LLM], () => install(LLM, { version: 'c'.repeat(40) }))
    expect(did('close')).toEqual([])
    expect(s.level).toBe('warning')
  })

  it('a ticked app that the owner closed is updated and not opened, also when it closes during its fetch', async () => {
    await setup([LLM, LIB], [LLM, LIB])
    hooks[`fetch ${LIB}`] = () => close(LIB)
    // Not one to tell of after a power cut: this queue did not close it.
    let kept: string[] | undefined
    hooks[`merge ${LLM}`] = async () => void (kept = await marks())
    const s = await updateAll([LLM, LIB], () => close(LLM))
    expect(did('close')).toEqual([])
    expect(did('launch')).toEqual([])
    expect(did('merge').sort()).toEqual([LLM, LIB].sort())
    expect(s).toMatchObject({ level: 'info', title: 'Updated 2 apps' })
    expect(s.lines).toEqual(expect.arrayContaining(['RulZ LLM Trainer was updated. It was not running any more, so it was not opened.']))
    expect([kept, await marks()]).toEqual([[], []])
  })

  it('an app of "Updated now" that was started since is left alone and named', async () => {
    await setup([ZIP, SETUP, LLM], [LLM])
    const s = await updateAll([], () => open(ZIP))
    expect(isOpen(ZIP)).toBe(true)
    expect(events).not.toContain('swap')
    expect(s.title).toBe('Updated 1 of 2 apps')
    expect(s.lines[0]).toMatch(/^RulZ Image Grid was not updated: .*still running/)
  })

  it('an app that got its newest version meanwhile is not updated twice, and one that is at work is named', async () => {
    await setup([LLM, LIB, ZIP], [LLM, LIB])
    const s = await updateAll([LLM, LIB], async () => {
      await install(LLM, { version: NEW })
      const real = m as unknown as { preparing: Set<string> }
      real.preparing.add(LIB)
      hooks.swap = () => void real.preparing.delete(LIB)
    })
    expect(did('fetch')).toEqual([])
    expect(s.title).toBe('Updated 1 of 2 apps')
    expect(s.lines).toEqual(['RulZ Model Library was not updated: This app is already being installed or updated.'])
  })

  it('a failure in the middle does not stop the rest, and the app is opened again or named as closed', async () => {
    await setup([FLEET, LLM, ZIP, SETUP], [FLEET, LLM])
    failing.add(`step ${FLEET}`)
    failing.add('download')
    const s = await updateAll([FLEET, LLM])
    expect(did('launch')).toEqual([LLM])
    expect(s.title).toBe('Updated 1 of 4 apps')
    expect(s.lines[0]).toMatch(/RulZ AI Trainer.*was not opened again.*Click Finish setup.*Nothing is watching your Fleet until you open it\.$/)
    expect(s.lines.slice(1).map((l) => /^(.*) was not updated: The connection was lost\.$/.exec(l)?.[1]).sort()).toEqual([name(ZIP), name(SETUP)].sort())
    expect(s.notice.startsWith(s.lines[0])).toBe(true)
  })

  it('an app that did not close at first, and did later, is named as closed', async () => {
    await setup([FLEET, ZIP], [FLEET])
    stubborn.add(FLEET)
    hooks.download = () => close(FLEET)
    const s = await updateAll([FLEET])
    expect(did('launch')).toEqual([])
    expect(s.lines[0]).toBe(
      'RulZ AI Trainer was not updated: it closed only after the launcher had stopped waiting for it. It was closed and not opened again. Nothing is watching your Fleet until you open it.'
    )
    expect(await marks()).toEqual([FLEET])
  })

  it('an app that never closes stays open and is named', async () => {
    await setup([LLM], [LLM])
    stubborn.add(LLM)
    const s = await updateAll([LLM])
    expect(isOpen(LLM)).toBe(true)
    expect(s.lines[0]).toMatch(/didn't close\..*may still close later/)
    m.updateAll.seen(s.id, true)
    await vi.waitFor(async () => expect(await marks()).toEqual([]))
  })

  it('a Fleet app that is left closed is told at once, any other only in the summary', async () => {
    await setup([FLEET, LLM, ZIP], [FLEET, LLM])
    dead.add(FLEET).add(LLM)
    let early: string[] = []
    hooks.download = () => void (early = own.map((o) => o.appId))
    const s = await updateAll([FLEET, LLM])
    expect(early).toEqual([FLEET])
    expect(own).toHaveLength(1)
    expect(own[0].text).toContain('Nothing is watching your Fleet')
    expect(s.lines).toHaveLength(2)
  })

  it('what the owner updated on its own meanwhile is not called left alone', async () => {
    await setup([FLEET, WINDOW, ZIP], [FLEET, WINDOW])
    hooks.swap = async () => {
      await install(FLEET, { version: NEW })
      await install(WINDOW, { version: NEW })
    }
    expect(await updateAll([])).toMatchObject({ level: 'success', title: 'Updated 1 app', lines: [] })
  })
})

describe('the answer', () => {
  it('is good for the apps of the question only, and for one click', async () => {
    await setup([LLM, LIB, WINDOW], [LLM, LIB, WINDOW])
    let plan = await m.updateAll.info()
    for (const bad of [[WINDOW], ['nope'], [ZIP], 'all', null, [null]]) expect(() => m.updateAll.start(plan.id, bad)).toThrow(ASK_ALL_AGAIN)
    expect(() => m.updateAll.start('nope', [LLM])).toThrow(ASK_ALL_AGAIN)
    plan = await m.updateAll.info()
    m.updateAll.start(plan.id, [LLM])
    expect(() => m.updateAll.start(plan.id, [LIB])).toThrow(ALL_RUNNING)
    await expect(m.updateAll.info()).rejects.toThrow(ALL_RUNNING)
    await summary()
    expect(did('close')).toEqual([LLM])
    expect(() => m.updateAll.start(plan.id, [LIB])).toThrow(ASK_ALL_AGAIN)
  })

  it('is unknown to Stop and to the update of one app', async () => {
    await setup([LLM], [LLM])
    const plan = await m.updateAll.info()
    expect((await m.stop(LLM, false, plan.id)).needsConfirm).toBeTruthy()
    await expect(m.updateReopen(LLM, plan.id, true)).rejects.toThrow(/was not closed/)
    expect(did('close')).toEqual([])
  })

  it('outlives a question of Stop asked in between, and the two minutes of one', async () => {
    await setup([LLM], [LLM])
    const s = await updateAll([LLM], async () => {
      pass(30 * 60_000)
      await m.stopInfo(LLM)
    })
    expect(s.level).toBe('success')
    expect(did('close')).toEqual([LLM])
  })

  it('runs out after 60 minutes: at the click, and while an app waits for its turn', async () => {
    await setup([LLM, LIB], [LLM, LIB])
    const plan = await m.updateAll.info()
    clock += ANSWER_TTL_MS + 1
    expect(() => m.updateAll.start(plan.id, [LLM])).toThrow(ASK_ALL_AGAIN)
    hooks[`fetch ${LIB}`] = () => pass(ANSWER_TTL_MS)
    const s = await updateAll([LLM, LIB])
    expect(did('close')).toEqual([LLM])
    expect(s.lines).toEqual(['RulZ Model Library was not updated: More than 60 minutes passed since you were asked, so RulZ Model Library was not closed.'])
    expect(isOpen(LIB)).toBe(true)
  })

  it('is refused as a whole while Clean up is at work', async () => {
    await setup([LLM], [LLM])
    const plan = await m.updateAll.info()
    m.setLock('cleanup', true)
    expect(() => m.updateAll.start(plan.id, [LLM])).toThrow(/Recycle Bin/)
    await expect(m.updateAll.info()).rejects.toThrow(/Recycle Bin/)
    expect(m.updateAll.state().running).toBe(false)
  })
})

describe('Cancel', () => {
  const batch = (): { grants: Map<string, unknown> } => (m.updateAll as unknown as { batch: { grants: Map<string, unknown> } }).batch

  it.each([
    ['looked up', `fetch ${LLM}`, []],
    ['closed', `close ${LLM}`, [LLM]]
  ])('while the app is %s: the queue stops, and the app is open afterwards', async (_what, at, closed) => {
    await setup([LLM, LIB, ZIP], [LLM, LIB])
    let grants: Map<string, unknown> | undefined
    hooks[at] = () => {
      grants = batch().grants
      m.cancel(LLM)
    }
    const s = await updateAll([LLM, LIB])
    expect(did('close')).toEqual(closed)
    expect(did('launch')).toEqual(closed)
    expect([LLM, LIB].every(isOpen)).toBe(true)
    expect(grants!.size).toBe(0)
    expect(s).toMatchObject({ level: 'info', title: 'Updated 0 of 3 apps' })
    expect(s.lines[0]).toMatch(/^The update of RulZ LLM Trainer was cancelled\./)
    expect(s.lines[1]).toBe('Not updated, because Update all was cancelled: RulZ Model Library and RulZ Image Grid.')
  })

  it('too late for the app itself still stops the queue', async () => {
    await setup([LLM, LIB], [LLM, LIB])
    hooks[`launch ${LLM}`] = () => m.cancel(LLM)
    const s = await updateAll([LLM, LIB])
    expect(did('close')).toEqual([LLM])
    expect(s).toMatchObject({ title: 'Updated 1 of 2 apps', lines: ['Not updated, because Update all was cancelled: RulZ Model Library.'] })
  })

  it('counts before the job has begun, and only for the app whose turn it is', async () => {
    await setup([LLM, LIB], [LLM, LIB])
    const plan = await m.updateAll.info()
    events = []
    m.updateAll.start(plan.id, [LLM, LIB])
    m.cancel(LIB)
    m.cancel(LLM)
    const s = await summary()
    expect(did('close')).toEqual([])
    expect(s.title).toBe('Updated 0 of 2 apps')
    expect(s.lines[0]).toBe('The update of RulZ LLM Trainer was cancelled. It was not closed.')
  })

  it('counts before the job of an app that is not open, too', async () => {
    await setup([ZIP, LLM], [LLM])
    const plan = await m.updateAll.info()
    m.updateAll.start(plan.id, [])
    m.cancel(ZIP)
    expect((await summary()).lines[0]).toBe('The update of RulZ Image Grid was cancelled.')
    expect(events).not.toContain('swap')
  })
})

describe('the launcher quits', () => {
  it.each([`fetch ${LLM}`, `close ${LLM}`, `merge ${LLM}`])('at "%s": nothing more is closed, started or told, and the next start names what is closed', async (at) => {
    await setup([FLEET, LLM, LIB], [FLEET, LLM, LIB])
    // Updated, but it does not come up: with the summary lost, only the disk knows.
    dead.add(FLEET)
    let quit: Promise<void> | undefined
    hooks[at] = () => void (quit = m.cancelAll())
    const plan = await m.updateAll.info()
    events = []
    m.updateAll.start(plan.id, [FLEET, LLM, LIB])
    await until(() => !!quit)
    await quit
    await until(() => !m.hasActiveJobs())
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(did('close')).not.toContain(LIB)
    expect(did('launch')).toEqual([FLEET])
    expect(news).toEqual([])
    // (that one was told before the quit)
    expect(own.map((o) => o.appId)).toEqual([FLEET])
    const closed = at.startsWith('fetch') ? [FLEET] : [FLEET, LLM]
    expect((await marks()).sort()).toEqual([...closed].sort())
    expect(() => m.updateAll.start(plan.id, [LIB])).toThrow()

    store = new Store(join(dir, 'data'))
    await store.init()
    const next = await make()
    await next.init()
    expect((await next.missedReopens()).map((o) => o.appId).sort()).toEqual([...closed].sort())
    await next.cancelAll()
  })
})

describe('the launcher quits after an app would not close', () => {
  it.each([true, false])('the next start names it only if it did close later (%s)', async (closes) => {
    await setup([FLEET, ZIP], [FLEET])
    stubborn.add(FLEET)
    let quit: Promise<void> | undefined
    hooks.download = () => {
      if (closes) close(FLEET)
      quit = m.cancelAll()
    }
    const plan = await m.updateAll.info()
    m.updateAll.start(plan.id, [FLEET])
    await until(() => !!quit)
    await quit
    await until(() => !m.hasActiveJobs())
    expect(news).toEqual([])
    store = new Store(join(dir, 'data'))
    await store.init()
    const next = await make()
    await next.init()
    expect((await next.missedReopens()).map((o) => o.appId)).toEqual(closes ? [FLEET] : [])
    expect(await marks()).toEqual([])
    await next.cancelAll()
  })
})

describe('the summary is neither lost nor said twice', () => {
  it('stays until the window has closed it; an app left closed stays on disk until somebody saw it', async () => {
    await setup([FLEET], [FLEET])
    dead.add(FLEET)
    const s = await updateAll([FLEET])
    expect(s).toMatchObject({ level: 'warning', title: 'Updated 1 app' })
    expect(s.lines).toEqual([expect.stringMatching(/was updated, but could not be opened: .*Nothing is watching your Fleet/)])
    expect(await marks()).toEqual([FLEET])
    // A page that is loaded again asks for it.
    expect(m.updateAll.state()).toMatchObject({ running: false, summaries: [s] })
    m.updateAll.seen('nope', true)
    m.updateAll.seen(s.id, false)
    await vi.waitFor(async () => expect(await marks()).toEqual([]))
    expect(m.updateAll.state().summaries).toEqual([s])
    m.updateAll.seen(s.id, true)
    expect(m.updateAll.state().summaries).toEqual([])
    expect(states.at(-1)!.seq).toBe(m.updateAll.state().seq)
  })

  it('an update of one app during the queue has its own message, as ever', async () => {
    await setup([LLM, LIB], [LLM, LIB])
    const info = await m.reopenInfo(LIB)
    // The owner's own click, while the first app is looked up.
    hooks[`fetch ${LLM}`] = async () => {
      await m.updateReopen(LIB, info.stop!.confirmId, false)
      await until(() => own.length > 0)
    }
    const s = await updateAll([LLM])
    expect(own).toEqual([{ appId: LIB, level: 'success', text: 'RulZ Model Library was updated and opened again.' }])
    // Updated by its own job, so it is not said to have been left alone.
    expect(s).toMatchObject({ level: 'success', title: 'Updated 1 app', lines: [] })
    expect(jobs.filter((j) => j.appId === LIB).every((j) => !j.batch && j.reopen)).toBe(true)
    // (these two may run at once: the queue only keeps its own jobs apart)
    atOnce = 1
  })
})

describe('the pure parts', () => {
  const looked = (id: string, over: Partial<LookedAt> = {}): LookedAt => ({ app: findApp(id)!, size: null, runs: true, refusal: null, port: null, ...over })
  const facts = (over: Partial<GrantFacts> = {}): GrantFacts => ({ dir: 'D', launchPath: 'L', version: '1', port: 7870, portChange: null, tray: [prog(1, 'a', { pid: 5, created: 'x' })], ...over })
  const end = (over: Partial<ReopenEnd>): ReopenEnd => ({ update: 'failed', reason: 'why', files: 'untouched', needsSetup: false, asked: true, app: 'open', openError: null, ...over })
  const at = { mono: 1000, wall: 1000 }

  it('groups the apps', () => {
    expect(planGroups('1', [looked(ZIP, { runs: false })], [])).toMatchObject({ dialog: false, now: [{ id: ZIP }] })
    const plan = planGroups('1', [looked('music-trainer'), looked(LIB), looked(ZIP), looked(LLM, { runs: null }), looked(FLEET, { refusal: 'No.' })], ['x'])
    expect(plan.reopen.map((a) => [a.id, a.ticked])).toEqual([['music-trainer', false], [LIB, true]])
    expect(firstTicks(plan)).toEqual([LIB])
    expect(plan.alone.map((a) => [a.id, a.window])).toEqual([[ZIP, true], [LLM, false], [FLEET, false]])
    expect(queueOrder(planGroups('1', [looked(ZIP, { runs: false }), looked(LIB), looked(FLEET), looked(LLM)], []), [LIB, FLEET]).map((a) => [a.id, a.reopen])).toEqual([[FLEET, true], [LIB, true], [ZIP, false]])
  })

  it('an answer holds for 60 minutes on both clocks and for the very same app', () => {
    const grant = { at, facts: facts() }
    const plus = (mono: number, w = mono): { mono: number; wall: number } => ({ mono: 1000 + mono * 60_000, wall: 1000 + w * 60_000 })
    expect(grantHolds(grant, facts(), plus(59))).toBe('ok')
    for (const t of [plus(61), plus(59, 61), plus(61, 59), plus(-1, 5), plus(5, -1), { mono: NaN, wall: 1000 }]) {
      expect(answerOld(at, t)).toBe(true)
      expect(grantHolds(grant, facts(), t)).toBe('old')
    }
    const other: Partial<GrantFacts>[] = [
      { dir: 'E' },
      { launchPath: 'M' },
      { version: '2' },
      { port: 7871 },
      { port: null },
      { portChange: { now: 7870, next: 7871 } },
      { tray: [] },
      { tray: [prog(1, 'a', { pid: 5, created: 'y' })] },
      { tray: [prog(1, 'a', { pid: 6, created: 'x' })] },
      { tray: [...facts().tray, prog(1, 'a')] }
    ]
    for (const o of other) expect(grantHolds(grant, facts(o), plus(1))).toBe('changed')
    expect(grantHolds({ at, facts: facts({ tray: [], port: null }) }, facts({ tray: [], port: null }), plus(1))).toBe('changed')
  })

  it('names every app that was not updated or was left closed, whatever happened', () => {
    const app = findApp(FLEET)!
    const fine = ['opened', 'again', 'starting', 'away']
    for (const update of ['done', 'failed', 'cancelled'] as const)
      for (const files of ['untouched', 'changing', 'complete'] as const)
        for (const state of ['open', 'closed', 'unknown', 'again', 'away', 'opened', 'starting', 'not-opened'] as const) {
          const e = end({ update, files, app: state })
          const s = updateAllSummary('1', [
            { id: 'x', name: 'X', how: 'failed', reason: 'no' },
            { id: FLEET, name: app.name, how: 'reopen', app, end: e }
          ])
          const mine = s.lines.filter((l) => l.includes(app.name))
          expect(mine).toHaveLength(update === 'done' && state === 'opened' ? 0 : 1)
          if (leftClosed(e)) {
            expect(s.lines[0]).toBe(mine[0])
            expect(s.notice.startsWith(mine[0])).toBe(true)
            expect(mine[0]).toContain('Nothing is watching your Fleet until you open it.')
          } else if (fine.includes(state)) expect(mine.join()).not.toContain('Fleet')
          expect(s.title).toBe(update === 'done' ? 'Updated 1 of 2 apps' : 'Updated 0 of 2 apps')
        }
    const rest: UpdateAllResult[] = [
      { id: 'a', name: 'A', how: 'updated' },
      { id: 'b', name: 'B', how: 'cancelled' },
      { id: 'c', name: 'C', how: 'not-reached' },
      { id: 'd', name: 'D', how: 'unticked' },
      { id: 'e', name: 'E', how: 'alone', reason: 'Why not', window: false },
      { id: 'f', name: 'F', how: 'alone', reason: 'w', window: true }
    ]
    const s = updateAllSummary('1', rest)
    expect(s).toMatchObject({ level: 'info', title: 'Updated 1 of 3 apps' })
    for (const n of ['B', 'C', 'D', 'E', 'F']) expect(s.lines.filter((l) => new RegExp(`\\b${n}\\b`).test(l))).toHaveLength(1)
    expect(updateAllSummary('1', [])).toMatchObject({ level: 'info', title: 'Nothing was left to update' })
  })

  it('a later look only changes what was open, and only when nothing runs for certain', () => {
    const open_ = end({ app: 'open' })
    expect(endLater(open_, false).app).toBe('closed')
    expect(endLater(end({ app: 'starting', update: 'done' }), false).app).toBe('not-opened')
    for (const runs of [true, null, undefined]) expect(endLater(open_, runs)).toBe(open_)
    const never = end({ app: 'open', asked: false })
    expect(endLater(never, false)).toBe(never)
  })

  it('an app that was not running has texts of its own', () => {
    const app = findApp(ZIP)!
    expect(reopenOutcome(app, end({ update: 'done', app: 'away' }))).toMatchObject({ level: 'info', text: 'RulZ Image Grid was updated. It was not running any more, so it was not opened.' })
    expect(reopenOutcome(app, end({ app: 'away', files: 'changing' })).text).toBe('The update of RulZ Image Grid stopped while its files were being changed. why. Click Update again before you open it.')
    expect(reopenOutcome(app, end({ app: 'away' })).text).toBe('RulZ Image Grid was not updated: why.')
  })
})

describe('the window', () => {
  const plan: UpdateAllPlan = {
    id: 'p',
    dialog: true,
    now: [],
    reopen: [
      { id: FLEET, name: name(FLEET), size: null, ticked: false, warning: 'Careful.', port: null },
      { id: LLM, name: name(LLM), size: 2048, ticked: true, warning: null, port: { now: 1, next: 2 } }
    ],
    alone: [{ id: LIB, name: name(LIB), reason: 'A job runs.', window: false }],
    space: ['D: is nearly full.']
  }
  let answers: Record<string, unknown>
  let asked: unknown[][]
  let on: Record<string, (payload: unknown) => void>
  let toasts: { level: string; text: string; options?: Record<string, unknown> }[]
  let page: EventTarget & { visibilityState: string }

  /** The page's store, loaded anew: a reload. */
  async function load() {
    vi.resetModules()
    on = {}
    toasts = []
    const say = (level: string) => (text: string, options?: Record<string, unknown>) => void toasts.push({ level, text, options })
    vi.doMock('sonner', () => ({ toast: { success: say('success'), info: say('info'), warning: say('warning'), error: say('error') } }))
    // (names the type check does not follow: this file is checked without the browser's types)
    const file: string = '../src/renderer/src/stores/apps'
    const { useApps } = await import(file)
    await useApps.getState().init()
    await new Promise((resolve) => setImmediate(resolve))
    return useApps
  }
  beforeEach(() => {
    asked = []
    answers = {
      'apps:list': [],
      'apps:space': [],
      'requirements:check': [],
      'apps:reopenMissed': [],
      'settings:get': { theme: 'dark', checkUpdatesOnStart: false },
      'apps:updateAllState': { seq: 0, running: false, summaries: [] }
    }
    page = Object.assign(new EventTarget(), { visibilityState: 'visible', documentElement: { classList: { toggle() {} }, style: {} } })
    vi.stubGlobal('location', { search: '' })
    vi.stubGlobal('document', page)
    vi.stubGlobal('window', {
      rulz: {
        on: (channel: string, f: (payload: unknown) => void) => ((on[channel] = f), () => undefined),
        invoke: async (channel: string, ...args: unknown[]) => {
          asked.push([channel, ...args])
          if (answers[channel] instanceof Error) throw answers[channel]
          return answers[channel]
        }
      }
    })
  })
  afterEach(() => {
    vi.unstubAllGlobals()
    vi.doUnmock('sonner')
  })
  const calls = (channel: string): unknown[][] => asked.filter((a) => a[0] === channel)

  it('goes the old way when no app is open, and shows the dialog otherwise', async () => {
    const useApps = await load()
    const view = { app: findApp(ZIP), installed: { needsSetup: false }, updateAvailable: true, held: false, job: null }
    useApps.setState({ apps: [view] })
    answers['apps:updateAllInfo'] = { ...plan, dialog: false }
    const run = useApps.getState().updateAll()
    expect(useApps.getState().checkingAll).toBe(true)
    await useApps.getState().updateAll()
    await vi.waitFor(() => expect(calls('apps:update')).toEqual([['apps:update', ZIP]]))
    expect(useApps.getState()).toMatchObject({ updatingAll: true, checkingAll: false, updateAllPlan: null })
    on['job:update']({ appId: ZIP, action: 'update', phase: 'done', label: '', progress: 1 })
    await run
    expect(useApps.getState().updatingAll).toBe(false)
    expect(toasts.map((t) => t.text)).toEqual(['RulZ Image Grid updated'])
    expect(calls('apps:updateAllInfo')).toHaveLength(1)

    answers['apps:updateAllInfo'] = plan
    await useApps.getState().updateAll()
    expect(useApps.getState()).toMatchObject({ updatingAll: false, updateAllPlan: plan })
    expect(calls('apps:update')).toHaveLength(1)
  })

  it('a refused look is told, and the button works again', async () => {
    const useApps = await load()
    answers['apps:updateAllInfo'] = new Error(ALL_RUNNING)
    await useApps.getState().updateAll()
    expect(toasts.map((t) => t.text)).toEqual([ALL_RUNNING])
    expect(useApps.getState().checkingAll).toBe(false)
  })

  it('says nothing per app of such a queue, and shows its summary once until it is closed, also after a reload', async () => {
    const s = updateAllSummary('s1', [{ id: 'x', name: 'X', how: 'failed', reason: 'no' }])
    answers['apps:updateAllState'] = { seq: 1, running: true, summaries: [] }
    let useApps = await load()
    expect(useApps.getState().batchRunning).toBe(true)
    await useApps.getState().updateAll()
    expect(calls('apps:updateAllInfo')).toEqual([])
    for (const phase of ['installing', 'done', 'error']) on['job:update']({ appId: ZIP, action: 'update', phase, label: '', progress: 1, batch: true })
    expect(toasts).toEqual([])
    const state = { seq: 2, running: false, summaries: [s] }
    on['apps:updateAllState'](state)
    on['apps:updateAllState'](state)
    on['apps:updateAllState']({ seq: 1, running: true, summaries: [] })
    expect(useApps.getState().batchRunning).toBe(false)
    expect(toasts).toHaveLength(1)
    expect(toasts[0]).toMatchObject({ level: 'warning', text: 'Updated 0 of 1 app', options: { id: 's1', duration: Infinity, closeButton: true, description: 'X was not updated: no.' } })
    expect(calls('apps:updateAllSeen')).toEqual([['apps:updateAllSeen', 's1', false]])

    answers['apps:updateAllState'] = state
    useApps = await load()
    expect(toasts).toHaveLength(1)
    ;(toasts[0].options!.onDismiss as () => void)()
    expect(calls('apps:updateAllSeen').at(-1)).toEqual(['apps:updateAllSeen', 's1', true])
  })

  it('counts a summary as seen only when the page can be seen', async () => {
    page.visibilityState = 'hidden'
    answers['apps:updateAllState'] = { seq: 1, running: false, summaries: [updateAllSummary('s1', [])] }
    await load()
    expect(toasts).toHaveLength(1)
    expect(calls('apps:updateAllSeen')).toEqual([])
    page.visibilityState = 'visible'
    page.dispatchEvent(new Event('visibilitychange'))
    expect(calls('apps:updateAllSeen')).toEqual([['apps:updateAllSeen', 's1', false]])
  })

  it('shows the groups that have apps, the ticks, the warnings and the reasons', async () => {
    const file: string = '../src/renderer/src/components/UpdateAllDialog'
    const { UpdateAllGroups } = await import(file)
    const html = renderToStaticMarkup(createElement(UpdateAllGroups, { plan, ticked: [LLM], onTick: () => undefined }))
    expect(html).not.toContain('Updated now')
    expect([...html.matchAll(/<h3[^>]*>([^<]*)/g)].map((x) => x[1])).toEqual(['Closed, updated and opened again', 'Left alone'])
    expect([...html.matchAll(/aria-checked="(\w+)"/g)].map((x) => x[1])).toEqual(['false', 'true'])
    for (const text of ['Careful.', 'RulZ LLM Trainer (2 KB)', 'port 1 now', 'A job runs.', 'D: is nearly full.']) expect(html).toContain(text)
  })
})
