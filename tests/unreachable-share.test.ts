import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { mkdir, mkdtemp, realpath, rm, stat, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { CATALOG } from '@shared/catalog'
import type { ActItem, ProcInfo } from '@shared/running'
import type { AppView, InstalledInfo } from '@shared/types'
import { Store } from '../src/main/store'

const trash = vi.fn(async (_path: string) => undefined)
vi.mock('electron', () => ({ shell: { trashItem: (p: string) => trash(p), openExternal: vi.fn() }, app: { getPath: () => tmpdir() } }))
// Nothing is really started: each start hands back a stand-in for the program.
vi.mock('../src/main/process', async (original) => ({
  ...(await original<typeof import('../src/main/process')>()),
  launchDetached: vi.fn(),
  programsRunningFrom: vi.fn(async () => [])
}))

const { AppManager } = await import('../src/main/apps')
const { Reach } = await import('../src/main/reach')
const { launchDetached } = await import('../src/main/process')
const starts = vi.mocked(launchDetached)
type Tools = import('../src/main/apps').ProcessTools

/** Everything under this share never answers: the server is off. */
const SHARE = '\\\\dead\\share'
const onShare = (p: string): boolean => p.toLowerCase().startsWith(`${SHARE}\\`)
const GRID = 'image-grid' // a window app that is its own .exe: on the dead share
const CAP = 'training-captioner' // a window app on this PC's disk
const LIMIT = 60

let root: string
let sent: AppView[][]
/** The file calls that reached the "disk" of the dead share (they never end). */
let shareCalls: string[]
let pcs: ProcInfo[]
let acts: ActItem[][]
let realOverride: ((path: string) => string | null | undefined) | null
const never = <T>(): Promise<T> => new Promise<T>(() => undefined)

const reach = (): InstanceType<typeof Reach> =>
  new Reach({
    limitMs: LIMIT,
    stat: (p) => {
      if (onShare(p)) {
        shareCalls.push(p)
        return never()
      }
      return stat(p)
    },
    realpath: (p) => {
      if (onShare(p)) {
        shareCalls.push(p)
        return never()
      }
      return realpath(p)
    }
  })

function tools(r: InstanceType<typeof Reach>): Tools {
  return {
    list: async () => pcs,
    act: async (items) => {
      acts.push(items)
      return items.map((i) => ({ pid: i.pid, status: 'done' as const }))
    },
    realpath: async (p) => {
      const over = realOverride?.(p)
      return over !== undefined ? over : r.real(p)
    },
    trays: async (names) => names.map(() => 'gone' as const),
    signal: async () => 'gone',
    status: async () => null,
    readSettings: async () => null,
    sleep: async () => undefined
  }
}

const gridDir = `${SHARE}\\apps\\${GRID}`
const info = (dir: string, launchPath: string, over: Partial<InstalledInfo> = {}): InstalledInfo => ({
  dir,
  launchPath,
  launchArgs: [],
  version: 'v1.0.0',
  method: 'zip',
  managed: true,
  installedAt: '2026-12-22T00:00:00.000Z',
  shortcuts: { desktop: null, startMenu: null },
  components: [],
  needsSetup: false,
  ...over
})

async function manager(gridOver: Partial<InstalledInfo> = {}): Promise<{ m: InstanceType<typeof AppManager>; store: Store }> {
  const store = new Store(join(root, 'data'))
  await store.init()
  await store.setInstalled(GRID, info(gridDir, `${gridDir}\\RulZ Image Grid.exe`, gridOver))
  const capDir = join(root, CAP)
  await mkdir(join(capDir, '.venv', 'Scripts'), { recursive: true })
  await writeFile(join(capDir, '.venv', 'Scripts', 'pythonw.exe'), '')
  await store.setInstalled(CAP, info(capDir, join(capDir, '.venv', 'Scripts', 'pythonw.exe')))
  const r = reach()
  const m = new AppManager({
    store,
    catalogDir: join(root, 'catalog'),
    downloadsDir: join(root, 'downloads'),
    iconsDir: join(root, 'icons'),
    emitApps: (list) => sent.push(list),
    emitJob: () => undefined,
    emitLog: () => undefined,
    procs: tools(r),
    reach: r
  })
  return { m, store }
}

const view = (m: InstanceType<typeof AppManager>, id: string): AppView => m.views().find((v) => v.app.id === id)!

function child(): ChildProcess {
  const c = new EventEmitter()
  queueMicrotask(() => c.emit('spawn'))
  return c as unknown as ChildProcess
}

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), 'rulz-share-'))
  sent = []
  shareCalls = []
  pcs = []
  acts = []
  realOverride = null
  trash.mockClear()
  starts.mockReset()
  starts.mockImplementation(() => child())
})
afterEach(async () => {
  vi.restoreAllMocks()
  await rm(root, { recursive: true, force: true })
})

describe('an installed app on a network share whose server is off', () => {
  it('shows the cards at once, and "Files missing" after a look, with one more send', async () => {
    const { m } = await manager()
    const t0 = performance.now()
    expect(view(m, GRID).missing).toBe(false)
    expect(performance.now() - t0).toBeLessThan(LIMIT)
    await m.lookAtInstalls()
    expect(view(m, GRID).missing).toBe(true)
    expect(view(m, CAP).missing).toBe(false)
    expect(sent).toHaveLength(1)
    expect(sent[0].find((v) => v.app.id === GRID)!.missing).toBe(true)
    // Nothing new found: nothing more is sent.
    await m.lookAtInstalls()
    expect(sent).toHaveLength(1)
    // One call only reached the share, though more than one question was asked about it.
    expect(shareCalls).toHaveLength(1)
  })

  it('still finds the other apps running, without waiting for the share', async () => {
    const { m } = await manager()
    pcs = [{ pid: 7, ppid: 1, path: join(root, CAP, '.venv', 'Scripts', 'pythonw.exe'), cmd: 'pythonw.exe main.py', window: true, created: 't0' }]
    await m.pollRunning()
    expect(view(m, CAP).running).toBe(true)
    expect(view(m, GRID).running).toBe(false)
    // The next look does not ask the share again (a call is still overdue), and is fast.
    const calls = shareCalls.length
    const t0 = performance.now()
    await m.pollRunning()
    expect(performance.now() - t0).toBeLessThan(LIMIT)
    expect(shareCalls).toHaveLength(calls)
  })

  it('refuses to start after the limit, with the sentence for the share, and starts nothing', async () => {
    const { m } = await manager()
    const t0 = performance.now()
    await expect(m.launch(GRID)).rejects.toThrow(`The drive or network share with RulZ Image Grid doesn't answer (${gridDir}\\RulZ Image Grid.exe). Connect it, then try again.`)
    expect(performance.now() - t0).toBeGreaterThanOrEqual(LIMIT - 10)
    expect(starts).not.toHaveBeenCalled()
  })

  it('refuses repair, update and locate in the same words, and an unplugged drive keeps its old message', async () => {
    const { m } = await manager()
    await expect(m.update(GRID)).rejects.toThrow(/doesn't answer/)
    await expect(m.locate(GRID, `${SHARE}\\x\\RulZ Image Grid.exe`)).rejects.toThrow(/doesn't answer/)
    const { m: m2 } = await manager({ launchPath: 'Z:\\no-such-drive\\RulZ Image Grid.exe' })
    await expect(m2.launch(GRID)).rejects.toThrow(/is missing\. Reinstall RulZ Image Grid/)
  })

  it('starts one copy when two starts come together', async () => {
    const { m } = await manager()
    const results = await Promise.allSettled([m.launch(CAP), m.launch(CAP)])
    expect(results.map((r) => r.status)).toEqual(['fulfilled', 'fulfilled'])
    expect(starts).toHaveBeenCalledTimes(1)
  })

  it('keeps the record of an install that was found outside the launcher', async () => {
    const { m, store } = await manager({ managed: false, method: 'external' })
    const before = store.getInstalled(GRID)
    await (m as unknown as { reconcileInstalls(registry: boolean): Promise<void> }).reconcileInstalls(false)
    expect(store.getInstalled(GRID)).toBe(before)
    expect(store.getInstalled(GRID)?.launchPath).toBe(`${gridDir}\\RulZ Image Grid.exe`)
  })

  it('uninstalls: the shortcuts and the record go, its files stay, and the log says so', async () => {
    const { m, store } = await manager()
    await m.uninstall(GRID)
    for (let i = 0; i < 100 && store.getInstalled(GRID); i++) await new Promise((r) => setTimeout(r, 20))
    expect(store.getInstalled(GRID)).toBeNull()
    expect(trash).not.toHaveBeenCalled()
    expect(m.getLog(GRID).join('\n')).toMatch(/didn't answer .* its files stay there/)
  })

  it('does not stop anything of it: the folder cannot be told apart, so Stop refuses', async () => {
    const { m } = await manager()
    pcs = [{ pid: 9, ppid: 1, path: `${gridDir}\\RulZ Image Grid.exe`, cmd: 'grid', window: true, created: 't0' }]
    await expect(m.stop(GRID)).rejects.toThrow(/folder really is/)
    await expect(m.stopInfo(GRID)).rejects.toThrow(/folder really is/)
    expect(acts).toEqual([])
  })
})

describe('Stop when a real path cannot be resolved', () => {
  it('never acts on a program whose own real path is unknown', async () => {
    const { m, store } = await manager()
    // The grid is on this PC's disk here.
    const dir = join(root, GRID)
    await mkdir(dir, { recursive: true })
    await writeFile(join(dir, 'RulZ Image Grid.exe'), '')
    await store.setInstalled(GRID, info(dir, join(dir, 'RulZ Image Grid.exe')))
    const exe = join(dir, 'RulZ Image Grid.exe')
    // The program is named in another spelling of the same file, so that its own real path is asked for apart from the install's.
    const program = exe.toUpperCase().replace('\\ROOT', '\\root')
    pcs = [{ pid: 9, ppid: 1, path: program, cmd: 'grid', window: true, created: 't0' }]
    const first = await m.stopInfo(GRID)
    expect(first.programs).toEqual(['RULZ IMAGE GRID.EXE'])
    expect(first.confirmId).not.toBeNull()
    // Its real path resolves for the Stop's own question and for sorting it, then stops resolving (its drive stopped
    // answering) just before it would be asked to close: nothing is sent.
    let asked = 0
    realOverride = (p) => (p === program ? (++asked <= 2 ? undefined : null) : undefined)
    const result = await m.stop(GRID, false, first.confirmId)
    expect(asked).toBeGreaterThanOrEqual(3)
    expect(acts.flat()).toEqual([])
    expect(result.stopped).toBe(false)
  })

  it('never acts when the folder itself leads somewhere else since the question', async () => {
    const { m, store } = await manager()
    const dir = join(root, GRID)
    await mkdir(dir, { recursive: true })
    const exe = join(dir, 'RulZ Image Grid.exe')
    await writeFile(exe, '')
    await store.setInstalled(GRID, info(dir, exe))
    pcs = [{ pid: 9, ppid: 1, path: exe, cmd: 'grid', window: true, created: 't0' }]
    // How often a whole Stop asks for the folder, up to the act.
    let asked = 0
    realOverride = (p) => {
      if (p === dir) asked++
      return undefined
    }
    const first = await m.stopInfo(GRID)
    const perQuestion = asked
    asked = 0
    // The Stop asks the same as the question twice at most (its own check, then the question's); after that it is about to act.
    realOverride = (p) => (p === dir && ++asked > perQuestion + 1 ? join(root, 'elsewhere') : undefined)
    const result = await m.stop(GRID, false, first.confirmId)
    expect(asked).toBeGreaterThan(perQuestion + 1)
    expect(acts.flat()).toEqual([])
    expect(result.stopped).toBe(false)
  })
})

describe('an app installed inside another app folder while that folder was looked at', () => {
  it('counts as inside, although the folder was gone a moment before', async () => {
    const { m, store } = await manager()
    const outer = join(root, 'outer')
    const inner = join(outer, 'inner')
    await store.setInstalled(GRID, info(inner, join(inner, 'a.exe')))
    type Inner = {
      app(id: string): unknown
      looksInside(app: unknown, dir: string): Promise<Map<unknown, string>>
      assertNothingInside(app: unknown, dir: string, what: string, looks: Map<unknown, string>): void
    }
    const x = m as unknown as Inner
    const other = x.app(CAP)
    const looks = await x.looksInside(other, outer)
    expect([...looks.values()]).toEqual(['gone'])
    expect(() => x.assertNothingInside(other, outer, 'this', looks)).not.toThrow()
    await store.setInstalled(GRID, info(inner, join(inner, 'a.exe')))
    expect(() => x.assertNothingInside(other, outer, 'this', looks)).toThrow()
  })
})

describe('a share that goes off in the middle of an install', () => {
  it('ends the setup with the sentence instead of starting a program there', async () => {
    const { m } = await manager()
    const app = CATALOG.find((a) => a.install.kind === 'source' && a.install.setup.length)!
    const ctx = { set: () => undefined, log: () => undefined, signal: new AbortController().signal, appId: app.id }
    const x = m as unknown as { runSetupSteps(c: unknown, a: unknown, i: InstalledInfo): Promise<void> }
    const at = `${SHARE}\\apps\\other`
    await expect(x.runSetupSteps(ctx, app, info(at, `${at}\\a.bat`))).rejects.toThrow(/doesn't answer/)
  })
})
