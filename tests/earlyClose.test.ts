import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { earlyCloseText, isEarlyFailure } from '@shared/running'
import type { AppView, ClosedEarly, InstalledInfo } from '@shared/types'
import type { ProcessTools } from '../src/main/apps'
import type { HealthDeps } from '../src/main/healthCheck'
import { Maintenance } from '../src/main/maintenance'
import { Store } from '../src/main/store'

vi.mock('electron', () => ({ shell: {}, app: { getPath: () => tmpdir() } }))
// Nothing is really started: each start hands back a stand-in for the program, which the test lets end.
vi.mock('../src/main/process', async (original) => ({
  ...(await original<typeof import('../src/main/process')>()),
  launchDetached: vi.fn(),
  programsRunningFrom: vi.fn(async () => [])
}))

const { AppManager, LAUNCH_REPEAT_MS } = await import('../src/main/apps')
const { launchDetached } = await import('../src/main/process')
const starts = vi.mocked(launchDetached)

describe('isEarlyFailure', () => {
  it.each([
    [0, 1000, false],
    [1, 1000, true],
    [null, 1000, false],
    [0xc000013a, 1000, false],
    [-1073741510, 1000, false],
    [0xc0000005, 1000, true],
    [1, 60_000, true],
    [1, 60_001, false]
  ])('code %s after %i ms: %s', (code, ms, expected) => {
    expect(isEarlyFailure({ code, ms })).toBe(expected)
  })
})

describe('earlyCloseText', () => {
  it.each([
    [1, 4, 'App closed 4 s after starting (exit code 1).'],
    [1, 0, 'App closed 1 s after starting (exit code 1).'],
    [0xc0000005, 2, 'App closed 2 s after starting (exit code 0xC0000005).'],
    [-1, 2, 'App closed 2 s after starting (exit code 0xFFFFFFFF).']
  ])('code %i after %i s', (code, seconds, text) => {
    expect(earlyCloseText('App', { code, seconds })).toBe(text)
  })
})

const ID = 'image-preparer'
let dir: string
let clock: number
/** The waits asked of the tools, to be let through by the test. */
let waits: (() => void)[]
let child: EventEmitter
let told: [string, ClosedEarly, boolean][]
/** What a look for the app answers. */
let runs: boolean | null
let emitted: number

beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), 'rulz-early-'))
  clock = 50_000
  waits = []
  told = []
  runs = false
  emitted = 0
  vi.spyOn(performance, 'now').mockImplementation(() => clock)
  starts.mockReset()
  starts.mockImplementation(() => {
    const c = new EventEmitter()
    child = c
    queueMicrotask(() => c.emit('spawn'))
    return c as unknown as ChildProcess
  })
})
afterEach(async () => {
  vi.restoreAllMocks()
  await rm(dir, { recursive: true, force: true })
})

const tools: ProcessTools = {
  list: async () => [],
  act: async () => [],
  realpath: (p) => p,
  trays: async () => [],
  signal: async () => 'gone',
  status: async () => null,
  readSettings: async () => null,
  sleep: () => new Promise<void>((resolve) => waits.push(resolve))
}

async function manager(): Promise<InstanceType<typeof AppManager>> {
  const store = new Store(join(dir, 'data'))
  await store.init()
  const appDir = join(dir, ID)
  await mkdir(appDir)
  const launchPath = join(appDir, 'app.exe')
  await writeFile(launchPath, '')
  const info: InstalledInfo = {
    dir: appDir,
    launchPath,
    launchArgs: [],
    version: 'v1.0.0',
    method: 'zip',
    managed: true,
    installedAt: '2026-12-06T00:00:00.000Z',
    shortcuts: { desktop: null, startMenu: null },
    components: [],
    needsSetup: false
  }
  await store.setInstalled(ID, info)
  const m = new AppManager({
    store,
    catalogDir: join(dir, 'catalog'),
    downloadsDir: join(dir, 'downloads'),
    iconsDir: join(dir, 'icons'),
    emitApps: () => void emitted++,
    emitJob: () => undefined,
    emitLog: () => undefined,
    onClosedEarly: (...args) => told.push(args),
    procs: tools
  })
  vi.spyOn(m, 'runsNow').mockImplementation(async () => runs)
  return m
}

type Manager = InstanceType<typeof AppManager>
const notice = (m: Manager): ClosedEarly | null | undefined => m.views().find((v) => v.app.id === ID)!.closedEarly
const settle = (): Promise<void> => new Promise((resolve) => setImmediate(resolve))
/** The program ends `ms` after its start. */
function end(code: number | null, ms = 4000): void {
  clock += ms
  child.emit('exit', code, null)
}
/** Lets the wait before the look pass. */
async function wait(): Promise<void> {
  for (const go of waits.splice(0)) go()
  await settle()
}
async function closed(m: Manager): Promise<void> {
  await m.launch(ID)
  end(1)
  await wait()
}
/** A job of the app that ends at once. */
function job(m: Manager): void {
  const jobs = m as unknown as { startJob(id: string, action: string, work: () => Promise<void>): void }
  jobs.startJob(ID, 'repair', async () => undefined)
}

describe('an app that closes right after starting', () => {
  it('is told once, after the wait', async () => {
    const m = await manager()
    await m.launch(ID)
    end(1)
    expect(notice(m)).toBeNull()
    await wait()
    expect(notice(m)).toEqual({ code: 1, seconds: 4 })
    expect(told).toEqual([[ID, { code: 1, seconds: 4 }, false]])
  })

  it('passes on that the start was a background one', async () => {
    const m = await manager()
    await m.launch(ID, false, true)
    end(1)
    await wait()
    expect(told).toEqual([[ID, { code: 1, seconds: 4 }, true]])
  })

  it.each([
    ['it ended with code 0', 0, 4000],
    ['it ran longer than a minute', 1, 61_000]
  ])('is not told when %s', async (_why, code, ms) => {
    const m = await manager()
    await m.launch(ID)
    end(code, ms)
    await wait()
    expect(notice(m)).toBeNull()
    expect(told).toEqual([])
  })

  it.each([
    ['runs', true],
    ["can't be told", null]
  ])('is not told when whether the app runs: %s', async (_why, answer) => {
    runs = answer
    const m = await manager()
    await closed(m)
    expect(notice(m)).toBeNull()
    expect(told).toEqual([])
  })

  it('is not told when it ends during a Stop', async () => {
    const m = await manager()
    await m.launch(ID)
    const stopped = m.stop(ID).catch(() => undefined)
    end(1)
    await stopped
    await wait()
    expect(told).toEqual([])
  })

  it('is not told when a Stop was made since the start', async () => {
    const m = await manager()
    await m.launch(ID)
    ;(m as unknown as { afterStop(id: string, left: number | null): void }).afterStop(ID, null)
    end(1)
    await wait()
    expect(told).toEqual([])
  })

  it('is not told while the launcher quits', async () => {
    const m = await manager()
    await m.launch(ID)
    end(1)
    await m.cancelAll()
    await wait()
    expect(told).toEqual([])
  })

  it('is not told when a job started meanwhile', async () => {
    const m = await manager()
    await m.launch(ID)
    end(1)
    job(m)
    await settle()
    await wait()
    expect(told).toEqual([])
  })

  it('is not told when the app was started again before the look', async () => {
    const m = await manager()
    await m.launch(ID)
    end(1, LAUNCH_REPEAT_MS)
    await m.launch(ID)
    await wait()
    expect(notice(m)).toBeNull()
    expect(told).toEqual([])
  })

  // An uninstall is a job too.
  it.each([
    ['a new start', async (m: Manager) => m.launch(ID)],
    ['a job', async (m: Manager) => job(m)],
    ['Dismiss', async (m: Manager) => m.dismissClosedEarly(ID)],
    ['a Stop', async (m: Manager) => void (await m.stop(ID).catch(() => undefined))]
  ])('is forgotten by %s', async (_what, action) => {
    const m = await manager()
    await closed(m)
    clock += LAUNCH_REPEAT_MS
    const before = emitted
    await action(m)
    await settle()
    expect(notice(m)).toBeNull()
    expect(emitted).toBeGreaterThan(before)
  })

  it('stays, and can be dismissed, when the next start could not even be tried', async () => {
    const m = await manager()
    await closed(m)
    clock += LAUNCH_REPEAT_MS
    starts.mockImplementationOnce(() => {
      throw new Error('spawn UNKNOWN')
    })
    await expect(m.launch(ID)).rejects.toThrow()
    expect(notice(m)).toEqual({ code: 1, seconds: 4 })
    const before = emitted
    m.dismissClosedEarly(ID)
    expect(notice(m)).toBeNull()
    expect(emitted).toBeGreaterThan(before)
  })

  it('is forgotten for good once the app is seen running', async () => {
    const m = await manager()
    await closed(m)
    // The programs of an app are told by Windows paths, so its record gets one (the start above needed a real file).
    const store = (m as unknown as { o: { store: Store } }).o.store
    const exe = 'C:\\Apps\\Preparer\\app.exe'
    await store.setInstalled(ID, { ...store.getInstalled(ID)!, dir: 'C:\\Apps\\Preparer', launchPath: exe })
    vi.spyOn(tools, 'list').mockResolvedValueOnce([{ pid: 7, ppid: 1, path: exe,cmd: exe, created: '1', window: true }])
    clock += 1000
    await m.pollRunning()
    expect(m.views().find((v) => v.app.id === ID)!.running).toBe(true)
    expect(notice(m)).toBeNull()
    await m.pollRunning()
    expect(m.views().find((v) => v.app.id === ID)!.running).toBe(false)
    expect(notice(m)).toBeNull()
  })
})

describe('the check of one app (Maintenance.checkOne)', () => {
  const view = {
    app: { id: ID, name: 'RulZ Image Preparer', install: { kind: 'zip' } },
    installed: { dir: 'C:\\x', launchPath: 'C:\\x\\a.exe' },
    missing: false
  } as unknown as AppView
  const gone = { app: { id: 'image-grid', name: 'RulZ Image Grid' }, installed: null } as unknown as AppView

  function maintenance(exists: () => Promise<boolean>, rows: unknown[]): Maintenance {
    return new Maintenance({
      userData: dir,
      views: () => [view, gone],
      anyBusy: () => false,
      setLock: () => undefined,
      trash: async () => undefined,
      open: async () => '',
      env: {},
      home: dir,
      emitRow: (row) => rows.push(row),
      emitProgress: () => undefined,
      deps: { exists, free: async () => 100e9, wsl: async () => [] } as unknown as HealthDeps
    })
  }

  it('gives the row, sends nothing and shares a run', async () => {
    const rows: unknown[] = []
    const exists = vi.fn(async () => false)
    const m = maintenance(exists, rows)
    const [a, b] = [m.checkOne(ID), m.checkOne(ID)]
    expect(a).toBe(b)
    expect((await a).level).toBe('danger')
    expect(rows).toEqual([])
    expect(exists).toHaveBeenCalledTimes(1)
  })

  it('runs beside the check of all apps', async () => {
    const rows: unknown[] = []
    const m = maintenance(async () => false, rows)
    const all = m.check()
    const one = m.checkOne(ID)
    expect((await one).appId).toBe(ID)
    expect(await all).toHaveLength(1)
    expect(rows).toHaveLength(1)
  })

  it('says plainly what it cannot check', async () => {
    const m = maintenance(async () => true, [])
    await expect(m.checkOne('image-grid')).rejects.toThrow("RulZ Image Grid isn't installed.")
    await expect(m.checkOne('nope')).rejects.toThrow("The launcher doesn't know that app.")
  })
})
