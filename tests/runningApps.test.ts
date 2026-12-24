import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  CLOSE_WAIT_MS,
  readStatusAnswer,
  RUNNING_EVERY_MS,
  TRAY_WAIT_MS,
  trayNames,
  type ActItem,
  type ProcInfo,
  type StatusAnswer,
  type TrayNames
} from '@shared/running'
import type { AppView, InstalledInfo, StopResult } from '@shared/types'
import { Store } from '../src/main/store'

vi.mock('electron', () => ({ shell: { openExternal: vi.fn() }, app: { getPath: () => tmpdir() } }))

const { AppManager } = await import('../src/main/apps')
type Tools = import('../src/main/apps').ProcessTools

const WEB = 'rulz-trainer' // a browser app (default port 7870, tray "RulZ AI Trainer")
const LIB = 'model-library' // a browser app with a saved port setting (default 8785)
const WIN = 'image-grid' // a window app that is its own .exe
const CAP = 'training-captioner' // a window app started with .venv\Scripts\pythonw.exe

/**
 * A stand-in tray on the fake PC: found by its mutex name. `events` false is an older tray (no quit event). When one of
 * its events is set it quits (and its programs end with it), ignores it, or quits after a few looks at its mutex.
 */
interface FakeTray {
  names: TrayNames
  events: boolean
  onSignal: 'quit' | 'ignore' | { afterLooks: number }
  /** The programs that end with it. */
  pids: number[]
}

let root: string
let sent: AppView[][]
let clock: number
/** The programs "running" on the fake PC, whatever folder they are in. */
let pcs: ProcInfo[]
let fakeTrays: FakeTray[]
let listCalls: number
let closes: number[]
let kills: number[]
let actItems: ActItem[]
/** Called when an act round begins (to change the PC between the question and the act). */
let onAct: (() => void) | null
/** The act round cannot be made at all. */
let actFails: boolean
/** The real path of a path (links followed); null: it can't be resolved. */
let realMap: (path: string) => string | null
/** What GET /_rulz/status answers, by port (absent: nothing answers). */
let statusAnswers: Map<number, StatusAnswer>
let statusCalls: number[]
/** Every tray probe run: the mutex names asked about. */
let trayCalls: string[][]
/** The probe run fails (null), or answers "error" for every tray. */
let trayFails: boolean
let trayErrors: boolean
/** Every quit event set. */
let signals: string[]
let signalFails: boolean
/** Called after a quit event was set (to change the PC between the signal and the wait). */
let afterSignal: (() => void) | null
let savedSettings: string | null
let listGate: Promise<void> | null
/** Only this listing (1 = the first) waits for listGate; null: every one does. */
let gateCall: number | null
let readable: boolean
/** Called as each listing begins (to change the PC between two listings). */
let onList: ((call: number) => void) | null
/** What happens when a program is asked to close: it ends (true) or ignores it (false). */
let closeWorks: boolean
/** Programs that ignore both a close and a kill. */
let immortal: Set<number>
/** Whether a program's id is still in use (null: the tools cannot tell, and a clean Stop waits its full second). */
let alive: ((pid: number) => boolean) | null
/** Called after each wait (to change the PC while a stop waits). */
let onSleep: (() => void) | null
let sleeping: number
let maxSleeping: number

const dirOf = (id: string): string => join(root, id)
const proc = (pid: number, ppid: number, id: string, file: string, cmd = '', window = false, created = 't0'): ProcInfo => ({
  pid,
  ppid,
  path: join(dirOf(id), file),
  cmd,
  window,
  created
})
const json = (body: string, status = 200): StatusAnswer => readStatusAnswer(status, body)
const tray = (name: string, port: number, over: Partial<FakeTray> = {}): FakeTray => ({
  names: trayNames(name, port),
  events: true,
  onSignal: 'quit',
  pids: [],
  ...over
})
const looks = new Map<FakeTray, number>()

function tools(): Tools {
  return {
    list: async (dirs) => {
      listCalls++
      const call = listCalls
      onList?.(call)
      // What the PC looked like when the listing began.
      const snapshot = pcs
      if (listGate && (gateCall === null || gateCall === call)) await listGate
      if (!readable) return null
      // Like the real one, everything it returns is inside one of the folders asked for (the fake also leaks programs
      // under C:\Outside, to prove the manager filters too).
      return snapshot.filter((p) => dirs.some((d) => p.path.toLowerCase().startsWith(d.toLowerCase())) || p.path.startsWith('C:\\Outside'))
    },
    act: async (items) => {
      onAct?.()
      if (actFails) return null
      return items.map((it) => {
        actItems.push(it)
        const p = pcs.find((x) => x.pid === it.pid)
        if (!p) return { pid: it.pid, status: 'gone' as const }
        // The same checks as the real one: the program file and start time must be the ones listed.
        if (p.path.toLowerCase() !== it.path.toLowerCase() || p.created !== it.created) return { pid: it.pid, status: 'mismatch' as const }
        if (it.mode === 'kill') {
          kills.push(it.pid)
          if (!immortal.has(it.pid)) pcs = pcs.filter((x) => x.pid !== it.pid)
          return { pid: it.pid, status: 'done' as const }
        }
        if (!p.window) return { pid: it.pid, status: 'nowindow' as const }
        closes.push(it.pid)
        if (closeWorks && !immortal.has(it.pid)) pcs = pcs.filter((x) => x.pid !== it.pid)
        return { pid: it.pid, status: 'done' as const }
      })
    },
    realpath: (path) => realMap(path),
    trays: async (names) => {
      trayCalls.push(names.map((n) => n.mutex))
      if (trayFails) return null
      return names.map((n) => {
        if (trayErrors) return 'error' as const
        const t = fakeTrays.find((x) => x.names.mutex === n.mutex)
        if (!t) return 'gone' as const
        // A tray that quits a while after it was asked: gone after that many looks.
        if (typeof t.onSignal === 'object' && looks.has(t)) {
          const seen = looks.get(t)! + 1
          looks.set(t, seen)
          if (seen >= t.onSignal.afterLooks) {
            fakeTrays = fakeTrays.filter((x) => x !== t)
            pcs = pcs.filter((p) => !t.pids.includes(p.pid))
            return 'gone' as const
          }
        }
        return t.events && n.quitAsk === t.names.quitAsk ? ('ready' as const) : ('old' as const)
      })
    },
    signal: async (mutex, event) => {
      if (signalFails) return 'error'
      const t = fakeTrays.find((x) => x.names.mutex === mutex)
      if (!t) return 'gone'
      if (!t.events || event !== t.names.quitAsk) return 'old'
      signals.push(event)
      afterSignal?.()
      if (t.onSignal === 'quit') {
        fakeTrays = fakeTrays.filter((x) => x !== t)
        pcs = pcs.filter((p) => !t.pids.includes(p.pid))
      } else if (typeof t.onSignal === 'object') looks.set(t, 0)
      return 'signalled'
    },
    status: async (port) => {
      statusCalls.push(port)
      return statusAnswers.get(port) ?? null
    },
    readSettings: async () => savedSettings,
    sleep: async (ms) => {
      sleeping++
      maxSleeping = Math.max(maxSleeping, sleeping)
      clock += ms
      onSleep?.()
      await Promise.resolve()
      sleeping--
    },
    ...(alive ? { alive } : {})
  }
}

async function manager(
  ids: string[] = [WEB, LIB, WIN, CAP],
  install: (id: string, dir: string) => Partial<InstalledInfo> = () => ({}),
  onStatus?: (id: string, port: number, answer: StatusAnswer | null) => void
): Promise<InstanceType<typeof AppManager>> {
  const store = new Store(join(root, 'data'))
  await store.init()
  for (const id of ids) {
    const dir = dirOf(id)
    await mkdir(dir, { recursive: true })
    // The program the catalog starts: the image grid is its own .exe, the captioner pythonw.exe, the browser apps a .bat.
    const launchPath =
      id === WIN ? join(dir, 'RulZ Image Grid.exe') : id === CAP ? join(dir, '.venv', 'Scripts', 'pythonw.exe') : join(dir, 'start.bat')
    await mkdir(dirname(launchPath), { recursive: true })
    await writeFile(launchPath, '')
    const info: InstalledInfo = {
      dir,
      launchPath,
      launchArgs: [],
      version: 'v1.0.0',
      method: 'zip',
      managed: true,
      installedAt: '2026-12-14T00:00:00.000Z',
      shortcuts: { desktop: null, startMenu: null },
      components: [],
      needsSetup: false,
      ...install(id, dir)
    }
    await store.setInstalled(id, info)
  }
  return asDialog(
    new AppManager({
      store,
      catalogDir: join(root, 'catalog'),
      downloadsDir: join(root, 'downloads'),
      iconsDir: join(root, 'icons'),
      emitApps: (list) => sent.push(list),
      emitJob: () => undefined,
      emitLog: () => undefined,
      procs: tools(),
      onStatus
    })
  )
}

/**
 * Plays the Stop dialog: each app's last question (from stopInfo, or a needsConfirm) is remembered, and a Stop without
 * an explicit confirm id passes that question's id, as the dialog does. An explicit id (or null) is passed as it is.
 */
function asDialog(m: InstanceType<typeof AppManager>): InstanceType<typeof AppManager> {
  const shown = new Map<string, string | null>()
  const info = m.stopInfo.bind(m)
  const stop = m.stop.bind(m)
  m.stopInfo = async (id: string) => {
    const i = await info(id)
    shown.set(id, i.confirmId)
    return i
  }
  m.stop = async (id: string, force = false, confirmId?: string | null) => {
    const r = await stop(id, force, confirmId === undefined ? (shown.get(id) ?? null) : confirmId)
    if (r.needsConfirm) shown.set(id, r.needsConfirm.confirmId)
    return r
  }
  return m
}

const view = (m: InstanceType<typeof AppManager>, id: string): AppView => m.views().find((v) => v.app.id === id)!

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), 'rulz-running-'))
  sent = []
  clock = 100_000
  pcs = []
  fakeTrays = []
  looks.clear()
  listCalls = 0
  closes = []
  kills = []
  actItems = []
  onAct = null
  actFails = false
  realMap = (p) => p
  statusAnswers = new Map()
  statusCalls = []
  trayCalls = []
  trayFails = false
  trayErrors = false
  signals = []
  signalFails = false
  afterSignal = null
  savedSettings = null
  listGate = null
  gateCall = null
  readable = true
  onList = null
  closeWorks = true
  alive = null
  onSleep = null
  immortal = new Set()
  sleeping = 0
  maxSleeping = 0
  vi.spyOn(performance, 'now').mockImplementation(() => clock)
})
afterEach(async () => {
  vi.useRealTimers()
  vi.restoreAllMocks()
  await rm(root, { recursive: true, force: true })
})

/** A browser app's tray program and its server, as rulz_tray.py starts them. */
const trayProc = (pid: number, id: string, port: number | null, created = 't0'): ProcInfo =>
  proc(pid, 99, id, 'pythonw.exe', `pythonw.exe rulz_tray.py --name x ${port ? `--port ${port}` : ''} -- python.exe webui.py`, false, created)
const grid = (pid = 10, window = true, created = 't0'): ProcInfo => proc(pid, 99, WIN, 'RulZ Image Grid.exe', 'grid', window, created)

describe('whether one app runs now (runsNow, for Send to)', () => {
  it('looks at its folder itself, and says so when the programs cannot be listed', async () => {
    const m = await manager()
    expect(await m.runsNow(CAP)).toBe(false)
    pcs = [proc(7, 99, CAP, '.venv\\Scripts\\pythonw.exe')]
    expect(await m.runsNow(CAP)).toBe(true)
    expect(await m.runsNow(WIN)).toBe(false)
    pcs = []
    expect(await m.runsNow(CAP)).toBe(false)
    readable = false
    expect(await m.runsNow(CAP)).toBeNull()
    expect(await m.runsNow('image-preparer')).toBe(false)
    // Nothing of it is kept for the window: that has looks of its own.
    expect(sent).toEqual([])
    expect(view(m, CAP).running).toBe(false)
  })
})

describe('the look at running apps', () => {
  it('finds apps started by anyone with ONE listing for all apps', async () => {
    const m = await manager()
    pcs = [trayProc(1, WEB, 7870), grid(5)]
    await m.pollRunning()
    expect(listCalls).toBe(1)
    expect(view(m, WEB).running).toBe(true)
    expect(view(m, WIN).running).toBe(true)
    expect(view(m, LIB).running).toBe(false)
    expect(sent.length).toBe(1)
  })

  it('a program from another folder, or outside every folder, does not make an app run', async () => {
    const m = await manager()
    pcs = [{ ...proc(9, 0, WEB, 'x.exe'), path: 'C:\\Outside\\evil.exe', window: true }, proc(2, 0, LIB, 'x.exe')]
    await m.pollRunning()
    expect(view(m, WEB).running).toBe(false)
    expect(view(m, WIN).running).toBe(false)
    expect(view(m, LIB).running).toBe(true)
  })

  it('does not send the apps again when nothing changed', async () => {
    const m = await manager()
    pcs = [proc(1, 0, WIN, 'a.exe')]
    await m.pollRunning()
    await m.pollRunning()
    expect(sent.length).toBe(1)
    pcs = []
    await m.pollRunning()
    expect(sent.length).toBe(2)
    expect(view(m, WIN).running).toBe(false)
  })

  it('a listing that cannot be read keeps what was known', async () => {
    const m = await manager()
    pcs = [proc(1, 0, WIN, 'a.exe')]
    await m.pollRunning()
    readable = false
    await m.pollRunning()
    expect(view(m, WIN).running).toBe(true)
  })

  it('a listing that cannot be read does not count as a look made (hand-offs need a newer one)', async () => {
    const m = await manager()
    readable = false
    await m.pollRunning()
    expect((m as unknown as { pollStartedAt: number }).pollStartedAt).toBe(-1)
    readable = true
    clock += 5000
    await m.pollRunning()
    expect((m as unknown as { pollStartedAt: number }).pollStartedAt).toBe(clock)
  })

  it('never runs two listings at once: calls during a look share it', async () => {
    const m = await manager()
    pcs = [proc(1, 0, WIN, 'a.exe')]
    let release!: () => void
    listGate = new Promise<void>((r) => (release = r))
    const first = m.pollRunning()
    const second = m.pollRunning()
    const third = m.pollRunning()
    release()
    await Promise.all([first, second, third])
    expect(listCalls).toBe(1)
  })

  it('looks every RUNNING_EVERY_MS while the window shows, and not at all while it is hidden', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    const m = await manager()
    m.setWatching(true)
    await vi.advanceTimersByTimeAsync(0)
    expect(listCalls).toBe(1)
    await vi.advanceTimersByTimeAsync(RUNNING_EVERY_MS)
    expect(listCalls).toBe(2)
    m.setWatching(false)
    await vi.advanceTimersByTimeAsync(RUNNING_EVERY_MS * 5)
    expect(listCalls).toBe(2)
    m.setWatching(true)
    await vi.advanceTimersByTimeAsync(0)
    expect(listCalls).toBe(3)
  })

  it('the look-ups of a followed app wait while the window is hidden, and go on when it shows again', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    const m = await manager()
    pcs = [proc(1, 0, WIN, 'a.exe')]
    m.setWatching(true)
    await vi.advanceTimersByTimeAsync(0)
    ;(m as unknown as { follow(id: string, dir: string): void }).follow(WIN, dirOf(WIN))
    await vi.advanceTimersByTimeAsync(0)
    m.setWatching(false)
    await vi.advanceTimersByTimeAsync(0)
    const hidden = listCalls
    await vi.advanceTimersByTimeAsync(60_000)
    expect(listCalls).toBe(hidden)
    m.setWatching(true)
    await vi.advanceTimersByTimeAsync(0)
    expect(listCalls).toBeGreaterThan(hidden)
    m.setWatching(false)
  })

  it('a slow look is not followed by another until it ends', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    const m = await manager()
    let release!: () => void
    listGate = new Promise<void>((r) => (release = r))
    m.setWatching(true)
    await vi.advanceTimersByTimeAsync(RUNNING_EVERY_MS * 3)
    expect(listCalls).toBe(1)
    release()
    await vi.advanceTimersByTimeAsync(0)
    await vi.advanceTimersByTimeAsync(RUNNING_EVERY_MS)
    expect(listCalls).toBe(2)
    m.setWatching(false)
  })

  it('hiding and showing the window quickly leaves one timer', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    const m = await manager()
    m.setWatching(true)
    m.setWatching(false)
    m.setWatching(true)
    await vi.advanceTimersByTimeAsync(0)
    const after = listCalls
    await vi.advanceTimersByTimeAsync(RUNNING_EVERY_MS)
    expect(listCalls).toBe(after + 1)
    m.setWatching(false)
  })
})

describe('whose programs count', () => {
  const external = (exe: string) => (_id: string, dir: string) => ({ managed: false, method: 'external' as const, launchPath: join(dir, exe) })

  it('an install the launcher did not make counts only its own program file and what that started in the folder', async () => {
    const m = await manager([WIN], external('app.exe'))
    pcs = [proc(1, 0, WIN, 'other-tool.exe'), proc(2, 0, WIN, 'updater.exe')]
    await m.pollRunning()
    expect(view(m, WIN).running).toBe(false)
    pcs = [...pcs, proc(3, 0, WIN, 'APP.EXE'), proc(4, 3, WIN, 'helper.exe')]
    await m.pollRunning()
    expect(view(m, WIN).running).toBe(true)
  })

  it('a Stop of such an install asks only its own program file to close, and never forces it', async () => {
    const m = await manager([WIN], external('app.exe'))
    pcs = [proc(1, 0, WIN, 'other-tool.exe'), proc(3, 0, WIN, 'app.exe', 'app', true), proc(4, 3, WIN, 'helper.exe', '', true)]
    closeWorks = false
    const info = await m.stopInfo(WIN)
    expect(info).toMatchObject({ kind: 'window', programs: ['app.exe'], others: ['helper.exe'], canClose: true, canForce: false })
    const first = await m.stop(WIN)
    expect(closes).toEqual([3])
    expect(first).toMatchObject({ stopped: false, remaining: ['app.exe'], canForce: false, leftRunning: ['helper.exe'] })
    await expect(m.stop(WIN, true)).rejects.toThrow(/can't be forced/)
    expect(kills).toEqual([])
    expect(pcs.map((p) => p.pid)).toEqual([1, 3, 4])
  })

  it('an outside install that starts from a batch file is refused, not guessed at', async () => {
    const m = await manager([WIN], (_id, dir) => ({ managed: false, method: 'external' as const, launchPath: join(dir, 'start.bat') }))
    await expect(m.stop(WIN)).rejects.toThrow(/batch file/)
    await expect(m.stopInfo(WIN)).rejects.toThrow(/batch file/)
    pcs = [proc(1, 0, WIN, 'anything.exe')]
    await m.pollRunning()
    expect(view(m, WIN).running).toBe(false)
  })

  it('a launcher-installed app in a folder directly on a drive is not searched and not stopped', async () => {
    const store = new Store(join(root, 'data3'))
    await store.init()
    await store.setInstalled(WIN, {
      dir: 'C:\\Apps',
      launchPath: 'C:\\Apps\\a.exe',
      launchArgs: [],
      version: 'v1',
      method: 'zip',
      managed: true,
      installedAt: '',
      shortcuts: { desktop: null, startMenu: null },
      components: [],
      needsSetup: false
    })
    const m = new AppManager({
      store,
      catalogDir: join(root, 'c'),
      downloadsDir: join(root, 'd'),
      iconsDir: join(root, 'i'),
      emitApps: () => undefined,
      emitJob: () => undefined,
      emitLog: () => undefined,
      procs: tools()
    })
    pcs = [{ ...proc(1, 0, WIN, 'a.exe'), path: 'C:\\Apps\\a.exe' }]
    await m.pollRunning()
    expect(listCalls).toBe(0)
    await expect(m.stop(WIN)).rejects.toThrow(/whole drive or sits directly on one/)
  })

  it("never counts the launcher's own programs, even when they sit in an app's folder", async () => {
    const dir = dirname(process.execPath)
    const store = new Store(join(root, 'data4'))
    await store.init()
    await store.setInstalled(WIN, {
      dir,
      launchPath: process.execPath,
      launchArgs: [],
      version: 'v1',
      method: 'zip',
      managed: true,
      installedAt: '',
      shortcuts: { desktop: null, startMenu: null },
      components: [],
      needsSetup: false
    })
    const m = new AppManager({
      store,
      catalogDir: join(root, 'c'),
      downloadsDir: join(root, 'd'),
      iconsDir: join(root, 'i'),
      emitApps: () => undefined,
      emitJob: () => undefined,
      emitLog: () => undefined,
      procs: tools()
    })
    const mine = (pid: number, ppid: number, path: string): ProcInfo => ({ pid, ppid, path, cmd: '', window: true, created: 't' })
    // The launcher itself, a child of it, and another program of the launcher's own file.
    pcs = [mine(process.pid, 1, process.execPath), mine(900, process.pid, join(dir, 'child.exe')), mine(901, 5, process.execPath)]
    await m.pollRunning()
    expect(view(m, WIN).running).toBe(false)
    expect((await m.stopInfo(WIN)).programs).toEqual([])
    await m.stop(WIN, true)
    expect([...closes, ...kills]).toEqual([])
  })
})

describe('Open in browser', () => {
  it('shows when the tray\'s mutex opens on the port and its status page answers 200 with a JSON object', async () => {
    const m = await manager()
    pcs = [trayProc(1, WEB, 7875)]
    fakeTrays = [tray('RulZ AI Trainer', 7875)]
    await m.pollRunning()
    // The tray is there but the page does not answer (yet).
    expect(view(m, WEB).browserUrl).toBeNull()
    statusAnswers.set(7875, json('<html>hi</html>'))
    await m.pollRunning()
    expect(view(m, WEB).browserUrl).toBeNull()
    statusAnswers.set(7875, json('{"ok": true}'))
    await m.pollRunning()
    expect(view(m, WEB).browserUrl).toBe('http://127.0.0.1:7875/')
    // The tray's --port first, then the default; the page is asked only where the mutex opened.
    expect(trayCalls.at(-1)).toEqual([trayNames('RulZ AI Trainer', 7875).mutex, trayNames('RulZ AI Trainer', 7870).mutex])
    expect(new Set(statusCalls)).toEqual(new Set([7875]))
  })

  it('a page that answers is not the app\'s without its tray\'s mutex on that port', async () => {
    const m = await manager()
    pcs = [trayProc(1, WEB, 7870), proc(3, 1, WEB, 'python.exe', 'python.exe -m train --port 29500')]
    statusAnswers.set(7870, json('{"busy": false}'))
    statusAnswers.set(29500, json('{"busy": false}'))
    await m.pollRunning()
    expect(view(m, WEB).browserUrl).toBeNull()
    expect(statusCalls).toEqual([])
    // A training run's --port is not a candidate: only rulz_tray.py command lines are read.
    expect(trayCalls[0]).toEqual([trayNames('RulZ AI Trainer', 7870).mutex])
    fakeTrays = [tray('RulZ AI Trainer', 7870)]
    await m.pollRunning()
    expect(view(m, WEB).browserUrl).toBe('http://127.0.0.1:7870/')
  })

  it('without a port on the tray\'s command line: the saved setting, then the default', async () => {
    const m = await manager()
    pcs = [trayProc(1, LIB, null)]
    savedSettings = '{"port": 8800}'
    statusAnswers.set(8800, json('{"busy": false}'))
    statusAnswers.set(8785, json('{"busy": false}'))
    fakeTrays = [tray('RulZ Model Library', 8800)]
    await m.pollRunning()
    expect(view(m, LIB).browserUrl).toBe('http://127.0.0.1:8800/')
    fakeTrays = [tray('RulZ Model Library', 8785)]
    // (the same programs on the same candidate ports: a found tray is believed for a minute)
    clock += 60_000
    await m.pollRunning()
    expect(view(m, LIB).browserUrl).toBe('http://127.0.0.1:8785/')
  })

  it('an app that is not running is not probed at all, and all running browser apps share one probe run', async () => {
    const m = await manager()
    fakeTrays = [tray('RulZ AI Trainer', 7870)]
    statusAnswers.set(7870, json('{"busy": false}'))
    await m.pollRunning()
    expect(view(m, WEB).browserUrl).toBeNull()
    expect(trayCalls.length + statusCalls.length).toBe(0)
    pcs = [trayProc(1, WEB, 7870), trayProc(2, LIB, 8785)]
    await m.pollRunning()
    expect(trayCalls.length).toBe(1)
  })

  it('a listing or a tray probe that fails clears the page address (the running state stays)', async () => {
    const m = await manager()
    pcs = [trayProc(1, WEB, 7870)]
    fakeTrays = [tray('RulZ AI Trainer', 7870)]
    statusAnswers.set(7870, json('{"busy": false}'))
    await m.pollRunning()
    expect(view(m, WEB).browserUrl).not.toBeNull()
    readable = false
    await m.pollRunning()
    expect(view(m, WEB).browserUrl).toBeNull()
    expect(view(m, WEB).running).toBe(true)
    readable = true
    await m.pollRunning()
    expect(view(m, WEB).browserUrl).not.toBeNull()
    trayFails = true
    // (nothing changed: the tray is probed again after a minute)
    clock += 60_000
    await m.pollRunning()
    expect(view(m, WEB).browserUrl).toBeNull()
    expect(view(m, WEB).running).toBe(true)
  })

  it('checks the mutex and the status page again on the click, and opens only the 127.0.0.1 page', async () => {
    const { shell } = await import('electron')
    vi.mocked(shell.openExternal).mockClear()
    const m = await manager()
    await expect(m.openInBrowser(WEB)).rejects.toThrow(/isn't answering/)
    pcs = [trayProc(1, WEB, 7870)]
    fakeTrays = [tray('RulZ AI Trainer', 7870)]
    statusAnswers.set(7870, json('{"busy": false}'))
    await m.pollRunning()
    // The page stopped answering since the look.
    statusAnswers.set(7870, json('Not found', 404))
    await expect(m.openInBrowser(WEB)).rejects.toThrow(/isn't answering any more/)
    // The tray has gone since the look.
    statusAnswers.set(7870, json('{"busy": false}'))
    fakeTrays = []
    await expect(m.openInBrowser(WEB)).rejects.toThrow(/isn't answering any more/)
    expect(vi.mocked(shell.openExternal)).not.toHaveBeenCalled()
    fakeTrays = [tray('RulZ AI Trainer', 7870)]
    await m.openInBrowser(WEB)
    expect(vi.mocked(shell.openExternal)).toHaveBeenCalledWith('http://127.0.0.1:7870/')
  })
})

describe('Stop of a browser app: its tray is asked to quit through its one event', () => {
  /** The tray program, its server and a training run below the server. */
  const browserSet = (): ProcInfo[] => [
    trayProc(1, WEB, 7870),
    proc(2, 1, WEB, 'python.exe', 'python.exe webui.py --port 7870'),
    proc(3, 2, WEB, 'python.exe', 'python.exe -m rulztrainer.train')
  ]
  const trainerTray = (over: Partial<FakeTray> = {}): FakeTray => tray('RulZ AI Trainer', 7870, { pids: [1, 2, 3], ...over })
  const names = trayNames('RulZ AI Trainer', 7870)
  const asked = async (m: InstanceType<typeof AppManager>, id = WEB) => {
    await m.stopInfo(id)
    return m.stop(id)
  }

  it('an idle app: QuitAsk is set (the tray checks again itself), and the launcher ends nothing', async () => {
    const m = await manager()
    pcs = browserSet()
    fakeTrays = [trainerTray()]
    statusAnswers.set(7870, json('{"busy": false}'))
    await m.pollRunning()
    expect(view(m, WEB).running).toBe(true)
    const info = await m.stopInfo(WEB)
    expect(info).toMatchObject({ kind: 'browser', tray: 'ready', busy: null, statusUnknown: false, programs: ['python.exe', 'pythonw.exe'] })
    expect(signals).toEqual([])
    const result = await m.stop(WEB)
    expect(signals).toEqual([names.quitAsk])
    expect(result).toEqual({ stopped: true, remaining: [], canForce: false, leftRunning: [] })
    expect([...kills, ...closes]).toEqual([])
    expect(actItems).toEqual([])
    expect(view(m, WEB).running).toBe(false)
  })

  it('a busy app: the question says a job runs (only information), and the same QuitAsk is set: the tray asks itself', async () => {
    const m = await manager()
    pcs = browserSet()
    fakeTrays = [trainerTray()]
    statusAnswers.set(7870, json('{"busy": true, "what": "Training"}'))
    expect(await m.stopInfo(WEB)).toMatchObject({ busy: 'Training', statusUnknown: false })
    await m.stop(WEB)
    expect(signals).toEqual([names.quitAsk])
  })

  it('a status that says nothing (no answer, a 404, text, an object without busy) is told, and QuitAsk is set all the same', async () => {
    for (const a of [null, json('Not found', 404), json('<html>x</html>'), json('{"ok": true}')]) {
      const m = await manager()
      pcs = browserSet()
      fakeTrays = [trainerTray()]
      signals = []
      if (a) statusAnswers.set(7870, a)
      else statusAnswers.delete(7870)
      expect(await m.stopInfo(WEB)).toMatchObject({ busy: null, statusUnknown: true })
      await m.stop(WEB)
      expect(signals).toEqual([names.quitAsk])
    }
  })

  it('an app that became busy after an idle question still gets QuitAsk: its tray asks itself', async () => {
    const m = await manager()
    pcs = browserSet()
    fakeTrays = [trainerTray()]
    statusAnswers.set(7870, json('{"busy": false}'))
    await m.stopInfo(WEB)
    statusAnswers.set(7870, json('{"busy": true, "what": "Training"}'))
    await m.stop(WEB)
    expect(signals).toEqual([names.quitAsk])
  })

  it('an older tray without the event: "update it", and nothing is set', async () => {
    const m = await manager()
    pcs = browserSet()
    fakeTrays = [trainerTray({ events: false })]
    expect(await m.stopInfo(WEB)).toMatchObject({ tray: 'old' })
    expect(await m.stop(WEB)).toMatchObject({ stopped: false, oldTray: true })
    expect(signals).toEqual([])
    expect(pcs.length).toBe(3)
  })

  it('no tray (started with its console): nothing can be stopped from here, and nothing is ended', async () => {
    const m = await manager()
    pcs = [proc(2, 99, WEB, 'python.exe', 'python.exe webui.py --port 7870')]
    const info = await m.stopInfo(WEB)
    expect(info).toMatchObject({ tray: 'none', programs: ['python.exe'] })
    const r = await m.stop(WEB)
    expect(r.stopped).toBe(false)
    expect(r.needsConfirm).toMatchObject({ tray: 'none' })
    expect([...signals, ...kills, ...closes]).toEqual([])
  })

  it('a tray still there after a minute: still stopping or waiting for an answer (Check again), nothing more is done', async () => {
    const m = await manager()
    pcs = browserSet()
    fakeTrays = [trainerTray({ onSignal: 'ignore' })]
    await m.pollRunning()
    const start = clock
    const r = await asked(m)
    expect(r).toEqual({ stopped: false, remaining: [], canForce: false, leftRunning: [], stillStopping: true })
    expect(TRAY_WAIT_MS).toBe(60_000)
    expect(clock - start).toBeGreaterThanOrEqual(TRAY_WAIT_MS)
    expect(clock - start).toBeLessThanOrEqual(TRAY_WAIT_MS + 1000)
    expect(signals.length).toBe(1)
    expect(kills).toEqual([])
    expect(view(m, WEB).running).toBe(true)
    // Check again looks at the same tray's mutex and sets nothing.
    expect(await m.stopCheck(WEB)).toMatchObject({ stopped: false, stillStopping: true })
    // Another try needs a new question (a second Set is the tray's retry).
    expect((await m.stop(WEB)).needsConfirm).toBeDefined()
    expect(signals.length).toBe(1)
    // Once the user answered on the tray and it quit: Check again says stopped.
    fakeTrays = []
    pcs = []
    expect(await m.stopCheck(WEB)).toMatchObject({ stopped: true })
    expect(view(m, WEB).running).toBe(false)
  })

  it('a tray that takes 45 seconds (its own wait for the app, then its fallback) is still waited for', async () => {
    const m = await manager()
    pcs = browserSet()
    fakeTrays = [trainerTray({ onSignal: { afterLooks: 45 } })]
    expect(await asked(m)).toEqual({ stopped: true, remaining: [], canForce: false, leftRunning: [] })
  })

  it('a tray that quits a few seconds later: stopped once its mutex no longer opens', async () => {
    const m = await manager()
    pcs = browserSet()
    fakeTrays = [trainerTray({ onSignal: { afterLooks: 4 } })]
    const start = clock
    expect((await asked(m)).stopped).toBe(true)
    expect(clock - start).toBeLessThan(10_000)
  })

  it('when the mutex cannot be read afterwards the outcome is unknown, and Check again settles it', async () => {
    const m = await manager()
    pcs = browserSet()
    fakeTrays = [trainerTray({ onSignal: 'ignore' })]
    statusAnswers.set(7870, json('{"busy": false}'))
    await m.pollRunning()
    await m.stopInfo(WEB)
    // The probes fail from the first look after the signal on.
    afterSignal = () => {
      trayFails = true
    }
    expect(await m.stop(WEB)).toEqual({ stopped: false, remaining: [], canForce: false, leftRunning: [], unknown: true })
    expect(signals).toEqual([names.quitAsk])
    expect(view(m, WEB).running).toBe(true)
    expect(await m.stopCheck(WEB)).toMatchObject({ unknown: true })
    trayFails = false
    expect(await m.stopCheck(WEB)).toMatchObject({ stopped: false, stillStopping: true })
    fakeTrays = []
    pcs = []
    expect(await m.stopCheck(WEB)).toMatchObject({ stopped: true })
    expect(view(m, WEB).running).toBe(false)
    // Check again sets nothing.
    expect(signals).toEqual([names.quitAsk])
  })

  it('a quit event that cannot be set is not known to have worked', async () => {
    const m = await manager()
    pcs = browserSet()
    fakeTrays = [trainerTray()]
    await m.stopInfo(WEB)
    signalFails = true
    expect(await m.stop(WEB)).toMatchObject({ stopped: false, unknown: true })
    expect(pcs.length).toBe(3)
  })

  it('a tray that cannot be looked for is an error, not "nothing running"', async () => {
    const m = await manager()
    pcs = browserSet()
    trayErrors = true
    await expect(m.stopInfo(WEB)).rejects.toThrow(/Couldn't check/)
  })

  it('a tray that ended between the question and the Stop: stopped, nothing set', async () => {
    const m = await manager()
    pcs = browserSet()
    fakeTrays = [trainerTray()]
    await m.stopInfo(WEB)
    fakeTrays = []
    pcs = []
    expect(await m.stop(WEB)).toEqual({ stopped: true, remaining: [], canForce: false, leftRunning: [] })
    expect(signals).toEqual([])
  })

  it('a "force" stop of a browser app is the same request: nothing is ended, and an idle app still gets QuitAsk', async () => {
    const m = await manager()
    pcs = browserSet()
    fakeTrays = [trainerTray()]
    statusAnswers.set(7870, json('{"busy": false}'))
    await m.stopInfo(WEB)
    expect((await m.stop(WEB, true)).stopped).toBe(true)
    expect(signals).toEqual([names.quitAsk])
    expect([...kills, ...closes, ...actItems.map((i) => i.pid)]).toEqual([])
  })

  it('the tray is found by its mutex alone: a copy of the app running from another folder is asked to quit too', async () => {
    // Known and accepted: the mutex name holds the tray name and port, not the folder.
    const m = await manager()
    pcs = []
    fakeTrays = [trainerTray({ pids: [] })]
    statusAnswers.set(7870, json('{"busy": false}'))
    expect(await m.stopInfo(WEB)).toMatchObject({ tray: 'ready', programs: [] })
    expect((await m.stop(WEB)).stopped).toBe(true)
    expect(signals).toEqual([names.quitAsk])
  })

  it('works on the tray\'s mutex only: no folder check, no listing needed (a failed listing still stops it)', async () => {
    const m = await manager()
    pcs = browserSet()
    fakeTrays = [trainerTray()]
    readable = false
    await m.stopInfo(WEB)
    expect((await m.stop(WEB)).stopped).toBe(true)
  })
})

describe('a browser app\'s Stop goes ahead only on a recent, matching question', () => {
  const set = (): ProcInfo[] => [trayProc(1, WEB, 7870), proc(2, 1, WEB, 'python.exe', 'python.exe webui.py --port 7870')]

  it('without a question the Stop only asks', async () => {
    const m = await manager()
    pcs = set()
    fakeTrays = [tray('RulZ AI Trainer', 7870, { pids: [1, 2] })]
    const r = await m.stop(WEB)
    expect(r.stopped).toBe(false)
    expect(r.needsConfirm).toMatchObject({ kind: 'browser', tray: 'ready' })
    expect(signals).toEqual([])
    // The answer it gave is a question now: the next Stop goes ahead.
    expect((await m.stop(WEB)).stopped).toBe(true)
  })

  it('a question older than two minutes is asked again', async () => {
    const m = await manager()
    pcs = set()
    fakeTrays = [tray('RulZ AI Trainer', 7870)]
    await m.stopInfo(WEB)
    clock += 121_000
    expect((await m.stop(WEB)).needsConfirm).toBeDefined()
    expect(signals).toEqual([])
  })

  it('a tray on another port since the question: asked again', async () => {
    const m = await manager()
    pcs = set()
    fakeTrays = [tray('RulZ AI Trainer', 7870)]
    await m.stopInfo(WEB)
    pcs = [trayProc(5, WEB, 7871, 't5')]
    fakeTrays = [tray('RulZ AI Trainer', 7871)]
    expect((await m.stop(WEB)).needsConfirm).toBeDefined()
    expect(signals).toEqual([])
  })
})

describe('Stop of a window app', () => {
  const gridSet = (): ProcInfo[] => [grid(10), proc(11, 10, WIN, 'RulZ Image Grid.exe', 'grid --type=gpu'), proc(12, 10, WIN, 'helper.exe')]
  const asked = async (m: InstanceType<typeof AppManager>, id = WIN, force = false) => {
    await m.stopInfo(id)
    return m.stop(id, force)
  }

  it('its own .exe, closed cleanly: asked to close, not killed', async () => {
    const m = await manager()
    pcs = [grid(10)]
    const result = await asked(m)
    expect(closes).toEqual([10])
    expect(kills).toEqual([])
    expect(result).toEqual({ stopped: true, remaining: [], canForce: false, leftRunning: [] })
    expect(view(m, WIN).running).toBe(false)
  })

  describe('the wait before the listing that decides', () => {
    const running = (pid: number): boolean => pcs.some((p) => p.pid === pid)
    /** Stops the app whose programs end by themselves at these times after the request; how long it took. */
    const timed = async (ends: Record<number, number>): Promise<{ ms: number; lists: number; result: StopResult }> => {
      const m = await manager()
      closeWorks = false
      await m.stopInfo(WIN)
      const start = clock
      const lists = listCalls
      onSleep = () => {
        pcs = pcs.filter((p) => !(p.pid in ends) || clock - start < ends[p.pid])
      }
      const result = await m.stop(WIN)
      return { ms: clock - start, lists: listCalls - lists, result }
    }

    it('ends as soon as all the programs are gone', async () => {
      alive = running
      pcs = [grid(10)]
      const r = await timed({ 10: 150 })
      expect(r.result).toMatchObject({ stopped: true, leftRunning: [] })
      expect(r.ms).toBe(200)
    })

    it('waits for a helper that ends a little later, and does not name it', async () => {
      alive = running
      pcs = gridSet()
      const r = await timed({ 10: 100, 11: 100, 12: 700 })
      expect(r.result).toMatchObject({ stopped: true, leftRunning: [] })
      expect(r.ms).toBe(700)
    })

    it('never takes longer than without the question: an id that stays in use costs the same second', async () => {
      alive = () => true
      pcs = [grid(10)]
      const a = await timed({ 10: 100 })
      alive = null
      pcs = [grid(10)]
      const b = await timed({ 10: 100 })
      expect(a).toEqual(b)
      expect(a.ms).toBe(1000)
    })
  })

  it('ignores the close: Force stop after CLOSE_WAIT_MS ends exactly the .exe\'s processes, and names the rest', async () => {
    const m = await manager()
    pcs = gridSet()
    closeWorks = false
    expect(await m.stopInfo(WIN)).toMatchObject({ programs: ['RulZ Image Grid.exe'], others: ['helper.exe'], canClose: true, canForce: true })
    const start = clock
    const first = await m.stop(WIN)
    expect(closes).toEqual([10])
    expect(kills).toEqual([])
    expect(first).toMatchObject({ stopped: false, canForce: true, remaining: ['RulZ Image Grid.exe'], leftRunning: ['helper.exe'] })
    // One deadline for the whole clean close.
    expect(clock - start).toBeGreaterThanOrEqual(CLOSE_WAIT_MS)
    expect(clock - start).toBeLessThanOrEqual(CLOSE_WAIT_MS + 1000)
    const second = await m.stop(WIN, true)
    // The two processes of the app's own file, never the helper of another file (not even its child).
    expect(kills).toEqual([10, 11])
    expect(second).toEqual({ stopped: true, remaining: [], canForce: false, leftRunning: ['helper.exe'] })
    expect(pcs.map((p) => p.pid)).toEqual([12])
  })

  it('no window to ask: Force stop is offered at once, for a launcher-installed .exe', async () => {
    const m = await manager()
    pcs = [grid(10, false)]
    const info = await m.stopInfo(WIN)
    expect(info).toMatchObject({ canClose: false, canForce: true })
    expect(await m.stop(WIN)).toMatchObject({ stopped: false, canForce: true })
    expect([...closes, ...kills]).toEqual([])
    expect((await m.stop(WIN, true)).stopped).toBe(true)
    expect(kills).toEqual([10])
  })

  it('a Force stop needs a clean close first, when there is a window to ask', async () => {
    const m = await manager()
    pcs = gridSet()
    await m.stopInfo(WIN)
    expect((await m.stop(WIN, true)).needsConfirm).toBeDefined()
    expect(kills).toEqual([])
  })

  it('an app started with pythonw.exe: only its window owners are asked to close, and there is no Force stop', async () => {
    const m = await manager()
    const win = proc(20, 99, CAP, '.venv\\Scripts\\pythonw.exe', 'pythonw.exe main.py', true)
    const server = proc(21, 20, CAP, 'llama\\llama-server.exe', 'llama-server')
    pcs = [win, server]
    closeWorks = false
    expect(await m.stopInfo(CAP)).toMatchObject({ programs: ['pythonw.exe'], others: ['llama-server.exe'], canForce: false })
    expect(await m.stop(CAP)).toMatchObject({ stopped: false, canForce: false, leftRunning: ['llama-server.exe'] })
    expect(closes).toEqual([20])
    await expect(m.stop(CAP, true)).rejects.toThrow(/can't be forced/)
    expect(kills).toEqual([])
    closeWorks = true
    expect(await asked(m, CAP)).toMatchObject({ stopped: true, leftRunning: ['llama-server.exe'] })
    expect(pcs.map((p) => p.pid)).toEqual([21])
  })

  it('such an app with no window: nothing is asked or ended ("close it yourself")', async () => {
    const m = await manager()
    pcs = [proc(21, 99, CAP, 'llama\\llama-server.exe', 'llama-server')]
    expect(await m.stopInfo(CAP)).toMatchObject({ programs: [], others: ['llama-server.exe'], canClose: false, canForce: false })
    expect(await m.stop(CAP)).toMatchObject({ stopped: false, leftRunning: ['llama-server.exe'] })
    expect([...closes, ...kills]).toEqual([])
  })

  it('never touches a program outside the app folder, even when the listing leaks one', async () => {
    const m = await manager()
    pcs = [grid(10), { pid: 66, ppid: 0, path: 'C:\\Outside\\RulZ Image Grid.exe', cmd: '', window: true, created: 'o' }]
    closeWorks = false
    await asked(m)
    await m.stop(WIN, true)
    expect([...closes, ...kills]).not.toContain(66)
    expect(pcs.map((p) => p.pid)).toEqual([66])
  })

  it('a program whose id was handed out again is not ended: the act checks the identity (and it is reported)', async () => {
    const m = await manager()
    pcs = [grid(10, false), proc(11, 10, WIN, 'RulZ Image Grid.exe')]
    await m.stopInfo(WIN)
    // Between the question and the act, program 11 ends and its id goes to another program (a new start time).
    onAct = () => {
      pcs = [pcs[0], { ...pcs[1], created: 'reused' }]
      onAct = null
    }
    const result = await m.stop(WIN, true)
    expect(kills).toEqual([10])
    expect(pcs.map((p) => p.pid)).toEqual([11])
    expect(result.skipped).toEqual(['RulZ Image Grid.exe'])
  })

  it('when the act round cannot be made at all: nothing ended, and not stopped', async () => {
    const m = await manager()
    pcs = [grid(10, false)]
    await m.stopInfo(WIN)
    actFails = true
    const result = await m.stop(WIN, true)
    expect(kills).toEqual([])
    expect(result.stopped).toBe(false)
    expect(pcs.length).toBe(1)
  })

  it('a listing that fails after the act: the outcome is unknown, the app stays Running, and Check again settles it', async () => {
    const m = await manager()
    pcs = [grid(10)]
    await m.pollRunning()
    await m.stopInfo(WIN)
    onAct = () => {
      readable = false
    }
    const result = await m.stop(WIN)
    expect(closes).toEqual([10])
    expect(result).toEqual({ stopped: false, remaining: [], canForce: false, leftRunning: [], unknown: true })
    expect(view(m, WIN).running).toBe(true)
    expect(await m.stopCheck(WIN)).toMatchObject({ unknown: true })
    readable = true
    expect(await m.stopCheck(WIN)).toMatchObject({ stopped: true, remaining: [] })
    expect(view(m, WIN).running).toBe(false)
  })

  it('started again during the stop: restarted, still Running, and a fresh question is needed', async () => {
    const m = await manager()
    pcs = [grid(10)]
    await m.pollRunning()
    await m.stopInfo(WIN)
    // The look after the act (the fourth listing: poll, question, stop, look) finds a new copy that was not in the plan.
    onList = (call) => {
      if (call === 4) pcs = [...pcs, grid(30, true, 't9')]
    }
    const result = await m.stop(WIN)
    expect(closes).toEqual([10])
    expect(result).toMatchObject({ stopped: false, restarted: true, remaining: ['RulZ Image Grid.exe'] })
    expect(view(m, WIN).running).toBe(true)
    onList = null
    expect((await m.stop(WIN)).needsConfirm).toBeDefined()
    expect(pcs.map((p) => p.pid)).toEqual([30])
  })

  it('Check again makes the same restarted check as the stop itself', async () => {
    const m = await manager()
    pcs = [grid(10)]
    await m.stopInfo(WIN)
    onAct = () => {
      readable = false
    }
    expect(await m.stop(WIN)).toMatchObject({ unknown: true })
    readable = true
    pcs = [...pcs, grid(30, true, 't9')]
    expect(await m.stopCheck(WIN)).toMatchObject({ stopped: false, restarted: true, remaining: ['RulZ Image Grid.exe'] })
  })

  it('a second Stop of the same app waits for the first', async () => {
    const m = await manager()
    pcs = [grid(10)]
    closeWorks = false
    await m.stopInfo(WIN)
    const a = m.stop(WIN)
    const b = m.stop(WIN, true)
    const [first, second] = await Promise.all([a, b])
    expect(first).toMatchObject({ stopped: false, canForce: true })
    expect(second.stopped).toBe(true)
    expect(maxSleeping).toBe(1)
    expect(closes).toEqual([10])
    expect(kills).toEqual([10])
  })

  it('nothing running: stopped at once, nothing done', async () => {
    const m = await manager()
    expect(await m.stop(WIN)).toEqual({ stopped: true, remaining: [], canForce: false, leftRunning: [] })
    expect(kills.length + closes.length).toBe(0)
  })

  it('refuses an app installed in a drive root', async () => {
    const store = new Store(join(root, 'data2'))
    await store.init()
    await store.setInstalled(WIN, {
      dir: 'C:\\',
      launchPath: 'C:\\a.exe',
      launchArgs: [],
      version: null,
      method: 'external',
      managed: false,
      installedAt: '',
      shortcuts: { desktop: null, startMenu: null },
      components: [],
      needsSetup: false
    })
    const m = new AppManager({
      store,
      catalogDir: join(root, 'c'),
      downloadsDir: join(root, 'd'),
      iconsDir: join(root, 'i'),
      emitApps: () => undefined,
      emitJob: () => undefined,
      emitLog: () => undefined,
      procs: tools()
    })
    await expect(m.stop(WIN)).rejects.toThrow(/whole drive/)
    expect(listCalls).toBe(0)
  })

  it('an unreadable listing is an error, not "nothing running"', async () => {
    const m = await manager()
    readable = false
    await expect(m.stop(WIN)).rejects.toThrow(/Couldn't read/)
  })
})

describe('a window app\'s Stop goes ahead only on a recent, matching question', () => {
  it('without a question the Stop only asks', async () => {
    const m = await manager()
    pcs = [grid(10)]
    const r = await m.stop(WIN)
    expect(r.needsConfirm).toMatchObject({ kind: 'window', programs: ['RulZ Image Grid.exe'] })
    expect(closes).toEqual([])
    expect((await m.stop(WIN)).stopped).toBe(true)
  })

  it('a question older than two minutes is asked again', async () => {
    const m = await manager()
    pcs = [grid(10)]
    await m.stopInfo(WIN)
    clock += 121_000
    expect((await m.stop(WIN)).needsConfirm).toBeDefined()
    expect(closes).toEqual([])
  })

  it('a new process of the app since the question: asked again with the new facts', async () => {
    const m = await manager()
    pcs = [grid(10)]
    await m.stopInfo(WIN)
    pcs = [...pcs, grid(11, true, 't1')]
    expect((await m.stop(WIN)).needsConfirm).toBeDefined()
    expect(closes).toEqual([])
    expect((await m.stop(WIN)).stopped).toBe(true)
    expect(closes).toEqual([10, 11])
  })
})

describe('a browser app is never called stopped from a look that failed', () => {
  const names7875 = trayNames('RulZ AI Trainer', 7875)
  const onPort = (port: number, over: Partial<FakeTray> = {}): FakeTray => tray('RulZ AI Trainer', port, { pids: [1], ...over })

  it('the port asked about is looked at directly: a failed listing after the question does not make a tray on its --port "stopped"', async () => {
    const m = await manager()
    pcs = [trayProc(1, WEB, 7875)]
    fakeTrays = [onPort(7875, { onSignal: 'ignore' })]
    expect(await m.stopInfo(WEB)).toMatchObject({ tray: 'ready' })
    // The listing fails from now on: the tray's --port can't be read any more.
    readable = false
    const r = await m.stop(WEB)
    expect(signals).toEqual([names7875.quitAsk])
    expect(r).toMatchObject({ stopped: false, stillStopping: true })
    expect(await m.stopCheck(WEB)).toMatchObject({ stopped: false, stillStopping: true })
  })

  it('a probe of the asked port that fails before anything was set: an error, nothing set, and the same question can be tried again', async () => {
    const m = await manager()
    pcs = [trayProc(1, WEB, 7875)]
    fakeTrays = [onPort(7875)]
    const info = await m.stopInfo(WEB)
    trayFails = true
    await expect(m.stop(WEB, false, info.confirmId)).rejects.toThrow(/Couldn't check/)
    expect(signals).toEqual([])
    trayFails = false
    expect((await m.stop(WEB, false, info.confirmId)).stopped).toBe(true)
    expect(signals).toEqual([names7875.quitAsk])
  })

  it('a new question with a failed listing still finds the tray on the port of an earlier question or of the last look', async () => {
    const m = await manager()
    pcs = [trayProc(1, WEB, 7875)]
    fakeTrays = [onPort(7875)]
    await m.pollRunning()
    readable = false
    expect(await m.stopInfo(WEB)).toMatchObject({ tray: 'ready' })
    expect((await m.stop(WEB)).stopped).toBe(true)
    expect(signals).toEqual([names7875.quitAsk])
  })

  it('a question whose listing failed and that finds no tray is an error, not "nothing running"', async () => {
    const m = await manager()
    pcs = [trayProc(1, WEB, 7875)]
    fakeTrays = [onPort(7875)]
    readable = false
    await expect(m.stopInfo(WEB)).rejects.toThrow(/Couldn't check/)
  })

  it('Check again without a stop under way: a failed listing and no tray found is unknown; with a listing it is stopped', async () => {
    const m = await manager()
    pcs = [trayProc(1, WEB, 7875)]
    readable = false
    expect(await m.stopCheck(WEB)).toEqual({ stopped: false, remaining: [], canForce: false, leftRunning: [], unknown: true })
    readable = true
    pcs = []
    expect(await m.stopCheck(WEB)).toMatchObject({ stopped: true })
  })

  it('Check again with a stop under way looks at that port only, whatever the listing says', async () => {
    const m = await manager()
    pcs = [trayProc(1, WEB, 7875)]
    fakeTrays = [onPort(7875, { onSignal: 'ignore' })]
    await m.stopInfo(WEB)
    expect(await m.stop(WEB)).toMatchObject({ stillStopping: true })
    readable = false
    pcs = []
    expect(await m.stopCheck(WEB)).toMatchObject({ stopped: false, stillStopping: true })
    trayFails = true
    expect(await m.stopCheck(WEB)).toMatchObject({ stopped: false, unknown: true })
    trayFails = false
    fakeTrays = []
    expect(await m.stopCheck(WEB)).toMatchObject({ stopped: true })
  })
})

describe('each Stop goes ahead only on its own question (confirm id)', () => {
  it('every question gets its own id; a Stop without one, or with an unknown one, only asks', async () => {
    const m = await manager()
    pcs = [grid(10)]
    const a = await m.stopInfo(WIN)
    const b = await m.stopInfo(WIN)
    expect(a.confirmId).toEqual(expect.any(String))
    expect(b.confirmId).not.toBe(a.confirmId)
    expect((await m.stop(WIN, false, null)).needsConfirm).toBeDefined()
    expect((await m.stop(WIN, false, 'made-up')).needsConfirm).toBeDefined()
    expect(closes).toEqual([])
  })

  it('a second question asked meanwhile (another dialog) does not change the first one\'s record', async () => {
    const m = await manager()
    pcs = [grid(10)]
    closeWorks = false
    const first = await m.stopInfo(WIN)
    expect(await m.stop(WIN, false, first.confirmId)).toMatchObject({ stopped: false, canForce: true })
    // Another dialog asks now: its record has no clean close tried.
    const second = await m.stopInfo(WIN)
    // Its Force stop must follow a clean close of its own ...
    expect((await m.stop(WIN, true, second.confirmId)).needsConfirm).toBeDefined()
    expect(kills).toEqual([])
    // ... while the first dialog's Force stop goes ahead on its own record.
    expect((await m.stop(WIN, true, first.confirmId)).stopped).toBe(true)
    expect(kills).toEqual([10])
  })

  it('a question that ended in a stop cannot be used again', async () => {
    const m = await manager()
    pcs = [grid(10)]
    const q = await m.stopInfo(WIN)
    expect((await m.stop(WIN, false, q.confirmId)).stopped).toBe(true)
    pcs = [grid(11, true, 't1')]
    expect((await m.stop(WIN, false, q.confirmId)).needsConfirm).toBeDefined()
    expect(closes).toEqual([10])
  })

  it('a browser app\'s question is used once: a second Stop on it asks again and sets nothing', async () => {
    const m = await manager()
    pcs = [trayProc(1, WEB, 7870)]
    fakeTrays = [tray('RulZ AI Trainer', 7870, { onSignal: 'ignore' })]
    const q = await m.stopInfo(WEB)
    await m.stop(WEB, false, q.confirmId)
    expect(signals.length).toBe(1)
    expect((await m.stop(WEB, false, q.confirmId)).needsConfirm).toBeDefined()
    expect(signals.length).toBe(1)
  })

  it('after an unknown outcome, Check again keeps the question\'s record, and the Force stop goes ahead on the same id', async () => {
    const m = await manager()
    pcs = [grid(10)]
    closeWorks = false
    const q = await m.stopInfo(WIN)
    onAct = () => {
      readable = false
      onAct = null
    }
    expect(await m.stop(WIN, false, q.confirmId)).toMatchObject({ unknown: true })
    readable = true
    expect(await m.stopCheck(WIN)).toMatchObject({ stopped: false, canForce: true, remaining: ['RulZ Image Grid.exe'] })
    expect((await m.stop(WIN, true, q.confirmId)).stopped).toBe(true)
    expect(kills).toEqual([10])
  })

  it('a needsConfirm answer carries a fresh question id that the next Stop can use', async () => {
    const m = await manager()
    pcs = [grid(10)]
    const r = await m.stop(WIN, false, null)
    expect(r.needsConfirm?.confirmId).toEqual(expect.any(String))
    expect((await m.stop(WIN, false, r.needsConfirm!.confirmId)).stopped).toBe(true)
  })
})

describe('installs that share or contain folders', () => {
  it('a folder nested inside another app\'s folder is reserved: its programs never go to the outer app', async () => {
    const m = await manager([WIN, CAP], (id) => (id === CAP ? { dir: join(dirOf(WIN), 'sub', 'cap') } : {}))
    const inner: ProcInfo = { pid: 5, ppid: 0, path: join(dirOf(WIN), 'sub', 'cap', 'pythonw.exe'), cmd: '', window: true, created: 't0' }
    pcs = [grid(10), inner]
    await m.pollRunning()
    expect(view(m, WIN).running).toBe(true)
    expect(view(m, CAP).running).toBe(true)
    expect(await m.stopInfo(WIN)).toMatchObject({ programs: ['RulZ Image Grid.exe'], others: [] })
    await m.stop(WIN)
    expect(closes).toEqual([10])
    expect(pcs.map((p) => p.pid)).toEqual([5])
  })

  it('a nested install that cannot be recognised by program still holds its folder', async () => {
    const m = await manager([WIN, CAP], (id) =>
      id === CAP ? { dir: join(dirOf(WIN), 'sub', 'cap'), managed: false, method: 'external' as const, launchPath: join(dirOf(WIN), 'sub', 'cap', 'start.bat') } : {}
    )
    pcs = [grid(10), { pid: 8, ppid: 0, path: join(dirOf(WIN), 'sub', 'cap', 'x.exe'), cmd: '', window: true, created: 't0' }]
    expect(await m.stopInfo(WIN)).toMatchObject({ programs: ['RulZ Image Grid.exe'], others: [] })
  })

  it('two apps in one folder: neither may be stopped (shared folder), and neither shows Running', async () => {
    const m = await manager([WIN, CAP], () => ({ dir: dirOf(WIN) }))
    await expect(m.stop(WIN)).rejects.toThrow(/shared folder/)
    await expect(m.stopInfo(CAP)).rejects.toThrow(/shared folder/)
    pcs = [grid(10)]
    await m.pollRunning()
    expect(view(m, WIN).running).toBe(false)
    expect(view(m, CAP).running).toBe(false)
  })
})

describe('folder aliases', () => {
  it('a program under the real path of a linked folder counts, and is stopped', async () => {
    const real = join(root, 'real', 'grid')
    realMap = (p) => (p.toLowerCase().startsWith(dirOf(WIN).toLowerCase()) ? real + p.slice(dirOf(WIN).length) : p)
    const m = await manager([WIN])
    pcs = [{ pid: 10, ppid: 99, path: join(real, 'RulZ Image Grid.exe'), cmd: '', window: true, created: 't0' }]
    await m.pollRunning()
    expect(view(m, WIN).running).toBe(true)
    await m.stopInfo(WIN)
    expect((await m.stop(WIN)).stopped).toBe(true)
    expect(closes).toEqual([10])
  })

  it('a program whose real file lies outside the folder is left alone and named', async () => {
    realMap = (p) => (p.toLowerCase().endsWith('grid.exe') ? 'C:\\Elsewhere\\RulZ Image Grid.exe' : p)
    const m = await manager([WIN])
    pcs = [grid(10)]
    await m.stopInfo(WIN)
    const r = await m.stop(WIN)
    expect(r).toMatchObject({ stopped: false, skipped: ['RulZ Image Grid.exe'] })
    expect(actItems).toEqual([])
  })

  it('a folder whose real path is a drive top or too shallow is refused, and not searched', async () => {
    realMap = (p) => (p.toLowerCase() === dirOf(WIN).toLowerCase() ? 'C:\\Apps' : p)
    const m = await manager([WIN])
    await expect(m.stop(WIN)).rejects.toThrow(/whole drive or sits directly on one/)
    pcs = [proc(10, 99, WIN, 'a.exe', '', true)]
    await m.pollRunning()
    expect(listCalls).toBe(0)
    realMap = (p) => (p.toLowerCase() === dirOf(WIN).toLowerCase() ? 'C:\\' : p)
    await expect(m.stopInfo(WIN)).rejects.toThrow(/whole drive/)
  })

  it('a folder whose real path cannot be found is refused', async () => {
    realMap = () => null
    const m = await manager([WIN])
    await expect(m.stop(WIN)).rejects.toThrow(/folder really is/)
  })
})

describe('a look that a Stop overtook', () => {
  it('does not bring the app back: its result is dropped and the look is made again', async () => {
    const m = await manager()
    pcs = [trayProc(1, WEB, 7870), proc(2, 1, WEB, 'python.exe', 'python.exe webui.py --port 7870')]
    fakeTrays = [tray('RulZ AI Trainer', 7870, { pids: [1, 2] })]
    statusAnswers.set(7870, json('{"busy": false}'))
    await m.stopInfo(WEB)
    listCalls = 0
    // The poll's listing (the first) is taken while the app runs, and is held.
    let release!: () => void
    listGate = new Promise<void>((r) => (release = r))
    gateCall = 1
    const poll = m.pollRunning()
    // The look first asks for the real paths of the installs (a few turns), then lists.
    for (let i = 0; i < 20; i++) await Promise.resolve()
    expect(listCalls).toBe(1)
    // The Stop runs meanwhile and ends.
    expect((await m.stop(WEB)).stopped).toBe(true)
    release()
    await poll
    // The held look saw the app as it was; it must not undo the stop.
    expect(view(m, WEB).running).toBe(false)
    expect(view(m, WEB).browserUrl).toBeNull()
    // And it was made again: the held listing, then a fresh one after the stop (the stop itself lists nothing).
    expect(listCalls).toBe(2)
  })
})

describe('an app located by its .bat file (runsNow)', () => {
  it('is not known to run or not', async () => {
    const m = await manager([CAP], (_id, dir) => ({ managed: false, launchPath: join(dir, 'run.bat') }))
    await writeFile(join(dirOf(CAP), 'run.bat'), '')
    pcs = [proc(7, 99, CAP, '.venv\\Scripts\\pythonw.exe')]
    expect(await m.runsNow(CAP)).toBeNull()
  })
})

describe('two apps in one folder (runsNow)', () => {
  it('can be told only while nothing runs there', async () => {
    const m = await manager([CAP, WIN], () => ({ dir: dirOf(CAP), managed: false }))
    expect([...(await m.runsNowAll([CAP, WIN])).values()]).toEqual([false, false])
    pcs = [proc(7, 99, CAP, '.venv\\Scripts\\pythonw.exe')]
    expect([...(await m.runsNowAll([CAP, WIN])).values()]).toEqual([null, null])
  })
})

describe('the work of browser apps (busyWatch)', () => {
  it('asks the found port as confirmed, other candidates not, each port once, without listing programs', async () => {
    const m = await manager()
    savedSettings = '{"port": 7870}'
    pcs = [trayProc(1, WEB, 7999)]
    fakeTrays = [tray('RulZ AI Trainer', 7999)]
    statusAnswers.set(7999, json('{"busy":false}'))
    await m.pollRunning()
    listCalls = 0
    const targets = await m.workTargets()
    expect(listCalls).toBe(0)
    expect(targets.filter((t) => t.confirmed)).toEqual([{ id: WEB, port: 7999, confirmed: true }])
    expect(targets.map((t) => t.port).sort()).toEqual([...new Set(targets.map((t) => t.port))].sort())
    expect(targets).toContainEqual({ id: WEB, port: 7870, confirmed: false })
    expect(targets.every((t) => t.id === WEB || t.id === LIB)).toBe(true)
  })

  it('confirms the ports of an app the launcher counts as running with no tray found', async () => {
    const m = await manager([WEB, LIB])
    ;(m as unknown as { running: Map<string, unknown> }).running.set(WEB, {})
    expect(await m.workTargets()).toEqual([
      { id: WEB, port: 7870, confirmed: true },
      { id: LIB, port: 8785, confirmed: false }
    ])
  })

  it('shows work only while the app runs, and sends the views only when it differs', async () => {
    const m = await manager()
    m.setWork(WEB, { state: 'busy', what: 'x' })
    expect(view(m, WEB).work).toBeNull()
    pcs = [trayProc(1, WEB, 7870)]
    await m.pollRunning()
    expect(view(m, WEB).work).toEqual({ state: 'busy', what: 'x' })
    sent = []
    m.setWork(WEB, { state: 'busy', what: 'x' })
    m.setWork(LIB, null)
    expect(sent).toHaveLength(0)
    m.setWork(WEB, { state: 'busy', what: 'y' })
    m.setWork(WEB, { state: 'none' })
    m.setWork(WEB, null)
    expect(sent).toHaveLength(3)
  })

  it('tells onStatus what the look at the running apps read', async () => {
    const told: [string, number, StatusAnswer | null][] = []
    const m = await manager([WEB], undefined, (...a) => told.push(a))
    pcs = [trayProc(1, WEB, 7870)]
    fakeTrays = [tray('RulZ AI Trainer', 7870)]
    statusAnswers.set(7870, json('{"busy":true,"what":"Training run"}'))
    await m.pollRunning()
    expect(told).toEqual([[WEB, 7870, statusAnswers.get(7870)]])
  })
})
