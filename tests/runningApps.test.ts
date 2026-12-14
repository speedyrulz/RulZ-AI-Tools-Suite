import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { CLOSE_WAIT_MS, readStatusAnswer, RUNNING_EVERY_MS, type ActItem, type ProcInfo, type StatusAnswer } from '@shared/running'
import type { AppView, InstalledInfo } from '@shared/types'
import { Store } from '../src/main/store'

vi.mock('electron', () => ({ shell: { openExternal: vi.fn() }, app: { getPath: () => tmpdir() } }))

const { AppManager } = await import('../src/main/apps')
type Tools = import('../src/main/apps').ProcessTools

const WEB = 'rulz-trainer' // a browser app (default port 7870)
const LIB = 'model-library' // a browser app with a saved port setting
const WIN = 'image-grid' // a window app

let root: string
let sent: AppView[][]
let clock: number
/** The programs "running" on the fake PC, whatever folder they are in. */
let pcs: ProcInfo[]
let listCalls: number
/** The `detail` flag of each listing asked for. */
let listDetail: boolean[]
let closes: number[]
let actItems: ActItem[]
/** Called when an act round begins (to change the PC between the question and the act). */
let onAct: (() => void) | null
/** The act round cannot be made at all. */
let actFails: boolean
/** Who listens on a port (default: every program of the fake PC, so the check passes). */
let listenersFn: (port: number) => number[] | null
let listenerCalls: number[]
/** The real path of a path (links followed); null: it can't be resolved. */
let realMap: (path: string) => string | null
let kills: number[]
/** Ports something listens on (a TCP connect works). */
let listening: Set<number>
/** What GET /_rulz/status answers, by port (absent: nothing answers). */
let statusAnswers: Map<number, StatusAnswer>
let connectCalls: number[]
let statusCalls: number[]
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

function tools(): Tools {
  return {
    list: async (dirs, detail = false) => {
      listCalls++
      const call = listCalls
      listDetail.push(detail)
      onList?.(call)
      // What the PC looked like when the listing began.
      const snapshot = pcs
      if (listGate && (gateCall === null || gateCall === call)) await listGate
      if (!readable) return null
      // Like the real one, everything it returns is inside one of the folders asked for (and, with detail, what they
      // started outside). A test adds outside programs on purpose to prove they are not touched: the fake leaks them to
      // prove the manager filters too.
      return snapshot.filter(
        (p) =>
          (detail || !p.outside) &&
          (dirs.some((d) => p.path.toLowerCase().startsWith(d.toLowerCase())) || p.path.startsWith('C:\\Outside') || p.outside)
      )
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
    listeners: async (port) => {
      listenerCalls.push(port)
      return listenersFn(port)
    },
    connects: async (port) => {
      connectCalls.push(port)
      return listening.has(port)
    },
    status: async (port) => {
      statusCalls.push(port)
      return statusAnswers.get(port) ?? null
    },
    alive: (pid) => pcs.some((p) => p.pid === pid),
    readSettings: async () => savedSettings,
    sleep: async (ms) => {
      sleeping++
      maxSleeping = Math.max(maxSleeping, sleeping)
      clock += ms
      await Promise.resolve()
      sleeping--
    }
  }
}

async function manager(
  ids: string[] = [WEB, LIB, WIN],
  install: (id: string, dir: string) => Partial<InstalledInfo> = () => ({})
): Promise<InstanceType<typeof AppManager>> {
  const store = new Store(join(root, 'data'))
  await store.init()
  for (const id of ids) {
    const dir = dirOf(id)
    await mkdir(dir, { recursive: true })
    const launchPath = join(dir, 'start.bat')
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
  return new AppManager({
    store,
    catalogDir: join(root, 'catalog'),
    downloadsDir: join(root, 'downloads'),
    iconsDir: join(root, 'icons'),
    emitApps: (list) => sent.push(list),
    emitJob: () => undefined,
    emitLog: () => undefined,
    procs: tools()
  })
}

const view = (m: InstanceType<typeof AppManager>, id: string): AppView => m.views().find((v) => v.app.id === id)!

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), 'rulz-running-'))
  sent = []
  clock = 100_000
  pcs = []
  listCalls = 0
  listDetail = []
  closes = []
  actItems = []
  onAct = null
  actFails = false
  listenersFn = () => pcs.map((p) => p.pid)
  listenerCalls = []
  realMap = (p) => p
  kills = []
  listening = new Set()
  statusAnswers = new Map()
  connectCalls = []
  statusCalls = []
  savedSettings = null
  listGate = null
  gateCall = null
  readable = true
  onList = null
  closeWorks = true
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

describe('the look at running apps', () => {
  it('finds apps started by anyone with ONE listing for all apps', async () => {
    const m = await manager()
    pcs = [proc(1, 0, WEB, 'pythonw.exe', 'pythonw.exe rulz_tray.py --port 7870'), proc(5, 0, WIN, 'RulZ Image Grid.exe')]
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

  it('a Stop of such an install ends its program file and in-folder children, not the other programs of the folder', async () => {
    const m = await manager([WIN], external('app.exe'))
    pcs = [proc(1, 0, WIN, 'other-tool.exe'), proc(3, 0, WIN, 'app.exe', 'app', true), proc(4, 3, WIN, 'helper.exe')]
    closeWorks = false
    await m.stopInfo(WIN)
    const first = await m.stop(WIN)
    expect(closes).toEqual([3])
    expect(first.remaining).toEqual(['app.exe', 'helper.exe'])
    await m.stop(WIN, true)
    expect(kills).toEqual([3, 4])
    expect(pcs.map((p) => p.pid)).toEqual([1])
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
      launchPath: 'C:\\Apps\\a.bat',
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
  const tray = (id: string, port: number | null): ProcInfo =>
    proc(1, 0, id, 'pythonw.exe', `pythonw.exe rulz_tray.py --name x ${port ? `--port ${port}` : ''} --`)

  it('uses the port on the command line, and a TCP connect is enough (no HTTP request)', async () => {
    const m = await manager()
    pcs = [tray(WEB, 7875)]
    await m.pollRunning()
    expect(view(m, WEB).browserUrl).toBeNull()
    listening.add(7875)
    await m.pollRunning()
    expect(view(m, WEB).browserUrl).toBe('http://127.0.0.1:7875/')
    expect(connectCalls).toEqual([7875, 7875])
    expect(statusCalls).toEqual([])
  })

  it('takes a --port from the tray or its server only, not from a training run or another program of the folder', async () => {
    const m = await manager()
    pcs = [
      tray(WEB, null),
      proc(2, 1, WEB, 'python.exe', 'python.exe webui.py'),
      proc(3, 2, WEB, 'python.exe', 'python.exe -m train --port 29500'),
      proc(4, 99, WEB, 'python.exe', 'python.exe stray.py --port 9999')
    ]
    listening.add(29500)
    listening.add(9999)
    statusAnswers.set(7870, json('{"busy": false}'))
    await m.pollRunning()
    // Neither stray port is used: the page is the default port, proved by its status page.
    expect(view(m, WEB).browserUrl).toBe('http://127.0.0.1:7870/')
    expect(connectCalls).toEqual([])
  })

  it('without a port on the command line: the saved setting, then the default, each only if the status page answers 200 with JSON', async () => {
    const m = await manager()
    pcs = [tray(LIB, null)]
    savedSettings = '{"port": 8800}'
    listening.add(8800)
    listening.add(8785)
    await m.pollRunning()
    // Something is listening, but it is not proven to be the app: hidden.
    expect(view(m, LIB).browserUrl).toBeNull()
    statusAnswers.set(8800, json('Not found', 404))
    await m.pollRunning()
    expect(view(m, LIB).browserUrl).toBeNull()
    statusAnswers.set(8800, json('<html>hi</html>'))
    await m.pollRunning()
    expect(view(m, LIB).browserUrl).toBeNull()
    statusAnswers.set(8800, json('{"busy": false}'))
    await m.pollRunning()
    expect(view(m, LIB).browserUrl).toBe('http://127.0.0.1:8800/')
    savedSettings = null
    statusAnswers.set(8785, json('{"busy": false}'))
    await m.pollRunning()
    expect(view(m, LIB).browserUrl).toBe('http://127.0.0.1:8785/')
    expect(connectCalls).toEqual([])
  })

  it('a port that answers is not offered for an app that is not running', async () => {
    const m = await manager()
    listening.add(7870)
    statusAnswers.set(7870, json('{"busy": false}'))
    await m.pollRunning()
    expect(view(m, WEB).browserUrl).toBeNull()
    expect(connectCalls.length + statusCalls.length).toBe(0)
  })

  it('two different ports on the tray command line are ambiguous: a guess, so only the status page proves the app', async () => {
    const m = await manager()
    pcs = [proc(1, 99, WEB, 'pythonw.exe', 'pythonw.exe rulz_tray.py --port 7875 -- python.exe webui.py --port 7999')]
    listening.add(7875)
    listening.add(7999)
    await m.pollRunning()
    expect(view(m, WEB).browserUrl).toBeNull()
    expect(connectCalls).toEqual([])
    statusAnswers.set(7870, json('{"busy": false}'))
    await m.pollRunning()
    expect(view(m, WEB).browserUrl).toBe('http://127.0.0.1:7870/')
  })

  it('a listing that fails clears the page address (the running state stays)', async () => {
    const m = await manager()
    pcs = [tray(WEB, 7870)]
    listening.add(7870)
    await m.pollRunning()
    expect(view(m, WEB).browserUrl).not.toBeNull()
    readable = false
    await m.pollRunning()
    expect(view(m, WEB).browserUrl).toBeNull()
    expect(view(m, WEB).running).toBe(true)
  })

  it('refuses when the listing is old and the app has gone, or its page stopped answering', async () => {
    const { shell } = await import('electron')
    vi.mocked(shell.openExternal).mockClear()
    const m = await manager()
    pcs = [tray(WEB, 7870)]
    listening.add(7870)
    await m.pollRunning()
    // The listing is older than 10 seconds and the app has gone since: a fresh look refuses.
    clock += 11_000
    pcs = []
    await expect(m.openInBrowser(WEB)).rejects.toThrow(/isn't answering any more/)
    // Running, but the page stopped answering within the listing's age.
    pcs = [tray(WEB, 7870)]
    await m.pollRunning()
    listening.delete(7870)
    await expect(m.openInBrowser(WEB)).rejects.toThrow(/isn't answering any more/)
    expect(vi.mocked(shell.openExternal)).not.toHaveBeenCalled()
  })

  it('an old listing is renewed before opening', async () => {
    const m = await manager()
    pcs = [tray(WEB, 7870)]
    listening.add(7870)
    await m.pollRunning()
    const before = listCalls
    await m.openInBrowser(WEB)
    // Only the owner check's own listing.
    expect(listCalls).toBe(before + 1)
    clock += 11_000
    await m.openInBrowser(WEB)
    // The old look is renewed first, then the owner check.
    expect(listCalls).toBe(before + 3)
  })

  it('opens only when the program that listens on the port is one of the app\'s own (checked on the click, not on the poll)', async () => {
    const { shell } = await import('electron')
    vi.mocked(shell.openExternal).mockClear()
    const m = await manager()
    pcs = [tray(WEB, 7870), proc(2, 1, WEB, 'python.exe', 'python.exe webui.py --port 7870'), { pid: 900, ppid: 0, path: 'C:\\Other\\squatter.exe', cmd: '', window: false, created: 'q' }]
    listening.add(7870)
    await m.pollRunning()
    expect(listenerCalls).toEqual([])
    // Another program holds the port.
    listenersFn = () => [900]
    await expect(m.openInBrowser(WEB)).rejects.toThrow(/isn't answering any more/)
    // The owner cannot be read, or nothing is found.
    listenersFn = () => null
    await expect(m.openInBrowser(WEB)).rejects.toThrow(/isn't answering any more/)
    expect(vi.mocked(shell.openExternal)).not.toHaveBeenCalled()
    // The app's server listens (a child of the tray).
    listenersFn = () => [2]
    await m.openInBrowser(WEB)
    expect(listenerCalls.length).toBe(3)
    expect(vi.mocked(shell.openExternal)).toHaveBeenCalledWith('http://127.0.0.1:7870/')
  })

  it('opens only the checked 127.0.0.1 page, and refuses when it is not there', async () => {
    const { shell } = await import('electron')
    const m = await manager()
    await expect(m.openInBrowser(WEB)).rejects.toThrow(/isn't answering/)
    pcs = [tray(WEB, 7870)]
    listening.add(7870)
    await m.pollRunning()
    await m.openInBrowser(WEB)
    expect(vi.mocked(shell.openExternal)).toHaveBeenCalledWith('http://127.0.0.1:7870/')
  })
})

describe('Stop', () => {
  // The tray program, its server and a training run below the server, and a browser the server opened (outside).
  const browserSet = (): ProcInfo[] => [
    proc(1, 99, WEB, 'pythonw.exe', 'pythonw.exe rulz_tray.py --port 7870 --'),
    proc(2, 1, WEB, 'python.exe', 'python.exe webui.py --port 7870'),
    proc(3, 2, WEB, 'python.exe', 'python.exe -m rulztrainer.train')
  ]
  const chrome = (pid = 60, ppid = 2): ProcInfo => ({ pid, ppid, path: 'C:\\Chrome\\chrome.exe', cmd: '', window: false, created: 'z1', outside: true })
  const gridWin = (): ProcInfo[] => [proc(10, 99, WIN, 'RulZ Image Grid.exe', 'grid', true), proc(11, 10, WIN, 'helper.exe')]
  /** The Stop question, answered, then the Stop. */
  const asked = async (m: InstanceType<typeof AppManager>, id: string, force = false) => {
    await m.stopInfo(id)
    return m.stop(id, force)
  }

  it('asks a browser app whether it is busy, before anything is stopped', async () => {
    const m = await manager()
    pcs = browserSet()
    statusAnswers.set(7870, json('{"busy": true, "what": "Training"}'))
    const info = await m.stopInfo(WEB)
    expect(info).toEqual({ kind: 'browser', programs: ['python.exe', 'pythonw.exe'], others: [], busy: 'Training', statusUnknown: false, canClose: false })
    expect(kills).toEqual([])
    expect(closes).toEqual([])
  })

  it('only a status object is known: a 404, text, no answer or another object is unknown (the warning shows)', async () => {
    const m = await manager()
    pcs = browserSet()
    statusAnswers.set(7870, json('{"busy": false}'))
    expect(await m.stopInfo(WEB)).toMatchObject({ busy: null, statusUnknown: false })
    for (const a of [json('Not found', 404), json('<html>x</html>'), json('{"ok": true}')]) {
      statusAnswers.set(7870, a)
      expect(await m.stopInfo(WEB)).toMatchObject({ busy: null, statusUnknown: true })
    }
    statusAnswers.delete(7870)
    expect(await m.stopInfo(WEB)).toMatchObject({ busy: null, statusUnknown: true })
  })

  it('a browser app: the tray and what it started are ended one by one, tray first, never with /T, and by identity', async () => {
    const m = await manager()
    pcs = [...browserSet(), { pid: 77, ppid: 0, path: 'C:\\Outside\\other.exe', cmd: '', window: true, created: 'o' }, proc(50, 0, LIB, 'x.exe')]
    const result = await asked(m, WEB)
    expect(kills).toEqual([1, 2, 3])
    expect(closes).toEqual([])
    expect(result).toEqual({ stopped: true, remaining: [], canForce: false, leftRunning: [] })
    expect(pcs.map((p) => p.pid).sort()).toEqual([50, 77])
    expect(view(m, WEB).running).toBe(false)
    // Every act carried the identity it was listed with.
    expect(actItems.map((i) => [i.pid, i.created, i.mode])).toEqual([[1, 't0', 'kill'], [2, 't0', 'kill'], [3, 't0', 'kill']])
  })

  it('other programs in the folder that the tray did not start are left alone, and named', async () => {
    const m = await manager()
    pcs = [...browserSet(), proc(9, 0, WEB, 'python.exe', 'python.exe orphan.py')]
    const info = await m.stopInfo(WEB)
    expect(info.others).toEqual(['python.exe'])
    const result = await m.stop(WEB)
    expect(kills).toEqual([1, 2, 3])
    expect(result.stopped).toBe(true)
    expect(result.leftRunning).toEqual(['python.exe'])
    expect(pcs.map((p) => p.pid)).toEqual([9])
  })

  it('a tray is the exact script argument: a program that only mentions rulz_tray.py is not the tray', async () => {
    const m = await manager()
    pcs = [proc(1, 99, WEB, 'python.exe', 'python.exe notes.py about rulz_tray.py'), proc(2, 99, WEB, 'python.exe', 'python.exe webui.py --port 7870')]
    // No tray: the recognised server is the root; the other program is left alone.
    const result = await asked(m, WEB)
    expect(kills).toEqual([2])
    expect(result.leftRunning).toEqual(['python.exe'])
  })

  it('a browser app with no recognisable server root is not stopped on a guess', async () => {
    const m = await manager()
    pcs = [proc(9, 99, WEB, 'python.exe', 'python.exe something_else.py')]
    const result = await asked(m, WEB)
    expect(result.stopped).toBe(false)
    expect(result.remaining).toEqual(['python.exe'])
    expect(kills).toEqual([])
  })

  it('what the app started outside its folder is never ended, and the result names it', async () => {
    const m = await manager()
    pcs = [...browserSet(), chrome(), chrome(61, 60)]
    const result = await asked(m, WEB)
    expect(kills).toEqual([1, 2, 3])
    expect(result.stopped).toBe(true)
    expect(result.leftRunning).toEqual(['chrome.exe'])
    expect(pcs.map((p) => p.pid)).toEqual([60, 61])
  })

  it('a program that does not go is reported, and a browser app offers no Force stop', async () => {
    const m = await manager()
    pcs = browserSet()
    immortal.add(3)
    const result = await asked(m, WEB)
    expect(kills).toEqual([1, 2, 3])
    expect(result.stopped).toBe(false)
    expect(result.remaining).toEqual(['python.exe'])
    expect(result.canForce).toBe(false)
  })

  it('a survivor whose parent exited is still counted as running (identity, not ownership)', async () => {
    const m = await manager()
    pcs = browserSet()
    immortal.add(3)
    // After the kills the worker's parent is gone: it would no longer be assigned to the app by ownership.
    onList = (call) => {
      if (call >= 3) pcs = pcs.map((p) => (p.pid === 3 ? { ...p, ppid: 4242 } : p))
    }
    const result = await asked(m, WEB)
    expect(result.stopped).toBe(false)
    expect(result.remaining).toEqual(['python.exe'])
  })

  it('a window app closed cleanly: asked to close, not killed', async () => {
    const m = await manager()
    pcs = [proc(10, 99, WIN, 'RulZ Image Grid.exe', 'grid', true)]
    closeWorks = true
    const result = await asked(m, WIN)
    expect(closes).toEqual([10])
    expect(kills).toEqual([])
    expect(result).toEqual({ stopped: true, remaining: [], canForce: false, leftRunning: [] })
    expect(view(m, WIN).running).toBe(false)
  })

  it('a window app that ignores the close: Force stop is offered after CLOSE_WAIT_MS, then ends every program of the folder', async () => {
    const m = await manager()
    pcs = gridWin()
    closeWorks = false
    const start = clock
    const first = await asked(m, WIN)
    expect(closes).toEqual([10])
    expect(kills).toEqual([])
    expect(first.stopped).toBe(false)
    expect(first.canForce).toBe(true)
    // One deadline for the whole clean close.
    expect(clock - start).toBeGreaterThanOrEqual(CLOSE_WAIT_MS)
    expect(clock - start).toBeLessThanOrEqual(CLOSE_WAIT_MS + 1000)
    // A Force stop is allowed because the clean close was tried in this record.
    const second = await m.stop(WIN, true)
    expect(kills).toEqual([10, 11])
    expect(second).toEqual({ stopped: true, remaining: [], canForce: false, leftRunning: [] })
    expect(view(m, WIN).running).toBe(false)
  })

  it('the close is sent only to a verified window owner: with none, there is no clean close and Force stop is offered at once', async () => {
    const m = await manager()
    pcs = [proc(10, 99, WIN, 'RulZ Image Grid.exe', 'grid', false)]
    const info = await m.stopInfo(WIN)
    expect(info.canClose).toBe(false)
    const first = await m.stop(WIN)
    expect(first).toMatchObject({ stopped: false, canForce: true })
    expect(closes).toEqual([])
    expect(kills).toEqual([])
    const forced = await m.stop(WIN, true)
    expect(forced.stopped).toBe(true)
    expect(kills).toEqual([10])
  })

  it('a Force stop needs a clean close first, when there is a window to ask', async () => {
    const m = await manager()
    pcs = gridWin()
    await m.stopInfo(WIN)
    const r = await m.stop(WIN, true)
    expect(r.needsConfirm).toBeDefined()
    expect(kills).toEqual([])
    expect(pcs.length).toBe(2)
  })

  it('never touches a program outside the app folder, even when the listing leaks one', async () => {
    const m = await manager()
    pcs = [proc(10, 99, WIN, 'RulZ Image Grid.exe', 'grid', true), { pid: 66, ppid: 0, path: 'C:\\Outside\\x.exe', cmd: '', window: true, created: 'o' }]
    closeWorks = false
    await asked(m, WIN)
    await m.stop(WIN, true)
    expect([...closes, ...kills]).not.toContain(66)
    expect(pcs.map((p) => p.pid)).toEqual([66])
  })

  it('a program whose id was handed out again is not ended: the act checks the identity (and it is reported)', async () => {
    const m = await manager()
    pcs = browserSet()
    await m.stopInfo(WEB)
    // Between the question and the act, program 2 ends and its id goes to another program (a new start time).
    onAct = () => {
      pcs = [pcs[0], { ...pcs[1], created: 'reused' }, pcs[2]]
      onAct = null
    }
    const result = await m.stop(WEB)
    expect(kills).toEqual([1, 3])
    expect(pcs.map((p) => p.pid)).toEqual([2])
    expect(result.skipped).toEqual(['python.exe'])
  })

  it('when the program cannot be checked at all the round fails closed: nothing ended, outcome unknown', async () => {
    const m = await manager()
    pcs = browserSet()
    await m.stopInfo(WEB)
    actFails = true
    const result = await m.stop(WEB)
    expect(kills).toEqual([])
    expect(result.stopped).toBe(false)
    expect(pcs.length).toBe(3)
  })

  it('a listing that fails after the act: the outcome is unknown, the app stays Running, and a check can settle it', async () => {
    const m = await manager()
    pcs = browserSet()
    await m.pollRunning()
    expect(view(m, WEB).running).toBe(true)
    await m.stopInfo(WEB)
    onAct = () => {
      readable = false
    }
    const result = await m.stop(WEB)
    expect(kills).toEqual([1, 2, 3])
    expect(result).toEqual({ stopped: false, remaining: [], canForce: false, leftRunning: [], unknown: true })
    expect(view(m, WEB).running).toBe(true)
    // Still can't look: still not known.
    expect(await m.stopCheck(WEB)).toMatchObject({ unknown: true })
    readable = true
    const checked = await m.stopCheck(WEB)
    expect(checked).toMatchObject({ stopped: true, remaining: [] })
    expect(view(m, WEB).running).toBe(false)
  })

  it('a check after an unknown outcome that finds the programs still there says so', async () => {
    const m = await manager()
    pcs = browserSet()
    immortal.add(2)
    await m.stopInfo(WEB)
    onAct = () => {
      readable = false
    }
    await m.stop(WEB)
    readable = true
    const checked = await m.stopCheck(WEB)
    expect(checked.stopped).toBe(false)
    expect(checked.remaining).toEqual(['python.exe'])
  })

  it('a program that started again during the stop: restarted, still Running, and a fresh question is needed', async () => {
    const m = await manager()
    pcs = browserSet()
    await m.pollRunning()
    await m.stopInfo(WEB)
    // The look after the act (the fourth listing: poll, question, stop, look) finds a new tray that was not in the plan.
    onList = (call) => {
      if (call === 4) pcs = [...pcs, proc(30, 99, WEB, 'pythonw.exe', 'pythonw.exe rulz_tray.py --port 7870 --', false, 't9')]
    }
    const result = await m.stop(WEB)
    expect(kills).toEqual([1, 2, 3])
    expect(result).toMatchObject({ stopped: false, restarted: true, remaining: ['pythonw.exe'] })
    expect(view(m, WEB).running).toBe(true)
    onList = null
    // Acting on the new program needs a fresh question.
    const again = await m.stop(WEB)
    expect(again.needsConfirm).toBeDefined()
    expect(pcs.map((p) => p.pid)).toEqual([30])
  })

  it('a second Stop of the same app waits for the first', async () => {
    const m = await manager()
    pcs = [proc(10, 99, WIN, 'RulZ Image Grid.exe', 'grid', true)]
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

  it('nothing running: stopped at once, nothing killed', async () => {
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

describe('a Stop goes ahead only on a recent, matching question', () => {
  const set = (): ProcInfo[] => [
    proc(1, 99, WEB, 'pythonw.exe', 'pythonw.exe rulz_tray.py --port 7870 --'),
    proc(2, 1, WEB, 'python.exe', 'python.exe webui.py --port 7870')
  ]

  it('without a question the Stop only asks', async () => {
    const m = await manager()
    pcs = set()
    const r = await m.stop(WEB)
    expect(r.stopped).toBe(false)
    expect(r.needsConfirm).toMatchObject({ kind: 'browser', programs: ['python.exe', 'pythonw.exe'] })
    expect(kills).toEqual([])
    // The answer it gave is a question now: the next Stop goes ahead.
    expect((await m.stop(WEB)).stopped).toBe(true)
  })

  it('a question older than two minutes is asked again', async () => {
    const m = await manager()
    pcs = set()
    await m.stopInfo(WEB)
    clock += 121_000
    const r = await m.stop(WEB)
    expect(r.needsConfirm).toBeDefined()
    expect(kills).toEqual([])
  })

  it('new programs since the question: asked again with the new facts', async () => {
    const m = await manager()
    pcs = set()
    await m.stopInfo(WEB)
    pcs = [...pcs, proc(3, 2, WEB, 'python.exe', 'python.exe -m rulztrainer.train')]
    const r = await m.stop(WEB)
    expect(r.needsConfirm?.programs).toEqual(['python.exe', 'pythonw.exe'])
    expect(kills).toEqual([])
    expect((await m.stop(WEB)).stopped).toBe(true)
    expect(kills).toEqual([1, 2, 3])
  })

  it('busy now but not at the question: asked again, with the busy work shown', async () => {
    const m = await manager()
    pcs = set()
    statusAnswers.set(7870, json('{"busy": false}'))
    await m.stopInfo(WEB)
    statusAnswers.set(7870, json('{"busy": true, "what": "Training"}'))
    const r = await m.stop(WEB)
    expect(r.needsConfirm?.busy).toBe('Training')
    expect(kills).toEqual([])
    expect((await m.stop(WEB)).stopped).toBe(true)
  })
})

describe('installs that share or contain folders', () => {
  it('a folder nested inside another app\'s folder is reserved: its programs never go to the outer app', async () => {
    const m = await manager([WEB, WIN], (id) => (id === WIN ? { dir: join(dirOf(WEB), 'sub', 'grid'), launchPath: join(dirOf(WEB), 'sub', 'grid', 'a.exe') } : {}))
    const inner = (pid: number, file: string): ProcInfo => ({ pid, ppid: 0, path: join(dirOf(WEB), 'sub', 'grid', file), cmd: file, window: true, created: 't0' })
    pcs = [proc(1, 99, WEB, 'pythonw.exe', 'pythonw.exe rulz_tray.py --port 7870 --'), inner(5, 'RulZ Image Grid.exe')]
    await m.pollRunning()
    expect(view(m, WEB).running).toBe(true)
    expect(view(m, WIN).running).toBe(true)
    const info = await m.stopInfo(WEB)
    expect(info.programs).toEqual(['pythonw.exe'])
    await m.stop(WEB)
    expect(kills).toEqual([1])
    expect(pcs.map((p) => p.pid)).toEqual([5])
  })

  it('a nested install that cannot be recognised by program still holds its folder', async () => {
    const m = await manager([WEB, WIN], (id) =>
      id === WIN ? { dir: join(dirOf(WEB), 'sub', 'grid'), managed: false, method: 'external' as const, launchPath: join(dirOf(WEB), 'sub', 'grid', 'start.bat') } : {}
    )
    pcs = [proc(1, 99, WEB, 'pythonw.exe', 'pythonw.exe rulz_tray.py --port 7870 --'), { pid: 8, ppid: 0, path: join(dirOf(WEB), 'sub', 'grid', 'x.exe'), cmd: '', window: false, created: 't0' }]
    const info = await m.stopInfo(WEB)
    expect(info.programs).toEqual(['pythonw.exe'])
    expect(info.others).toEqual([])
  })

  it('two apps in one folder: neither may be stopped (shared folder)', async () => {
    const m = await manager([WEB, WIN], (_id, _dir) => ({ dir: dirOf(WEB) }))
    await expect(m.stop(WEB)).rejects.toThrow(/shared folder/)
    await expect(m.stopInfo(WIN)).rejects.toThrow(/shared folder/)
    pcs = [proc(1, 99, WEB, 'pythonw.exe', 'pythonw.exe rulz_tray.py --port 7870 --')]
    await m.pollRunning()
    expect(view(m, WEB).running).toBe(false)
    expect(view(m, WIN).running).toBe(false)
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
    const r = await asked2(m, WIN)
    expect(r.stopped).toBe(true)
    expect(closes).toEqual([10])
  })

  it('a program that looks to be inside the folder but resolves outside it is left alone and named', async () => {
    realMap = (p) => (p.toLowerCase().endsWith('evil.exe') ? 'C:\\Elsewhere\\evil.exe' : p)
    const m = await manager([WIN])
    pcs = [proc(10, 99, WIN, 'RulZ Image Grid.exe', '', true), proc(11, 10, WIN, 'evil.exe')]
    closeWorks = true
    const r = await asked2(m, WIN)
    expect(closes).toEqual([10])
    expect(kills).not.toContain(11)
    expect(pcs.map((p) => p.pid)).toEqual([11])
    // It still runs, so the app is not stopped: it is named as left alone, and Force stop cannot help.
    expect(r).toMatchObject({ stopped: false, remaining: ['evil.exe'], skipped: ['evil.exe'], canForce: false })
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

/** The Stop question, then the Stop (for tests outside the Stop block). */
async function asked2(m: InstanceType<typeof AppManager>, id: string, force = false) {
  await m.stopInfo(id)
  return m.stop(id, force)
}

describe('a look that a Stop overtook', () => {
  it('does not bring the app back: its result is dropped and the look is made again', async () => {
    const m = await manager()
    pcs = [
      proc(1, 99, WEB, 'pythonw.exe', 'pythonw.exe rulz_tray.py --port 7870 --'),
      proc(2, 1, WEB, 'python.exe', 'python.exe webui.py --port 7870')
    ]
    listening.add(7870)
    await m.stopInfo(WEB)
    listCalls = 0
    // The poll's listing (the first) is taken while the app runs, and is held.
    let release!: () => void
    listGate = new Promise<void>((r) => (release = r))
    gateCall = 1
    const poll = m.pollRunning()
    await Promise.resolve()
    expect(listCalls).toBe(1)
    // The Stop runs meanwhile (listings 2 and later are not held) and ends.
    const result = await m.stop(WEB)
    expect(result.stopped).toBe(true)
    release()
    await poll
    // The held look saw the app as it was; it must not undo the stop.
    expect(view(m, WEB).running).toBe(false)
    expect(view(m, WEB).browserUrl).toBeNull()
    // And it was made again (a fresh listing after the stop).
    expect(listCalls).toBeGreaterThan(3)
  })
})
