import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { CLOSE_WAIT_MS, readStatusAnswer, RUNNING_EVERY_MS, type ProcInfo, type StatusAnswer } from '@shared/running'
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
    close: async (pid) => {
      closes.push(pid)
      if (closeWorks && !immortal.has(pid)) pcs = pcs.filter((p) => p.pid !== pid)
      return true
    },
    kill: async (pid) => {
      kills.push(pid)
      // taskkill /PID /F: that program only, never what it started.
      if (!immortal.has(pid)) pcs = pcs.filter((p) => p.pid !== pid)
      return true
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
  const chrome = (pid = 60, ppid = 2): ProcInfo => ({ pid, ppid, path: 'C:\\Chrome\\chrome.exe', cmd: '', window: false, created: 'c1', outside: true })

  it('asks a browser app whether it is busy, before anything is stopped', async () => {
    const m = await manager()
    pcs = browserSet()
    statusAnswers.set(7870, json('{"busy": true, "what": "Training"}'))
    const info = await m.stopInfo(WEB)
    expect(info).toEqual({ kind: 'browser', programs: ['python.exe', 'pythonw.exe'], busy: 'Training', statusUnknown: false })
    expect(kills).toEqual([])
    expect(closes).toEqual([])
  })

  it('a 404 on a port from the command line is idle; on a guessed port it is unknown (the warning shows)', async () => {
    const m = await manager()
    pcs = browserSet()
    statusAnswers.set(7870, json('Not found', 404))
    expect(await m.stopInfo(WEB)).toMatchObject({ busy: null, statusUnknown: false })
    // A tray without a port of its own: the port is a guess.
    pcs = [proc(1, 99, WEB, 'pythonw.exe', 'pythonw.exe rulz_tray.py --'), proc(2, 1, WEB, 'python.exe', 'python.exe webui.py')]
    expect(await m.stopInfo(WEB)).toMatchObject({ busy: null, statusUnknown: true })
    statusAnswers.set(7870, json('<html>x</html>'))
    expect(await m.stopInfo(WEB)).toMatchObject({ busy: null, statusUnknown: true })
    statusAnswers.delete(7870)
    expect(await m.stopInfo(WEB)).toMatchObject({ busy: null, statusUnknown: true })
  })

  it('a browser app: every program of the folder is ended one by one, tray first, and never with /T', async () => {
    const m = await manager()
    pcs = [...browserSet(), { pid: 77, ppid: 0, path: 'C:\\Outside\\other.exe', cmd: '', window: true, created: 'o' }, proc(50, 0, LIB, 'x.exe')]
    const result = await m.stop(WEB)
    expect(kills).toEqual([1, 2, 3])
    expect(closes).toEqual([])
    expect(result).toEqual({ stopped: true, remaining: [], canForce: false, leftRunning: [] })
    expect(pcs.map((p) => p.pid).sort()).toEqual([50, 77])
    expect(view(m, WEB).running).toBe(false)
  })

  it('what the app started outside its folder is never ended, and the result names it', async () => {
    const m = await manager()
    pcs = [...browserSet(), chrome(), chrome(61, 60)]
    const result = await m.stop(WEB)
    expect(kills).toEqual([1, 2, 3])
    expect(result.stopped).toBe(true)
    expect(result.leftRunning).toEqual(['chrome.exe'])
    expect(pcs.map((p) => p.pid)).toEqual([60, 61])
  })

  it('a program that does not go is reported, and a browser app offers no Force stop', async () => {
    const m = await manager()
    pcs = [...browserSet(), proc(9, 0, WEB, 'python.exe', 'python.exe orphan.py')]
    immortal.add(9)
    const result = await m.stop(WEB)
    expect(kills).toEqual([1, 2, 3, 9])
    expect(result.stopped).toBe(false)
    expect(result.remaining).toEqual(['python.exe'])
    expect(result.canForce).toBe(false)
    expect(result.leftRunning).toEqual([])
  })

  it('a window app closed cleanly: asked to close, not killed', async () => {
    const m = await manager()
    pcs = [proc(10, 99, WIN, 'RulZ Image Grid.exe', 'grid', true)]
    closeWorks = true
    const result = await m.stop(WIN)
    expect(closes).toEqual([10])
    expect(kills).toEqual([])
    expect(result).toEqual({ stopped: true, remaining: [], canForce: false, leftRunning: [] })
    expect(view(m, WIN).running).toBe(false)
  })

  it('a window app that ignores the close: Force stop is offered after CLOSE_WAIT_MS, then ends every program of the folder', async () => {
    const m = await manager()
    pcs = [proc(10, 99, WIN, 'RulZ Image Grid.exe', 'grid', true), proc(11, 10, WIN, 'helper.exe')]
    closeWorks = false
    const start = clock
    const first = await m.stop(WIN)
    expect(closes).toEqual([10])
    expect(kills).toEqual([])
    expect(first.stopped).toBe(false)
    expect(first.canForce).toBe(true)
    expect(clock - start).toBeGreaterThanOrEqual(CLOSE_WAIT_MS)
    const second = await m.stop(WIN, true)
    expect(kills).toEqual([10, 11])
    expect(second).toEqual({ stopped: true, remaining: [], canForce: false, leftRunning: [] })
    expect(view(m, WIN).running).toBe(false)
  })

  it('never touches a program outside the app folder, even when the listing leaks one', async () => {
    const m = await manager()
    pcs = [proc(10, 99, WIN, 'RulZ Image Grid.exe', 'grid', true), { pid: 66, ppid: 0, path: 'C:\\Outside\\x.exe', cmd: '', window: true, created: 'o' }]
    closeWorks = false
    await m.stop(WIN)
    await m.stop(WIN, true)
    expect([...closes, ...kills]).not.toContain(66)
    expect(pcs.map((p) => p.pid)).toEqual([66])
  })

  it('looks again just before the kills, and ends only a program that is still the one found (an id handed out again is spared)', async () => {
    const m = await manager()
    pcs = browserSet()
    // Between the first listing and the kills, program 2 ends and its id goes to another program (a new start time);
    // program 3 ends for good.
    onList = (call) => {
      if (call !== 2) return
      pcs = [pcs[0], { ...pcs[1], created: 'reused' }]
    }
    await m.stop(WEB)
    expect(listDetail.slice(0, 2)).toEqual([true, false])
    expect(kills).toEqual([1])
    expect(pcs.map((p) => p.pid)).toEqual([2])
  })

  it('a listing that fails after the kills reports "stopped, but not checked", not an error', async () => {
    const m = await manager()
    pcs = browserSet()
    onList = (call) => {
      // Listings: 1 first, 2 just before the kills, 3 and later after them.
      if (call === 3) readable = false
    }
    const result = await m.stop(WEB)
    expect(kills).toEqual([1, 2, 3])
    expect(result).toEqual({ stopped: true, remaining: [], canForce: false, leftRunning: [], unchecked: true })
  })

  it('a second Stop of the same app waits for the first', async () => {
    const m = await manager()
    pcs = [proc(10, 99, WIN, 'RulZ Image Grid.exe', 'grid', true)]
    closeWorks = false
    const a = m.stop(WIN)
    const b = m.stop(WIN, true)
    const [first, second] = await Promise.all([a, b])
    expect(first).toMatchObject({ stopped: false, canForce: true })
    expect(second.stopped).toBe(true)
    expect(maxSleeping).toBe(1)
    // The clean close came first, then the kill; the second did not start its listing until the first ended.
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

describe('a look that a Stop overtook', () => {
  it('does not bring the app back: its result is dropped and the look is made again', async () => {
    const m = await manager()
    pcs = [
      proc(1, 99, WEB, 'pythonw.exe', 'pythonw.exe rulz_tray.py --port 7870 --'),
      proc(2, 1, WEB, 'python.exe', 'python.exe webui.py --port 7870')
    ]
    listening.add(7870)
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
    expect(listCalls).toBeGreaterThan(4)
  })
})
