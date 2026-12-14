import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { CLOSE_WAIT_MS, RUNNING_EVERY_MS, type ProcInfo } from '@shared/running'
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
let closes: number[]
let kills: number[]
let answering: Set<number>
let busyAnswer: { busy: string | null; unknown: boolean }
let savedSettings: string | null
let listGate: Promise<void> | null
let readable: boolean
/** What happens when a program is asked to close: it ends (true) or ignores it (false). */
let closeWorks: boolean

const dirOf = (id: string): string => join(root, id)
const proc = (pid: number, ppid: number, id: string, file: string, cmd = '', window = false): ProcInfo => ({
  pid,
  ppid,
  path: join(dirOf(id), file),
  cmd,
  window
})

function tools(): Tools {
  return {
    list: async (dirs) => {
      listCalls++
      if (listGate) await listGate
      if (!readable) return null
      // Like the real one, everything it returns is inside one of the folders asked for. A test adds outside programs
      // on purpose to prove they are not touched: the fake leaks them to prove the manager filters too.
      return pcs.filter((p) => dirs.some((d) => p.path.toLowerCase().startsWith(d.toLowerCase())) || p.path.startsWith('C:\\Outside'))
    },
    close: async (pid) => {
      closes.push(pid)
      if (closeWorks) pcs = pcs.filter((p) => p.pid !== pid)
      return true
    },
    kill: async (pid) => {
      kills.push(pid)
      // taskkill /T: the program and everything below it.
      const gone = new Set([pid])
      for (let grew = true; grew; ) {
        grew = false
        for (const p of pcs) if (gone.has(p.ppid) && !gone.has(p.pid)) (gone.add(p.pid), (grew = true))
      }
      pcs = pcs.filter((p) => !gone.has(p.pid))
      return true
    },
    answers: async (port) => answering.has(port),
    busy: async () => busyAnswer,
    readSettings: async () => savedSettings,
    sleep: async (ms) => {
      clock += ms
    }
  }
}

async function manager(ids: string[] = [WEB, LIB, WIN]): Promise<InstanceType<typeof AppManager>> {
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
      needsSetup: false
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
  closes = []
  kills = []
  answering = new Set()
  busyAnswer = { busy: null, unknown: false }
  savedSettings = null
  listGate = null
  readable = true
  closeWorks = true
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
    pcs = [{ pid: 9, ppid: 0, path: 'C:\\Outside\\evil.exe', cmd: '', window: true }, proc(2, 0, LIB, 'x.exe')]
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

describe('Open in browser', () => {
  const tray = (id: string, port: number | null): ProcInfo =>
    proc(1, 0, id, 'pythonw.exe', `pythonw.exe rulz_tray.py --name x ${port ? `--port ${port}` : ''} --`)

  it('uses the port on the command line, and only when it answers', async () => {
    const m = await manager()
    pcs = [tray(WEB, 7875)]
    await m.pollRunning()
    expect(view(m, WEB).browserUrl).toBeNull()
    answering.add(7875)
    await m.pollRunning()
    expect(view(m, WEB).browserUrl).toBe('http://127.0.0.1:7875/')
  })

  it('without a port on the command line: the saved setting, then the default', async () => {
    const m = await manager()
    pcs = [tray(LIB, null)]
    savedSettings = '{"port": 8800}'
    answering.add(8800)
    answering.add(8785)
    await m.pollRunning()
    expect(view(m, LIB).browserUrl).toBe('http://127.0.0.1:8800/')
    savedSettings = null
    await m.pollRunning()
    expect(view(m, LIB).browserUrl).toBe('http://127.0.0.1:8785/')
  })

  it('a port that answers is not offered for an app that is not running', async () => {
    const m = await manager()
    answering.add(7870)
    await m.pollRunning()
    expect(view(m, WEB).browserUrl).toBeNull()
  })

  it('opens only the checked 127.0.0.1 page, and refuses when it is not there', async () => {
    const { shell } = await import('electron')
    const m = await manager()
    await expect(m.openInBrowser(WEB)).rejects.toThrow(/isn't answering/)
    pcs = [tray(WEB, 7870)]
    answering.add(7870)
    await m.pollRunning()
    await m.openInBrowser(WEB)
    expect(vi.mocked(shell.openExternal)).toHaveBeenCalledWith('http://127.0.0.1:7870/')
  })
})

describe('Stop', () => {
  // The tray program, its server and a training run below the server.
  const browserSet = (): ProcInfo[] => [
    proc(1, 99, WEB, 'pythonw.exe', 'pythonw.exe rulz_tray.py --port 7870 --'),
    proc(2, 1, WEB, 'python.exe', 'python.exe webui.py --port 7870'),
    proc(3, 2, WEB, 'python.exe', 'python.exe -m rulztrainer.train')
  ]

  it('asks a browser app whether it is busy, before anything is stopped', async () => {
    const m = await manager()
    pcs = browserSet()
    busyAnswer = { busy: 'Training', unknown: false }
    const info = await m.stopInfo(WEB)
    expect(info).toEqual({ kind: 'browser', programs: ['python.exe', 'pythonw.exe'], busy: 'Training', statusUnknown: false })
    expect(kills).toEqual([])
    expect(closes).toEqual([])
  })

  it('a browser app: ends the tray program (taskkill /T takes the rest) and nothing outside the folder', async () => {
    const m = await manager()
    pcs = [...browserSet(), { pid: 77, ppid: 0, path: 'C:\\Outside\\other.exe', cmd: '', window: true }, proc(50, 0, LIB, 'x.exe')]
    const result = await m.stop(WEB)
    expect(kills).toEqual([1])
    expect(closes).toEqual([])
    expect(result).toEqual({ stopped: true, remaining: [], canForce: false })
    expect(pcs.map((p) => p.pid).sort()).toEqual([50, 77])
    expect(view(m, WEB).running).toBe(false)
  })

  it('a program left behind is reported, and a browser app offers no Force stop', async () => {
    const m = await manager()
    pcs = [...browserSet(), proc(9, 0, WEB, 'python.exe', 'python.exe orphan.py')]
    // The orphan's parent is not in the folder, so it is a root too, but the tray exists: only the tray is ended.
    const result = await m.stop(WEB)
    expect(kills).toEqual([1])
    expect(result.stopped).toBe(false)
    expect(result.remaining).toEqual(['python.exe'])
    expect(result.canForce).toBe(false)
  })

  it('a window app closed cleanly: asked to close, not killed', async () => {
    const m = await manager()
    pcs = [proc(10, 99, WIN, 'RulZ Image Grid.exe', 'grid', true)]
    closeWorks = true
    const result = await m.stop(WIN)
    expect(closes).toEqual([10])
    expect(kills).toEqual([])
    expect(result).toEqual({ stopped: true, remaining: [], canForce: false })
    expect(view(m, WIN).running).toBe(false)
  })

  it('a window app that ignores the close: Force stop is offered after CLOSE_WAIT_MS, then ends it', async () => {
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
    expect(kills).toEqual([10])
    expect(second).toEqual({ stopped: true, remaining: [], canForce: false })
    expect(view(m, WIN).running).toBe(false)
  })

  it('never touches a program outside the app folder, even when the listing leaks one', async () => {
    const m = await manager()
    pcs = [proc(10, 99, WIN, 'RulZ Image Grid.exe', 'grid', true), { pid: 66, ppid: 0, path: 'C:\\Outside\\x.exe', cmd: '', window: true }]
    closeWorks = false
    await m.stop(WIN)
    await m.stop(WIN, true)
    expect([...closes, ...kills]).not.toContain(66)
    expect(pcs.map((p) => p.pid)).toEqual([66])
  })

  it('nothing running: stopped at once, nothing killed', async () => {
    const m = await manager()
    expect(await m.stop(WIN)).toEqual({ stopped: true, remaining: [], canForce: false })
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
