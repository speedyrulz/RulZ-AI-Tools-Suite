// Tests for the speed fixes of the 2026-12-22 launcher audit that concern the look at running apps:
// M2 (a tray found at an earlier look is not probed again while nothing changed) and M5 (runsNowAll reads the installs once).
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { readStatusAnswer, trayNames, type ProcInfo, type StatusAnswer } from '@shared/running'
import type { InstalledInfo } from '@shared/types'
import { Store } from '../src/main/store'

vi.mock('electron', () => ({ shell: { openExternal: vi.fn() }, app: { getPath: () => tmpdir() } }))

const { AppManager } = await import('../src/main/apps')
type Tools = import('../src/main/apps').ProcessTools

const WEB = 'rulz-trainer' // a browser app (tray "RulZ AI Trainer", default port 7870)
const LIB = 'model-library' // a browser app (tray "RulZ Model Library", default port 8785, saved port setting)
const WIN = 'image-grid' // a window app that is its own .exe

let root: string
let clock: number
let pcs: ProcInfo[]
let trayNamesUp: Set<string>
let trayCalls: string[][]
let statusAnswers: Map<number, StatusAnswer>
let statusCalls: number[]
let readable: boolean
let trayFails: boolean
let savedSettings: string | null
let onList: ((call: number) => void) | null
let listCalls: number

const dirOf = (id: string): string => join(root, id)
const trayProc = (pid: number, id: string, port: number | null, created = 't0'): ProcInfo => ({
  pid,
  ppid: 99,
  path: join(dirOf(id), 'pythonw.exe'),
  cmd: `pythonw.exe rulz_tray.py --name x ${port ? `--port ${port}` : ''} -- python.exe webui.py`,
  window: false,
  created
})
const ok = (): StatusAnswer => readStatusAnswer(200, '{"busy": false}')

function tools(): Tools {
  return {
    list: async (dirs) => {
      listCalls++
      onList?.(listCalls)
      if (!readable) return null
      return pcs.filter((p) => dirs.some((d) => p.path.toLowerCase().startsWith(d.toLowerCase())))
    },
    act: async () => null,
    realpath: (path) => path,
    trays: async (names) => {
      trayCalls.push(names.map((n) => n.mutex))
      if (trayFails) return null
      return names.map((n) => (trayNamesUp.has(n.mutex) ? ('ready' as const) : ('gone' as const)))
    },
    signal: async () => 'gone',
    status: async (port) => {
      statusCalls.push(port)
      return statusAnswers.get(port) ?? null
    },
    readSettings: async () => savedSettings,
    sleep: async () => undefined
  }
}

async function manager(ids: string[] = [WEB, LIB, WIN]): Promise<InstanceType<typeof AppManager>> {
  const store = new Store(join(root, 'data'))
  await store.init()
  for (const id of ids) {
    const dir = dirOf(id)
    const launchPath = id === WIN ? join(dir, 'RulZ Image Grid.exe') : join(dir, 'start.bat')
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
      needsSetup: false
    }
    await store.setInstalled(id, info)
  }
  return new AppManager({
    store,
    catalogDir: join(root, 'catalog'),
    downloadsDir: join(root, 'downloads'),
    iconsDir: join(root, 'icons'),
    emitApps: () => undefined,
    emitJob: () => undefined,
    emitLog: () => undefined,
    procs: tools()
  })
}

const view = (m: InstanceType<typeof AppManager>, id: string) => m.views().find((v) => v.app.id === id)!

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), 'rulz-speed-'))
  clock = 100_000
  pcs = []
  trayNamesUp = new Set([trayNames('RulZ AI Trainer', 7870).mutex])
  trayCalls = []
  statusAnswers = new Map([[7870, ok()]])
  statusCalls = []
  readable = true
  trayFails = false
  savedSettings = null
  onList = null
  listCalls = 0
  vi.spyOn(performance, 'now').mockImplementation(() => clock)
})
afterEach(async () => {
  vi.restoreAllMocks()
  await rm(root, { recursive: true, force: true })
})

describe('M2: a found tray is not probed again while nothing changed', () => {
  it('one probe for several looks; the status page is asked at every look', async () => {
    const m = await manager()
    pcs = [trayProc(1, WEB, 7870)]
    for (let i = 0; i < 4; i++) {
      clock += 10_000
      await m.pollRunning()
      expect(view(m, WEB).browserUrl).toBe('http://127.0.0.1:7870/')
    }
    expect(trayCalls.length).toBe(1)
    expect(statusCalls).toEqual([7870, 7870, 7870, 7870])
  })

  it('a new program (pid) leads to a new probe', async () => {
    const m = await manager()
    pcs = [trayProc(1, WEB, 7870)]
    await m.pollRunning()
    pcs = [trayProc(1, WEB, 7870), { ...trayProc(2, WEB, 7870), cmd: 'python.exe webui.py' }]
    await m.pollRunning()
    expect(trayCalls.length).toBe(2)
  })

  it('a changed start time (same pid, a later program) leads to a new probe', async () => {
    const m = await manager()
    pcs = [trayProc(1, WEB, 7870, 'a')]
    await m.pollRunning()
    pcs = [trayProc(1, WEB, 7870, 'b')]
    await m.pollRunning()
    expect(trayCalls.length).toBe(2)
  })

  it('a program without a start time is never taken as the same: every look probes', async () => {
    const m = await manager()
    pcs = [trayProc(1, WEB, 7870, '')]
    await m.pollRunning()
    await m.pollRunning()
    await m.pollRunning()
    expect(trayCalls.length).toBe(3)
  })

  it('a status page that does not answer: that look shows no address, and the next one probes again', async () => {
    const m = await manager()
    pcs = [trayProc(1, WEB, 7870)]
    await m.pollRunning()
    statusAnswers.clear()
    await m.pollRunning()
    expect(trayCalls.length).toBe(1)
    expect(view(m, WEB).browserUrl).toBeNull()
    expect(view(m, WEB).running).toBe(true)
    statusAnswers.set(7870, ok())
    await m.pollRunning()
    expect(trayCalls.length).toBe(2)
    expect(view(m, WEB).browserUrl).toBe('http://127.0.0.1:7870/')
  })

  it('after 60 seconds the tray is probed for real again', async () => {
    const m = await manager()
    pcs = [trayProc(1, WEB, 7870)]
    await m.pollRunning()
    clock += 59_000
    await m.pollRunning()
    expect(trayCalls.length).toBe(1)
    clock += 2_000
    await m.pollRunning()
    expect(trayCalls.length).toBe(2)
  })

  it('a probe that failed or found no tray is never remembered', async () => {
    const m = await manager()
    pcs = [trayProc(1, WEB, 7870)]
    trayFails = true
    await m.pollRunning()
    trayFails = false
    trayNamesUp.clear()
    await m.pollRunning()
    await m.pollRunning()
    expect(trayCalls.length).toBe(3)
  })

  it('a list that cannot be read, an app that stopped, and a Stop that overtook the look each make the next look probe', async () => {
    const m = await manager()
    pcs = [trayProc(1, WEB, 7870)]
    await m.pollRunning()
    readable = false
    await m.pollRunning()
    readable = true
    await m.pollRunning()
    expect(trayCalls.length).toBe(2)
    // The app is gone for one look.
    pcs = []
    await m.pollRunning()
    pcs = [trayProc(1, WEB, 7870)]
    await m.pollRunning()
    expect(trayCalls.length).toBe(3)
    // A Stop ends while the next look is under way: what that look saw of the app is dropped, memory included.
    onList = () => (m as unknown as { stopGen: Map<string, number> }).stopGen.set(WEB, 1)
    await m.pollRunning()
    onList = null
    await m.pollRunning()
    expect(trayCalls.length).toBe(4)
  })

  it('other candidate ports (a changed saved port) lead to a new probe', async () => {
    const m = await manager()
    trayNamesUp = new Set([trayNames('RulZ Model Library', 8785).mutex])
    statusAnswers = new Map([[8785, ok()]])
    pcs = [trayProc(1, LIB, null)]
    savedSettings = null
    await m.pollRunning()
    await m.pollRunning()
    expect(trayCalls.length).toBe(1)
    savedSettings = '{"port": 8800}'
    await m.pollRunning()
    expect(trayCalls.length).toBe(2)
  })

  it('an app is probed alone when another one changed: the unchanged app keeps its memory', async () => {
    const m = await manager()
    trayNamesUp.add(trayNames('RulZ Model Library', 8785).mutex)
    statusAnswers.set(8785, ok())
    pcs = [trayProc(1, WEB, 7870), trayProc(2, LIB, 8785)]
    await m.pollRunning()
    pcs = [trayProc(1, WEB, 7870), trayProc(3, LIB, 8785)]
    await m.pollRunning()
    expect(trayCalls.length).toBe(2)
    expect(trayCalls[1]).toEqual([trayNames('RulZ Model Library', 8785).mutex])
  })
})

describe('M5: runsNowAll reads the installs once', () => {
  it('however many apps are asked about', async () => {
    const m = await manager()
    const spy = vi.spyOn(m as unknown as { installs: () => unknown }, 'installs')
    const out = await m.runsNowAll([WEB, LIB, WIN])
    expect([...out.values()]).toEqual([false, false, false])
    // One for the listing's assignment of programs, one for the loop: not one per app on top.
    expect(spy.mock.calls.length).toBeLessThanOrEqual(2)
  })
})
