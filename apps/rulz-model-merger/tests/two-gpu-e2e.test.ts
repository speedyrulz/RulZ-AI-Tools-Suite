// A sweep on two cards with real processes (Windows only): two fake ComfyUI servers (tests/fixtures/win/fake_comfy.py) run through
// the real process host, answer over real HTTP and websockets, and are really stopped. No GPU, no ComfyUI, and no port
// of a real server is asked. Every process is checked gone afterwards.
import { spawnSync } from 'node:child_process'
import { existsSync, readFileSync } from 'node:fs'
import { copyFile, mkdir, mkdtemp, readdir, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterAll, afterEach, beforeAll, describe, expect, it } from 'vitest'
import { gridRowParts, type GridJob, type GridRequest } from '@shared/grid'
import { DEFAULT_SETTINGS, type GpuInfo, type OwnServerSettings } from '@shared/types'
import { ComfyClient, probeServer } from '../src/main/comfy/client'
import { GridService } from '../src/main/grid/service'
import { pythonOf } from '../src/main/server/launch'
import { OwnServer } from '../src/main/server/ownServer'
import { runPreflight } from '../src/main/server/preflight'
import { SecondServer } from '../src/main/server/secondServer'
import { pythonEnv } from '../src/main/win/env'
import { killProcessTree, sendCtrlC, startHostedProcess, type HostedProcess } from '../src/main/win/processHost'
import { queryProcess } from '../src/main/win/processInfo'
import { CARD1, CARD2, objectInfo, recipe, until, WORKFLOW } from './fixtures/twoGpu'

const HELPERS = fileURLToPath(new URL('../engine/win', import.meta.url))
const FAKE = fileURLToPath(new URL('./fixtures/win/fake_comfy.py', import.meta.url))
const found = process.platform === 'win32' ? spawnSync(process.env.RULZ_TEST_PYTHON || 'python', ['-c', 'import sys; print(sys.executable)'], { windowsHide: true, encoding: 'utf8' }) : null
const PYTHON = found?.status === 0 ? found.stdout.trim() : ''

function alive(pid: number): boolean {
  try {
    process.kill(pid, 0)
    return true
  } catch {
    return false
  }
}

describe.runIf(PYTHON !== '')('two real servers', () => {
  let root: string
  let comfy: string
  let base: string
  let own: OwnServerSettings
  let first: OwnServer
  let secondOwn: OwnServer
  let second: SecondServer
  let grids: GridService
  const hosted: HostedProcess[] = []
  const pids: number[] = []
  const gpus = [CARD1, CARD2].map((c) => ({ index: c.index, name: c.name, memoryTotalMiB: 16380, memoryUsedMiB: 0 })) as unknown as GpuInfo[]

  beforeAll(async () => {
    root = await mkdtemp(join(tmpdir(), 'two-gpu-e2e-'))
    comfy = join(root, 'ComfyUI')
    base = join(root, 'base')
    await mkdir(join(comfy, 'models'), { recursive: true })
    await copyFile(FAKE, join(comfy, 'main.py'))
    await writeFile(join(comfy, 'cards.json'), JSON.stringify([CARD1.name, CARD2.name]))
    await writeFile(join(comfy, 'object_info.json'), JSON.stringify(objectInfo()))
    await writeFile(join(root, 'workflow.json'), JSON.stringify(WORKFLOW))
    own = {
      ...DEFAULT_SETTINGS.ownServer,
      comfyDir: comfy,
      python: PYTHON,
      baseDir: base,
      modelsDir: '',
      device: { kind: 'gpu', ...CARD1 },
      portStart: 20_000 + (process.pid % 20_000),
      stopTimeoutSec: 10
    }
    const server = (settings: () => OwnServerSettings, inputDirectory?: () => string | null): OwnServer =>
      new OwnServer({
        settings,
        ...(inputDirectory ? { inputDirectory } : {}),
        probe: async (url) => {
          try {
            const s = await new ComfyClient(url, { timeoutMs: 1500 }).systemStats()
            return { argv: s.argv, devices: s.devices }
          } catch {
            return null
          }
        },
        startProcess: (launch) => {
          const p = startHostedProcess({ python: launch.python, helpersDir: HELPERS, target: [launch.python, ...launch.args], cwd: launch.cwd, env: launch.env })
          hosted.push(p)
          p.on('info', (i: { realPid: number }) => pids.push(i.realPid))
          return p
        },
        queryProcess: (pid) => queryProcess(pid),
        sendCtrlC: (pid, created) => sendCtrlC(pythonOf(own), HELPERS, pid, pythonEnv(), created),
        killTree: (pid) => killProcessTree(pid),
        pollMs: 50
      })
    // Real ComfyUI servers may run on this PC (8188 and up): a test only asks the ports it uses itself.
    const probe = async (url: string, timeoutMs: number): ReturnType<typeof probeServer> => (Number(new URL(url).port) < own.portStart ? null : probeServer(url, gpus, { timeoutMs }))
    first = server(() => own)
    second = new SecondServer({
      first,
      make: (settings, input) => (secondOwn = server(settings, input)),
      listGpus: async () => gpus,
      computeCaps: async () => ({}),
      probe: (url, _gpus, timeoutMs) => probe(url, timeoutMs),
      retryMs: 100
    })
    grids = new GridService({
      client: (url) => new ComfyClient(url),
      getConnection: async () => {
        const url = first.state().status === 'running' ? first.state().url : null
        const version = url ? (await new ComfyClient(url).systemStats()).version : null
        return { url, reachable: url !== null, own: true, sharedQueueAccepted: true, version }
      },
      appVersion: '9.9.9',
      gridsDir: join(root, 'grids'),
      pickFile: async () => null,
      pickSavePath: async () => null,
      trashItem: async () => undefined,
      openPath: async () => undefined,
      pollMs: 200,
      second
    })
    const report = await runPreflight({ settings: own, listGpus: async () => gpus, probe: (url) => probe(url, 500), ownRunning: false, ownPort: null })
    const st = await first.start(report.port as number)
    if (st.status !== 'running') throw new Error(`The first server did not start: ${st.error}`)
  }, 60_000)

  afterEach(async () => {
    for (const n of ['0', '1']) await rm(join(comfy, `hold-${n}`), { force: true })
  })

  afterAll(async () => {
    grids?.close()
    await Promise.all([first?.dispose(), second?.dispose()])
    for (const h of hosted) if (!h.hasExited()) h.closeStdin()
    await until(() => !pids.some(alive), 'every server to be gone')
    await rm(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
  }, 60_000)

  const req = (references: boolean): GridRequest => ({
    recipe,
    axis: { kind: 'ratio', loraIndex: null, values: [0.2, 0.8] },
    prompts: ['one', 'two', 'three'],
    seed: 5,
    templatePath: join(root, 'workflow.json'),
    twoGpus: { first: CARD1, second: CARD2, confirmed: [], references }
  })
  const hold = async (): Promise<void> => {
    for (const n of ['0', '1']) await writeFile(join(comfy, `hold-${n}`), '')
  }
  const job = async (id: string): Promise<GridJob> => (await grids.list()).find((j) => j.id === id) as GridJob
  const ended = async (id: string): Promise<GridJob> => {
    await until(async () => (await job(id)).status !== 'running', 'the sweep to end')
    return job(id)
  }
  const idle = (): Promise<void> => until(() => !grids.isBusy(), 'the second server to be gone')
  /** Both servers have a prompt that does not end. */
  const bothRender = (): Promise<void> =>
    until(async () => {
      const queues = await Promise.all([first, secondOwn].map((s) => new ComfyClient(s.state().url as string).queue()))
      return queues.every((q) => q.running.length === 1)
    }, 'both servers to render')
  const recordOf = (dir: string): { pid: number; port: number; baseDir: string } => JSON.parse(readFileSync(join(dir, 'server.json'), 'utf8'))

  it('render one sweep, each its own pages; the second server is gone afterwards', { timeout: 90_000 }, async () => {
    await hold()
    const { id } = await grids.start(req(true))
    await until(() => existsSync(join(base, 'server.json')) && existsSync(join(`${base}-2`, 'server.json')), 'both server.json files')
    const [one, two] = [recordOf(base), recordOf(`${base}-2`)]
    expect(one.pid).not.toBe(two.pid)
    expect(one.port).not.toBe(two.port)
    expect([one.baseDir, two.baseDir]).toEqual([base, `${base}-2`])
    expect(two.pid).toBe(secondOwn.state().pid)
    await bothRender()
    await afterHold()

    const done = await ended(id)
    expect(done.error).toBeNull()
    expect(done.status).toBe('done')
    expect(done.referencesError).toBeNull()
    const dir = join(root, 'grids', id)
    for (const c of done.cells) {
      const { page } = gridRowParts(done.request, c.row)
      expect(readFileSync(join(dir, c.file as string), 'utf8')).toBe(`card${page < 2 ? 0 : 1}:${[0.2, 0.8][c.col]}|${['one', 'two', 'three'][page]}|5`)
    }
    expect((await readdir(dir)).filter((n) => n.startsWith('ref-')).map((n) => readFileSync(join(dir, n), 'utf8'))).toEqual(['card0:A|one|5', 'card0:A|two|5', 'card1:A|three|5'])

    await idle()
    expect(alive(two.pid)).toBe(false)
    expect(existsSync(join(`${base}-2`, 'server.json'))).toBe(false)
    expect(first.state().status).toBe('running')
    expect(alive(one.pid)).toBe(true)
  })

  it('are both told of a cancel, and only the second one is stopped', { timeout: 90_000 }, async () => {
    await hold()
    const { id } = await grids.start(req(false))
    await bothRender()
    const pid = secondOwn.state().pid as number
    const cancelled = await grids.cancel(id)
    expect(cancelled.status).toBe('cancelled')
    await until(async () => (await new ComfyClient(first.state().url as string).queue()).running.length === 0, 'the first server to drop its prompt')
    await idle()
    expect(alive(pid)).toBe(false)
    expect(first.state().status).toBe('running')
  })

  it('and when the second one dies, the first finishes its pages', { timeout: 90_000 }, async () => {
    await hold()
    const { id } = await grids.start(req(false))
    await bothRender()
    await killProcessTree(secondOwn.state().pid as number)
    await until(async () => (await job(id)).lanes?.[1].status === 'error', 'the loss to be seen')
    await afterHold()
    const done = await ended(id)
    expect(done.status).toBe('done')
    expect(done.lanes?.map((l) => l.status)).toEqual(['done', 'error'])
    for (const c of done.cells) expect(c.status).toBe(gridRowParts(done.request, c.row).page < 2 ? 'done' : 'error')
    await idle()
  })

  /** Lets both servers finish. */
  async function afterHold(): Promise<void> {
    for (const n of ['0', '1']) await rm(join(comfy, `hold-${n}`), { force: true })
  }
})
