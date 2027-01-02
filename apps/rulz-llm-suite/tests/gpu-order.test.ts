// The app's own GPU numbering: GPU0 stays the same physical card whatever order nvidia-smi lists the cards in. Pure
// functions, the remembered list on disk, then HardwareMonitor and InstanceManager with a fake nvidia-smi and fake servers.
import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmdirSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { BenchmarkRun } from '@shared/benchmark'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { GgufInfo, LoadConfig, ModelEntry } from '@shared/types'
import type { CloudGateway } from '../src/main/cloud/contract'
import type { EngineService } from '../src/main/engine/engine'
import { cleanRemembered, orderGpus, seedFromRuns, type GpuRow, type RememberedGpu } from '../src/main/engine/gpuOrder'
import { GpuOrderStore } from '../src/main/engine/gpuOrderStore'
import { HardwareMonitor, parseNvidiaSmi } from '../src/main/engine/hardware'
import { InstanceManager, type InstanceManagerDeps } from '../src/main/engine/instances'
import { engineEnv, setCudaOrder } from '../src/main/engine/process'
import { planFill, type FreeMemory } from '../src/main/models/estimate'
import { ServerEmbedder } from '../src/main/rag/embedder'

type SmiCallback = (err: Error | null, stdout: string) => void
const smi = vi.hoisted(() => ({ answer: (() => undefined) as (cb: (err: Error | null, stdout: string) => void) => void, runs: 0, query: '' }))
vi.mock('node:child_process', async (importOriginal) => {
  const real = await importOriginal<typeof import('node:child_process')>()
  const execFile = (...args: unknown[]) => {
    if (args[0] !== 'nvidia-smi') return (real.execFile as (...a: unknown[]) => unknown)(...args)
    smi.runs++
    smi.query = String((args[1] as string[])[0])
    smi.answer(args[args.length - 1] as SmiCallback)
    return undefined
  }
  return { ...real, execFile }
})

interface Card {
  uuid: string
  name: string
  used: number
  total: number
}
const card = (n: number, name: string, used: number, total = 16384): Card => ({ uuid: `GPU-${String(n).repeat(8)}-0000-4000-8000-000000000000`, name, used, total })
const A = card(1, 'NVIDIA GeForce RTX 5060 Ti', 1000, 16311)
const B = card(2, 'NVIDIA GeForce RTX 4060 Ti', 9000, 16380)
const C = card(3, 'NVIDIA GeForce RTX 3090', 500, 24576)

/** nvidia-smi's answer when it lists the cards in this order. */
const csv = (...cards: Card[]): string => cards.map((c, i) => `${i}, ${c.name}, ${c.used}, ${c.total}, 0, ${c.uuid}\n`).join('')
const rows = (...cards: Card[]): GpuRow[] => parseNvidiaSmi(csv(...cards))
const list = (...cards: Card[]): RememberedGpu[] => cards.map(({ uuid, name }) => ({ uuid, name }))
const ids = (...cards: Card[]): string => cards.map((c) => c.uuid).join(',')
const numbered = (gpus: { index: number; name: string }[]): [number, string][] => gpus.map((g) => [g.index, g.name])
const answers = (text: string): void => {
  smi.answer = (cb) => setTimeout(() => cb(null, text), 1)
}
const fails = (code: string): void => {
  smi.answer = (cb) => setTimeout(() => cb(Object.assign(new Error(code), { code }), ''), 1)
}
/** A benchmark run whose results recorded these cards, in index order. */
const run = (...results: Card[][]): BenchmarkRun =>
  ({ results: results.map((cards) => ({ combo: {}, status: 'ok', perGpu: cards.map((c, index) => ({ index, name: c.name, peakMiB: 1 })) })) }) as unknown as BenchmarkRun

const tempDir = (): string => mkdtempSync(join(tmpdir(), 'rulz-gpus-'))
const newStore = (path: string, runs: BenchmarkRun[] | (() => Promise<BenchmarkRun[]>) = [], env: NodeJS.ProcessEnv = {}): GpuOrderStore =>
  new GpuOrderStore({ path, benchRuns: typeof runs === 'function' ? runs : async () => runs, env })
const onDisk = (path: string): unknown => JSON.parse(readFileSync(path, 'utf8'))
const saved = (path: string, cards: Card[]): Promise<void> => vi.waitFor(() => expect(onDisk(path)).toEqual(list(...cards)))
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))

const realEnv = process.env.CUDA_VISIBLE_DEVICES
beforeEach(() => {
  delete process.env.CUDA_VISIBLE_DEVICES
  smi.runs = 0
})
afterEach(() => {
  setCudaOrder(null)
  vi.restoreAllMocks()
  if (realEnv !== undefined) process.env.CUDA_VISIBLE_DEVICES = realEnv
})

describe('orderGpus', () => {
  it('gives swapped cards their old numbers, and llama.cpp the same order', () => {
    const r = orderGpus(rows(B, A), list(A, B), {})
    expect(r.gpus).toEqual([
      { index: 0, name: A.name, memUsedMiB: 1000, memTotalMiB: 16311, utilPct: 0 },
      { index: 1, name: B.name, memUsedMiB: 9000, memTotalMiB: 16380, utilPct: 0 }
    ])
    expect(r.visibleDevices).toBe(ids(A, B))
  })

  it('names the cards to llama.cpp also when the order is the same, and changes no list', () => {
    const remembered = list(A, B)
    const r = orderGpus(rows(A, B), remembered, {})
    expect(numbered(r.gpus)).toEqual([[0, A.name], [1, B.name]])
    expect(r.visibleDevices).toBe(ids(A, B))
    expect(r.remembered).toBe(remembered)
  })

  it('numbers a new card after the known ones, also when nvidia-smi lists it first', () => {
    const r = orderGpus(rows(C, A, B), list(A, B), {})
    expect(numbered(r.gpus)).toEqual([[0, A.name], [1, B.name], [2, C.name]])
    expect(r.remembered).toEqual(list(A, B, C))
    expect(r.visibleDevices).toBe(ids(A, B, C))
  })

  it('closes the gap of a removed card and gives it its number back when it returns', () => {
    const gone = orderGpus(rows(C, B), list(A, B, C), {})
    expect(numbered(gone.gpus)).toEqual([[0, B.name], [1, C.name]])
    expect(gone.visibleDevices).toBe(ids(B, C))
    expect(gone.remembered).toEqual(list(A, B, C))
    expect(numbered(orderGpus(rows(C, B, A), gone.remembered, {}).gpus)).toEqual([[0, A.name], [1, B.name], [2, C.name]])
  })

  it('tells two cards with the same name apart', () => {
    const twin = card(4, A.name, 7000)
    const r = orderGpus(rows(twin, A), list(A, twin), {})
    expect(r.gpus.map((g) => g.memUsedMiB)).toEqual([1000, 7000])
    expect(r.visibleDevices).toBe(ids(A, twin))
  })

  it('leaves the rows and the list alone when the cards cannot be told apart, or there is only one', () => {
    const remembered = list(A, B)
    const bad: GpuRow[][] = [
      rows({ ...B, uuid: '' }, A),
      rows({ ...B, uuid: '[N/A]' }, A),
      rows({ ...B, uuid: 'GPU-1,2' }, A),
      rows({ ...B, uuid: A.uuid }, A),
      rows(B),
      []
    ]
    for (const r of bad) {
      const out = orderGpus(r, remembered, {})
      expect(numbered(out.gpus)).toEqual(numbered(r))
      expect(out.visibleDevices).toBeNull()
      expect(out.remembered).toBe(remembered)
    }
  })

  it("leaves everything to the user's own CUDA_VISIBLE_DEVICES, in any casing and even empty", () => {
    const remembered = list(A, B)
    for (const env of [{ CUDA_VISIBLE_DEVICES: '1' }, { cuda_visible_devices: '0,1' }, { Cuda_Visible_Devices: '' }]) {
      const r = orderGpus(rows(B, A, C), remembered, env)
      expect(numbered(r.gpus)).toEqual([[0, B.name], [1, A.name], [2, C.name]])
      expect(r.visibleDevices).toBeNull()
      expect(r.remembered).toBe(remembered)
    }
  })
})

describe('seedFromRuns', () => {
  it('takes the numbering of the newest run', () => {
    expect(seedFromRuns(rows(B, A), [run([A, B]), run([B, A])])).toEqual(list(A, B))
  })

  it('passes over newer runs that do not match the cards', () => {
    const other = [
      run([C, B]), // another card
      run([A]), // only one card
      run([A, B, C]), // a card too many
      run([A, A]), // one name twice
      run([B, A], [A, B]), // the cards changed places during the run
      run([]), // nothing recorded
      { results: [{ combo: {}, status: 'ok', perGpu: [{ index: 1, name: B.name, peakMiB: 1 }, { index: 2, name: A.name, peakMiB: 1 }] }] } as unknown as BenchmarkRun // not from 0
    ]
    expect(seedFromRuns(rows(B, A), [...other, run([A, B])])).toEqual(list(A, B))
    expect(seedFromRuns(rows(B, A), other)).toBeNull()
  })

  it('decides nothing when two cards have the same name', () => {
    expect(seedFromRuns(rows(card(4, A.name, 0), A), [run([A, A])])).toBeNull()
  })
})

describe('cleanRemembered', () => {
  it('keeps valid entries only', () => {
    expect(cleanRemembered([null, 1, { uuid: 'x' }, ...list(B), { uuid: A.uuid }, ...list(B)])).toEqual([...list(B), { uuid: A.uuid, name: '' }])
    for (const bad of [null, {}, 'x', [], [{ name: 'a' }]]) expect(cleanRemembered(bad)).toBeNull()
  })
})

describe('GpuOrderStore', () => {
  it('seeds the first run from the benchmarks, saves it, and follows the file from then on', async () => {
    const path = join(tempDir(), 'gpu-order.json')
    expect((await newStore(path, [run([A, B])]).number(rows(B, A)))!.visibleDevices).toBe(ids(A, B))
    await saved(path, [A, B])
    // A newer benchmark with another numbering no longer matters.
    const asked = vi.fn(async () => [run([B, A])])
    expect((await newStore(path, asked).number(rows(B, A)))!.visibleDevices).toBe(ids(A, B))
    expect(asked).not.toHaveBeenCalled()
  })

  it("seeds in nvidia-smi's order without a fitting benchmark", async () => {
    const path = join(tempDir(), 'gpu-order.json')
    expect((await newStore(path).number(rows(B, A)))!.visibleDevices).toBe(ids(B, A))
    await saved(path, [B, A])
  })

  it('writes only when the list changed', async () => {
    const path = join(tempDir(), 'gpu-order.json')
    writeFileSync(path, JSON.stringify(list(A, B)))
    const before = statSync(path).mtimeMs
    const store = newStore(path)
    for (const r of [rows(A, B), rows(B, A), rows(B), rows(B, A)]) await store.number(r)
    await sleep(60)
    expect(statSync(path).mtimeMs).toBe(before)
    expect(readFileSync(path, 'utf8')).toBe(JSON.stringify(list(A, B)))
    await store.number(rows(C, B, A))
    await saved(path, [A, B, C])
  })

  it('keeps a file that does not parse aside and seeds again', async () => {
    const dir = tempDir()
    const path = join(dir, 'gpu-order.json')
    writeFileSync(path, '[{"uuid": "GPU-')
    vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    expect((await newStore(path, [run([A, B])]).number(rows(B, A)))!.visibleDevices).toBe(ids(A, B))
    await saved(path, [A, B])
    expect(readdirSync(dir).some((f) => f.startsWith('gpu-order.json.corrupt-'))).toBe(true)
  })

  it('numbers nothing and writes nothing while the file cannot be read, and follows it once it can', async () => {
    const dir = tempDir()
    const path = join(dir, 'gpu-order.json')
    // A folder in its place: reading it fails, whatever the user's rights.
    mkdirSync(path)
    const errors = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const store = newStore(path, [run([A, B])])
    expect(await store.number(rows(B, A)))!.toBeNull()
    await sleep(60)
    expect(readdirSync(dir)).toEqual(['gpu-order.json'])
    expect(statSync(path).isDirectory()).toBe(true)
    // The read only: no write was tried.
    expect(errors).toHaveBeenCalledTimes(1)
    rmdirSync(path)
    writeFileSync(path, JSON.stringify(list(B, A)))
    // The file, not the benchmark (A, B).
    expect((await store.number(rows(A, B)))?.visibleDevices).toBe(ids(B, A))
  })

  it("uses nvidia-smi's order without saving it when the benchmarks cannot be read, so a later start can still seed", async () => {
    const path = join(tempDir(), 'gpu-order.json')
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const store = newStore(path, async () => {
      throw new Error('locked')
    })
    expect((await store.number(rows(B, A)))!.visibleDevices).toBe(ids(B, A))
    // Kept for this run, though.
    expect((await store.number(rows(A, B)))!.visibleDevices).toBe(ids(B, A))
    await sleep(60)
    expect(existsSync(path)).toBe(false)
    expect((await newStore(path, [run([A, B])]).number(rows(B, A)))!.visibleDevices).toBe(ids(A, B))
  })

  it('keeps the order in memory when it cannot be saved', async () => {
    const blocked = join(tempDir(), 'file')
    writeFileSync(blocked, '')
    const errors = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    // Its folder is a file, so the order reads as missing and the write fails.
    const store = newStore(join(blocked, 'gpu-order.json'))
    await store.number(rows(A, B))
    await vi.waitFor(() => expect(errors).toHaveBeenCalledWith('Could not save the GPU order; it is tried again:', expect.anything()))
    expect((await store.number(rows(B, A)))!.visibleDevices).toBe(ids(A, B))
  })
})

describe('GpuOrderStore after a failed save', () => {
  it('saves at a later reading', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const dir = join(tempDir(), 'data')
    // A file where the folder should be: the write fails.
    writeFileSync(dir, '')
    const path = join(dir, 'gpu-order.json')
    const store = new GpuOrderStore({ path, benchRuns: async () => [run([A, B])], env: {} })
    await store.number(rows(B, A))
    await vi.waitFor(() => expect(console.error).toHaveBeenCalled())
    rmSync(dir)
    mkdirSync(dir)
    await store.number(rows(B, A))
    await saved(path, [A, B])
  })
})

describe('HardwareMonitor with the GPU order', () => {
  const remembered = (...cards: Card[]): GpuOrderStore => {
    const path = join(tempDir(), 'gpu-order.json')
    writeFileSync(path, JSON.stringify(list(...cards)))
    return newStore(path)
  }

  it('numbers the snapshot and the environment from the same reading, and tells nobody the uuid', async () => {
    answers(csv(B, A))
    // What llama.cpp would get at the moment the window hears of the numbers.
    const told: (string | undefined)[] = []
    const hw = new HardwareMonitor(() => told.push(engineEnv().CUDA_VISIBLE_DEVICES), undefined, remembered(A, B))
    expect(numbered((await hw.refresh()).gpus)).toEqual([[0, A.name], [1, B.name]])
    expect(told).toEqual([ids(A, B)])
    expect(JSON.stringify(hw.snapshot())).not.toContain('GPU-')
    expect(smi.query).toMatch(/,uuid$/)
    // Back in the app's order: llama.cpp is still told, and does not have to agree with nvidia-smi.
    answers(csv(A, B))
    await hw.refresh()
    expect(numbered(hw.snapshot().gpus)).toEqual([[0, A.name], [1, B.name]])
    expect(engineEnv().CUDA_VISIBLE_DEVICES).toBe(ids(A, B))
  })

  it('keeps the last numbering and environment when nvidia-smi fails later on', async () => {
    answers(csv(B, A))
    const hw = new HardwareMonitor(() => undefined, undefined, remembered(A, B))
    await hw.refresh()
    for (const code of ['ETIMEDOUT', 'ENOENT']) {
      fails(code)
      expect(await hw.readFresh()).toBe(false)
      expect(numbered(hw.snapshot().gpus)).toEqual([[0, A.name], [1, B.name]])
      expect(engineEnv().CUDA_VISIBLE_DEVICES).toBe(ids(A, B))
    }
    // With nvidia-smi gone, later snapshots show no GPUs (as before this numbering); the saved choices still reach their cards.
    expect(await hw.readFresh()).toBe(false)
    expect(hw.snapshot().gpus).toEqual([])
    expect(engineEnv().CUDA_VISIBLE_DEVICES).toBe(ids(A, B))
  })

  it('an empty answer after a good reading changes nothing', async () => {
    answers(csv(B, A))
    const hw = new HardwareMonitor(() => undefined, undefined, remembered(A, B))
    await hw.refresh()
    answers('')
    expect(await hw.readFresh()).toBe(false)
    expect(numbered(hw.snapshot().gpus)).toEqual([[0, A.name], [1, B.name]])
    expect(engineEnv().CUDA_VISIBLE_DEVICES).toBe(ids(A, B))
  })

  it('one reading without a uuid changes nothing: the previous numbers and environment stay', async () => {
    answers(csv(B, A))
    const hw = new HardwareMonitor(() => undefined, undefined, remembered(A, B))
    await hw.refresh()
    answers(csv({ ...B, uuid: '' }, A))
    expect(await hw.readFresh()).toBe(false)
    expect(numbered(hw.snapshot().gpus)).toEqual([[0, A.name], [1, B.name]])
    expect(engineEnv().CUDA_VISIBLE_DEVICES).toBe(ids(A, B))
  })

  it("a first reading without a uuid keeps nvidia-smi's numbers for the whole run", async () => {
    answers(csv({ ...B, uuid: '' }, A))
    const hw = new HardwareMonitor(() => undefined, undefined, remembered(A, B))
    await hw.firstReading()
    answers(csv(B, A))
    expect(await hw.readFresh()).toBe(true)
    expect(numbered(hw.snapshot().gpus)).toEqual([[0, B.name], [1, A.name]])
    expect(engineEnv()).not.toHaveProperty('CUDA_VISIBLE_DEVICES')
  })

  it('without an order it numbers as nvidia-smi does and leaves the environment alone', async () => {
    answers(csv(B, A))
    const hw = new HardwareMonitor(() => undefined)
    await hw.refresh()
    expect(numbered(hw.snapshot().gpus)).toEqual([[0, B.name], [1, A.name]])
    expect(JSON.stringify(hw.snapshot())).not.toContain('GPU-')
    expect(engineEnv()).not.toHaveProperty('CUDA_VISIBLE_DEVICES')
  })

  it('firstReading joins a run under way, and runs nothing once there was one', async () => {
    answers(csv(A, B))
    const hw = new HardwareMonitor(() => undefined)
    const running = hw.refresh()
    await Promise.all([hw.firstReading(), hw.firstReading()])
    expect(hw.snapshot().gpus).toHaveLength(2)
    await running
    await hw.firstReading()
    expect(smi.runs).toBe(1)
  })

  it('firstReading tries again after a failed reading, so a load still gets the saved order', async () => {
    smi.answer = (cb) => setTimeout(() => (smi.runs === 1 ? cb(Object.assign(new Error('slow'), { code: 'ETIMEDOUT' }), '') : cb(null, csv(B, A))), 1)
    const hw = new HardwareMonitor(() => undefined, undefined, remembered(A, B))
    await hw.firstReading()
    expect(smi.runs).toBe(2)
    expect(numbered(hw.snapshot().gpus)).toEqual([[0, A.name], [1, B.name]])
    expect(engineEnv().CUDA_VISIBLE_DEVICES).toBe(ids(A, B))
  })

  it('once the first reading was given up on, the numbers do not change under a running server', async () => {
    vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    fails('ETIMEDOUT')
    const hw = new HardwareMonitor(() => undefined, undefined, remembered(A, B))
    await hw.firstReading()
    expect(smi.runs).toBe(3)
    expect(engineEnv()).not.toHaveProperty('CUDA_VISIBLE_DEVICES')
    answers(csv(B, A))
    await hw.refresh()
    // nvidia-smi's order for both, as the server that started meanwhile has it.
    expect(numbered(hw.snapshot().gpus)).toEqual([[0, B.name], [1, A.name]])
    expect(engineEnv()).not.toHaveProperty('CUDA_VISIBLE_DEVICES')
  })

  it('firstReading gives up on an nvidia-smi that never ends, once', async () => {
    smi.answer = () => undefined
    const hw = new HardwareMonitor(() => undefined)
    await hw.firstReading(20)
    await hw.firstReading()
    expect(smi.runs).toBe(1)
  })
})

describe('CPU-only runs', () => {
  it('the embedding server still gets no GPU at all when it is set to run on the CPU', async () => {
    setCudaOrder(ids(A, B))
    const seen: (string | undefined)[] = []
    for (const gpuLayers of [0, 99]) {
      const embedder = new ServerEmbedder({
        resolveExe: async () => 'llama-server.exe',
        model: () => ({ path: 'C:\\LLM\\embed.gguf', gpuLayers }),
        spawnProcess: (_exe, _args, env) => {
          seen.push(env.CUDA_VISIBLE_DEVICES)
          const proc = Object.assign(new EventEmitter(), { stdout: new EventEmitter(), stderr: new EventEmitter() })
          setTimeout(() => proc.emit('exit', 1), 1)
          return proc as unknown as ChildProcess
        },
        fetch: async () => new Response('{}', { status: 503 })
      })
      await embedder.embed(['x']).catch(() => undefined)
      embedder.dispose(true)
    }
    // -1, not an empty value: Windows drops an empty variable, and the server would see every card.
    expect(seen).toEqual(['-1', ids(A, B)])
  })
})

// ---------- loads ----------

const GiB = 1024 ** 3
const MiB = 1024 ** 2
const LAYERS = 40
const info: GgufInfo = {
  architecture: 'llama',
  blockCount: LAYERS,
  contextLength: 32768,
  headCountKv: 8,
  keyLength: 128,
  valueLength: 128,
  hasChatTemplate: true,
  tensorSizes: { 'blk.#.attn_q.weight': Array.from({ length: LAYERS }, () => 0.45 * GiB), 'token_embd.weight': 0.4 * GiB, 'output_norm.weight': 1e5, 'output.weight': 0.3 * GiB }
}
const model = (id: string): ModelEntry =>
  ({ id, name: id, folder: '', path: `C:\\LLM\\${id}.gguf`, files: [`C:\\LLM\\${id}.gguf`], sizeBytes: 18.7 * GiB, info, modifiedAt: 0, ...(id.startsWith('cloud') ? { cloud: true } : {}) }) as ModelEntry

let live: InstanceManager[] = []
const realFetch = globalThis.fetch
vi.stubGlobal('fetch', async (url: string | URL, init?: RequestInit) => {
  const u = new URL(String(url))
  if (u.pathname === '/health') return new Response('{}', { status: 200 })
  if (u.pathname === '/props') return new Response('{"default_generation_settings":{"n_ctx":8192}}', { status: 200 })
  return realFetch(url, init)
})
afterEach(async () => {
  for (const m of live) await m.unloadAll().catch(() => undefined)
  live = []
})

interface Start {
  args: string[]
  /** CUDA_VISIBLE_DEVICES llama-server would have got. */
  visible: string | undefined
}

function manager(hw: HardwareMonitor, over: Partial<InstanceManagerDeps> = {}): { mgr: InstanceManager; starts: Start[] } {
  const starts: Start[] = []
  const free = (): NonNullable<FreeMemory['gpus']> =>
    hw.snapshot().gpus.map((g) => ({ index: g.index, name: g.name, freeBytes: (g.memTotalMiB - g.memUsedMiB) * MiB, totalBytes: g.memTotalMiB * MiB }))
  const mgr = new InstanceManager({
    engine: { resolveExe: async () => 'C:\\llama\\llama-server.exe' } as unknown as EngineService,
    getModel: model,
    draftFor: () => undefined,
    getDefaults: () => DEFAULT_LOAD_CONFIG,
    unloadPreviousOnLoad: () => false,
    estimate: () => null,
    gpus: free,
    gpuReading: free,
    fillPlan: (m, cfg) => planFill(m, cfg, { vramBytes: free().reduce((s, g) => s + g.freeBytes, 0), ramBytes: 64 * GiB, gpus: free() }),
    refreshHardware: () => hw.readFresh(),
    gpusReady: () => hw.firstReading(),
    vramSettleMs: 1,
    pidFile: join(tempDir(), 'pids.json'),
    onChange: () => undefined,
    onError: () => undefined,
    spawnServer: (_exe, args) => {
      starts.push({ args: args.filter((_, i) => args[i - 1] !== '--port'), visible: engineEnv().CUDA_VISIBLE_DEVICES })
      return Object.assign(new EventEmitter(), { stdout: new EventEmitter(), stderr: new EventEmitter() }) as unknown as ChildProcess
    },
    killProcess: (proc) => void setTimeout(() => proc.emit('exit', 0), 1),
    ...over
  })
  live.push(mgr)
  return { mgr, starts }
}

describe('loads', () => {
  const configs: Record<string, Partial<LoadConfig>> = {
    single: { splitMode: 'single', mainGpu: 1 },
    fill: { splitMode: 'fill', mainGpu: 1, contextLength: 8192 },
    custom: { splitMode: 'custom', tensorSplit: '3,1' }
  }
  for (const [mode, over] of Object.entries(configs)) {
    it(`a saved "${mode}" choice goes to the same cards after nvidia-smi swapped them`, async () => {
      const path = join(tempDir(), 'gpu-order.json')
      const start = async (): Promise<Start> => {
        const { mgr, starts } = manager(new HardwareMonitor(() => undefined, undefined, newStore(path)))
        await mgr.load('a', { ...DEFAULT_LOAD_CONFIG, ...over })
        return starts[0]
      }
      answers(csv(A, B))
      const before = await start()
      expect(before.visible).toBe(ids(A, B))
      await saved(path, [A, B])
      answers(csv(B, A))
      const after = await start()
      expect(after.args).toEqual(before.args)
      expect(after.visible).toBe(ids(A, B))
      expect(before.args).toContain(mode === 'single' ? '--main-gpu' : '--tensor-split')
    })
  }

  it('the fill plan really depends on which card has which number', async () => {
    const start = async (...cards: Card[]): Promise<string[]> => {
      answers(csv(...cards))
      const { mgr, starts } = manager(new HardwareMonitor(() => undefined))
      await mgr.load('a', { ...DEFAULT_LOAD_CONFIG, ...configs.fill })
      return starts[0].args
    }
    // Without the app's order the same choice gives another split, so the test above shows something.
    expect(await start(B, A)).not.toEqual(await start(A, B))
  })

  it('a load that starts before the first reading waits for it; an OpenRouter model does not', async () => {
    let answer!: SmiCallback
    smi.answer = (cb) => {
      answer = cb
    }
    const path = join(tempDir(), 'gpu-order.json')
    writeFileSync(path, JSON.stringify(list(A, B)))
    const hw = new HardwareMonitor(() => undefined, undefined, newStore(path))
    const cloud = { check: () => undefined, props: () => ({ contextLength: 4096, hasVision: false, free: true }), fetch: async () => new Response('{}') } as unknown as CloudGateway
    const defaults = vi.fn(() => ({ ...DEFAULT_LOAD_CONFIG, splitMode: 'single' as const, mainGpu: 0 }))
    const { mgr, starts } = manager(hw, { cloud, getDefaults: defaults })
    const load = mgr.load('a', null)
    await mgr.load('cloud/x', null)
    await sleep(50)
    expect(starts).toEqual([])
    expect(defaults).not.toHaveBeenCalled()
    answer(null, csv(B, A))
    await load
    expect(starts.map((s) => s.visible)).toEqual([ids(A, B)])
    // The reading is there now: another load runs no nvidia-smi of its own.
    await mgr.load('b', null)
    expect(smi.runs).toBe(1)
  })

  it('quitting while a load waits for the first reading starts nothing', async () => {
    let answer!: SmiCallback
    smi.answer = (cb) => {
      answer = cb
    }
    const { mgr, starts } = manager(new HardwareMonitor(() => undefined))
    const load = mgr.load('a', null)
    const refused = expect(load).rejects.toThrow('The app is closing.')
    await sleep(10)
    mgr.killAllSync()
    answer(null, csv(A, B))
    await refused
    expect(starts).toEqual([])
  })

  it('nvidia-smi missing or failing neither hangs nor fails a load', async () => {
    for (const code of ['ENOENT', 'ETIMEDOUT']) {
      fails(code)
      const { mgr, starts } = manager(new HardwareMonitor(() => undefined, undefined, newStore(join(tempDir(), 'gpu-order.json'))))
      expect((await mgr.load('a', { ...DEFAULT_LOAD_CONFIG, ...configs.single })).status).toBe('ready')
      expect(starts).toHaveLength(1)
      expect(starts[0].visible).toBeUndefined()
    }
    // Nor does a wait that rejects, which it never should.
    const { mgr, starts } = manager(new HardwareMonitor(() => undefined), { gpusReady: () => Promise.reject(new Error('no')) })
    await mgr.load('a', null)
    expect(starts).toHaveLength(1)
  })
})
