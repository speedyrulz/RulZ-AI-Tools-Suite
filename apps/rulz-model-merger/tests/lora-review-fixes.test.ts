// Review fixes of the one-LoRA shrink and rank table: component balancing, the stacked-rank limit, Re-run of a one-LoRA
// shrink, stopping a table before a merge starts, cancelling at once, request ids, and weights in the check.
import { resolve } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import { layerEnergyAtRanks, shrinkLayer, svdSmall } from '../src/main/loras/linalg'
import { checkLoraMerge, computeRankTable, describeMergeInput } from '../src/main/loras/merge'
import { LoraMergeService, type WorkerHandle } from '../src/main/loras/service'
import type { LoraWorkerMessage, RankTableWorkerMessage } from '../src/main/loras/workerTypes'
import type { SafetensorsHeader } from '../src/main/models/safetensors'
import type { WslRunner } from '../src/main/server/wsl'
import { buildInspectRequest } from '../src/renderer/src/lib/loraMerge'
import { MAX_SHRINK_STACKED_RANK, type LoraRankTable } from '../src/shared/loraMerge'
import { DEFAULT_SETTINGS } from '../src/shared/types'

vi.setConfig({ testTimeout: 30000 })
const toast = vi.hoisted(() => ({ error: vi.fn(), info: vi.fn(), success: vi.fn() }))
vi.mock('sonner', () => ({ toast }))

function rng(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

const tick = (): Promise<void> => new Promise((r) => setTimeout(r, 0))
async function settle(): Promise<void> {
  for (let i = 0; i < 10; i++) await tick()
}

// ---- 1. balancing per rank component ----

describe('components of very different scale', () => {
  // rank 16: up = diag columns [2048 x8, 1/2048 x8], down = the reciprocals, so up @ down is the identity
  const n = 16
  const up = new Float64Array(n * n)
  const down = new Float64Array(n * n)
  for (let i = 0; i < n; i++) {
    const s = i < 8 ? 2048 : 1 / 2048
    up[i * n + i] = s
    down[i * n + i] = 1 / s
  }

  it('keeps half of the energy at rank 8, not all of it', () => {
    expect(layerEnergyAtRanks(up, down, n, n, n, [8, 16])).toEqual([expect.closeTo(0.5, 9), 1])
    const s = shrinkLayer(up, down, n, n, n, 8)
    expect(s.energyKept).toBeCloseTo(0.5, 9)
    expect(s.k).toBe(8)
  })

  it('returns a product as close to the identity as any rank-8 matrix can be', () => {
    const s = shrinkLayer(up, down, n, n, n, 8)
    const prod = new Float64Array(n * n)
    for (let i = 0; i < n; i++) for (let k = 0; k < s.k; k++) for (let j = 0; j < n; j++) prod[i * n + j] += s.up[i * s.k + k] * s.down[k * n + j]
    let err = 0
    let norm = 0
    for (let i = 0; i < n * n; i++) {
      const want = i % (n + 1) === 0 ? 1 : 0
      err += (prod[i] - want) ** 2
      norm += prod[i] ** 2
    }
    // best rank-8 approximation of the identity: error^2 = 8 (the dropped singular values), norm^2 = 8
    expect(err).toBeCloseTo(8, 6)
    expect(norm).toBeCloseTo(8, 6)
  })
})

// ---- 2. stacked rank limit ----

function shapeHeader(rank: number): SafetensorsHeader {
  return {
    tensors: {
      'lora_unet_x.lora_down.weight': { dtype: 'F32', shape: [rank, 4], offsets: [0, 0] },
      'lora_unet_x.lora_up.weight': { dtype: 'F32', shape: [4, rank], offsets: [0, 0] }
    },
    metadata: {},
    headerBytes: 1,
    fileBytes: 10,
    headerSha256: 'h'
  }
}

describe('stacked rank limit', () => {
  const heads = [shapeHeader(2048), shapeHeader(2048), shapeHeader(1)]
  const infos = heads.map((h, i) => describeMergeInput(`l${i}`, h, null))
  const run = (mode: 'shrink' | 'concat') => checkLoraMerge(infos, heads, { mode, rank: 64, dtype: 'source' })

  it('refuses a shrink that stacks above 4096 and leaves exact mode alone', () => {
    expect(MAX_SHRINK_STACKED_RANK).toBe(4096)
    expect(run('shrink').problems).toEqual([
      'These LoRAs add up to rank 4097 in one layer; the app can shrink at most rank 4096 at once. Merge fewer LoRAs, or shrink them one by one first.'
    ])
    expect(run('concat').problems).toEqual([])
    const ok = [shapeHeader(2048), shapeHeader(2048)]
    expect(checkLoraMerge(ok.map((h, i) => describeMergeInput(`k${i}`, h, null)), ok, { mode: 'shrink', rank: 64, dtype: 'source' }).problems).toEqual([])
  })

  it('refuses a rank table the same way', async () => {
    const inputs = heads.map((h, i) => ({ name: `l${i}`, header: h, data: Buffer.alloc(0), weight: 1 }))
    await expect(computeRankTable(inputs, 64)).rejects.toThrow(/add up to rank 4097/)
  })
})

// ---- 7. weights in the check ----

describe('weights in the inspect request', () => {
  it('sends the weights of the named rows', () => {
    const rows = [{ name: 'a', weight: 0.25 }, { name: '', weight: 1 }, { name: 'b', weight: -2 }]
    expect(buildInspectRequest(rows, { mode: 'shrink', rank: 8, dtype: 'source' }).weights).toEqual([0.25, -2])
  })
})

// ---- store harness ----

type Handler = (payload: unknown) => void
const handlers = new Map<string, Handler>()
const invoke = vi.fn()
const RENDERER = resolve(__dirname, '../src/renderer/src')
async function freshStores() {
  vi.resetModules()
  handlers.clear()
  invoke.mockReset()
  toast.error.mockReset()
  ;(globalThis as unknown as { window: unknown }).window = {
    rulz: {
      invoke,
      on: (ch: string, h: Handler) => {
        handlers.set(ch, h)
        return () => handlers.delete(ch)
      }
    },
    setTimeout: (fn: () => void, ms?: number) => globalThis.setTimeout(fn, ms),
    clearTimeout: (id: number) => globalThis.clearTimeout(id),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn()
  }
  const load = (p: string): Promise<Record<string, any>> => import(/* @vite-ignore */ resolve(RENDERER, p)) // eslint-disable-line @typescript-eslint/no-explicit-any
  const lora = await load('stores/loraMerge.ts')
  const hist = await load('stores/history.ts')
  return { useLoraMerge: lora.useLoraMerge, useHistory: hist.useHistory }
}
const okCheck = { inputs: [], problems: [], warnings: [], totalModules: 1, sharedModules: 0, outputRank: { min: 4, max: 4 }, estimatedBytes: 1 }

describe('stores', () => {
  it('3. Re-run of a one-LoRA shrink starts', async () => {
    const { useHistory, useLoraMerge } = await freshStores()
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'loraMerge:inspect') return okCheck
      if (ch === 'loraMerge:start') return { id: 'j2', recipe: {}, status: 'running', createdAt: 2, finishedAt: null, progress: null, error: null, output: null }
      if (ch === 'loraMerge:list') return ['a.safetensors']
      return []
    })
    const entry = {
      kind: 'loraMerge',
      job: {
        id: 'j1',
        recipe: { inputs: [{ name: 'a.safetensors', weight: 1 }], mode: 'shrink', rank: 32, dtype: 'source', outputName: 'a_r32' },
        status: 'done',
        createdAt: 1,
        finishedAt: 2,
        progress: null,
        error: null,
        output: null
      }
    }
    await useHistory.getState().rerun(entry)
    expect(toast.error).not.toHaveBeenCalled()
    expect(invoke).toHaveBeenCalledWith('loraMerge:start', expect.objectContaining({ mode: 'shrink', inputs: [{ name: 'a.safetensors', weight: 1 }] }))
    expect(useLoraMerge.getState().rows).toHaveLength(1)
  })

  it('6. progress of another request is ignored', async () => {
    const { useLoraMerge } = await freshStores()
    let resolveTable: (t: LoraRankTable) => void = () => undefined
    invoke.mockImplementation((ch: string) => {
      if (ch === 'loraMerge:rankTable') return new Promise((r) => (resolveTable = r))
      if (ch === 'loraMerge:jobs') return Promise.resolve([])
      return Promise.resolve(okCheck)
    })
    const s = useLoraMerge.getState()
    s.init()
    useLoraMerge.setState({ rows: [{ name: 'a.safetensors', weight: 1 }] })
    const p = useLoraMerge.getState().computeRankTable()
    await tick()
    const sent = invoke.mock.calls.find((c) => c[0] === 'loraMerge:rankTable')![1] as { id: string }
    expect(sent.id).toBeTruthy()
    handlers.get('loraMerge:tableProgress')!({ id: 'someone-else', done: 5, total: 9 })
    expect(useLoraMerge.getState().rankTable.progress).toBeNull()
    handlers.get('loraMerge:tableProgress')!({ id: sent.id, done: 2, total: 9 })
    expect(useLoraMerge.getState().rankTable.progress).toEqual({ id: sent.id, done: 2, total: 9 })
    resolveTable({ rows: [], layers: 0, maxRank: 1 })
    await p
    expect(useLoraMerge.getState().rankTable.status).toBe('done')
  })

  it('7. a weight change asks the check again with the new weights', async () => {
    const { useLoraMerge } = await freshStores()
    invoke.mockResolvedValue(okCheck)
    useLoraMerge.setState({ rows: [{ name: 'a.safetensors', weight: 1 }], mode: 'shrink' })
    useLoraMerge.getState().patchRows((rows: Array<{ name: string; weight: number }>) => [{ ...rows[0], weight: 0.5 }])
    await new Promise((r) => setTimeout(r, 600))
    const calls = invoke.mock.calls.filter((c) => c[0] === 'loraMerge:inspect')
    expect(calls).toHaveLength(1)
    expect(calls[0][1]).toMatchObject({ names: ['a.safetensors'], weights: [0.5], mode: 'shrink' })
  })
})

// ---- service: 4, 5 ----

const MODELS = '/home/jeff/ComfyUI/models'
const STAGING = '/home/jeff/.rulz/comfy/lora-merge'

function loraHeader(): SafetensorsHeader {
  return {
    tensors: {
      'lora_unet_x.lora_down.weight': { dtype: 'F32', shape: [8, 16], offsets: [0, 0] },
      'lora_unet_x.lora_up.weight': { dtype: 'F32', shape: [12, 8], offsets: [0, 0] }
    },
    metadata: {},
    headerBytes: 1,
    fileBytes: 10,
    headerSha256: 'sha'
  }
}
const table: LoraRankTable = { rows: [{ rank: 8, mean: 1, min: 1 }], layers: 1, maxRank: 8 }

function setupService(opts: { gateHeaders?: Promise<void>; failHeaders?: boolean } = {}) {
  const f = {
    tableWorkers: 0,
    mergeWorkerStarted: false,
    releaseTerminate: (): void => undefined,
    finishTable: (_m: RankTableWorkerMessage): void => undefined,
    tableMessage: (_m: RankTableWorkerMessage): void => undefined,
    progress: [] as Array<{ id: string; done: number; total: number }>
  }
  const wsl: WslRunner = {
    run: async (_d, script) => {
      if (script.includes('RULZ_STAGING')) return { code: 0, stdout: `RULZ_STAGING=${STAGING}\n`, stderr: '' }
      return { code: 0, stdout: `${MODELS}\n`, stderr: '' }
    },
    spawn: () => {
      throw new Error('no spawn')
    }
  }
  const svc = new LoraMergeService({
    wsl,
    settings: () => DEFAULT_SETTINGS.ownServer,
    appVersion: '9.9.9',
    toUnc: (_d, p) => `UNC:${p}`,
    progressMs: 0,
    newId: () => 'job1',
    readHeader: async () => {
      if (opts.gateHeaders) await opts.gateHeaders
      if (opts.failHeaders) throw new Error('cannot read it')
      return loraHeader()
    },
    writeText: async () => undefined,
    unlinkFile: async () => undefined,
    removeDir: async () => undefined,
    makeDir: async () => undefined,
    runRankTableWorker: (_req, onMessage) => {
      f.tableWorkers++
      f.tableMessage = onMessage
      let resolveDone!: (m: RankTableWorkerMessage) => void
      const done = new Promise<RankTableWorkerMessage>((r) => (resolveDone = r))
      f.finishTable = resolveDone
      const h: WorkerHandle<RankTableWorkerMessage> = {
        // the worker needs a moment to exit: its thread is gone only when releaseTerminate() is called
        terminate: () =>
          new Promise<void>((r) => {
            f.releaseTerminate = () => {
              resolveDone({ type: 'error', message: 'stopped' })
              r()
            }
          }),
        done
      }
      return h
    },
    runWorker: () => {
      f.mergeWorkerStarted = true
      return { terminate: () => undefined, done: new Promise<LoraWorkerMessage>(() => undefined) }
    }
  })
  svc.on('tableProgress', (p: { id: string; done: number; total: number }) => f.progress.push(p))
  return { f, svc }
}
const req = (id: string) => ({ id, names: ['a.safetensors'], weights: [1], rank: 16 })

describe('service', () => {
  it('4. a merge starts only after the table worker has exited', async () => {
    const { f, svc } = setupService()
    const t = svc.rankTable(req('t1'))
    const tSettled = t.catch((e: Error) => e)
    await settle()
    expect(f.tableWorkers).toBe(1)
    const started = svc.start({ inputs: [{ name: 'a.safetensors', weight: 1 }], mode: 'shrink', rank: 4, dtype: 'source', outputName: 'out' })
    await settle()
    expect(f.mergeWorkerStarted).toBe(false)
    f.releaseTerminate()
    await started
    await settle()
    expect(f.mergeWorkerStarted).toBe(true)
    expect(((await tSettled) as Error).name).toBe('AbortError')
  })

  it('4. quitting waits for the table worker to exit', async () => {
    const { f, svc } = setupService()
    const t = svc.rankTable(req('t1')).catch((e: Error) => e)
    await settle()
    let quit = false
    const d = svc.dispose().then(() => (quit = true))
    await settle()
    expect(quit).toBe(false)
    f.releaseTerminate()
    await d
    expect(quit).toBe(true)
    await t
  })

  it('5. cancel while the headers are read frees the slot at once', async () => {
    let open!: () => void
    const gate = new Promise<void>((r) => (open = r))
    const { f, svc } = setupService({ gateHeaders: gate })
    const first = svc.rankTable(req('old')).catch((e: Error) => e)
    await settle()
    expect(f.tableWorkers).toBe(0)
    expect(svc.cancelRankTable()).toBe(true)
    // a new table may be asked for at once
    const second = svc.rankTable(req('new'))
    open()
    await settle()
    // the old call ended cancelled without starting a worker or touching the new run
    expect(((await first) as Error).name).toBe('AbortError')
    expect(f.tableWorkers).toBe(1)
    f.tableMessage({ type: 'progress', done: 1, total: 2 })
    f.finishTable({ type: 'tableDone', table })
    await expect(second).resolves.toEqual(table)
    // the old run's end did not clear the new run's slot, and only the new id reported progress
    expect(f.progress).toEqual([{ id: 'new', done: 1, total: 2 }])
  })

  it('a cancelled table ends cancelled even when the headers it read have problems', async () => {
    let open!: () => void
    const gate = new Promise<void>((r) => (open = r))
    const { f, svc } = setupService({ gateHeaders: gate, failHeaders: true })
    const first = svc.rankTable(req('old')).catch((e: Error) => e)
    await settle()
    svc.cancelRankTable()
    open()
    expect(((await first) as Error).name).toBe('AbortError')
    expect(f.tableWorkers).toBe(0)
  })

  it('6. every progress event carries the id of its request', async () => {
    const { f, svc } = setupService()
    const t = svc.rankTable(req('abc'))
    await settle()
    f.tableMessage({ type: 'progress', done: 3, total: 4 })
    f.finishTable({ type: 'tableDone', table })
    await t
    expect(f.progress).toEqual([{ id: 'abc', done: 3, total: 4 }])
    await expect(svc.rankTable({ ...req(''), id: '' })).rejects.toThrow(/id/)
  })
})

// ---- the QR route: ill-conditioned layers ----

function mat(rows: number, cols: number, f: (i: number, j: number) => number): Float64Array {
  const m = new Float64Array(rows * cols)
  for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) m[i * cols + j] = f(i, j)
  return m
}
function product(up: Float64Array, down: Float64Array, out: number, k: number, inn: number): Float64Array {
  const p = new Float64Array(out * inn)
  for (let i = 0; i < out; i++) for (let t = 0; t < k; t++) for (let j = 0; j < inn; j++) p[i * inn + j] += up[i * k + t] * down[t * inn + j]
  return p
}
/** Squared Frobenius distance of the shrunk layer from the dense delta, and the least it can be (the dropped values). */
function shrinkError(up: Float64Array, down: Float64Array, out: number, inn: number, r: number, k: number): { err: number; best: number; kept: number } {
  const delta = product(up, down, out, r, inn)
  const ref = svdSmall(delta, out, inn)
  let best = 0
  let all = 0
  let top = 0
  ref.s.forEach((x, i) => {
    all += x * x
    if (i >= k) best += x * x
    else top += x * x
  })
  const s = shrinkLayer(up, down, out, inn, r, k)
  const got = product(s.up, s.down, out, s.k, inn)
  let err = 0
  for (let i = 0; i < got.length; i++) err += (got[i] - delta[i]) ** 2
  return { err, best, kept: all === 0 ? 1 : top / all }
}

describe('ill-conditioned layers', () => {
  it('A: a component with a zero side does not hide the others', () => {
    const up = mat(4, 4, (i, j) => (i === j ? [1e7, 1, 1, 0][i] : 0))
    const down = mat(4, 4, (i, j) => (i === j ? [0, 1, 1, 1e7][i] : 0))
    expect(layerEnergyAtRanks(up, down, 4, 4, 4, [1, 2])).toEqual([expect.closeTo(0.5, 9), 1])
    const e = shrinkError(up, down, 4, 4, 4, 1)
    expect(e.kept).toBeCloseTo(0.5, 9)
    expect(shrinkLayer(up, down, 4, 4, 4, 1).energyKept).toBeCloseTo(0.5, 9)
    expect(e.err).toBeCloseTo(e.best, 9)
    expect(e.err).toBeCloseTo(1, 9)
  })

  it('B: balanced factors with a product of two equal directions', () => {
    const a = 2048
    const b = 1 / 2048
    const up = Float64Array.of(a, a, b, -b)
    const down = Float64Array.of(b, a, b, -a)
    // product = 2 I
    expect(Array.from(product(up, down, 2, 2, 2))).toEqual([expect.closeTo(2, 6), expect.closeTo(0, 6), expect.closeTo(0, 6), expect.closeTo(2, 6)])
    expect(layerEnergyAtRanks(up, down, 2, 2, 2, [1, 2])).toEqual([expect.closeTo(0.5, 9), 1])
    const e = shrinkError(up, down, 2, 2, 2, 1)
    expect(shrinkLayer(up, down, 2, 2, 2, 1).energyKept).toBeCloseTo(0.5, 9)
    expect(e.err).toBeCloseTo(e.best, 6)
    expect(e.err).toBeCloseTo(4, 6)
  })

  it('the scale-2048 diagonal still keeps half at rank 8', () => {
    const n = 16
    const up = mat(n, n, (i, j) => (i === j ? (i < 8 ? 2048 : 1 / 2048) : 0))
    const down = mat(n, n, (i, j) => (i === j ? (i < 8 ? 1 / 2048 : 2048) : 0))
    expect(layerEnergyAtRanks(up, down, n, n, n, [8])[0]).toBeCloseTo(0.5, 9)
    expect(shrinkError(up, down, n, n, n, 8).err).toBeCloseTo(8, 6)
  })

  it('a rank above 64 (Jacobi core) and a layer wider than tall agree with the dense decomposition', () => {
    const out = 20
    const inn = 150
    const r = 90
    const rnd = rng(7)
    const up = mat(out, r, () => rnd() * 2 - 1)
    const down = mat(r, inn, () => rnd() * 2 - 1)
    for (const k of [1, 5, 12, 20]) {
      const e = shrinkError(up, down, out, inn, r, k)
      expect(layerEnergyAtRanks(up, down, out, inn, r, [k])[0]).toBeCloseTo(e.kept, 9)
      expect(e.err).toBeCloseTo(e.best, 7)
    }
  })

  it('an ordinary LoRA gives the dense result to 1e-9', () => {
    const out = 40
    const inn = 50
    const r = 12
    const rnd = rng(3)
    const up = mat(out, r, (_i, j) => (rnd() * 2 - 1) * Math.exp(-0.3 * j))
    const down = mat(r, inn, () => rnd() * 2 - 1)
    for (const k of [1, 4, 8, 12]) {
      const e = shrinkError(up, down, out, inn, r, k)
      expect(Math.abs(layerEnergyAtRanks(up, down, out, inn, r, [k])[0] - e.kept)).toBeLessThan(1e-9)
      expect(Math.abs(e.err - e.best)).toBeLessThan(1e-9 * (1 + e.best))
    }
  })

  it('timing: up 3072 x 64, down 64 x 3072', () => {
    const rnd = rng(11)
    const up = mat(3072, 64, () => rnd() * 2 - 1)
    const down = mat(64, 3072, () => rnd() * 2 - 1)
    const t0 = performance.now()
    shrinkLayer(up, down, 3072, 3072, 64, 32)
    const t1 = performance.now()
    layerEnergyAtRanks(up, down, 3072, 3072, 64, [8, 16, 32])
    const t2 = performance.now()
    console.log(`timing 3072x64: shrinkLayer ${(t1 - t0).toFixed(0)} ms, layerEnergyAtRanks ${(t2 - t1).toFixed(0)} ms`)
    expect(t1 - t0).toBeLessThan(10000)
  })
})

describe('cancellation and tiny layers', () => {
  it('a product that cancels exactly is a zero layer', () => {
    const a = 0.375
    const up = Float64Array.of(a, -a, a, -a)
    const down = Float64Array.of(a, a, a, a)
    expect(Array.from(product(up, down, 2, 2, 2))).toEqual([0, 0, 0, 0])
    expect(layerEnergyAtRanks(up, down, 2, 2, 2, [1, 2])).toEqual([1, 1])
    const s = shrinkLayer(up, down, 2, 2, 2, 1)
    expect(s.energyKept).toBe(1)
    expect(s.k).toBe(1)
    expect(Array.from(s.up).every((x) => x === 0) && Array.from(s.down).every((x) => x === 0)).toBe(true)
  })

  it('a layer that is merely tiny is kept', () => {
    const rnd = rng(21)
    const out = 12
    const inn = 14
    const r = 6
    const up = mat(out, r, (_i, j) => (rnd() * 2 - 1) * Math.exp(-0.5 * j))
    const down = mat(r, inn, () => rnd() * 2 - 1)
    const want = layerEnergyAtRanks(up, down, out, inn, r, [2, 4])
    for (const scale of [1e-8, 1e-12]) {
      const u = up.map((x) => x * scale)
      const d = down.map((x) => x * scale)
      const got = layerEnergyAtRanks(u, d, out, inn, r, [2, 4])
      expect(got[0]).toBeLessThan(1)
      expect(got[0]).toBeCloseTo(want[0], 8)
      expect(got[1]).toBeCloseTo(want[1], 8)
      const sh = shrinkLayer(u, d, out, inn, r, 4)
      expect(sh.k).toBe(4)
      expect(sh.energyKept).toBeCloseTo(want[1], 8)
      expect(Math.max(...Array.from(sh.up).map(Math.abs))).toBeGreaterThan(0)
    }
  })

  it('a core of 100 x 100 (rank, rows and columns all above 90) agrees with the dense reference', () => {
    const out = 100
    const inn = 110
    const r = 100
    const rnd = rng(31)
    const up = mat(out, r, (_i, j) => (rnd() * 2 - 1) * Math.exp(-0.05 * j))
    const down = mat(r, inn, () => rnd() * 2 - 1)
    for (const k of [10, 50, 99]) {
      const e = shrinkError(up, down, out, inn, r, k)
      expect(Math.abs(layerEnergyAtRanks(up, down, out, inn, r, [k])[0] - e.kept)).toBeLessThan(1e-8)
      expect(Math.abs(e.err - e.best)).toBeLessThan(1e-7 * (1 + e.best))
    }
  })
})
