// Review fixes of the one-LoRA shrink and rank table: component balancing, the stacked-rank limit, Re-run of a one-LoRA
// shrink, stopping a table before a merge starts, cancelling at once, request ids, and weights in the check.
import { resolve } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import { layerEnergyAtRanks, shrinkLayer } from '../src/main/loras/linalg'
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

function setupService(opts: { gateHeaders?: Promise<void> } = {}) {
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
