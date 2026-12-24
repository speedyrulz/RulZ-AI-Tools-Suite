// The block table: the inner products against full matrices, what the page works out from them, and the way from the
// page through the service and the real worker.
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { Worker } from 'node:worker_threads'
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest'
import { blockOf } from '../src/main/loras/blocks'
import { computeBlockTable } from '../src/main/loras/gram'
import { checkLoraMerge, describeMergeInput, parseLoraLayers, type MergeInput } from '../src/main/loras/merge'
import { LoraMergeService, type WorkerHandle } from '../src/main/loras/service'
import type { BlockTableWorkerMessage, BlockTableWorkerRequest, LoraWorkerMessage, LoraWorkerRequest, RankTableWorkerMessage } from '../src/main/loras/workerTypes'
import { heavyBusyWhat } from '../src/main/queue/busy-what'
import type { SafetensorsHeader } from '../src/main/models/safetensors'
import { encodeValues, tensorValues, writeSafetensors } from '../src/main/models/tensors'
import { blockTableBlockReason, blockTableView, formatChange, formatOverlap, loraPairs } from '../src/renderer/src/lib/blockTable'
import { rankTableBlockReason, type LoraRow } from '../src/renderer/src/lib/loraMerge'
import { MAX_SHRINK_STACKED_RANK, ONE_LORA_EXACT_PROBLEM, type LoraBlockTable, type LoraMergeCheck } from '../src/shared/loraMerge'
import { DEFAULT_SETTINGS } from '../src/shared/types'
import { bundleWorker } from './nested-worker-env'

// The service's Windows paths do not exist on every machine that runs the tests; everything else it touches is a hook.
vi.mock('../src/main/merge/modelFiles', async (original) => ({
  ...(await original<typeof import('../src/main/merge/modelFiles')>()),
  resolveModelsDir: async () => 'C:\\models',
  sourcePath: (_models: string, _kind: string, name: string) => `C:\\models\\loras\\${name}`
}))
vi.mock('../src/main/loras/files', () => ({ listLoras: async () => [], resolveStagingDir: async () => 'C:\\base\\lora-merge' }))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), warning: vi.fn() } }))

type Dtype = 'BF16' | 'F16' | 'F32'
interface Layer {
  base: string
  out: number
  inn: number
  rank: number
  alpha?: number
  conv?: [number, number]
}
interface Tensor {
  key: string
  dtype: string
  shape: number[]
  data: Buffer
}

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

function fileOf(tensors: Tensor[]): { header: SafetensorsHeader; data: Buffer } {
  const t: SafetensorsHeader['tensors'] = {}
  let off = 0
  for (const x of tensors) {
    t[x.key] = { dtype: x.dtype, shape: x.shape, offsets: [off, off + x.data.length] }
    off += x.data.length
  }
  return { header: { tensors: t, metadata: {}, headerBytes: 8, fileBytes: off, headerSha256: 'h' }, data: Buffer.concat(tensors.map((x) => x.data)) }
}

/** `edit` changes the values of one side of one layer before they are stored. */
function tensorsOf(layers: Layer[], seed: number, dtype: Dtype = 'F32', edit: (base: string, side: 'up' | 'down', v: Float64Array) => void = () => undefined): Tensor[] {
  const r = rng(seed)
  return layers.flatMap((l) => {
    const downShape = [l.rank, l.inn, ...(l.conv ?? [])]
    const make = (side: 'up' | 'down', n: number, size: number): Buffer => {
      const v = Float64Array.from({ length: n }, () => size * (r() * 2 - 1))
      edit(l.base, side, v)
      return encodeValues(v, dtype)
    }
    return [
      ...(l.alpha === undefined ? [] : [{ key: `${l.base}.alpha`, dtype: 'F32', shape: [], data: encodeValues(Float64Array.of(l.alpha), 'F32') }]),
      { key: `${l.base}.lora_down.weight`, dtype, shape: downShape, data: make('down', downShape.reduce((a, b) => a * b, 1), 1) },
      { key: `${l.base}.lora_up.weight`, dtype, shape: l.conv ? [l.out, l.rank, 1, 1] : [l.out, l.rank], data: make('up', l.out * l.rank, 0.1) }
    ]
  })
}
const lora = (name: string, layers: Layer[], seed: number, dtype: Dtype = 'F32', edit?: Parameters<typeof tensorsOf>[3]): MergeInput => ({
  name,
  ...fileOf(tensorsOf(layers, seed, dtype, edit)),
  weight: 1
})

const TE = 'lora_te1_text_model_encoder_layers_3_mlp_fc1'
const DOWN = 'lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q'
const DOWN_B = 'lora_unet_input_blocks_4_1_transformer_blocks_1_attn1_to_q'
const DOWN5 = 'lora_unet_input_blocks_5_1_proj_in'
const MID = 'lora_unet_middle_block_1_proj_in'
const CONV = 'lora_unet_output_blocks_2_0_in_layers_2'
const OTHER = 'lora_unet_time_embed_0'

const A: Layer[] = [
  { base: TE, out: 14, inn: 18, rank: 4, alpha: 2 },
  { base: DOWN, out: 16, inn: 20, rank: 6 },
  { base: DOWN_B, out: 16, inn: 20, rank: 3, alpha: 3 },
  { base: MID, out: 12, inn: 16, rank: 8, alpha: 4 },
  { base: CONV, out: 10, inn: 5, rank: 5, alpha: 1, conv: [3, 3] }
]
/** Other ranks and alphas, one layer and one block A does not have, and without A's text encoder. */
const B: Layer[] = [
  { base: DOWN, out: 16, inn: 20, rank: 2, alpha: 8 },
  { base: DOWN5, out: 11, inn: 13, rank: 7, alpha: 7 },
  { base: MID, out: 12, inn: 16, rank: 5 },
  { base: CONV, out: 10, inn: 5, rank: 4, conv: [3, 3] },
  { base: OTHER, out: 9, inn: 15, rank: 2, alpha: 1 }
]

/** up @ down * alpha / rank of every layer, as full matrices. */
function deltas(f: MergeInput): Map<string, { block: string; d: Float64Array }> {
  const out = new Map<string, { block: string; d: Float64Array }>()
  for (const l of parseLoraLayers(f.header).layers.values()) {
    const [up, down] = [l.up, l.down].map((k) => tensorValues(f.header, f.data, k))
    const s = (l.alpha === null ? l.rank : tensorValues(f.header, f.data, l.alpha)[0]) / l.rank
    const d = new Float64Array(l.out * l.inFlat)
    for (let o = 0; o < l.out; o++) for (let r = 0; r < l.rank; r++) for (let i = 0; i < l.inFlat; i++) d[o * l.inFlat + i] += s * up[o * l.rank + r] * down[r * l.inFlat + i]
    out.set(l.match, { block: blockOf(l), d })
  }
  return out
}

/** The inner product of two LoRAs' changes in the given blocks, each change multiplied by a factor per block. */
function direct(a: MergeInput, b: MergeInput, block: string): number {
  const other = deltas(b)
  let sum = 0
  for (const [match, x] of deltas(a)) {
    const y = other.get(match)
    if (x.block !== block || !y) continue
    for (let i = 0; i < x.d.length; i++) sum += x.d[i] * y.d[i]
  }
  return sum
}

function expectClose(got: number, want: number, scale: number): void {
  expect(Math.abs(got - want)).toBeLessThanOrEqual(1e-9 * Math.max(scale, 1e-12))
}

function expectDense(table: LoraBlockTable, inputs: MergeInput[]): void {
  for (const b of table.blocks) {
    inputs.forEach((x, i) =>
      inputs.forEach((y, j) => expectClose(b.gram[i][j], direct(x, y, b.key), Math.sqrt(direct(x, x, b.key) * direct(y, y, b.key))))
    )
  }
}

const rowsOf = (inputs: MergeInput[], over: Array<Partial<LoraRow>> = []): LoraRow[] => inputs.map((i, n) => ({ name: i.name, weight: 1, ...over[n] }))
const rowFor = (table: LoraBlockTable, rows: LoraRow[], key: string, pair?: [number, number]) => blockTableView(table, rows, pair).rows.find((r) => r.key === key)!

describe('the inner products per block', () => {
  it.each(['F32', 'BF16', 'F16'] as const)('match the full matrices (%s: mixed ranks, alphas, conv layers, layers only one has)', async (dtype) => {
    const inputs = [lora('a', A, 1, dtype), lora('b', B, 2, dtype)]
    const table = await computeBlockTable(inputs)
    expect(table.blocks.map((b) => [b.key, b.label, b.layers])).toEqual([
      ['text_encoder', 'Text encoder', 1],
      ['input_blocks.4', 'Input blocks 4', 2],
      ['input_blocks.5', 'Input blocks 5', 1],
      ['middle_block', 'Middle block', 1],
      ['output_blocks.2', 'Output blocks 2', 1],
      ['other', 'Other layers', 1]
    ])
    expectDense(table, inputs)
    const te = table.blocks[0].gram
    expect(te[0][0]).toBeGreaterThan(0)
    expect([te[0][1], te[1][0], te[1][1]]).toEqual([0, 0, 0])
  })

  it('gives sizes, overlap and result as worked out from the full matrices, with weights and block strengths', async () => {
    const inputs = [lora('a', A, 1), lora('b', B, 2), lora('c', A, 3)]
    const table = await computeBlockTable(inputs)
    const weights = [0.8, -0.6, 2]
    const blocks: Array<Record<string, number>> = [{ 'input_blocks.4': -1.5, middle_block: 0 }, { 'input_blocks.5': 3, other: 0.25 }, { text_encoder: 0.5 }]
    const rows = rowsOf(inputs, weights.map((weight, i) => ({ weight, blocks: blocks[i] })))
    const c = (i: number, key: string): number => weights[i] * (blocks[i][key] ?? 1)
    const h = (i: number, j: number, keys: string[]): number => keys.reduce((n, k) => n + c(i, k) * c(j, k) * direct(inputs[i], inputs[j], k), 0)
    const keys = table.blocks.map((b) => b.key)
    for (const pair of loraPairs(3)) {
      const view = blockTableView(table, rows, pair)
      const sets: Array<[string[], (typeof view)['total']]> = [...view.rows.map((r): [string[], (typeof view)['total']] => [[r.key], r]), [keys, view.total]]
      for (const [set, got] of sets) {
        const sizes = [0, 1, 2].map((i) => Math.sqrt(h(i, i, set)))
        sizes.forEach((s, i) => expectClose(got.sizes[i], s, s))
        const sum = [0, 1, 2].reduce((n, i) => n + [0, 1, 2].reduce((m, j) => m + h(i, j, set), 0), 0)
        expectClose(got.result, Math.sqrt(Math.max(0, sum)), sizes[0] + sizes[1] + sizes[2])
        const [x, y] = pair
        if (sizes[x] > 0 && sizes[y] > 0) expectClose(got.overlap!, h(x, y, set) / (sizes[x] * sizes[y]), 1)
        else expect(got.overlap).toBeNull()
      }
    }
  })

  it('reads 1.00 for a LoRA against itself and -1.00 against its negative, which also cancels to nothing', async () => {
    const a = lora('a', A, 1)
    const negative = lora('n', A, 1, 'F32', (_base, side, v) => {
      if (side === 'up') v.forEach((x, i) => (v[i] = -x))
    })
    for (const [other, overlap] of [[{ ...a, name: 'copy' }, '1.00'], [negative, '-1.00']] as const) {
      const table = await computeBlockTable([a, other])
      const view = blockTableView(table, rowsOf([a, other]))
      for (const r of [...view.rows, view.total]) {
        expect(formatOverlap(r.overlap)).toBe(overlap)
        if (overlap === '-1.00') expect(r.result).toBe(0)
        else expect(r.result / r.sizes[0]).toBeCloseTo(2, 9)
      }
    }
    // A weight below 0 turns the direction round, and leaves the size.
    const table = await computeBlockTable([a, { ...a, name: 'copy' }])
    const turned = blockTableView(table, rowsOf([a, a], [{}, { weight: -1 }])).total
    expect(formatOverlap(turned.overlap)).toBe('-1.00')
    expect(turned.sizes[1]).toBe(turned.sizes[0])
  })

  it('shows a dash for a size of zero: no layer, zero weights, parts that cancel, or a weight or strength of 0', async () => {
    const layers: Layer[] = [
      { base: DOWN, out: 6, inn: 7, rank: 2 },
      { base: MID, out: 6, inn: 7, rank: 2 }
    ]
    const zero = lora('z', layers, 1, 'F32', (base, side, v) => {
      if (base === DOWN && side === 'up') v.fill(0)
      // Two equal up columns and two opposite down rows: the change is exactly nothing, but no value is 0.
      if (base === MID && side === 'up') for (let o = 0; o < 6; o++) v[o * 2 + 1] = v[o * 2]
      if (base === MID && side === 'down') for (let i = 0; i < 7; i++) v[7 + i] = -v[i]
    })
    const table = await computeBlockTable([lora('a', layers, 2), zero])
    for (const b of table.blocks) expect(b.gram.flat().filter((x) => x === 0)).toHaveLength(3)
    const view = blockTableView(table, rowsOf([zero, zero]))
    for (const r of [...view.rows, view.total]) {
      expect(formatChange(r.sizes[1])).toBe('–')
      expect(formatOverlap(r.overlap)).toBe('–')
    }
    const a = lora('a', A, 1)
    const t = await computeBlockTable([a, lora('b', B, 2)])
    const off = blockTableView(t, rowsOf([a, a], [{ weight: 0 }, { blocks: { middle_block: 0 } }]))
    expect(off.total.sizes[0]).toBe(0)
    expect(off.total.overlap).toBeNull()
    expect(rowFor(t, rowsOf([a, a], [{}, { blocks: { middle_block: 0 } }]), 'middle_block')).toMatchObject({ overlap: null, sizes: [expect.any(Number), 0] })
  })

  it('takes ten LoRAs and one, with an entry for every pair', async () => {
    const inputs = Array.from({ length: 10 }, (_, i) => lora(`l${i}`, i % 2 ? B : A, i + 1))
    const table = await computeBlockTable(inputs)
    expectDense(table, inputs)
    expect(loraPairs(10)).toHaveLength(45)
    expect(blockTableView(table, rowsOf(inputs), [8, 9]).total.sizes).toHaveLength(10)
    const one = await computeBlockTable([inputs[0]])
    expect(one.blocks[0].gram).toHaveLength(1)
    const alone = blockTableView(one, rowsOf([inputs[0]])).total
    expect(alone.overlap).toBeNull()
    expect(alone.result).toBeCloseTo(alone.sizes[0], 9)
    expect(loraPairs(1)).toEqual([])
  })

  it('names the layer with a value that is not finite, and refuses what a merge refuses', async () => {
    const bad = lora('bad.safetensors', A, 1, 'F32', (base, side, v) => {
      if (base === MID && side === 'down') v[3] = Infinity
    })
    await expect(computeBlockTable([bad])).rejects.toThrow(`bad.safetensors: the layer ${MID} has a value that is not a finite number`)
    const nan = lora('nan.safetensors', A, 1, 'F32', (base, side, v) => {
      if (base === MID && side === 'up') v[0] = NaN
    })
    await expect(computeBlockTable([lora('a', A, 2), nan])).rejects.toThrow(/nan\.safetensors: the layer .* not a finite number/)
    await expect(computeBlockTable([lora('a', A, 1), lora('b', [{ base: DOWN, out: 17, inn: 20, rank: 2 }], 2)])).rejects.toThrow(/different shape/)
    await expect(computeBlockTable([lora('a', [A[1]], 1), lora('b', [A[3]], 2)])).rejects.toThrow(/No layer is shared/)
  })

  it('has no limit on the stacked rank, unlike a shrink', () => {
    const big = lora('a', [{ base: DOWN, out: 1, inn: 1, rank: MAX_SHRINK_STACKED_RANK }], 1)
    const infos = [big, big].map((i) => describeMergeInput(i.name, i.header, null))
    const req = { mode: 'shrink', rank: 1, dtype: 'source' } as const
    expect(checkLoraMerge(infos, [big.header, big.header], req).problems[0]).toMatch(/add up to rank/)
    expect(checkLoraMerge(infos, [big.header, big.header], { ...req, noRankLimit: true }).problems).toEqual([])
  })

  it('reports progress and stops when asked', async () => {
    const inputs = [lora('a', A, 1), lora('b', B, 2)]
    const seen: number[] = []
    await computeBlockTable(inputs, { onProgress: (done, total) => seen.push(done / total) })
    expect(seen).toHaveLength(7)
    expect(seen.at(-1)).toBe(1)
    const stop = new AbortController()
    let layers = 0
    const run = computeBlockTable(inputs, { signal: stop.signal, onProgress: () => (++layers === 2 ? stop.abort() : undefined) })
    await expect(run).rejects.toMatchObject({ name: 'AbortError' })
    expect(layers).toBe(2)
  })

  it('formats sizes and overlap', () => {
    expect([0, 0.00001234, 0.012345, 1.5, 12.345, 123456].map(formatChange)).toEqual(['–', '1.2e-5', '0.0123', '1.50', '12.3', '123,456'])
    expect([null, 1, -1, -0.0001, 0.126].map(formatOverlap)).toEqual(['–', '1.00', '-1.00', '0.00', '0.13'])
  })
})

// ---------- the service ----------

const tick = (): Promise<void> => new Promise((r) => setTimeout(r, 0))
async function settle(): Promise<void> {
  for (let i = 0; i < 10; i++) await tick()
}
const emptyTable: LoraBlockTable = { blocks: [] }

function service() {
  const f = {
    requests: [] as BlockTableWorkerRequest[],
    merges: [] as LoraWorkerRequest[],
    onMessage: (_m: BlockTableWorkerMessage): void => undefined,
    finish: (_m: BlockTableWorkerMessage): void => undefined,
    terminated: 0,
    progress: [] as unknown[]
  }
  const headers: Record<string, SafetensorsHeader> = { 'a.safetensors': lora('a', A, 1).header, 'b.safetensors': lora('b', B, 2).header }
  function held<M>(done: (resolve: (m: M) => void) => void): WorkerHandle<M> {
    let resolveDone!: (m: M) => void
    const result = new Promise<M>((r) => (resolveDone = r))
    done(resolveDone)
    return {
      terminate: () => {
        f.terminated++
        resolveDone({ type: 'error', message: 'The merge was stopped.' } as M)
      },
      done: result
    }
  }
  const svc = new LoraMergeService({
    settings: () => ({ ...DEFAULT_SETTINGS.ownServer, baseDir: 'C:\\base' }),
    appVersion: '1.0.0',
    progressMs: 0,
    readHeader: async (p) => headers[p.split('\\').pop()!],
    runBlockTableWorker: (req, onMessage) => {
      f.requests.push(req)
      f.onMessage = onMessage
      return held<BlockTableWorkerMessage>((r) => (f.finish = r))
    },
    runRankTableWorker: () => held<RankTableWorkerMessage>(() => undefined),
    runWorker: (req) => (f.merges.push(req), held<LoraWorkerMessage>(() => undefined)),
    makeDir: async () => undefined,
    unlinkFile: async () => undefined,
    removeDir: async () => undefined
  })
  svc.on('blockTableProgress', (p) => f.progress.push(p))
  return { f, svc }
}
const ask = { id: 'b1', names: ['a.safetensors', 'b.safetensors'] }
const askRank = { id: 'r1', names: ['a.safetensors'], weights: [1], rank: 4 }

describe('the block table in the service', () => {
  it('sends only the names and paths to the worker and returns its table, with progress', async () => {
    const { f, svc } = service()
    const p = svc.blockTable(ask)
    await settle()
    expect(f.requests).toEqual([
      { kind: 'blockTable', inputs: ask.names.map((name) => ({ name, path: `C:\\models\\loras\\${name}` })) }
    ])
    f.onMessage({ type: 'progress', done: 1, total: 2 })
    f.finish({ type: 'blockTableDone', table: emptyTable })
    await expect(p).resolves.toEqual(emptyTable)
    expect(f.progress).toEqual([{ id: 'b1', done: 1, total: 2 }])
    expect(svc.isTableRunning()).toBe(false)
  })

  it('takes one LoRA, and refuses a bad request', async () => {
    const { f, svc } = service()
    const p = svc.blockTable({ id: 'b', names: ['a.safetensors'] })
    await settle()
    f.finish({ type: 'error', message: 'out of memory' })
    await expect(p).rejects.toThrow('out of memory')
    for (const [req, why] of [
      [{ id: 'b', names: [] }, /at least one/],
      [{ id: 'b', names: [' '] }, /file name/],
      [{ id: '', names: ['a'] }, /id/],
      [{ id: 'b', names: Array.from({ length: 11 }, () => 'a') }, /At most 10/],
      [{ id: 'b', names: ['missing.safetensors'] }, /missing\.safetensors/]
    ] as const) await expect(svc.blockTable({ id: req.id, names: [...req.names] })).rejects.toThrow(why)
    expect(f.requests).toHaveLength(1)
  })

  it('shares one slot with the rank table, and each cancel stops only its own', async () => {
    const { f, svc } = service()
    const busy = { merge: { isBusy: () => false }, lora: svc, extract: { isBusy: false }, combine: { isBusy: false }, diff: { isBusy: false }, quant: { isBusy: () => false }, grids: { isBusy: () => false }, scores: { isBusy: () => false } }
    const p = svc.blockTable(ask).catch((e: Error) => e)
    await settle()
    expect(heavyBusyWhat(busy)).toBe('the block table')
    await expect(svc.blockTable(ask)).rejects.toThrow('A block table is already being computed.')
    await expect(svc.rankTable(askRank)).rejects.toThrow('The block table is being computed.')
    expect(svc.cancelRankTable()).toBe(false)
    expect(svc.cancelBlockTable()).toBe(true)
    expect(await p).toMatchObject({ name: 'AbortError', message: 'The calculation was cancelled.' })
    expect(f.terminated).toBe(1)

    const r = svc.rankTable(askRank).catch((e: Error) => e)
    await settle()
    expect(heavyBusyWhat(busy)).toBe('the rank table')
    await expect(svc.blockTable(ask)).rejects.toThrow('The rank table is being computed.')
    expect(svc.cancelBlockTable()).toBe(false)
    expect(svc.cancelRankTable()).toBe(true)
    await r
  })

  it('is stopped by a merge that starts meanwhile, and by the app closing', async () => {
    const { f, svc } = service()
    const p = svc.blockTable(ask).catch((e: Error) => e)
    await settle()
    const job = await svc.start({ inputs: ask.names.map((name) => ({ name, weight: 1 })), mode: 'concat', rank: 4, dtype: 'source', outputName: 'm' })
    expect(await p).toMatchObject({ name: 'AbortError', message: 'A LoRA merge started, so the calculation was stopped.' })
    expect(f.terminated).toBe(1)
    await expect(svc.blockTable(ask)).rejects.toThrow('A LoRA merge is running.')
    await svc.cancel(job.id)

    const q = svc.blockTable(ask).catch((e: Error) => e)
    await settle()
    await svc.dispose()
    expect(await q).toMatchObject({ name: 'AbortError' })
    await expect(svc.blockTable(ask)).rejects.toThrow(/closing/)
  })
})

describe('the real worker', () => {
  let dir = ''
  const at = (n: string): string => join(dir, n)
  beforeAll(async () => {
    dir = mkdtempSync(join(tmpdir(), 'rulz-lora-table-'))
    bundleWorker('src/main/loras/worker.ts', at('worker.cjs'))
    await writeSafetensors(at('a.safetensors'), tensorsOf(A, 1, 'BF16'), {})
    await writeSafetensors(at('b.safetensors'), tensorsOf(B, 2, 'BF16'), {})
  }, 60_000)
  afterAll(() => rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }))

  it.each([0, 2])('gives the same table with %i helper threads', async (helpers) => {
    const want = await computeBlockTable([lora('a', A, 1, 'BF16'), lora('b', B, 2, 'BF16')])
    const request: BlockTableWorkerRequest = {
      kind: 'blockTable',
      inputs: ['a.safetensors', 'b.safetensors'].map((name) => ({ name, path: at(name) })),
      workerPath: at('worker.cjs'),
      helpers
    }
    const m = await new Promise<BlockTableWorkerMessage>((done, fail) => {
      const w = new Worker(at('worker.cjs'), { workerData: request })
      w.on('message', (x: BlockTableWorkerMessage) => x.type !== 'progress' && done(x))
      w.on('error', fail)
    })
    expect(m).toEqual({ type: 'blockTableDone', table: want, helperLayers: helpers ? 7 : 0 })
  }, 60_000)
})

// ---------- the page ----------

const okCheck: LoraMergeCheck = { inputs: [], problems: [], warnings: [], totalModules: 1, sharedModules: 0, outputRank: null, estimatedBytes: 1, blocks: [] }

describe('the Compute button of the block table', () => {
  const base = { rows: [{ name: 'a', weight: 1 }], check: okCheck, checking: false, checkError: null, jobs: [], running: false, rankTableRunning: false }
  it('says why it is off', () => {
    expect(blockTableBlockReason(base)).toBeNull()
    expect(blockTableBlockReason({ ...base, running: true })).toBe('The table is being computed.')
    expect(blockTableBlockReason({ ...base, rankTableRunning: true })).toMatch(/rank table is being computed/)
    expect(blockTableBlockReason({ ...base, jobs: [{ status: 'saving' }] })).toBe('A LoRA merge is running.')
    expect(blockTableBlockReason({ ...base, rows: [{ name: '', weight: 1 }] })).toBe('Pick a LoRA first.')
    expect(blockTableBlockReason({ ...base, rows: [...base.rows, { name: '', weight: 1 }] })).toMatch(/every row/)
    expect(blockTableBlockReason({ ...base, checking: true })).toMatch(/still being checked/)
    expect(blockTableBlockReason({ ...base, check: null })).toMatch(/not been checked/)
    expect(rankTableBlockReason({ ...base, blockTableRunning: true })).toMatch(/block table is being computed/)
  })
  it('lets the problems of a merged file pass, and says the others', () => {
    const problems = (...p: string[]): LoraMergeCheck => ({ ...okCheck, problems: p })
    expect(blockTableBlockReason({ ...base, check: problems(ONE_LORA_EXACT_PROBLEM, 'These LoRAs add up to rank 5000 in one layer; ...') })).toBeNull()
    expect(blockTableBlockReason({ ...base, check: problems(ONE_LORA_EXACT_PROBLEM, 'a: it is a LoKr file.') })).toBe('a: it is a LoKr file.')
    expect(blockTableBlockReason({ ...base, rows: [...base.rows, ...base.rows], check: problems('x') })).toBe('Fix the problems above first.')
  })
})

describe('the store', () => {
  const invoke = vi.fn()
  const handlers = new Map<string, (p: unknown) => void>()
  async function fresh() {
    vi.resetModules()
    invoke.mockReset()
    handlers.clear()
    ;(globalThis as unknown as { window: unknown }).window = {
      rulz: { invoke, on: (ch: string, fn: (p: unknown) => void) => (handlers.set(ch, fn), () => handlers.delete(ch)) },
      setTimeout: (fn: () => void, ms?: number) => globalThis.setTimeout(fn, ms),
      clearTimeout: (id: number) => globalThis.clearTimeout(id),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn()
    }
    // Not a literal path: the store needs DOM types, which this file is not checked with.
    const path = resolve(__dirname, '../src/renderer/src/stores/loraMerge.ts')
    const store = (await import(/* @vite-ignore */ path)).useLoraMerge
    store.setState({ rows: [{ name: 'a', weight: 1 }, { name: 'b', weight: 1 }] })
    return store
  }
  const answers: Array<(t: LoraBlockTable) => void> = []
  const hold = (): void => {
    answers.length = 0
    invoke.mockImplementation((ch: string) => {
      if (ch === 'loraMerge:blockTable' || ch === 'loraMerge:rankTable') return new Promise((r) => answers.push(r))
      if (ch === 'loraMerge:inspect') return Promise.resolve(okCheck)
      return Promise.resolve([])
    })
  }
  const sent = (ch: string): unknown[] => invoke.mock.calls.filter((c) => c[0] === ch).map((c) => c[1])

  it('keeps the table for other weights and strengths, and drops it for other LoRAs', async () => {
    const store = await fresh()
    hold()
    const stop = store.getState().init()
    const run = store.getState().computeBlockTable()
    const { id } = sent('loraMerge:blockTable')[0] as { id: string }
    expect(sent('loraMerge:blockTable')).toEqual([{ id, names: ['a', 'b'] }])
    handlers.get('loraMerge:blockTableProgress')!({ id: 'another', done: 1, total: 2 })
    expect(store.getState().blockTable.progress).toBeNull()
    handlers.get('loraMerge:blockTableProgress')!({ id, done: 1, total: 2 })
    expect(store.getState().blockTable.progress).toMatchObject({ done: 1 })
    // Weights change while it runs: it is still the right table.
    store.getState().patchRows((r: LoraRow[]) => [{ ...r[0], weight: 0.5, blocks: { other: 0 } }, r[1]])
    expect(store.getState().blockTable.status).toBe('running')
    answers[0](emptyTable)
    await run
    expect(store.getState().blockTable).toMatchObject({ status: 'done', table: emptyTable })
    store.getState().patchRows((r: LoraRow[]) => [r[0], { ...r[1], weight: -2 }])
    expect(store.getState().blockTable.status).toBe('done')
    store.getState().patchRows((r: LoraRow[]) => [r[0], { ...r[1], name: 'c' }])
    expect(store.getState().blockTable.status).toBe('idle')
    expect(sent('loraMerge:blockTableCancel')).toHaveLength(0)
    stop()
  })

  it('cancels a running table when a name changes, and ignores the late answer', async () => {
    const store = await fresh()
    hold()
    const run = store.getState().computeBlockTable()
    store.getState().patchRows((r: LoraRow[]) => [r[1], r[0]])
    expect(sent('loraMerge:blockTableCancel')).toHaveLength(1)
    answers[0](emptyTable)
    await run
    expect(store.getState().blockTable.status).toBe('idle')
  })

  it('runs one of the two tables at a time, and a merge started here stops it', async () => {
    const store = await fresh()
    hold()
    void store.getState().computeBlockTable()
    await store.getState().computeRankTable()
    expect(sent('loraMerge:rankTable')).toHaveLength(0)
    await store.getState().start()
    expect(store.getState().blockTable.status).toBe('idle')
    expect(sent('loraMerge:blockTableCancel')).toHaveLength(1)
    void store.getState().computeRankTable()
    await store.getState().computeBlockTable()
    expect(sent('loraMerge:blockTable')).toHaveLength(1)
    // The rank table's card is gone in "Keep every rank": nothing could cancel a table left running.
    store.getState().setOptions({ mode: 'concat' })
    expect(sent('loraMerge:rankTableCancel')).toHaveLength(1)
  })

  it('shows what stopped a table', async () => {
    const store = await fresh()
    invoke.mockRejectedValue(new Error('A LoRA merge started, so the calculation was stopped.'))
    await store.getState().computeBlockTable()
    expect(store.getState().blockTable).toMatchObject({ status: 'error', error: 'A LoRA merge started, so the calculation was stopped.' })
  })
})
