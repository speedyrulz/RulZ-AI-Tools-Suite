import { describe, expect, it } from 'vitest'
import { layerEnergyAtRanks, shrinkLayer } from '../src/main/loras/linalg'
import { checkLoraMerge, computeRankTable, describeMergeInput, mergeLoras, rankTableRanks } from '../src/main/loras/merge'
import type { MergeInput } from '../src/main/loras/merge'
import type { SafetensorsHeader } from '../src/main/models/safetensors'
import { encodeValues, tensorValues } from '../src/main/models/tensors'
import type { HistoryEntry } from '../src/shared/history'
import { entryKindLabel, loraRowsFromRecipe } from '../src/renderer/src/lib/history'
import {
  loraMergeBlockReason,
  rankTableBlockReason,
  rankTableKey,
  rankTableRowLabel,
  recipeSummary,
  suggestLoraOutputName,
  type LoraRow
} from '../src/renderer/src/lib/loraMerge'
import { ONE_LORA_EXACT_PROBLEM, type LoraMergeCheck, type LoraMergeJob, type LoraMergeRecipe } from '../src/shared/loraMerge'

// ---------- helpers ----------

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

function randMat(rows: number, cols: number, seed: number, decay = 0): Float64Array {
  const r = rng(seed)
  const m = new Float64Array(rows * cols)
  // decay > 0 scales column j of a (rows x cols) matrix by exp(-decay * j), so the spectrum falls off.
  for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) m[i * cols + j] = (r() * 2 - 1) * Math.exp(-decay * j)
  return m
}

interface Spec {
  key: string
  shape: number[]
  values: Float64Array
}

function makeFile(specs: Spec[]): { header: SafetensorsHeader; data: Buffer } {
  const tensors: SafetensorsHeader['tensors'] = {}
  const parts: Buffer[] = []
  let off = 0
  for (const s of specs) {
    const buf = encodeValues(s.values, 'F32')
    tensors[s.key] = { dtype: 'F32', shape: s.shape, offsets: [off, off + buf.length] }
    parts.push(buf)
    off += buf.length
  }
  const data = Buffer.concat(parts)
  return { header: { tensors, metadata: {}, headerBytes: 100, fileBytes: data.length + 108, headerSha256: 'h' }, data }
}

interface Layer {
  base: string
  out: number
  inn: number
  rank: number
  seed: number
  alpha?: number
}

/** A kohya-style LoRA. The up weights fall off along the rank so a lower rank keeps most but not all of a layer. */
function lora(name: string, layers: Layer[], weight = 1): MergeInput {
  const specs: Spec[] = []
  for (const l of layers) {
    if (l.alpha !== undefined) specs.push({ key: `${l.base}.alpha`, shape: [], values: Float64Array.of(l.alpha) })
    specs.push({ key: `${l.base}.lora_down.weight`, shape: [l.rank, l.inn], values: randMat(l.rank, l.inn, l.seed) })
    specs.push({ key: `${l.base}.lora_up.weight`, shape: [l.out, l.rank], values: randMat(l.out, l.rank, l.seed + 1000, 0.35) })
  }
  const f = makeFile(specs)
  return { name, header: f.header, data: f.data, weight }
}

const LAYERS: Layer[] = [
  { base: 'lora_unet_a', out: 14, inn: 18, rank: 8, seed: 1 },
  { base: 'lora_unet_b', out: 12, inn: 16, rank: 8, seed: 2, alpha: 4 },
  { base: 'lora_unet_c', out: 10, inn: 20, rank: 8, seed: 3 }
]

const recipe = (over: Partial<LoraMergeRecipe> = {}): LoraMergeRecipe => ({
  inputs: [],
  mode: 'shrink',
  rank: 4,
  dtype: 'fp32',
  outputName: 'out',
  ...over
})
const opts = (n: number) => ({ appVersion: '1.0.0', inputHeaderSha256: Array.from({ length: n }, () => null) })

/** up @ down of every layer of a merge result, by layer name, as dense matrices. */
function deltas(tensors: Array<{ key: string; dtype: string; shape: number[]; data: Buffer }>): Map<string, Float64Array> {
  const byKey = new Map(tensors.map((t) => [t.key, t]))
  const vals = (key: string): Float64Array => {
    const t = byKey.get(key)!
    const n = t.shape.reduce((a, b) => a * b, 1)
    const v = new Float64Array(n)
    for (let i = 0; i < n; i++) v[i] = t.data.readFloatLE(i * 4)
    return v
  }
  const out = new Map<string, Float64Array>()
  for (const t of tensors) {
    if (!t.key.endsWith('.lora_up.weight')) continue
    const base = t.key.slice(0, -'.lora_up.weight'.length)
    const up = vals(t.key)
    const down = vals(`${base}.lora_down.weight`)
    const [o, r] = t.shape
    const n = down.length / r
    const d = new Float64Array(o * n)
    const alpha = vals(`${base}.alpha`)[0]
    for (let i = 0; i < o; i++) for (let k = 0; k < r; k++) for (let j = 0; j < n; j++) d[i * n + j] += (up[i * r + k] * down[k * n + j] * alpha) / r
    out.set(base, d)
  }
  return out
}

function maxDiff(a: Float64Array, b: Float64Array): number {
  let d = 0
  let n = 0
  for (let i = 0; i < a.length; i++) {
    d = Math.max(d, Math.abs(a[i] - b[i]))
    n = Math.max(n, Math.abs(b[i]))
  }
  return d / (n || 1)
}

// ---------- one LoRA, shrunk ----------

describe('shrink with one LoRA', () => {
  it('equals a shrink of the same LoRA merged with a second one at weight 0', async () => {
    const solo = lora('a.safetensors', LAYERS, 0.8)
    const pair = [lora('a.safetensors', LAYERS, 0.8), lora('zero.safetensors', LAYERS.map((l) => ({ ...l, seed: l.seed + 50, rank: 3 })), 0)]
    const one = await mergeLoras([solo], recipe(), opts(1))
    const two = await mergeLoras(pair, recipe(), opts(2))
    const d1 = deltas(one.tensors)
    const d2 = deltas(two.tensors)
    expect([...d1.keys()].sort()).toEqual([...d2.keys()].sort())
    for (const [base, v] of d1) expect(maxDiff(v, d2.get(base)!)).toBeLessThan(1e-4)
    expect(one.rank).toEqual({ min: 4, max: 4 })
    expect(one.energyKept!.mean).toBeCloseTo(two.energyKept!.mean, 6)
    expect(one.energyKept!.min).toBeCloseTo(two.energyKept!.min, 6)
    expect(one.energyKept!.min).toBeLessThan(1)
  })

  it('keeps all of the LoRA, times its weight, at a rank that is not below its own', async () => {
    const solo = lora('a.safetensors', LAYERS, -0.5)
    const full = await mergeLoras([solo], recipe({ rank: 8 }), opts(1))
    const more = await mergeLoras([solo], recipe({ rank: 64 }), opts(1))
    for (const r of [full, more]) {
      expect(r.energyKept).toEqual({ mean: 1, min: 1 })
      expect(r.rank).toEqual({ min: 8, max: 8 })
    }
    // delta = weight * (alpha / rank) * up @ down of the input
    const want = new Map<string, Float64Array>()
    for (const l of LAYERS) {
      const up = tensorValues(solo.header, solo.data, `${l.base}.lora_up.weight`)
      const down = tensorValues(solo.header, solo.data, `${l.base}.lora_down.weight`)
      const scale = (-0.5 * (l.alpha ?? l.rank)) / l.rank
      const d = new Float64Array(l.out * l.inn)
      for (let i = 0; i < l.out; i++) for (let k = 0; k < l.rank; k++) for (let j = 0; j < l.inn; j++) d[i * l.inn + j] += scale * up[i * l.rank + k] * down[k * l.inn + j]
      want.set(l.base, d)
    }
    const got = deltas(full.tensors)
    for (const [base, v] of want) expect(maxDiff(got.get(base)!, v)).toBeLessThan(1e-4)
  })

  it('is refused in exact mode and allowed when shrunk', async () => {
    const solo = lora('a.safetensors', LAYERS)
    const info = describeMergeInput('a.safetensors', solo.header, null)
    const exact = checkLoraMerge([info], [solo.header], { mode: 'concat', rank: 8, dtype: 'source' })
    expect(exact.problems).toEqual([ONE_LORA_EXACT_PROBLEM])
    expect(ONE_LORA_EXACT_PROBLEM).toBe('One LoRA kept at every rank is the same file: choose Shrink to a smaller rank, or add another LoRA.')
    await expect(mergeLoras([solo], recipe({ mode: 'concat' }), opts(1))).rejects.toThrow(/same file/)

    const shrunk = checkLoraMerge([info], [solo.header], { mode: 'shrink', rank: 4, dtype: 'source', weights: [1] })
    expect(shrunk.problems).toEqual([])
    expect(shrunk.warnings).toEqual([])
    expect(shrunk.totalModules).toBe(3)
    expect(shrunk.sharedModules).toBe(0)
    expect(shrunk.outputRank).toEqual({ min: 4, max: 4 })
    // nothing at all is still refused, in both modes
    expect(checkLoraMerge([], [], { mode: 'shrink', rank: 4, dtype: 'source' }).problems).toEqual(['Choose at least one LoRA.'])
    expect(checkLoraMerge([], [], { mode: 'concat', rank: 4, dtype: 'source' }).problems).toEqual(['Choose at least two LoRAs to merge.'])
  })

  it('warns when the rank is not below the LoRA\'s', () => {
    const solo = lora('a.safetensors', LAYERS)
    const info = describeMergeInput('a.safetensors', solo.header, null)
    const warn = (rank: number, w = 1) => checkLoraMerge([info], [solo.header], { mode: 'shrink', rank, dtype: 'source', weights: [w] }).warnings
    expect(warn(8)).toEqual(["Rank 8 is not below the LoRA's rank 8: the file only changes precision."])
    expect(warn(64)).toEqual(["Rank 64 is not below the LoRA's rank 8: the file only changes precision."])
    expect(warn(7)).toEqual([])
    expect(warn(8, 0.5)).toEqual(["Rank 8 is not below the LoRA's rank 8: the file is a copy scaled by its weight, at the same rank."])
    // weight 0 has the zero-weight warning only, not a rank warning
    const zero = checkLoraMerge([info], [solo.header], { mode: 'shrink', rank: 8, dtype: 'source', weights: [0] }).warnings
    expect(zero).toEqual(['a.safetensors has weight 0, so it adds nothing to the result.'])
  })

  it('writes a recipe that says it was a one-LoRA shrink', async () => {
    const r = await mergeLoras([lora('sub/a.safetensors', LAYERS)], recipe({ inputs: [{ name: 'sub/a.safetensors', weight: 1 }] }), opts(1))
    const rec = JSON.parse(r.metadata.rulz_model_merger)
    expect(rec.recipe.inputs).toHaveLength(1)
    expect(rec.recipe.mode).toBe('shrink')
    expect(rec.recipe.rank).toBe(4)
  })
})

// ---------- rank table ----------

describe('rank table', () => {
  it('lists 8 to 128 capped at the largest rank, plus the chosen one', () => {
    expect(rankTableRanks(512, 48)).toEqual([8, 16, 32, 48, 64, 128])
    expect(rankTableRanks(512, 64)).toEqual([8, 16, 32, 64, 128])
    expect(rankTableRanks(32, 24)).toEqual([8, 16, 24, 32])
    expect(rankTableRanks(8, 64)).toEqual([8])
    expect(rankTableRanks(4, 2)).toEqual([2, 4])
  })

  const BIG: Layer[] = [
    { base: 'lora_unet_a', out: 30, inn: 40, rank: 40, seed: 11 },
    { base: 'lora_unet_b', out: 24, inn: 36, rank: 40, seed: 12, alpha: 20 },
    { base: 'lora_unet_c', out: 20, inn: 28, rank: 12, seed: 13 }
  ]

  it('keeps more as the rank grows and everything at the full rank', async () => {
    const t = await computeRankTable([lora('a.safetensors', BIG, 0.7)], 24)
    expect(t.layers).toBe(3)
    expect(t.maxRank).toBe(40)
    expect(t.rows.map((r) => r.rank)).toEqual([8, 16, 24, 32, 40])
    for (let i = 1; i < t.rows.length; i++) {
      expect(t.rows[i].mean).toBeGreaterThanOrEqual(t.rows[i - 1].mean - 1e-12)
      expect(t.rows[i].min).toBeGreaterThanOrEqual(t.rows[i - 1].min - 1e-12)
    }
    expect(t.rows[0].min).toBeLessThan(1)
    expect(t.rows[0].mean).toBeGreaterThan(t.rows[0].min - 1e-12)
    const last = t.rows[t.rows.length - 1]
    expect(last.rank).toBe(t.maxRank)
    expect(last.mean).toBe(1)
    expect(last.min).toBe(1)
  })

  it('gives the share a shrink to that rank reports', async () => {
    const inputs = [lora('a.safetensors', BIG, 0.7)]
    const t = await computeRankTable(inputs, 24)
    for (const row of t.rows) {
      const s = await mergeLoras(inputs, recipe({ rank: row.rank }), opts(1))
      expect(row.mean).toBeCloseTo(s.energyKept!.mean, 9)
      expect(row.min).toBeCloseTo(s.energyKept!.min, 9)
    }
  })

  it('works for several LoRAs (the weighted sum) and reports progress', async () => {
    const inputs = [lora('a.safetensors', BIG, 1), lora('b.safetensors', BIG.map((l) => ({ ...l, seed: l.seed + 30 })), -0.5)]
    const seen: Array<[number, number]> = []
    const t = await computeRankTable(inputs, 32, { onProgress: (d, n) => seen.push([d, n]) })
    expect(seen).toEqual([[1, 3], [2, 3], [3, 3]])
    expect(t.maxRank).toBe(80)
    expect(t.rows.map((r) => r.rank)).toEqual([8, 16, 32, 64, 80])
    for (let i = 1; i < t.rows.length; i++) expect(t.rows[i].mean).toBeGreaterThanOrEqual(t.rows[i - 1].mean - 1e-12)
    const s = await mergeLoras(inputs, recipe({ rank: 32 }), opts(2))
    const row = t.rows.find((r) => r.rank === 32)!
    expect(row.mean).toBeCloseTo(s.energyKept!.mean, 9)
    expect(row.min).toBeCloseTo(s.energyKept!.min, 9)
  })

  it('stops when aborted and refuses inputs that cannot be merged', async () => {
    const c = new AbortController()
    c.abort()
    await expect(computeRankTable([lora('a.safetensors', BIG)], 16, { signal: c.signal })).rejects.toMatchObject({ name: 'AbortError' })
    await expect(computeRankTable([], 16)).rejects.toThrow(/at least one LoRA/)
    const lokr = makeFile([{ key: 'x.lokr_w1', shape: [2, 2], values: new Float64Array(4) }])
    await expect(computeRankTable([{ name: 'k', header: lokr.header, data: lokr.data, weight: 1 }], 16)).rejects.toThrow(/LoKr/)
  })

  it('layerEnergyAtRanks agrees with shrinkLayer for one rank', () => {
    const out = 16
    const inn = 20
    const R = 10
    const up = randMat(out, R, 5, 0.3)
    const down = randMat(R, inn, 6)
    const e = layerEnergyAtRanks(up, down, out, inn, R, [1, 3, 6, 10, 20])
    for (const [i, k] of [1, 3, 6].entries()) expect(e[i]).toBeCloseTo(shrinkLayer(up, down, out, inn, R, k).energyKept, 12)
    expect(e[3]).toBe(1)
    expect(e[4]).toBe(1)
    expect(layerEnergyAtRanks(new Float64Array(out * R), down, out, inn, R, [1, 5])).toEqual([1, 1])
  })

  it('has labels, a key by inputs and weights, and a Compute block reason', () => {
    expect(rankTableRowLabel(64, 64)).toBe('64 (all kept)')
    expect(rankTableRowLabel(32, 64)).toBe('32')
    const rows: LoraRow[] = [
      { name: 'a', weight: 1 },
      { name: '', weight: 1 }
    ]
    expect(rankTableKey(rows)).toBe(rankTableKey([{ name: 'a', weight: 1 }]))
    expect(rankTableKey(rows)).not.toBe(rankTableKey([{ name: 'a', weight: 0.5 }]))
    const ok: LoraMergeCheck = { inputs: [], problems: [], warnings: [], totalModules: 1, sharedModules: 0, outputRank: null, estimatedBytes: null }
    const s = { rows: [{ name: 'a', weight: 1 }], check: ok, checking: false, checkError: null, jobs: [], running: false }
    expect(rankTableBlockReason(s)).toBeNull()
    expect(rankTableBlockReason({ ...s, rows: [{ name: '', weight: 1 }] })).toBe('Pick a LoRA first.')
    expect(rankTableBlockReason({ ...s, rows })).toBe('Pick a LoRA in every row or remove the empty ones.')
    expect(rankTableBlockReason({ ...s, check: null })).toMatch(/not been checked/)
    expect(rankTableBlockReason({ ...s, check: { ...ok, problems: ['x'] } })).toBe('Fix the problems above first.')
    expect(rankTableBlockReason({ ...s, jobs: [{ status: 'running' }] })).toBe('A LoRA merge is running.')
    expect(rankTableBlockReason({ ...s, running: true })).toBe('The table is being computed.')
  })
})

// ---------- page rules and History ----------

describe('one LoRA on the page and in History', () => {
  const ok: LoraMergeCheck = { inputs: [], problems: [], warnings: [], totalModules: 10, sharedModules: 0, outputRank: { min: 4, max: 4 }, estimatedBytes: 1024 }
  const state = (rows: LoraRow[], mode?: 'concat' | 'shrink') => ({
    rows,
    check: ok,
    checking: false,
    checkError: null,
    jobs: [],
    starting: false,
    outputName: 'a_r32',
    mode
  })
  const one: LoraRow[] = [{ name: 'a.safetensors', weight: 1 }]

  it('lets one LoRA start in shrink mode and not in exact mode', () => {
    expect(loraMergeBlockReason(state(one, 'shrink'))).toBeNull()
    expect(loraMergeBlockReason(state(one, 'concat'))).toBe('Pick at least two LoRAs.')
    expect(loraMergeBlockReason(state(one))).toBe('Pick at least two LoRAs.')
    expect(loraMergeBlockReason(state([{ name: '', weight: 1 }], 'shrink'))).toBe('Pick a LoRA to shrink.')
    // an empty row typed in by hand still blocks; the Reopen helper does not make one
    expect(loraMergeBlockReason(state([...one, { name: '', weight: 1 }], 'shrink'))).toBe('Pick a LoRA in every row or remove the empty ones.')
  })

  const entry = (inputs: LoraMergeRecipe['inputs'], mode: LoraMergeRecipe['mode'] = 'shrink'): LoraMergeJob => ({
    id: 'j1',
    recipe: { inputs, mode, rank: 32, dtype: 'source', outputName: 'a_r32' },
    status: 'done',
    createdAt: 1,
    finishedAt: 2,
    progress: null,
    error: null,
    output: null
  })

  it('reopens a one-LoRA shrink with no empty row, so it can start at once', () => {
    const job = entry([{ name: 'sub/a.safetensors', weight: 0.8 }])
    const rows = loraRowsFromRecipe(job.recipe)
    expect(rows).toEqual([{ name: 'sub/a.safetensors', weight: 0.8 }])
    expect(loraMergeBlockReason({ ...state(rows, job.recipe.mode), outputName: job.recipe.outputName })).toBeNull()
    // the usual shape is kept for the other recipes
    expect(loraRowsFromRecipe(entry([], 'shrink').recipe)).toHaveLength(2)
    expect(loraRowsFromRecipe(entry([{ name: 'a', weight: 1 }], 'concat').recipe)).toHaveLength(2)
    expect(loraRowsFromRecipe(entry([{ name: 'a', weight: 1 }, { name: 'b', weight: 1 }]).recipe)).toHaveLength(2)
  })

  it('says "Shrink <name> to rank 32" in History', () => {
    const job = entry([{ name: 'sub/a.safetensors', weight: 1 }])
    expect(recipeSummary(job.recipe)).toBe('Shrink a to rank 32')
    expect(recipeSummary(entry([{ name: 'a.safetensors', weight: 0.8 }]).recipe)).toBe('Shrink a to rank 32 (weight 0.8)')
    expect(recipeSummary(entry([{ name: 'a.safetensors', weight: 1 }, { name: 'b.safetensors', weight: 0.5 }]).recipe)).toBe('a × 1, b × 0.5 (shrunk to rank 32)')
    const e = { kind: 'loraMerge', job } as HistoryEntry
    expect(entryKindLabel(e)).toBe('LoRA shrink')
    expect(entryKindLabel({ kind: 'loraMerge', job: entry([{ name: 'a', weight: 1 }, { name: 'b', weight: 1 }]) } as HistoryEntry)).toBe('LoRA merge')
  })

  it('names one shrunk LoRA after its rank', () => {
    expect(suggestLoraOutputName(one)).toBe('a')
    expect(suggestLoraOutputName(one, { mode: 'shrink', rank: 32 })).toBe('a_r32')
    expect(suggestLoraOutputName(one, { mode: 'concat', rank: 32 })).toBe('a')
    expect(suggestLoraOutputName([...one, { name: 'b.safetensors', weight: 1 }], { mode: 'shrink', rank: 32 })).toBe('a_b')
  })
})
