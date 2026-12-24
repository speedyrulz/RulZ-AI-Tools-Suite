// Block strengths in LoRA merges: the maths, the check after saving, and the way from the service through the real worker.
import { createHash } from 'node:crypto'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Worker } from 'node:worker_threads'
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest'
import { blockOf } from '../src/main/loras/blocks'
import { checkLoraMerge, computeRankTable, describeMergeInput, mergeLoras, parseLoraLayers, verifyMergedLora, type MergeInput, type MergeResult } from '../src/main/loras/merge'
import { LoraMergeService, type WorkerHandle } from '../src/main/loras/service'
import type { LoraWorkerDone, LoraWorkerMessage, LoraWorkerRequest, RankTableWorkerMessage, RankTableWorkerRequest } from '../src/main/loras/workerTypes'
import type { SafetensorsHeader } from '../src/main/models/safetensors'
import { encodeValues, readSafetensorsFile, tensorValues, writeSafetensors } from '../src/main/models/tensors'
import { DEFAULT_SETTINGS } from '../src/shared/types'
import { ONE_LORA_EXACT_PROBLEM, type LoraMergeDtype, type LoraMergeMode, type LoraMergeRecipe } from '../src/shared/loraMerge'
import { bundleWorker } from './nested-worker-env'

// The service's Windows paths do not exist on every machine that runs the tests; everything else it touches is a hook.
vi.mock('../src/main/merge/modelFiles', async (original) => ({
  ...(await original<typeof import('../src/main/merge/modelFiles')>()),
  resolveModelsDir: async () => 'C:\\models',
  sourcePath: (_models: string, _kind: string, name: string) => `C:\\models\\loras\\${name}`
}))
vi.mock('../src/main/loras/files', () => ({ listLoras: async () => [], resolveStagingDir: async () => 'C:\\base\\lora-merge' }))

type Dtype = 'BF16' | 'F16' | 'F32'
type Blocks = Record<string, number>
interface Layer {
  base: string
  out: number
  inn: number
  rank: number
  alpha?: number
  conv?: [number, number]
  /** Size of the up values. */
  size?: number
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

function fileOf(tensors: MergeResult['tensors']): { header: SafetensorsHeader; data: Buffer } {
  const t: SafetensorsHeader['tensors'] = {}
  let off = 0
  for (const x of tensors) {
    t[x.key] = { dtype: x.dtype, shape: x.shape, offsets: [off, off + x.data.length] }
    off += x.data.length
  }
  return { header: { tensors: t, metadata: {}, headerBytes: 8, fileBytes: off, headerSha256: 'h' }, data: Buffer.concat(tensors.map((x) => x.data)) }
}

function tensorsOf(layers: Layer[], seed: number, dtype: Dtype): MergeResult['tensors'] {
  const r = rng(seed)
  const values = (n: number, size: number): Float64Array => Float64Array.from({ length: n }, () => size * (r() * 2 - 1))
  return layers.flatMap((l) => {
    const k = l.conv ?? []
    const downShape = [l.rank, l.inn, ...k]
    return [
      ...(l.alpha === undefined ? [] : [{ key: `${l.base}.alpha`, dtype: 'F32', shape: [], data: encodeValues(Float64Array.of(l.alpha), 'F32') }]),
      { key: `${l.base}.lora_down.weight`, dtype, shape: downShape, data: encodeValues(values(downShape.reduce((a, b) => a * b, 1), 1), dtype) },
      { key: `${l.base}.lora_up.weight`, dtype, shape: l.conv ? [l.out, l.rank, 1, 1] : [l.out, l.rank], data: encodeValues(values(l.out * l.rank, l.size ?? 0.1), dtype) }
    ]
  })
}

function lora(name: string, layers: Layer[], seed: number, weight: number, dtype: Dtype = 'F32', blocks?: Blocks): MergeInput {
  return { name, ...fileOf(tensorsOf(layers, seed, dtype)), weight, ...(blocks ? { blocks } : {}) }
}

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
const B: Layer[] = [
  { base: DOWN, out: 16, inn: 20, rank: 2, alpha: 8 },
  { base: DOWN5, out: 11, inn: 13, rank: 7, alpha: 7 },
  { base: MID, out: 12, inn: 16, rank: 5 },
  { base: CONV, out: 10, inn: 5, rank: 4, conv: [3, 3] },
  { base: OTHER, out: 9, inn: 15, rank: 2, alpha: 1 }
]
/** Every kind of strength: larger, smaller, negative, zero, for one or both LoRAs. */
const BLOCKS_A: Blocks = { text_encoder: 0.25, 'input_blocks.4': -1.5, middle_block: 0, 'output_blocks.2': 3 }
const BLOCKS_B: Blocks = { 'input_blocks.4': 0.5, 'input_blocks.5': -2, other: 0 }

const recipe = (mode: LoraMergeMode, dtype: LoraMergeDtype, rank = 4): LoraMergeRecipe => ({ inputs: [], mode, rank, dtype, outputName: 'm' })
const opts = { appVersion: '1.0.0', inputHeaderSha256: [null, null], now: () => new Date('2026-01-02T03:04:05Z') }
const merge = (inputs: MergeInput[], r: LoraMergeRecipe): Promise<MergeResult> => mergeLoras(inputs, r, opts)
const hash = (m: MergeResult): string => {
  const h = createHash('sha256')
  for (const t of m.tensors) h.update(`${t.key}|${t.dtype}|${t.shape.join('x')}|`).update(t.data)
  return h.update(JSON.stringify([m.metadata, m.rank, m.energyKept])).digest('hex').slice(0, 24)
}

type Dense = Map<string, Float64Array>
/** up @ down * alpha / rank of every layer, as full matrices, times `scale` of the layer. */
function deltas(f: { header: SafetensorsHeader; data: Buffer }, scale: (block: string) => number = () => 1): Dense {
  const out: Dense = new Map()
  for (const l of parseLoraLayers(f.header).layers.values()) {
    const [up, down] = [l.up, l.down].map((k) => tensorValues(f.header, f.data, k))
    const s = (scale(blockOf(l)) * (l.alpha === null ? l.rank : tensorValues(f.header, f.data, l.alpha)[0])) / l.rank
    const d = new Float64Array(l.out * l.inFlat)
    for (let o = 0; o < l.out; o++) for (let r = 0; r < l.rank; r++) for (let i = 0; i < l.inFlat; i++) d[o * l.inFlat + i] += s * up[o * l.rank + r] * down[r * l.inFlat + i]
    out.set(l.match, d)
  }
  return out
}
/** The sum the merge stands for, worked out directly: weight x block strength x alpha / rank x up @ down, added up. */
function directSum(inputs: MergeInput[]): Dense {
  const out: Dense = new Map()
  for (const inp of inputs) {
    for (const [match, d] of deltas(inp, (b) => inp.weight * (inp.blocks?.[b] ?? 1))) {
      const have = out.get(match)
      out.set(match, have ? have.map((x, i) => x + d[i]) : d)
    }
  }
  return out
}
const size = (a: Float64Array): number => Math.sqrt(a.reduce((n, x) => n + x * x, 0))
const minus = (a: Float64Array, b: Float64Array): Float64Array => a.map((x, i) => x - b[i])
/** Largest rounding of a stored value, as a share of it (both factors are rounded). */
const ROUNDING: Record<string, number> = { bf16: 2 ** -7, fp16: 2 ** -9, fp32: 2 ** -21 }

// ---------- nothing changes without block strengths ----------

describe('without block strengths, or with all of them at 1', () => {
  // Made with the merge as it was before block strengths existed: tensors, metadata, ranks and kept shares.
  const BEFORE: Record<string, string> = {
    'BF16 concat source': '2e8776d6f41791aef8f524ba',
    'BF16 concat bf16': 'c1d796f89b128ee20a401d16',
    'BF16 concat fp16': '594ababd4a292f7bc3a09e50',
    'BF16 concat fp32': 'e1e129f9c370e6c6da37baf7',
    'BF16 shrink source': 'dbfe56807032c37e31766a3c',
    'BF16 shrink bf16': '9544f03dffc2b9638fe05796',
    'BF16 shrink fp16': 'd46df078d53c1c3138c66dd5',
    'BF16 shrink fp32': '7a88c39754db828aa96906e1',
    'F16 concat source': '34887aa876a9aaa28ed812d4',
    'F16 concat bf16': 'ae4ff8073e56a5114676fb05',
    'F16 concat fp16': '9db9f5991fe9b291045e771c',
    'F16 concat fp32': 'd06d86bdca64511257457fa2',
    'F16 shrink source': '2e7fa17af50335e8a63179f9',
    'F16 shrink bf16': '2d72a292f233e401eabcf45b',
    'F16 shrink fp16': '93fbb58e4abda86fd7a73da0',
    'F16 shrink fp32': '9888a5545d24d40acaa84db6',
    'F32 concat source': '876489c37ed06f2c1d4ec41f',
    'F32 concat bf16': '3f2350f087efad43ce214a95',
    'F32 concat fp16': '45b8dee9269e26e39f16e404',
    'F32 concat fp32': '0823379799c44913195776f6',
    'F32 shrink source': '903a87a6349a79a6165d95e4',
    'F32 shrink bf16': 'bc916c7dd593612b1cbb54c1',
    'F32 shrink fp16': '99a30b53ecd9074bc36f40d6',
    'F32 shrink fp32': '61291dc1e4fe2344751c3b6f',
  }
  const inputs = (src: Dtype, blocks?: [Blocks, Blocks]): MergeInput[] => [lora('a', A, 1, 0.8, src, blocks?.[0]), lora('b', B, 2, -0.6, src, blocks?.[1])]
  for (const src of ['BF16', 'F16', 'F32'] as const) {
    for (const mode of ['concat', 'shrink'] as const) {
      for (const dtype of ['source', 'bf16', 'fp16', 'fp32'] as const) {
        const name = `${src} ${mode} ${dtype}`
        it(`gives the file of the versions before: ${name}`, async () => {
          const plain = hash(await merge(inputs(src), recipe(mode, dtype)))
          expect(plain).toBe(BEFORE[name])
          const ones: [Blocks, Blocks] = [Object.fromEntries(Object.keys(BLOCKS_A).map((k) => [k, 1])), { middle_block: 1, 'no_blocks.3': 1 }]
          expect(hash(await merge(inputs(src, ones), recipe(mode, dtype)))).toBe(plain)
        })
      }
    }
  }

  it('gives the same check, rank table and message after saving', async () => {
    const plain = inputs('F32')
    const ones = inputs('F32', [{ middle_block: 1 }, {}])
    expect(await computeRankTable(ones, 4)).toEqual(await computeRankTable(plain, 4))
    for (const mode of ['concat', 'shrink'] as const) {
      const f = fileOf((await merge(plain, recipe(mode, 'bf16'))).tensors)
      expect(verifyMergedLora(f, ones, recipe(mode, 'bf16'))).toEqual(verifyMergedLora(f, plain, recipe(mode, 'bf16')))
    }
  })
})

// ---------- the sum ----------

describe('with block strengths', () => {
  const inputs = (src: Dtype): MergeInput[] => [lora('a', A, 1, 0.8, src, BLOCKS_A), lora('b', B, 2, -0.6, src, BLOCKS_B)]

  it('the test LoRAs have the blocks the strengths name', () => {
    const blocks = (l: Layer[]): string[] => [...new Set([...parseLoraLayers(lora('x', l, 1, 1).header).layers.values()].map(blockOf))]
    expect(blocks(A)).toEqual(['text_encoder', 'input_blocks.4', 'middle_block', 'output_blocks.2'])
    expect(blocks(B)).toEqual(['input_blocks.4', 'input_blocks.5', 'middle_block', 'output_blocks.2', 'other'])
  })

  for (const src of ['BF16', 'F16', 'F32'] as const) {
    for (const dtype of ['bf16', 'fp16', 'fp32'] as const) {
      it(`exact: equals the direct sum of the scaled changes (${src} saved as ${dtype})`, async () => {
        const ins = inputs(src)
        const m = await merge(ins, recipe('concat', dtype))
        const f = fileOf(m.tensors)
        const got = deltas(f)
        const want = directSum(ins)
        expect([...got.keys()].sort()).toEqual([...want.keys()].sort())
        for (const [match, w] of want) {
          // The rounding is a share of the parts, not of their sum.
          const parts = ins.reduce((n, i) => n + size(directSum([i]).get(match) ?? new Float64Array(0)), 0)
          expect(size(minus(got.get(match)!, w)), match).toBeLessThanOrEqual(ROUNDING[dtype] * parts)
        }
        expect(size(got.get(OTHER)!)).toBe(0)
        // The ranks are those of a merge without block strengths, also where a strength is 0.
        expect(m.rank).toEqual((await merge(ins.map(({ blocks: _, ...i }) => i), recipe('concat', dtype))).rank)
        expect(verifyMergedLora(f, ins, recipe('concat', dtype))).toMatchObject({ ok: true })
      })

      it(`shrink: equals the direct sum at a rank that keeps all, and loses only what it says below (${src} saved as ${dtype})`, async () => {
        const ins = inputs(src)
        const want = directSum(ins)
        const all = deltas(fileOf((await merge(ins, recipe('shrink', dtype, 64))).tensors))
        for (const [match, w] of want) {
          const parts = ins.reduce((n, i) => n + size(directSum([i]).get(match) ?? new Float64Array(0)), 0)
          expect(size(minus(all.get(match)!, w)), match).toBeLessThanOrEqual(ROUNDING[dtype] * parts)
        }
        const m = await merge(ins, recipe('shrink', dtype, 4))
        const f = fileOf(m.tensors)
        const cut = deltas(f)
        // The kept share the merge reports is the one of the direct sum, and layers with nothing in them do not count.
        const kept = [...want].filter(([, w]) => size(w) > 0).map(([match, w]) => 1 - (size(minus(cut.get(match)!, w)) / size(w)) ** 2)
        expect(kept).toHaveLength(want.size - 1)
        expect(m.energyKept!.min).toBeCloseTo(Math.min(...kept), 2)
        expect(m.energyKept!.mean).toBeCloseTo(kept.reduce((a, b) => a + b, 0) / kept.length, 2)
        expect(m.energyKept!.min).toBeLessThan(0.98)
        expect(verifyMergedLora(f, ins, recipe('shrink', dtype, 4))).toMatchObject({ ok: true })
      })
    }
  }

  it('is the same as a weight when every block has it, and multiplies the weight', async () => {
    const every = (v: number): Blocks => ({ text_encoder: v, 'input_blocks.4': v, middle_block: v, 'output_blocks.2': v })
    for (const mode of ['concat', 'shrink'] as const) {
      const byBlocks = await merge([lora('a', A, 1, 2, 'F32', every(-0.25)), lora('b', B, 2, 1)], recipe(mode, 'fp32'))
      const byWeight = await merge([lora('a', A, 1, -0.5), lora('b', B, 2, 1)], recipe(mode, 'fp32'))
      expect(byBlocks.tensors.map((t) => t.data.equals(byWeight.tensors.find((x) => x.key === t.key)!.data))).toEqual(byBlocks.tensors.map(() => true))
    }
  })

  it('a layer at 0 becomes one zero term when it is cut, and does not count in the kept share or the rank table', async () => {
    const wide: Layer[] = [
      { base: 'diffusion_model.double_blocks.0.a', out: 20, inn: 24, rank: 10 },
      { base: 'diffusion_model.double_blocks.1.a', out: 20, inn: 24, rank: 10 }
    ]
    const zero = lora('a', wide, 5, 1, 'F32', { 'double_blocks.1': 0 })
    const alone = lora('a', wide.slice(0, 1), 5, 1)
    const cut = await merge([zero], recipe('shrink', 'fp32', 4))
    expect(cut.rank).toEqual({ min: 1, max: 4 })
    expect(cut.energyKept).toEqual((await merge([alone], recipe('shrink', 'fp32', 4))).energyKept)
    expect(cut.energyKept!.mean).toBeLessThan(0.99)
    const [table, tableAlone] = [await computeRankTable([zero], 4), await computeRankTable([alone], 4)]
    expect(table.rows).toEqual(tableAlone.rows)
    expect(table.layers).toBe(2)
    expect(table.rows.find((r) => r.rank === 4)!.mean).toBeCloseTo(cut.energyKept!.mean, 12)
    // Nothing left at all: nothing was lost either.
    const nothing = lora('a', wide, 5, 1, 'F32', { 'double_blocks.0': 0, 'double_blocks.1': 0 })
    expect((await merge([nothing], recipe('shrink', 'fp32', 4))).energyKept).toEqual({ mean: 1, min: 1 })
    expect((await computeRankTable([nothing], 4)).rows.every((r) => r.mean === 1 && r.min === 1)).toBe(true)
  })

  it('the rank table gives the share a shrink with the same strengths reports', async () => {
    const ins = inputs('F32')
    const table = await computeRankTable(ins, 4)
    const m = await merge(ins, recipe('shrink', 'fp32', 4))
    const row = table.rows.find((r) => r.rank === 4)!
    expect(row.mean).toBeCloseTo(m.energyKept!.mean, 9)
    expect(row.min).toBeCloseTo(m.energyKept!.min, 9)
    expect(row.mean).not.toBeCloseTo((await computeRankTable(ins.map(({ blocks: _, ...i }) => i), 4)).rows.find((r) => r.rank === 4)!.mean, 4)
  })

  it('refuses strengths that are not valid', async () => {
    for (const bad of [{ middle_block: NaN }, { middle_block: 11 }, { 'Bad key': 0 }, JSON.parse('{"__proto__": 0}') as Blocks]) {
      await expect(merge([lora('a', A, 1, 1, 'F32', bad), lora('b', B, 2, 1)], recipe('concat', 'fp32'))).rejects.toThrow(/^a: The (block )?strength/)
      await expect(computeRankTable([lora('a', A, 1, 1, 'F32', bad)], 4)).rejects.toThrow(/^a: The (block )?strength/)
    }
  })
})

// ---------- one LoRA kept at every rank ----------

describe('one LoRA in Keep every rank', () => {
  const check = (blocks?: Blocks, mode: LoraMergeMode = 'concat', rank = 4, weight = 1) => {
    const a = lora('a', A, 1, weight)
    return checkLoraMerge([describeMergeInput('a', a.header, null)], [a.header], { mode, rank, dtype: 'source', weights: [weight], blocks: [blocks] })
  }
  it('is allowed only when a strength changes one of its layers', async () => {
    expect(check({ middle_block: 0.5 }).problems).toEqual([])
    for (const same of [undefined, {}, { middle_block: 1 }, { 'double_blocks.3': 0 }] as Array<Blocks | undefined>) expect(check(same).problems).toEqual([ONE_LORA_EXACT_PROBLEM])
    await expect(merge([lora('a', A, 1, 1, 'F32', { 'double_blocks.3': 0 })], recipe('concat', 'fp32'))).rejects.toThrow(ONE_LORA_EXACT_PROBLEM)
  })
  it('saves the LoRA with the other strengths', async () => {
    const ins = [lora('a', A, 1, 1, 'BF16', { middle_block: 0.5, 'output_blocks.2': 0 })]
    const m = await merge(ins, recipe('concat', 'source'))
    const f = fileOf(m.tensors)
    const got = deltas(f)
    for (const [match, w] of directSum(ins)) expect(size(minus(got.get(match)!, w))).toBeLessThanOrEqual(ROUNDING.bf16 * size(w))
    expect(verifyMergedLora(f, ins, recipe('concat', 'source'))).toMatchObject({ ok: true })
  })
  it('the check lists the blocks and says what is odd', () => {
    const c = check({ middle_block: 0.5, 'double_blocks.3': 0 })
    expect(c.blocks).toEqual([
      { key: 'text_encoder', label: 'Text encoder', layers: 1, inputs: [0] },
      { key: 'input_blocks.4', label: 'Input blocks 4', layers: 2, inputs: [0] },
      { key: 'middle_block', label: 'Middle block', layers: 1, inputs: [0] },
      { key: 'output_blocks.2', label: 'Output blocks 2', layers: 1, inputs: [0] }
    ])
    expect(c.warnings).toEqual(['a has a strength for a block it does not change (double_blocks.3); it has no effect.'])
    expect(check({ 'x_blocks.1': 0, 'x_blocks.2': 0, 'x_blocks.3': 0, 'x_blocks.4': 0, middle_block: 2 }).warnings).toEqual([
      'a has strengths for 4 blocks it does not change (x_blocks.1, x_blocks.2, x_blocks.3, and more); they have no effect.'
    ])
    expect(check({ text_encoder: 0, 'input_blocks.4': 0, middle_block: 0, 'output_blocks.2': 0 }).warnings).toEqual(['a has every block at strength 0, so it adds nothing to the result.'])
    expect(check({ middle_block: NaN }).problems[0]).toBe('a: The strength of the block middle_block must be a number from -10 to 10.')
    // A shrink to a rank it already has: with other strengths it is not "only another precision".
    expect(check({ middle_block: 0.5 }, 'shrink', 64).warnings).toEqual(["Rank 64 is not below the LoRA's rank 8: the file keeps every rank and only its strengths change."])
    expect(check({}, 'shrink', 64).warnings).toEqual(["Rank 64 is not below the LoRA's rank 8: the file only changes precision."])
  })
  it('lists the blocks of two LoRAs with the inputs that have them', () => {
    const [a, b] = [lora('a', A, 1, 1), lora('b', B, 2, 1)]
    const c = checkLoraMerge([describeMergeInput('a', a.header, null), describeMergeInput('b', b.header, null)], [a.header, b.header], { mode: 'concat', rank: 4, dtype: 'source' })
    expect(c.blocks!.map((x) => [x.key, x.layers, x.inputs])).toEqual([
      ['text_encoder', 1, [0]],
      ['input_blocks.4', 2, [0, 1]],
      ['input_blocks.5', 1, [1]],
      ['middle_block', 1, [0, 1]],
      ['output_blocks.2', 1, [0, 1]],
      ['other', 1, [1]]
    ])
  })
})

// ---------- the check after saving ----------

describe('the check after saving', () => {
  /** 57 blocks with several layers each: the evenly spaced 16 layers miss most of them. */
  const big = (rank: number): Layer[] =>
    Array.from({ length: 57 }, (_, b) => b).flatMap((b) =>
      ['x', 'y', 'z'].map((n) => ({ base: `diffusion_model.${b < 19 ? `double_blocks.${b}` : `single_blocks.${b - 19}`}.${n}`, out: 24, inn: 40, rank, alpha: rank / 2 }))
    )
  const keys = Array.from({ length: 57 }, (_, b) => (b < 19 ? `double_blocks.${b}` : `single_blocks.${b - 19}`))

  for (const mode of ['concat', 'shrink'] as const) {
    for (const dtype of ['bf16', 'fp16', 'fp32'] as const) {
      it(`finds one wrong strength in any block (${mode}, ${dtype})`, async () => {
        const r = recipe(mode, dtype, 5)
        const asked: Blocks = Object.fromEntries(keys.map((k, i) => [k, [0.5, -1, 0, 1.3][i % 4]]))
        const two = (blocks: Blocks): MergeInput[] => [lora('a', big(4), 1, 1, 'BF16', blocks), lora('b', big(6), 2, 0.7, 'BF16')]
        const right = await merge(two(asked), r)
        const ok = verifyMergedLora(fileOf(right.tensors), two(asked), r)
        expect(ok).toMatchObject({ ok: true })
        expect(ok.checkedModules).toBeGreaterThanOrEqual(57)
        for (const [i, k] of keys.entries()) {
          if (i % 5 !== 0 && i < 50) continue
          for (const wrong of [asked[k] === 0 ? 0.2 : 0, asked[k] + 0.5]) {
            // The saved file has the wrong strength in the layers of this one block.
            const file = await merge(two({ ...asked, [k]: wrong }), r)
            const v = verifyMergedLora(fileOf(file.tensors), two(asked), r)
            expect(v.ok, `${k}: ${wrong} instead of ${asked[k]}`).toBe(false)
            expect(v.message).toMatch(mode === 'concat' ? /more than rounding explains/ : /differs from the weighted sum by \d+\.\d% more than the lower rank explains/)
          }
        }
      }, 60_000)
    }
  }

  it('finds strengths that were lost, and strengths nobody asked for', async () => {
    for (const mode of ['concat', 'shrink'] as const) {
      const r = recipe(mode, 'bf16', 3)
      const ins = (blocks?: Blocks): MergeInput[] => [lora('a', A, 1, 1, 'BF16', blocks), lora('b', B, 2, 1, 'BF16')]
      const lost = fileOf((await merge(ins(), r)).tensors)
      expect(verifyMergedLora(lost, ins(BLOCKS_A), r).ok).toBe(false)
      if (mode === 'concat') expect(verifyMergedLora(fileOf((await merge(ins(BLOCKS_A), r)).tensors), ins(), r).ok).toBe(false)
    }
  })

  it('a block at 0 must be saved as nothing, however small it is', async () => {
    const tiny = A.map((l) => ({ ...l, size: 1e-6 }))
    for (const mode of ['concat', 'shrink'] as const) {
      const r = recipe(mode, 'fp32', 3)
      const zero = [lora('a', tiny, 1, 1, 'F32', { text_encoder: 0, middle_block: 0.5 })]
      const full = [lora('a', tiny, 1, 1, 'F32', { middle_block: 0.5 })]
      expect(verifyMergedLora(fileOf((await merge(zero, r)).tensors), zero, r)).toMatchObject({ ok: true })
      expect(verifyMergedLora(fileOf((await merge(full, r)).tensors), zero, r).ok).toBe(false)
    }
  })

  it('looks at a trained layer of a block, not at one that is all zeros', async () => {
    const layers: Layer[] = Array.from({ length: 40 }, (_, i) => ({ base: `diffusion_model.blocks.${i >> 1}.${i % 2 ? 'b' : 'a'}`, out: 8, inn: 9, rank: 2, size: i % 2 ? 0.1 : 0 }))
    const r = recipe('concat', 'fp32')
    const ins = (v: number): MergeInput[] => [lora('a', layers, 3, 1, 'F32', { 'blocks.7': v })]
    expect(verifyMergedLora(fileOf((await merge(ins(2), r)).tensors), ins(0.5), r).ok).toBe(false)
  })

  it('does not take the rounding of two LoRAs that cancel each other for a fault', async () => {
    for (const mode of ['concat', 'shrink'] as const) {
      for (const dtype of ['bf16', 'fp16', 'fp32'] as const) {
        const near = lora('b', A, 1, 1, 'F32', { text_encoder: -0.999, 'input_blocks.4': -0.999, middle_block: -1 })
        const ins = [lora('a', A, 1, 1), near]
        const r = recipe(mode, dtype, 3)
        expect(verifyMergedLora(fileOf((await merge(ins, r)).tensors), ins, r), `${mode} ${dtype}`).toMatchObject({ ok: true })
      }
    }
  })

  it('passes right files of many shapes', async () => {
    for (let seed = 1; seed <= 12; seed++) {
      const r = rng(seed)
      const pick = (): Blocks => Object.fromEntries([...Object.keys(BLOCKS_A), 'input_blocks.5', 'other'].map((k) => [k, Math.round((r() * 6 - 3) * 100) / 100]))
      const ins = [lora('a', A, seed, r() * 2 - 1, 'BF16', pick()), lora('b', B, seed + 50, r() * 2 - 1, 'F16', pick())]
      for (const mode of ['concat', 'shrink'] as const) {
        for (const dtype of ['bf16', 'fp16', 'fp32'] as const) {
          const rec = recipe(mode, dtype, 1 + (seed % 7))
          expect(verifyMergedLora(fileOf((await merge(ins, rec)).tensors), ins, rec), `${seed} ${mode} ${dtype}`).toMatchObject({ ok: true })
        }
      }
    }
  })
})

// ---------- service and worker ----------

const handle = <M,>(m: M): WorkerHandle<M> => ({ terminate: () => undefined, done: Promise.resolve(m), exited: Promise.resolve() })
const done = (metadata: Record<string, string> = {}): LoraWorkerDone => ({
  type: 'done', sizeBytes: 1, modules: 1, rank: { min: 1, max: 1 }, energyKept: null, verify: { ok: true, message: 'ok' }, metadata
})
function service() {
  const sent: LoraWorkerRequest[] = []
  const tables: RankTableWorkerRequest[] = []
  const written: string[] = []
  const headers: Record<string, SafetensorsHeader> = { 'a.safetensors': lora('a', A, 1, 1).header, 'b.safetensors': lora('b', B, 2, 1).header }
  const svc = new LoraMergeService({
    settings: () => ({ ...DEFAULT_SETTINGS.ownServer, baseDir: 'C:\\base' }),
    appVersion: '1.0.0',
    readHeader: async (p) => headers[p.split('\\').pop()!],
    runWorker: (req) => (sent.push(req), handle<LoraWorkerMessage>(done())),
    runRankTableWorker: (req) => (tables.push(req), handle<RankTableWorkerMessage>({ type: 'tableDone', table: { rows: [], layers: 0, maxRank: 1 } })),
    writeText: async (_p, t) => void written.push(t),
    moveFile: async () => ({ path: 'C:\\models\\loras\\merged\\m.safetensors', sidecar: null, sourceKept: null, sidecarKept: null, leftover: null }) as never,
    unlinkFile: async () => undefined,
    removeDir: async () => undefined,
    makeDir: async () => undefined
  })
  const finished = async (r: LoraMergeRecipe) => {
    const job = await svc.start(r)
    await vi.waitFor(() => expect(svc.jobs().find((j) => j.id === job.id)!.status).toMatch(/done|error/))
    await vi.waitFor(() => expect(svc.isBusy()).toBe(false))
    return svc.jobs().find((j) => j.id === job.id)!
  }
  return { svc, sent, tables, written, finished }
}

describe('the service hands the block strengths on', () => {
  const two = (a?: unknown, b?: unknown): LoraMergeRecipe => ({
    ...recipe('concat', 'fp32'),
    inputs: [
      { name: 'a.safetensors', weight: 1, ...(a === undefined ? {} : { blocks: a as Blocks }) },
      { name: 'b.safetensors', weight: 0.5, ...(b === undefined ? {} : { blocks: b as Blocks }) }
    ]
  })

  it('start: into the job, the worker request and the saved recipe, without the ones at 1', async () => {
    const { finished, sent, written } = service()
    const job = await finished(two({ 'output_blocks.2': 0, middle_block: 1, 'input_blocks.4': -2 }, { other: 1 }))
    expect(job.status).toBe('done')
    const blocks = { 'input_blocks.4': -2, 'output_blocks.2': 0 }
    expect(job.recipe.inputs).toStrictEqual([{ name: 'a.safetensors', weight: 1, blocks }, { name: 'b.safetensors', weight: 0.5 }])
    expect(sent[0].inputs.map((i) => i.blocks)).toEqual([blocks, undefined])
    expect(sent[0].recipe).toEqual(job.recipe)
    expect(JSON.parse(written[0]).recipe.inputs[0].blocks).toEqual(blocks)
  })

  it('start: a recipe without strengths, or with all at 1, is saved as before', async () => {
    for (const r of [two(), two({}, { middle_block: 1 })]) {
      const { finished, sent } = service()
      const job = await finished(r)
      const plain = '{"inputs":[{"name":"a.safetensors","weight":1},{"name":"b.safetensors","weight":0.5}],"mode":"concat","rank":4,"dtype":"fp32","outputName":"m"}'
      expect(JSON.stringify(job.recipe)).toBe(plain)
      expect(JSON.stringify(sent[0].recipe)).toBe(plain)
      expect(sent[0].inputs.some((i) => 'blocks' in i)).toBe(false)
    }
  })

  it('start: one LoRA is kept at every rank only with a strength that changes it', async () => {
    const one = (blocks?: Blocks): LoraMergeRecipe => ({ ...recipe('concat', 'fp32'), inputs: [{ name: 'a.safetensors', weight: 1, ...(blocks ? { blocks } : {}) }] })
    expect((await service().finished(one({ middle_block: 0.5 }))).status).toBe('done')
    for (const b of [undefined, {}, { middle_block: 1 }, { 'double_blocks.1': 0 }] as Array<Blocks | undefined>) await expect(service().svc.start(one(b))).rejects.toThrow(ONE_LORA_EXACT_PROBLEM)
  })

  it('start, rank table and check refuse strengths that are not valid', async () => {
    const many = Object.fromEntries(Array.from({ length: 1001 }, (_, i) => [`blocks.${i}`, 0]))
    for (const bad of ['x', [1], { middle_block: '0' }, { middle_block: null }, { middle_block: Infinity }, { middle_block: -10.5 }, { constructor: 0 }, JSON.parse('{"__proto__": 0}'), { 'a b': 0 }, many]) {
      await expect(service().svc.start(two(undefined, bad))).rejects.toThrow(/^b\.safetensors: .*(strength|block)/)
      await expect(service().svc.rankTable({ id: 'x', names: ['a.safetensors', 'b.safetensors'], weights: [1, 1], blocks: [null, bad], rank: 4 })).rejects.toThrow(/^b\.safetensors: /)
      const c = await service().svc.inspect({ names: ['a.safetensors', 'b.safetensors'], weights: [1, 1], blocks: [null, bad], mode: 'concat', rank: 4, dtype: 'source' })
      expect(c.problems).toHaveLength(1)
      expect(c.problems[0]).toMatch(/^b\.safetensors: /)
    }
    await expect(service().svc.rankTable({ id: 'x', names: ['a.safetensors'], weights: [1], blocks: [], rank: 4 })).rejects.toThrow('The block strengths must be given for every LoRA.')
  })

  it('rank table and check: the strengths reach the worker and the check', async () => {
    const { svc, tables } = service()
    await svc.rankTable({ id: 'x', names: ['a.safetensors', 'b.safetensors'], weights: [1, 0.5], blocks: [null, { middle_block: 0, other: 1 }], rank: 4 })
    expect(tables[0].inputs.map((i) => i.blocks)).toEqual([undefined, { middle_block: 0 }])
    await svc.rankTable({ id: 'y', names: ['a.safetensors'], weights: [1], rank: 4 })
    expect(tables[1].inputs.some((i) => 'blocks' in i)).toBe(false)
    const c = await svc.inspect({ names: ['a.safetensors'], weights: [1], blocks: [{ middle_block: 0 }], mode: 'concat', rank: 4, dtype: 'source' })
    expect(c.problems).toEqual([])
    expect(c.blocks!.map((b) => b.key)).toContain('middle_block')
  })
})

describe('the real worker', () => {
  let dir = ''
  const at = (n: string): string => join(dir, n)
  beforeAll(async () => {
    dir = mkdtempSync(join(tmpdir(), 'rulz-lora-blocks-'))
    bundleWorker('src/main/loras/worker.ts', at('worker.cjs'))
    await writeSafetensors(at('a.safetensors'), tensorsOf(A, 1, 'BF16'), {})
    await writeSafetensors(at('b.safetensors'), tensorsOf(B, 2, 'BF16'), {})
  }, 60_000)
  afterAll(() => rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }))

  const run = <M extends { type: string }>(data: object): Promise<M> =>
    new Promise((resolve, reject) => {
      const w = new Worker(at('worker.cjs'), { workerData: { ...data, workerPath: at('worker.cjs') } })
      w.on('message', (m: M) => m.type !== 'progress' && resolve(m))
      w.on('error', reject)
    })
  const given = [
    { name: 'a.safetensors', weight: 0.8, blocks: BLOCKS_A },
    { name: 'b.safetensors', weight: -0.6, blocks: BLOCKS_B }
  ]
  const withPaths = (list: Array<{ name: string; weight: number; blocks?: Blocks }>) => list.map((i) => ({ ...i, path: at(i.name) }))

  for (const [mode, helpers] of [['concat', 0], ['shrink', 0], ['shrink', 2]] as const) {
    it(`merges with the strengths (${mode}, ${helpers} helper threads)`, async () => {
      const r = { ...recipe(mode, 'fp32', 4), inputs: given }
      const out = at(`${mode}-${helpers}.safetensors`)
      const m = await run<LoraWorkerDone>({ inputs: withPaths(given), recipe: r, outPath: out, appVersion: '1.0.0', inputHeaderSha256: [null, null], helpers })
      expect(m).toMatchObject({ type: 'done', verify: { ok: true } })
      expect(m.helperLayers).toBe(helpers ? 7 : 0)
      expect(JSON.parse(m.metadata.rulz_model_merger).recipe.inputs).toEqual(given)
      const want = await merge([lora('a', A, 1, 0.8, 'BF16', BLOCKS_A), lora('b', B, 2, -0.6, 'BF16', BLOCKS_B)], r)
      const saved = await readSafetensorsFile(out)
      const same = (key: string): boolean => {
        const [s, e] = saved.header.tensors[key].offsets
        return saved.data.subarray(s, e).equals(want.tensors.find((t) => t.key === key)!.data)
      }
      expect(want.tensors.filter((t) => !same(t.key)).map((t) => t.key)).toEqual([])
      // An empty layer that a helper worked out does not count either.
      expect(m.energyKept).toEqual(want.energyKept)
    }, 60_000)

    it(`the check notices strengths that got lost on the way to the merge (${mode}, ${helpers} helper threads)`, async () => {
      const r = { ...recipe(mode, 'fp32', 4), inputs: given }
      const lost = given.map(({ blocks: _, ...i }) => i)
      const m = await run<LoraWorkerDone>({ inputs: withPaths(lost), recipe: r, outPath: at(`lost-${mode}-${helpers}.safetensors`), appVersion: '1.0.0', inputHeaderSha256: [null, null], helpers })
      expect(m).toMatchObject({ type: 'done', verify: { ok: false } })
    }, 60_000)
  }

  it('makes the rank table with the strengths, with and without helper threads', async () => {
    const want = await computeRankTable([lora('a', A, 1, 0.8, 'BF16', BLOCKS_A), lora('b', B, 2, -0.6, 'BF16', BLOCKS_B)], 4)
    for (const helpers of [0, 2]) {
      const m = await run<Extract<RankTableWorkerMessage, { type: 'tableDone' }>>({ kind: 'rankTable', inputs: withPaths(given), rank: 4, helpers })
      expect(m.table).toEqual(want)
      expect(m.helperLayers).toBe(helpers ? 7 : 0)
    }
  }, 60_000)
})

describe('the check of LoRAs with a very low rank', () => {
  const ONE: Layer[] = [MID, DOWN5, OTHER].map((base) => ({ base, out: 6, inn: 8, rank: 1 }))

  it('does not call the rounding of a good file a fault when a test vector happens to miss a layer', async () => {
    for (let seed = 0; seed < 400; seed++) {
      const ins = [lora('a', ONE, seed, 0.8), lora('b', ONE.slice(0, 1), seed + 5000, -0.6)]
      const f = fileOf((await mergeLoras(ins, recipe('concat', 'bf16'), {})).tensors)
      expect(verifyMergedLora(f, ins, recipe('concat', 'bf16')), `seed ${seed}`).toMatchObject({ ok: true })
    }
  })

  it('still finds a layer with the wrong strength', async () => {
    for (let seed = 0; seed < 100; seed++) {
      const ins = [lora('a', ONE, seed, 0.8), lora('b', ONE.slice(0, 1), seed + 5000, -0.6)]
      const wrong = [{ ...ins[0], weight: 0.7 }, ins[1]]
      const f = fileOf((await mergeLoras(wrong, recipe('concat', 'bf16'), {})).tensors)
      expect(verifyMergedLora(f, ins, recipe('concat', 'bf16')), `seed ${seed}`).toMatchObject({ ok: false })
    }
  })
})
