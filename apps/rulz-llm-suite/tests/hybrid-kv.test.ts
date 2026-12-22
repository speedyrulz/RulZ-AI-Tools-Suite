// The memory estimate of hybrid models (Qwen4, Qwen3.5, Qwen3-Next): only some layers have a KV cache, and Qwen4 keeps a
// large table in RAM. The Qwen4 figures are those of a real load, with the layer sizes rounded.
import { describe, expect, it } from 'vitest'
import { calibrate, type VramSample } from '@shared/calibration'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { LoadConfig, ModelEntry } from '@shared/types'
import { estimateMemory, kvCacheBytes, planFill, type FreeMemory } from '../src/main/models/estimate'
import { toGgufInfo } from '../src/main/models/gguf'

const M = 2 ** 20
const every4th = (n: number): boolean[] => Array.from({ length: n }, (_, l) => (l + 1) % 4 !== 0)
const info = (arch: string, over: Record<string, unknown> = {}, sizes?: Record<string, number | number[]>) => {
  const own = { block_count: 40, context_length: 1048576, embedding_length: 2048, 'attention.head_count': 16, 'attention.head_count_kv': 2, 'attention.key_length': 256, 'attention.value_length': 256, ...over }
  return toGgufInfo({ 'general.architecture': arch, ...Object.fromEntries(Object.entries(own).map(([k, v]) => [`${arch}.${k}`, v])) }, 'm.gguf', false, undefined, sizes)
}
const qwen4Keys = {
  'attention.recurrent_layers': every4th(40),
  'attention.indexer.key_length': 128,
  'attention.compress_ratios': every4th(40).map((r) => (r ? 0 : 4))
}
const TABLE = 20752 * M
const sizes = { 'blk.#.ffn_up_exps.weight': Array.from({ length: 40 }, () => 348.5 * M), 'output.weight': 402 * M, 'token_embd.weight': 398 * M, 'per_layer_token_embd.weight': TABLE }
const qwen4: ModelEntry = { id: 'q4', name: 'q4', folder: '', path: 'q4.gguf', files: ['q4.gguf'], sizeBytes: 40 * 348.5 * M + 800 * M + TABLE, info: info('qwen4exp', qwen4Keys, sizes), modifiedAt: 0 }
const cfg = (over: Partial<LoadConfig> = {}): LoadConfig => ({
  ...DEFAULT_LOAD_CONFIG, splitMode: 'fill', mainGpu: 0, contextLength: 262144, cacheTypeK: 'q8_0', cacheTypeV: 'q8_0', overrideTensors: 'per_layer_token_embd=CPU', useDraft: false, ...over
})
const gpus = [{ index: 0, name: '5060 Ti', freeBytes: 16311 * M, totalBytes: 16311 * M }, { index: 1, name: '4060 Ti', freeBytes: 14643 * M, totalBytes: 16380 * M }]
const free: FreeMemory = { vramBytes: 30954 * M, ramBytes: 64 * 2 ** 30, gpus }
const onGpus = (c: LoadConfig, m = qwen4): number[] => estimateMemory(m, c, free).perGpu.map((g) => g.bytes / M)

describe('which layers have a KV cache', () => {
  it('reads the list in the file', () => {
    expect(info('qwen4exp', qwen4Keys).recurrentLayers).toEqual(every4th(40))
    expect(info('qwen4exp', qwen4Keys).indexerCacheLength).toBe(256)
  })
  it('uses the interval without a list, and keeps the built-in MTP layer as a full one', () => {
    expect(info('qwen35moe', { block_count: 41, nextn_predict_layers: 1 }).recurrentLayers).toEqual([...every4th(40), false])
    expect(info('clover_moe', { full_attention_interval: 4 }).recurrentLayers).toEqual(every4th(40))
    expect(info('zonos3', { full_attention_interval: 2 }).recurrentLayers?.slice(0, 4)).toEqual([true, false, true, false])
    expect(info('qwen35').indexerCacheLength).toBeUndefined()
  })
  it('leaves other models alone, whatever keys they carry', () => {
    expect(info('llama', { full_attention_interval: 4 }).recurrentLayers).toBeUndefined()
    expect(info('zonos3').recurrentLayers).toBeUndefined()
    expect(info('qwen35', { full_attention_interval: 1 }).recurrentLayers).toBeUndefined()
  })
  it('does not count the linear layers twice when the KV heads are listed per layer', () => {
    expect(info('qwen35', { 'attention.head_count_kv': every4th(40).map((r) => (r ? 0 : 2)) }).headCountKv).toBe(2)
  })
})

describe('the estimate of a hybrid model', () => {
  it('counts the KV cache of the full-attention layers, the index, and the fixed state of the others per slot', () => {
    // 10 layers x 262144 tokens x (2 heads x (256 + 256) + 256 index) elements of 34/32 bytes.
    const kv = 10 * 262144 * 1280 * (34 / 32)
    expect(kvCacheBytes(qwen4, cfg({ parallel: 1 }), 262144)).toBe(kv + 30 * M)
    expect(kvCacheBytes(qwen4, cfg({ parallel: 4 }), 262144)).toBe(kv + 120 * M)
  })
  it('is close to a real Qwen4 load (23 and 18 layers: 10576 and 8908 MiB)', () => {
    const c = cfg()
    const plan = { ...planFill(qwen4, c, free)!, counts: [23, 18], tensorSplit: '23,18' }
    const got = estimateMemory(qwen4, c, free, 0, 'yes', plan).perGpu.map((g) => g.bytes / M)
    expect(Math.abs(got[0] - 10576)).toBeLessThan(300)
    expect(Math.abs(got[1] - 8908)).toBeLessThan(300)
  })
  it('fills the first GPU up to its margin instead of stopping at 23 layers', () => {
    const plan = planFill(qwen4, cfg(), free)!
    expect(plan.counts[0]).toBeGreaterThanOrEqual(33)
    expect(plan.cpuLayers).toBe(0)
    const [first] = onGpus(cfg())
    expect(first).toBeLessThanOrEqual(16311 * 0.95)
    expect(first).toBeGreaterThan(16311 * 0.88)
  })
  it('counts the 3% extra only for what an override leaves on the GPUs', () => {
    const c = cfg({ splitMode: 'custom', tensorSplit: '1,1', contextLength: 8192 })
    const less = { ...qwen4, sizeBytes: qwen4.sizeBytes - TABLE, info: { ...qwen4.info!, tensorSizes: { ...sizes, 'per_layer_token_embd.weight': 0 } } }
    expect(onGpus(c)[0]).toBeCloseTo(onGpus(c, less)[0], 3)
  })
  it('plans the same without a rule for the table, which llama.cpp keeps in RAM by itself', () => {
    for (const moeCache of [false, true])
      for (const gpuLayers of ['auto', 'all'] as const) {
        const c = cfg({ moeCache, gpuLayers })
        expect(planFill(qwen4, { ...c, overrideTensors: '' }, free)).toEqual(planFill(qwen4, c, free))
        expect(onGpus({ ...c, overrideTensors: '' })).toEqual(onGpus(c))
      }
    expect(planFill(qwen4, cfg({ overrideTensors: '' }), free)!.counts[0]).toBeGreaterThanOrEqual(33)
  })
  it('counts the context of an MTP draft, not on the CPU', () => {
    const drafted = { ...qwen4, draft: { kind: 'mtp', path: 'd.gguf', sizeBytes: 1145 * M } } as ModelEntry
    const c = cfg({ splitMode: 'single' })
    const plain = onGpus(c, drafted)[0]
    expect(onGpus({ ...c, useDraft: true, draftCacheTypeK: 'q8_0', draftCacheTypeV: 'q8_0' }, drafted)[0] - plain).toBeCloseTo(1145 + 600 + 340, 0)
    expect(onGpus({ ...c, useDraft: true, draftGpu: 'cpu' }, drafted)[0]).toBeCloseTo(plain, 3)
    // A built-in draft: its layer is one of the model's, and it cannot be kept on the CPU.
    const builtIn = { ...qwen4, draft: { kind: 'mtp', path: '', sizeBytes: 0, builtIn: true } } as ModelEntry
    expect(onGpus({ ...c, useDraft: true, draftGpu: 'cpu' }, builtIn)[0] - plain).toBeCloseTo(600, 3)
  })
})

describe('corrections from benchmarks', () => {
  const c = cfg({ splitMode: 'single', gpuLayers: 'all' })
  const sample = (version?: number): VramSample => ({
    modelId: 'q4', modelSize: qwen4.sizeBytes, build: 'b1', config: { ...c, contextLength: 131072 }, date: 1, promptTokens: 2048,
    gpus: gpus.map((g) => ({ index: g.index, name: g.name, peakMiB: g.index ? 0 : 15000 })),
    raw: { ...(version ? { version } : {}), gpuBytes: 22000 * M, totalBytes: 42000 * M, verdict: 'tight', cpuExpertBytes: 0, perGpu: [{ index: 0, bytes: 22000 * M }] }
  })
  it('leaves out differences from the old estimate, which was too high', () => {
    const raw = estimateMemory(qwen4, c, free)
    expect(calibrate(raw, c, qwen4, [sample()], gpus, 'b1')).toBe(raw)
    expect(calibrate(raw, c, qwen4, [sample(3)], gpus, 'b1').calibration?.kind).toBe('corrected')
    // Version 2 still counted the per-layer embedding table; without one in the file it was right.
    expect(calibrate(raw, c, qwen4, [sample(2)], gpus, 'b1')).toBe(raw)
    const { 'per_layer_token_embd.weight': _, ...rest } = sizes
    const noTable = { ...qwen4, info: { ...qwen4.info!, tensorSizes: rest } }
    expect(calibrate(raw, c, noTable, [sample(2)], gpus, 'b1').calibration?.kind).toBe('corrected')
  })
  it('still uses a measurement of the very same settings', () => {
    const raw = estimateMemory(qwen4, c, free)
    expect(calibrate(raw, c, qwen4, [{ ...sample(), config: c }], gpus, 'b1').calibration?.kind).toBe('measured')
  })
})
