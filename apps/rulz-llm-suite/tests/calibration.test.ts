import { describe, expect, it } from 'vitest'
import { calibrate, samplesFromRuns, type VramSample } from '../src/shared/calibration'
import type { BenchmarkRun } from '../src/shared/benchmark'
import type { LoadConfig, MemoryEstimate, ModelEntry } from '../src/shared/types'

const M = 1048576
const cfg = { contextLength: 65536, gpuLayers: 'all', cpuMoe: 'off', splitMode: 'single', mainGpu: 0,
  cacheTypeK: 'f16', cacheTypeV: 'f16', batchSize: null, ubatchSize: null, adapters: [], sampling: {} } as unknown as LoadConfig
const model = { id: 'inkling', sizeBytes: 1e9 } as ModelEntry
const gpus = [{ index: 0, name: 'GPU', freeBytes: 14725 * M }, { index: 1, name: 'unused', freeBytes: 10000 * M }]
const raw: MemoryEstimate = { gpuBytes: 21252 * M, totalBytes: 21252 * M, weightsBytes: 1e9, kvBytes: 0,
  overheadBytes: 0, contextLength: 65536, freeVramBytes: gpus[0].freeBytes, freeRamBytes: 20e9,
  verdict: 'tight', cpuExpertBytes: 0, adapterBytes: 0,
  perGpu: [{ ...gpus[0], totalBytes: 24000 * M, share: 1, bytes: 21252 * M }] }
function sample(estimate: number, measured: number, cache = 'f16', date = 1): VramSample {
  return { modelId: model.id, modelSize: model.sizeBytes, build: '12827', config: { ...cfg, cacheTypeK: cache, cacheTypeV: cache } as LoadConfig,
    raw: { gpuBytes: estimate * M, totalBytes: estimate * M, verdict: 'tight', cpuExpertBytes: 0, perGpu: [{ index: 0, bytes: estimate * M }] },
    gpus: [{ index: 0, name: 'GPU', peakMiB: measured }, { index: 1, name: 'unused', peakMiB: 297 }], date, promptTokens: 2048 }
}
const apply = (samples: VramSample[], config = cfg, estimate = raw, devices = gpus, build = '12827') =>
  calibrate(estimate, config, model, samples, devices, build)

describe('benchmark calibration', () => {
  it('uses the highest exact measurement, ignores unused GPU noise, and changes tight to fits', () => {
    const result = apply([sample(21252, 13983, 'f16', 2), sample(21252, 14280, 'f16', 1)])
    expect(result.gpuBytes).toBe(14280 * M)
    expect(result.verdict).toBe('tight')
    expect(apply([sample(21252, 13983)]).verdict).toBe('fits')
  })
  it('regresses the Inkling offsets across cache types', () => {
    const rows = [sample(21252, 14030, 'bf16'), sample(20180, 13031, 'q8_0'), sample(19822, 12742, 'q5_1'), sample(19751, 12718, 'q5_0')]
    const result = apply(rows)
    expect(result.gpuBytes / M).toBe(21252 - 7033)
    expect(result.verdict).toBe('tight')
    expect(apply([sample(21252, 13983)]).verdict).toBe('fits')
  })
  it('rejects a changed file or GPU and returns the original object without evidence', () => {
    expect(apply([])).toBe(raw)
    expect(apply([{ ...sample(21252, 14000), modelSize: 2 }])).toBe(raw)
    expect(apply([sample(21252, 14000)], cfg, raw, [{ ...gpus[0], name: 'different' }, gpus[1]])).toBe(raw)
  })
  it('uses runs saved before the model size was recorded', () => {
    const old = { ...sample(21252, 13983) }
    delete old.modelSize
    delete old.raw.perGpu
    const result = apply([old])
    expect(result.calibration?.kind).toBe('measured')
    expect(result.verdict).toBe('fits')
  })
  it('builds samples from saved runs without the newer fields', () => {
    const run = { id: 'r', modelId: model.id, modelName: 'm', label: '', startedAt: 1, status: 'done', engineVersion: '12827',
      base: cfg, axes: [], prompt: { promptTokens: 2048, genTokens: 128, repeats: 2 }, skipLikelyOom: false,
      results: [{ combo: {}, status: 'ok', peakVramMiB: 14280, perGpu: [{ index: 0, name: 'GPU', peakMiB: 13983 }, { index: 1, name: 'unused', peakMiB: 297 }],
        estimate: { gpuBytes: 21252 * M, totalBytes: 21252 * M, verdict: 'tight', cpuExpertBytes: 0 } }] } as unknown as BenchmarkRun
    const samples = samplesFromRuns([run]).get(model.id) ?? []
    expect(samples).toHaveLength(1)
    expect(apply(samples).verdict).toBe('fits')
  })
  it('falls back to another build and flags it', () => {
    expect(apply([sample(21252, 13983)], cfg, raw, gpus, 'new').calibration?.otherBuild).toBe(true)
    expect(apply([sample(21252, 13983), { ...sample(21252, 15000), build: 'new' }], cfg, raw, gpus, 'new').gpuBytes).toBe(15000 * M)
  })
  it('does not match unknown config fields and filters placement and outliers', () => {
    const different = { ...cfg, extraArgs: '--different' }
    expect(apply([sample(21252, 13983)], different)).toBe(raw)
    const rows = [sample(20180, 13031, 'q8_0'), sample(19822, 12742, 'q5_1'), sample(19751, 12718, 'q5_0'), sample(20000, 19999, 'f32')]
    expect(apply(rows).calibration?.samples).toBe(3)
  })
  it('requires baseline free memory for auto exact matches and excludes unsafe auto samples from the pool', () => {
    const auto = { ...cfg, gpuLayers: 'auto' } as LoadConfig
    const s = { ...sample(21252, 13983), config: auto }
    expect(apply([s], auto)).toBe(raw)
    expect(apply([{ ...s, baselineFree: [{ index: 0, freeMiB: 14725 }, { index: 1, freeMiB: 10000 }] }], auto).calibration?.kind).toBe('measured')
  })
  it('prefers matching batch sizes and excludes auto context from correction', () => {
    const normal = sample(20180, 13031, 'q8_0')
    const otherBatch = { ...sample(20180, 16000, 'q5_0'), config: { ...cfg, cacheTypeK: 'q5_0', cacheTypeV: 'q5_0', batchSize: 1024 } as LoadConfig }
    const autoContext = { ...sample(20180, 18000, 'bf16'), config: { ...cfg, contextLength: null, cacheTypeK: 'bf16', cacheTypeV: 'bf16' } as LoadConfig }
    expect(apply([normal, otherBatch, autoContext]).gpuBytes / M).toBe(21252 - 7149)
  })
  it('treats unknown memory-relevant fields as an exact-match difference', () => {
    const changed = { ...cfg, customFutureField: true } as LoadConfig
    expect(apply([sample(21252, 13983)], changed).calibration?.kind).toBe('corrected')
  })
  it('also moves a fits verdict to tight', () => {
    const fits = { ...raw, verdict: 'fits' as const }
    expect(apply([sample(21252, 16000)], cfg, fits).verdict).toBe('tight')
  })
  it('uses the newest build when the current build is unknown', () => {
    const rows = [sample(21252, 14000, 'f16', 1), { ...sample(21252, 15000, 'f16', 2), build: 'new' }]
    const result = calibrate(raw, cfg, model, rows, gpus)
    expect(result.gpuBytes).toBe(15000 * M)
    expect(result.calibration?.otherBuild).toBe(false)
    expect(apply(rows).gpuBytes).toBe(14000 * M)
  })
  it('keeps both disagreeing offsets when only two samples are available', () => {
    const result = apply([sample(20000, 19000, 'q8_0'), sample(20000, 15000, 'q5_0')])
    expect(result.gpuBytes).toBe(20252 * M)
    expect(result.calibration?.samples).toBe(2)
  })
  it('trims each GPU independently and counts distinct contributors', () => {
    const split = { ...cfg, splitMode: 'custom' } as LoadConfig
    const estimate = { ...raw, gpuBytes: 20000 * M, totalBytes: 20000 * M, perGpu: [
      { ...raw.perGpu[0], bytes: 10000 * M, share: 0.5 },
      { ...raw.perGpu[0], ...gpus[1], totalBytes: 24000 * M, bytes: 10000 * M, share: 0.5 }
    ] }
    const row = (a: number, b: number, date: number): VramSample => ({ ...sample(10000, a, 'q8_0', date),
      config: { ...split, cacheTypeK: 'q8_0', cacheTypeV: 'q8_0' } as LoadConfig,
      raw: { ...sample(10000, a).raw, gpuBytes: 20000 * M, perGpu: [{ index: 0, bytes: 10000 * M }, { index: 1, bytes: 10000 * M }] },
      gpus: [{ index: 0, name: 'GPU', peakMiB: a }, { index: 1, name: 'unused', peakMiB: b }] })
    const result = apply([row(11000, 11000, 1), row(11000, 11000, 2), row(20000, 11200, 3)], split, estimate)
    expect(result.perGpu.map((g) => g.bytes / M)).toEqual([11000, 11200])
    expect(result.calibration?.samples).toBe(3)
    const old = row(11000, 11000, 4)
    delete old.raw.perGpu
    const mixed = apply([old, row(11000, 11200, 5)], split, estimate)
    expect(mixed.perGpu.map((g) => g.bytes / M)).toEqual([11000, 11200])
    expect(mixed.calibration?.samples).toBe(1)
    expect(apply([old], split, estimate)).toBe(estimate)
  })
  it('uses old total raw bytes for a single GPU correction', () => {
    const old = sample(20000, 15000, 'q8_0')
    delete old.raw.perGpu
    expect(apply([old]).gpuBytes).toBe(16252 * M)
  })
  it('requires baseline free for auto multi-GPU exact matches and spreads the measured total', () => {
    const auto = { ...cfg, splitMode: 'auto' } as LoadConfig
    const estimate = { ...raw, gpuBytes: 20000 * M, totalBytes: 20000 * M, perGpu: [
      { ...raw.perGpu[0], bytes: 15000 * M, share: 0.75 },
      { ...raw.perGpu[0], ...gpus[1], totalBytes: 24000 * M, bytes: 5000 * M, share: 0.25 }
    ] }
    const s = { ...sample(20000, 8000), config: auto, gpus: [{ index: 0, name: 'GPU', peakMiB: 8000 }, { index: 1, name: 'unused', peakMiB: 8000 }] }
    expect(apply([s], auto, estimate).calibration?.kind).toBe('corrected')
    const baselineFree = [{ index: 0, freeMiB: 14725 }, { index: 1, freeMiB: 10000 }]
    const measured = apply([{ ...s, baselineFree }], auto, estimate)
    expect(measured.calibration?.kind).toBe('measured')
    expect(measured.perGpu.map((g) => g.bytes / M)).toEqual([12000, 4000])
    expect(apply([{ ...s, baselineFree: [{ index: 0, freeMiB: 14726 }, baselineFree[1]] }], auto, estimate).calibration?.kind).toBe('corrected')
  })
  it('uses calibrated total memory when deciding partial offload', () => {
    const auto = { ...cfg, gpuLayers: 'auto' } as LoadConfig
    const estimate = { ...raw, totalBytes: 30000 * M, freeRamBytes: 10000 * M }
    const s = { ...sample(21252, 16000), config: auto, baselineFree: [{ index: 0, freeMiB: 14725 }, { index: 1, freeMiB: 10000 }] }
    const result = apply([s], auto, estimate)
    expect(result.totalBytes).toBe((30000 - 5252) * M)
    expect(result.verdict).toBe('tight')
    const lower = apply([{ ...s, gpus: [{ ...s.gpus[0], peakMiB: 15000 }, s.gpus[1]] }], auto, { ...estimate, freeRamBytes: 13000 * M })
    expect(lower.verdict).toBe('partial')
  })
})
