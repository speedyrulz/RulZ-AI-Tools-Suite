// The fit verdict counts everything that has to sit in system RAM.
import { describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { ModelEntry } from '@shared/types'
import { estimateMemory } from '../src/main/models/estimate'
import { calibrate, type VramSample } from '../src/shared/calibration'

const MiB = 1024 * 1024
const model = (sizeBytes: number, over: Partial<ModelEntry> = {}): ModelEntry => ({
  id: 'm.gguf', name: 'm', folder: '', path: 'm.gguf', files: ['m.gguf'], sizeBytes, modifiedAt: 0,
  info: { architecture: 'llama', blockCount: 31, headCountKv: 8, keyLength: 128, valueLength: 128, hasChatTemplate: true }, ...over
})
const gpus = [{ index: 0, name: 'GPU', freeBytes: 24e9, totalBytes: 24e9 }]
const cfg = { ...DEFAULT_LOAD_CONFIG, contextLength: 4096, useDraft: false, useMmproj: false }

describe('the fit verdict', () => {
  it('is not "fits" when a set number of GPU layers leaves more on the CPU than there is RAM', () => {
    const free = { vramBytes: 24e9, ramBytes: 16e9, gpus }
    // 100 GB, 4 of 32 positions on the GPU: about 87 GB would have to sit in 16 GB of RAM.
    expect(estimateMemory(model(100e9), { ...cfg, gpuLayers: 4 }, free).verdict).toBe('tight')
    expect(estimateMemory(model(100e9), { ...cfg, gpuLayers: 4 }, { ...free, ramBytes: 256e9 }).verdict).not.toBe('tight')
    // The number behind the verdict: 28 of 32 positions of the weights and the KV cache.
    const part = estimateMemory(model(100e9), { ...cfg, gpuLayers: 4 }, free)
    expect(part.cpuLayerBytes).toBeCloseTo((100e9 + part.kvBytes!) * (28 / 32), -3)
    expect(estimateMemory(model(100e9), { ...cfg, gpuLayers: 'all' }, free).cpuLayerBytes).toBeUndefined()
  })

  it('keeps counting a separate embedding table once a measurement corrects the estimate', () => {
    const m = model(4e9, { ple: { path: 'ple.gguf', sizeBytes: 30e9 } })
    const all = { ...cfg, gpuLayers: 'all' as const }
    const raw = estimateMemory(m, all, { vramBytes: 24e9, ramBytes: 16e9, gpus })
    expect(raw.verdict).toBe('tight')
    const s: VramSample = {
      modelId: m.id, modelSize: m.sizeBytes, build: '1', config: all, date: 1, promptTokens: 2048,
      gpus: [{ index: 0, name: 'GPU', peakMiB: Math.round(raw.gpuBytes / MiB) }],
      raw: { gpuBytes: raw.gpuBytes, totalBytes: raw.totalBytes, verdict: raw.verdict, cpuExpertBytes: 0, perGpu: [{ index: 0, bytes: raw.gpuBytes }] }
    }
    const got = calibrate(raw, all, m, [s], gpus, '1')
    expect(got.calibration?.kind).toBe('measured')
    expect(got.verdict).toBe('tight')
  })

  it('does not give a mixture-of-experts model a GPU cache because its CPU layers need much RAM', () => {
    const moe = model(100e9, { info: { architecture: 'qwen3moe', blockCount: 31, headCountKv: 8, keyLength: 128, valueLength: 128, expertCount: 64, expertBytesByLayer: Array(31).fill(3e9), hasChatTemplate: true } })
    const four = { ...cfg, gpuLayers: 4, moeCache: true }
    const little = estimateMemory(moe, four, { vramBytes: 24e9, ramBytes: 16e9, gpus })
    const much = estimateMemory(moe, four, { vramBytes: 24e9, ramBytes: 256e9, gpus })
    expect(little.verdict).toBe('tight')
    expect([little.gpuBytes, little.moeCache]).toEqual([much.gpuBytes, much.moeCache])
  })
})
