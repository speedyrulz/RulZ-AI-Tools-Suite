// "Fill one GPU first" (splitMode 'fill'): the plan, its estimate, the arguments, the launch and the settings that go with it.
// Pure tests on synthetic models, then the InstanceManager with a fake nvidia-smi and fake llama-server processes.
import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import { calibrate, type VramSample } from '@shared/calibration'
import { loopShape, placePositions } from '@shared/loopSplit'
import type { GgufInfo, LoadConfig, MemoryEstimate, ModelEntry } from '@shared/types'
import { buildServerArgs } from '../src/main/engine/args'
import type { EngineService } from '../src/main/engine/engine'
import type { EngineOptions } from '../src/main/engine/engineOptions'
import { leftOutOptions } from '../src/main/bench/runner'
import { InstanceManager, LoadNeedsUnloadError } from '../src/main/engine/instances'
import { estimateMemory, fitsPerGpu, planFill, type FreeMemory, type GpuFree } from '../src/main/models/estimate'
import { apportion, explicitConfig, positionsOf, solveFill, type FillCosts, type FillPlan } from '../src/main/models/fillSplit'
import { toGgufInfo } from '../src/main/models/gguf'
import { buildRemoteArgs } from '../src/main/remote/remoteArgs'
import { parseRemoteLoadPatch, remoteLoadView } from '../src/main/server/helpers'
import { parseLoadConfig } from '../src/main/settings/schema'

const GiB = 2 ** 30

// ---------- synthetic models ----------

interface Shape {
  layers?: number
  /** GiB per layer (weights, experts included). */
  layer?: number
  /** GiB of experts in each layer (part of `layer`). */
  expert?: number
  output?: number
  embedding?: number
  tied?: boolean
  trained?: number
  /** Leave the tensor list out (an old cache entry). */
  noSizes?: boolean
  window?: { size: number; pattern: boolean[] }
}

function makeModel(s: Shape = {}): ModelEntry {
  const n = s.layers ?? 40
  const layer = (s.layer ?? 0.5) * GiB
  const expert = (s.expert ?? 0) * GiB
  const output = (s.output ?? 0.3) * GiB
  const embedding = (s.embedding ?? 0.4) * GiB
  const sizes: Record<string, number | number[]> = {
    'blk.#.attn_q.weight': Array.from({ length: n }, () => layer - expert),
    'token_embd.weight': embedding,
    'output_norm.weight': 1e5
  }
  if (expert) sizes['blk.#.ffn_down_exps.weight'] = Array.from({ length: n }, () => expert)
  if (!s.tied) sizes['output.weight'] = output
  const total = (layer * n) + embedding + 1e5 + (s.tied ? 0 : output)
  const info: GgufInfo = {
    architecture: 'llama',
    blockCount: n,
    contextLength: s.trained ?? 32768,
    headCountKv: 8,
    keyLength: 128,
    valueLength: 128,
    hasChatTemplate: true,
    ...(s.noSizes ? {} : { tensorSizes: sizes }),
    ...(expert ? { expertCount: 8, expertBytesByLayer: Array.from({ length: n }, () => expert) } : {}),
    ...(s.window ? { slidingWindow: s.window.size, slidingWindowPattern: s.window.pattern } : {})
  }
  return { id: 'm/m.gguf', name: 'm', folder: 'm', path: 'C:\\LLM\\m.gguf', files: ['C:\\LLM\\m.gguf'], sizeBytes: total, info, modifiedAt: 0 }
}

const cfg = (over: Partial<LoadConfig> = {}): LoadConfig => ({
  ...DEFAULT_LOAD_CONFIG,
  splitMode: 'fill',
  mainGpu: 0,
  // f16 keeps the KV arithmetic plain: 4096 bytes per token per layer.
  cacheTypeK: 'f16',
  cacheTypeV: 'f16',
  contextLength: 8192,
  ...over
})

const gpu = (index: number, freeGiB: number, name = `GPU ${index}`): GpuFree => ({ index, name, freeBytes: freeGiB * GiB, totalBytes: 16 * GiB })
const GPUS: GpuFree[] = [gpu(0, 15.6, '5060 Ti'), gpu(1, 13.4, '4060 Ti')]
const mem = (gpus: GpuFree[] = GPUS, ramGiB = 64): FreeMemory => ({ vramBytes: gpus.reduce((a, g) => a + g.freeBytes, 0), ramBytes: ramGiB * GiB, gpus })

const plan = (model: ModelEntry, c: LoadConfig, free = mem()): FillPlan => {
  const p = planFill(model, c, free)
  expect(p).not.toBeNull()
  return p!
}
/** Bytes per GPU of the given counts (the estimate's own numbers for that placement). */
const bytesOf = (model: ModelEntry, c: LoadConfig, free: FreeMemory, p: FillPlan, counts: number[]): number[] => {
  const used = estimateMemory(model, c, free, 0, 'yes', { ...p, counts, tensorSplit: counts.join(','), gpuLayers: counts.reduce((a, b) => a + b, 0), cpuLayers: p.positions - counts.reduce((a, b) => a + b, 0) }).perGpu
  // Aligned with the GPUs; a GPU with no layers costs nothing.
  return (free.gpus ?? []).map((g) => used.find((u) => u.index === g.index)?.bytes ?? 0)
}

const budgetsOf = (free: FreeMemory, main: number, capGiB: number | null): number[] =>
  (free.gpus ?? []).map((g, i) => (i === main && capGiB !== null ? Math.min(g.freeBytes * 0.95, capGiB * GiB) : g.freeBytes * 0.95))

describe('apportion and positions', () => {
  it('shares a whole number by weight, largest remainder first', () => {
    expect(apportion(10, [1, 1])).toEqual([5, 5])
    expect(apportion(10, [3, 1])).toEqual([8, 2])
    expect(apportion(5, [0, 0])).toEqual([5, 0])
    expect(apportion(7, [13.4, 15.6, 0]).reduce((a, b) => a + b, 0)).toBe(7)
  })

  it('puts positions on the GPUs exactly as llama.cpp does for integer counts', () => {
    for (const [n, counts] of [[40, [28, 9]], [40, [0, 41]], [32, [10, 12, 11]], [60, [1, 0, 60]]] as [number, number[]][]) {
      const total = counts.reduce((a, b) => a + b, 0)
      const placed = placePositions(n, counts, total)
      expect(placed).toEqual(positionsOf(n + 1, counts))
      counts.forEach((c, g) => expect(placed.filter((x) => x === g)).toHaveLength(c))
    }
  })
})

describe('plan: layers, caps and the fast card', () => {
  const model = makeModel()
  const c = cfg()

  it('puts as many layers as fit on the chosen card and the rest on the other', () => {
    const p = plan(model, c)
    expect(p.spill).toBe('none')
    expect(p.cpuLayers).toBe(0)
    expect(p.counts.reduce((a, b) => a + b, 0)).toBe(41)
    expect(p.counts[0]).toBeGreaterThan(p.counts[1])
    expect(p.tensorSplit).toBe(p.counts.join(','))
    const bytes = bytesOf(model, c, mem(), p, p.counts)
    const budget = budgetsOf(mem(), 0, null)
    expect(bytes[0]).toBeLessThanOrEqual(budget[0])
    expect(bytes[1]).toBeLessThanOrEqual(budget[1])
    // One more layer on the chosen card would not fit.
    const more = bytesOf(model, c, mem(), p, [p.counts[0] + 1, p.counts[1] - 1])
    expect(more[0]).toBeGreaterThan(budget[0])
  })

  it('fills the second card in device order when that one is chosen', () => {
    const second = plan(model, cfg({ mainGpu: 1 }))
    expect(second.mainGpu).toBe(1)
    expect(second.counts[1]).toBeGreaterThan(second.counts[0])
    expect(second.cpuLayers).toBe(0)
    // Device order still decides where the layers sit: GPU0 holds the earlier ones.
    const where = positionsOf(second.positions, second.counts)
    expect(where[0]).toBe(0)
    expect(where.at(-1)).toBe(1)
    const bytes = bytesOf(model, cfg({ mainGpu: 1 }), mem(), second, second.counts)
    expect(bytes[1]).toBeLessThanOrEqual(GPUS[1].freeBytes * 0.95)
  })

  it('keeps the chosen card under its cap, everything the model uses there included', () => {
    const capped = cfg({ fillLimitGb: 8 })
    const p = plan(model, capped)
    const bytes = bytesOf(model, capped, mem(), p, p.counts)
    expect(bytes[0]).toBeLessThanOrEqual(8 * GiB)
    expect(p.counts[0]).toBeLessThan(plan(model, c).counts[0])
    expect(p.limitBytes).toBe(8 * GiB)
    expect(p.limitGb).toBe(8)
    // The estimate carries the plan and shows the real numbers.
    const est = estimateMemory(model, capped, mem())
    expect(est.perGpu[0].bytes).toBeLessThanOrEqual(8 * GiB)
    expect(est.fill?.limitGb).toBe(8)
  })

  it('treats a cap above the free memory as the free memory (less the margin)', () => {
    const p = plan(model, cfg({ fillLimitGb: 500 }))
    expect(p.limitBytes).toBeCloseTo(GPUS[0].freeBytes * 0.95)
    expect(p.counts).toEqual(plan(model, c).counts)
  })

  it('puts the layers that fit nowhere on the CPU, and says why', () => {
    const big = makeModel({ layer: 0.9 })
    const p = plan(big, c)
    expect(p.cpuLayers).toBeGreaterThan(0)
    expect(p.spill).toBe('memory')
    expect(p.counts.reduce((a, b) => a + b, 0) + p.cpuLayers).toBe(41)
    const est = estimateMemory(big, c, mem())
    expect(est.verdict).toBe('partial')
    expect(est.fill?.cpuLayers).toBe(p.cpuLayers)
    expect(fitsPerGpu(est)).toBe(false)
    // The CPU takes the first positions, the GPUs the last ones.
    expect(positionsOf(p.positions, p.counts).slice(0, p.cpuLayers).every((x) => x === null)).toBe(true)
  })

  it('counts a spill that only the cap causes as chosen, not as short memory', () => {
    const p = plan(model, cfg({ fillLimitGb: 0.5 }))
    // GPU1 alone cannot hold the model either way... so use a model both GPUs hold only with the first one's help.
    expect(p.spill === 'cap' || p.spill === 'memory').toBe(true)
    const tight = makeModel({ layer: 0.55 })
    const uncapped = plan(tight, c)
    expect(uncapped.cpuLayers).toBe(0)
    const capped = plan(tight, cfg({ fillLimitGb: 6 }))
    expect(capped.cpuLayers).toBeGreaterThan(0)
    expect(capped.spill).toBe('cap')
    const est = estimateMemory(tight, cfg({ fillLimitGb: 6 }), mem())
    // Some layers run on the CPU, so it is not "Fits in VRAM"; unloading other models would not change that.
    expect(est.verdict).toBe('partial')
    expect(fitsPerGpu(est)).toBe(true)
  })

  it("keeps the user's layer count: no extra spill with 'all' or a number, and a load that does not fit is 'tight'", () => {
    const big = makeModel({ layer: 0.9 })
    const all = plan(big, cfg({ gpuLayers: 'all' }))
    expect(all.cpuLayers).toBe(0)
    expect(all.gpuLayers).toBe(41)
    expect(all.feasible).toBe(false)
    expect(estimateMemory(big, cfg({ gpuLayers: 'all' }), mem()).verdict).toBe('tight')
    const some = plan(model, cfg({ gpuLayers: 30 }))
    expect(some.gpuLayers).toBe(30)
    expect(some.cpuLayers).toBe(11)
    expect(some.spill).toBe('none')
    expect(some.feasible).toBe(true)
    expect(estimateMemory(model, cfg({ gpuLayers: 30 }), mem()).verdict).toBe('fits')
  })

  it('does nothing special for 0 GPU layers, fewer than two GPUs, unknown GPUs or a chosen GPU that is not there', () => {
    expect(planFill(model, cfg({ gpuLayers: 0 }), mem())).toBeNull()
    expect(planFill(model, c, mem([GPUS[0]]))).toBeNull()
    expect(planFill(model, c, { vramBytes: null, ramBytes: 64 * GiB })).toBeNull()
    expect(planFill(model, cfg({ mainGpu: 5 }), mem())).toBeNull()
    expect(planFill(model, cfg({ splitMode: 'auto' }), mem())).toBeNull()
    // Like Auto: the same estimate, no split passed.
    const one = mem([GPUS[0]])
    expect(estimateMemory(model, c, one)).toEqual(estimateMemory(model, cfg({ splitMode: 'auto' }), one))
    expect(estimateMemory(model, c, one).fill).toBeUndefined()
    const args = buildServerArgs({ model, config: c, port: 1, alias: 'm' })
    expect(args).not.toContain('--tensor-split')
    expect(args).not.toContain('--split-mode')
    expect(args).not.toContain('--n-gpu-layers')
  })
})

describe('plan: what each layer really costs', () => {
  it('charges light first layers and heavy last layers their real bytes (--n-cpu-moe)', () => {
    // The first 20 layers keep their experts in RAM, so they weigh 0.1 GiB; the others 0.5 GiB.
    const moe = makeModel({ layer: 0.5, expert: 0.4 })
    const c = cfg({ cpuMoe: 20 })
    const p = plan(moe, c)
    expect(p.cpuLayers).toBe(0)
    const bytes = bytesOf(moe, c, mem(), p, p.counts)
    const budget = budgetsOf(mem(), 0, null)
    expect(bytes[0]).toBeLessThanOrEqual(budget[0])
    expect(bytes[1]).toBeLessThanOrEqual(budget[1])
    // GPU0 holds layers 0..k-1; a uniform average would put far fewer layers there.
    const uniform = (moe.sizeBytes - 20 * 0.4 * GiB) / 41
    const asIfUniform = Math.floor(budget[0] / (uniform + 8192 * 4096))
    expect(p.counts[0]).toBeGreaterThanOrEqual(Math.min(asIfUniform, 41))
    const est = estimateMemory(moe, c, mem())
    expect(est.perGpu[0].bytes).toBeCloseTo(bytes[0])
    expect(est.cpuExpertBytes).toBeCloseTo(20 * 0.4 * GiB)
  })

  it('charges a sliding-window layer only its window of KV cache', () => {
    const pattern = Array.from({ length: 40 }, (_, i) => i % 4 !== 3)
    const swa = makeModel({ window: { size: 1024, pattern } })
    const full = makeModel()
    const c = cfg({ contextLength: 65536 })
    const a = bytesOf(swa, c, mem(), plan(swa, c), [20, 21])
    const b = bytesOf(full, c, mem(), plan(full, c), [20, 21])
    // 30 of the 40 layers keep only a window (1024 + the 512 micro-batch) instead of 65536 tokens.
    const saved = b[0] + b[1] - (a[0] + a[1])
    expect(Math.abs(saved - 30 * (65536 - 1536) * 4096)).toBeLessThan(0.05 * GiB)
  })

  it('puts the projector on the first card that is used, and nothing else changes', () => {
    const model = makeModel()
    const withProjector: ModelEntry = { ...model, mmproj: { path: 'C:\\LLM\\mm.gguf', sizeBytes: 1 * GiB } as ModelEntry['mmproj'] }
    const c = cfg({ useMmproj: true })
    const p = plan(model, c)
    const without = bytesOf(model, c, mem(), p, p.counts)
    const with1 = bytesOf(withProjector, c, mem(), p, p.counts)
    expect(with1[0] - without[0]).toBeCloseTo(1 * GiB)
    expect(with1[1]).toBeCloseTo(without[1])
    // First used card: with nothing on GPU0 it is GPU1.
    const only1 = bytesOf(withProjector, c, mem(), p, [0, 41])
    const only1Plain = bytesOf(model, c, mem(), p, [0, 41])
    expect(only1[1] - only1Plain[1]).toBeCloseTo(1 * GiB)
    // The plan itself leaves room for it.
    const planned = plan(withProjector, c)
    expect(bytesOf(withProjector, c, mem(), planned, planned.counts)[0]).toBeLessThanOrEqual(GPUS[0].freeBytes * 0.95)
    expect(planned.counts[0]).toBeLessThanOrEqual(p.counts[0])
  })

  it('counts a tied embedding table on the output layer, and an untied one only as the output tensor', () => {
    const tied = makeModel({ tied: true, embedding: 1.5 })
    const own = makeModel({ tied: false, embedding: 1.5, output: 0.3 })
    const c = cfg()
    const p = plan(tied, c)
    const all = [0, 41]
    const t = bytesOf(tied, c, mem(), p, all)[1]
    const o = bytesOf(own, c, mem(), p, all)[1]
    // The tied model's output layer carries the 1.5 GiB table; the other's only its 0.3 GiB output tensor. The token embedding
    // table itself never goes on a GPU.
    expect(Math.abs(t - o - (1.5 - 0.3) * GiB)).toBeLessThan(0.05 * GiB)
    expect(estimateMemory(tied, c, mem()).perGpu.reduce((a, g) => a + g.bytes, 0)).toBeGreaterThan(0)
  })

  it('falls back to equal layers without tensor sizes', () => {
    const plain = makeModel({ noSizes: true })
    const p = plan(plain, cfg())
    expect(p.cpuLayers).toBe(0)
    expect(p.counts[0]).toBeGreaterThan(p.counts[1])
    const est = estimateMemory(plain, cfg(), mem())
    expect(est.perGpu.every((g) => g.bytes <= g.freeBytes * 0.95)).toBe(true)
    expect(est.fill?.gpus.map((g) => g.layers)).toEqual(p.counts)
  })

  it('shows the real bytes and their share in the estimate', () => {
    const est = estimateMemory(makeModel(), cfg(), mem())
    const total = est.perGpu.reduce((a, g) => a + g.bytes, 0)
    expect(est.gpuBytes).toBeCloseTo(total)
    est.perGpu.forEach((g) => expect(g.share).toBeCloseTo(g.bytes / total))
    expect(est.fill?.gpus.map((g) => g.index)).toEqual([0, 1])
  })
})

describe('plan: the context', () => {
  const model = makeModel({ trained: 131072 })

  it('picks the largest context (a multiple of 1024) that needs no CPU layers', () => {
    const c = cfg({ contextLength: null })
    const p = plan(model, c)
    expect(p.autoContext).toBe(true)
    expect(p.contextLength! % 1024).toBe(0)
    expect(p.contextLength!).toBeGreaterThanOrEqual(8192)
    expect(p.contextLength!).toBeLessThanOrEqual(131072)
    expect(p.cpuLayers).toBe(0)
    // 1024 more would not fit without the CPU.
    const next = plan(model, cfg({ contextLength: p.contextLength! + 1024 }))
    expect(next.cpuLayers).toBeGreaterThan(0)
    // The estimate and the arguments show and pass it.
    expect(estimateMemory(model, c, mem()).contextLength).toBe(p.contextLength)
    const args = buildServerArgs({ model, config: c, port: 1, alias: 'm', fillPlan: p })
    expect(args[args.indexOf('--ctx-size') + 1]).toBe(String(p.contextLength))
  })

  it('never goes under 8192 (or the trained context), and spills when even that does not fit', () => {
    const huge = makeModel({ layer: 0.9, trained: 131072 })
    const p = plan(huge, cfg({ contextLength: null }))
    expect(p.contextLength).toBe(8192)
    expect(p.cpuLayers).toBeGreaterThan(0)
    expect(plan(makeModel({ trained: 4096, layer: 0.9 }), cfg({ contextLength: null })).contextLength).toBe(4096)
  })

  it('keeps a context the user set', () => {
    const p = plan(model, cfg({ contextLength: 20000 }))
    expect(p.contextLength).toBe(20000)
    expect(p.autoContext).toBe(false)
  })

  it('uses 8192 when the KV cache size is unknown', () => {
    const noKv = { ...model, info: { ...model.info!, headCountKv: undefined } }
    expect(plan(noKv, cfg({ contextLength: null })).contextLength).toBe(8192)
  })
})

describe('plan: more GPUs and Inkling loop models', () => {
  it('shares what is left over the other GPUs by free memory, each within its budget', () => {
    const three = mem([gpu(0, 15.6), gpu(1, 13.4), gpu(2, 7)])
    const big = makeModel({ layer: 0.7 })
    const c = cfg()
    const p = plan(big, c, three)
    expect(p.counts).toHaveLength(3)
    expect(p.counts.reduce((a, b) => a + b, 0) + p.cpuLayers).toBe(41)
    expect(p.counts[0]).toBeGreaterThanOrEqual(p.counts[1])
    expect(p.counts[1]).toBeGreaterThan(p.counts[2])
    const bytes = bytesOf(big, c, three, p, p.counts)
    bytes.forEach((b, i) => expect(b).toBeLessThanOrEqual(three.gpus![i].freeBytes * 0.95))
    expect(estimateMemory(big, c, three).perGpu.map((g) => g.index)).toEqual([0, 1, 2].filter((i) => p.counts[i] > 0))
  })

  const loopKv: Record<string, unknown> = {
    'general.architecture': 'inkling2_loop',
    'inkling2_loop.block_count': 24,
    'inkling2_loop.context_length': 1048576,
    'inkling2_loop.embedding_length': 3072,
    'inkling2_loop.attention.head_count': Array(24).fill(24),
    'inkling2_loop.attention.head_count_kv': Array(24).fill(8),
    'inkling2_loop.attention.key_length': 128,
    'inkling2_loop.attention.value_length': 128,
    'inkling2_loop.attention.sliding_window': 1024,
    'inkling2_loop.attention.sliding_window_pattern': Array.from({ length: 24 }, (_, i) => i % 6 !== 5),
    'inkling2_loop.loop.start': 6,
    'inkling2_loop.loop.end': 18,
    'inkling2_loop.loop.count': 3,
    'inkling2_loop.loop.gate_rank': 64,
    'inkling2_loop.loop.varying': false,
    'inkling2_loop.vocab_size': 201024
  }
  const loopInfo = toGgufInfo(loopKv, 'ink.gguf')
  const loop: ModelEntry = { id: 'ink/ink.gguf', name: 'ink', folder: 'ink', path: 'C:\\LLM\\ink.gguf', files: ['C:\\LLM\\ink.gguf'], sizeBytes: 18.5 * GiB, info: loopInfo, modifiedAt: 0 }

  it('fills the chosen GPU with physical layers and never spills to the CPU', () => {
    const c = cfg({ contextLength: 16384 })
    const p = plan(loop, c)
    expect(p.loop).toBe(true)
    expect(p.cpuLayers).toBe(0)
    expect(p.counts.reduce((a, b) => a + b, 0)).toBe(24)
    expect(p.counts[0]).toBeGreaterThan(p.counts[1])
    const est = estimateMemory(loop, c, mem())
    expect(est.fill?.gpus.map((g) => g.layers)).toEqual(p.counts)
    expect(est.loopSplit).toBeDefined()
    const args = buildServerArgs({ model: loop, config: c, port: 1, alias: 'ink', gpus: GPUS, fillPlan: p })
    const split = args[args.indexOf('--tensor-split') + 1]
    // The converted split puts every cache slot and the output layer after the last GPU; it gives GPU0 exactly its layers.
    const parts = split.split(',').map(Number)
    expect(parts[0]).toBe(p.counts[0])
    expect(parts.reduce((a, b) => a + b, 0)).toBe(loopShape(loopInfo)!.nSlot + 1)
    expect(est.loopSplit?.passed).toBe(split)
  })

  it('picks a context for a loop model too', () => {
    const p = plan(loop, cfg({ contextLength: null }))
    expect(p.autoContext).toBe(true)
    expect(p.contextLength! % 1024).toBe(0)
    expect(p.contextLength!).toBeGreaterThanOrEqual(8192)
  })
})

describe('plan: property check with random sizes', () => {
  let seed = 7
  const rnd = (): number => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff)

  it('every accepted plan is within its budgets, and one more layer on the chosen card would not be', () => {
    for (let i = 0; i < 120; i++) {
      const model = makeModel({
        layers: 12 + Math.floor(rnd() * 60),
        layer: 0.15 + rnd() * 0.8,
        expert: rnd() < 0.3 ? 0.05 + rnd() * 0.1 : 0,
        output: rnd() * 0.8,
        embedding: rnd() * 1.2,
        tied: rnd() < 0.3
      })
      const free = mem([gpu(0, 4 + rnd() * 20), gpu(1, 4 + rnd() * 20)], 128)
      const main = rnd() < 0.5 ? 0 : 1
      const cap = rnd() < 0.5 ? 2 + rnd() * 14 : null
      const c = cfg({ mainGpu: main, fillLimitGb: cap, cpuMoe: model.info!.expertCount && rnd() < 0.5 ? Math.floor(rnd() * 10) + 1 : 'off', contextLength: 4096 + Math.floor(rnd() * 10) * 1024 })
      const p = planFill(model, c, free)!
      const bytes = bytesOf(model, c, free, p, p.counts)
      const budget = budgetsOf(free, main, cap)
      bytes.forEach((b, g) => {
        if (p.counts[g] > 0) expect(b).toBeLessThanOrEqual(budget[g] + 1)
      })
      const total = p.counts.reduce((a, b) => a + b, 0)
      expect(total + p.cpuLayers).toBe(p.positions)
      const other = 1 - main
      if (p.counts[other] > 0) {
        // One more layer on the chosen card (taken from the other) is over its budget.
        const moved = [...p.counts]
        moved[main]++
        moved[other]--
        expect(bytesOf(model, c, free, p, moved)[main]).toBeGreaterThan(budget[main])
      } else if (p.cpuLayers > 0) {
        // Everything on the chosen card, and one layer more would not fit anywhere: forced to that count it does not fit.
        const forced = planFill(model, { ...c, gpuLayers: total + 1 }, free)!
        expect(forced.feasible).toBe(false)
      }
      // The plan is the same as an explicit custom split, and positions agree with llama.cpp.
      const explicit = explicitConfig(c, p)
      expect(explicit.tensorSplit).toBe(total === 0 ? '' : p.counts.join(','))
      if (total > 0) expect(placePositions(model.info!.blockCount!, p.counts, total)).toEqual(positionsOf(p.positions, p.counts))
    }
  })

  it('takes less than 50 ms for a typical estimate', () => {
    const model = makeModel({ layers: 80, layer: 0.4, trained: 131072 })
    const c = cfg({ contextLength: null })
    estimateMemory(model, c, mem())
    const t = performance.now()
    for (let i = 0; i < 5; i++) estimateMemory(model, c, mem())
    expect((performance.now() - t) / 5).toBeLessThan(50)
  })
})

describe('arguments', () => {
  const model = makeModel()

  it('are exactly what the plan rated', () => {
    const c = cfg({ contextLength: null })
    const p = plan(model, c)
    const args = buildServerArgs({ model, config: c, port: 1, alias: 'm', fillPlan: p })
    expect(args[args.indexOf('--split-mode') + 1]).toBe('layer')
    const split = args[args.indexOf('--tensor-split') + 1]
    expect(split).toBe(p.counts.join(','))
    expect(args[args.indexOf('--n-gpu-layers') + 1]).toBe(String(p.gpuLayers))
    expect(args[args.indexOf('--ctx-size') + 1]).toBe(String(p.contextLength))
    // And placing the layers the way llama.cpp does gives the plan's counts.
    const counts = split.split(',').map(Number)
    const placed = placePositions(model.info!.blockCount!, counts, Number(args[args.indexOf('--n-gpu-layers') + 1]))
    counts.forEach((n, g) => expect(placed.filter((x) => x === g)).toHaveLength(n))
    expect(placed.filter((x) => x === null)).toHaveLength(p.cpuLayers)
    // The estimate of the plan and of the config the arguments came from agree.
    const est = estimateMemory(model, c, mem(), 0, 'yes', p)
    expect(estimateMemory(model, explicitConfig(c, p), mem()).contextLength).toBe(est.contextLength)
  })

  it('pass no split without a plan (a failed reading, a rental)', () => {
    const args = buildServerArgs({ model, config: cfg(), port: 1, alias: 'm' })
    expect(args).not.toContain('--tensor-split')
    expect(args).not.toContain('--n-gpu-layers')
    expect(args).not.toContain('--main-gpu')
  })

  it('pass nothing split-like for 0 layers on the GPUs, only --n-gpu-layers 0', () => {
    const p = { ...plan(model, cfg()), counts: [0, 0], gpuLayers: 0, cpuLayers: 41, tensorSplit: '0,0' }
    const args = buildServerArgs({ model, config: cfg(), port: 1, alias: 'm', fillPlan: p })
    expect(args).not.toContain('--tensor-split')
    expect(args[args.indexOf('--n-gpu-layers') + 1]).toBe('0')
  })

  it('leave the other modes alone', () => {
    for (const c of [cfg({ splitMode: 'auto' }), cfg({ splitMode: 'single', mainGpu: 1 }), cfg({ splitMode: 'custom', tensorSplit: '3,1' })]) {
      expect(buildServerArgs({ model, config: c, port: 1, alias: 'm' })).toEqual(buildServerArgs({ model, config: c, port: 1, alias: 'm', fillPlan: null }))
    }
    expect(buildServerArgs({ model, config: cfg({ splitMode: 'single', mainGpu: 1 }), port: 1, alias: 'm' })).toContain('--main-gpu')
  })

  it('the extra arguments still come last, so they win', () => {
    const c = cfg({ extraArgs: '--tensor-split 1,1' })
    const args = buildServerArgs({ model, config: c, port: 1, alias: 'm', fillPlan: plan(model, c) })
    expect(args.lastIndexOf('--tensor-split')).toBeGreaterThan(args.indexOf('--tensor-split'))
    expect(args.slice(args.lastIndexOf('--tensor-split'))).toEqual(['--tensor-split', '1,1'])
  })
})

describe('rentals, the API, settings and calibration', () => {
  const model = makeModel()
  const paths = { main: '/models/m.gguf', adapters: [] as string[] }

  it("means Auto on a rental: no split in the arguments, whatever the plan", () => {
    const c = cfg({ gpuLayers: 'auto' })
    const args = buildRemoteArgs({ model, config: c, port: 1, alias: 'm', paths })
    expect(args).not.toContain('--tensor-split')
    expect(args).not.toContain('--n-gpu-layers')
    expect(args).not.toContain('--main-gpu')
    expect(args).not.toContain('--split-mode')
  })

  it('accepts the fill mode and its limit over the API, and refuses a limit that is out of range', () => {
    expect(parseRemoteLoadPatch({ splitMode: 'fill', mainGpu: 1, fillLimitGb: 12.5 })).toMatchObject({ ok: true, patch: { splitMode: 'fill', mainGpu: 1, fillLimitGb: 12.5 } })
    expect(parseRemoteLoadPatch({ fillLimitGb: null })).toMatchObject({ ok: true })
    expect(parseRemoteLoadPatch({ fillLimitGb: 0.1 }).ok).toBe(false)
    expect(parseRemoteLoadPatch({ fillLimitGb: 2000 }).ok).toBe(false)
    expect(parseRemoteLoadPatch({ splitMode: 'fill-ish' }).ok).toBe(false)
    expect(remoteLoadView(cfg({ fillLimitGb: 9 }), model)).toMatchObject({ splitMode: 'fill', fillLimitGb: 9 })
  })

  it('reads and keeps the settings, falling back for bad values', () => {
    expect(parseLoadConfig({ splitMode: 'fill', mainGpu: 1, fillLimitGb: 10 })).toMatchObject({ splitMode: 'fill', mainGpu: 1, fillLimitGb: 10 })
    expect(parseLoadConfig({ splitMode: 'fill', fillLimitGb: 0.1 }).fillLimitGb).toBeNull()
    expect(parseLoadConfig({}).fillLimitGb).toBeNull()
  })

  const raw = (c: LoadConfig): MemoryEstimate => estimateMemory(model, c, mem())
  const sampleOf = (c: LoadConfig, peakMiB: number): VramSample => ({
    modelId: model.id,
    modelSize: model.sizeBytes,
    build: 'b1',
    config: c,
    gpus: GPUS.map((g) => ({ index: g.index, name: g.name, peakMiB })),
    raw: { ...raw(c), perGpu: raw(c).perGpu } as VramSample['raw'],
    date: 1,
    promptTokens: 100
  })

  it('does not correct a fill estimate, and a fill run does not correct the other modes', () => {
    const c = cfg({ gpuLayers: 'all' })
    const est = raw(c)
    expect(calibrate(est, c, model, [sampleOf(c, 20000)], GPUS, 'b1')).toBe(est)
    // The same measurement does correct a custom split of the same settings, so only the fill mode is left out.
    const custom = cfg({ gpuLayers: 'all', splitMode: 'custom', tensorSplit: '3,1' })
    const customRaw = raw(custom)
    expect(calibrate(customRaw, custom, model, [sampleOf(custom, 20000)], GPUS, 'b1').calibration).toBeDefined()
    // A fill run never corrects another mode, whatever else matches.
    expect(calibrate(customRaw, custom, model, [sampleOf(c, 20000)], GPUS, 'b1')).toBe(customRaw)
  })
})

// ---------- the launch ----------

const G = GiB
class FakeServer extends EventEmitter {
  stdout = new EventEmitter()
  stderr = new EventEmitter()
}
const realFetch = globalThis.fetch
let live: InstanceManager | null = null
/** The server's /health answers 503 (still loading). */
let loadingHealth = false
vi.stubGlobal('fetch', async (url: string | URL, init?: RequestInit) => {
  const u = new URL(String(url))
  if (!live || (u.pathname !== '/health' && u.pathname !== '/props')) return realFetch(url, init)
  if (u.pathname === '/health') return new Response('{}', { status: loadingHealth ? 503 : 200 })
  return new Response('{"default_generation_settings":{"n_ctx":8192}}', { status: 200 })
})
afterEach(async () => {
  loadingHealth = false
  await live?.unloadAll().catch(() => undefined)
  live = null
})

const entry = (id: string): ModelEntry => ({ id, name: id, folder: '', path: `C:\\LLM\\${id}.gguf`, files: [`C:\\LLM\\${id}.gguf`], sizeBytes: 1e9, info: null, modifiedAt: 0 }) as ModelEntry
const fakePlan = (): FillPlan => ({
  counts: [30, 11],
  gpuIndexes: [0, 1],
  mainGpu: 0,
  positions: 41,
  cpuLayers: 0,
  gpuLayers: 41,
  tensorSplit: '30,11',
  contextLength: 12288,
  autoContext: true,
  limitBytes: 10 * G,
  limitGb: null,
  spill: 'none',
  cacheOn: false,
  loop: false,
  feasible: true
})
const estimateWith = (id: string, over: Partial<MemoryEstimate> = {}): MemoryEstimate =>
  ({
    weightsBytes: 4 * G,
    kvBytes: null,
    overheadBytes: 0,
    gpuBytes: 4 * G,
    totalBytes: 4 * G,
    contextLength: null,
    freeVramBytes: 20 * G,
    freeRamBytes: 64 * G,
    verdict: 'fits',
    perGpu: [{ index: id === 'idle1' ? 1 : 0, name: 'GPU', share: 1, bytes: 4 * G, freeBytes: 10 * G, totalBytes: 16 * G }],
    cpuExpertBytes: 0,
    adapterBytes: 0,
    ...over
  }) as MemoryEstimate

interface Harness {
  mgr: InstanceManager
  spawned: string[][]
  plans: unknown[]
  free: Record<number, number>
  refreshes: number
  fillCalls: { free: Record<number, number> }[]
  estimateCalls: { plan: unknown }[]
  logOf: (modelId: string) => string[]
}

function harness(o: { unloadPrevious?: boolean; refresh?: (n: number, h: Harness) => boolean; fit?: (id: string, freed: readonly string[], h: Harness) => MemoryEstimate; config?: Partial<LoadConfig>; plan?: Partial<FillPlan>; cacheBuild?: boolean } = {}): Harness {
  const h: Harness = {
    mgr: null!,
    spawned: [],
    plans: [],
    free: { 0: 10 * G, 1: 12 * G },
    refreshes: 0,
    fillCalls: [],
    estimateCalls: [],
    logOf: (id) => h.mgr.getLog(h.mgr.list().find((i) => i.modelId === id)!.instanceId)
  }
  h.mgr = new InstanceManager({
    engine: { resolveExe: async () => 'C:\\llama\\llama-server.exe' } as unknown as EngineService,
    getModel: (id) => (o.cacheBuild ? { ...entry(id), info: { architecture: 'm', expertCount: 8, hasChatTemplate: true } as GgufInfo } : entry(id)),
    draftFor: () => undefined,
    getDefaults: () => ({ ...DEFAULT_LOAD_CONFIG, splitMode: 'fill', mainGpu: 0, ...(o.config ?? {}) }),
    unloadPreviousOnLoad: () => !!o.unloadPrevious,
    estimate: (model, _cfg, _kept, _moe, plan) => {
      h.estimateCalls.push({ plan })
      return estimateWith(model.id)
    },
    fillPlan: () => {
      h.fillCalls.push({ free: { ...h.free } })
      return { ...fakePlan(), ...o.plan }
    },
    ...(o.cacheBuild ? { engineOptions: { support: async () => ({ moeCache: 'yes', ngramSuffix: 'yes' }) } as unknown as EngineOptions } : {}),
    gpuReading: () => Object.entries(h.free).map(([i, f]) => ({ index: Number(i), freeBytes: f, totalBytes: 16 * G })),
    fitEstimate: o.fit ? (model, _cfg, freed) => o.fit!(model.id, freed, h) : undefined,
    refreshHardware: async () => {
      h.refreshes++
      return o.refresh ? o.refresh(h.refreshes, h) : true
    },
    vramSettleMs: 1,
    loadSettleMs: 50,
    pidFile: join(mkdtempSync(join(tmpdir(), 'rulz-fill-')), 'pids.json'),
    onChange: () => undefined,
    onError: () => undefined,
    spawnServer: (_exe, args) => {
      h.spawned.push(args)
      return new FakeServer() as unknown as ChildProcess
    },
    killProcess: (proc) => {
      setTimeout(() => (proc as unknown as FakeServer).emit('exit', 0), 1)
    }
  })
  live = h.mgr
  return h
}

describe('launch', () => {
  it('resolves the plan once, from one reading, and gives it to the arguments and the stored estimate', async () => {
    const h = harness()
    const inst = await h.mgr.load('a', { ...DEFAULT_LOAD_CONFIG, splitMode: 'fill', mainGpu: 0, contextLength: null })
    expect(h.fillCalls).toHaveLength(1)
    const args = h.spawned[0]
    expect(args[args.indexOf('--tensor-split') + 1]).toBe('30,11')
    expect(args[args.indexOf('--n-gpu-layers') + 1]).toBe('41')
    expect(args[args.indexOf('--ctx-size') + 1]).toBe('12288')
    // The one estimate stored at launch got the very same plan; a loaded instance keeps the user's own fill config.
    const stored = h.estimateCalls.filter((c) => c.plan !== undefined)
    expect(stored).toHaveLength(1)
    expect(stored[0].plan).toMatchObject({ tensorSplit: '30,11', contextLength: 12288 })
    expect(inst.config.splitMode).toBe('fill')
    expect(inst.config.contextLength).toBeNull()
    expect(h.fillCalls).toHaveLength(1)
  })

  it('says in the log when the automatic GPU cache is not needed, so a benchmark does not count the load as a cache run', async () => {
    const config: Partial<LoadConfig> = { moeCache: true }
    const h = harness({ cacheBuild: true, config, plan: { cacheUnneeded: true } })
    await h.mgr.load('a', null)
    expect(h.spawned[0]).not.toContain('--moe-cache-fit')
    expect(leftOutOptions(h.logOf('a'), { cpuMoe: 'cache' })).toContain('Automatic GPU cache was left out (the whole model fits')
    expect(leftOutOptions(h.logOf('a'), {})).toBe('')

    const on = harness({ cacheBuild: true, config, plan: { cacheOn: true } })
    await on.mgr.load('a', null)
    expect(on.spawned[0]).toContain('--moe-cache-fit')
    expect(leftOutOptions(on.logOf('a'), { cpuMoe: 'cache' })).toBe('')
  })

  it('leaves the other modes with no new reading and no plan', async () => {
    const h = harness({ config: { splitMode: 'auto' } })
    await h.mgr.load('a', null)
    expect(h.fillCalls).toHaveLength(0)
    expect(h.refreshes).toBe(0)
    expect(h.estimateCalls.every((c) => c.plan === undefined)).toBe(true)
    expect(h.spawned[0]).not.toContain('--tensor-split')
  })

  it('waits for memory that shows late after an unload, then plans from the settled reading', async () => {
    // a holds 8 GB of GPU0; nvidia-smi shows it freed only on the third reading.
    const h = harness({
      unloadPrevious: true,
      config: { splitMode: 'auto' },
      // Each reading shows a little more of the 4 GB that a held on GPU0, so the reading keeps changing until it is all back.
      refresh: (n, hh) => {
        hh.free[0] = 10 * G + Math.min(n, 3) * 1.5 * G
        return true
      }
    })
    h.free[0] = 10 * G
    const a = await h.mgr.load('a', null)
    expect(a.status).toBeDefined()
    // Load b in fill mode: a (4 GB on GPU0 by its stored estimate) goes first.
    h.refreshes = 0
    const mgr2 = h.mgr
    const fillCfg: LoadConfig = { ...DEFAULT_LOAD_CONFIG, splitMode: 'fill', mainGpu: 0 }
    await mgr2.load('b', fillCfg)
    expect(h.mgr.list().map((i) => i.modelId)).toEqual(['b'])
    expect(h.refreshes).toBeGreaterThanOrEqual(3)
    expect(h.fillCalls).toHaveLength(1)
    expect(h.fillCalls[0].free[0]).toBe(14.5 * G)
  })

  it('gives up waiting after a few readings when the memory never comes back', async () => {
    const h = harness({ unloadPrevious: true, config: { splitMode: 'auto' } })
    await h.mgr.load('a', null)
    h.refreshes = 0
    await h.mgr.load('b', { ...DEFAULT_LOAD_CONFIG, splitMode: 'fill', mainGpu: 0 })
    // Two equal readings that show nothing back yet may both be old, so they do not end the wait; the number of readings does.
    expect(h.refreshes).toBeGreaterThan(3)
    expect(h.refreshes).toBeLessThanOrEqual(7)
    expect(h.fillCalls).toHaveLength(1)
  })

  it('loads like Auto, and says why in the log, when no reading succeeds', async () => {
    const h = harness({ refresh: () => false })
    await h.mgr.load('a', null)
    expect(h.fillCalls).toHaveLength(0)
    expect(h.spawned[0]).not.toContain('--tensor-split')
    expect(h.estimateCalls.some((c) => c.plan === null)).toBe(true)
    expect(h.logOf('a').some((l) => l.startsWith('[fill]') && l.includes('automatic split'))).toBe(true)
  })

  it('adds a lower-limit suggestion to an out-of-memory failure of a fill load', async () => {
    loadingHealth = true
    let proc!: FakeServer
    const failing = new InstanceManager({
      engine: { resolveExe: async () => 'C:\\llama\\llama-server.exe' } as unknown as EngineService,
      getModel: (id) => entry(id),
      draftFor: () => undefined,
      getDefaults: () => ({ ...DEFAULT_LOAD_CONFIG, splitMode: 'fill', mainGpu: 1 }),
      unloadPreviousOnLoad: () => false,
      estimate: () => null,
      pidFile: join(mkdtempSync(join(tmpdir(), 'rulz-fill-')), 'pids.json'),
      onChange: () => undefined,
      onError: () => undefined,
      spawnServer: () => (proc = new FakeServer()) as unknown as ChildProcess,
      killProcess: () => undefined
    })
    live = failing
    const loading = failing.load('a', null).catch((e: Error) => e)
    await new Promise((r) => setTimeout(r, 30))
    proc.stderr.emit('data', Buffer.from('ggml_cuda_host_malloc: CUDA error: out of memory\n'))
    await new Promise((r) => setTimeout(r, 5))
    proc.emit('exit', 1)
    const err = (await loading) as Error
    expect(err.message).toContain('out of GPU memory')
    expect(err.message).toContain('GPU 1')
  })
})

describe('auto-unload with a fill load', () => {
  const memory = (): MemoryEstimate => estimateWith('z', { fill: { mainGpu: 0, gpus: [{ index: 0, name: 'g', layers: 20 }, { index: 1, name: 'g', layers: 10 }], cpuLayers: 11, layers: 41, contextLength: 8192, autoContext: false, limitBytes: 10 * G, limitGb: null, spill: 'memory' } })
  const none = (): MemoryEstimate => estimateWith('z', { fill: { mainGpu: 0, gpus: [{ index: 0, name: 'g', layers: 30 }, { index: 1, name: 'g', layers: 11 }], cpuLayers: 0, layers: 41, contextLength: 8192, autoContext: false, limitBytes: 10 * G, limitGb: null, spill: 'none' } })

  it('counts layers on the CPU because of short memory as not fitting, but not a spill the cap chose', () => {
    expect(fitsPerGpu(memory())).toBe(false)
    expect(fitsPerGpu(none())).toBe(true)
    expect(fitsPerGpu({ ...memory(), fill: { ...memory().fill!, spill: 'cap' } })).toBe(true)
  })

  it('offers idle models whatever GPU they use (a fill load uses them all), and unloads them when asked', async () => {
    const fit = (_id: string, freed: readonly string[], h: Harness): MemoryEstimate => (freed.length ? none() : (h.mgr.list().some((i) => i.modelId === 'idle1') ? memory() : none()))
    const h = harness({ fit })
    await h.mgr.load('idle1', { ...DEFAULT_LOAD_CONFIG, splitMode: 'single', mainGpu: 1 })
    const err = (await h.mgr.load('z', null, undefined, undefined, { autoUnload: 'ask' }).catch((e: unknown) => e)) as LoadNeedsUnloadError
    expect(err).toBeInstanceOf(LoadNeedsUnloadError)
    expect(err.plan.unload.map((u) => u.modelName)).toEqual(['idle1'])
    expect(err.plan.unload[0].gpus).toEqual([1])
    await h.mgr.load('z', null, undefined, undefined, { autoUnload: 'auto' }).catch(() => undefined)
  })

  it('goes ahead when only the cap puts layers on the CPU', async () => {
    const capped = (): MemoryEstimate => ({ ...memory(), fill: { ...memory().fill!, spill: 'cap' } })
    const h = harness({ fit: () => capped() })
    await h.mgr.load('idle1', { ...DEFAULT_LOAD_CONFIG, splitMode: 'single', mainGpu: 1 })
    await h.mgr.load('z', null, undefined, undefined, { autoUnload: 'ask' })
    expect(h.mgr.list().map((i) => i.modelId).sort()).toEqual(['idle1', 'z'])
  })

  it('explains a load that still spills after the unload, although no GPU is over its memory', async () => {
    // Before the unload the model fits once idle1 is given back; afterwards the reading still shows short memory.
    const fit = (_id: string, freed: readonly string[]): MemoryEstimate => (freed.length ? none() : memory())
    const h = harness({ fit })
    await h.mgr.load('idle1', { ...DEFAULT_LOAD_CONFIG, splitMode: 'single', mainGpu: 1 })
    const err = (await h.mgr.load('z', null, undefined, undefined, { autoUnload: 'auto' }).catch((e: unknown) => e)) as Error
    expect(err.message).toContain('still does not fit in GPU memory')
    expect(err.message).toContain('11 layers would run on the CPU')
    expect(err.message).not.toContain('()')
  })
})

// ---------- findings of the 0.83.0 review ----------

/** Costs straight from a size per position, with no overhead. */
const listCosts = (sizes: number[]): FillCosts => ({
  positions: sizes.length,
  bytes: (counts) => {
    const out = counts.map(() => 0)
    positionsOf(sizes.length, counts).forEach((g, i) => {
      if (g !== null) out[g] += sizes[i]
    })
    return out
  },
  cpuBytes: (cpu) => sizes.slice(0, cpu).reduce((a, b) => a + b, 0)
})
const solveList = (sizes: number[], budgets: number[], main: number) =>
  solveFill({
    freeBytes: budgets.map((b) => b / 0.95 + 1e-6),
    main,
    capBytes: null,
    fixedLayers: null,
    positions: sizes.length,
    contextLength: 4096,
    trained: 4096,
    kvKnown: true,
    costs: () => listCosts(sizes)
  })

describe('layers of different sizes on several GPUs', () => {
  it('finds a split on four GPUs that moving single layers around does not reach', () => {
    const r = solveList([1, 1, 1, 1, 1, 1, 4], [4, 3, 4, 3], 0)
    expect(r).toMatchObject({ gpuLayers: 7, feasible: true, spill: 'none' })
  })

  it('puts the whole model on the GPUs exactly when some split can, whichever GPU is filled first', () => {
    // A filled GPU in the middle: layers of one size and an output layer of another, as real models have (see bestFor).
    let seed = 11
    const rnd = (n: number): number => (seed = (seed * 48271) % 2147483647) % n
    const n = 7
    const canFit = (sizes: number[], budgets: number[]): boolean => {
      const costs = listCosts(sizes)
      const go = (c: number[], left: number): boolean =>
        c.length === budgets.length - 1
          ? costs.bytes([...c, left]).every((v, i) => v <= budgets[i])
          : Array.from({ length: left + 1 }, (_, k) => k).some((k) => go([...c, k], left - k))
      return go([], n)
    }
    for (const g of [3, 4])
      for (let main = 0; main < g; main++) {
        let possible = 0
        for (let t = 0; t < 300; t++) {
          const middle = main > 0 && main < g - 1
          const layer = 1 + rnd(6)
          const sizes = Array.from({ length: n }, (_, i) => (!middle ? 1 + rnd(9) : i === n - 1 ? layer + rnd(5) : layer))
          const most = Math.ceil(sizes.reduce((a, b) => a + b, 0) / (g - 1.3))
          const budgets = Array.from({ length: g }, () => 1 + rnd(most))
          const any = canFit(sizes, budgets)
          if (any) possible++
          const r = solveList(sizes, budgets, main)
          expect(r.feasible && r.gpuLayers === n, JSON.stringify({ sizes, budgets, main, counts: r.counts })).toBe(any)
        }
        expect(possible).toBeGreaterThan(5)
      }
  })
})

describe('fill with the automatic GPU cache', () => {
  const moe = makeModel({ layers: 40, layer: 0.5, expert: 0.4 })
  const free = (gb: number): FreeMemory => ({
    vramBytes: 2 * gb * GiB,
    ramBytes: 64 * GiB,
    gpus: [0, 1].map((index) => ({ index, name: 'GPU', freeBytes: gb * GiB, totalBytes: 24 * GiB }))
  })
  const config = cfg({ moeCache: true, cpuMoe: 'all', contextLength: 8192 })
  const argsFor = (plan: FillPlan | null): string[] =>
    buildServerArgs({ model: moe, config, port: 1, alias: 'm', fillPlan: plan, engineOptions: { moeCache: true, ngramSuffix: false } })

  it('loads without the cache, and with the experts on the GPUs, when the whole model fits', () => {
    const plan = planFill(moe, config, free(22))
    expect(plan).toMatchObject({ cacheOn: false, cacheUnneeded: true, cpuLayers: 0 })
    const args = argsFor(plan)
    expect(args).not.toContain('--moe-cache-fit')
    expect(args).not.toContain('--cpu-moe')
    const est = estimateMemory(moe, config, free(22), 0, 'yes', plan)
    expect(est.moeCache).toBeUndefined()
    expect(est.fill?.cacheUnneeded).toBe(true)
    // A build without the cache: not the same thing, and the model may well spill.
    expect(estimateMemory(moe, config, free(8), 0, 'no').fill?.cacheUnneeded).toBeUndefined()
  })

  it('keeps the cache when the model does not fit without it', () => {
    const plan = planFill(moe, config, free(8))
    expect(plan?.cacheOn).toBe(true)
    expect(argsFor(plan)).toContain('--moe-cache-fit')
  })
})
