// Benchmark calibration is pure: callers supply the current hardware and build.
import { comboConfig, median, type BenchmarkRun } from './benchmark'
import { PLE_TENSOR } from './ple'
import type { LoadConfig, MemoryEstimate, ModelEntry } from './types'

/** What a load keeps in system RAM: experts, override tensors, the per-layer embedding table, the layers left on the CPU, and a projector or draft set to the CPU. */
export const ramHeldBytes = (e: Pick<MemoryEstimate, 'cpuExpertBytes' | 'cpuOverrideBytes' | 'cpuLayerBytes' | 'pleFileBytes' | 'cpuExtraBytes'>): number =>
  e.cpuExpertBytes + (e.cpuOverrideBytes ?? 0) + (e.cpuLayerBytes ?? 0) + (e.pleFileBytes ?? 0) + (e.cpuExtraBytes ?? 0)

export interface GpuFree { index: number; name: string; freeBytes: number }
export interface VramSample {
  modelId: string
  /** Model file size at the run; unknown for runs saved before 0.45.0 (the model id, from its path, still matches). */
  modelSize?: number
  build?: string
  config: LoadConfig
  gpus: { index: number; name: string; peakMiB: number }[]
  raw: NonNullable<BenchmarkRun['results'][number]['estimate']>
  baselineFree?: { index: number; freeMiB: number }[]
  offloadedLayers?: { offloaded: number; total: number }
  date: number
  promptTokens: number
}

export function samplesFromRuns(runs: BenchmarkRun[]): Map<string, VramSample[]> {
  const index = new Map<string, VramSample[]>()
  for (const run of runs) for (const result of run.results) {
    // Basalt plans its own memory: its measurements say nothing about a llama.cpp estimate.
    if (run.engine === 'basalt') continue
    if (result.status !== 'ok' || result.peakVramMiB == null || !result.estimate || !result.perGpu?.length) continue
    const sample: VramSample = { modelId: run.modelId, modelSize: run.modelSize, 
      // A benchmark that varied the llama.cpp build says per result which one it ran on (null = the build did not say).
      build: result.engineVersion === undefined ? run.engineVersion : (result.engineVersion ?? undefined),
      config: comboConfig(run.base, result.combo), gpus: result.perGpu, raw: result.estimate,
      baselineFree: result.baselineFree, offloadedLayers: result.offloadedLayers, date: run.startedAt, promptTokens: run.prompt.promptTokens }
    const list = index.get(run.modelId)
    if (list) list.push(sample)
    else index.set(run.modelId, [sample])
  }
  return index
}

const ignored = new Set(['sampling', 'seed', 'threads', 'moeCacheKeep', 'draftMinTokens', 'draftPMin', 'draftSampling', 'ngramSuffix', 'decensor', 'decensorFile', 'decensorStrength', 'chatTemplateFile', 'useMlock', 'thinking', 'reasoningEffort', 'thinkingBudget', 'basalt'])
const placement = ['gpuLayers', 'cpuMoe', 'moeCache', 'overrideTensors', 'splitMode', 'mainGpu', 'tensorSplit', 'useMmproj', 'mmprojOnCpu', 'useDraft', 'draftGpu', 'draftFile', 'adapters', 'extraArgs'] as const
function stable(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(stable).join(',')}]`
  if (value && typeof value === 'object') return `{${Object.entries(value).sort(([a], [b]) => a.localeCompare(b)).map(([k, v]) => `${JSON.stringify(k)}:${stable(v)}`).join(',')}}`
  return JSON.stringify(value) ?? 'undefined'
}
// Runs saved before 0.69.0 have no moeCache: that is the same as off.
const valueOf = (c: LoadConfig, key: string): unknown => (key === 'moeCache' ? c.moeCache === true : (c as unknown as Record<string, unknown>)[key])
// An estimate compares its settings with every past measurement of the model, so only lists and objects are written out.
const sameValue = (a: unknown, b: unknown): boolean => a === b || stable(a) === stable(b)
function sameConfig(a: LoadConfig, b: LoadConfig): boolean {
  const keys = (c: LoadConfig): string[] => Object.keys(c).filter((k) => k !== 'moeCache' && !ignored.has(k))
  const of = keys(b)
  return sameValue(valueOf(a, 'moeCache'), valueOf(b, 'moeCache')) && keys(a).length === of.length && of.every((k) => Object.hasOwn(a, k) && sameValue(valueOf(a, k), valueOf(b, k)))
}
function samePlacement(a: LoadConfig, b: LoadConfig): boolean { return placement.every((key) => sameValue(valueOf(a, key), valueOf(b, key))) }
function compatible(s: VramSample, model: ModelEntry, gpus: GpuFree[]): boolean {
  return s.modelId === model.id && (s.modelSize === undefined || s.modelSize === model.sizeBytes) && s.gpus.length === gpus.length &&
    gpus.every((g) => s.gpus.some((p) => p.index === g.index && p.name === g.name))
}
function peak(s: VramSample, raw: MemoryEstimate): number {
  return raw.perGpu.reduce((n, g) => n + (s.gpus.find((p) => p.index === g.index)?.peakMiB ?? 0) * 1048576, 0)
}
function trim(samples: VramSample[], value: (s: VramSample) => number): VramSample[] {
  if (samples.length < 3) return samples
  const m = median(samples.map(value))
  if (m === undefined) return []
  return samples.filter((s) => Math.abs(value(s) - m) <= Math.abs(m) * 0.25)
}

/** Apply only evidence for the same file, devices and build; never alter the raw input. */
export function calibrate(raw: MemoryEstimate, cfg: LoadConfig, model: ModelEntry, samples: VramSample[], gpus: GpuFree[], build?: string): MemoryEstimate {
  // The cache's size depends on what is free, not on the config: a measurement of it says nothing about another load.
  // Likewise "fill one GPU first": where its layers go depends on the memory that is free, so a measurement of it says nothing
  // about another load, and one taken in another mode must not correct it (nor may a fill run correct the other modes).
  if (!raw.perGpu.length || !gpus.length || cfg.moeCache || cfg.splitMode === 'fill') return raw
  let pool = samples.filter((s) => s.config.splitMode !== 'fill' && compatible(s, model, gpus) && raw.perGpu.every((g) => s.gpus.some((p) => p.index === g.index)))
  const current = build === undefined ? [] : pool.filter((s) => s.build === build)
  const otherBuild = build !== undefined && !current.length
  if (current.length) pool = current
  else {
    const newest = pool.filter((s) => s.build).sort((a, b) => b.date - a.date)[0]?.build
    pool = newest ? pool.filter((s) => s.build === newest) : []
  }
  const exact = pool.filter((s) => sameConfig(s.config, cfg) &&
    (!(cfg.gpuLayers === 'auto' || cfg.contextLength === null || (cfg.splitMode === 'auto' && raw.perGpu.length > 1)) ||
      (s.baselineFree && gpus.every((g) => { const b = s.baselineFree?.find((x) => x.index === g.index); return b !== undefined && g.freeBytes >= b.freeMiB * 1048576 }))))
  let selected: VramSample[]
  let bytes: number[]
  let kind: 'measured' | 'corrected'
  if (exact.length) {
    const best = exact.reduce((a, b) => peak(a, raw) >= peak(b, raw) ? a : b)
    selected = exact
    bytes = cfg.splitMode === 'auto' && raw.perGpu.length > 1
      ? raw.perGpu.map((g) => raw.gpuBytes ? peak(best, raw) * g.bytes / raw.gpuBytes : 0)
      : raw.perGpu.map((g) => (best.gpus.find((p) => p.index === g.index)?.peakMiB ?? 0) * 1048576)
    kind = 'measured'
    selected = [best]
  } else {
    // A correction is the measurement minus the estimate of that time. Before 0.88.3 the estimate was too high for hybrid models
    // and with tensors kept in RAM, and before 0.95.1 for models with a per-layer embedding table, so that difference would make
    // today's estimate far too low.
    const sizes = model.info?.tensorSizes
    const since = sizes && PLE_TENSOR in sizes ? 3 : model.info?.recurrentLayers || cfg.overrideTensors?.trim() ? 2 : 1
    // Before version 4 the estimate counted the window of a sliding-window model once for all parallel requests, so the difference
    // holds cache that today's estimate counts itself.
    const sinceFor = (s: VramSample): number => (model.info?.slidingWindow && s.config.parallel > 1 ? 4 : since)
    pool = pool.filter((s) => (s.raw.version ?? 1) >= sinceFor(s) && samePlacement(s.config, cfg) && s.config.contextLength !== null &&
      (s.config.gpuLayers !== 'auto' || (s.offloadedLayers && s.offloadedLayers.offloaded === s.offloadedLayers.total)))
    const batch = pool.filter((s) => s.config.batchSize === cfg.batchSize && s.config.ubatchSize === cfg.ubatchSize)
    if (batch.length) pool = batch
    const totalOnly = cfg.splitMode === 'auto' && raw.perGpu.length > 1
    const offset = (s: VramSample): number => peak(s, raw) - s.raw.gpuBytes
    if (totalOnly) {
      selected = trim(pool, offset)
      if (!selected.length) return raw
      const delta = Math.max(...selected.map(offset))
      bytes = raw.perGpu.map((g) => Math.max(0, g.bytes + (raw.gpuBytes ? delta * g.bytes / raw.gpuBytes : 0)))
    } else {
      const rawOn = (s: VramSample, index: number): number | undefined =>
        s.raw.perGpu?.find((g) => g.index === index)?.bytes ?? (raw.perGpu.length === 1 && raw.perGpu[0].index === index ? s.raw.gpuBytes : undefined)
      const contributing = new Set<VramSample>()
      bytes = raw.perGpu.map((g) => {
        const eligible = pool.filter((s) => rawOn(s, g.index) !== undefined)
        const gpuOffset = (s: VramSample): number => (s.gpus.find((p) => p.index === g.index)?.peakMiB ?? 0) * 1048576 - rawOn(s, g.index)!
        const kept = trim(eligible, gpuOffset)
        kept.forEach((s) => contributing.add(s))
        return kept.length ? Math.max(0, g.bytes + Math.max(...kept.map(gpuOffset))) : g.bytes
      })
      selected = [...contributing]
      if (!selected.length) return raw
    }
    kind = 'corrected'
  }
  const perGpu = raw.perGpu.map((g, i) => ({ ...g, bytes: bytes[i] }))
  const gpuBytes = bytes.reduce((a, b) => a + b, 0)
  const totalBytes = Math.max(0, raw.totalBytes + gpuBytes - raw.gpuBytes)
  let verdict: MemoryEstimate['verdict'] = 'unknown'
  if (raw.freeVramBytes !== null) {
    if (ramHeldBytes(raw) > raw.freeRamBytes * 0.8) verdict = 'tight'
    else if (perGpu.every((g) => g.bytes <= g.freeBytes * 0.95)) verdict = 'fits'
    else if (cfg.gpuLayers === 'auto' && totalBytes <= raw.freeVramBytes + raw.freeRamBytes * 0.8) verdict = 'partial'
    else verdict = 'tight'
  }
  const newest = selected.reduce((a, b) => a.date >= b.date ? a : b)
  return { ...raw, gpuBytes, totalBytes, perGpu, verdict, calibration: { kind, rawGpuBytes: raw.gpuBytes, samples: selected.length,
    newest: newest.date, promptTokens: newest.promptTokens, otherBuild, offsetBytes: gpuBytes - raw.gpuBytes } }
}
