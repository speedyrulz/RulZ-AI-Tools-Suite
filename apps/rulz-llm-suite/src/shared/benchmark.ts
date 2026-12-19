// Load-settings benchmark: one fixed prompt run over every combination of a few load settings, measuring
// speed and VRAM, so the settings can be chosen by measurement instead of by the estimate alone.
// Pure; shared by main and renderer.
import type { EngineBuildChoice, KvCacheType, LoadConfig, MemoryEstimate } from './types'
import { KV_CACHE_TYPES } from './types'

/** The settings a benchmark can vary. */
export type BenchAxisKey =
  | 'gpuLayers'
  /** How the model is spread over the GPUs: all of them, one card, or one card filled first. Sets splitMode, mainGpu and fillLimitGb. */
  | 'gpus'
  /** 'cache' = the automatic GPU cache for the experts (moeCache true, cpuMoe off). */
  | 'cpuMoe'
  /** Sets both cacheTypeK and cacheTypeV. */
  | 'cacheType'
  /** 'off' = useDraft false; a number = useDraft true with that many draft tokens per step. */
  | 'draft'
  /** Faster repeated text (LoadConfig.ngramSuffix). */
  | 'ngramSuffix'
  | 'contextLength'
  | 'batchSize'
  | 'ubatchSize'
  /** The llama.cpp build to load with (LoadConfig.engineDir). */
  | 'engineDir'

/** One way of spreading the model over the GPUs. */
export type BenchGpuChoice =
  | { mode: 'auto' }
  | { mode: 'single'; gpu: number }
  /** limitGb: most GB (1024^3) to put on the card; null = as much as is safely free. */
  | { mode: 'fill'; gpu: number; limitGb: number | null }

export interface BenchAxisValues {
  gpuLayers: LoadConfig['gpuLayers']
  gpus: BenchGpuChoice
  cpuMoe: LoadConfig['cpuMoe'] | 'cache'
  cacheType: KvCacheType
  draft: 'off' | number
  ngramSuffix: boolean
  /** null = Auto (fit). */
  contextLength: number | null
  /** null = llama.cpp's default. */
  batchSize: number | null
  ubatchSize: number | null
  /** The folder of the build's llama-server; '' = the app's engine. */
  engineDir: string
}

export const BENCH_AXIS_KEYS: readonly BenchAxisKey[] = [
  'gpuLayers',
  'gpus',
  'cpuMoe',
  'cacheType',
  'draft',
  'ngramSuffix',
  'contextLength',
  'batchSize',
  'ubatchSize',
  'engineDir'
]

/** One varied setting and the values to try, in the order given. */
export type BenchAxis = { [K in BenchAxisKey]: { key: K; values: BenchAxisValues[K][] } }[BenchAxisKey]

/** One combination: a value for each varied setting. Settings not in it keep the base config's value. */
export type BenchCombo = Partial<BenchAxisValues>

export interface BenchPrompt {
  /** Prompt length in tokens (the prompt is built and cut to this many with the model's own tokenizer). */
  promptTokens: number
  /** Tokens generated per measurement (end-of-text is ignored, so every measurement writes this many). */
  genTokens: number
  /** Timed measurements per combination, after one untimed warm-up request; results are medians. */
  repeats: number
}

export const BENCH_PROMPT_DEFAULTS: BenchPrompt = { promptTokens: 2048, genTokens: 128, repeats: 2 }
export const BENCH_PROMPT_TOKENS = [512, 2048, 8192] as const
export const MAX_BENCH_COMBOS = 48
export const MAX_BENCH_AXIS_VALUES = 8
/** Which way of estimating a saved estimate was made with; unset = before 0.85.1, which counted too much for some models (see calibrate). */
export const ESTIMATE_VERSION = 2

/** Why a combination that the estimate calls too big was not tried (the table shows other skip reasons in full). */
export const SKIP_ESTIMATE_ERROR = 'Skipped: the estimate says this would not fit.'
/** Saved runs kept (newest first). */
export const MAX_BENCH_RUNS = 100

export interface BenchmarkRequest {
  modelId: string
  /** Settings every combination starts from (normally the model's saved defaults or the form's values). */
  base: LoadConfig
  axes: BenchAxis[]
  prompt: BenchPrompt
  /** Skip combinations the memory estimate calls likely out of memory ('tight'), instead of trying them. */
  skipLikelyOom: boolean
  /** Shown in the run list. */
  label: string
}

export type BenchResultStatus =
  | 'pending'
  | 'running'
  | 'ok'
  /** The model failed to load or a request failed. */
  | 'failed'
  /** Skipped because the estimate said it would not fit (skipLikelyOom). */
  | 'skipped'
  /** The run was stopped before or during this combination. */
  | 'stopped'

export interface BenchGpuPeak {
  index: number
  name: string
  /** Highest memory.used seen while this combination was loaded, minus memory.used before it loaded. */
  peakMiB: number
}

export interface BenchResult {
  combo: BenchCombo
  status: BenchResultStatus
  error?: string
  /** From starting llama-server until it answered as ready. */
  loadMs?: number
  /** Context size the server reported once ready. */
  contextLength?: number | null
  /** Median wall time from sending the request until the first generated token arrived. */
  ttftMs?: number
  /** Median prompt processing speed (llama-server timings.prompt_per_second). */
  promptTps?: number
  /** Median generation speed (timings.predicted_per_second). */
  genTps?: number
  /** Drafted tokens accepted / drafted, summed over the timed measurements; null when nothing was drafted. */
  draftAcceptance?: number | null
  /** Sum over GPUs of BenchGpuPeak.peakMiB. Null when nvidia-smi is unavailable. */
  peakVramMiB?: number | null
  perGpu?: BenchGpuPeak[]
  /**
   * llama.cpp build this combination ran on, set when the combination chose the build (the engineDir setting is varied):
   * null = the build did not say its version. Absent = the run's engineVersion applies.
   */
  engineVersion?: string | null
  /** The memory estimate for this combination's config, made just before loading it. */
  estimate?: Pick<MemoryEstimate, 'gpuBytes' | 'totalBytes' | 'verdict' | 'cpuExpertBytes'> & { perGpu?: { index: number; bytes: number }[]; kvBytes?: number | null; contextLength?: number | null; version?: number }
  baselineFree?: { index: number; freeMiB: number }[]
  offloadedLayers?: { offloaded: number; total: number }
}

export type BenchRunStatus = 'running' | 'done' | 'stopped' | 'failed'

export interface BenchmarkRun {
  id: string
  modelId: string
  modelName: string
  modelSize?: number
  label: string
  startedAt: number
  finishedAt?: number
  status: BenchRunStatus
  /** Why the whole run failed (engine missing, model gone); per-combination errors are on the results. */
  error?: string
  base: LoadConfig
  axes: BenchAxis[]
  prompt: BenchPrompt
  skipLikelyOom: boolean
  /** One per combination, in expandCombos order. */
  results: BenchResult[]
  /** llama.cpp build of the base settings (EngineInfo.version), when known. A combination that varies the build has its own (BenchResult.engineVersion). */
  engineVersion?: string
  /** Names of the llama.cpp builds the run can name, by engineDir ('' = the app's engine); only when builds are involved. */
  buildLabels?: Record<string, string>
}

/** "b13411" from llama-server's version line ("13411 (a1b2c3d)"), or the line itself. */
export function shortBuildVersion(v: string | undefined): string {
  const n = /^\s*(\d+)\b/.exec(v ?? '')?.[1]
  return n ? `b${n}` : (v ?? '').trim()
}

/** The last folder of a path, as a name for a build that has no version. */
function folderName(dir: string): string {
  return dir.split(/[\\/]/).filter(Boolean).pop() ?? dir
}

/** A name for each build (by engineDir), from its version: "App engine b13411", "b13411", "b13400 (previous)"; the folder when it has none. */
export function benchBuildLabels(choices: EngineBuildChoice[]): Record<string, string> {
  const named = choices.map((c) => {
    const version = shortBuildVersion(c.version)
    const name = version || (c.dir ? folderName(c.dir) : 'version unknown')
    const label = c.source === 'app' ? `App engine ${name}` : c.source === 'previous' ? `${name} (previous)` : name
    return { dir: c.dir, label }
  })
  const out: Record<string, string> = {}
  for (const n of named) {
    // Two builds with one version stay apart by their folders.
    const twin = named.some((o) => o !== n && o.label === n.label)
    out[n.dir] = twin && n.dir ? `${n.label} (${folderName(n.dir)})` : n.label
  }
  return out
}

/** Every combination of the axes' values (cartesian product), first axis varying slowest. [{}] for no axes. */
export function expandCombos(axes: BenchAxis[]): BenchCombo[] {
  let out: BenchCombo[] = [{}]
  for (const axis of axes) {
    if (!axis.values.length) continue
    const next: BenchCombo[] = []
    for (const combo of out) for (const v of axis.values) next.push({ ...combo, [axis.key]: v })
    out = next
  }
  return out
}

/** How many combinations the axes make, without building them. */
export function comboCount(axes: BenchAxis[]): number {
  return axes.reduce((n, a) => (a.values.length ? n * a.values.length : n), 1)
}

/** The load config a combination runs with. */
export function comboConfig(base: LoadConfig, combo: BenchCombo): LoadConfig {
  const cfg: LoadConfig = { ...base, sampling: { ...base.sampling }, adapters: base.adapters.map((a) => ({ ...a })) }
  if (combo.gpuLayers !== undefined) cfg.gpuLayers = combo.gpuLayers
  if (combo.gpus !== undefined) {
    const g = combo.gpus
    if (g.mode === 'auto') cfg.splitMode = 'auto'
    else if (g.mode === 'single') {
      cfg.splitMode = 'single'
      cfg.mainGpu = g.gpu
    } else {
      cfg.splitMode = 'fill'
      cfg.mainGpu = g.gpu
      cfg.fillLimitGb = g.limitGb
    }
  }
  if (combo.cpuMoe !== undefined) {
    // The varied MoE offload is what runs: the automatic cache is on only when it is the chosen value, as in the load form
    // (the cache replaces the offload setting).
    if (combo.cpuMoe === 'cache') {
      cfg.cpuMoe = 'off'
      cfg.moeCache = true
    } else {
      cfg.cpuMoe = combo.cpuMoe
      cfg.moeCache = false
    }
  }
  if (combo.cacheType !== undefined) {
    cfg.cacheTypeK = combo.cacheType
    cfg.cacheTypeV = combo.cacheType
  }
  if (combo.draft !== undefined) {
    if (combo.draft === 'off') cfg.useDraft = false
    else {
      cfg.useDraft = true
      cfg.draftTokens = combo.draft
    }
  }
  if (combo.ngramSuffix !== undefined) cfg.ngramSuffix = combo.ngramSuffix
  if (combo.contextLength !== undefined) cfg.contextLength = combo.contextLength
  if (combo.batchSize !== undefined) cfg.batchSize = combo.batchSize
  if (combo.ubatchSize !== undefined) cfg.ubatchSize = combo.ubatchSize
  if (combo.engineDir !== undefined) cfg.engineDir = combo.engineDir
  return cfg
}

/** "all GPUs", "only GPU 1", "fill GPU 1 to 12 GB", "fill GPU 1 (auto limit)". */
export function gpuChoiceLabel(g: BenchGpuChoice): string {
  if (g.mode === 'auto') return 'all GPUs'
  if (g.mode === 'single') return `only GPU ${g.gpu}`
  return g.limitGb === null ? `fill GPU ${g.gpu} (auto limit)` : `fill GPU ${g.gpu} to ${g.limitGb} GB`
}

/** The name of a build by its engineDir: from the run's labels when it has them, else the folder ('' = the app's engine). */
export function buildNameFor(dir: string, buildLabels?: Record<string, string>): string {
  return buildLabels?.[dir] ?? (dir.trim() ? folderName(dir.trim()) : "app's engine")
}

/** Short text for one axis value, e.g. "all", "q8_0", "draft 3", "auto". Builds are named from buildLabels (BenchmarkRun.buildLabels). */
export function axisValueLabel<K extends BenchAxisKey>(key: K, value: BenchAxisValues[K], buildLabels?: Record<string, string>): string {
  if (value === null) return key === 'contextLength' ? 'auto' : 'default'
  if (key === 'draft') return value === 'off' ? 'off' : `${value}`
  if (key === 'cpuMoe' && value === 'cache') return 'automatic GPU cache'
  if (key === 'ngramSuffix') return value ? 'on' : 'off'
  if (key === 'gpus') return gpuChoiceLabel(value as BenchGpuChoice)
  if (key === 'engineDir') return buildNameFor(String(value), buildLabels)
  if (key === 'contextLength' && typeof value === 'number') return value % 1024 === 0 ? `${value / 1024}K` : `${value}`
  return String(value)
}

export const BENCH_AXIS_NAMES: Record<BenchAxisKey, string> = {
  gpuLayers: 'GPU layers',
  gpus: 'GPUs',
  cpuMoe: 'MoE offload',
  cacheType: 'KV cache',
  draft: 'Draft tokens',
  ngramSuffix: 'Faster repeated text',
  contextLength: 'Context',
  batchSize: 'Batch',
  ubatchSize: 'Micro-batch',
  engineDir: 'llama.cpp build'
}

/** "GPU layers all · KV cache q8_0" for a combination, in BENCH_AXIS_KEYS order; "Base settings" for {}. */
export function comboLabel(combo: BenchCombo, buildLabels?: Record<string, string>): string {
  const parts: string[] = []
  for (const key of BENCH_AXIS_KEYS) {
    if (!(key in combo)) continue
    const v = combo[key] as BenchAxisValues[typeof key]
    parts.push(`${BENCH_AXIS_NAMES[key]} ${axisValueLabel(key, v, buildLabels)}`)
  }
  return parts.length ? parts.join(' · ') : 'Base settings'
}

/** Median of the finite numbers; undefined when there are none. */
export function median(values: number[]): number | undefined {
  const xs = values.filter((v) => Number.isFinite(v)).sort((a, b) => a - b)
  if (!xs.length) return undefined
  const mid = Math.floor(xs.length / 2)
  return xs.length % 2 ? xs[mid] : (xs[mid - 1] + xs[mid]) / 2
}

const isIntIn = (v: unknown, lo: number, hi: number): v is number =>
  typeof v === 'number' && Number.isInteger(v) && v >= lo && v <= hi

/** The GB a fill limit may name: the same range the load settings and the API take. */
export const MIN_FILL_LIMIT_GB = 0.5
export const MAX_FILL_LIMIT_GB = 1024
const MAX_GPU_INDEX = 63

function validGpuChoice(v: unknown): boolean {
  if (typeof v !== 'object' || v === null || Array.isArray(v)) return false
  const g = v as Record<string, unknown>
  const keys = Object.keys(g).sort().join(',')
  if (g.mode === 'auto') return keys === 'mode'
  if (g.mode === 'single') return keys === 'gpu,mode' && isIntIn(g.gpu, 0, MAX_GPU_INDEX)
  if (g.mode === 'fill')
    return (
      keys === 'gpu,limitGb,mode' &&
      isIntIn(g.gpu, 0, MAX_GPU_INDEX) &&
      (g.limitGb === null || (typeof g.limitGb === 'number' && Number.isFinite(g.limitGb) && g.limitGb >= MIN_FILL_LIMIT_GB && g.limitGb <= MAX_FILL_LIMIT_GB))
    )
  return false
}

/** A value as text for finding repeats: objects with their keys in order, so { a, b } and { b, a } are one value. */
function valueKey(v: unknown): string {
  if (v && typeof v === 'object' && !Array.isArray(v))
    return `{${Object.keys(v).sort().map((k) => `${JSON.stringify(k)}:${valueKey((v as Record<string, unknown>)[k])}`).join(',')}}`
  return JSON.stringify(v)
}

/** Whether one axis value is allowed for its key. */
export function validAxisValue(key: BenchAxisKey, v: unknown): boolean {
  switch (key) {
    case 'gpuLayers':
      return v === 'auto' || v === 'all' || isIntIn(v, 0, 1000)
    case 'gpus':
      return validGpuChoice(v)
    case 'cpuMoe':
      return v === 'off' || v === 'all' || v === 'cache' || isIntIn(v, 1, 1000)
    case 'cacheType':
      return typeof v === 'string' && (KV_CACHE_TYPES as string[]).includes(v)
    case 'draft':
      return v === 'off' || isIntIn(v, 1, 64)
    case 'ngramSuffix':
      return typeof v === 'boolean'
    case 'engineDir':
      // Only the shape here; the runner checks that the folder is one of the builds the app offers.
      return typeof v === 'string' && v.length <= 1000 && !v.includes('\0')
    case 'contextLength':
      return v === null || isIntIn(v, 512, 4_194_304)
    case 'batchSize':
    case 'ubatchSize':
      return v === null || isIntIn(v, 1, 65_536)
  }
}

/**
 * Checks a request's axes and prompt. Returns the problem as text, or null when it can run. Each key may
 * appear once, with 1..MAX_BENCH_AXIS_VALUES distinct valid values, and the product must stay within
 * MAX_BENCH_COMBOS.
 */
export function benchRequestProblem(req: Pick<BenchmarkRequest, 'axes' | 'prompt'>): string | null {
  const seen = new Set<BenchAxisKey>()
  for (const axis of req.axes) {
    if (!BENCH_AXIS_KEYS.includes(axis.key)) return `Unknown setting: ${String(axis.key)}`
    if (seen.has(axis.key)) return `${BENCH_AXIS_NAMES[axis.key]} is listed twice.`
    seen.add(axis.key)
    const values = axis.values as unknown[]
    if (!values.length) return `Pick at least one value for ${BENCH_AXIS_NAMES[axis.key]}.`
    if (values.length > MAX_BENCH_AXIS_VALUES)
      return `At most ${MAX_BENCH_AXIS_VALUES} values for ${BENCH_AXIS_NAMES[axis.key]}.`
    if (new Set(values.map(valueKey)).size !== values.length)
      return `${BENCH_AXIS_NAMES[axis.key]} has the same value twice.`
    const bad = values.find((v) => !validAxisValue(axis.key, v))
    if (bad !== undefined) return `${BENCH_AXIS_NAMES[axis.key]}: ${JSON.stringify(bad)} is not allowed.`
  }
  const n = comboCount(req.axes)
  if (n > MAX_BENCH_COMBOS) return `${n} combinations; at most ${MAX_BENCH_COMBOS}. Remove some values.`
  const p = req.prompt
  if (!isIntIn(p.promptTokens, 16, 131_072)) return 'Prompt length must be 16 to 131072 tokens.'
  if (!isIntIn(p.genTokens, 8, 4096)) return 'Generated tokens must be 8 to 4096.'
  if (!isIntIn(p.repeats, 1, 10)) return 'Repeats must be 1 to 10.'
  return null
}

/** The fastest finished result by generation speed (ties: lower peak VRAM), or null when none finished. */
export function bestResult(results: BenchResult[]): BenchResult | null {
  let best: BenchResult | null = null
  for (const r of results) {
    if (r.status !== 'ok' || r.genTps === undefined) continue
    if (
      !best ||
      r.genTps > (best.genTps ?? 0) ||
      (r.genTps === best.genTps && (r.peakVramMiB ?? Infinity) < (best.peakVramMiB ?? Infinity))
    )
      best = r
  }
  return best
}
