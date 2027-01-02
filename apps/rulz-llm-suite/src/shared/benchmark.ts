// Load-settings benchmark: the same prompts run over every combination of a few load settings, measuring
// speed and VRAM, so the settings can be chosen by measurement instead of by the estimate alone.
// Pure; shared by main and renderer.
import { hasLookup, isBasalt, kvFormatsOf } from './basalt'
import type { EngineBuildChoice, KvCacheType, LoadConfig, MemoryEstimate, ModelEntry } from './types'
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
  /** The format of a Basalt model's KV cache (LoadConfig.basalt.kv), one of kvFormatsOf. */
  | 'kvFormat'
  /**
   * 'off' = useDraft false; a number = useDraft true with that many draft tokens per step. A Basalt model: 'off' = no drafter;
   * a number = the draft window (LoadConfig.basalt.draftWindow).
   */
  | 'draft'
  /** Least confidence the draft needs to go on drafting (LoadConfig.draftPMin). Measured with the draft on. */
  | 'draftPMin'
  /** Faster repeated text (LoadConfig.ngramSuffix; a Basalt model's prompt lookup, LoadConfig.basalt.suffixDraft). */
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
  kvFormat: string
  draft: 'off' | number
  /** 0 to 1; null = llama.cpp's default. */
  draftPMin: number | null
  ngramSuffix: boolean
  /** null = Auto (fit). */
  contextLength: number | null
  /** null = llama.cpp's default. */
  batchSize: number | null
  ubatchSize: number | null
  /** The folder of the build's llama-server; '' = the app's engine. */
  engineDir: string
}

/** What can be varied for a llama.cpp model. */
export const BENCH_AXIS_KEYS: readonly BenchAxisKey[] = [
  'gpuLayers',
  'gpus',
  'cpuMoe',
  'cacheType',
  'draft',
  'draftPMin',
  'ngramSuffix',
  'contextLength',
  'batchSize',
  'ubatchSize',
  'engineDir'
]

/** What can be varied for a Basalt model; Basalt works out the rest itself or does not have it. */
export const BASALT_AXIS_KEYS: readonly BenchAxisKey[] = ['kvFormat', 'draft', 'ngramSuffix', 'contextLength']

/** Every setting there is, in the order they are named and shown. */
const ALL_AXIS_KEYS: readonly BenchAxisKey[] = BENCH_AXIS_KEYS.flatMap((k): BenchAxisKey[] => (k === 'cacheType' ? [k, 'kvFormat'] : [k]))

/** The draft windows Basalt takes (LoadConfig.basalt.draftWindow). */
export const MIN_DRAFT_WINDOW = 2
export const MAX_DRAFT_WINDOW = 32

/** One varied setting and the values to try, in the order given. */
export type BenchAxis = { [K in BenchAxisKey]: { key: K; values: BenchAxisValues[K][] } }[BenchAxisKey]

/** One combination: a value for each varied setting. Settings not in it keep the base config's value. */
export type BenchCombo = Partial<BenchAxisValues>

/**
 * A kind of text the model writes in a measurement. What a model writes decides how much speculative decoding and
 * Faster repeated text help, so each kind is measured on its own:
 * - conversation: the answer to a practical question, in the model's own chat format;
 * - structured: more records of a JSON array (highly predictable);
 * - prose: the next paragraphs of a short story;
 * - copy: the notes in the prompt again, word for word. The best case for drafting and Faster repeated text, as when a
 *   model hands back a long text or file it was given; not ticked to start with, since it would lift the headline speed.
 */
export type BenchTextKind = 'conversation' | 'structured' | 'prose' | 'copy'

/** In the order they are measured and shown. */
export const BENCH_TEXT_KINDS: readonly BenchTextKind[] = ['conversation', 'structured', 'prose', 'copy']

export const BENCH_KIND_NAMES: Record<BenchTextKind, string> = {
  conversation: 'Conversation',
  structured: 'Structured',
  prose: 'Prose',
  copy: 'Copying'
}

/** What the model writes for each kind, for the form and the table. */
export const BENCH_KIND_HINTS: Record<BenchTextKind, string> = {
  conversation: 'a chat answer to a practical question',
  structured: 'more records of a JSON list',
  prose: 'the next part of a short story',
  copy: 'the notes in the prompt again, word for word'
}

/** The seed of the kinds that are sampled, so every repeat and every combination draws the same random numbers. */
export const BENCH_SEED = 4242

/**
 * How each kind is sampled (the convention of the Basalt engine's benchmark): conversation and prose at temperature 0.6
 * with a fixed seed, as such text is written in real use; structured text and copies at temperature 0, where the seed
 * plays no part.
 * Everything else about sampling is what the model was loaded with.
 */
export const BENCH_KIND_SAMPLING: Record<BenchTextKind, { temperature: number; seed?: number }> = {
  conversation: { temperature: 0.6, seed: BENCH_SEED },
  structured: { temperature: 0 },
  prose: { temperature: 0.6, seed: BENCH_SEED },
  copy: { temperature: 0 }
}

export interface BenchPrompt {
  /** Prompt length in tokens (the prompt is built and cut to this many with the model's own tokenizer). */
  promptTokens: number
  /**
   * Tokens generated per measurement. llama.cpp ignores end-of-text, so every measurement writes this many; Basalt cannot, so
   * there it is the most a reply may have (BenchResult.chat says what the replies had).
   */
  genTokens: number
  /** Timed measurements per kind of text in each combination, after one untimed warm-up request; results are medians. */
  repeats: number
  /**
   * The kinds of text measured (in BENCH_TEXT_KINDS order, whatever their order here). Absent on a run saved before the
   * kinds existed: that run was measured with one prompt, a single sentence repeated up to the prompt length, at
   * temperature 0.
   */
  kinds?: BenchTextKind[]
}

export const BENCH_PROMPT_DEFAULTS: BenchPrompt & { kinds: BenchTextKind[] } = { promptTokens: 2048, genTokens: 128, repeats: 2, kinds: ['conversation', 'structured', 'prose'] }
export const BENCH_PROMPT_TOKENS = [512, 2048, 8192] as const
/** The shortest prompt a run with kinds can use: each kind's own text (a few hundred tokens) has to fit in it whole. */
export const MIN_KIND_PROMPT_TOKENS = 512
export const MAX_BENCH_COMBOS = 48
export const MAX_BENCH_AXIS_VALUES = 8
/** Which way of estimating a saved estimate was made with; unset = before 0.88.3, 2 = before 0.95.1, 3 = one window for all parallel requests: wrong for some models (see calibrate). */
export const ESTIMATE_VERSION = 4

/** Why a combination that the estimate calls too big was not tried (the table shows other skip reasons in full). */
export const SKIP_ESTIMATE_ERROR = 'Skipped: the estimate says this would not fit.'
/** Saved runs kept (newest first). */
export const MAX_BENCH_RUNS = 100

export interface BenchmarkRequest {
  modelId: string
  /** Settings every combination starts from (normally the model's saved defaults or the form's values). */
  base: LoadConfig
  axes: BenchAxis[]
  /** A new run always says what to write (at least one kind). */
  prompt: BenchPrompt & { kinds: BenchTextKind[] }
  /** Skip combinations the memory estimate calls likely out of memory ('tight'), instead of trying them. */
  skipLikelyOom: boolean
  /** Shown in the run list. */
  label: string
}

/** Models in one queue. */
export const MAX_BENCH_SERIES = 8

/** Which queue a run belongs to (several models benchmarked one after another). */
export interface BenchSeries {
  id: string
  /** This run's model in modelIds. */
  index: number
  /** Every model of the queue, in order; also the ones that never got a run. */
  modelIds: string[]
}

/** A queue of runs, one request per model. */
export interface BenchSeriesRequest {
  requests: BenchmarkRequest[]
  /** Runs these models again as part of an earlier queue; absent = a new queue. */
  series?: Pick<BenchSeries, 'id' | 'modelIds'>
}

/**
 * The benchmark in progress, from Start until everything is unloaded and the model gate is free. This, not a run with the
 * status 'running', says whether a benchmark is active: between two models of a queue no run has that status.
 */
export interface BenchActive {
  /** The queue; null for a benchmark of one model. */
  seriesId: string | null
  /** The models being benchmarked now, in order (when a queue is run again, only the ones that are repeated). */
  modelIds: string[]
  /** The model at work, in modelIds. */
  index: number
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

/** The middle, smallest and largest value of one figure over the repeats. */
export interface BenchSpread {
  median: number
  min: number
  max: number
}

/** What one combination measured for one kind of text. */
export interface BenchKindResult {
  /** Generation speed (llama-server timings.predicted_per_second) over the repeats. */
  genTps: BenchSpread
  /** Drafted tokens accepted / drafted of each repeat that drafted (timings.draft_n_accepted / draft_n); null when none did. */
  draftAcceptance: BenchSpread | null
}

/** The smallest and the largest value of a count over the timed requests. */
export interface BenchRange {
  min: number
  max: number
}

/** What the requests of a combination came to when it was measured with chat requests (Basalt), as the engine counted them. */
export interface BenchChatCounts {
  /** Tokens of the prompts: close to the wanted length, not always exactly it. */
  promptTokens: BenchRange
  /** Tokens of the replies: fewer than wanted when the model ended one by itself. */
  genTokens: BenchRange
  /** The engine left its own timings out, so the speeds are from the app's clock. */
  byClock?: true
}

export interface BenchResult {
  combo: BenchCombo
  status: BenchResultStatus
  error?: string
  /** From starting llama-server until it answered as ready. */
  loadMs?: number
  /** Context size the server reported once ready. */
  contextLength?: number | null
  /** Median wall time from sending the request until the first generated token arrived, over every timed request. */
  ttftMs?: number
  /** Median prompt processing speed (llama-server timings.prompt_per_second), over every timed request. */
  promptTps?: number
  /**
   * The headline generation speed: the mean of the kinds' medians. On a run saved before the kinds existed, the median
   * over the repeats of its one prompt (timings.predicted_per_second).
   */
  genTps?: number
  /**
   * The mean of the kinds' median draft acceptance; null when nothing was drafted. On a run saved before the kinds
   * existed, drafted tokens accepted / drafted, summed over the timed measurements.
   */
  draftAcceptance?: number | null
  /** Per kind of text that was measured. Absent on a run saved before the kinds existed. */
  kinds?: Partial<Record<BenchTextKind, BenchKindResult>>
  /** Only on a run measured with chat requests (Basalt). */
  chat?: BenchChatCounts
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
  /** The engine that ran the model: 'basalt', or absent for llama.cpp. */
  engine?: 'basalt'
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
  /**
   * llama.cpp build of the base settings (EngineInfo.version), or the version of Basalt for a Basalt model; when known. A
   * combination that varies the build has its own (BenchResult.engineVersion).
   */
  engineVersion?: string
  /** Names of the llama.cpp builds the run can name, by engineDir ('' = the app's engine); only when builds are involved. */
  buildLabels?: Record<string, string>
  /**
   * How the conversation prompt was laid out: 'template' = with the model's own chat template, 'plain' = as "User: … Assistant:"
   * lines because the template could not be applied. Set once the conversation prompt is built; absent when it is not measured.
   */
  chatLayout?: 'template' | 'plain'
  /** The queue this run was part of; absent for a benchmark of one model and on runs saved before queues existed. */
  series?: BenchSeries
}

/** "b13411" from llama-server's version line ("13411 (a1b2c3d)" or "1.0.0-dev (build 13411, commit a1b2c3d)"), or the line itself. */
export function shortBuildVersion(v: string | undefined): string {
  const n = /\bbuild:?\s+(\d+)/i.exec(v ?? '')?.[1] ?? /^\s*(\d+)\b(?!\.)/.exec(v ?? '')?.[1]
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

/**
 * Every combination of the axes' values (cartesian product), first axis varying slowest. [{}] for no axes. With the draft
 * off its least confidence does nothing, so 'off' is one combination without that value instead of the same one for each.
 */
export function expandCombos(axes: BenchAxis[]): BenchCombo[] {
  let out: BenchCombo[] = [{}]
  for (const axis of axes) {
    if (!axis.values.length) continue
    const next: BenchCombo[] = []
    for (const combo of out) for (const v of axis.values) next.push({ ...combo, [axis.key]: v })
    out = next
  }
  const seen = new Set<string>()
  return out.flatMap((combo) => {
    if (combo.draft !== 'off' || combo.draftPMin === undefined) return [combo]
    const { draftPMin: _unused, ...rest } = combo
    const key = valueKey(rest)
    if (seen.has(key)) return []
    seen.add(key)
    return [rest]
  })
}

/** How many combinations the axes make (expandCombos), without building them. */
export function comboCount(axes: BenchAxis[]): number {
  const all = axes.reduce((n, a) => (a.values.length ? n * a.values.length : n), 1)
  const drafts = axes.find((a) => a.key === 'draft')?.values as BenchAxisValues['draft'][] | undefined
  const confidences = axes.find((a) => a.key === 'draftPMin')?.values.length
  if (!drafts?.includes('off') || !confidences) return all
  // 'off' counts once, not once per confidence.
  return (all / (drafts.length * confidences)) * ((drafts.length - 1) * confidences + 1)
}

/** The load config a combination runs with. `engine`: the model's; a Basalt model reads its draft and KV format from the `basalt` block. */
export function comboConfig(base: LoadConfig, combo: BenchCombo, engine?: 'basalt'): LoadConfig {
  const cfg: LoadConfig = { ...base, sampling: { ...base.sampling }, adapters: base.adapters.map((a) => ({ ...a })) }
  if (engine === 'basalt') {
    cfg.basalt = { ...base.basalt, moreGpus: [...base.basalt.moreGpus] }
    if (combo.kvFormat !== undefined) cfg.basalt.kv = combo.kvFormat
    if (combo.draft === 'off') cfg.basalt.drafter = 'off'
    else if (combo.draft !== undefined) {
      // A window needs a drafter: the one the settings name, or the pack's best when they turned drafting off.
      if (cfg.basalt.drafter === 'off') cfg.basalt.drafter = 'auto'
      cfg.basalt.draftWindow = combo.draft
    }
    if (combo.ngramSuffix !== undefined) cfg.basalt.suffixDraft = combo.ngramSuffix
    if (combo.contextLength !== undefined) cfg.contextLength = combo.contextLength
    return cfg
  }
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
  if (combo.draftPMin !== undefined) {
    // The varied confidence is what runs: it needs the draft, also when the base settings have it off.
    if (combo.draft !== 'off') cfg.useDraft = true
    cfg.draftPMin = combo.draftPMin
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
  kvFormat: 'KV format',
  draft: 'Draft tokens',
  draftPMin: 'Minimum draft confidence',
  ngramSuffix: 'Faster repeated text',
  contextLength: 'Context',
  batchSize: 'Batch',
  ubatchSize: 'Micro-batch',
  engineDir: 'llama.cpp build'
}

/** The name of a setting for a model of this engine: the draft is counted in another way on Basalt. */
export function axisName(key: BenchAxisKey, engine?: 'basalt'): string {
  return engine === 'basalt' && key === 'draft' ? 'Draft window' : BENCH_AXIS_NAMES[key]
}

/** "GPU layers all · KV cache q8_0" for a combination, always in the same order; "Base settings" for {}. */
export function comboLabel(combo: BenchCombo, buildLabels?: Record<string, string>, engine?: 'basalt'): string {
  const parts: string[] = []
  for (const key of ALL_AXIS_KEYS) {
    if (!(key in combo)) continue
    const v = combo[key] as BenchAxisValues[typeof key]
    parts.push(`${axisName(key, engine)} ${axisValueLabel(key, v, buildLabels)}`)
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

/** Median, smallest and largest of the finite numbers; null when there are none. */
export function spreadOf(values: number[]): BenchSpread | null {
  const xs = values.filter((v) => Number.isFinite(v))
  const mid = median(xs)
  return mid === undefined ? null : { median: mid, min: Math.min(...xs), max: Math.max(...xs) }
}

const mean = (xs: number[]): number => xs.reduce((s, x) => s + x, 0) / xs.length

/** One kind's result from its repeats: the generation speed of each, and the draft acceptance of each (null = nothing drafted). */
export function kindResult(genTps: number[], acceptance: (number | null)[]): BenchKindResult | null {
  const speed = spreadOf(genTps)
  return speed && { genTps: speed, draftAcceptance: spreadOf(acceptance.filter((a): a is number => a !== null)) }
}

/** The kinds a result has figures for, in BENCH_TEXT_KINDS order. */
function measuredKinds(r: Pick<BenchResult, 'kinds'>): [BenchTextKind, BenchKindResult][] {
  return BENCH_TEXT_KINDS.flatMap((k): [BenchTextKind, BenchKindResult][] => (r.kinds?.[k] ? [[k, r.kinds[k]]] : []))
}

/**
 * The row figures of a combination from its kinds: the headline speed is the mean of the kinds' medians, so no kind
 * counts for more than another, and the draft acceptance likewise (over the kinds that drafted).
 */
export function headlineOf(kinds: Partial<Record<BenchTextKind, BenchKindResult>>): { genTps: number | undefined; draftAcceptance: number | null } {
  const list = measuredKinds({ kinds }).map(([, k]) => k)
  const drafted = list.flatMap((k) => (k.draftAcceptance ? [k.draftAcceptance.median] : []))
  return { genTps: list.length ? mean(list.map((k) => k.genTps.median)) : undefined, draftAcceptance: drafted.length ? mean(drafted) : null }
}

/**
 * The spread of the headline speed: the mean of the kinds' smallest and of their largest values, the range the headline
 * would have had from the slowest and the fastest repeats. Null for a result without kinds.
 */
export function headlineSpread(r: Pick<BenchResult, 'kinds'>): { min: number; max: number } | null {
  const list = measuredKinds(r).map(([, k]) => k.genTps)
  return list.length ? { min: mean(list.map((s) => s.min)), max: mean(list.map((s) => s.max)) } : null
}

/** A spread wider than this share of its median is too wide to tell close results apart. */
export const NOISY_SPREAD = 0.1

/** Whether the repeats of one figure disagree by more than NOISY_SPREAD of their median. */
export function isNoisy(s: BenchSpread): boolean {
  return s.max - s.min > NOISY_SPREAD * s.median
}

/** The kinds of a result whose generation speed was noisy; a row with any is marked noisy. */
export function noisyKinds(r: Pick<BenchResult, 'kinds'>): BenchTextKind[] {
  return measuredKinds(r).flatMap(([k, v]) => (isNoisy(v.genTps) ? [k] : []))
}

/**
 * Whether a finished result is about as fast as the fastest one: its headline speed lies within the fastest result's own
 * spread, so the repeats cannot tell the two apart. Never for the fastest itself, or when the fastest has no spread
 * (a run saved before the kinds existed).
 */
export function aboutAsFast(r: BenchResult, best: BenchResult | null): boolean {
  if (!best || r === best || r.status !== 'ok' || r.genTps === undefined) return false
  const spread = headlineSpread(best)
  return !!spread && r.genTps >= spread.min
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
    case 'kvFormat':
      // Only the shape here: which formats there are depends on the model (benchModelProblem).
      return typeof v === 'string' && /^[a-z0-9]{2,12}$/.test(v)
    case 'draft':
      return v === 'off' || isIntIn(v, 1, 64)
    case 'draftPMin':
      return v === null || (typeof v === 'number' && v >= 0 && v <= 1)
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

/** Why a run cannot start without kinds. */
export const NO_KINDS_ERROR = 'Pick at least one kind of text to write.'

/**
 * Checks a request's axes and prompt. Returns the problem as text, or null when it can run. Each key may
 * appear once, with 1..MAX_BENCH_AXIS_VALUES distinct valid values, and the product must stay within
 * MAX_BENCH_COMBOS. A prompt without kinds passes: that is a run saved before the kinds existed (a new run is
 * refused without them by the runner).
 */
export function benchRequestProblem(req: { axes: BenchAxis[]; prompt: BenchPrompt }): string | null {
  const seen = new Set<BenchAxisKey>()
  for (const axis of req.axes) {
    if (!ALL_AXIS_KEYS.includes(axis.key)) return `Unknown setting: ${String(axis.key)}`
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
  if (p.kinds !== undefined) {
    const kinds: unknown = p.kinds
    if (!Array.isArray(kinds) || !kinds.length) return NO_KINDS_ERROR
    const bad = kinds.find((k) => !(BENCH_TEXT_KINDS as readonly unknown[]).includes(k))
    if (bad !== undefined) return `Text to write: ${JSON.stringify(bad)} is not allowed.`
    if (new Set(kinds).size !== kinds.length) return 'Text to write has the same kind twice.'
    if (p.promptTokens < MIN_KIND_PROMPT_TOKENS) return `Prompt length must be at least ${MIN_KIND_PROMPT_TOKENS} tokens.`
  }
  return null
}

/** Whether a Basalt model has a drafter. A few packs have one that is not in the list of named ones: only its bytes tell. */
export const packCanDraft = (model: Pick<ModelEntry, 'basalt'>): boolean => !!model.basalt && (model.basalt.drafters.length > 0 || model.basalt.drafterBytes > 0)

/**
 * Whether the engine of this model has the settings to vary, and the model the values. Returns the problem as text, or null.
 * (benchRequestProblem checks what does not depend on the model.)
 */
export function benchModelProblem(axes: BenchAxis[], model: Pick<ModelEntry, 'engine' | 'info' | 'basalt'>): string | null {
  if (!isBasalt(model)) {
    return axes.some((a) => a.key === 'kvFormat') ? 'KV format is a setting of Basalt, and this model runs on llama.cpp. Vary the KV cache instead.' : null
  }
  for (const axis of axes) {
    if (!BASALT_AXIS_KEYS.includes(axis.key)) return `${BENCH_AXIS_NAMES[axis.key]} is a setting of llama.cpp, so it cannot be varied for a model that runs on Basalt.`
    if (axis.key === 'draft' && axis.values.some((v) => v !== 'off')) {
      if (!packCanDraft(model)) return 'A draft window needs a drafter inside the pack, and this one has none.'
      const bad = axis.values.find((v) => v !== 'off' && !isIntIn(v, MIN_DRAFT_WINDOW, MAX_DRAFT_WINDOW))
      if (bad !== undefined) return `Draft window: Basalt takes ${MIN_DRAFT_WINDOW} to ${MAX_DRAFT_WINDOW} tokens, not ${bad}.`
    }
    if (axis.key === 'ngramSuffix' && !hasLookup(model.info?.architecture)) return 'This model has no faster repeated text (prompt lookup) in Basalt.'
    if (axis.key === 'kvFormat') {
      const formats = kvFormatsOf(model.info?.architecture)
      if (!formats.length) return 'This model has no KV formats to choose from.'
      const bad = axis.values.find((v) => !formats.includes(v))
      if (bad !== undefined) return `KV format: this model does not have ${bad}. It has ${formats.join(', ')}.`
    }
  }
  return null
}

/** The fastest finished result by headline generation speed (ties: lower peak VRAM), or null when none finished. */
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

const isId = (v: unknown, max: number): v is string => typeof v === 'string' && v.length > 0 && v.length <= max
const MAX_MODEL_ID = 2000

/** The series of a saved run, checked: undefined when it is absent or damaged (the run then stands on its own). */
export function cleanBenchSeries(raw: unknown, modelId: string): BenchSeries | undefined {
  if (typeof raw !== 'object' || raw === null) return undefined
  const s = raw as Record<string, unknown>
  if (!isId(s.id, 100) || !Array.isArray(s.modelIds)) return undefined
  const modelIds = s.modelIds.slice(0, MAX_BENCH_SERIES)
  if (!modelIds.every((m): m is string => isId(m, MAX_MODEL_ID)) || new Set(modelIds).size !== modelIds.length) return undefined
  if (!isIntIn(s.index, 0, modelIds.length - 1) || modelIds[s.index] !== modelId) return undefined
  return { id: s.id, index: s.index, modelIds }
}

/** Checks which models a queue is for. Returns the problem as text, or null; each request is checked on its own (benchRequestProblem). */
export function benchSeriesProblem(req: BenchSeriesRequest): string | null {
  const requests: unknown = req?.requests
  if (!Array.isArray(requests) || !requests.length) return 'Pick at least one model.'
  if (requests.length > MAX_BENCH_SERIES) return `${requests.length} models; at most ${MAX_BENCH_SERIES} in one queue.`
  const ids = requests.map((r: BenchmarkRequest | null) => r?.modelId)
  if (!ids.every((id): id is string => isId(id, MAX_MODEL_ID))) return 'Model not found.'
  if (new Set(ids).size !== ids.length) return 'The queue has the same model twice.'
  if (req.series !== undefined && (req.series?.modelIds?.length > MAX_BENCH_SERIES || !ids.every((id) => cleanBenchSeries({ ...req.series, index: req.series?.modelIds?.indexOf?.(id) }, id)))) return 'These models are not part of that queue.'
  return null
}

/** One model of a queue in the comparison table. */
export interface BenchCompareRow {
  modelId: string
  /** The newest run of this model in the queue; null when it has none (not started, or deleted since). */
  run: BenchmarkRun | null
  /** Its fastest combination: every figure of the row comes from this one. */
  best: BenchResult | null
}

/** The comparison table of a queue, one row per model in queue order. A model that was run again shows its newest run. */
export function compareRows(runs: BenchmarkRun[], seriesId: string): BenchCompareRow[] {
  const newest = new Map<string, BenchmarkRun>()
  let modelIds: string[] = []
  for (const run of runs) {
    if (run.series?.id !== seriesId) continue
    modelIds = run.series.modelIds
    const cur = newest.get(run.modelId)
    if (!cur || run.startedAt > cur.startedAt) newest.set(run.modelId, run)
  }
  return modelIds.map((modelId) => {
    const run = newest.get(modelId) ?? null
    return { modelId, run, best: run && bestResult(run.results) }
  })
}

export type BenchRowStatus = 'waiting' | 'running' | 'done' | 'failed' | 'skipped' | 'stopped' | 'none'

/** Where one model of a queue stands. A run that ended without any figure is no result: it reads as failed, or as skipped. */
export function rowStatus(row: BenchCompareRow, seriesId: string, active: BenchActive | null): BenchRowStatus {
  if (active?.seriesId === seriesId) {
    const at = active.modelIds.indexOf(row.modelId)
    if (at > active.index || (at === active.index && !row.run)) return 'waiting'
  }
  if (!row.run) return 'none'
  if (row.run.status !== 'done') return row.run.status
  if (row.best) return 'done'
  return row.run.results.some((r) => r.status === 'failed') ? 'failed' : 'skipped'
}

/** The models of a queue worth running again: no run, or one that failed or was stopped. A skipped one would be skipped again. */
export function unfinishedModels(rows: BenchCompareRow[], seriesId: string): string[] {
  return rows.filter((r) => ['none', 'failed', 'stopped'].includes(rowStatus(r, seriesId, null))).map((r) => r.modelId)
}
