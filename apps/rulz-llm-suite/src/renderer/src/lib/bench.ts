// Load-settings benchmark, renderer side: the setup form's state, turning it into a request, and
// formatting results. Pure (no DOM, no IPC), so it is unit-tested; the contract is shared/benchmark.ts.
import { BASALT_DRAFTERS, hasLookup, isBasalt, kvFormatsOf, kvOf } from '@shared/basalt'
import {
  axisName,
  BASALT_AXIS_KEYS,
  BENCH_AXIS_KEYS,
  BENCH_KIND_NAMES,
  BENCH_PROMPT_DEFAULTS,
  BENCH_TEXT_KINDS,
  benchBuildLabels,
  benchModelProblem,
  benchRequestProblem,
  comboCount,
  buildNameFor,
  headlineSpread,
  isNoisy,
  MAX_FILL_LIMIT_GB,
  MIN_FILL_LIMIT_GB,
  noisyKinds,
  NOISY_SPREAD,
  packCanDraft,
  type BenchAxis,
  type BenchAxisKey,
  type BenchChatCounts,
  type BenchCompareRow,
  type BenchGpuChoice,
  type BenchKindResult,
  type BenchmarkRequest,
  type BenchmarkRun,
  type BenchResult,
  type BenchSpread,
  type BenchTextKind
} from '@shared/benchmark'
import { resolveDraft } from '@shared/draft'
import { KV_CACHE_TYPES, type EngineBuildChoice, type LoadConfig, type ModelEntry } from '@shared/types'

/** Result of reading a typed list of whole numbers. */
export interface NumberList {
  numbers: number[]
  /** Entries that are not numbers of the wanted kind in range, as typed. */
  bad: string[]
}

/**
 * Reads "8192, 32k  65536" (commas, semicolons or spaces between entries). A trailing k means x1024.
 * Duplicates are dropped (first kept); entries that are not whole numbers >= min are reported in `bad`.
 */
export function parseNumberList(text: string, min = 1): NumberList {
  const numbers: number[] = []
  const bad: string[] = []
  for (const raw of text.split(/[\s,;]+/)) {
    if (!raw) continue
    const m = /^(\d+)(k?)$/i.exec(raw)
    const n = m ? Number(m[1]) * (m[2] ? 1024 : 1) : NaN
    if (!m || !Number.isSafeInteger(n) || n < min) {
      bad.push(raw)
      continue
    }
    if (!numbers.includes(n)) numbers.push(n)
  }
  return { numbers, bad }
}

/** Reads "0.35, 0.45": decimal numbers from min to max, with commas, semicolons or spaces between them. Duplicates are dropped. */
export function parseDecimalList(text: string, min: number, max: number): NumberList {
  const numbers: number[] = []
  const bad: string[] = []
  for (const raw of text.split(/[\s,;]+/)) {
    if (!raw) continue
    const n = /^(\d+(\.\d+)?|\.\d+)$/.test(raw) ? Number(raw) : NaN
    if (!(n >= min && n <= max)) bad.push(raw)
    else if (!numbers.includes(n)) numbers.push(n)
  }
  return { numbers, bad }
}

/** One setting's part of the form. */
export interface AxisForm {
  vary: boolean
  /** Ticked fixed choices, by id (see AXIS_SPECS). */
  picks: string[]
  /** Typed numbers. */
  custom: string
}

export interface BenchForm {
  axes: Record<BenchAxisKey, AxisForm>
  promptTokens: number
  genTokens: number
  repeats: number
  /** The kinds of text to write (Text to write); at least one stays ticked. */
  kinds: BenchTextKind[]
  skipLikelyOom: boolean
  label: string
}

export interface AxisSpec {
  key: BenchAxisKey
  /** Fixed choices (ticked), in the order they are tried. */
  choices: { id: string; label: string }[]
  /** Whether typed numbers are allowed, with the smallest accepted one. */
  numbers: boolean
  min: number
  /** Typed numbers may have decimals, up to this one; absent = whole numbers. */
  decimalMax?: number
  numberHint: string
  /** Typed limits in GB for the ticked "Fill GPU n first" choices (see parseLimitList). */
  limits?: boolean
}

export const AXIS_SPECS: Record<BenchAxisKey, AxisSpec> = {
  gpuLayers: {
    key: 'gpuLayers',
    choices: [
      { id: 'auto', label: 'Auto' },
      { id: 'all', label: 'All' }
    ],
    numbers: true,
    min: 0,
    numberHint: 'Layer counts, e.g. 20, 30'
  },
  gpus: {
    key: 'gpus',
    // The choices depend on the GPUs of this PC: see axisChoices.
    choices: [{ id: 'auto', label: 'Split across all GPUs' }],
    numbers: false,
    min: 0,
    numberHint: '',
    limits: true
  },
  cpuMoe: {
    key: 'cpuMoe',
    choices: [
      { id: 'off', label: 'Off' },
      { id: 'all', label: 'All' },
      { id: 'cache', label: 'Automatic GPU cache' }
    ],
    numbers: true,
    min: 1,
    numberHint: 'Layers whose experts stay in RAM, e.g. 10, 20'
  },
  cacheType: {
    key: 'cacheType',
    choices: KV_CACHE_TYPES.map((t) => ({ id: t, label: t })),
    numbers: false,
    min: 0,
    numberHint: ''
  },
  kvFormat: {
    key: 'kvFormat',
    // The formats of the model: see axisChoices.
    choices: [],
    numbers: false,
    min: 0,
    numberHint: ''
  },
  draft: {
    key: 'draft',
    choices: [{ id: 'off', label: 'Off' }],
    numbers: true,
    min: 1,
    numberHint: 'Tokens drafted per step, e.g. 2, 3'
  },
  draftPMin: {
    key: 'draftPMin',
    choices: [{ id: 'default', label: 'Default' }],
    numbers: true,
    min: 0,
    decimalMax: 1,
    numberHint: '0 to 1, e.g. 0.35, 0.45'
  },
  ngramSuffix: {
    key: 'ngramSuffix',
    choices: [
      { id: 'off', label: 'Off' },
      { id: 'on', label: 'On' }
    ],
    numbers: false,
    min: 0,
    numberHint: ''
  },
  contextLength: {
    key: 'contextLength',
    choices: [{ id: 'auto', label: 'Auto' }],
    numbers: true,
    min: 512,
    numberHint: 'Tokens, e.g. 8192, 32k'
  },
  batchSize: {
    key: 'batchSize',
    choices: [{ id: 'default', label: 'Default' }],
    numbers: true,
    min: 1,
    numberHint: 'e.g. 512, 2048'
  },
  ubatchSize: {
    key: 'ubatchSize',
    choices: [{ id: 'default', label: 'Default' }],
    numbers: true,
    min: 1,
    numberHint: 'e.g. 256, 512'
  },
  engineDir: {
    key: 'engineDir',
    // The builds this PC offers: see axisChoices.
    choices: [],
    numbers: false,
    min: 0,
    numberHint: ''
  }
}

/** What the form needs to know about this PC and the page's model to list the GPU, build and KV format choices. */
export interface AxisContext {
  gpus?: { index: number; name: string }[]
  builds?: EngineBuildChoice[]
  /** The KV formats of a Basalt model. */
  kvFormats?: readonly string[]
}

/** The ticked choices of a setting, in the order they are tried. */
export function axisChoices(key: BenchAxisKey, ctx: AxisContext = {}): { id: string; label: string }[] {
  if (key === 'gpus') {
    const gpus = ctx.gpus ?? []
    return [
      { id: 'auto', label: 'Split across all GPUs' },
      ...gpus.map((g) => ({ id: `single:${g.index}`, label: `Only GPU ${g.index}${g.name ? ` (${g.name})` : ''}` })),
      ...gpus.map((g) => ({ id: `fill:${g.index}`, label: `Fill GPU ${g.index} first${g.name ? ` (${g.name})` : ''}` }))
    ]
  }
  if (key === 'engineDir') {
    const builds = (ctx.builds ?? []).filter((b) => b.ok)
    const labels = benchBuildLabels(builds)
    return builds.map((b) => ({ id: b.dir, label: labels[b.dir] }))
  }
  if (key === 'kvFormat') return (ctx.kvFormats ?? []).map((f) => ({ id: f, label: f }))
  return AXIS_SPECS[key].choices
}

/** The GPUs of this PC as the load form lists them: the engine's devices, else the hardware report. */
export function benchGpuList(engineDevices: { name: string }[] | undefined, hardwareGpus: { index: number; name: string }[] | undefined): { index: number; name: string }[] {
  return engineDevices?.length ? engineDevices.map((d, i) => ({ index: i, name: d.name })) : (hardwareGpus ?? []).map((g) => ({ index: g.index, name: g.name }))
}

/** Result of reading typed fill limits. */
export interface LimitList {
  /** null = automatic. */
  limits: (number | null)[]
  bad: string[]
}

/**
 * Reads "10, 12.5, auto": GB with decimals allowed, or "auto" for the automatic limit. Duplicates are dropped; entries that are
 * not a number from MIN_FILL_LIMIT_GB to MAX_FILL_LIMIT_GB are reported in `bad`. Blank text has no limits (the caller reads that as automatic).
 */
export function parseLimitList(text: string): LimitList {
  const limits: (number | null)[] = []
  const bad: string[] = []
  for (const raw of text.split(/[\s,;]+/)) {
    if (!raw) continue
    let v: number | null
    if (/^auto$/i.test(raw)) v = null
    else {
      const n = /^\d+(\.\d+)?$/.test(raw) ? Number(raw) : NaN
      if (!Number.isFinite(n) || n < MIN_FILL_LIMIT_GB || n > MAX_FILL_LIMIT_GB) {
        bad.push(raw)
        continue
      }
      v = n
    }
    if (!limits.includes(v)) limits.push(v)
  }
  return { limits, bad }
}

/** The KV formats ticked at first where the model has them: full precision and the 8-bit ones. */
const FIRST_KV_FORMATS: readonly string[] = ['fp16', 'fp8', 'int8']

/** The form a model starts with: nothing varied, sensible values preselected for when a setting is. */
export function defaultBenchForm(model?: Pick<ModelEntry, 'engine' | 'info'>): BenchForm {
  const a = (picks: string[], custom = ''): AxisForm => ({ vary: false, picks, custom })
  return {
    axes: {
      gpuLayers: a(['auto', 'all']),
      gpus: a(['auto', 'single:0', 'single:1']),
      cpuMoe: a(['off', 'all']),
      cacheType: a(['f16', 'q8_0']),
      kvFormat: a(kvFormatsOf(model?.info?.architecture).filter((f) => FIRST_KV_FORMATS.includes(f))),
      draft: a(['off'], model && isBasalt(model) ? '4, 8' : '2, 3'),
      draftPMin: a(['default'], '0.35, 0.45'),
      ngramSuffix: a(['off', 'on']),
      contextLength: a(['auto'], '8192, 32768'),
      batchSize: a(['default'], '512, 2048'),
      ubatchSize: a(['default'], '256, 512'),
      // The app's own engine; the other builds are ticked by the user.
      engineDir: a([''])
    },
    promptTokens: BENCH_PROMPT_DEFAULTS.promptTokens,
    genTokens: BENCH_PROMPT_DEFAULTS.genTokens,
    repeats: BENCH_PROMPT_DEFAULTS.repeats,
    kinds: [...BENCH_PROMPT_DEFAULTS.kinds],
    skipLikelyOom: true,
    label: ''
  }
}

/**
 * The settings this model can vary: MoE offload only for expert models, the draft settings only with a draft, the GPU spread only with
 * two or more GPUs, and the llama.cpp build only when the app offers more than one working build. A Basalt model has settings of its
 * own: the KV format when it can be chosen (`kvFormatCount`), the draft window with a drafter, faster repeated text where the model has
 * Basalt's prompt lookup (`lookup`), and the context.
 */
export function availableAxes(model: {
  moe: boolean
  hasDraft: boolean
  gpuCount?: number
  buildCount?: number
  engine?: 'basalt'
  kvFormatCount?: number
  lookup?: boolean
}): BenchAxisKey[] {
  if (isBasalt(model)) {
    return BASALT_AXIS_KEYS.filter((k) => (k === 'draft' ? model.hasDraft : k === 'kvFormat' ? (model.kvFormatCount ?? 0) >= 2 : k === 'ngramSuffix' ? !!model.lookup : true))
  }
  return BENCH_AXIS_KEYS.filter((k) =>
    k === 'cpuMoe' ? model.moe : k === 'draft' || k === 'draftPMin' ? model.hasDraft : k === 'gpus' ? (model.gpuCount ?? 0) >= 2 : k === 'engineDir' ? (model.buildCount ?? 0) >= 2 : true
  )
}

/** availableAxes of a model on this PC. `base`: its load settings, null while they are read. */
export function modelAxes(model: ModelEntry, base: LoadConfig | null, library: ModelEntry[], ctx: AxisContext): BenchAxisKey[] {
  return availableAxes({
    moe: !!model.info?.expertCount,
    hasDraft: benchHasDraft(model, base, library),
    gpuCount: ctx.gpus?.length,
    buildCount: ctx.builds?.filter((b) => b.ok).length,
    engine: model.engine,
    kvFormatCount: kvFormatsOf(model.info?.architecture).length,
    lookup: hasLookup(model.info?.architecture)
  })
}

/**
 * Whether the draft can be varied: the draft a load with the saved settings would use exists (the model's own MTP layers, the draft
 * file found with it, or the file the saved settings chose). Before the settings are read, the model's own draft decides. A Basalt
 * model drafts with what is inside its pack.
 */
export function benchHasDraft(model: ModelEntry, base: LoadConfig | null, library: ModelEntry[]): boolean {
  if (isBasalt(model)) return packCanDraft(model)
  return base ? !!resolveDraft(model, base, library) : !!model.draft?.kind
}

/** The values a ticked fixed choice stands for (a Fill choice makes one per typed limit). */
export function pickValues(key: BenchAxisKey, id: string, custom = ''): unknown[] {
  switch (key) {
    case 'contextLength':
    case 'batchSize':
    case 'ubatchSize':
    case 'draftPMin':
      return [null] // auto / default
    case 'ngramSuffix':
      return [id === 'on']
    case 'gpus': {
      if (id === 'auto') return [{ mode: 'auto' } satisfies BenchGpuChoice]
      const gpu = Number(id.slice(id.indexOf(':') + 1))
      if (id.startsWith('single:')) return [{ mode: 'single', gpu } satisfies BenchGpuChoice]
      const { limits } = parseLimitList(custom)
      return (limits.length ? limits : [null]).map((limitGb): BenchGpuChoice => ({ mode: 'fill', gpu, limitGb }))
    }
    default:
      return [id]
  }
}

/** One setting's values in try order: ticked choices (in list order), then the typed numbers. */
export function axisValues(key: BenchAxisKey, f: AxisForm, ctx: AxisContext = {}): { values: unknown[]; bad: string[] } {
  const spec = AXIS_SPECS[key]
  const values: unknown[] = axisChoices(key, ctx)
    .filter((c) => f.picks.includes(c.id))
    .flatMap((c) => pickValues(key, c.id, f.custom))
  let bad: string[] = []
  // Limits only count while a Fill choice is ticked.
  if (spec.limits && f.picks.some((p) => p.startsWith('fill:'))) bad = parseLimitList(f.custom).bad
  if (spec.numbers) {
    const list = spec.decimalMax === undefined ? parseNumberList(f.custom, spec.min) : parseDecimalList(f.custom, spec.min, spec.decimalMax)
    values.push(...list.numbers)
    bad = list.bad
  }
  return { values, bad }
}

export interface BuiltBench {
  request: BenchmarkRequest
  /** Why it cannot start (unreadable entries first, then benchRequestProblem and what the model cannot do), or null. */
  problem: string | null
}

/** Builds the request from the form. Settings the model cannot vary are left out whatever the form says. */
export function buildBenchRequest(
  form: BenchForm,
  ctx: { modelId: string; base: LoadConfig; available: BenchAxisKey[]; model?: ModelEntry } & AxisContext
): BuiltBench {
  const axes: BenchAxis[] = []
  let parseProblem: string | null = null
  for (const key of ctx.available) {
    const f = form.axes[key]
    if (!f.vary) continue
    const { values, bad } = axisValues(key, f, ctx)
    if (bad.length && !parseProblem) parseProblem = `${axisName(key, ctx.model?.engine)}: cannot use ${bad.map((b) => `"${b}"`).join(', ')}.`
    axes.push({ key, values } as BenchAxis)
  }
  const request: BenchmarkRequest = {
    modelId: ctx.modelId,
    base: ctx.base,
    axes,
    prompt: { promptTokens: form.promptTokens, genTokens: form.genTokens, repeats: form.repeats, kinds: BENCH_TEXT_KINDS.filter((k) => form.kinds.includes(k)) },
    skipLikelyOom: form.skipLikelyOom,
    label: form.label.trim()
  }
  return { request, problem: parseProblem ?? benchRequestProblem(request) ?? (ctx.model ? benchModelProblem(axes, ctx.model) : null) }
}

// ---- several models ----

/** The models a queue can take besides `page`: local ones whose file can be read. */
export function queueCandidates(models: ModelEntry[], pageId: string): ModelEntry[] {
  return models.filter((m) => m.id !== pageId && !m.remote && !m.cloud && !m.error && !!m.info)
}

/** One model of a queue as the form would start it. */
export interface QueueEntry {
  model: ModelEntry
  /** Its own saved load settings; null while they are read. */
  base: LoadConfig | null
  request: BenchmarkRequest | null
  /** Why it cannot start, or null. */
  problem: string | null
  /** Settings varied on the form that this model cannot use: they are left out for it. */
  leftOut: BenchAxisKey[]
}

/**
 * The requests of a queue: the same varied settings and prompts for every model, each from its own saved load settings.
 * `bases`: the settings by model id, or the reason they could not be read. `offered`: the settings the form shows.
 */
export function buildQueue(form: BenchForm, models: ModelEntry[], bases: Record<string, LoadConfig | string | undefined>, offered: BenchAxisKey[], library: ModelEntry[], ctx: AxisContext): QueueEntry[] {
  return models.map((model) => {
    const base = bases[model.id]
    if (base === undefined) return { model, base: null, request: null, problem: null, leftOut: [] }
    if (typeof base === 'string') return { model, base: null, request: null, problem: `Could not read its load settings: ${base}`, leftOut: [] }
    const own = modelAxes(model, base, library, ctx)
    const { request, problem } = buildBenchRequest(form, { modelId: model.id, base, available: offered.filter((k) => own.includes(k)), model, ...ctx })
    return { model, base, request, problem, leftOut: offered.filter((k) => form.axes[k].vary && !own.includes(k)) }
  })
}

/** The first problem of a queue, naming the model; null when it can start or is still being read. */
export function queueProblem(queue: QueueEntry[]): string | null {
  const bad = queue.find((q) => q.problem)
  return bad ? `${bad.model.name}: ${bad.problem}` : null
}

/** What a queue costs, for the line beside Start. */
export function queueSizeNote(queue: QueueEntry[], repeats: number, kinds: number): string {
  const combos = queue.reduce((n, q) => n + (q.request ? comboCount(q.request.axes) : 0), 0)
  return `${queue.length} models, ${runSizeNote(combos, repeats, kinds)}`
}

export type CompareKey = 'model' | 'size' | 'status' | 'gen' | BenchTextKind | 'prompt' | 'ttft' | 'vram' | 'context' | 'load'

export interface CompareSort {
  key: CompareKey
  dir: 'asc' | 'desc'
}

const HIGHER_IS_BETTER: readonly CompareKey[] = ['gen', ...BENCH_TEXT_KINDS, 'prompt', 'context']

/** The order after a click on a column: its best values first, the other way round on the next click. */
export function nextCompareSort(cur: CompareSort | null, key: CompareKey): CompareSort {
  if (cur?.key === key) return { key, dir: cur.dir === 'asc' ? 'desc' : 'asc' }
  return { key, dir: HIGHER_IS_BETTER.includes(key) ? 'desc' : 'asc' }
}

function compareValue(row: BenchCompareRow, key: CompareKey, text: { name: string; status: string }): string | number | null | undefined {
  const b = row.best
  switch (key) {
    case 'model':
      return text.name
    case 'status':
      return text.status
    case 'size':
      return row.run?.modelSize
    case 'gen':
      return b?.genTps
    case 'prompt':
      return b?.promptTps
    case 'ttft':
      return b?.ttftMs
    case 'vram':
      return b?.peakVramMiB
    case 'context':
      return b?.contextLength
    case 'load':
      return b?.loadMs
    default:
      return b?.kinds?.[key]?.genTps.median
  }
}

/** Sorted rows; the ones without a value come last in both directions, and equal ones keep the order of the queue. */
export function sortCompareRows<T extends BenchCompareRow>(rows: T[], sort: CompareSort | null, text: (row: T) => { name: string; status: string }): T[] {
  if (!sort) return rows
  const sign = sort.dir === 'asc' ? 1 : -1
  return rows
    .map((row) => ({ row, v: compareValue(row, sort.key, text(row)) }))
    .sort((a, b) => {
      if (a.v == null || b.v == null) return (a.v == null ? 1 : 0) - (b.v == null ? 1 : 0)
      return sign * (typeof a.v === 'string' ? a.v.localeCompare(String(b.v)) : a.v - Number(b.v))
    })
    .map((x) => x.row)
}

/** The queues this model was part of, newest first, each as its newest run. */
export function seriesOfModel(runs: BenchmarkRun[], modelId: string): BenchmarkRun[] {
  const seen = new Map<string, BenchmarkRun>()
  for (const r of runs) {
    if (!r.series?.modelIds.includes(modelId)) continue
    const cur = seen.get(r.series.id)
    if (!cur || r.startedAt > cur.startedAt) seen.set(r.series.id, r)
  }
  return [...seen.values()].sort((a, b) => b.startedAt - a.startedAt)
}

/** Ticks or unticks a kind of text. The last ticked one stays: a run has to write something. */
export function toggleKind(kinds: BenchTextKind[], kind: BenchTextKind, on: boolean): BenchTextKind[] {
  const next = BENCH_TEXT_KINDS.filter((k) => (k === kind ? on : kinds.includes(k)))
  return next.length ? next : kinds
}

/**
 * What a run costs, for the line beside Start: the timed requests of each combination. Every kind of text is timed
 * `repeats` times, so three kinds take three times the requests of one.
 */
export function runSizeNote(combos: number, repeats: number, kinds: number): string {
  const each = repeats * kinds
  const perKind = kinds === 1 ? '' : ` (${repeats} for each of the ${kinds} kinds of text)`
  return `${combos} combination${combos === 1 ? '' : 's'}, each ${each} timed request${each === 1 ? '' : 's'}${perKind} after a warm-up`
}

/** A short line describing the settings a benchmark starts from. Builds are named from `buildLabels` (BenchmarkRun.buildLabels), else by folder. */
export function baseSummary(c: LoadConfig, buildLabels?: Record<string, string>): string {
  const gpus =
    c.splitMode === 'single'
      ? `only GPU ${c.mainGpu}`
      : c.splitMode === 'fill'
        ? `fill GPU ${c.mainGpu} first${c.fillLimitGb != null ? ` (up to ${c.fillLimitGb} GB)` : ' (automatic limit)'}`
        : c.splitMode === 'custom'
          ? `GPU split ${c.tensorSplit}`
          : null
  const parts = [
    `GPU layers ${c.gpuLayers}`,
    gpus,
    c.moeCache ? 'automatic MoE GPU cache' : c.cpuMoe !== 'off' ? `MoE offload ${c.cpuMoe}` : null,
    c.ngramSuffix ? 'faster repeated text' : null,
    c.decensor && c.decensor !== 'off' ? `decensor${c.decensorStrength !== 1 ? ` ${c.decensorStrength}` : ''}` : null,
    `context ${c.contextLength ? c.contextLength : 'auto'}`,
    c.cacheTypeK === c.cacheTypeV ? `KV cache ${c.cacheTypeK}` : `KV cache ${c.cacheTypeK}/${c.cacheTypeV}`,
    `flash attention ${c.flashAttention}`,
    c.useDraft ? `draft ${c.draftTokens ?? 'default'}${c.draftPMin != null ? ` (minimum confidence ${c.draftPMin})` : ''}` : 'no draft',
    `batch ${c.batchSize ?? 'default'}/${c.ubatchSize ?? 'default'}`,
    c.engineDir?.trim() ? `llama.cpp ${buildNameFor(c.engineDir.trim(), buildLabels)}` : null
  ]
  return parts.filter(Boolean).join(' · ')
}

/** baseSummary for a Basalt model: the settings Basalt reads. */
export function basaltSummary(c: LoadConfig, model: Pick<ModelEntry, 'info' | 'basalt'>): string {
  const b = c.basalt
  const kv = kvOf(model.info?.architecture, b.kv)
  const others = b.moreGpus.filter((g) => g !== b.gpu)
  const parts = [
    b.gpu === null ? 'GPU auto' : `GPU ${b.gpu}`,
    others.length ? `with GPU ${others.join(', ')}` : null,
    `context ${c.contextLength ? c.contextLength : 'auto'}`,
    kv ? `KV format ${kv}` : null,
    b.drafter === 'off' || !packCanDraft(model) ? 'no draft' : `draft window ${b.draftWindow ?? 'default'}${b.drafter === 'auto' ? '' : ` (${BASALT_DRAFTERS[b.drafter]})`}`,
    // Basalt has it on: only turning it off is worth a word.
    hasLookup(model.info?.architecture) && b.drafter !== 'off' && !b.suffixDraft ? 'no faster repeated text' : null
  ]
  return parts.filter(Boolean).join(' · ')
}

/** The settings line of a model, in the words of its engine. */
export function modelSummary(model: Pick<ModelEntry, 'engine' | 'info' | 'basalt'>, c: LoadConfig, buildLabels?: Record<string, string>): string {
  return isBasalt(model) ? basaltSummary(c, model) : baseSummary(c, buildLabels)
}

// ---- two engines ----

/** How a Basalt model is measured, for the form. */
export const BASALT_NOTE =
  'Basalt is measured with streamed chat requests, with thinking off. The prompts are cut to the prompt length as closely as text allows, usually to within a few tokens. Each begins with another number, so none is taken from the prompt cache. Basalt cannot be told to ignore the end of a text, so a reply may stop before the generated tokens are reached. It counts from 64 tokens on, or from the generated tokens when you ask for fewer.'

/** What to know when the two engines stand side by side. */
export const TWO_ENGINES_NOTE =
  'The two engines are not measured in quite the same way. llama.cpp continues the text itself and always writes all the generated tokens; Basalt is asked for the same text in a chat and may stop earlier. The kinds of text and the sampling are the same, and the prompts are about equally long. With drafting on, most Basalt models also copy passages that repeat earlier text, which llama.cpp does only with Faster repeated text on. Treat a small difference between the engines as a tie.'

/** Whether models of both engines are among these (a model, or the run of one). */
export const twoEngines = (list: { engine?: 'basalt' }[]): boolean => list.some((m) => isBasalt(m)) && list.some((m) => !isBasalt(m))

const countRange = (r: { min: number; max: number }): string => (r.min === r.max ? r.min.toLocaleString() : `${r.min.toLocaleString()} to ${r.max.toLocaleString()}`)

/** What the chat requests of a combination came to, for the tooltip on its speed; '' for a llama.cpp run. */
export function chatDetail(chat: BenchChatCounts | undefined): string {
  if (!chat) return ''
  return `Prompts of ${countRange(chat.promptTokens)} tokens, replies of ${countRange(chat.genTokens)}.${chat.byClock ? ' Basalt left out its own timings, so the speeds are from the app’s clock.' : ''}`
}

/** The engine a run was made with, for its line in the list: " · llama.cpp b1234", or '' when not known. */
export function engineNote(run: Pick<BenchmarkRun, 'engine' | 'axes' | 'engineVersion'>): string {
  if (isBasalt(run)) return ` · Basalt${run.engineVersion ? ` ${run.engineVersion}` : ''}`
  if (run.axes.some((a) => a.key === 'engineDir')) return ' · several llama.cpp builds'
  return run.engineVersion ? ` · llama.cpp ${run.engineVersion}` : ''
}

// ---- formatting ----

const dash = '—'
const ok = (n: number | null | undefined): n is number => typeof n === 'number' && Number.isFinite(n)

/** 850 ms, 1.25 s, 2m 5s. */
export function fmtMs(ms: number | null | undefined): string {
  if (!ok(ms)) return dash
  if (ms < 1000) return `${Math.round(ms)} ms`
  const s = ms / 1000
  if (s < 59.95) return `${s.toFixed(s < 10 ? 2 : 1)} s`
  const t = Math.round(s)
  return `${Math.floor(t / 60)}m ${t % 60}s`
}

/** Tokens per second with one decimal. */
export function fmtTps(n: number | null | undefined): string {
  return ok(n) ? n.toFixed(1) : dash
}

/** "40.1 to 43.0": the smallest and largest value of the repeats. */
export function fmtTpsRange(s: { min: number; max: number }): string {
  return `${fmtTps(s.min)} to ${fmtTps(s.max)}`
}

/** A 0..1 ratio as a whole percent. */
export function fmtRatioPct(r: number | null | undefined): string {
  return ok(r) ? `${Math.round(r * 100)}%` : dash
}

/** MiB as GB (1024 MiB per GB), one decimal. */
export function fmtMiB(mib: number | null | undefined): string {
  return ok(mib) ? `${(mib / 1024).toFixed(1)} GB` : dash
}

/** Bytes as GB (1024^3), one decimal. */
export function fmtGbFromBytes(bytes: number | null | undefined): string {
  return ok(bytes) ? `${(bytes / 1024 ** 3).toFixed(1)} GB` : dash
}

/** Measured peak VRAM against the estimate, in percent of the estimate (positive: used more than estimated). */
export function vramDiffPct(peakMiB: number | null | undefined, estimateBytes: number | null | undefined): number | null {
  if (!ok(peakMiB) || !ok(estimateBytes) || estimateBytes <= 0) return null
  return ((peakMiB * 1024 * 1024 - estimateBytes) / estimateBytes) * 100
}

/** "+5%", "-12%", "0%". */
export function fmtSignedPct(p: number | null | undefined): string {
  if (!ok(p)) return dash
  const r = Math.round(p)
  return r > 0 ? `+${r}%` : `${r}%`
}

/** Combinations that are over (finished, failed, skipped or stopped) and the total. */
export function runProgress(run: Pick<BenchmarkRun, 'results'>): { done: number; total: number } {
  const total = run.results.length
  const done = run.results.filter((r) => r.status !== 'pending' && r.status !== 'running').length
  return { done, total }
}

/**
 * Time left: the average time per combination over those done so far, times those still to go. Null until one
 * is done or when the run is over. Skipped combinations are quick, so the estimate runs long when more skip.
 */
export function etaMs(run: Pick<BenchmarkRun, 'results' | 'startedAt' | 'status'>, now: number): number | null {
  if (run.status !== 'running') return null
  const { done, total } = runProgress(run)
  if (done < 1 || done >= total) return null
  const elapsed = Math.max(0, now - run.startedAt)
  return (elapsed / done) * (total - done)
}

export function resultVramDiff(r: BenchResult): number | null {
  return vramDiffPct(r.peakVramMiB, r.estimate?.gpuBytes)
}

// ---- kinds of text ----

/** The kinds a run measured, in the order shown; none for a run saved before the kinds existed. */
export function runKinds(run: Pick<BenchmarkRun, 'prompt'>): BenchTextKind[] {
  return BENCH_TEXT_KINDS.filter((k) => run.prompt.kinds?.includes(k))
}

/** Whether the run was measured with the old prompt: one sentence repeated up to the prompt length. */
export function isOldPromptRun(run: Pick<BenchmarkRun, 'prompt'>): boolean {
  return runKinds(run).length === 0
}

/** Said on a run measured before the kinds of text existed. */
export const OLD_PROMPT_NOTE =
  'Measured with the old prompt, one sentence repeated up to the prompt length. That is the best case for draft tokens and Faster repeated text, so those settings look faster here than they are in real use.'

const spreadPct = (s: BenchSpread): string => `${Math.round(((s.max - s.min) / s.median) * 100)}%`

/** What one kind measured, for the tooltip on its cell: the range of the repeats and the draft acceptance. */
export function kindDetail(kind: BenchTextKind, k: BenchKindResult): string {
  const parts = [`${BENCH_KIND_NAMES[kind]}: ${fmtTps(k.genTps.median)} t/s, ${fmtTpsRange(k.genTps)} over the repeats`]
  if (isNoisy(k.genTps)) parts.push(`noisy: the repeats differ by ${spreadPct(k.genTps)} of the middle value`)
  if (k.draftAcceptance) {
    const d = k.draftAcceptance
    parts.push(`draft hit ${fmtRatioPct(d.median)}${d.min === d.max ? '' : ` (${fmtRatioPct(d.min)} to ${fmtRatioPct(d.max)})`}`)
  }
  return `${parts.join(' · ')}.`
}

/** The draft acceptance of each kind, for the tooltip on the row's draft figure; '' when nothing was drafted. */
export function draftDetail(r: Pick<BenchResult, 'kinds'>): string {
  const parts = BENCH_TEXT_KINDS.flatMap((k) => {
    const d = r.kinds?.[k]?.draftAcceptance
    return d ? [`${BENCH_KIND_NAMES[k]} ${fmtRatioPct(d.median)}`] : []
  })
  return parts.join(' · ')
}

/** Why a row is marked noisy, naming the kinds whose repeats disagree; '' when it is not. */
export function noisyNote(r: Pick<BenchResult, 'kinds'>): string {
  const kinds = noisyKinds(r)
  if (!kinds.length) return ''
  const list = kinds.map((k) => `${BENCH_KIND_NAMES[k].toLowerCase()} ${fmtTpsRange(r.kinds![k]!.genTps)} t/s`).join(', ')
  return `The repeats differ by more than ${Math.round(NOISY_SPREAD * 100)}% of their middle value (${list}), so a small difference to another row may be chance. Run it again with more repeats and nothing else using the GPUs.`
}

/** Why a row is marked about as fast as the fastest one, given the fastest row. */
export function aboutAsFastNote(best: Pick<BenchResult, 'kinds'>): string {
  const s = headlineSpread(best)
  return s ? `Within the range of the fastest row's own repeats (${fmtTpsRange(s)} t/s), so the two cannot be told apart.` : ''
}

/** Runs of one model, newest first. */
export function runsForModel(runs: BenchmarkRun[], modelId: string): BenchmarkRun[] {
  return runs.filter((r) => r.modelId === modelId).sort((a, b) => b.startedAt - a.startedAt)
}

/** Puts a changed run in the list (replacing the one with its id), newest first. */
export function upsertRun(runs: BenchmarkRun[], run: BenchmarkRun): BenchmarkRun[] {
  const next = runs.some((r) => r.id === run.id) ? runs.map((r) => (r.id === run.id ? run : r)) : [run, ...runs]
  return next.sort((a, b) => b.startedAt - a.startedAt)
}

/** Whether `a` is at least as far along as `b` (same run): over beats running, then more combinations over. */
function atLeastAsNew(a: BenchmarkRun, b: BenchmarkRun): boolean {
  if (a.status !== 'running' && b.status === 'running') return true
  if (a.status === 'running' && b.status !== 'running') return false
  return runProgress(a).done >= runProgress(b).done
}

/** Merges a run that may be older than the list's copy (a late reply): keeps the list's copy when it is further along. */
export function mergeRun(runs: BenchmarkRun[], run: BenchmarkRun): BenchmarkRun[] {
  const cur = runs.find((r) => r.id === run.id)
  if (cur && atLeastAsNew(cur, run) && !(cur.status === run.status && runProgress(cur).done === runProgress(run).done)) return runs
  return upsertRun(runs, run)
}

/** Adds a run only when the list has none with its id (the bench:start reply; events are at least as new). */
export function insertRunIfAbsent(runs: BenchmarkRun[], run: BenchmarkRun): BenchmarkRun[] {
  return runs.some((r) => r.id === run.id) ? runs : upsertRun(runs, run)
}


/** Text explaining where a calibrated GPU figure came from. */
export function calibrationNote(estimate: import('@shared/types').MemoryEstimate, format: (n: number) => string): string {
  const c = estimate.calibration
  if (!c) return ''
  const prompt = c.promptTokens >= 1024 ? `${c.promptTokens / 1024}K` : c.promptTokens
  if (c.kind === 'measured') {
    const day = new Date(c.newest).toLocaleDateString(undefined, { day: 'numeric', month: 'short' })
    return `Measured in a benchmark on ${day} with a ${prompt} prompt: ${format(estimate.gpuBytes)} (estimate ${format(c.rawGpuBytes)})`
  }
  return `Corrected from ${c.samples} benchmark results with a ${prompt} prompt: ${c.offsetBytes < 0 ? '-' : '+'}${format(Math.abs(c.offsetBytes))} (plain estimate ${format(c.rawGpuBytes)})`
}
