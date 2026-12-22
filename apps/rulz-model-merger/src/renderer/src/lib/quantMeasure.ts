// Pure helpers for the Measure section of the Quantize page (no React, no IPC).
import {
  DEFAULT_MEASURE,
  DEFAULT_VAST,
  MEASURE_MAX_PROMPTS,
  MEASURE_MAX_SEEDS,
  type QuantDevice,
  type QuantMeasureCheck,
  type QuantMeasureJob,
  type QuantMeasureRequest,
  type QuantMeasureStatus,
  type QuantVastOptions
} from '@shared/quant'
import { sourceStem } from './quant'
import {
  extraSourcesFromForm,
  parseCountries,
  remoteBuildFromForm,
  remoteSourceError,
  vastInputsReason,
  type SourceMode,
  type VastFormFields
} from './quantVast'

export const MEASURE_STEPS_MAX = 200
export const MEASURE_TOKENS_MIN = 16
export const MEASURE_TOKENS_MAX = 4096
export const MAX_SEED = Number.MAX_SAFE_INTEGER

/** What the Measure form holds (the source comes from the Quantize page's source card). */
export interface MeasureForm extends VastFormFields {
  workflowPath: string | null
  prompts: string[]
  /** Comma or space separated whole numbers. */
  seedsText: string
  steps: number
  timestepSamples: number
  maxTokensPerLayer: number
  benchmark: boolean
  device: QuantDevice | null
  maxRamGb: number | null
  minFreeRamGb: number | null
  memCapGb: number | null
}

function freshVast(): QuantVastOptions {
  return { ...DEFAULT_VAST, gpuNames: [...DEFAULT_VAST.gpuNames], excludeCountries: [...DEFAULT_VAST.excludeCountries] }
}

export function defaultMeasureForm(): MeasureForm {
  return {
    workflowPath: null,
    prompts: [''],
    seedsText: DEFAULT_MEASURE.seeds.join(', '),
    steps: DEFAULT_MEASURE.steps,
    timestepSamples: DEFAULT_MEASURE.timestepSamples,
    maxTokensPerLayer: DEFAULT_MEASURE.maxTokensPerLayer,
    benchmark: DEFAULT_MEASURE.benchmark,
    device: null,
    maxRamGb: DEFAULT_MEASURE.maxRamGb,
    minFreeRamGb: DEFAULT_MEASURE.minFreeRamGb,
    memCapGb: DEFAULT_MEASURE.memCapGb,
    target: 'local',
    sourceMode: 'local',
    remoteSource: '',
    extraMode: {},
    extraRemote: {},
    extraFiles: [],
    vast: freshVast(),
    countriesText: DEFAULT_VAST.excludeCountries.join(', '),
    buildOn: false,
    buildTargets: [],
    buildUpload: ''
  }
}

/** Seeds from "1, 2 3": null when something is not a whole number 0..2^53-1, or none or too many were given. */
export function parseSeeds(text: string): number[] | null {
  const parts = text.split(/[\s,;]+/).filter(Boolean)
  if (parts.length < 1 || parts.length > MEASURE_MAX_SEEDS) return null
  const out: number[] = []
  for (const p of parts) {
    if (!/^\d+$/.test(p)) return null
    const n = Number(p)
    if (!Number.isSafeInteger(n) || n < 0 || n > MAX_SEED) return null
    out.push(n)
  }
  return out
}

export function seedsError(text: string): string | null {
  const parts = text.split(/[\s,;]+/).filter(Boolean)
  if (parts.length === 0) return 'Give at least one seed.'
  if (parts.length > MEASURE_MAX_SEEDS) return `Use at most ${MEASURE_MAX_SEEDS} seeds.`
  return parseSeeds(text) ? null : 'Seeds are whole numbers from 0 up, separated by commas.'
}

export function promptsError(prompts: string[]): string | null {
  if (prompts.length < 1) return 'Add a prompt.'
  if (prompts.length > MEASURE_MAX_PROMPTS) return `Use at most ${MEASURE_MAX_PROMPTS} prompts.`
  if (prompts.some((p) => p.trim() === '')) return 'Fill in every prompt or remove the empty ones.'
  return null
}

const isInt = (n: unknown): n is number => typeof n === 'number' && Number.isInteger(n)

/** The first thing wrong with the numbers of the form, or null. */
export function numbersError(f: Pick<MeasureForm, 'steps' | 'timestepSamples' | 'maxTokensPerLayer' | 'maxRamGb' | 'minFreeRamGb' | 'memCapGb'>): string | null {
  if (!isInt(f.steps) || f.steps < 1 || f.steps > MEASURE_STEPS_MAX) return `Steps must be a whole number from 1 to ${MEASURE_STEPS_MAX}.`
  if (!isInt(f.timestepSamples) || f.timestepSamples < 1 || f.timestepSamples > f.steps) return 'Timestep samples must be a whole number from 1 up to the steps.'
  if (!isInt(f.maxTokensPerLayer) || f.maxTokensPerLayer < MEASURE_TOKENS_MIN || f.maxTokensPerLayer > MEASURE_TOKENS_MAX)
    return `Tokens per layer must be a whole number from ${MEASURE_TOKENS_MIN} to ${MEASURE_TOKENS_MAX}.`
  for (const v of [f.maxRamGb, f.minFreeRamGb, f.memCapGb]) if (v !== null && !(typeof v === 'number' && v > 0)) return 'Memory limits must be above 0 or left empty.'
  return null
}

/** Why a check cannot run (or a measurement start) for these inputs: the first missing or invalid input, or null. */
export function measureInputsReason(
  args: {
    source: string | null
    workflow: { error: string | null; modelLoader: unknown; promptInput: unknown } | null
    form: MeasureForm
  },
  opts?: { sources?: boolean }
): string | null {
  const { source, workflow, form } = args
  // A remote model is uploaded by the rental, so the local source file is not required.
  if (!source && !(form.target === 'vast' && form.sourceMode === 'remote')) return 'Pick a source file.'
  if (!workflow) return 'Choose a workflow.'
  if (workflow.error) return 'Fix the workflow first.'
  if (!workflow.modelLoader) return 'The workflow has no model loader (UNETLoader or similar) to measure.'
  if (!workflow.promptInput) return 'The workflow has no prompt node the prompts can go into.'
  const p = promptsError(form.prompts)
  if (p) return p
  const s = seedsError(form.seedsText)
  if (s) return s
  const n = numbersError(form)
  if (n) return n
  if (form.target === 'vast') return vastInputsReason(form, opts)
  if (!form.device) return 'Pick a device.'
  return null
}

/** The request the main process takes; null while the inputs are not complete. `confirmed` is filtered to the codes the
 *  current check asks for. With `{ sources: false }`, empty or invalid vast remote sources are omitted so the check
 *  can still inspect the workflow and list its extra files. */
export function buildMeasureRequest(
  source: string | null,
  form: MeasureForm,
  confirmed: string[] = [],
  opts?: { sources?: boolean }
): QuantMeasureRequest | null {
  const seeds = parseSeeds(form.seedsText)
  const vastMode = form.target === 'vast'
  // The shared request always carries a device. A rental picks its own GPU, so an unpicked device is sent as CPU and
  // the device card is hidden. Local runs still require a pick.
  const device = form.device ?? (vastMode ? { kind: 'cpu' as const } : null)
  if ((!source && !(vastMode && form.sourceMode === 'remote')) || !form.workflowPath || !device || !seeds || promptsError(form.prompts) || numbersError(form)) return null
  if (vastMode && vastInputsReason(form, opts)) return null
  const relaxed = opts?.sources === false
  const remoteText = form.sourceMode === 'remote' ? form.remoteSource.trim() : ''
  const remoteValid = form.sourceMode === 'remote' && (!relaxed || remoteSourceError(remoteText) === null)
  const base: QuantMeasureRequest = {
    source: vastMode && form.sourceMode === 'remote' && !remoteValid ? '' : (source ?? ''),
    workflowPath: form.workflowPath,
    prompts: form.prompts.map((p) => p.trim()),
    seeds,
    steps: form.steps,
    timestepSamples: form.timestepSamples,
    maxTokensPerLayer: form.maxTokensPerLayer,
    benchmark: form.benchmark,
    device,
    maxRamGb: form.maxRamGb,
    minFreeRamGb: form.minFreeRamGb,
    memCapGb: form.memCapGb,
    confirmed
  }
  if (!vastMode) return base
  const countries = parseCountries(form.countriesText) ?? []
  return {
    ...base,
    target: 'vast',
    vast: { ...form.vast, gpuNames: form.vast.gpuNames.map((g) => g.trim()).filter(Boolean), excludeCountries: countries },
    ...(form.sourceMode === 'remote' ? (remoteValid ? { remoteSource: remoteText } : {}) : { remoteSource: null }),
    extraSources: extraSourcesFromForm(form, { validOnly: relaxed }),
    build: remoteBuildFromForm(form)
  }
}

/** The part of a request that makes a new check necessary (everything except the confirmations). */
export function checkKey(req: QuantMeasureRequest | null): string {
  if (!req) return ''
  return JSON.stringify({ ...req, confirmed: [] })
}

function copyVast(v: QuantVastOptions | null | undefined): QuantVastOptions {
  const base = freshVast()
  if (!v) return base
  return {
    ...base,
    ...v,
    gpuNames: Array.isArray(v.gpuNames) ? v.gpuNames.slice() : base.gpuNames,
    excludeCountries: Array.isArray(v.excludeCountries) ? v.excludeCountries.slice() : base.excludeCountries
  }
}

/** The form a saved request fills (History > Reopen). Confirmations, the price check and the cap tick are never restored. */
export function formFromRequest(req: QuantMeasureRequest): MeasureForm {
  const blank = defaultMeasureForm()
  const vast = req.target === 'vast'
  const extraSources = req.extraSources ?? {}
  const extraMode: Record<string, SourceMode> = {}
  const extraRemote: Record<string, string> = {}
  for (const [key, value] of Object.entries(extraSources)) {
    if (typeof value === 'string' && value.trim() && value.trim() !== 'local') {
      extraMode[key] = 'remote'
      extraRemote[key] = value
    }
  }
  const saved = vast ? copyVast(req.vast) : blank.vast
  return {
    workflowPath: req.workflowPath,
    prompts: req.prompts.length > 0 ? req.prompts.slice(0, MEASURE_MAX_PROMPTS) : [''],
    seedsText: req.seeds.join(', '),
    steps: req.steps,
    timestepSamples: req.timestepSamples,
    maxTokensPerLayer: req.maxTokensPerLayer,
    benchmark: req.benchmark,
    device: req.device,
    maxRamGb: req.maxRamGb,
    minFreeRamGb: req.minFreeRamGb,
    memCapGb: req.memCapGb,
    target: vast ? 'vast' : 'local',
    sourceMode: vast && req.remoteSource ? 'remote' : 'local',
    remoteSource: vast && req.remoteSource ? req.remoteSource : '',
    extraMode,
    extraRemote,
    extraFiles: Object.keys(extraSources),
    vast: saved,
    countriesText: saved.excludeCountries.join(', '),
    buildOn: vast && !!req.build,
    buildTargets: vast && req.build ? req.build.targets.map((t) => (t.kind === 'all' ? { kind: 'all', format: t.format } : { ...t })) : [],
    buildUpload: vast && req.build ? req.build.upload : ''
  }
}

/** Why Measure cannot start now (one plain sentence), or null. The confirm codes the user ticked are `confirmed`. */
export function measureStartReason(args: {
  inputs: string | null
  engine: string | null
  /** Any quantize, mix build or measurement is running. */
  busy: boolean
  starting: boolean
  checking: boolean
  checkError: string | null
  check: QuantMeasureCheck | null
  confirmed: string[]
}): string | null {
  if (args.busy) return 'A quantize or measure run is going.'
  if (args.starting) return 'Starting.'
  if (args.engine) return args.engine
  if (args.inputs) return args.inputs
  if (args.checking) return 'The check is running.'
  if (args.checkError) return `The check failed: ${args.checkError}`
  if (!args.check) return 'The check has not run yet.'
  const block = args.check.issues.find((i) => i.level === 'block')
  if (block) return block.message
  const open = args.check.issues.filter((i) => i.level === 'confirm' && !args.confirmed.includes(i.code))
  if (open.length > 0) return 'Tick the boxes under the check to confirm.'
  return null
}

/** The codes of the confirm issues of a check. */
export function confirmCodes(check: QuantMeasureCheck | null): string[] {
  return check ? check.issues.filter((i) => i.level === 'confirm').map((i) => i.code) : []
}

export function runsText(n: number): string {
  return `${n} calibration run${n === 1 ? '' : 's'}`
}

export const MEASURE_JOB_STATUS: Record<QuantMeasureStatus, { label: string; tone: 'ok' | 'warn' | 'danger' | 'idle'; busy: boolean }> = {
  running: { label: 'Running', tone: 'warn', busy: true },
  done: { label: 'Done', tone: 'ok', busy: false },
  error: { label: 'Failed', tone: 'danger', busy: false },
  cancelled: { label: 'Cancelled', tone: 'idle', busy: false }
}

export function measureJobIsActive(status: QuantMeasureStatus): boolean {
  return status === 'running'
}

/** What a running measurement is doing, in words. */
export function measureStageText(job: Pick<QuantMeasureJob, 'stage' | 'progress'>): string {
  const p = job.progress && job.progress.total > 0 ? job.progress : null
  switch (job.stage) {
    case 'install':
      return 'Installing engine'
    case 'prepare':
      return 'Preparing'
    case 'rent':
      return 'Renting a GPU'
    case 'upload':
      // From the moment the machine is rented: vast.ai needs minutes to start it before anything can be uploaded.
      return 'Starting the machine and uploading files'
    case 'calibrate':
      return p ? `Calibrating run ${Math.min(p.total, p.done + 1)} of ${p.total}` : 'Calibrating'
    case 'measure':
      return p ? `Measuring layer ${Math.min(p.total, p.done + 1)} of ${p.total}` : 'Measuring'
    case 'build':
      return 'Building'
    case 'fetch':
      return 'Fetching results'
    case 'destroy':
      return 'Destroying the rented machine'
    default:
      return 'Working'
  }
}

/** 0..1 of the calibrate or measure stage; null when no count is known (or another stage runs). */
export function measureFraction(job: Pick<QuantMeasureJob, 'stage' | 'progress'>): number | null {
  const p = job.progress
  if ((job.stage !== 'calibrate' && job.stage !== 'measure') || !p || p.total <= 0) return null
  return Math.min(1, Math.max(0, p.done / p.total))
}

/** Keeps the newest state of each measurement, newest first. A finished job is never replaced by a running one. */
export function upsertMeasureJob(jobs: QuantMeasureJob[], job: QuantMeasureJob): QuantMeasureJob[] {
  const i = jobs.findIndex((j) => j.id === job.id)
  let next: QuantMeasureJob[]
  if (i < 0) next = [job, ...jobs]
  else {
    const old = jobs[i]
    if (old.status !== 'running' && job.status === 'running') return jobs
    next = jobs.slice()
    next[i] = job
  }
  return next.sort((a, b) => b.createdAt - a.createdAt)
}

/** One line about a measurement: source, calibration runs, steps. */
export function measureRequestSummary(r: QuantMeasureRequest | null | undefined): string {
  if (!r || typeof r.source !== 'string') return ''
  const runs = Math.max(r.prompts?.length ?? 0, r.seeds?.length ?? 0)
  const names = r.target === 'vast' ? (r.vast?.gpuNames ?? []).map((n) => n.trim()).filter(Boolean).join(', ') : ''
  const where = r.target === 'vast' ? (names ? `on vast.ai (${names})` : 'on vast.ai') : r.device?.kind === 'gpu' ? `GPU ${r.device.index}` : 'CPU'
  const subject = r.source.trim() ? sourceStem(r.source) : r.remoteSource?.trim() || 'Remote model'
  return `${subject}, ${runsText(runs)}, ${r.steps} steps, ${r.benchmark ? 'with speed' : 'error only'}, ${where}`
}

export const OPTIONAL_NUMBER_HINT = 'Use a number above 0, or leave it empty.'

/** The memory cap field's hint: the cap goes to the engine's memory guard and only lowers its limit. */
export const MEMORY_CAP_HINT =
  'Goes to the engine’s memory guard and only lowers its limit. Without Max RAM it counts only when it is below 70% of this PC’s memory; with Max RAM the smaller of the two is used. Empty means the guard’s own limit.'

/** The value of an optional number box: null when empty (the default), the number, or undefined when the text is not a number above 0. */
export function parseOptionalNumber(text: string): number | null | undefined {
  if (text.trim() === '') return null
  const n = Number(text)
  return Number.isFinite(n) && n > 0 ? n : undefined
}

/** Why the text of an optional number box cannot be used, or null. */
export function optionalNumberError(text: string): string | null {
  return parseOptionalNumber(text) === undefined ? OPTIONAL_NUMBER_HINT : null
}
