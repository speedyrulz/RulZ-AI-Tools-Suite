// Pure helpers for the Measure section of the Quantize page (no React, no IPC).
import {
  DEFAULT_MEASURE,
  MEASURE_MAX_PROMPTS,
  MEASURE_MAX_SEEDS,
  type QuantDevice,
  type QuantMeasureCheck,
  type QuantMeasureJob,
  type QuantMeasureRequest,
  type QuantMeasureStatus
} from '@shared/quant'
import { sourceStem } from './quant'

export const MEASURE_STEPS_MAX = 200
export const MEASURE_TOKENS_MIN = 16
export const MEASURE_TOKENS_MAX = 4096
export const MAX_SEED = Number.MAX_SAFE_INTEGER

/** What the Measure form holds (the source comes from the Quantize page's source card). */
export interface MeasureForm {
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
    memCapGb: DEFAULT_MEASURE.memCapGb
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
export function measureInputsReason(args: {
  source: string | null
  workflow: { error: string | null; modelLoader: unknown; promptInput: unknown } | null
  form: MeasureForm
}): string | null {
  const { source, workflow, form } = args
  if (!source) return 'Pick a source file.'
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
  if (!form.device) return 'Pick a device.'
  return null
}

/** The request the main process takes; null while the inputs are not complete. `confirmed` is filtered to the codes the
 *  current check asks for. */
export function buildMeasureRequest(source: string | null, form: MeasureForm, confirmed: string[] = []): QuantMeasureRequest | null {
  const seeds = parseSeeds(form.seedsText)
  if (!source || !form.workflowPath || !form.device || !seeds || promptsError(form.prompts) || numbersError(form)) return null
  return {
    source,
    workflowPath: form.workflowPath,
    prompts: form.prompts.map((p) => p.trim()),
    seeds,
    steps: form.steps,
    timestepSamples: form.timestepSamples,
    maxTokensPerLayer: form.maxTokensPerLayer,
    benchmark: form.benchmark,
    device: form.device,
    maxRamGb: form.maxRamGb,
    minFreeRamGb: form.minFreeRamGb,
    memCapGb: form.memCapGb,
    confirmed
  }
}

/** The part of a request that makes a new check necessary (everything except the confirmations). */
export function checkKey(req: QuantMeasureRequest | null): string {
  if (!req) return ''
  return JSON.stringify({ ...req, confirmed: [] })
}

/** The form a saved request fills (History > Reopen); confirmations are never restored. */
export function formFromRequest(req: QuantMeasureRequest): MeasureForm {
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
    memCapGb: req.memCapGb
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
    case 'calibrate':
      return p ? `Calibrating run ${Math.min(p.total, p.done + 1)} of ${p.total}` : 'Calibrating'
    case 'measure':
      return p ? `Measuring layer ${Math.min(p.total, p.done + 1)} of ${p.total}` : 'Measuring'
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
  const where = r.device?.kind === 'gpu' ? `GPU ${r.device.index}` : 'CPU'
  return `${sourceStem(r.source)}, ${runsText(runs)}, ${r.steps} steps, ${r.benchmark ? 'with speed' : 'error only'}, ${where}`
}
