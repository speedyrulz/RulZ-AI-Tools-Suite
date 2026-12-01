// Pure helpers for the Verify section of the Quantize page, its results on the Results page and its History entries
// (no React, no IPC).
import {
  DEFAULT_VERIFY,
  MEASURE_MAX_PROMPTS,
  VERIFY_MAX_SEEDS,
  type QuantDevice,
  type QuantVerifyCheck,
  type QuantVerifyJob,
  type QuantVerifyRequest,
  type QuantVerifyResult,
  type QuantVerifySample,
  type QuantVerifyStatus
} from '@shared/quant'
import { formatBytes, sourceStem } from './quant'

export const VERIFY_STEPS_MAX = 200
export const VERIFY_MAX_SEED = Number.MAX_SAFE_INTEGER

/** What the Verify form holds (the target is picked beside it). */
export interface VerifyForm {
  workflowPath: string | null
  prompts: string[]
  /** Comma or space separated whole numbers. */
  seedsText: string
  steps: number
  referenceInt8: boolean
  device: QuantDevice | null
  maxRamGb: number | null
  minFreeRamGb: number | null
  memCapGb: number | null
}

export function defaultVerifyForm(): VerifyForm {
  return {
    workflowPath: null,
    prompts: [''],
    seedsText: DEFAULT_VERIFY.seeds.join(', '),
    steps: DEFAULT_VERIFY.steps,
    referenceInt8: DEFAULT_VERIFY.referenceInt8,
    device: null,
    maxRamGb: DEFAULT_VERIFY.maxRamGb,
    minFreeRamGb: DEFAULT_VERIFY.minFreeRamGb,
    memCapGb: DEFAULT_VERIFY.memCapGb
  }
}

/** Seeds from "1, 2 3": null when something is not a whole number 0..2^53-1, or none or too many were given. */
export function parseVerifySeeds(text: string): number[] | null {
  const parts = text.split(/[\s,;]+/).filter(Boolean)
  if (parts.length < 1 || parts.length > VERIFY_MAX_SEEDS) return null
  const out: number[] = []
  for (const p of parts) {
    if (!/^\d+$/.test(p)) return null
    const n = Number(p)
    if (!Number.isSafeInteger(n) || n < 0 || n > VERIFY_MAX_SEED) return null
    out.push(n)
  }
  return out
}

export function verifySeedsError(text: string): string | null {
  const parts = text.split(/[\s,;]+/).filter(Boolean)
  if (parts.length === 0) return 'Give at least one seed.'
  if (parts.length > VERIFY_MAX_SEEDS) return `Use at most ${VERIFY_MAX_SEEDS} seeds.`
  return parseVerifySeeds(text) ? null : 'Seeds are whole numbers from 0 up, separated by commas.'
}

export function verifyPromptsError(prompts: string[]): string | null {
  if (prompts.length < 1) return 'Add a prompt.'
  if (prompts.length > MEASURE_MAX_PROMPTS) return `Use at most ${MEASURE_MAX_PROMPTS} prompts.`
  if (prompts.some((p) => p.trim() === '')) return 'Fill in every prompt or remove the empty ones.'
  return null
}

const isInt = (n: unknown): n is number => typeof n === 'number' && Number.isInteger(n)

/** The first thing wrong with the numbers of the form, or null. */
export function verifyNumbersError(f: Pick<VerifyForm, 'steps' | 'maxRamGb' | 'minFreeRamGb' | 'memCapGb'>): string | null {
  if (!isInt(f.steps) || f.steps < 1 || f.steps > VERIFY_STEPS_MAX) return `Steps must be a whole number from 1 to ${VERIFY_STEPS_MAX}.`
  for (const v of [f.maxRamGb, f.minFreeRamGb, f.memCapGb]) if (v !== null && !(typeof v === 'number' && v > 0)) return 'Memory limits must be above 0 or left empty.'
  return null
}

/** Why a check cannot run (or a verification start) for these inputs: the first missing or invalid input, or null. */
export function verifyInputsReason(args: {
  target: string | null
  workflow: { error: string | null; modelLoader: unknown; promptInput: unknown } | null
  form: VerifyForm
}): string | null {
  const { target, workflow, form } = args
  if (!target) return 'Pick a quantized file.'
  if (!workflow) return 'Choose a workflow.'
  if (workflow.error) return 'Fix the workflow first.'
  if (!workflow.modelLoader) return 'The workflow has no model loader (UNETLoader or similar) to verify.'
  if (!workflow.promptInput) return 'The workflow has no prompt node the prompts can go into.'
  const p = verifyPromptsError(form.prompts)
  if (p) return p
  const s = verifySeedsError(form.seedsText)
  if (s) return s
  const n = verifyNumbersError(form)
  if (n) return n
  if (!form.device) return 'Pick a device.'
  return null
}

/** The request the main process takes; null while the inputs are not complete. */
export function buildVerifyRequest(target: string | null, form: VerifyForm, confirmed: string[] = []): QuantVerifyRequest | null {
  const seeds = parseVerifySeeds(form.seedsText)
  if (!target || !form.workflowPath || !form.device || !seeds || verifyPromptsError(form.prompts) || verifyNumbersError(form)) return null
  return {
    target,
    workflowPath: form.workflowPath,
    prompts: form.prompts.map((p) => p.trim()),
    seeds,
    steps: form.steps,
    referenceInt8: form.referenceInt8,
    device: form.device,
    maxRamGb: form.maxRamGb,
    minFreeRamGb: form.minFreeRamGb,
    memCapGb: form.memCapGb,
    confirmed
  }
}

/** The part of a request that makes a new check necessary (everything except the confirmations). */
export function verifyCheckKey(req: QuantVerifyRequest | null): string {
  if (!req) return ''
  return JSON.stringify({ ...req, confirmed: [] })
}

/** The form a saved request fills (History > Reopen); confirmations are never restored. */
export function verifyFormFromRequest(req: QuantVerifyRequest): VerifyForm {
  return {
    workflowPath: req.workflowPath,
    prompts: req.prompts.length > 0 ? req.prompts.slice(0, MEASURE_MAX_PROMPTS) : [''],
    seedsText: req.seeds.join(', '),
    steps: req.steps,
    referenceInt8: req.referenceInt8,
    device: req.device,
    maxRamGb: req.maxRamGb,
    minFreeRamGb: req.minFreeRamGb,
    memCapGb: req.memCapGb
  }
}

/** The codes of the confirm issues of a check. */
export function verifyConfirmCodes(check: QuantVerifyCheck | null): string[] {
  return check ? check.issues.filter((i) => i.level === 'confirm').map((i) => i.code) : []
}

/** Why Verify cannot start now (one plain sentence), or null. The confirm codes the user ticked are `confirmed`. */
export function verifyStartReason(args: {
  inputs: string | null
  engine: string | null
  /** Any quantize, mix build, measurement or verification is running. */
  busy: boolean
  starting: boolean
  checking: boolean
  checkError: string | null
  check: QuantVerifyCheck | null
  confirmed: string[]
}): string | null {
  if (args.busy) return 'A quantize, measure or verify run is going.'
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

export const VERIFY_JOB_STATUS: Record<QuantVerifyStatus, { label: string; tone: 'ok' | 'warn' | 'danger' | 'idle'; busy: boolean }> = {
  running: { label: 'Running', tone: 'warn', busy: true },
  done: { label: 'Done', tone: 'ok', busy: false },
  error: { label: 'Failed', tone: 'danger', busy: false },
  cancelled: { label: 'Cancelled', tone: 'idle', busy: false }
}

export function verifyJobIsActive(status: QuantVerifyStatus): boolean {
  return status === 'running'
}

/** What a running verification is doing, in words. */
export function verifyStageText(job: Pick<QuantVerifyJob, 'stage' | 'progress'>): string {
  const p = job.progress && job.progress.total > 0 ? job.progress : null
  const at = p ? Math.min(p.total, p.done + 1) : 0
  switch (job.stage) {
    case 'install':
      return 'Installing engine'
    case 'prepare':
      return 'Preparing'
    case 'reference':
      return p ? `Building the all-int8 reference: layer ${at} of ${p.total}` : 'Building the all-int8 reference'
    case 'render':
      return p ? `Rendering image ${at} of ${p.total}` : 'Rendering images'
    case 'score':
      return 'Scoring'
    default:
      return 'Working'
  }
}

/** 0..1 of the reference or render stage; null when no count is known (or another stage runs). */
export function verifyFraction(job: Pick<QuantVerifyJob, 'stage' | 'progress'>): number | null {
  const p = job.progress
  if ((job.stage !== 'reference' && job.stage !== 'render') || !p || p.total <= 0) return null
  return Math.min(1, Math.max(0, p.done / p.total))
}

/** Keeps the newest state of each verification, newest first. A finished job is never replaced by a running one. */
export function upsertVerifyJob(jobs: QuantVerifyJob[], job: QuantVerifyJob): QuantVerifyJob[] {
  const i = jobs.findIndex((j) => j.id === job.id)
  let next: QuantVerifyJob[]
  if (i < 0) next = [job, ...jobs]
  else {
    const old = jobs[i]
    if (old.status !== 'running' && job.status === 'running') return jobs
    next = jobs.slice()
    next[i] = job
  }
  return next.sort((a, b) => b.createdAt - a.createdAt)
}

export function seedsText(n: number): string {
  return `${n} seed${n === 1 ? '' : 's'}`
}

/** One line about a verification request: file, seeds, steps, reference, device. */
export function verifyRequestSummary(r: QuantVerifyRequest | null | undefined): string {
  if (!r || typeof r.target !== 'string') return ''
  const where = r.device?.kind === 'gpu' ? `GPU ${r.device.index}` : 'CPU'
  const seeds = Array.isArray(r.seeds) ? r.seeds.length : 0
  return `${sourceStem(r.target)}, ${seedsText(seeds)}, ${r.steps} steps, ${r.referenceInt8 ? 'with all-int8 reference' : 'no reference'}, ${where}`
}

// ---- numbers of a result ----

/** "0.987" (3 decimals), or an em dash when missing. */
export function scoreText(v: number | null | undefined): string {
  return typeof v === 'number' && Number.isFinite(v) ? v.toFixed(3) : '—'
}

/** "842 ms" or "1.24 s", or an em dash. */
export function stepTimeText(ms: number | null | undefined): string {
  if (typeof ms !== 'number' || !Number.isFinite(ms) || ms < 0) return '—'
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`
}

function bytesOrDash(v: number | null | undefined): string {
  return typeof v === 'number' && Number.isFinite(v) ? formatBytes(v) : '—'
}

export type VerifyModelKey = 'original' | 'reference' | 'target'

export interface VerifySummaryRow {
  key: VerifyModelKey
  /** Column header text of the model. */
  name: string
  label: string
  size: string
  stepTime: string
  vram: string
  ssim: string
  lpips: string
}

/** Rows of the summary table: Original, all-int8 (when there is one) and Target. */
export function verifySummaryRows(result: QuantVerifyResult | null | undefined): VerifySummaryRow[] {
  if (!result) return []
  const row = (key: VerifyModelKey, name: string, m: QuantVerifyResult['original']): VerifySummaryRow => ({
    key,
    name,
    label: m.label,
    size: bytesOrDash(m.bytes),
    stepTime: stepTimeText(m.stepMs),
    vram: bytesOrDash(m.samplingVramBytes),
    ssim: scoreText(m.meanSsim),
    lpips: scoreText(m.meanLpips)
  })
  const rows = [row('original', 'Original', result.original)]
  if (result.reference) rows.push(row('reference', 'All-int8', result.reference))
  rows.push(row('target', 'Target', result.target))
  return rows
}

/** True when a verification has numbers to show. */
export function verifyHasResult(job: QuantVerifyJob | null | undefined): boolean {
  return !!job && job.status === 'done' && !!job.result && Array.isArray(job.result.samples)
}

/** True when any LPIPS value exists (it is missing until the lpips package is installed). */
export function verifyHasLpips(result: QuantVerifyResult | null | undefined): boolean {
  if (!result) return false
  return [result.original, result.reference, result.target].some((m) => !!m && typeof m.meanLpips === 'number')
}

// ---- Results page ----

export interface VerifyColumn {
  key: VerifyModelKey
  label: string
}

/** Columns of a verification's image table: Original, all-int8 (if any) and Target. */
export function verifyColumns(result: QuantVerifyResult | null | undefined): VerifyColumn[] {
  if (!result) return []
  const cols: VerifyColumn[] = [{ key: 'original', label: 'Original' }]
  if (result.reference) cols.push({ key: 'reference', label: 'All-int8' })
  cols.push({ key: 'target', label: 'Target' })
  return cols
}

export function verifySampleFile(sample: QuantVerifySample | undefined, key: VerifyModelKey): string | null {
  if (!sample) return null
  const f = key === 'original' ? sample.original : key === 'reference' ? sample.reference : sample.target
  return typeof f === 'string' && f !== '' ? f : null
}

/** SSIM and LPIPS of a sample's image against the original's; null for the original itself. */
export function verifySampleScores(sample: QuantVerifySample | undefined, key: VerifyModelKey): { ssim: number | null; lpips: number | null } | null {
  if (!sample || key === 'original') return null
  return key === 'reference' ? { ssim: sample.referenceSsim, lpips: sample.referenceLpips } : { ssim: sample.ssim, lpips: sample.lpips }
}

/** "SSIM 0.982, LPIPS 0.031"; the LPIPS part is left out when there is none. */
export function verifyScoresLine(s: { ssim: number | null; lpips: number | null } | null): string {
  if (!s) return ''
  const parts: string[] = []
  if (typeof s.ssim === 'number') parts.push(`SSIM ${scoreText(s.ssim)}`)
  if (typeof s.lpips === 'number') parts.push(`LPIPS ${scoreText(s.lpips)}`)
  return parts.join(', ')
}

function shorten(text: string, max: number): string {
  const t = text.replace(/\s+/g, ' ').trim()
  return t.length > max ? `${t.slice(0, Math.max(1, max - 1)).trimEnd()}…` : t
}

/** Row label: "Seed 11" and the prompt (shortened). */
export function verifyRowLabel(sample: QuantVerifySample | undefined, max = 80): string {
  if (!sample) return ''
  const prompt = shorten(sample.prompt ?? '', max)
  return prompt ? `Seed ${sample.seed}: ${prompt}` : `Seed ${sample.seed}`
}

/** "Target, Seed 11": names a cell for buttons and the full-size view. */
export function verifyCellTitle(result: QuantVerifyResult, col: number, row: number, max = 60): string {
  const label = verifyColumns(result)[col]?.label ?? ''
  const sample = result.samples[row]
  return `${label}, ${sample ? verifyRowLabel(sample, max) : ''}`.trim()
}

export const verifyImageKey = (jobId: string, file: string): string => `${jobId}/${file}`

/** Image file names of a finished verification (each once). */
export function verifyFiles(job: QuantVerifyJob): string[] {
  const out = new Set<string>()
  for (const s of job.result?.samples ?? []) for (const k of ['original', 'reference', 'target'] as const) {
    const f = verifySampleFile(s, k)
    if (f) out.add(f)
  }
  return [...out]
}

/** Files of a verification that are not in the image cache yet. */
export function verifyMissingFiles(job: QuantVerifyJob, images: Record<string, string>): string[] {
  return verifyFiles(job).filter((f) => !(verifyImageKey(job.id, f) in images))
}

/** Verifications the Results page can show, newest first. */
export function viewableVerifications(jobs: QuantVerifyJob[]): QuantVerifyJob[] {
  return jobs.filter(verifyHasResult).sort((a, b) => b.createdAt - a.createdAt)
}

/** The verification to show: the selected one when viewable, else the newest, else null. */
export function defaultVerifyId(jobs: QuantVerifyJob[], selectedId: string | null): string | null {
  const list = viewableVerifications(jobs)
  return list.find((j) => j.id === selectedId)?.id ?? list[0]?.id ?? null
}

/** Date as "2026-11-30 14:05" for pickers. */
function stamp(ms: number): string {
  const d = new Date(ms)
  const p = (n: number): string => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`
}

export function verifyDate(ms: number): string {
  return Number.isFinite(ms) && ms > 0 ? stamp(ms) : 'unknown date'
}

/** One line for the picker: date, file, label, seeds. */
export function verifyPickerLabel(job: QuantVerifyJob): string {
  const label = job.targetLabel ? ` (${job.targetLabel})` : ''
  const n = job.result?.samples.length ?? job.request.seeds.length
  return `${verifyDate(job.createdAt)} · ${sourceStem(job.request.target)}${label} · ${seedsText(n)}`
}

/** Mean SSIM of the target as text, or null when it was not scored. */
export function verifyMeanSsim(job: QuantVerifyJob): string | null {
  const v = job.result?.target?.meanSsim
  return typeof v === 'number' && Number.isFinite(v) ? scoreText(v) : null
}
