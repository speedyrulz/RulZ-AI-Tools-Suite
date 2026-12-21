// Pure helpers for "Extract a LoRA" on the Merge page (no React, no IPC).
import {
  EXTRACT_RANK_MAX,
  EXTRACT_RANK_MIN,
  extractMemoryProblem,
  type ExtractCheck,
  type ExtractJob,
  type ExtractKept,
  type ExtractOutput,
  type ExtractRecipe,
  type ExtractStatus
} from '@shared/extract'
import type { MergeJob } from '@shared/merge'
import { formatPercent, jobFraction } from './loraMerge'
import { splitName, validOutputName } from './merge'

/** Longest output name (the merge rule: sanitizeOutputName keeps 120 characters). */
export const EXTRACT_NAME_MAX = 120

/** Which half of the Merge page is showing. */
export type MergePageMode = 'merge' | 'extract' | 'compare' | 'combine'

/** Only names the main process saves unchanged: it removes leading dots and refuses a name without a letter or digit. */
export function validExtractName(name: string): boolean {
  const n = name.trim()
  return validOutputName(name) && n.length <= EXTRACT_NAME_MAX && !n.startsWith('.') && /[A-Za-z0-9]/.test(n)
}

export function validExtractRank(rank: number): boolean {
  return Number.isInteger(rank) && rank >= EXTRACT_RANK_MIN && rank <= EXTRACT_RANK_MAX
}

/** A typed rank as a whole number inside the limits. */
export function clampExtractRank(rank: number): number {
  if (!Number.isFinite(rank)) return EXTRACT_RANK_MIN
  return Math.min(EXTRACT_RANK_MAX, Math.max(EXTRACT_RANK_MIN, Math.round(rank)))
}

/** What a check is valid for. A different key means the check on screen answers another question. */
export function extractKey(r: Pick<ExtractRecipe, 'kind' | 'a' | 'b' | 'rank'>): string {
  return [r.kind, r.a, r.b, r.rank].join('\u0000')
}

function stem(name: string | null | undefined): string {
  return typeof name === 'string' && name ? splitName(name).file.replace(/\.(safetensors|ckpt|pt|pth|bin|gguf)$/i, '') : '?'
}

/** "<B stem>_lora_r32": B is the model whose change is saved. "extracted-lora" while no B is chosen. */
export function suggestExtractName(r: Pick<ExtractRecipe, 'b' | 'rank'>): string {
  if (!r.b) return 'extracted-lora'
  const out = `${stem(r.b)}_lora_r${r.rank}`
    .replace(/[^A-Za-z0-9 _.-]+/g, '_')
    .replace(/^[.\s_]+/, '')
    .slice(0, EXTRACT_NAME_MAX)
    .trim()
  return out === '' ? 'extracted-lora' : out
}

export interface ExtractStartState {
  recipe: ExtractRecipe
  jobs: Array<Pick<ExtractJob, 'status'>>
  check: Pick<ExtractCheck, 'problems'> | null
  /** extractKey of the recipe the check was made for; null when there is no check. */
  checkKey: string | null
  checking: boolean
  checkError: string | null
  starting: boolean
  /** A combine of this session is running: the main process refuses to start next to it. */
  combineRunning?: boolean
}

/** Why the Extract button is off, most useful reason first; null when it can be pressed. */
export function extractStartReason(s: ExtractStartState): string | null {
  const r = s.recipe
  if (s.jobs.some((j) => extractJobIsActive(j.status))) return 'An extract is running. Wait for it or cancel it.'
  if (s.combineRunning) return 'A combine is running. Wait for it or cancel it.'
  if (s.starting) return 'Starting.'
  if (!r.a) return 'Choose the base model (A).'
  if (!r.b) return 'Choose the changed model (B).'
  if (r.a === r.b) return 'A and B are the same file. Choose two different models.'
  if (!validExtractRank(r.rank)) return `The rank must be a whole number from ${EXTRACT_RANK_MIN} to ${EXTRACT_RANK_MAX}.`
  if (!validExtractName(r.outputName)) return 'Give the output a valid name.'
  if (s.checking) return 'The files are still being checked.'
  if (s.checkError) return `The files could not be checked: ${s.checkError}. Try again.`
  if (!s.check || s.checkKey !== extractKey(r)) return 'The files have not been checked yet.'
  if (s.check.problems.length > 0) {
    const more = s.check.problems.length - 1
    return `${s.check.problems[0]}${more > 0 ? ` (and ${more} more in the check)` : ''}`
  }
  return null
}

export function extractJobIsActive(status: ExtractStatus): boolean {
  return status === 'running' || status === 'saving'
}

export const EXTRACT_JOB_STATUS: Record<ExtractStatus, { label: string; tone: 'ok' | 'warn' | 'danger' | 'idle'; busy: boolean }> = {
  running: { label: 'Running', tone: 'warn', busy: true },
  saving: { label: 'Saving', tone: 'warn', busy: true },
  done: { label: 'Done', tone: 'ok', busy: false },
  error: { label: 'Failed', tone: 'danger', busy: false },
  cancelled: { label: 'Cancelled', tone: 'idle', busy: false }
}

const UNKNOWN_STATUS = { label: 'Unknown', tone: 'idle' as const, busy: false }

/** The status to show for a job. A job that finished but whose saved file failed the check is not shown as a success. */
export function extractStatusView(job: Pick<ExtractJob, 'status' | 'output'>): { label: string; tone: 'ok' | 'warn' | 'danger' | 'idle'; busy: boolean } {
  const base = EXTRACT_JOB_STATUS[job.status] ?? UNKNOWN_STATUS
  if (job.status === 'done' && job.output && job.output.verify && job.output.verify.ok === false) return { label: 'Check failed', tone: 'danger', busy: false }
  return base
}

const terminal = (s: ExtractStatus): boolean => s === 'done' || s === 'error' || s === 'cancelled'

/** Replaces or adds a job by id, newest first. A finished job is never replaced by an unfinished one. */
export function upsertExtractJob(jobs: ExtractJob[], job: ExtractJob): ExtractJob[] {
  const i = jobs.findIndex((j) => j.id === job.id)
  if (i >= 0) {
    const next = jobs.slice()
    next[i] = terminal(jobs[i].status) && !terminal(job.status) ? jobs[i] : job
    return next
  }
  return [job, ...jobs].sort((a, b) => b.createdAt - a.createdAt)
}

/** Share of layers done; null while the models are being opened (no progress yet) or the total is 0. */
export function extractFraction(p: ExtractJob['progress']): number | null {
  return jobFraction(p)
}

/** What the progress bar says for a running job. */
export function extractProgressLabel(job: Pick<ExtractJob, 'status' | 'progress'>): string {
  if (job.status === 'saving') return 'Saving the LoRA'
  return job.progress ? 'Layers' : 'Opening the models'
}

/** "<B> − <A>, rank 32": the model that changed, minus its base. */
export function extractRecipeSummary(r: ExtractRecipe): string {
  if (!r || typeof r !== 'object') return ''
  return `${stem(r.b)} − ${stem(r.a)}, rank ${r.rank}${r.kind === 'checkpoint' ? ', image network of the checkpoints' : ''}`
}

/** "Kept 93.4% of the change overall. The lowest layer keeps 71.2% (name)."; null when no layer was saved as a pair. */
export function keptText(kept: ExtractKept | null): string | null {
  if (!kept) return null
  const pct = (v: number): string => formatPercent(Math.min(1, Math.max(0, v)))
  const lowest = kept.minLayer ? ` (${kept.minLayer})` : ''
  return `Kept ${pct(kept.overall)} of the change overall. The lowest layer keeps ${pct(kept.min)}${lowest}.`
}

export const DIFFS_NOTE =
  'ComfyUI and Bake LoRAs read this file. The LoRA merge page cannot merge or shrink it, because biases and 1-D weights are saved as direct differences.'

export const QUANTIZED_NOTE = 'A or B is quantized. The rounding noise of quantized files counts as change, so a low share can still be a good LoRA.'

/** The saved file's check, ready to show. A failed check is a warning, never a success. */
export function extractVerifyView(out: Pick<ExtractOutput, 'verify'>): { ok: boolean; text: string } | null {
  const v = out.verify
  if (!v) return null
  if (v.ok) return { ok: true, text: v.message || 'File checked.' }
  return { ok: false, text: `The check after saving failed: ${v.message || 'no reason given'}. Do not rely on this file.` }
}

/** "C:\ai\ComfyUI\models\loras\extracted\x.safetensors" -> "C:\ai\ComfyUI\models\loras\extracted". The path keeps its own
 *  separators (a drive's root keeps its separator: "C:\x.safetensors" -> "C:\"). */
export function parentFolder(path: string | null | undefined): string {
  if (!path) return ''
  const i = Math.max(path.lastIndexOf('/'), path.lastIndexOf('\\'))
  if (i <= 0) return ''
  return /^[A-Za-z]:$/.test(path.slice(0, i)) ? path.slice(0, i + 1) : path.slice(0, i)
}

/** The name extract:models lists for a merge that was moved into the models folder: always "merged/<file>". Not read
 *  from the folders above it, which differ when diffusion_models or checkpoints is a link to another place. */
export function movedModelName(path: string | null | undefined): string | null {
  const m = /[\\/]merged[\\/]([^\\/]+)$/.exec(path ?? '')
  return m ? `merged/${m[1]}` : null
}

export type ExtractFromMergeState =
  | { show: false }
  | { show: true; disabled: boolean; reason: string | null; recipe: Pick<ExtractRecipe, 'kind' | 'a' | 'b'> | null }

/**
 * The "Extract a LoRA from this merge" button of a finished merge or bake: A is the merge's model A, B is the saved file.
 * Disabled until the file is inside the models folder (after "Move into models"), because the extract reads its models
 * from there.
 */
export function extractFromMergeState(job: MergeJob): ExtractFromMergeState {
  if (job.status !== 'done' || !job.output) return { show: false }
  if (!job.recipe.a) return { show: false }
  if (!job.own) return { show: true, disabled: true, reason: 'Only files of the app’s own server can be extracted.', recipe: null }
  if (!job.output.movedTo) return { show: true, disabled: true, reason: 'Move it into models first.', recipe: null }
  const b = movedModelName(job.output.movedTo)
  if (!b) return { show: true, disabled: true, reason: 'The file is not in the models folder.', recipe: null }
  return { show: true, disabled: false, reason: null, recipe: { kind: job.recipe.kind, a: job.recipe.a, b } }
}

export interface ResultCount {
  label: string
  value: string
}

/** The numbers of a finished extract, in the order they are shown. */
export function resultCounts(out: ExtractOutput): ResultCount[] {
  const n = (v: number): string => (Number.isFinite(v) ? v : 0).toLocaleString('en-US')
  return [
    { label: 'Layers saved', value: n(out.layers) },
    { label: 'Biases and 1-D weights', value: n(out.diffs) },
    { label: 'Unchanged, left out', value: n(out.unchanged) },
    { label: 'Only in one model, left out', value: n(out.unmatched) }
  ]
}

/** Too little memory right now does not stop a job from being queued (the queue frees memory and waits before it fails the
 *  job), so the check's memory sentence is taken out before the form's reasons are looked at. A running extract does not matter. */
export function extractQueueReason(s: Omit<ExtractStartState, 'check'> & { check: (Pick<ExtractCheck, 'problems'> & Partial<Pick<ExtractCheck, 'ramNeededBytes' | 'ramFreeBytes'>>) | null }): string | null {
  const c = s.check
  let check: ExtractStartState['check'] = c
  if (c && typeof c.ramNeededBytes === 'number' && typeof c.ramFreeBytes === 'number' && c.ramNeededBytes > c.ramFreeBytes) {
    const memory = extractMemoryProblem(c.ramNeededBytes, c.ramFreeBytes)
    check = { problems: c.problems.filter((p) => p !== memory) }
  }
  return extractStartReason({ ...s, check, jobs: [], combineRunning: false, starting: false })
}
