// Pure helpers for "Combine fine-tunes" on the Merge page (no React, no IPC).
import {
  COMBINE_DROP_MAX,
  COMBINE_DROP_MIN,
  COMBINE_KEEP_MAX,
  COMBINE_KEEP_MIN,
  COMBINE_MAX_TUNES,
  COMBINE_MIN_TUNES,
  COMBINE_SEED_MAX,
  COMBINE_WEIGHT_MAX,
  DEFAULT_COMBINE_RECIPE,
  combineMemoryProblem,
  type CombineCheck,
  type CombineJob,
  type CombineOutput,
  type CombineRecipe,
  type CombineStatus,
  type CombineTune
} from '@shared/combine'
import { validExtractName } from './extract'
import { formatSize, jobFraction } from './loraMerge'
import { splitName } from './merge'

/** The smallest weight the slider and the box offer. The contract only asks for more than 0. */
export const COMBINE_WEIGHT_MIN = 0.05

/** The same name rule as extracts: the main process saves exactly the name the form shows. */
export const validCombineName = validExtractName

export function validCombineWeight(w: number): boolean {
  return typeof w === 'number' && Number.isFinite(w) && w > 0 && w <= COMBINE_WEIGHT_MAX
}

export function validCombineKeep(keep: number): boolean {
  return typeof keep === 'number' && Number.isFinite(keep) && keep >= COMBINE_KEEP_MIN && keep <= COMBINE_KEEP_MAX
}

export function validCombineDrop(drop: number): boolean {
  return typeof drop === 'number' && Number.isFinite(drop) && drop >= COMBINE_DROP_MIN && drop <= COMBINE_DROP_MAX
}

export function validCombineSeed(seed: number): boolean {
  return typeof seed === 'number' && Number.isInteger(seed) && seed >= 0 && seed <= COMBINE_SEED_MAX
}

/** A typed weight inside its limits, with the two decimals the box shows, so the form always shows what is sent. */
export function clampCombineWeight(w: number): number {
  if (!Number.isFinite(w)) return 1
  return Math.min(COMBINE_WEIGHT_MAX, Math.max(COMBINE_WEIGHT_MIN, Math.round(w * 100) / 100))
}

export function clampCombineSeed(seed: number): number {
  if (!Number.isFinite(seed)) return 0
  return Math.min(COMBINE_SEED_MAX, Math.max(0, Math.round(seed)))
}

/** A share (0.2) as the percentage the form shows (20), with at most one decimal. */
export function percentFromShare(share: number): number {
  return Math.round(share * 1000) / 10
}

/** A typed percentage (20) as a share (0.2) inside the limits, with at most one decimal. */
export function keepFromPercent(percent: number): number {
  if (!Number.isFinite(percent)) return COMBINE_KEEP_MIN
  return Math.min(COMBINE_KEEP_MAX, Math.max(COMBINE_KEEP_MIN, Math.round(percent * 10) / 1000))
}

export function dropFromPercent(percent: number): number {
  if (!Number.isFinite(percent)) return COMBINE_DROP_MIN
  return Math.min(COMBINE_DROP_MAX, Math.max(COMBINE_DROP_MIN, Math.round(percent * 10) / 1000))
}

/** "20%", "12.5%". */
export function percentText(share: number): string {
  return `${percentFromShare(Number.isFinite(share) ? share : 0)}%`
}

/** A whole number from 0 to 2^32 - 1 for the "New random seed" button. */
export function newCombineSeed(random: () => number = Math.random): number {
  return clampCombineSeed(Math.floor(random() * (COMBINE_SEED_MAX + 1)))
}

// ---- the list of fine-tunes ----

export function addTune(tunes: CombineTune[]): CombineTune[] {
  if (tunes.length >= COMBINE_MAX_TUNES) return tunes
  return [...tunes, { name: '', weight: 1 }]
}

export function removeTune(tunes: CombineTune[], i: number): CombineTune[] {
  if (i < 0 || i >= tunes.length || tunes.length <= COMBINE_MIN_TUNES) return tunes
  return tunes.filter((_, k) => k !== i)
}

export function setTune(tunes: CombineTune[], i: number, patch: Partial<CombineTune>): CombineTune[] {
  if (i < 0 || i >= tunes.length) return tunes
  const next = tunes.slice()
  next[i] = { ...next[i], ...patch }
  return next
}

/** A recipe read from a saved entry or a queue file, made safe to load into the form: a field that is missing or of the wrong
 *  type gets its default. A number that is outside its limits is kept, so the form shows it and the start button says what is
 *  wrong; nothing is changed behind the user's back. */
export function normalizeCombineRecipe(raw: unknown): CombineRecipe {
  const r = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>
  const d = DEFAULT_COMBINE_RECIPE
  const num = (v: unknown, fallback: number): number => (typeof v === 'number' && Number.isFinite(v) ? v : fallback)
  const tunes: CombineTune[] = (Array.isArray(r.tunes) ? r.tunes : []).map((t) => {
    const o = (t && typeof t === 'object' ? t : {}) as Record<string, unknown>
    return { name: typeof o.name === 'string' ? o.name : '', weight: num(o.weight, 1) }
  })
  while (tunes.length < COMBINE_MIN_TUNES) tunes.push({ name: '', weight: 1 })
  return {
    kind: r.kind === 'checkpoint' ? 'checkpoint' : 'diffusion',
    a: typeof r.a === 'string' ? r.a : '',
    tunes,
    method: r.method === 'dare' ? 'dare' : 'ties',
    keep: num(r.keep, d.keep),
    drop: num(r.drop, d.drop),
    seed: num(r.seed, d.seed),
    textEncoder: r.textEncoder === 'a' ? 'a' : 'combine',
    outputName: typeof r.outputName === 'string' ? r.outputName : d.outputName
  }
}

const tunesOf = (r: Pick<CombineRecipe, 'tunes'>): CombineTune[] => (Array.isArray(r.tunes) ? r.tunes : [])

/** What a check is valid for. A different key means the check on screen answers another question. Settings the chosen method
 *  does not use are left out, so changing them does not ask again. */
export function combineKey(r: Omit<CombineRecipe, 'outputName'> | CombineRecipe): string {
  return JSON.stringify([
    r.kind,
    r.a,
    tunesOf(r).map((t) => [t.name, t.weight]),
    r.method,
    r.method === 'ties' ? [r.keep] : [r.drop, r.seed],
    r.kind === 'checkpoint' ? r.textEncoder : null
  ])
}

/** The part of the key that names the files. A change here clears the answer on screen; any other change keeps it until the
 *  new one comes. */
export function combineSourcesKey(r: Pick<CombineRecipe, 'kind' | 'a' | 'tunes'>): string {
  return JSON.stringify([r.kind, r.a, tunesOf(r).map((t) => t.name)])
}

/** The first fault of the form itself (no jobs, no check), in the order the start button words it; null when there is none. */
function formReason(r: CombineRecipe, forCheck: boolean): string | null {
  const tunes = tunesOf(r)
  if (!r.a) return 'Choose the base model (A).'
  if (tunes.length < COMBINE_MIN_TUNES) return `Add at least ${COMBINE_MIN_TUNES} fine-tunes.`
  if (tunes.length > COMBINE_MAX_TUNES) return `Use at most ${COMBINE_MAX_TUNES} fine-tunes.`
  const empty = tunes.findIndex((t) => !t.name)
  if (forCheck && tunes.every((t) => !t.name)) return 'Choose a fine-tune.'
  if (!forCheck && empty >= 0) return `Choose fine-tune ${empty + 1}, or remove it.`
  for (let i = 0; i < tunes.length; i++) {
    if (!tunes[i].name) continue
    if (tunes[i].name === r.a) return `Fine-tune ${i + 1} is the base model. Choose a different file.`
    for (let j = i + 1; j < tunes.length; j++) if (tunes[j].name === tunes[i].name) return `Fine-tunes ${i + 1} and ${j + 1} are the same file. Choose different models.`
  }
  const badWeight = tunes.findIndex((t) => !validCombineWeight(t.weight))
  if (badWeight >= 0) return `The weight of fine-tune ${badWeight + 1} must be more than 0 and at most ${COMBINE_WEIGHT_MAX}.`
  if (r.method === 'ties' && !validCombineKeep(r.keep)) return `Keep must be from ${percentText(COMBINE_KEEP_MIN)} to ${percentText(COMBINE_KEEP_MAX)}.`
  if (r.method === 'dare') {
    if (!validCombineDrop(r.drop)) return `Drop must be from ${percentText(COMBINE_DROP_MIN)} to ${percentText(COMBINE_DROP_MAX)}.`
    if (!validCombineSeed(r.seed)) return `The seed must be a whole number from 0 to ${COMBINE_SEED_MAX}.`
  }
  return null
}

/** True when the form holds a question the check can answer: the base model, at least one fine-tune, no file twice, numbers inside
 *  their limits. A fine-tune that is not chosen yet does not stop it (the check reports it as missing). */
export function combineCanCheck(r: CombineRecipe): boolean {
  return formReason(r, true) === null
}

/** "<A stem>_ties" / "<A stem>_dare": the base model and the method. "combined-model" while no A is chosen. */
export function suggestCombineName(r: Pick<CombineRecipe, 'a' | 'method'>): string {
  if (!r.a) return DEFAULT_COMBINE_RECIPE.outputName
  const out = `${stem(r.a)}_${r.method}`
    .replace(/[^A-Za-z0-9 _.-]+/g, '_')
    .replace(/^[.\s_]+/, '')
    .slice(0, 120)
    .trim()
  return out === '' ? DEFAULT_COMBINE_RECIPE.outputName : out
}

function stem(name: string | null | undefined): string {
  return typeof name === 'string' && name ? splitName(name).file.replace(/\.(safetensors|ckpt|pt|pth|bin|gguf)$/i, '') : '?'
}

export interface CombineStartState {
  recipe: CombineRecipe
  jobs: Array<Pick<CombineJob, 'status'>>
  /** An extract or a comparison runs: the main process refuses to start next to them. */
  otherRunning?: 'extract' | 'compare' | null
  check: Pick<CombineCheck, 'problems'> | null
  /** combineKey of the recipe the check was made for; null when there is no check. */
  checkKey: string | null
  checking: boolean
  checkError: string | null
  starting: boolean
}

export function combineJobIsActive(status: CombineStatus): boolean {
  return status === 'running' || status === 'checking' || status === 'saving'
}

/** Why the "Combine and save" button is off, most useful reason first; null when it can be pressed. */
export function combineStartReason(s: CombineStartState): string | null {
  const r = s.recipe
  if (s.jobs.some((j) => combineJobIsActive(j.status))) return 'A combine is running. Wait for it or cancel it.'
  if (s.otherRunning === 'extract') return 'An extract is running. Wait for it or cancel it.'
  if (s.otherRunning === 'compare') return 'A comparison is running. Wait for it or cancel it.'
  if (s.starting) return 'Starting.'
  const form = formReason(r, false)
  if (form) return form
  if (!validCombineName(r.outputName)) return 'Give the output a valid name.'
  if (s.checking) return 'The files are still being checked.'
  if (s.checkError) return `The files could not be checked: ${s.checkError}. Try again.`
  if (!s.check || s.checkKey !== combineKey(r)) return 'The files have not been checked yet.'
  if (s.check.problems.length > 0) {
    const more = s.check.problems.length - 1
    return `${s.check.problems[0]}${more > 0 ? ` (and ${more} more in the check)` : ''}`
  }
  return null
}

/** Too little memory right now does not stop a job from being queued (the queue frees memory and waits before it fails the job),
 *  so the check's memory sentence is taken out before the form's reasons are looked at. A running job does not matter. */
export function combineQueueReason(
  s: Omit<CombineStartState, 'check'> & { check: (Pick<CombineCheck, 'problems'> & Partial<Pick<CombineCheck, 'ramNeededBytes' | 'ramFreeBytes'>>) | null }
): string | null {
  const c = s.check
  let check: CombineStartState['check'] = c
  if (c && typeof c.ramNeededBytes === 'number' && typeof c.ramFreeBytes === 'number' && c.ramNeededBytes > c.ramFreeBytes) {
    const memory = combineMemoryProblem(c.ramNeededBytes, c.ramFreeBytes)
    check = { problems: c.problems.filter((p) => p !== memory) }
  }
  return combineStartReason({ ...s, check, jobs: [], otherRunning: null, starting: false })
}

type Tone = 'ok' | 'warn' | 'danger' | 'idle'

export const COMBINE_JOB_STATUS: Record<CombineStatus, { label: string; tone: Tone; busy: boolean }> = {
  running: { label: 'Running', tone: 'warn', busy: true },
  checking: { label: 'Checking the file', tone: 'warn', busy: true },
  saving: { label: 'Saving', tone: 'warn', busy: true },
  done: { label: 'Done', tone: 'ok', busy: false },
  error: { label: 'Failed', tone: 'danger', busy: false },
  cancelled: { label: 'Cancelled', tone: 'idle', busy: false }
}

const UNKNOWN_STATUS = { label: 'Unknown', tone: 'idle' as const, busy: false }

/** The status to show for a job. A job that finished but whose saved file failed the check is not shown as a success. */
export function combineStatusView(job: Pick<CombineJob, 'status' | 'output'>): { label: string; tone: Tone; busy: boolean } {
  const base = COMBINE_JOB_STATUS[job.status] ?? UNKNOWN_STATUS
  if (job.status === 'done' && job.output && job.output.verify && job.output.verify.ok === false) return { label: 'Check failed', tone: 'danger', busy: false }
  return base
}

const terminal = (s: CombineStatus): boolean => s === 'done' || s === 'error' || s === 'cancelled'

/** Replaces or adds a job by id, newest first. A finished job is never replaced by an unfinished one. */
export function upsertCombineJob(jobs: CombineJob[], job: CombineJob): CombineJob[] {
  const i = jobs.findIndex((j) => j.id === job.id)
  if (i >= 0) {
    const next = jobs.slice()
    next[i] = terminal(jobs[i].status) && !terminal(job.status) ? jobs[i] : job
    return next
  }
  return [job, ...jobs].sort((a, b) => b.createdAt - a.createdAt)
}

/** Share done; null while the files are being opened (no progress yet), while saving, or when the total is 0. */
export function combineFraction(job: Pick<CombineJob, 'status' | 'progress'>): number | null {
  return job.status === 'saving' ? null : jobFraction(job.progress)
}

/** What the progress bar says for a running job. */
export function combineProgressLabel(job: Pick<CombineJob, 'status' | 'progress'>): string {
  if (job.status === 'saving') return 'Moving the model into the models folder'
  if (job.status === 'checking') return 'Checking the saved file'
  return job.progress ? 'Writing the model' : 'Opening the models'
}

/** The numbers beside the label: bytes written while running, layers while checking; null when there is nothing to count. */
export function combineProgressCount(job: Pick<CombineJob, 'status' | 'progress'>): string | null {
  const p = job.progress
  if (!p || (job.status !== 'running' && job.status !== 'checking')) return null
  if (job.status === 'running') return `${formatSize(p.done)} / ${formatSize(p.total)}`
  return `${p.done.toLocaleString('en-US')} / ${p.total.toLocaleString('en-US')} layers`
}

/** "TIES of tune-a × 1, tune-b × 0.8 on base, keep 20%": what was combined, on which base model, and the method's setting. */
export function combineRecipeSummary(r: CombineRecipe, output?: Pick<CombineOutput, 'textEncoder'> | null): string {
  if (!r || typeof r !== 'object') return ''
  const weight = (w: unknown): string => String(Math.round((typeof w === 'number' && Number.isFinite(w) ? w : 0) * 1000) / 1000)
  const tunes = tunesOf(r)
    .map((t) => `${stem(t?.name)} × ${weight(t?.weight)}`)
    .join(', ')
  const share = (v: unknown): string => percentText(typeof v === 'number' ? v : 0)
  const method = r.method === 'dare' ? `DARE of ${tunes} on ${stem(r.a)}, drop ${share(r.drop)}, seed ${typeof r.seed === 'number' ? r.seed : 0}` : `TIES of ${tunes} on ${stem(r.a)}, keep ${share(r.keep)}`
  if (r.kind !== 'checkpoint') return method
  if (r.textEncoder === 'a') return `${method}, checkpoint, text encoder kept from the base model`
  // The plan can keep the base model's text encoder although combining it was asked: the finished job says so.
  const te = output?.textEncoder
  if (te?.result === 'kept') return `${method}, checkpoint, text encoder kept from the base model${typeof te.reason === 'string' && te.reason ? ` (${te.reason})` : ''}`
  return `${method}, checkpoint, text encoder combined too`
}

export interface CombineCount {
  label: string
  value: string
}

/** The numbers of a finished combine, in the order they are shown. */
export function combineCounts(out: CombineOutput): CombineCount[] {
  const n = (v: number): string => (Number.isFinite(v) ? v : 0).toLocaleString('en-US')
  return [
    { label: 'Layers combined', value: n(out.combined) },
    { label: 'Taken whole from one fine-tune', value: n(out.single) },
    { label: 'Unchanged', value: n(out.unchanged) },
    { label: 'Copied from the base model', value: n(out.copied) }
  ]
}

/** One plain sentence on what each method does. */
export const COMBINE_METHOD_TEXT: Record<CombineRecipe['method'], string> = {
  ties: "TIES keeps the strongest part of each fine-tune's changes, finds the direction they add up to at every value, and averages only the changes that point that way.",
  dare: "DARE drops a share of each fine-tune's changes at random, scales up the rest to make up for it, and adds the changes of all fine-tunes together."
}
