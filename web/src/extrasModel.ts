// What the Compare extras work out from the server's answers, as plain functions (tested): the settings table, the
// experiment numbers and their controls, Average now / the probe-selected soup / post-hoc EMA, Score sample folders, and
// the model card with Upload to Hugging Face (phase 4, release 4d). docs/new-ui-contract.md, "Phase 4, release 4d".
import { ApiError } from './api'
import { splitConfigId } from './compareModel'
import type { StartOutcome } from './testsModel'

export const errMsg = (e: unknown): string => (e instanceof ApiError ? e.message : e instanceof Error ? e.message : 'The request failed')

const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)

/** One decimal, "-" for a number that is not there. */
export const one = (v: number | null | undefined): string => (finite(v) ? v.toFixed(1) : '-')

/** A number at four significant digits ("0.9731", "12.35"), "-" when it is not one. */
export const sig4 = (v: unknown): string => (finite(v) ? String(Number(v.toPrecision(4))) : '-')

// ---------- Settings that differ ----------

export interface SettingsRun { id: string; label: string; partial: boolean }
export interface SettingsRow { setting: string; head: boolean; values: string[]; hidden_difference: boolean }
export interface SettingsAnswer {
  runs: SettingsRun[]
  rows: SettingsRow[]
  same: boolean
  partial: boolean
  left_out: string[]
  unavailable: { id: string; label: string; reason: string }[]
}

export function settingsUrl(ids: string[]): string {
  return `/api/v1/compare/settings?runs=${ids.map(encodeURIComponent).join(',')}`
}

/** The rows that are settings (the first row is the job names). */
export const differingRows = (a: SettingsAnswer): SettingsRow[] => a.rows.filter((r) => !r.head)

export function settingsSummary(a: SettingsAnswer): string {
  const n = differingRows(a).length
  const parts: string[] = []
  parts.push(a.same || n === 0 ? 'The settings are the same in all of these runs.' : `${n} setting${n === 1 ? '' : 's'} differ${n === 1 ? 's' : ''}; every other setting is the same in all of them.`)
  if (a.partial && a.left_out.length) parts.push(`${a.left_out.length} setting${a.left_out.length === 1 ? ' was' : 's were'} left out for every run because a run did not record ${a.left_out.length === 1 ? 'it' : 'them'}.`)
  return parts.join(' ')
}

/** A value cell: values that differ only behind the scrub say so instead of looking equal. */
export const hiddenNote = (r: SettingsRow): string | null => (r.hidden_difference ? 'differs (hidden)' : null)

// ---------- Experiments ----------

export interface ExpChoices { metric: string; start: string | number; how: string; baseline_arm: string }
export interface ExpArm { arm: string; runs: number; finished: number; ids: string[] }
export interface ExpListed { name: string; runs: number; arms: ExpArm[]; choices: ExpChoices }
export interface ExpList { experiments: ExpListed[]; choices_unreadable: boolean; metrics: string[]; hows: string[] }
export interface ExpPoint { label: string; score: number | null; seed: number | null }
export interface ExpRow {
  arm: string
  runs: number
  total: number
  mean: number | null
  sd: number | null
  ci_low: number | null
  ci_high: number | null
  copy_over: number | null
  kept: number | string | null
  source: string | null
  points: ExpPoint[]
  labels: string[]
}
export interface ExpReport { name: string; choices: ExpChoices; rows: ExpRow[]; arms: string[]; baseline: string; verdicts: string[]; pool: string }

export const METRIC_LABEL: Record<string, string> = { combined: 'Combined', face: 'Face', body: 'Body', gold: 'Gold' }
export const HOW_LABEL: Record<string, string> = { mean: 'Mean', best: 'Best', final: 'Final' }
export const metricLabel = (m: string): string => METRIC_LABEL[m] ?? m
export const howLabel = (h: string): string => HOW_LABEL[h] ?? h

/** The experiments that hold two or more of the compared runs (the Compare page shows its numbers without being asked). */
export function sharedExperiments(list: ExpList | null, ids: string[]): ExpListed[] {
  const have = new Set(ids)
  return (list?.experiments ?? []).filter((e) => e.arms.reduce((n, a) => n + a.ids.filter((i) => have.has(i)).length, 0) >= 2)
}

export interface RangeChoice { mode: 'half' | 'step'; step: string }

export function rangeOf(start: string | number | null | undefined): RangeChoice {
  if (typeof start === 'number' && Number.isFinite(start)) return { mode: 'step', step: String(Math.trunc(start)) }
  if (typeof start === 'string' && /^\d+$/.test(start.trim())) return { mode: 'step', step: start.trim() }
  return { mode: 'half', step: '' }
}

export const MAX_START = 999999999

/** `half`, or a whole step from 0 to 999,999,999; null when the text is no step. */
export function startValue(r: RangeChoice): 'half' | number | null {
  if (r.mode === 'half') return 'half'
  const t = r.step.trim()
  if (!/^\d+$/.test(t)) return null
  const n = Number(t)
  return n <= MAX_START ? n : null
}

export function reportUrl(name: string, c: ExpChoices): string {
  const q = [`name=${encodeURIComponent(name)}`, `metric=${encodeURIComponent(c.metric)}`, `start=${encodeURIComponent(String(c.start))}`, `how=${encodeURIComponent(c.how)}`]
  if (c.baseline_arm) q.push(`baseline=${encodeURIComponent(c.baseline_arm)}`)
  return `/api/v1/experiments/report?${q.join('&')}`
}

export function choicesBody(name: string, c: ExpChoices): { name: string; metric: string; start: string | number; how: string; baseline_arm: string } {
  return { name, metric: c.metric, start: c.start, how: c.how, baseline_arm: c.baseline_arm }
}

const Z_SUM = 2.801585 // z(0.975) + z(0.8): the server's runs_needed (95% confidence, 80% power)
export const GAPS = [3, 5, 8] as const

/** Runs per arm that catch a true gap of `gap` points: the server's runstats.runs_needed. */
export function runsNeeded(sd: number | null | undefined, gap: number): number {
  if (!finite(sd) || gap <= 0) return 2
  return Math.max(2, Math.ceil(2 * ((Z_SUM * sd) / gap) ** 2 - 1e-12))
}

export interface GapNeed { arm: string; against: string; sd: number; needed: { gap: number; runs: number }[] }

/** How many runs per arm would settle a 3, 5 or 8 point gap, for each arm against the baseline (the pooled spread of the two; an arm with fewer than 2 runs gives nothing). */
export function gapsNeeded(r: ExpReport): GapNeed[] {
  const base = r.rows.find((x) => x.arm === r.baseline)
  if (!base || base.runs < 2 || !finite(base.sd)) return []
  const out: GapNeed[] = []
  for (const row of r.rows) {
    if (row === base || row.runs < 2 || !finite(row.sd)) continue
    const pooled = Math.sqrt(((base.runs - 1) * base.sd ** 2 + (row.runs - 1) * row.sd ** 2) / (base.runs + row.runs - 2))
    out.push({ arm: row.arm, against: base.arm, sd: pooled, needed: GAPS.map((gap) => ({ gap, runs: runsNeeded(pooled, gap) })) })
  }
  return out
}

/** A verdict sentence that says "settled" (the interval excludes 0) and is not "not settled". */
export const isSettled = (v: string): boolean => /: settled,/.test(v)

export function intervalText(r: ExpRow): string {
  return finite(r.ci_low) && finite(r.ci_high) ? `${one(r.ci_low)} to ${one(r.ci_high)}` : '-'
}

export const sourceText = (s: string | null): string => (s ? s.replace(/-/g, ' ') : '-')

/** A count or a note from the arms table, "-" when the arm has none. */
export const copyOf = (v: number | string | null | undefined): string => (v == null || v === '' ? '-' : String(v))

// ---------- Opaque keys, one Start press = one key ----------

export type KeyedKind = 'started' | 'refused' | 'busy' | 'unknown' | 'lost' | 'unavailable' | 'error'
export interface Keyed { kind: KeyedKind; message: string; id: string | null }

/** An error of a keyed POST (soup-run, score-folders, card/upload). A reply that never came, or a gateway's own 5xx, may hide a start: it is `lost` (the key is kept). 502 `unknown` is "may have started" and is never worded as "not started". */
export function keyedError(e: unknown, words: { lost: string; unknown: string }): Keyed {
  if (!(e instanceof ApiError)) return { kind: 'lost', message: words.lost, id: null }
  if (e.status === 409 && e.code === 'in_progress') return { kind: 'busy', message: 'This is still on its way. Wait a moment.', id: null }
  if (e.status === 409) return { kind: 'refused', message: e.message, id: null }
  if (e.status === 502 && e.code === 'unknown') {
    const b = (e.body && typeof e.body === 'object' ? e.body : {}) as { id?: unknown }
    return { kind: 'unknown', message: /may have/i.test(e.message) ? e.message : words.unknown, id: typeof b.id === 'string' ? b.id : null }
  }
  if (e.status === 503) return { kind: 'unavailable', message: e.message, id: null }
  if (e.status >= 500 && /^\d+$/.test(e.code)) return { kind: 'lost', message: words.lost, id: null }
  return { kind: 'error', message: e.message, id: null }
}

/** The kinds a StartAttempt takes (it keeps the key for lost, busy and unknown). */
export const settleKind = (k: KeyedKind): StartOutcome['kind'] => k

/** A body as the text a StartAttempt compares: the same body, the same key. The token is never part of it. */
export const bodySig = (b: unknown): string => JSON.stringify(b)

// ---------- Average now, probe-selected soup, post-hoc EMA ----------

export interface AvgFile { key: string; name: string; kind: string; step: number | null; expert: string | null; size: number; modified: number | null; url: string }
export interface AvgRun { id: string; label: string; job: string; ok: boolean; reason: string | null; live: boolean; files: AvgFile[]; checkpoints: string[] }
export interface EmaDefaults { mode: 'power' | 'decay'; sigma: number; decay: number; end_decay: number | null; rank: number | null }
export interface AvgDefaults { rank: number; strengths: string; ema: EmaDefaults }
export interface AvgOptions { runs: AvgRun[]; busy: boolean; defaults: AvgDefaults }
export interface AvgReport { agreement?: number; norm_ratio?: number; energy?: number; strength?: number; effective_step?: number; layers?: number; ingredients?: number; rank?: number; steps?: number[]; weights?: number[]; how?: string }
/** `note`: where a soup of mixed configurations went; the server also puts it first in `text`, which is what the job box shows (so `note` is not shown again). */
export interface AvgResult { file: string; url: string; saved: string; text: string; report: AvgReport; note?: string | null }
export interface AvgJob {
  id: string
  kind: 'soup' | 'ema'
  run: string
  state: 'running' | 'done' | 'failed'
  message: string
  started: number | null
  ended: number | null
  seconds: number | null
  error: string | null
  result: AvgResult | null
}
export interface AvgJobs { busy: boolean; jobs: AvgJob[] }

export const MAX_SOUP_FILES = 32

export function avgUrl(ids: string[]): string {
  return `/api/v1/compare/average/options?runs=${ids.map(encodeURIComponent).join(',')}`
}

/** A file the averaging may take: an expert file of a two-expert pair never is. */
export const averageable = (f: AvgFile): boolean => !f.expert

/** Each usable run's final file (a run with no final file starts with nothing ticked). */
export function defaultPicks(o: AvgOptions): string[] {
  const out: string[] = []
  for (const r of o.runs) {
    if (!r.ok || r.live) continue
    const f = r.files.find((x) => x.kind === 'final' && averageable(x))
    if (f) out.push(f.key)
  }
  return out
}

/** The ticked keys in the page's own order (runs, then each run's files), so "the first file" is the same whatever the tick order. */
export function orderedPicks(o: AvgOptions, ticked: Iterable<string>): string[] {
  const set = new Set(ticked)
  const out: string[] = []
  for (const r of o.runs) for (const f of r.files) if (set.has(f.key)) out.push(f.key)
  return out
}

export function runOfKey(o: AvgOptions, key: string): AvgRun | null {
  return o.runs.find((r) => r.files.some((f) => f.key === key)) ?? null
}

export function fileOfKey(o: AvgOptions, key: string): AvgFile | null {
  for (const r of o.runs) {
    const f = r.files.find((x) => x.key === key)
    if (f) return f
  }
  return null
}

export const SOUP_MIXED_NOTE = "This soup mixes configurations, so it is in the race's own files, not in a column."
export const SOUP_FIRST_CONFIG_NOTE = "The first file is a race configuration's, and the others are not all its own: the soup is in the race's own files, not in a column."

export interface SoupDest {
  /** The run whose folder (and label) the soup is written for. */
  run: AvgRun
  /** The file's base name (the server adds -2, -3 ... when it is taken or would read two ways). */
  file: string
  /** The soup is a race configuration's own file, shown in that configuration's column. */
  column: boolean
  /** The race itself owns the soup (no column). */
  race: boolean
  /** The server's wording for a soup that goes to the race, else null. */
  note: string | null
  /** Who the folder belongs to, for the sentence ("My race", "My race: fast"). */
  label: string
}

/** A configuration run's id is "<race>~<name>": its race's id and name (an options row's id is the id the page asked for). */
function configOfRun(r: AvgRun): { parent: string; name: string } | null {
  return splitConfigId(r.id)
}

/** The race's job name from a configuration row: the row's job is <job>_<name> (a configuration's own file job), or the race's. */
function raceJobOf(r: AvgRun, name: string): string {
  const tail = `_${name}`
  return r.job.endsWith(tail) ? r.job.slice(0, -tail.length) : r.job
}

/** Where a seed soup goes, by the server's rule (compareroutes soup_owner): all files of ONE configuration: its own folder name
 * <job>_<name>_soup_plain, in its column; files mixing a race's configurations (or a configuration and the race's own files,
 * in either order): the race's own <job>_soup_plain, in no column; a configuration's file first and other runs after it: the race's
 * folder under the race's name, never a configuration's; otherwise the first file's run. */
export function soupDestination(o: AvgOptions, keys: string[]): SoupDest | null {
  const runs = keys.map((k) => runOfKey(o, k)).filter((r): r is AvgRun => !!r)
  const first = runs[0]
  if (!first) return null
  const fc = configOfRun(first)
  const raceOf = (r: AvgRun): string => configOfRun(r)?.parent ?? r.id
  if (fc) {
    const label = first.label.endsWith(`: ${fc.name}`) ? first.label.slice(0, -(fc.name.length + 2)) : first.label
    if (runs.every((r) => { const c = configOfRun(r); return !!c && c.parent === fc.parent && c.name === fc.name })) {
      const job = first.job.endsWith(`_${fc.name}`) ? first.job : `${first.job}_${fc.name}`
      return { run: first, file: `${job}_soup_plain.safetensors`, column: true, race: false, note: null, label: first.label }
    }
    const sameRace = runs.every((r) => raceOf(r) === fc.parent)
    return { run: first, file: `${raceJobOf(first, fc.name)}_soup_plain.safetensors`, column: false, race: true, note: sameRace ? SOUP_MIXED_NOTE : SOUP_FIRST_CONFIG_NOTE, label }
  }
  const mixes = runs.some((r) => configOfRun(r)?.parent === first.id)
  if (mixes && runs.every((r) => raceOf(r) === first.id)) {
    return { run: first, file: `${first.job}_soup_plain.safetensors`, column: false, race: true, note: SOUP_MIXED_NOTE, label: first.label }
  }
  return { run: first, file: `${first.job}_soup_plain.safetensors`, column: false, race: false, note: null, label: first.label }
}

/** Rank as typed: blank is "the inputs' rank" when `blankOk`; 0 is exact; at most 4096. */
export function parseRank(text: string, blankOk: boolean): { ok: true; value: number | null } | { ok: false; error: string } {
  const t = text.trim()
  if (!t) return blankOk ? { ok: true, value: null } : { ok: false, error: 'Give a rank.' }
  if (!/^\d+$/.test(t)) return { ok: false, error: 'Rank is a whole number: 0 (exact) up to 4096.' }
  const n = Number(t)
  return n <= 4096 ? { ok: true, value: n } : { ok: false, error: 'Rank is at most 4096.' }
}

/** "1.0, 1.15 1.3" as numbers above 0; null when any part is not one (or there is none). */
export function parseStrengths(text: string): number[] | null {
  const parts = text.split(/[\s,;]+/).filter(Boolean)
  if (!parts.length) return null
  const out: number[] = []
  for (const p of parts) {
    const n = Number(p)
    if (!Number.isFinite(n) || n <= 0) return null
    out.push(n)
  }
  return out
}

export function soupProblems(keys: string[], rank: string): string[] {
  const out: string[] = []
  if (keys.length < 2) out.push('Tick at least 2 files.')
  if (keys.length > MAX_SOUP_FILES) out.push(`At most ${MAX_SOUP_FILES} files.`)
  const r = parseRank(rank, false)
  if (!r.ok) out.push(r.error)
  return out
}

export interface SoupInput { keys: string[]; rank: string; strengths: string; name: string }

export function soupRunProblems(i: SoupInput): string[] {
  const out = soupProblems(i.keys, i.rank)
  if (!parseStrengths(i.strengths)) out.push('Strengths are numbers above 0, separated by commas or spaces.')
  return out
}

export interface SoupRunBody { files: string[]; rank: number; strengths: string; name?: string }
export function soupRunBody(i: SoupInput): SoupRunBody | null {
  if (soupRunProblems(i).length) return null
  const rank = parseRank(i.rank, false)
  const body: SoupRunBody = { files: i.keys, rank: rank.ok && rank.value != null ? rank.value : 0, strengths: i.strengths.trim() }
  if (i.name.trim()) body.name = i.name.trim()
  return body
}

export interface SoupCheck {
  ok: boolean
  can_queue: boolean
  source: { id: string; label: string; job: string } | null
  job: string | null
  files: { key: string; run: string; name: string }[]
  rank: number
  strengths: string
  refusal: string | null
  start: string[]
  queue: string[]
  warnings: string[]
  notes: string[]
}

/** Start now: the check passed and nothing stops a start. */
export const canStartNow = (c: SoupCheck | null): boolean => !!c && c.ok && !c.refusal && c.start.length === 0
export const canQueue = (c: SoupCheck | null): boolean => !!c && c.ok && !c.refusal && c.can_queue && c.queue.length === 0

export interface SoupRunAnswer { started: boolean; run: string | null; entry: string | null; message: string; repeat?: boolean }
export interface SoupRunOutcome extends Keyed { run: string | null; entry: string | null }

export const SOUP_LOST = 'The Trainer did not get an answer. The run may have started or been queued: look at Runs and the queue before you try again.'
export const SOUP_UNKNOWN = 'The run may have started or been queued. Look at Runs and the queue before you try again.'

export function interpretSoupRun(a: SoupRunAnswer): SoupRunOutcome {
  if (a.started === true || a.entry) return { kind: 'started', message: a.message, id: a.run ?? a.entry, run: a.run, entry: a.entry }
  return { kind: 'refused', message: a.message || 'The soup run was not started.', id: null, run: null, entry: null }
}

export function interpretSoupRunError(e: unknown): SoupRunOutcome {
  const k = keyedError(e, { lost: SOUP_LOST, unknown: SOUP_UNKNOWN })
  return { ...k, run: null, entry: null }
}

export interface EmaInput {
  files: 'checkpoints' | 'picked'
  keys: string[]
  mode: 'power' | 'decay'
  sigma: string
  decay: string
  endDecay: string
  rank: string
}

export const MAX_EMA_FILES = 32

const num = (t: string): number | null => (t.trim() !== '' && Number.isFinite(Number(t)) ? Number(t) : null)

export function emaProblems(i: EmaInput): string[] {
  const out: string[] = []
  if (i.files === 'picked') {
    if (i.keys.length < 2) out.push('Tick at least 2 checkpoints.')
    if (i.keys.length > MAX_EMA_FILES) out.push(`At most ${MAX_EMA_FILES} checkpoints.`)
  }
  if (i.mode === 'power') {
    const s = num(i.sigma)
    if (s == null || s < 0.01 || s > 0.28) out.push('Sigma is a number from 0.01 to 0.28.')
  } else {
    const d = num(i.decay)
    if (d == null || d < 0 || d > 0.999) out.push('Decay is a number from 0 to 0.999.')
    if (i.endDecay.trim()) {
      const e = num(i.endDecay)
      if (e == null || e < 0 || e > 0.999) out.push('End decay is a number from 0 to 0.999, or blank.')
    }
  }
  const r = parseRank(i.rank, true)
  if (!r.ok) out.push(r.error)
  return out
}

export interface EmaBody { files: 'checkpoints' | string[]; mode: 'power' | 'decay'; sigma?: number; decay?: number; end_decay?: number | null; rank: number | null; confirm: true }

export function emaBody(i: EmaInput): EmaBody | null {
  if (emaProblems(i).length) return null
  const rank = parseRank(i.rank, true)
  const body: EmaBody = { files: i.files === 'checkpoints' ? 'checkpoints' : i.keys, mode: i.mode, rank: rank.ok ? rank.value : null, confirm: true }
  if (i.mode === 'power') body.sigma = Number(i.sigma)
  else {
    body.decay = Number(i.decay)
    body.end_decay = i.endDecay.trim() ? Number(i.endDecay) : null
  }
  return body
}

/** The tag in the EMA file's name (the server's): sr<sigma> for Power, b<decay>[-<end decay>] for Decay. */
export function emaTag(i: EmaInput): string {
  const n = (t: string): string => String(Number(t))
  return i.mode === 'power' ? `sr${n(i.sigma)}` : `b${n(i.decay)}${i.endDecay.trim() ? `-${n(i.endDecay)}` : ''}`
}

export function reportLines(r: AvgReport | null | undefined): string[] {
  if (!r) return []
  const out: string[] = []
  if (finite(r.agreement)) out.push(`Agreement ${sig4(r.agreement)}`)
  if (finite(r.norm_ratio)) out.push(`Norm ratio ${sig4(r.norm_ratio)}`)
  if (finite(r.energy)) out.push(`Retained energy ${sig4(r.energy)}`)
  if (finite(r.effective_step)) out.push(`Effective step ${Math.round(r.effective_step)}`)
  if (finite(r.rank)) out.push(`Rank ${r.rank}`)
  if (finite(r.layers)) out.push(`${r.layers} layers`)
  if (finite(r.ingredients)) out.push(`${r.ingredients} files`)
  return out
}

export function jobLine(j: AvgJob): string {
  const what = j.kind === 'soup' ? 'Seed soup' : 'Post-hoc EMA'
  if (j.state === 'running') return `${what}: ${j.message || 'working'}`
  if (j.state === 'done') return `${what}: done${j.seconds != null ? ` in ${Math.max(1, Math.round(j.seconds))} s` : ''}.`
  return `${what}: failed. ${j.error ?? j.message}`
}

export const isRunning = (j: AvgJob | null | undefined): boolean => !!j && j.state === 'running'

export const BUSY_TEXT = 'Another averaging job (Seed soup or Post-hoc EMA) is running; wait for it to finish.'

// ---------- Score sample folders ----------

export const MAX_SCORE_ROWS = 8

export interface ScoreDraft { runs: string[]; folders: string; refs: string; baseline: string; gpu: string; faceWeight: string }
export interface ScoreBody { runs: string[]; folders: { path: string }[]; refs?: { from: string }; baseline?: string; gpu: string; face_weight: number }

/** One typed path per line: a Windows drive path, a UNC path or a POSIX path. */
export const isAbsolutePath = (p: string): boolean => /^[a-zA-Z]:[\\/]/.test(p) || /^\\\\/.test(p) || p.startsWith('/')

export function folderLines(text: string): string[] {
  return text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean)
}

export function scoreProblems(d: ScoreDraft): string[] {
  const out: string[] = []
  const lines = folderLines(d.folders)
  if (d.runs.length + lines.length === 0) out.push('Pick a run or type a folder.')
  if (d.runs.length + lines.length > MAX_SCORE_ROWS) out.push(`At most ${MAX_SCORE_ROWS} runs and folders in all.`)
  for (const l of lines) if (!isAbsolutePath(l)) out.push(`The full path is needed: ${l}`)
  if (d.baseline.trim() && !isAbsolutePath(d.baseline.trim())) out.push('The baseline folder needs its full path.')
  const w = Number(d.faceWeight)
  if (d.faceWeight.trim() === '' || !Number.isFinite(w) || w < 0 || w > 100) out.push('Face weight is a number from 0 to 100.')
  return out
}

export function scoreBody(d: ScoreDraft): ScoreBody | null {
  if (scoreProblems(d).length) return null
  const body: ScoreBody = { runs: d.runs, folders: folderLines(d.folders).map((path) => ({ path })), gpu: d.gpu, face_weight: Number(d.faceWeight) }
  if (d.refs) body.refs = { from: d.refs }
  if (d.baseline.trim()) body.baseline = d.baseline.trim()
  return body
}

export interface ScoreCheckRow { name: string; source: 'run' | 'folder'; id: string | null; path: string | null; ok: boolean; reason: string | null; pictures: number; face: number; body: number; both: number; steps: number[] | number | null }
export interface ScoreCheck {
  ok: boolean
  runs: ScoreCheckRow[]
  baseline: unknown
  refs: { from: string | null; face: number; body: number; missing: string[] | null; typed: boolean }
  pictures: number
  face_pictures: number
  body_pictures: number
  estimate_s: number | null
  gpu: { device: string; free: boolean | null; held_by: string | null }
  refusals: string[]
  notes: string[]
  face_weight: number
}

export function estimateText(s: number | null | undefined): string {
  if (!finite(s) || s <= 0) return ''
  if (s < 90) return `about ${Math.max(1, Math.round(s))} s`
  if (s < 5400) return `about ${Math.round(s / 60)} min`
  return `about ${(s / 3600).toFixed(1)} h`
}

export function gpuText(g: ScoreCheck['gpu']): string {
  if (g.held_by) return `${g.device} is held by ${g.held_by}.`
  if (g.device === 'cpu') return 'On the CPU: slower, no GPU is held.'
  return g.free === false ? `${g.device} is not free.` : `${g.device} is free.`
}

export type ScoreState = 'queued' | 'loading' | 'scoring' | 'saving' | 'done' | 'failed' | 'stopped'
export const SCORE_FINAL: string[] = ['done', 'failed', 'stopped']
export const scoreFinal = (state: string): boolean => SCORE_FINAL.includes(state)

export const SCORE_STATE_TEXT: Record<string, string> = { queued: 'Queued', loading: 'Loading', scoring: 'Scoring', saving: 'Saving', done: 'Done', failed: 'Failed', stopped: 'Stopped' }
export const scoreStateText = (s: string): string => SCORE_STATE_TEXT[s] ?? s
export const scoreBadge = (s: string): string => (s === 'done' ? 'rz-badge--ok' : s === 'failed' ? 'rz-badge--danger' : s === 'stopped' ? '' : 'rz-badge--info')

export interface ScoreListed { id: string; state: string; created: number | null; device: string; names: string[]; text: string | null; stopping: boolean; frac: number | null }
export interface ScoreByStep { run: string; step: number; face: number | null; gold: number | null; body: number | null; n_face: number; n_body: number }
export interface ScoreRun extends ScoreListed {
  sources: { name: string; source: string; id: string | null; path: string | null }[]
  baseline: string | null
  face_weight: number
  summary: string[]
  error: string | null
  workbook: string | null
  by_step: ScoreByStep[]
  pictures: number
}

export const SCORE_LOST = 'The Trainer did not get an answer. The scoring may have started: look at the list of earlier scorings before you try again.'
export const SCORE_UNKNOWN = 'The scoring may have started. Look at the list of earlier scorings before you try again.'

export const scoreMetrics = ['face', 'gold', 'body'] as const
export type ScoreMetric = (typeof scoreMetrics)[number]

/** Steps and scores of one metric per run, in the order the runs first appear. `index` is the run's rank among ALL runs of
 *  the result (before any metric filtering), so a run keeps its colour in every metric view. Two runs with the same label
 *  are told apart by a repeated step (the second one starts again at the same step) and get "(2)", "(3)" in their name. */
export function scoreSeries(rows: ScoreByStep[], metric: ScoreMetric): { name: string; index: number; data: number[][] }[] {
  const out = new Map<string, { label: string; n: number; data: number[][] }>()
  const seen = new Map<string, number>()
  const perLabel = new Map<string, number>()
  for (const r of rows) {
    const rep = seen.get(`${r.run}|${r.step}`) ?? 0
    seen.set(`${r.run}|${r.step}`, rep + 1)
    const k = `${rep}|${r.run}`
    if (!out.has(k)) {
      const n = (perLabel.get(r.run) ?? 0) + 1
      perLabel.set(r.run, n)
      out.set(k, { label: r.run, n, data: [] })
    }
    const v = r[metric]
    if (finite(v)) out.get(k)!.data.push([r.step, v])
  }
  return [...out.values()].map((s, index) => ({ name: s.n > 1 ? `${s.label} (${s.n})` : s.label, index, data: s.data.sort((a, b) => a[0] - b[0]) }))
}

/** A result with steps worth a chart: some run has two or more points. */
export const hasSteps = (rows: ScoreByStep[]): boolean => new Set(rows.map((r) => r.step)).size > 1

// ---------- Model card and Upload to Hugging Face ----------

export interface CardFile { name: string; step: number | null; final: boolean; size: number }
export interface CardPicture { key: string; step: number | null; url: string }
export interface CardDefaults {
  title: string
  repo_file: string
  trigger_word: string
  description: string
  license_id: string
  license_name: string
  license_link: string
  widget_prompt: string
  include_scores: boolean
  images: string[]
}
export interface CardAnswer {
  file: string
  step: number | null
  files: CardFile[]
  defaults: CardDefaults
  licenses: { id: string; label: string }[]
  pictures: CardPicture[]
  pictures_at_step: boolean
  scores: unknown
  card: { exists: boolean; ready: boolean }
  job_name_warning: boolean
  saved_login: boolean
  live: boolean
}

export interface CardForm extends CardDefaults { allow_job_name: boolean }

export const formOfCard = (a: CardAnswer): CardForm => ({ ...a.defaults, images: [...a.defaults.images], allow_job_name: false })

export function cardUrl(runId: string, file: string): string {
  return `/api/v1/runs/${encodeURIComponent(runId)}/card?file=${encodeURIComponent(file)}`
}

export function cardProblems(f: CardForm): string[] {
  const out: string[] = []
  if (!f.title.trim()) out.push('Give the card a title.')
  if (!f.repo_file.trim()) out.push('Give the file a name in the repo.')
  if (f.license_id === 'other' && !f.license_name.trim()) out.push('Give the licence a name, or pick another licence choice.')
  return out
}

export interface CardBody extends CardForm { file: string; replace_existing: boolean; confirm: true }
export function cardBody(file: string, f: CardForm, replace: boolean): CardBody {
  return { ...f, file, replace_existing: replace, confirm: true }
}

export interface CardWritten { files: { name: string; size: number }[]; readme: string; readme_body: string; civitai: string; manifest_hash: string; card: { exists: boolean; ready: boolean }; file_url: string; never_uploaded: string[] }
export interface PrivacyProblem { level: string; where: string; message: string }
export type CardWriteError =
  | { kind: 'privacy'; message: string; problems: PrivacyProblem[]; onlyJobName: boolean }
  | { kind: 'exists'; message: string }
  | { kind: 'busy'; message: string }
  | { kind: 'error'; message: string }

export function interpretCardError(e: unknown): CardWriteError {
  if (!(e instanceof ApiError)) return { kind: 'error', message: errMsg(e) }
  const b = (e.body && typeof e.body === 'object' ? e.body : {}) as { problems?: unknown; only_job_name?: unknown }
  if (e.status === 400 && e.code === 'privacy') {
    const list = Array.isArray(b.problems) ? b.problems : []
    const problems = list.filter((p): p is Record<string, unknown> => !!p && typeof p === 'object').map((p) => ({ level: String(p.level ?? ''), where: String(p.where ?? ''), message: String(p.message ?? '') }))
    return { kind: 'privacy', message: e.message, problems, onlyJobName: b.only_job_name === true }
  }
  if (e.status === 409 && e.code === 'exists') return { kind: 'exists', message: e.message }
  if (e.status === 409 && e.code === 'busy') return { kind: 'busy', message: e.message }
  return { kind: 'error', message: e.message }
}

export const REPO_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/

export function repoProblem(id: string): string | null {
  const t = id.trim()
  if (!t) return 'Type the repo as user/name.'
  return REPO_ID_RE.test(t) ? null : 'The repo is written user/name (letters, digits, dots, dashes and underscores).'
}

export interface UploadPlan {
  repo_id: string
  exists: boolean
  visibility: 'private' | 'public' | null
  will_create: boolean
  private: boolean
  files: { name: string; size: number }[]
  readme_replaced: boolean
  public_warning: boolean
  manifest_hash: string
}

/** What an upload would do, as short sentences (the plan, and the confirm dialog repeats them). */
export function planLines(p: UploadPlan): string[] {
  const out: string[] = []
  if (p.exists) out.push(`${p.repo_id} exists and is ${p.visibility ?? 'of unknown visibility'}. Its visibility is kept.`)
  else out.push(`${p.repo_id} does not exist: it will be created as ${p.private ? 'private' : 'public'}.`)
  out.push(`${p.files.length} file${p.files.length === 1 ? '' : 's'} will be uploaded in one commit.`)
  if (p.readme_replaced) out.push('The README in the repo is replaced by this card.')
  return out
}

export interface UploadBody { repo_id: string; private: boolean; allow_job_name: boolean; manifest_hash: string; upload_key: string; confirm: true; token?: string }

/** The upload's identity for its key: what was planned, never the token. */
export const uploadSig = (runId: string, repo: string, isPrivate: boolean, allow: boolean, hash: string): string => bodySig({ runId, repo, isPrivate, allow, hash })

export type UploadOutcomeName = 'done' | 'failed_nothing_uploaded' | 'repo_created_nothing_uploaded' | 'repo_may_exist_nothing_uploaded' | 'may_have_uploaded'
export interface UploadJob { id: string; run: string; repo_id: string; state: 'uploading' | 'done' | 'failed'; outcome: UploadOutcomeName | null; url: string | null; message: string | null; started: number | null; ended: number | null }

export const UPLOAD_LOST = 'The Trainer did not get an answer. The upload may have started: check the repo before trying again.'
export const UPLOAD_UNKNOWN = 'The upload may have started: check the repo before trying again.'

export interface OutcomeText { tone: 'ok' | 'error' | 'warn'; text: string }

export function uploadOutcome(j: UploadJob): OutcomeText {
  const more = j.message ? ` ${j.message}` : ''
  switch (j.outcome) {
    case 'done': return { tone: 'ok', text: `Uploaded to ${j.repo_id}.` }
    case 'failed_nothing_uploaded': return { tone: 'error', text: `Nothing was uploaded.${more}` }
    case 'repo_created_nothing_uploaded': return { tone: 'warn', text: `The repo ${j.repo_id} was created, but nothing was uploaded.${more}` }
    case 'repo_may_exist_nothing_uploaded': return { tone: 'warn', text: `Nothing was uploaded, and the repo ${j.repo_id} may exist: look at the repo and its visibility first.${more}` }
    case 'may_have_uploaded': return { tone: 'warn', text: `The upload may have gone through: check the repo ${j.repo_id} before trying again.${more}` }
    default: return j.state === 'uploading' ? { tone: 'ok', text: 'Uploading.' } : { tone: 'error', text: `The upload ended without a clear answer: check the repo ${j.repo_id} before trying again.${more}` }
  }
}

/** The repo's page on the hub, only when the server's address is one (an https address on huggingface.co). */
export function repoLink(j: UploadJob): string | null {
  if (j.outcome !== 'done' || !j.url) return null
  try {
    const u = new URL(j.url)
    return u.protocol === 'https:' && (u.hostname === 'huggingface.co' || u.hostname.endsWith('.huggingface.co')) ? u.toString() : null
  } catch {
    return null
  }
}

/** The key of a probe picture from its address (".../files/probes/<rel>"), for the all-steps view. */
export function probeKeyOfUrl(url: string): string | null {
  const m = /\/files\/probes\/(.+?)(?:\?.*)?$/.exec(url)
  if (!m) return null
  try {
    return decodeURIComponent(m[1])
  } catch {
    return m[1]
  }
}
