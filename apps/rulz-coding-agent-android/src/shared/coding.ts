// Coding practice: planning a run and scoring the runs. Pure functions, shared by the computer's app and the phone
// app (the phone only reads: it never starts, stops or deletes a run).
import type { CodingFamily, CodingItem, CodingItemStatus, CodingKitTask, CodingRun, CodingSelection } from './types'

export const CODING_ITEM_STATUSES: readonly CodingItemStatus[] = ['pending', 'running', 'works', 'broken', 'could-not-run', 'error', 'stopped']
export const CODING_FAMILIES: readonly CodingFamily[] = ['build', 'fix']
export const MAX_CODING_ATTEMPTS = 3
/** Each task's time limit: a task still working after this long is stopped and graded as it is. */
export const CODING_MINUTES_PER_TASK = 15

export const CODING_GPU_NOTE = 'This keeps the model (GPU) busy while it runs.'
/** A run stops after this many tasks in a row failed with a server or connection error. */
export const CODING_MAX_ERRORS_IN_ROW = 3

/** The selection as sent by a caller, cleaned: anything unknown is "all". */
export function cleanSelection(s: unknown): CodingSelection {
  const x = s as Partial<{ kind: string; family: string; taskId: string }> | null
  if (x?.kind === 'family' && (x.family === 'build' || x.family === 'fix')) return { kind: 'family', family: x.family }
  if (x?.kind === 'task' && typeof x.taskId === 'string' && x.taskId.trim()) return { kind: 'task', taskId: x.taskId.trim().slice(0, 80) }
  return { kind: 'all' }
}

export function cleanAttempts(n: unknown): number {
  const v = typeof n === 'number' && Number.isFinite(n) ? Math.round(n) : 1
  return Math.min(MAX_CODING_ATTEMPTS, Math.max(1, v))
}

/** The run's items: every chosen task's first try (in kit order) before any second try. */
export function planCodingRun(tasks: CodingKitTask[], selection: CodingSelection, attempts: number): CodingItem[] {
  const picked = tasks.filter((t) => (selection.kind === 'all' ? true : selection.kind === 'family' ? t.family === selection.family : t.id === selection.taskId))
  const items: CodingItem[] = []
  for (let attempt = 1; attempt <= cleanAttempts(attempts); attempt++) {
    for (const t of picked) items.push({ taskId: t.id, family: t.family, tier: t.tier, attempt, status: 'pending' })
  }
  return items
}

/** Counts toward the score: the model had its chance and the app could grade it. */
export const isCodingScored = (s: CodingItemStatus): boolean => s === 'works' || s === 'broken'

export const isCodingFinished = (s: CodingItemStatus): boolean => s !== 'pending' && s !== 'running'

export interface CodingScore {
  solved: number
  tried: number
}

export interface CodingRunSummary {
  total: number
  finished: number
  counts: Record<CodingItemStatus, number>
  score: CodingScore
  families: Record<CodingFamily, CodingScore>
  /** Average task time of the scored items, or null. */
  averageMs: number | null
}

const emptyScore = (): CodingScore => ({ solved: 0, tried: 0 })

function scoreItems(items: CodingItem[]): { score: CodingScore; families: Record<CodingFamily, CodingScore>; ms: number[] } {
  const score = emptyScore()
  const families: Record<CodingFamily, CodingScore> = { build: emptyScore(), fix: emptyScore() }
  const ms: number[] = []
  for (const i of items) {
    if (!isCodingScored(i.status)) continue
    const f = families[i.family] ?? (families[i.family] = emptyScore())
    score.tried++
    f.tried++
    if (i.status === 'works') {
      score.solved++
      f.solved++
    }
    if (typeof i.ms === 'number' && Number.isFinite(i.ms)) ms.push(i.ms)
  }
  return { score, families, ms }
}

const mean = (v: number[]): number | null => (v.length ? v.reduce((a, b) => a + b, 0) / v.length : null)

export function summarizeCodingRun(run: Pick<CodingRun, 'items'>): CodingRunSummary {
  const counts = Object.fromEntries(CODING_ITEM_STATUSES.map((s) => [s, 0])) as Record<CodingItemStatus, number>
  for (const i of run.items) counts[i.status] = (counts[i.status] ?? 0) + 1
  const { score, families, ms } = scoreItems(run.items)
  return { total: run.items.length, finished: run.items.filter((i) => isCodingFinished(i.status)).length, counts, score, families, averageMs: mean(ms) }
}

/** One scoreboard line: every run of one model with one set of settings on one kit version. */
export interface CodingScoreRow {
  key: string
  model: string
  fingerprint: string
  settings: string
  kitVersion: string
  runs: number
  score: CodingScore
  families: Record<CodingFamily, CodingScore>
  averageMs: number | null
  lastRunAt: number
  rental: boolean
  cloud: boolean
}

export const codingGroupKey = (run: Pick<CodingRun, 'identity'>): string => `${run.identity.model}\u0000${run.identity.fingerprint}\u0000${run.identity.kitVersion}`

/**
 * The scoreboard: runs grouped by model, settings fingerprint and kit version (never two kit versions in one line),
 * best solve rate first; lines with nothing scored yet go last.
 */
export function codingScoreboard(runs: CodingRun[]): CodingScoreRow[] {
  const groups = new Map<string, CodingRun[]>()
  for (const r of runs) {
    if (!r?.identity) continue
    const k = codingGroupKey(r)
    groups.set(k, [...(groups.get(k) ?? []), r])
  }
  const rows: CodingScoreRow[] = []
  for (const [key, list] of groups) {
    const { score, families, ms } = scoreItems(list.flatMap((r) => r.items))
    const newest = list.reduce((a, b) => (b.createdAt > a.createdAt ? b : a))
    rows.push({
      key,
      model: newest.identity.model,
      fingerprint: newest.identity.fingerprint,
      settings: newest.identity.settings,
      kitVersion: newest.identity.kitVersion,
      runs: list.length,
      score,
      families,
      averageMs: mean(ms),
      lastRunAt: newest.createdAt,
      rental: list.some((r) => !!r.identity.rental),
      cloud: list.some((r) => !!r.identity.cloud)
    })
  }
  const rate = (s: CodingScore): number => (s.tried ? s.solved / s.tried : -1)
  return rows.sort((a, b) => rate(b.score) - rate(a.score) || b.score.tried - a.score.tried || b.lastRunAt - a.lastRunAt)
}

/** "3/4" or "—" when nothing was scored. */
export const scoreText = (s: CodingScore): string => (s.tried ? `${s.solved}/${s.tried}` : '—')

/** The average time per task from past runs (scored items), or null before there are any: the start dialog's estimate. */
export function averageTaskMs(runs: CodingRun[]): number | null {
  return mean(runs.flatMap((r) => r.items.filter((i) => isCodingScored(i.status) && typeof i.ms === 'number').map((i) => i.ms as number)))
}

const isStr = (v: unknown): v is string => typeof v === 'string'
const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)
const RESULTS = new Set(['works', 'broken', 'could-not-run'])

/** One saved item, checked field by field: null when it can't be used; optional fields of the wrong kind are dropped. */
export function cleanCodingItem(raw: unknown): CodingItem | null {
  const x = raw as Record<string, unknown> | null
  if (!x || typeof x !== 'object' || Array.isArray(x)) return null
  if (!isStr(x.taskId) || !x.taskId || !CODING_FAMILIES.includes(x.family as CodingFamily) || !CODING_ITEM_STATUSES.includes(x.status as CodingItemStatus)) return null
  if (!isNum(x.attempt) || !isNum(x.tier)) return null
  const item: CodingItem = { taskId: x.taskId, family: x.family as CodingFamily, tier: x.tier, attempt: x.attempt, status: x.status as CodingItemStatus }
  for (const k of ['folder', 'taskRecordId', 'error', 'model'] as const) if (isStr(x[k])) item[k] = x[k] as string
  // A project key is 16 hex digits (see the main side's projectKey); anything else is dropped.
  if (isStr(x.projectKey) && /^[0-9a-f]{16}$/.test(x.projectKey)) item.projectKey = x.projectKey
  for (const k of ['startedAt', 'ms', 'toolRounds'] as const) if (isNum(x[k])) item[k] = x[k] as number
  for (const k of ['folderGone', 'timedOut'] as const) if (x[k] === true) item[k] = true
  if (Array.isArray(x.checks)) {
    item.checks = x.checks
      .filter((c): c is { name: string; result: CodingItem['status']; detail: string } => !!c && typeof c === 'object' && isStr((c as Record<string, unknown>).name) && RESULTS.has((c as Record<string, unknown>).result as string))
      .map((c) => ({ name: c.name, result: c.result as 'works' | 'broken' | 'could-not-run', detail: isStr(c.detail) ? c.detail : '' }))
  }
  return item
}

/** One saved run, checked: null when it can't be used; bad items are dropped (see cleanCodingItem). */
export function cleanCodingRun(raw: unknown): CodingRun | null {
  const x = raw as Record<string, unknown> | null
  if (!x || typeof x !== 'object' || Array.isArray(x) || !isStr(x.id) || !isNum(x.createdAt) || !Array.isArray(x.items)) return null
  const id = x.identity as Record<string, unknown> | null
  if (!id || typeof id !== 'object' || !isStr(id.model) || !isStr(id.fingerprint) || !isStr(id.kitVersion)) return null
  const status = x.status === 'running' || x.status === 'done' || x.status === 'stopped' ? x.status : 'stopped'
  return {
    id: x.id,
    createdAt: x.createdAt,
    ...(isNum(x.finishedAt) ? { finishedAt: x.finishedAt } : {}),
    status,
    selection: cleanSelection(x.selection),
    attempts: cleanAttempts(x.attempts),
    minutesPerTask: isNum(x.minutesPerTask) && x.minutesPerTask > 0 ? x.minutesPerTask : CODING_MINUTES_PER_TASK,
    identity: {
      model: id.model,
      fingerprint: id.fingerprint,
      settings: isStr(id.settings) ? id.settings : '',
      contextSize: isNum(id.contextSize) ? id.contextSize : null,
      kitVersion: id.kitVersion,
      appVersion: isStr(id.appVersion) ? id.appVersion : '',
      ...(id.rental === true ? { rental: true } : {}),
      ...(id.cloud === true ? { cloud: true } : {})
    },
    items: x.items.map(cleanCodingItem).filter((i): i is CodingItem => i !== null),
    ...(x.offMachineOk === true ? { offMachineOk: true } : {}),
    ...(isStr(x.stopNote) ? { stopNote: x.stopNote } : {})
  }
}

/** A run as saved: one left 'running' by a closed app is shown as stopped, its running item as stopped too. */
export function settleCodingRun(run: CodingRun): CodingRun {
  if (run.status !== 'running') return run
  return { ...run, status: 'stopped', stopNote: run.stopNote ?? 'The app closed while this run was going.', items: run.items.map((i) => (i.status === 'running' ? { ...i, status: 'stopped' } : i)) }
}
