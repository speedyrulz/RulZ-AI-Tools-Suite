// Downloaded models on a vast.ai rental (rulztrainer/modelstore.py through /api/v1/models): types, calls and the pure
// helpers of the "Free disk space?" dialog and the Settings list.
import { sendJson, getJson } from './api'

export interface ModelEntry {
  id: string
  kind: string
  label: string
  size_bytes: number
  redownloadable: boolean
  note: string
  known: boolean
  busy: string
  needed_by: string
  status: string
  selectable: boolean
  ticked: boolean
}

export interface Checklist {
  on_rental: boolean
  busy: string[]
  unresolved: string[]
  entries: ModelEntry[]
  ticked_bytes: number
  ask_on_model_change: boolean
  /** The server's Train draft could not be turned into settings: nothing can be ticked. */
  draft_unreadable?: boolean
}

export interface DeleteResult {
  freed_bytes: number
  deleted: string[]
  refused: [string, string][]
  failed: [string, string][]
  error: string
  unresolved: string[]
}

export const fetchList = (): Promise<Checklist> => getJson<Checklist>('/api/v1/models/downloaded')
export const fetchChecklist = (draft: { id: string; rev: number }): Promise<Checklist> => sendJson<Checklist>('POST', '/api/v1/models/checklist', draft)
/** `draft`: the Train draft whose model is kept. `manual`: a deletion from the Settings list (allowed with or without a draft). */
export const deleteModels = (ids: string[], draft?: { id: string; rev: number }, manual = false): Promise<DeleteResult> =>
  sendJson<DeleteResult>('POST', '/api/v1/models/delete', { ids, ...(draft ?? {}), ...(manual || !draft ? { manual: true } : {}) })
export const saveAsk = (ask: boolean): Promise<{ ask_on_model_change: boolean }> => sendJson('PUT', '/api/v1/models/settings', { ask_on_model_change: ask })

/** 12884901888 -> "12.0 GB" (one decimal, as the dialog shows sizes). */
export function gbOne(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '-'
  return `${(bytes / 1024 ** 3).toFixed(1)} GB`
}

/** The Settings list is not about a "new model": what the server calls that is what is set on the Train page. */
export function relabelOwn(list: Checklist): Checklist {
  const own = (t: string) => t.split('needed by the new model').join('set on the Train page').split('the new model').join('set on the Train page')
  return { ...list, entries: list.entries.map((e) => ({ ...e, needed_by: own(e.needed_by), status: own(e.status) })) }
}

export const DRAFT_UNREAD = 'Your Train settings could not be read, so nothing is ticked.'

/** The ids ticked at the start: the server's default ticks, and only those that can be ticked at all. */
export function initialTicks(list: Checklist): Set<string> {
  if (list.busy.length || list.unresolved.length) return new Set()
  return new Set(list.entries.filter((e) => e.selectable && e.ticked).map((e) => e.id))
}

/** Why nothing can be ticked (a run or test is going, or what a run needs could not be worked out): "" when ticking works. */
export function lockedReason(list: Checklist): string {
  if (list.busy.length) return `Nothing can be deleted now: ${list.busy.join('; ')}.`
  if (list.unresolved.length) return `Nothing can be ticked: cannot tell what ${list.unresolved.join('; ')} needs.`
  return ''
}

/** The sum of the ticked sizes (an id that is not listed, or cannot be ticked, counts 0). */
export function tickedTotal(entries: ModelEntry[], ticks: ReadonlySet<string>): number {
  return entries.reduce((sum, e) => sum + (e.selectable && ticks.has(e.id) ? e.size_bytes : 0), 0)
}

export function tickedIds(entries: ModelEntry[], ticks: ReadonlySet<string>): string[] {
  return entries.filter((e) => e.selectable && ticks.has(e.id)).map((e) => e.id)
}

export function toggle(ticks: ReadonlySet<string>, id: string): Set<string> {
  const next = new Set(ticks)
  if (!next.delete(id)) next.add(id)
  return next
}

/** Whether a pick should open the dialog: a rental, the setting on, nothing running, and a listed model other than the new pick's own. */
export function shouldAsk(list: Checklist): boolean {
  return list.on_rental && list.ask_on_model_change && list.busy.length === 0 && list.entries.some((e) => e.needed_by !== 'the new model')
}

/** A pick, as the dialog remembers a "Keep all" for it. */
export function pickKey(values: Record<string, unknown> | undefined): string {
  return `${String(values?.model_preset ?? '')}|${String(values?.model_path ?? '')}`
}

/** "Freed 12.0 GB" (or what went wrong), and one line for each model that was refused or failed. */
export function resultText(r: DeleteResult, labels: Record<string, string> = {}): { head: string; problems: string[] } {
  const name = (id: string) => labels[id] ?? id
  const problems = [...r.refused.map(([id, why]) => `${name(id)}: ${why}`), ...r.failed.map(([id, why]) => `${name(id)}: ${why}`)]
  const head = r.deleted.length ? `Freed ${gbOne(r.freed_bytes)}` : r.error || 'Nothing was deleted'
  return { head, problems: r.error && r.deleted.length ? [r.error, ...problems] : problems }
}
