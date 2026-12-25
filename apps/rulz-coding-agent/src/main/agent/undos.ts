// What "Bring it back" has to know of each Undo besides the files (project/snapshots.ts has those): which tasks it
// marked, and the saved checks and Second look reports it took away. Kept with the project, newest last.
import { isReadOnlyTask, requestItem } from '@shared/history'
import type { ReviewReport, TaskRecord, TimelineItem, UndoInfo } from '@shared/types'
import { isPoint, type UndonePoint } from '../project/snapshots'
import type { ProjectData } from '../project/store'
import type { CheckRun, SavedCheck } from './savedChecks'

export type Notice = Extract<TimelineItem, { kind: 'notice' }>

export interface UndoEntry {
  point: UndonePoint
  /** The Undo notice, which gets the button. */
  notice: string
  title: string
  /** Exactly the tasks this undo marked, the one it went back to before first. */
  tasks: string[]
  /** The newest task at the time: one after it that can change files ends the way back. */
  last: string
  /** What the model is told about the undo: taken back when it was not sent yet. */
  note: string
  /** The checks it removed, and the ones it changed as they were before. */
  removed: SavedCheck[]
  changed: SavedCheck[]
  runs: CheckRun[]
  reviews: { task: string; report: ReviewReport }[]
  /** The notices of those reports, each with the item it stood after. */
  notices: { item: Notice; after: string | null }[]
}

/** An older undo is forgotten when there are more. */
export const MAX_UNDOS = 20

const isText = (v: unknown): v is string => typeof v === 'string'
const isNumber = (v: unknown): v is number => typeof v === 'number'
const listOf = (v: unknown, ok: (x: never) => boolean): boolean => Array.isArray(v) && v.every((x) => !!x && ok(x as never))
const isCheck = (c: SavedCheck): boolean =>
  isText(c.id) && isText(c.name) && isText(c.createdBy) && isNumber(c.createdAt) && isText(c.page?.path) && isText(c.page.kind) && [c.actions, c.expectText, c.expectAbsent].every(Array.isArray)
const isRun = (r: CheckRun): boolean => isText(r.taskId) && isNumber(r.at) && listOf(r.results, (x: CheckRun['results'][number]) => isText(x.id))
const isReport = (r: ReviewReport): boolean => !!r && isText(r.text) && isText(r.status) && isNumber(r.findings) && listOf(r.leftOut, (f: ReviewReport['leftOut'][number]) => isText(f.path))

/**
 * Whether an entry of a saved project is whole and still true: its tasks are undone, their requests and the notice are
 * in the conversation, and no task that can change files came after it.
 */
function usable(u: UndoEntry, { tasks, timeline }: ProjectData): boolean {
  const whole =
    !!u &&
    isPoint(u.point) &&
    [u.notice, u.title, u.last, u.note].every(isText) &&
    listOf(u.tasks, isText) &&
    listOf(u.removed, isCheck) &&
    listOf(u.changed, isCheck) &&
    listOf(u.runs, isRun) &&
    listOf(u.reviews, (r: UndoEntry['reviews'][number]) => isText(r.task) && isReport(r.report)) &&
    listOf(u.notices, (n: UndoEntry['notices'][number]) => isText(n.item?.id) && n.item.kind === 'notice' && isText(n.item.text))
  if (!whole) return false
  // Very old tasks are not kept.
  const known = tasks.filter((t) => u.tasks.includes(t.id))
  const last = tasks.findIndex((t) => t.id === u.last)
  // An older version of the app deletes requests without knowing of this list: their work must not come back alone.
  if (!timeline.some((i) => i.id === u.notice) || known.some((t) => t.files.length && !requestItem(timeline, t.id))) return false
  return known.length > 0 && known.every((t) => t.undone) && last >= 0 && tasks.slice(last + 1).every(isReadOnlyTask)
}

/**
 * The undos of a saved project that can be trusted, which may be damaged or have been used by another version of the
 * app meanwhile. An older one can only come back after all newer ones, so it goes with the first bad one.
 */
export function usableUndos(data: ProjectData): UndoEntry[] {
  const all: UndoEntry[] = Array.isArray(data.undos) ? data.undos : []
  const bad = all.findLastIndex((u) => !usable(u, data))
  return all.slice(bad + 1).slice(-MAX_UNDOS)
}

/**
 * What the window needs. Deleting one of `tasks` ends the way back: a request that changed files (such work must never
 * be in the project without the request), or the one the Undo notice belongs to.
 */
export function undoInfos(list: UndoEntry[], tasks: TaskRecord[]): UndoInfo[] {
  const changed = new Set(tasks.filter((t) => t.files.length).map((t) => t.id))
  return list.map((u) => ({ notice: u.notice, tasks: u.tasks.filter((id, i) => i === 0 || changed.has(id)) }))
}

/** The titles of the tasks undone along with `first`, for the owner and the model: not those that changed nothing. */
export const laterTasks = (tasks: TaskRecord[], first: string): string[] => tasks.filter((t) => t.id !== first).filter((t) => !t.unchanged).map((t) => `"${t.title}"`)
export const andLater = (later: string[]): string => (later.length ? ` and ${later.length} later task${later.length > 1 ? 's' : ''}` : '')

/** Puts the checks and results of an undo back. What the owner did with a check since then stays. */
function putBackChecks(data: ProjectData, u: UndoEntry): void {
  if (u.removed.length || u.changed.length) {
    const checks = data.checks ?? []
    for (const old of u.changed) {
      const i = checks.findIndex((c) => c.id === old.id)
      // Retired since, so by the owner: that one stays retired, whatever is undone or brought back.
      if (i >= 0 && !checks[i].retiredAt) checks[i] = old
    }
    const have = new Set(checks.map((c) => c.id))
    data.checks = [...checks, ...u.removed.filter((c) => !have.has(c.id))].sort((a, b) => a.createdAt - b.createdAt)
  }
  if (u.runs.length) {
    const runs = data.checkRuns ?? []
    const have = new Set(runs.map((r) => r.taskId))
    data.checkRuns = [...runs, ...u.runs.filter((r) => !have.has(r.taskId))].sort((a, b) => a.at - b.at)
  }
}

const TAKEN_BACK = ' and then took that undo back, so everything created or changed there was in the project again, as before the undo. Check the files before relying on earlier results.'
const backNote = (title: string, later: string[]): string => `The owner undid the task "${title}"${later.length ? ` (and the later tasks ${later.join(', ')})` : ''}${TAKEN_BACK}`

/** The model's note that the files are back. The one about the undo goes, when the model never read it. */
function tellModel(data: ProjectData, u: UndoEntry, later: string[]): void {
  const unread = data.notes.lastIndexOf(u.note)
  if (unread >= 0) data.notes.splice(unread, 1)
  const note = backNote(u.title, later)
  data.notes = [...data.notes.filter((n) => n !== note), note]
}

/**
 * The task is run again right after its undo, and the model forgets the first try: it needs no note about that undo,
 * nor one that its work was brought back before. A note about more tasks than this one stays, and then the undo must be told too.
 */
export function dropNotesOf(notes: string[], title: string): void {
  const undo = notes.pop()
  const own = notes.indexOf(backNote(title, []))
  if (own >= 0) notes.splice(own, 1)
  if (undo && notes.some((n) => n.endsWith(TAKEN_BACK))) notes.push(undo)
}

/** Everything but the files, once those are back: marks, checks, reports and the model's note. Gives the titles of the later tasks. */
export function takeBackUndo(data: ProjectData, u: UndoEntry): string[] {
  const back = data.tasks.filter((t) => u.tasks.includes(t.id))
  for (const t of back) delete t.undone
  putBackChecks(data, u)
  for (const { task, report } of u.reviews) {
    const t = back.find((x) => x.id === task)
    if (t) t.review ??= report
  }
  for (const { item, after } of u.notices) {
    if (data.timeline.some((i) => i.id === item.id)) continue
    const at = data.timeline.findIndex((i) => i.id === after)
    // What it stood after was deleted since: then before the Undo notice, as that came later.
    const own = data.timeline.findIndex((i) => i.id === u.notice)
    data.timeline.splice(at >= 0 ? at + 1 : own >= 0 ? own : data.timeline.length, 0, item)
  }
  const later = laterTasks(back, u.tasks[0])
  tellModel(data, u, later)
  return later
}
