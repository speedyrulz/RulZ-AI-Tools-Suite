// Settings backup page: what may be ticked, what is sent, and every text the owner reads. Pure functions only (no window,
// no clock of its own, no locale unless passed in), so tests/settingsBackupUi.test.ts can run all of it.
import type {
  BackupAnswer,
  ConfirmRow,
  RestoreAppView,
  RestoreChoice,
  RestorePreview,
  RestoreResult,
  RestoreState,
  RestoredApp,
  SavedApp,
  UndoResult,
  UndoView
} from './settingsBackup'

export type StateTone = 'ok' | 'warn' | 'danger' | 'neutral'

// ---------- Small text helpers ----------

export function plural(n: number, one: string, many: string): string {
  return n === 1 ? one : many
}

/** A sentence that always ends with a full stop (the engine's messages sometimes do, sometimes do not). */
export function endSentence(text: string): string {
  const t = text.trim()
  if (!t) return ''
  return /[.!?]$/.test(t) ? t : `${t}.`
}

/** One line of text for a value or a name from a file: line breaks and runs of spaces become one space, and a long one is cut. */
export function shortText(text: string, max = 80): string {
  const t = text.replace(/\s+/g, ' ').trim()
  if (t.length <= max) return t
  return `${t.slice(0, Math.max(1, max - 1)).trimEnd()}…`
}

/** "A, B and C"; past `max` names "A, B and 3 more". Names are cut so one odd name cannot flood the line. */
export function nameList(names: readonly string[], max = 8): string {
  const list = names.map((n) => shortText(n, 60)).filter((n) => n)
  if (list.length === 0) return 'none'
  const shown = list.length > max ? list.slice(0, max - 1) : list
  const rest = list.length - shown.length
  if (rest > 0) return `${shown.join(', ')} and ${rest} more`
  if (shown.length === 1) return shown[0]
  return `${shown.slice(0, -1).join(', ')} and ${shown[shown.length - 1]}`
}

/** A date for the owner. An unreadable one says so instead of "Invalid Date". */
export function dateText(iso: string | null, locale?: string): string {
  if (!iso) return 'an unknown date'
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return 'an unknown date'
  return d.toLocaleString(locale, { dateStyle: 'medium', timeStyle: 'short' })
}

// ---------- The section ----------

export const SECTION_TITLE = 'Settings backup'
export const SECTION_HINT = 'Saves the settings of your installed apps in one file. Keys are never included.'
export const INCLUDED_TITLE = 'What is included'
export const INCLUDED_LINES: readonly string[] = [
  'Settings: only switches, numbers, names and folders that you can also change inside each app.',
  'A list of your installed apps with their versions, but not where they are installed. The apps that are missing on a PC can be installed from it.',
  'Never a key, token or password. Keys that are on this PC stay as they are.',
  'Never commands, models, outputs, chats or libraries.',
  'A restore never deletes anything. Settings you do not tick stay as they are, and the last restore can be undone.'
]

// ---------- Saving ----------

/** The answer of a save that did not work, or null when the owner only closed the file window. */
export function failedMessage(a: { ok: false; cancelled: boolean; message: string }): string | null {
  if (a.cancelled) return null
  return endSentence(a.message) || 'It did not work.'
}

export function savedCount(apps: readonly SavedApp[]): number {
  return apps.filter((a) => !a.problem && a.fields > 0).length
}

const installedApps = (n: number): string => `${n} installed ${plural(n, 'app', 'apps')}`

/** `installs`: how many installed apps were noted. With no settings saved, the noted list is still a result. */
export function savedHeadline(apps: readonly SavedApp[], installs = 0): string {
  const n = savedCount(apps)
  if (n === 0) {
    if (installs === 0) return 'No settings could be saved.'
    return `Noted your ${installs === 1 ? 'installed app' : installedApps(installs)}. No settings were saved.`
  }
  return `Saved the settings of ${n} ${plural(n, 'app', 'apps')}.`
}

/** The line about the list of installed apps; null when there is none, or when the headline has said it already. */
export function notedLine(apps: readonly SavedApp[], installs: number): string | null {
  return installs === 0 || savedCount(apps) === 0 ? null : `Also noted: ${installedApps(installs)}.`
}

/** One plain line for an app with a problem or with left-out values; null for one that went fine. */
export function savedAppLine(app: SavedApp): string | null {
  if (app.problem) return `${shortText(app.name, 60)}: nothing saved. ${endSentence(app.problem)}`
  if (app.leftOut.length > 0) {
    const n = app.leftOut.length
    return `${shortText(app.name, 60)}: saved, but left out ${nameList(app.leftOut)}. ${plural(n, 'It', 'They')} could not be saved safely.`
  }
  if (app.fields === 0) return `${shortText(app.name, 60)}: nothing to save yet. Start the app once, then back up again.`
  return null
}

export function savedLines(apps: readonly SavedApp[]): { appId: string; tone: StateTone; text: string }[] {
  const out: { appId: string; tone: StateTone; text: string }[] = []
  for (const a of apps) {
    const text = savedAppLine(a)
    if (text) out.push({ appId: a.appId, tone: a.problem ? 'danger' : 'warn', text })
  }
  return out
}

/** A save answer as the page shows it: the lines, the file, the count. */
export function savedView(a: Extract<BackupAnswer, { ok: true }>): { headline: string; noted: string | null; file: string; lines: ReturnType<typeof savedLines> } {
  return { headline: savedHeadline(a.apps, a.installs), noted: notedLine(a.apps, a.installs), file: a.file, lines: savedLines(a.apps) }
}

// ---------- The restore dialog ----------

export const CLOSED_TICK = 'I closed it'
export const NEWER_TICK = 'Restore anyway'
export const NEWER_WARN = 'The backup comes from a newer version of this app. Its settings may not fit the version that is installed.'
export const STALE_PREVIEW = 'This question has run out. Choose Restore again to open the file once more.'
export const SKIPPED_NOTE = 'The backup holds these, but they are not used for this app.'

export const STATE_ORDER: Record<RestoreState, number> = {
  ready: 0,
  cantTell: 1,
  running: 2,
  blocked: 3,
  same: 4,
  notInstalled: 5,
  unknownApp: 6
}

/** The state as an icon tone and a word: colour alone never says it. */
export function stateInfo(state: RestoreState): { tone: StateTone; word: string } {
  switch (state) {
    case 'ready':
      return { tone: 'ok', word: 'Ready' }
    case 'running':
      return { tone: 'warn', word: 'Running now' }
    case 'cantTell':
      return { tone: 'warn', word: "Can't tell if it runs" }
    case 'blocked':
      return { tone: 'danger', word: "Can't restore" }
    case 'same':
      return { tone: 'neutral', word: 'Already set' }
    case 'notInstalled':
      return { tone: 'neutral', word: 'Not installed' }
    case 'unknownApp':
      return { tone: 'neutral', word: 'Not known here' }
  }
}

export const NEVER_STARTED = 'It has not made its settings yet. Start it, close it, then choose Check again.'

/** What to do about a state that stops a restore (nothing for a ready one). */
export function stateHelp(view: Pick<RestoreAppView, 'state' | 'reason'> & { neverStarted?: boolean }): string | null {
  if (view.state === 'blocked' && view.neverStarted) return NEVER_STARTED
  const reason = view.reason ? endSentence(view.reason) : ''
  switch (view.state) {
    case 'running':
      return `${reason ? `${reason} ` : ''}Close the app, then choose Check again.`.trim()
    case 'cantTell':
      return `${reason ? `${reason} ` : "The launcher can't tell whether this app is running. "}Close it yourself, then tick the box below.`.trim()
    case 'blocked':
      return reason || 'Nothing can be restored for this app.'
    default:
      return reason || null
  }
}

export function changesText(view: Pick<RestoreAppView, 'changes' | 'rows'>): string {
  const n = view.changes
  if (n === 0) return view.rows.length > 0 ? 'No settings change without a question' : 'No settings change'
  return `${n} ${plural(n, 'setting changes', 'settings change')}`
}

export function rowsHeading(n: number): string {
  return `${n} ${plural(n, 'setting needs', 'settings need')} your tick`
}

export function skippedHeading(n: number): string {
  return `${n} ${plural(n, 'thing', 'things')} not used`
}

/** The versions line, only when it matters (the backup is newer, or the versions can't be compared). */
export function versionLine(view: Pick<RestoreAppView, 'newer' | 'versionUnknown' | 'backupVersion' | 'installedVersion'>): string | null {
  if (view.newer) {
    const b = view.backupVersion ? ` (${shortText(view.backupVersion, 20)})` : ''
    const i = view.installedVersion ? ` (${shortText(view.installedVersion, 20)})` : ''
    return `The backup is from a newer version${b} than the installed one${i}.`
  }
  if (view.versionUnknown) return "The versions can't be compared, so the settings may not fit."
  return null
}

/** A confirm row's value for the screen: one line, and "(empty)" for nothing. */
export function valueText(value: string): string {
  const t = shortText(value, 90)
  return t ? t : '(empty)'
}

/** Whether the one line of valueText leaves something out: the owner must be able to read all of what they accept. */
export function isCut(value: string): boolean {
  return value.trim() !== '' && value.trim() !== valueText(value)
}

export function rowAria(row: Pick<ConfirmRow, 'label' | 'current' | 'next'>): string {
  return `${shortText(row.label, 60)}: now ${valueText(row.current)}, would become ${valueText(row.next)}`
}

export function appAria(view: Pick<RestoreAppView, 'name' | 'state'>): string {
  return `Restore ${shortText(view.name, 60)}, ${stateInfo(view.state).word}`
}

export function previewDescription(p: Pick<RestorePreview, 'fileName' | 'createdAt'>): string {
  const name = shortText(p.fileName, 80)
  return p.createdAt ? `${name}, saved ${dateText(p.createdAt)}` : name
}

/** What the restore dialog says about a backup that only has the list of apps; null for any other. */
export function listOnlyText(p: Pick<RestorePreview, 'apps' | 'installs'>): string | null {
  const n = p.installs.length
  if (p.apps.length > 0 || n === 0) return null
  return `This backup holds no settings, only a list of ${installedApps(n)}. There is nothing to restore.`
}

/** The quiet states go together at the end, one line each. */
export interface Groups {
  main: RestoreAppView[]
  quiet: { kind: 'same' | 'notInstalled' | 'unknownApp'; names: string[] }[]
}

export function groupApps(preview: Pick<RestorePreview, 'apps'>): Groups {
  const quiet = { same: [] as string[], notInstalled: [] as string[], unknownApp: [] as string[] }
  const main: RestoreAppView[] = []
  for (const a of preview.apps) {
    if (a.state === 'same' || a.state === 'notInstalled' || a.state === 'unknownApp') quiet[a.state].push(a.name)
    else main.push(a)
  }
  // Array.sort is stable: apps keep the file's order inside one state.
  main.sort((a, b) => STATE_ORDER[a.state] - STATE_ORDER[b.state])
  const kinds = ['same', 'notInstalled', 'unknownApp'] as const
  return { main, quiet: kinds.filter((k) => quiet[k].length > 0).map((k) => ({ kind: k, names: quiet[k] })) }
}

export function quietLine(kind: 'same' | 'notInstalled' | 'unknownApp', names: readonly string[]): string {
  const list = nameList(names)
  if (kind === 'same') return `Already set like this, nothing to do: ${list}.`
  if (kind === 'notInstalled') return `Not installed, so skipped: ${list}.`
  return `Not known to this launcher, so skipped: ${list}.`
}

// ---------- What is ticked ----------

/** The owner's choices for one app. `on` is the app's own checkbox; `rows` are the ticked confirm rows. */
export interface AppPick {
  on: boolean
  rows: string[]
  closed: boolean
  newerOk: boolean
}
export type Picks = Record<string, AppPick>

/** Only a ready app, or one the launcher can't tell about, can be restored at all. */
export function pickable(view: Pick<RestoreAppView, 'state'>): boolean {
  return view.state === 'ready' || view.state === 'cantTell'
}

/**
 * May the app's checkbox be ticked now? A ready app: yes. An app that may be running: only after the owner's own
 * "I closed it". A backup from a newer version: only after "Restore anyway".
 */
export function canTick(view: Pick<RestoreAppView, 'state' | 'newer'>, pick: Pick<AppPick, 'closed' | 'newerOk'>): boolean {
  if (!pickable(view)) return false
  if (view.state === 'cantTell' && !pick.closed) return false
  if (view.newer && !pick.newerOk) return false
  return true
}

/** Ticked and allowed to be: what is really restored. */
export function included(view: Pick<RestoreAppView, 'state' | 'newer'>, pick: AppPick | undefined): boolean {
  return !!pick && pick.on && canTick(view, pick)
}

/** Ready apps start ticked (a newer one waits for its own yes); confirm rows never do. */
export function defaultPick(view: Pick<RestoreAppView, 'state' | 'newer'>): AppPick {
  return { on: view.state === 'ready' && !view.newer, rows: [], closed: false, newerOk: false }
}

export function initialPicks(preview: Pick<RestorePreview, 'apps'>): Picks {
  const out: Picks = {}
  for (const a of preview.apps) out[a.appId] = defaultPick(a)
  return out
}

export function setOn(view: Pick<RestoreAppView, 'state' | 'newer'>, pick: AppPick, on: boolean): AppPick {
  return { ...pick, on: on && canTick(view, pick) }
}

/** "I closed it" ticks the app too, and taking the tick back takes the app's tick back. */
export function setClosed(view: Pick<RestoreAppView, 'state' | 'newer'>, pick: AppPick, closed: boolean): AppPick {
  const next = { ...pick, closed }
  return { ...next, on: closed && canTick(view, next) }
}

export function setNewerOk(view: Pick<RestoreAppView, 'state' | 'newer'>, pick: AppPick, newerOk: boolean): AppPick {
  const next = { ...pick, newerOk }
  return { ...next, on: newerOk && canTick(view, next) }
}

export function toggleRow(pick: AppPick, rowId: string, on: boolean): AppPick {
  const rest = pick.rows.filter((r) => r !== rowId)
  return { ...pick, rows: on ? [...rest, rowId] : rest }
}

/** What is sent: one choice per app that is really included, with only the rows that exist and are ticked. */
export function buildChoices(preview: Pick<RestorePreview, 'apps'>, picks: Picks): RestoreChoice[] {
  const out: RestoreChoice[] = []
  for (const a of preview.apps) {
    const pick = picks[a.appId]
    if (!included(a, pick)) continue
    const rows = a.rows.map((r) => r.id).filter((id) => pick.rows.includes(id))
    // Only rows to tick and none ticked: there is nothing to do for this app.
    if (a.changes === 0 && rows.length === 0) continue
    out.push({
      appId: a.appId,
      rows,
      newerOk: a.newer && pick.newerOk,
      closedByOwner: a.state === 'cantTell' && pick.closed
    })
  }
  return out
}

export function restoreButtonText(n: number): string {
  return n > 0 ? `Restore ${n} ${plural(n, 'app', 'apps')}` : 'Restore'
}

/**
 * The ticks after "Check again". The owner's own choices stay: rows that still say the same, "I closed it" and "Restore anyway"
 * while they still apply, and the app's tick when it was ready before and still is. An app that has just become ready
 * (it was running and is closed now) starts ticked like any other. "I closed it" is only kept in the same list (same confirm
 * id): a new one may come hours later, after a batch of installs, and the app may be running again.
 */
export function keepPicks(
  before: Pick<RestorePreview, 'apps'> & { confirmId?: string },
  picks: Picks,
  after: Pick<RestorePreview, 'apps'> & { confirmId?: string }
): Picks {
  const old = new Map(before.apps.map((a) => [a.appId, a]))
  const out: Picks = {}
  for (const view of after.apps) {
    const prev = picks[view.appId]
    const prevView = old.get(view.appId)
    if (!prev || !prevView) {
      out[view.appId] = defaultPick(view)
      continue
    }
    // A tick was given for the two values that were shown: a row that says something else now needs a new one.
    const was = new Map(prevView.rows.map((r) => [r.id, r]))
    const ids = new Set(view.rows.filter((r) => was.get(r.id)?.mark === r.mark && was.get(r.id)?.current === r.current && was.get(r.id)?.next === r.next).map((r) => r.id))
    const kept = {
      rows: prev.rows.filter((id) => ids.has(id)),
      closed: view.state === 'cantTell' && before.confirmId === after.confirmId && prev.closed,
      newerOk: view.newer && prev.newerOk
    }
    let on = false
    if (pickable(view)) on = pickable(prevView) ? prev.on : true
    out[view.appId] = { ...kept, on: on && canTick(view, kept) }
  }
  return out
}

// ---------- The result of a restore ----------

export function restoreHeadline(r: RestoreResult): string {
  if (r.error) return endSentence(r.error)
  const total = r.apps.length
  if (total === 0) return 'Nothing was restored.'
  const done = r.apps.filter((a) => a.ok).length
  return `Restored ${done} of ${total} ${plural(total, 'app', 'apps')}.`
}

export function restoredLine(app: RestoredApp): { tone: StateTone; word: string; text: string } {
  const name = shortText(app.name, 60)
  const note = app.message ? ` ${endSentence(app.message)}` : ''
  const n = app.changed
  if (!app.ok) {
    // An app with several files can stop half-way: what was restored before that is said, and can be undone.
    if (n > 0) return { tone: 'danger', word: 'Only partly restored', text: `${name}: ${n} ${plural(n, 'setting', 'settings')} restored, then it stopped.${note}` }
    return { tone: 'danger', word: 'Not restored', text: `${name}: nothing was changed.${note || ' No reason was given.'}` }
  }
  const text = `${name}: ${n} ${plural(n, 'setting', 'settings')} restored.${note}`
  return app.message ? { tone: 'warn', word: 'Done, with a note', text } : { tone: 'ok', word: 'Done', text }
}

export const UNDO_AVAILABLE = 'You can undo this restore from the Settings backup section.'

// ---------- Undo ----------

export const UNDO_NOTE = 'Settings you changed since the restore are kept.'

export function undoLine(view: Pick<UndoView, 'restoredAt' | 'apps'>): string {
  return `Restored ${dateText(view.restoredAt)}: ${nameList(view.apps.map((a) => a.name))}.`
}

export function undoDescription(view: Pick<UndoView, 'restoredAt'>): string {
  return `The restore of ${dateText(view.restoredAt)} is put back. ${UNDO_NOTE}`
}

/** An app of the undo list may be undone when it is closed, or the owner says so for one the launcher can't tell about. */
export function undoCanTick(app: Pick<UndoView['apps'][number], 'state'>, closed: boolean): boolean {
  return app.state === 'ready' || (app.state === 'cantTell' && closed)
}

export function undoCount(view: Pick<UndoView, 'apps'>, closed: Readonly<Record<string, boolean>>): number {
  return view.apps.filter((a) => undoCanTick(a, !!closed[a.appId])).length
}

/** The apps whose "I closed it" is sent with the undo (only ones that need it, only ticked ones). */
export function undoClosedIds(view: Pick<UndoView, 'apps'>, closed: Readonly<Record<string, boolean>>): string[] {
  return view.apps.filter((a) => a.state === 'cantTell' && closed[a.appId]).map((a) => a.appId)
}

/** After the undo list is read again: "I closed it" stays only for an app that still needs it. */
export function keepUndoClosed(after: Pick<UndoView, 'apps'>, closed: Readonly<Record<string, boolean>>): Record<string, boolean> {
  const out: Record<string, boolean> = {}
  for (const a of after.apps) if (a.state === 'cantTell' && closed[a.appId]) out[a.appId] = true
  return out
}

export function undoHeadline(r: UndoResult): string {
  if (r.error) return endSentence(r.error)
  const total = r.apps.length
  if (total === 0) return 'Nothing was undone.'
  const done = r.apps.filter((a) => a.ok).length
  return `Undone for ${done} of ${total} ${plural(total, 'app', 'apps')}.`
}

export function undoneLine(app: UndoResult['apps'][number]): { tone: StateTone; word: string; text: string } {
  const name = shortText(app.name, 60)
  const note = app.message ? ` ${endSentence(app.message)}` : ''
  const kept = app.kept.length > 0 ? ` Kept as you have them now: ${nameList(app.kept)}.` : ''
  const n = app.changed
  if (!app.ok) {
    if (n > 0) return { tone: 'danger', word: 'Only partly undone', text: `${name}: ${n} ${plural(n, 'setting', 'settings')} put back, then it stopped.${note}${kept}` }
    return { tone: 'danger', word: 'Not undone', text: `${name}: nothing was changed.${note || ' No reason was given.'}${kept}` }
  }
  const text = `${name}: ${n} ${plural(n, 'setting', 'settings')} put back.${note}${kept}`
  return app.message || app.kept.length > 0 ? { tone: 'warn', word: 'Done, with a note', text } : { tone: 'ok', word: 'Done', text }
}
