import type { ProcInfo } from './running'
import { sameProcess, stopKind } from './running'
import type { CatalogApp } from './types'
import { fleetWarning, reopenOutcome, sentence, type ReopenEnd, type ReopenInfo, type ReopenOutcome } from './updateReopen'

// The pure parts of "Update all" while an app with an update is open: what is asked, how long and for what the owner's
// answer is good, the order, and the one summary at the end. The main process looks at the PC and runs the queue
// (main/updateAll.ts). With nothing open there is no question, and the window works through the apps as it always did.

// ---------- The question ----------

export interface UpdateAllPlan {
  id: string
  /** Something is open (or it can't be told): the dialog is shown. False: the plain Update all is the way. */
  dialog: boolean
  /** Not running: updated as usual. */
  now: { id: string; name: string; size: number | null }[]
  /** Open browser apps that can be closed, updated and opened again; `ticked` is how the dialog starts. */
  reopen: { id: string; name: string; size: number | null; ticked: boolean; warning: string | null; port: ReopenInfo['port'] }[]
  /** `window`: it is left alone only because it has its own window. */
  alone: { id: string; name: string; reason: string; window: boolean }[]
  /** What the drives are short of, once per drive. */
  space: string[]
}

/** What was found of one app that has an update. `refusal` and `port` are for an open browser app. */
export interface LookedAt {
  app: CatalogApp
  size: number | null
  /** Null: it can't be told. */
  runs: boolean | null
  refusal: string | null
  port: ReopenInfo['port']
}

/** An app with its own window can't tell the launcher about unsaved work, and one answer for many apps can't either. */
export function windowReason(name: string): string {
  return `${name} has its own window, so the launcher can't tell whether something in it is unsaved. Use Update on the app itself.`
}

export function planGroups(id: string, looked: readonly LookedAt[], space: string[]): UpdateAllPlan {
  const plan: UpdateAllPlan = { id, dialog: false, now: [], reopen: [], alone: [], space }
  for (const { app, size, runs, refusal, port } of looked) {
    const { id: appId, name } = app
    const alone = (reason: string, window = false): void => void plan.alone.push({ id: appId, name, reason, window })
    if (runs === false) plan.now.push({ id: appId, name, size })
    else if (runs === null) alone(`The launcher can't tell whether ${name} is running. Try again in a moment.`)
    else if (stopKind(app) === 'window') alone(windowReason(name), true)
    else if (refusal !== null) alone(refusal)
    else {
      // A Fleet can't be seen from here: closing the app that watches it has to be chosen, not left standing.
      const warning = fleetWarning(app)
      plan.reopen.push({ id: appId, name, size, ticked: warning === null, warning, port })
    }
  }
  plan.dialog = plan.reopen.length + plan.alone.length > 0
  return plan
}

/** The apps whose boxes are ticked when the dialog opens. */
export function firstTicks(plan: UpdateAllPlan): string[] {
  return plan.reopen.filter((a) => a.ticked).map((a) => a.id)
}

export interface QueuedApp {
  id: string
  name: string
  /** Ticked: closed if it is open, and opened again if this closed it. */
  reopen: boolean
}

/**
 * The Fleet apps come first (the longer they wait, the more may have started in them since the owner answered), then the
 * other ticked ones, then what is not open.
 */
export function queueOrder(plan: UpdateAllPlan, ticked: readonly string[]): QueuedApp[] {
  const chosen = plan.reopen.filter((a) => ticked.includes(a.id))
  const as = (reopen: boolean) => (a: { id: string; name: string }): QueuedApp => ({ id: a.id, name: a.name, reopen })
  return [...chosen.filter((a) => a.warning), ...chosen.filter((a) => !a.warning)].map(as(true)).concat(plan.now.map(as(false)))
}

// ---------- The owner's answer ----------

/**
 * How long the one answer is good. An exception to the two minutes of a Stop (CONFIRM_TTL_MS), decided with the owner:
 * the updates before an app take their time. In return it never closes anything by itself. At the app's turn the main
 * process looks afresh, and everything the dialog showed must still be so (grantHolds).
 */
export const ANSWER_TTL_MS = 60 * 60_000

/** One moment on both clocks: the one that only runs forward may stand still while the PC sleeps, the other may be set back. */
export interface Moment {
  mono: number
  wall: number
}

/** What the answer for one app was about. */
export interface GrantFacts {
  dir: string
  launchPath: string
  version: string | null
  /** The port of its tray, and the change of port the dialog showed. */
  port: number | null
  portChange: ReopenInfo['port']
  /** The programs that are its tray: an app that was started again since is another one, also on the same port. */
  tray: ProcInfo[]
}

export interface Grant {
  at: Moment
  facts: GrantFacts
}

/** Too old, or a clock ran backwards, so that it can't be told. */
export function answerOld(at: Moment, now: Moment): boolean {
  const old = (from: number, to: number): boolean => !(to >= from && to - from <= ANSWER_TTL_MS)
  return old(at.mono, now.mono) || old(at.wall, now.wall)
}

/** Whether the answer still covers the app as it is now. A newer target release is no change; busy and the like are judged afresh. */
export function grantHolds(grant: Grant, now: GrantFacts, at: Moment): 'ok' | 'old' | 'changed' {
  if (answerOld(grant.at, at)) return 'old'
  const was = grant.facts
  const same =
    was.dir === now.dir &&
    was.launchPath === now.launchPath &&
    was.version === now.version &&
    was.port !== null &&
    was.port === now.port &&
    was.portChange?.now === now.portChange?.now &&
    was.portChange?.next === now.portChange?.next &&
    was.tray.length > 0 &&
    was.tray.length === now.tray.length &&
    was.tray.every((p) => now.tray.some((q) => sameProcess(p, q)))
  return same ? 'ok' : 'changed'
}

/** Why the answer was no good for closing the app. */
export function answerText(name: string, why: 'old' | 'changed'): string {
  return why === 'old'
    ? `More than 60 minutes passed since you were asked, so ${name} was not closed.`
    : `${name} was started again or changed since you were asked, so it was not closed.`
}

export const ASK_ALL_AGAIN = 'Too much time has passed or something changed since you were asked. Click Update all again.'
export const ALL_RUNNING = 'Update all is already running.'

// ---------- The end ----------

export type UpdateAllResult = { id: string; name: string } & (
  | { how: 'updated' | 'cancelled' }
  /** Also an app that was never started on, with the reason. */
  | { how: 'failed'; reason: string }
  /** Ticked: the whole end of its job. */
  | { how: 'reopen'; app: CatalogApp; end: ReopenEnd }
  /** The queue was cancelled before its turn. */
  | { how: 'not-reached' }
  | { how: 'unticked' }
  | { how: 'alone'; reason: string; window: boolean }
)

/** The one message at the end of Update all. */
export interface UpdateAllSummary {
  id: string
  level: ReopenOutcome['level']
  title: string
  /** Every app that was not updated or not opened again, and why; the ones that were left closed first. */
  lines: string[]
  /** The same for a Windows notification, which may be cut at its end. */
  notice: string
}

/** What the window needs of an Update all that the main process runs; `seq` rises with every change. */
export interface UpdateAllState {
  seq: number
  running: boolean
  /** The ones the user has not closed yet. */
  summaries: UpdateAllSummary[]
}

/** The job closed the app, and it is not known to run again. */
export function leftClosed(end: ReopenEnd): boolean {
  return end.app === 'closed' || end.app === 'unknown' || end.app === 'not-opened'
}

/** The app was asked to close and had not, or had not come up yet: what it does later is looked at once more before the summary. */
export function undecided(end: ReopenEnd): boolean {
  return (end.app === 'open' && end.asked) || end.app === 'starting'
}

/** The end after that look. Only a definite "nothing runs" changes it. */
export function endLater(end: ReopenEnd, runs: boolean | null | undefined): ReopenEnd {
  if (runs !== false || !undecided(end)) return end
  if (end.app === 'starting') return { ...end, app: 'not-opened', openError: 'it was started, but nothing of it runs any more' }
  return { ...end, app: 'closed', reason: 'it closed only after the launcher had stopped waiting for it' }
}

function nameList(names: string[]): string {
  return names.length > 1 ? `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}` : names[0]
}

export function updateAllSummary(id: string, results: readonly UpdateAllResult[]): UpdateAllSummary {
  const closed: string[] = []
  const warnings: string[] = []
  const infos: string[] = []
  for (const r of results) {
    if (r.how === 'failed') warnings.push(`${r.name} was not updated: ${sentence(r.reason)}`)
    else if (r.how === 'cancelled') infos.push(`The update of ${r.name} was cancelled.`)
    else if (r.how === 'reopen') {
      const { level, text } = reopenOutcome(r.app, r.end)
      if (leftClosed(r.end)) closed.push(text)
      else if (level === 'warning') warnings.push(text)
      else if (level === 'info') infos.push(text)
    }
  }
  const named = (which: (r: UpdateAllResult) => boolean): string[] => results.filter(which).map((r) => r.name)
  const line = (names: string[], text: (list: string) => string): string[] => (names.length ? [text(nameList(names))] : [])
  const notReached = line(named((r) => r.how === 'not-reached'), (l) => `Not updated, because Update all was cancelled: ${l}.`)
  // The dialog said these before: they are repeated, but are no reason for a warning.
  const known = [
    ...line(named((r) => r.how === 'unticked'), (l) => `Not ticked, so left alone: ${l}.`),
    ...line(named((r) => r.how === 'alone' && r.window), (l) => `Left alone because of their own window: ${l}. Use Update on the app itself.`),
    ...results.flatMap((r) => (r.how === 'alone' && !r.window ? [`${r.name} was left alone: ${sentence(r.reason)}`] : []))
  ]
  const updated = results.filter((r) => r.how === 'updated' || (r.how === 'reopen' && r.end.update === 'done')).length
  const tried = results.filter((r) => r.how !== 'unticked' && r.how !== 'alone').length
  const apps = (n: number): string => `${n} ${n === 1 ? 'app' : 'apps'}`
  const lines = [...closed, ...warnings, ...infos, ...notReached, ...known]
  return {
    id,
    level: closed.length || warnings.length ? 'warning' : infos.length || notReached.length || !tried ? 'info' : 'success',
    title: !tried ? 'Nothing was left to update' : updated === tried ? `Updated ${apps(updated)}` : `Updated ${updated} of ${apps(tried)}`,
    lines,
    notice: lines.join(' ') || (tried ? 'Every app was updated.' : 'The apps have their newest versions already.')
  }
}
