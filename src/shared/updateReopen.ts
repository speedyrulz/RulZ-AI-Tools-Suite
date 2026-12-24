import { descendantsOf, startedBy, stopKind, type ProcInfo, type ProcLink, type StopKind } from './running'
import type { CatalogApp, StopInfo, StopResult } from './types'

// The pure parts of "Update X and open it again": who may be closed for an update and who may not, and every text of the
// question and of the end. The main process looks at the PC, closes, updates and starts (apps.ts). When in doubt nothing
// is closed: each thing that can't be told is a reason to leave the app alone.

/** The apps that watch a Fleet of rented machines: while they are closed, nothing does. */
const FLEET_APPS = new Set(['rulz-trainer', 'music-trainer'])

/** How long the app's folder may take to be free after a close, and before the app is started again. */
export const FREE_WAIT_MS = 15_000
/** How long the app is looked for after its start before it counts as still starting. */
export const OPEN_WAIT_MS = 20_000
/** How often it is looked at meanwhile. */
export const REOPEN_POLL_MS = 1000

/** What a look at the PC found, right before the question and once more right before the close. */
export interface CloseFacts {
  kind: StopKind
  /** Something of the app runs; null: it can't be told. */
  runs: boolean | null
  /** Programs in the app's folder that would go on running once the app has closed (their names). */
  left: string[]
  /**
   * Browser apps: its one tray, which can be asked to quit (`ready`) or is too old for that (`old`), `none`, `many` (more
   * than one port answered), `foreign` (the tray that answers belongs to a copy in another folder), or not known (`unknown`).
   */
  tray: 'ready' | 'old' | 'none' | 'many' | 'foreign' | 'unknown'
  /** Browser apps: the job that runs in it, and whether it could not say. */
  busy: string | null
  statusUnknown: boolean
  /** Window apps: how many copies were started (programs of the stop that no other one of them started). */
  copies: number
  /** Window apps: one of them has a window to ask to close. */
  canClose: boolean
  /**
   * Apps with a setup program: a program with the same file name runs from another place (the setup would end it too);
   * null when that can't be told.
   */
  sameName: boolean | null
}

/** How it is done by hand, at the end of each reason. */
export function byHand(name: string): string {
  return `Close ${name} yourself, then click Update.`
}

/** Why the launcher does not close this app for an update, or null when it may. Apps that don't run are not asked about. */
export function whyNotClose(name: string, f: CloseFacts): string | null {
  const hand = byHand(name)
  if (f.runs !== true) return `The launcher can't tell what runs from ${name}'s folder. ${hand}`
  if (f.kind === 'browser') {
    if (f.tray === 'unknown') return `Couldn't check whether ${name} runs under its tray icon. Try again in a moment.`
    if (f.tray === 'old') return `The tray icon of this version of ${name} can't be asked to quit. ${hand}`
    if (f.tray === 'none') return `${name} isn't running under its tray icon, so the launcher can't close it. ${hand}`
    if (f.tray === 'many') return `${name} runs more than once. ${hand}`
    if (f.tray === 'foreign') return `The tray icon that answers belongs to a copy of ${name} in another folder. ${hand}`
    // For a browser app only: an app with a window has no way to say it, so its question asks for the tick.
    if (f.busy) return `A job is running in ${name}: ${f.busy}. Update it when the job is done.`
    if (f.statusUnknown) return `${name} didn't say whether a job is running in it. ${hand}`
  } else {
    if (f.copies === 0 || !f.canClose) return `${name} has no window that the launcher can ask to close. ${hand}`
    if (f.copies > 1) return `${name} is open more than once. ${hand}`
  }
  if (f.left.length) return `Another program runs from ${name}'s folder and would go on running: ${f.left.join(', ')}. Close it first, then click Update.`
  if (f.sameName === null) return `Couldn't check whether another copy of ${name} is open. Try again in a moment.`
  if (f.sameName) return `Another copy of ${name} is open, and the setup program would end it. Close it first, then click Update.`
  return null
}

/** The port a program of a browser app is the tray of: its command line runs rulz_tray.py, and --port comes before the server's own command. */
export function trayPortOf(cmd: string): number | null {
  if (!/rulz_tray\.py/i.test(cmd)) return null
  const m = /(?:^|[\s"])--port(?:=|\s+)"?(\d{1,5})(?!\d)/i.exec(cmd.split(/\s--\s/)[0])
  return m ? Number(m[1]) : null
}

/**
 * The programs of the folder (`inside`) that are not part of the tray on `port`, which would go on running after it quit;
 * null when that tray does not run from this folder. `rows` are all processes of the PC: a Python environment starts the
 * PC's own Python, which lies outside the folder, so the folder's programs alone have gaps in their tree.
 */
export function outsideTray(inside: ProcInfo[], port: number, rows: ProcLink[]): ProcInfo[] | null {
  const trays = inside.filter((p) => trayPortOf(p.cmd) === port)
  if (!trays.length) return null
  const mine = new Set([...trays, ...descendantsOf<ProcLink>(trays, rows)].map((p) => p.pid))
  return inside.filter((p) => !mine.has(p.pid) && rows.some((r) => r.pid === p.pid))
}

/** How many of these programs none of the others started. */
export function countRoots(programs: ProcInfo[]): number {
  return programs.filter((p) => !programs.some((o) => o !== p && startedBy(p, o))).length
}

/** A program of a first start that installs parts: not the app yet. */
export function isSetupCommand(cmd: string): boolean {
  return /\s-m\s+"?(pip|venv|ensurepip)\b/i.test(cmd)
}

// ---------- The question ----------

/** The answer to 'apps:reopenInfo': what the dialog shows. */
export interface ReopenInfo {
  /** Why it can't be done from here, and what to do instead; null when it can. */
  refusal: string | null
  /** The app does not run any more: the plain update is the way. */
  notRunning: boolean
  /** The question itself, with the id to pass back; null when it is not asked. */
  stop: StopInfo | null
  /** The user has to tick "I saved my work". */
  tick: boolean
  /** Bytes, when known. */
  downloadSize: number | null
  /** The port the app runs on now and the one it will be started with, when they differ. */
  port: { now: number; next: number } | null
  /** What the drives are short of. */
  space: string[]
}

/** An app with its own window can't say whether something is unsaved: the user has to. */
export function needsTick(app: CatalogApp): boolean {
  return stopKind(app) === 'window'
}

/** What closing one of the Fleet apps means; null for the others. */
export function fleetWarning(app: CatalogApp): string | null {
  if (!FLEET_APPS.has(app.id)) return null
  return (
    `The launcher can't see Fleet runs. While ${app.name} is closed, its queue, downloads and watches pause, ` +
    'and rented machines keep billing.'
  )
}

export function portNote(port: NonNullable<ReopenInfo['port']>): string {
  return `It runs on port ${port.now} now. It is started with its saved settings, on port ${port.next}.`
}

/** The question's lines: what happens, what to know, and what to be careful about. `size`: the download, as text. */
export function reopenQuestion(app: CatalogApp, info: Pick<ReopenInfo, 'port' | 'space'>, size: string | null): { lead: string; notes: string[]; warnings: string[] } {
  const { name } = app
  const window = stopKind(app) === 'window'
  const lead = window
    ? `${name} is asked to close, as if you closed its window. Then it is updated and started again. It may ask you first.`
    : `${name} is asked to quit through its tray icon. Then it is updated and started again.`
  const notes = [`It stays closed while the update is downloaded${size ? ` (${size})` : ''} and installed.`]
  if (info.port) notes.push(portNote(info.port))
  const fleet = fleetWarning(app)
  return {
    lead,
    notes,
    warnings: [...(window ? ['Anything it is doing now (an export, a scan, a task) is stopped.'] : []), ...(fleet ? [fleet] : []), ...info.space]
  }
}

export const SAVED_TICK = 'I saved my work'
export const TICK_FIRST = `Tick "${SAVED_TICK}" first.`

/** The question is older than two minutes, was used, or is not true any more. */
export function askAgainText(name: string): string {
  return `Too much time has passed or something changed since you were asked, so ${name} was not closed. Click Update again.`
}

/** Why the app counts as not closed, from what the stop said (null: it failed before it could say). */
export function notClosedText(app: CatalogApp, result: StopResult | null): string {
  const { name } = app
  if (result?.oldTray) return `The tray icon of this version of ${name} can't be asked to quit. ${byHand(name)}`
  if (result?.restarted) return `${name} was started again while it was closing.`
  const where =
    stopKind(app) === 'browser'
      ? 'It may be asking you something, or still be stopping.'
      : 'It may be asking you something. If its window is gone, it may still run in its tray: quit it there, then click Update.'
  return `${name} didn't close. ${where} It may still close later by itself.`
}

// ---------- The end ----------

/** What the update has done to the app's files: nothing yet (or all undone), something, or everything. */
export type FilesState = 'untouched' | 'changing' | 'complete'

/** How the job ended, for its one message. */
export interface ReopenEnd {
  update: 'done' | 'failed' | 'cancelled'
  /** Why the update failed, as a sentence. */
  reason: string | null
  files: FilesState
  /** The app's setup has to be finished (Finish setup). */
  needsSetup: boolean
  /** The app was asked to close. */
  asked: boolean
  /**
   * The app now. `open`: it never closed; `closed`: it was left closed; `unknown`: it can't be told whether it closed;
   * `again`: it was started by someone else meanwhile; `away`: it did not run when its turn came (only in Update all), so
   * it is not started; the others: what became of the launcher's own start.
   */
  app: 'open' | 'closed' | 'unknown' | 'again' | 'away' | 'opened' | 'starting' | 'not-opened'
  /** Why it could not be opened, as a sentence. */
  openError: string | null
}

/** The one message about the end, for the window and the Windows notification. */
export interface ReopenOutcome {
  appId: string
  level: 'success' | 'info' | 'warning'
  text: string
}

export function sentence(text: string): string {
  const t = text.trim()
  return /[.!?]$/.test(t) ? t : `${t}.`
}

/** Said whenever one of the Fleet apps was left closed. */
function unwatched(app: CatalogApp): string {
  return FLEET_APPS.has(app.id) ? ' Nothing is watching your Fleet until you open it.' : ''
}

export function reopenOutcome(app: CatalogApp, e: ReopenEnd): ReopenOutcome {
  const { name } = app
  const say = (level: ReopenOutcome['level'], text: string): ReopenOutcome => ({ appId: app.id, level, text })
  const openError = sentence(e.openError ?? 'it did not start')
  if (e.update === 'done') {
    if (e.app === 'opened') return say('success', `${name} was updated and opened again.`)
    if (e.app === 'starting') return say('info', `${name} was updated and is still starting.`)
    if (e.app === 'again') return say('info', `${name} was updated. It was already started again.`)
    if (e.app === 'away') return say('info', `${name} was updated. It was not running any more, so it was not opened.`)
    if (e.app === 'not-opened') return say('warning', `${name} was updated, but could not be opened: ${openError}${unwatched(app)}`)
    return say('warning', `${name} was updated, but was not opened again.${unwatched(app)}`)
  }
  const cancelled = e.update === 'cancelled'
  const reason = sentence(e.reason ?? 'it failed')
  if (e.app === 'closed' && e.files === 'changing') {
    const next = e.needsSetup ? 'Click Finish setup on its page, then open it.' : 'Click Update again, then open it.'
    const why = cancelled ? 'was cancelled' : 'stopped'
    return say('warning', `The update of ${name} ${why} while its files were being changed, so it was not opened again.${cancelled ? '' : ` ${reason}`} ${next}${unwatched(app)}`)
  }
  if (e.app === 'away' && e.files === 'changing') {
    const next = e.needsSetup ? 'Click Finish setup on its page before you open it.' : 'Click Update again before you open it.'
    return say('warning', `The update of ${name} ${cancelled ? 'was cancelled' : 'stopped'} while its files were being changed.${cancelled ? '' : ` ${reason}`} ${next}`)
  }
  const start =
    e.files === 'complete'
      ? `The new files of ${name} are in place, but its update did not finish: ${reason}`
      : cancelled
        ? `The update of ${name} was cancelled.`
        : `${name} was not updated: ${reason}`
  switch (e.app) {
    case 'open':
      if (!cancelled) return say('warning', start)
      return say('info', e.asked ? `${start} It was already asked to close, and may still close later by itself.` : `${start} It was not closed.`)
    case 'again':
      return say('warning', `${start} It is running.`)
    case 'away':
      return say(cancelled ? 'info' : 'warning', start)
    case 'opened':
      return say(cancelled ? 'info' : 'warning', `${start} It was opened again.`)
    case 'starting':
      return say(cancelled ? 'info' : 'warning', `${start} It is starting again.`)
    case 'not-opened':
      return say('warning', `${start} It was closed and could not be opened again: ${openError}${unwatched(app)}`)
    case 'unknown':
      return say('warning', `${start} It can't be told whether it closed, so it was not opened again. Look whether it still runs.${unwatched(app)}`)
    case 'closed':
      return say('warning', `${start} It was closed and not opened again.${unwatched(app)}`)
  }
}

/** For the next start of the launcher, when it ended between the close and the reopen. */
export function missedOutcome(app: CatalogApp, m: { files: FilesState; needsSetup: boolean }): ReopenOutcome {
  const next = m.needsSetup
    ? ' Click Finish setup on its page, then open it.'
    : m.files === 'changing'
      ? ' Its files were being changed: click Update, or Reinstall or Repair in its menu, before you open it.'
      : ''
  return {
    appId: app.id,
    level: 'warning',
    text: `The launcher ended while ${app.name} was closed for its update, so it was not opened again.${next}${unwatched(app)}`
  }
}
