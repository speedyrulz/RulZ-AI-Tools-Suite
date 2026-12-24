import type { AppView, CatalogApp, GpuInfo, GpuStatus } from './types'

// The pure parts of "Running apps": reading the process list and nvidia-smi, the names of a browser app's tray, deciding
// which programs a Stop of a window app works on, and the texts of the Stop question. The main process does the listing,
// the asking and the closing (process.ts, apps.ts).
//
// What may be done on what: the Running dot and a polite close of a window may rest on the app's folder (harmless if a
// guess is wrong); ending a program (Kill) only on identities the launcher holds without guessing: the program file the
// launcher installed and starts, with its id and start time checked on the process itself. A browser app is never
// ended by the launcher: its own tray is asked to quit.

/** One program found running, with the folder it runs from (`path`) and its command line. */
export interface ProcInfo {
  pid: number
  ppid: number
  /** The program file, e.g. C:\Apps\RulzTrainer\venv\Scripts\pythonw.exe. */
  path: string
  cmd: string
  /** The program shows a window of its own (a window app has one; a hidden or tray program does not). */
  window: boolean
  /** When it started (UTC, ISO text; empty when unknown): with the id and the program file it tells a program from a later one that got the same id. */
  created: string
}

/** What tells who started a program. */
export type ProcLink = Pick<ProcInfo, 'pid' | 'ppid' | 'created'>

/** What this launcher is: its own programs are never taken for an app's. */
export interface SelfInfo {
  pid: number
  /** The launcher's program file (process.execPath). */
  exe: string
  /** Programs the launcher started on purpose (an app it launched): left in even though they are its children. */
  keep?: number[]
}

/** One installed app that can be looked for among the running programs. */
export interface RunTarget {
  id: string
  dir: string
  /** The launcher installed it (so everything under its folder is its own); false for an install found or located by hand. */
  managed: boolean
  /** The program file Launch starts (an .exe), the only program an unmanaged install is recognised by; null for a .bat. */
  exe: string | null
  /** Other spellings of `dir` (its real path behind a link or junction): a program may be reported under either. */
  aliases?: string[]
  /** Other spellings of `exe`. */
  exeAliases?: string[]
  /** The real path of `dir` (links followed); null when it can't be resolved (a Stop is refused then). */
  canonical?: string | null
}

/** Every folder an installed app lives in (all spellings), whether or not the app can be recognised by it. */
export interface Install {
  id: string
  dirs: string[]
}

/** Every spelling of a target's folder. */
export function targetDirs(t: RunTarget): string[] {
  return [t.dir, ...(t.aliases ?? [])]
}

/** What a program of a Stop is asked: ended at once, or asked to close its window. */
export type ActMode = 'kill' | 'close'

/** One program a Stop works on, by identity: the id alone is not enough, ids are handed out again. */
export interface ActItem {
  pid: number
  path: string
  created: string
  mode: ActMode
}

/**
 * What became of one ActItem. `done`: the kill was made / the close request was sent; `nowindow`: it has no window to
 * close; `gone`: it was not there any more; `mismatch`: the id is another program now (other file or start time);
 * `unverified` / `error`: its identity could not be checked, so it was left alone.
 */
export type ActStatus = 'done' | 'nowindow' | 'gone' | 'mismatch' | 'unverified' | 'error'

export interface ActOutcome {
  pid: number
  status: ActStatus
}

/** The statuses that mean the program was left alone although it may still be there. */
export function leftAlone(status: ActStatus): boolean {
  return status === 'mismatch' || status === 'unverified' || status === 'error' || status === 'nowindow'
}

/** The output of the act script: one JSON line {p, s} per program. Anything else is skipped. */
export function parseActLines(out: string | null): ActOutcome[] {
  const list: ActOutcome[] = []
  const known: ActStatus[] = ['done', 'nowindow', 'gone', 'mismatch', 'unverified', 'error']
  for (const raw of out?.split(/\r?\n/) ?? []) {
    const line = raw.trim()
    if (!line.startsWith('{')) continue
    try {
      const o = JSON.parse(line) as { p?: unknown; s?: unknown }
      if (typeof o.p === 'number' && typeof o.s === 'string' && (known as string[]).includes(o.s)) {
        list.push({ pid: o.p, status: o.s as ActStatus })
      }
    } catch {
      // not a line of ours
    }
  }
  return list
}

/** How often the running apps are looked for while the launcher's window is showing. */
export const RUNNING_EVERY_MS = 10_000
/** How often the GPU panel asks nvidia-smi while it is open. */
export const GPU_EVERY_MS = 5000
/** How long a browser app's status page is waited for. */
export const PROBE_TIMEOUT_MS = 2500
/** How long a clean close of a window app is waited for, in all, before Force stop is offered. */
export const CLOSE_WAIT_MS = 10_000
/**
 * How long a browser app's tray is waited for after it was asked to quit: its own stop waits up to 30 s for the app
 * (--quit-timeout) and then falls back, and it may be asking the user first.
 */
export const TRAY_WAIT_MS = 60_000
/** How often the tray's mutex is looked at meanwhile. */
export const TRAY_POLL_MS = 1000
/** A card more than this part full counts as busy for the launch note. */
export const GPU_BUSY_SHARE = 0.5

/**
 * The listing of the programs found by the PowerShell call in process.ts: one JSON object per line (p = process id,
 * q = parent, x = program file, c = command line, w = 1 when it has a window, d = start time). Anything unreadable is
 * skipped.
 */
export function parseProcessLines(out: string | null): ProcInfo[] {
  const list: ProcInfo[] = []
  for (const raw of out?.split(/\r?\n/) ?? []) {
    const line = raw.trim()
    if (!line.startsWith('{')) continue
    let o: { p?: unknown; q?: unknown; x?: unknown; c?: unknown; w?: unknown; d?: unknown }
    try {
      o = JSON.parse(line) as typeof o
    } catch {
      continue
    }
    if (typeof o.p !== 'number' || typeof o.x !== 'string' || !o.x) continue
    list.push({
      pid: o.p,
      ppid: typeof o.q === 'number' ? o.q : 0,
      path: o.x,
      cmd: typeof o.c === 'string' ? o.c : '',
      window: o.w === 1 || o.w === true,
      created: typeof o.d === 'string' ? o.d : ''
    })
  }
  return list
}

/**
 * Is `child` really started by `parent`? Its parent id names it, and it did not start before it: a child older than the
 * program holding its parent's id means that id was handed out again (the real parent has ended). Start times are
 * fixed-format UTC strings, so they compare as text; a missing one cannot disprove the link. Used only to recognise
 * programs (the Running dot), to leave the launcher's own programs out and to see whether a tree that was ended is gone
 * (killTreeAndWait), never to pick a program to end.
 */
export function startedBy(child: ProcLink, parent: ProcLink): boolean {
  if (child.ppid !== parent.pid) return false
  return !child.created || !parent.created || child.created >= parent.created
}

/** The programs of `rows` that `roots` started, directly or through other programs of `rows` (used as startedBy is). */
export function descendantsOf<T extends ProcLink>(roots: T[], rows: T[]): T[] {
  const held = new Map(roots.map((p) => [p.pid, p] as const))
  const found: T[] = []
  for (let grew = true; grew; ) {
    grew = false
    for (const p of rows) {
      if (held.has(p.pid)) continue
      const parent = held.get(p.ppid)
      if (!parent || !startedBy(p, parent)) continue
      held.set(p.pid, p)
      found.push(p)
      grew = true
    }
  }
  return found
}

function norm(path: string): string {
  return path.replace(/\//g, '\\').replace(/\\+$/, '').toLowerCase()
}

/** How many folders `dir` lies below its drive (or share): "C:\Apps" is 1, "C:\Apps\Trainer" is 2, "C:\" is 0. */
export function dirDepth(dir: string | null | undefined): number {
  if (!dir) return 0
  const d = norm(dir)
  const rest = /^[a-z]:\\(.*)$/.exec(d)?.[1] ?? /^\\\\[^\\]+\\[^\\]+\\(.*)$/.exec(d)?.[1]
  return rest === undefined ? 0 : rest.split('\\').filter(Boolean).length
}

/** A folder worth looking in: not a drive root, so no app "runs from" half the PC. `minDepth` asks for a deeper one. */
export function usableDir(dir: string | null | undefined, minDepth = 1): dir is string {
  return !!dir && dirDepth(dir) >= minDepth
}

/** A launcher-installed app's folder must lie at least this deep (D:\Apps\Trainer, not D:\Apps) to be searched or stopped by folder. */
export const MANAGED_MIN_DEPTH = 2

/** The folder of a target is one its programs may be told apart by. */
export function targetUsable(t: { dir: string; managed: boolean; canonical?: string | null }): boolean {
  const min = t.managed ? MANAGED_MIN_DEPTH : 1
  // The real folder (links followed) must be deep enough too: a link in a deep place may point at a drive's top.
  return usableDir(t.dir, min) && (!t.canonical || usableDir(t.canonical, min))
}

/** True when `path` is a file inside `dir` (or deeper). Case and slash direction do not matter. */
export function insideDir(path: string, dir: string): boolean {
  return norm(path).startsWith(norm(dir) + '\\')
}

/** The same program file (case and slash direction do not matter). */
export function sameFile(a: string, b: string): boolean {
  return norm(a) === norm(b)
}

/**
 * Takes the launcher's own programs out of a listing: the launcher itself and what it started (except the apps it
 * launched on purpose, `keep`, and what they started), and any program that is the launcher's own program file.
 */
export function excludeSelf(procs: ProcInfo[], self: SelfInfo): ProcInfo[] {
  const keep = new Set(self.keep ?? [])
  const own = new Set([self.pid])
  const byPid = new Map(procs.map((p) => [p.pid, p] as const))
  for (let grew = true; grew; ) {
    grew = false
    for (const p of procs) {
      if (own.has(p.pid) || keep.has(p.pid) || !own.has(p.ppid)) continue
      // A program older than the one holding its parent's id was not started by it.
      const parent = byPid.get(p.ppid)
      if (parent && !startedBy(p, parent)) continue
      own.add(p.pid)
      grew = true
    }
  }
  return procs.filter((p) => !own.has(p.pid) && !sameFile(p.path, self.exe))
}

/**
 * The folders of the other installs that matter to `t`: `shared` when another install lives in the same folder (then
 * neither can be told apart or stopped), and the folders of the installs nested inside its own (reserved for them).
 */
export function foldersAround(t: RunTarget, installs: Install[]): { shared: boolean; nested: string[] } {
  const mine = targetDirs(t)
  let shared = false
  const nested: string[] = []
  for (const other of installs) {
    if (other.id === t.id) continue
    for (const d of other.dirs) {
      if (mine.some((m) => norm(m) === norm(d))) shared = true
      else if (mine.some((m) => insideDir(d + '\\x', m))) nested.push(d)
    }
  }
  return { shared, nested }
}

/**
 * Hands each program to the app it belongs to (for the Running dot, and for what a Stop names). A launcher-installed
 * app owns every program under its folder; an install made outside the launcher owns only its own program file and
 * what that started from inside its folder ("anything under the folder" could be half of Program Files). An app whose
 * folder lies inside another's (a nested install) gets the programs of the deepest folder only. Targets whose folder is
 * too broad get nothing.
 *
 * Every other install's folder (`installs`: all of them, also those that cannot be recognised by their programs, such
 * as one started from a .bat) is reserved: what runs under a folder nested inside an app's own never goes to that app.
 * Two installs in the same folder cannot be told apart: neither gets anything.
 */
export function assignProcesses(procs: ProcInfo[], targets: RunTarget[], installs?: Install[]): Map<string, ProcInfo[]> {
  const owner = new Map<number, string>()
  const all = installs ?? targets.map((t) => ({ id: t.id, dirs: targetDirs(t) }))
  const ordered = targets.filter(targetUsable).sort((a, b) => norm(b.dir).length - norm(a.dir).length)
  for (const t of ordered) {
    const { shared, nested } = foldersAround(t, all)
    if (shared) continue
    const dirs = targetDirs(t)
    const mine = procs.filter((p) => !nested.some((n) => insideDir(p.path, n)))
    const within = (p: ProcInfo): boolean => dirs.some((d) => insideDir(p.path, d))
    let ids: Set<number>
    if (t.managed) {
      ids = new Set(mine.filter(within).map((p) => p.pid))
    } else {
      const exes = [t.exe, ...(t.exeAliases ?? [])].filter((e): e is string => !!e)
      if (!exes.length) continue
      const roots = mine.filter((p) => exes.some((e) => sameFile(p.path, e)))
      ids = new Set([...roots, ...descendantsOf(roots, mine.filter(within))].map((p) => p.pid))
    }
    for (const id of ids) if (!owner.has(id)) owner.set(id, t.id)
  }
  const by = new Map<string, ProcInfo[]>()
  for (const p of procs) {
    const id = owner.get(p.pid)
    if (!id) continue
    const list = by.get(id)
    if (list) list.push(p)
    else by.set(id, [p])
  }
  return by
}

/** The names of the programs, sorted and without repeats ("python.exe", "pythonw.exe"). */
export function programNames(procs: ProcInfo[]): string[] {
  return [...new Set(procs.map((p) => p.path.slice(Math.max(p.path.lastIndexOf('\\'), p.path.lastIndexOf('/')) + 1)))].sort()
}

// ---------- The tray of a browser app ----------

/** A tray's --name as its mutex and events carry it: exactly rulz_tray.py's re.sub(r"[^A-Za-z0-9_.-]+", "_", name). */
export function trayToken(name: string): string {
  return name.replace(/[^A-Za-z0-9_.-]+/g, '_')
}

/** The kernel object names of one tray (one per app name and port). */
export interface TrayNames {
  /** Held by the tray for its whole life: it opens while the tray runs. */
  mutex: string
  /**
   * The tray's one quit event. Set: the tray checks whether the app is busy and asks the user itself if it is (or if it
   * can't tell), then quits. The launcher never asks a tray to quit without that question.
   */
  quitAsk: string
}

/** The names of the tray of `name` (the catalog's webui.trayName, never one read from a command line) on `port`. */
export function trayNames(name: string, port: number): TrayNames {
  const tail = `${trayToken(name)}-${Math.trunc(port)}`
  return { mutex: `Local\\RulZTray-${tail}`, quitAsk: `Local\\RulZTrayQuitAsk-${tail}` }
}

/**
 * What a look at a tray found. `ready`: its mutex and its quit event open; `old`: the mutex without the event (a tray
 * from before it was added, or one that couldn't set it up); `gone`: the mutex does not open (no such tray runs); `error`: it could not be told.
 */
export type TrayState = 'ready' | 'old' | 'gone' | 'error'

/** What setting a quit event did: `signalled`, or the tray had `gone`, was `old` (no event), or an `error` (not known). */
export type TraySignal = 'signalled' | 'gone' | 'old' | 'error'

/** The output of the tray probe script: one JSON line {i, s} per tray asked about. Anything else is skipped. */
export function parseTrayLines(out: string | null): Map<number, TrayState> {
  const found = new Map<number, TrayState>()
  const known: TrayState[] = ['ready', 'old', 'gone', 'error']
  for (const raw of out?.split(/\r?\n/) ?? []) {
    const line = raw.trim()
    if (!line.startsWith('{')) continue
    try {
      const o = JSON.parse(line) as { i?: unknown; s?: unknown }
      if (typeof o.i === 'number' && typeof o.s === 'string' && (known as string[]).includes(o.s)) found.set(o.i, o.s as TrayState)
    } catch {
      // not a line of ours
    }
  }
  return found
}

/** The tray's mutex is there (with or without its events): the app runs under its tray on that port. */
export function trayPresent(state: TrayState | undefined): boolean {
  return state === 'ready' || state === 'old'
}

/**
 * The ports to look for a tray on, in order and without repeats: every --port on the command line of a program that
 * runs rulz_tray.py, then the app's saved port, then the default. Read loosely on purpose: a wrong port only means a
 * mutex that does not open, so nothing is decided by it.
 */
export function trayPortCandidates(cmds: string[], saved: number | null, fallback: number): number[] {
  const ports: number[] = []
  const add = (n: number): void => {
    if (Number.isInteger(n) && n >= 1 && n <= 65535 && !ports.includes(n)) ports.push(n)
  }
  for (const cmd of cmds) {
    if (!/rulz_tray\.py/i.test(cmd)) continue
    for (const m of cmd.matchAll(/(?:^|[\s"])--port(?:=|\s+)"?(\d{1,5})(?!\d)/gi)) add(Number(m[1]))
  }
  if (saved !== null) add(saved)
  add(fallback)
  return ports
}

/** A `port` in an app's settings.json (a whole number, 1 to 65535), or null. */
export function portFromSettings(json: string | null): number | null {
  if (!json) return null
  try {
    const port = (JSON.parse(json) as { port?: unknown } | null)?.port
    return typeof port === 'number' && Number.isInteger(port) && port >= 1 && port <= 65535 ? port : null
  } catch {
    return null
  }
}

/** The only address ever opened: this PC. */
export function browserUrl(port: number): string {
  return `http://127.0.0.1:${port}/`
}

// ---------- The status page of a browser app ----------

/** What GET /_rulz/status said: {"busy": true, "what": "..."}. Anything else (an error, a 404, other text) is "not busy". */
export function parseBusy(body: string | null): string | null {
  if (!body) return null
  try {
    const o = JSON.parse(body) as { busy?: unknown; what?: unknown } | null
    if (!o || o.busy !== true) return null
    return typeof o.what === 'string' && o.what.trim() ? o.what.trim() : 'Work'
  } catch {
    return null
  }
}

/**
 * What GET /_rulz/status answered: the status code, whether the body was a JSON object (what rulz_tray.py's is_our_app
 * asks for), whether it held a boolean `busy`, and the work it names (null: idle or not said).
 */
export interface StatusAnswer {
  status: number
  object: boolean
  busyKnown: boolean
  busy: string | null
}

/** Reads a status answer's body. */
export function readStatusAnswer(status: number, body: string): StatusAnswer {
  let object = false
  let busyKnown = false
  try {
    const o = JSON.parse(body) as { busy?: unknown } | null
    object = !!o && typeof o === 'object' && !Array.isArray(o)
    busyKnown = object && typeof o!.busy === 'boolean'
  } catch {
    object = false
  }
  return { status, object, busyKnown, busy: busyKnown ? parseBusy(body) : null }
}

/** The page is the app's own, as rulz_tray.py's is_our_app tells: 200 with a JSON object. */
export function statusPageAnswers(answer: StatusAnswer | null): boolean {
  return !!answer && answer.status === 200 && answer.object
}

/**
 * What the status answer says about work going on. Only 200 with a boolean `busy` is known; no answer, a 404, a page
 * that is not JSON or an object without `busy` says nothing: unknown, and the Stop question warns that a job would end.
 */
export function busyFromStatus(answer: StatusAnswer | null): { busy: string | null; unknown: boolean } {
  if (answer && statusPageAnswers(answer) && answer.busyKnown) return { busy: answer.busy, unknown: false }
  return { busy: null, unknown: true }
}

/** The work an app named, on one line and short enough for a badge. */
export function workText(what: string): string {
  const text = what.replace(/\s+/g, ' ').trim()
  return text.length > 80 ? `${text.slice(0, 77)}...` : text
}

/**
 * The line about a running browser app's work; null when it does not run, is no browser app or nothing is known yet.
 * Never "Idle": busy:false does not prove that (some runs are not reported).
 */
export function workLine(view: AppView): string | null {
  if (!view.running || !view.app.webui || !view.work) return null
  if (view.work.state === 'busy') return `Working: ${workText(view.work.what)}`
  return view.work.state === 'none' ? 'No job reported' : "Can't tell whether a job is running"
}

// ---------- Stop ----------

export type StopKind = 'browser' | 'window'

export function stopKind(app: CatalogApp): StopKind {
  return app.webui ? 'browser' : 'window'
}

/** A Python interpreter's program file (python.exe, pythonw.exe, python3.12.exe ...). */
function isPythonFile(file: string): boolean {
  const base = file.slice(Math.max(file.lastIndexOf('\\'), file.lastIndexOf('/')) + 1).toLowerCase()
  return /^pythonw?(\d+(\.\d+)*)?\.exe$/.test(base)
}

/**
 * How a window app may be stopped, from the catalog's launch target and how it was installed. `exe`: the app is its own
 * .exe (not a .bat, not a Python interpreter), so its programs are exactly the processes of that file. `force`: a Force
 * stop (Kill) is possible, only for such an .exe in a launcher-installed folder.
 */
export function windowStopClass(app: CatalogApp, managed: boolean): { exe: boolean; force: boolean } {
  const target = app.launch.target
  const exe = /\.exe$/i.test(target) && !isPythonFile(target)
  return { exe, force: exe && managed }
}

/** What a Stop of a window app works on, from the app's programs found running. */
export interface WindowPlan {
  /** The programs the stop is about: the exact launch .exe's processes, or (other apps) the ones that own a window. */
  targets: ProcInfo[]
  /** The app's other programs: never acted on, named when they are still running. */
  others: ProcInfo[]
  /** A target owns a window, so a clean close can be asked for. */
  canClose: boolean
}

/**
 * The targets of a window app: with `isExe` (the app is its own .exe) the processes of exactly that program file; for
 * any other app the programs that own a window. Nothing is ever chosen by its parent or its command line.
 */
export function windowPlan(own: ProcInfo[], isExe: ((p: ProcInfo) => boolean) | null): WindowPlan {
  const targets = isExe ? own.filter(isExe) : own.filter((p) => p.window)
  const ids = new Set(targets.map((p) => p.pid))
  return { targets, others: own.filter((p) => !ids.has(p.pid)), canClose: targets.some((p) => p.window) }
}

/** The very program that was listed: same id, same program file, same start time (an id is handed out again after a program ends). */
export function sameProcess(a: ProcInfo, b: ProcInfo): boolean {
  return a.pid === b.pid && sameFile(a.path, b.path) && a.created === b.created
}

/** Of the planned programs, the ones a listing still shows (the exact program, not whatever has the id now). */
export function remainingOf(planned: ProcInfo[], listing: ProcInfo[]): ProcInfo[] {
  return planned.filter((p) => listing.some((r) => sameProcess(p, r)))
}

/** The programs of `current` that `known` did not hold: something started since the question was asked. */
export function newcomers(current: ProcInfo[], known: ProcInfo[]): ProcInfo[] {
  return current.filter((c) => !known.some((k) => sameProcess(c, k)))
}

/** How long the answer to a Stop question stays good. */
export const CONFIRM_TTL_MS = 120_000

/** What the user was shown when the Stop question was asked (kept in the main process, per question). */
export interface ConfirmRecord {
  /** The question's own id: the dialog that showed it passes it back, and only this record is used for that Stop. */
  id: string
  at: number
  kind: StopKind
  /** Window apps: the programs the stop is about, as they were then. */
  ids: ProcInfo[]
  /** Browser apps: the port of the tray that was found. */
  port: number | null
  /** Window apps: a clean close was tried under this record, so a Force stop may follow. */
  closeTried: boolean
  /** The question was "Update it and open it again?": only such a one is good for that job (see AppManager.updateReopen). */
  reopen?: boolean
}

export type ConfirmCheck = 'ok' | 'none' | 'old' | 'changed' | 'force-first'

/**
 * May a Stop go ahead on the strength of the question that was asked? Not without a question from the last two minutes,
 * not when the tray is another one (other port) or something new is among a window app's targets, and a Force stop
 * only after a clean close was tried (or when there is no window to close). Whether a browser app is busy needs no new
 * question: its tray asks the user itself before it ends a job.
 */
export function checkConfirm(
  rec: ConfirmRecord | undefined,
  now: number,
  facts: { kind: StopKind; targets: ProcInfo[]; port: number | null; force: boolean; canClose: boolean }
): ConfirmCheck {
  if (!rec) return 'none'
  if (now - rec.at > CONFIRM_TTL_MS || now < rec.at) return 'old'
  if (rec.kind !== facts.kind) return 'changed'
  if (facts.kind === 'browser') return rec.port === facts.port ? 'ok' : 'changed'
  if (newcomers(facts.targets, rec.ids).length) return 'changed'
  if (facts.force && facts.canClose && !rec.closeTried) return 'force-first'
  return 'ok'
}

/** "Left running: a.exe, b.exe. Close them yourself." for the app's programs a stop does not end; null when there is none. */
export function leftRunningText(names: string[]): string | null {
  const list = [...new Set(names)].sort()
  if (!list.length) return null
  return `Left running: ${list.join(', ')}. Close ${list.length > 1 ? 'them' : 'it'} yourself.`
}

/** The question's text parts, so the dialog and the tests agree on what is said. */
export interface StopWarning {
  /** Always shown: what Stop does. */
  lead: string
  /** Browser apps: a job runs, or may: its tray asks before it ends it. */
  work: string | null
  /** A window app that does not close: what a forced stop risks. */
  force: string
}

export function stopWarning(app: CatalogApp, info: { kind: StopKind; busy: string | null; statusUnknown: boolean }): StopWarning {
  const long = !!(app.longJob || app.gpuHeavy)
  const lead =
    info.kind === 'browser'
      ? `${app.name} is asked to quit through its tray icon, as Quit on the icon does.`
      : `${app.name} is asked to close, as if you closed its window. It may ask you first.`
  let work: string | null = null
  if (info.kind === 'browser') {
    if (info.busy) work = `A job is running: ${info.busy}. ${app.name} will ask you to confirm before it ends it.`
    else if (info.statusUnknown) work = `${app.name} did not say whether a job is running. If one is, it will ask you to confirm before it ends it.`
  }
  const force = long
    ? `A forced stop ends ${app.name} at once and can lose the current step or the job in progress.`
    : `A forced stop ends ${app.name} at once; what it has not saved is lost.`
  return { lead, work, force }
}

/** The other texts of a Stop, in one place for the dialog and the tests. */
export function stopTexts(name: string): {
  stillRunning: string
  unknown: string
  oldTray: string
  noTray: string
  didntClose: string
  noWindow: string
} {
  return {
    stillRunning: `${name} is still running: it may still be stopping, waiting for an answer on its tray icon, or you chose not to quit it there.`,
    unknown: `Couldn't check whether ${name} closed.`,
    oldTray: `${name} can't be stopped from here: it is an older version, or its tray couldn't set this up. Update it, or use Quit on its tray icon.`,
    noTray: `${name} isn't running under its tray icon (it may have been started with its console), so it can't be stopped from here. Close it yourself.`,
    didntClose: `${name} didn't close. Close it yourself.`,
    noWindow: `${name} has no window to ask to close. Close it yourself.`
  }
}

// ---------- GPUs ----------

/** MiB as GB with one decimal ("14.2"). */
export function gb(mb: number): string {
  return (mb / 1024).toFixed(1)
}

function numberOrNull(text: string): number | null {
  const t = text.trim()
  if (!/^\d+(\.\d+)?$/.test(t)) return null
  return Number(t)
}

/**
 * The cards in nvidia-smi's `--query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits`
 * output. A value it can't give ("[N/A]", "[Not Supported]") is null. Lines that are not a card are skipped.
 */
export function parseNvidiaCsv(out: string | null): GpuInfo[] {
  const gpus: GpuInfo[] = []
  for (const raw of out?.split(/\r?\n/) ?? []) {
    const parts = raw.split(',')
    if (parts.length < 5) continue
    const index = numberOrNull(parts[0])
    if (index === null || !Number.isInteger(index)) continue
    // The name is everything between the index and the three numbers (it could hold a comma).
    const name = parts.slice(1, parts.length - 3).join(',').trim()
    if (!name) continue
    const [used, total, load] = parts.slice(-3).map(numberOrNull)
    gpus.push({ index, name, usedMb: used, totalMb: total, load })
  }
  return gpus
}

/** The panel's text for a card's memory: "14.2 / 32.0 GB", or "not reported". */
export function memoryText(g: GpuInfo): string {
  if (g.usedMb === null || g.totalMb === null) return g.totalMb !== null ? `? / ${gb(g.totalMb)} GB` : 'not reported'
  return `${gb(g.usedMb)} / ${gb(g.totalMb)} GB`
}

/** A card that is more than half full. */
export function isBusyGpu(g: GpuInfo): boolean {
  return g.usedMb !== null && g.totalMb !== null && g.totalMb > 0 && g.usedMb / g.totalMb > GPU_BUSY_SHARE
}

/**
 * The line under Launch of a GPU app: which cards are over half full, and which of the suite's GPU apps are running.
 * Null when no card is that full (or there are none). It never blocks a start.
 */
export function gpuNote(status: GpuStatus | null, runningApps: string[]): string | null {
  if (!status || status.error) return null
  const busy = status.gpus.filter(isBusyGpu)
  if (!busy.length) return null
  const cards = busy.map((g) => `GPU ${g.index} has ${gb(g.usedMb!)} GB in use`)
  const text = cards.length > 1 ? `${cards.slice(0, -1).join(', ')} and ${cards[cards.length - 1]}` : cards[0]
  if (!runningApps.length) return `${text}.`
  const names = runningApps.length > 1 ? `${runningApps.slice(0, -1).join(', ')} and ${runningApps[runningApps.length - 1]}` : runningApps[0]
  return `${text}; ${names} ${runningApps.length > 1 ? 'are' : 'is'} running.`
}

/** The error line of the GPU panel: nvidia-smi is missing, or its first line of complaint, kept short. */
export function gpuErrorText(missing: boolean, stderr: string): string {
  if (missing) return 'No NVIDIA GPU found'
  const line = stderr.split(/\r?\n/).find((l) => l.trim())?.trim() ?? ''
  if (!line) return 'No NVIDIA GPU found'
  return line.length > 120 ? `${line.slice(0, 117)}...` : line
}

// ---------- An app that closed right after starting ----------

/** A start that ends with an error within this time of its start is told on the app's page. */
export const EARLY_CLOSE_MS = 60_000

/** STATUS_CONTROL_C_EXIT, as Windows gives it and in its signed form: the user closed the console window. */
const CONSOLE_CLOSED = [0xc000013a, 0xc000013a - 0x1_0000_0000]

/** The program ended with an error soon after its start. A null code (ended by a signal) says nothing. */
export function isEarlyFailure({ code, ms }: { code: number | null; ms: number }): boolean {
  return typeof code === 'number' && code !== 0 && ms <= EARLY_CLOSE_MS && !CONSOLE_CLOSED.includes(code)
}

/** Windows error codes are large numbers that only read as hex. */
export function earlyCloseText(name: string, { code, seconds }: { code: number; seconds: number }): string {
  const shown = code < 0 || code >= 0x80000000 ? `0x${(code >>> 0).toString(16).toUpperCase().padStart(8, '0')}` : String(code)
  return `${name} closed ${Math.max(1, Math.round(seconds))} s after starting (exit code ${shown}).`
}
