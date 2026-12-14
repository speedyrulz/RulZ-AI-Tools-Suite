import type { CatalogApp, GpuInfo, GpuStatus } from './types'

// The pure parts of "Running apps": reading the process list and nvidia-smi, finding an app's port, deciding which
// processes a Stop touches, and the GPU note. The main process does the listing and the killing (process.ts, apps.ts).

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
  /** A program from outside every app folder that an app's own program started (a browser, a model server): never stopped. */
  outside?: boolean
}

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
/** A browser app counts as open-able when its port answers within this time. */
export const PROBE_TIMEOUT_MS = 1500
/** How long a clean close of a window app is waited for before Force stop is offered. */
export const CLOSE_WAIT_MS = 10_000
/** A card more than this part full counts as busy for the launch note. */
export const GPU_BUSY_SHARE = 0.5

/**
 * The listing of the programs found by the PowerShell call in process.ts: one JSON object per line (p = process id,
 * q = parent, x = program file, c = command line, w = 1 when it has a window). Anything unreadable is skipped.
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
 * The all-programs table of a detailed listing: one line per program, "T", id, parent, start time and program file,
 * separated by tabs. Programs without a file (System, Idle) are skipped.
 */
export function parseProcessTable(out: string | null): ProcInfo[] {
  const list: ProcInfo[] = []
  for (const raw of out?.split(/\r?\n/) ?? []) {
    if (!raw.startsWith('T\t')) continue
    const [, p, q, d, x] = raw.split('\t')
    const pid = Number(p)
    if (!Number.isInteger(pid) || !x?.trim()) continue
    list.push({ pid, ppid: Number(q) || 0, path: x.trim(), cmd: '', window: false, created: d?.trim() ?? '' })
  }
  return list
}

/**
 * Is `child` really started by `parent`? Its parent id names it, and it did not start before it: a child older than the
 * program holding its parent's id means that id was handed out again (the real parent has ended). Start times are
 * fixed-format UTC strings, so they compare as text; a missing one cannot disprove the link.
 */
export function startedBy(child: ProcInfo, parent: ProcInfo): boolean {
  if (child.ppid !== parent.pid) return false
  return !child.created || !parent.created || child.created >= parent.created
}

/** The programs of `rows` that `roots` started, directly or through other programs of `rows` (a program is never its own). */
export function descendantsOf(roots: ProcInfo[], rows: ProcInfo[]): ProcInfo[] {
  const held = new Map(roots.map((p) => [p.pid, p] as const))
  const found: ProcInfo[] = []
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

/** Does a program of `list` start `p` (its parent is there, and is its real parent)? */
export function hasParentIn(p: ProcInfo, list: ProcInfo[]): boolean {
  return list.some((q) => startedBy(p, q))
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
 * Hands each program to the app it belongs to. A launcher-installed app owns every program under its folder; an
 * install made outside the launcher owns only its own program file and what that started from inside its folder
 * ("anything under the folder" could be half of Program Files). An app whose folder lies inside another's (a nested
 * install) gets the programs of the deepest folder only. Targets whose folder is too broad get nothing.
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
  return [...new Set(procs.map((p) => p.path.slice(p.path.lastIndexOf('\\') + 1)))].sort()
}

// ---------- Ports ----------

/**
 * A command line as the program itself reads it (the rules of CommandLineToArgvW): spaces separate arguments unless
 * quoted, "..." groups, and backslashes only count in front of a quote. A quoted `--port 5` is one argument, not two.
 */
export function parseArgs(cmd: string): string[] {
  const args: string[] = []
  const n = cmd.length
  let i = 0
  while (i < n) {
    while (i < n && /\s/.test(cmd[i])) i++
    if (i >= n) break
    let cur = ''
    let quoted = false
    while (i < n) {
      const c = cmd[i]
      if (c === '\\') {
        let slashes = 0
        while (i < n && cmd[i] === '\\') {
          slashes++
          i++
        }
        if (cmd[i] === '"') {
          cur += '\\'.repeat(slashes >> 1)
          if (slashes & 1) {
            cur += '"'
            i++
          }
        } else {
          cur += '\\'.repeat(slashes)
        }
        continue
      }
      if (c === '"') {
        quoted = !quoted
        i++
        continue
      }
      if (!quoted && /\s/.test(c)) break
      cur += c
      i++
    }
    args.push(cur)
  }
  return args
}

function baseName(arg: string): string {
  return arg.slice(Math.max(arg.lastIndexOf('\\'), arg.lastIndexOf('/')) + 1).toLowerCase()
}

/** The ports named by standalone `--port N` / `--port=N` arguments of a command line (each argument counts once). */
export function portsOnCommandLine(cmd: string): number[] {
  const args = parseArgs(cmd)
  const found: number[] = []
  const take = (text: string | undefined): void => {
    if (text === undefined || !/^\d{1,5}$/.test(text)) return
    const port = Number(text)
    if (port >= 1 && port <= 65535) found.push(port)
  }
  for (let i = 1; i < args.length; i++) {
    const a = args[i]
    if (/^--?port$/i.test(a)) take(args[i + 1])
    else {
      const m = /^--?port=(.*)$/i.exec(a)
      if (m) take(m[1])
    }
  }
  return found
}

/** The port named on a command line, or null when it names none or names two different ones. */
export function portFromCommandLine(cmd: string): number | null {
  const ports = new Set(portsOnCommandLine(cmd))
  return ports.size === 1 ? [...ports][0] : null
}

/**
 * What a command line starts, as Python or PowerShell read it: the module after `-m`, or the first script argument (the
 * first non-option argument after the interpreter, or the one after -File). Options that take a value are skipped with
 * it. Null when there is none (`-c code`, no arguments).
 */
export function launchTarget(cmd: string): { kind: 'module' | 'script'; value: string } | null {
  const args = parseArgs(cmd)
  for (let i = 1; i < args.length; i++) {
    const a = args[i]
    const low = a.toLowerCase()
    if (low === '-m') return args[i + 1] ? { kind: 'module', value: args[i + 1] } : null
    if (low === '-file' || low === '-f') return args[i + 1] ? { kind: 'script', value: args[i + 1] } : null
    if (low === '-c' || low === '-command') return null
    if (low === '-w' || low === '-x' || low === '-q' || low === '-executionpolicy' || low === '-windowstyle') {
      i++
      continue
    }
    // Python takes no long options before its script: `--input webui.py` names no script of its own.
    if (a.startsWith('--')) return null
    if (a.startsWith('-')) continue
    return { kind: 'script', value: a }
  }
  return null
}

/** The interpreter of a command line is Python (python, pythonw, python3.12 ...). */
function isPython(cmd: string): boolean {
  const exe = baseName(parseArgs(cmd)[0] ?? '')
  return /^pythonw?(\d+(\.\d+)*)?(\.exe)?$/.test(exe)
}

/**
 * Is this script argument the app's own file `name` in one of its folders? A bare name counts only when the program
 * itself runs from inside that folder (its working folder is not known); a path must be exactly `<folder>\<name>`.
 */
function ownScript(p: ProcInfo, script: string, name: string, roots: string[]): boolean {
  if (baseName(script) !== name.toLowerCase()) return false
  if (!/[\\/]/.test(script)) return roots.some((r) => insideDir(p.path, r))
  return roots.some((r) => norm(script) === norm(r) + '\\' + name.toLowerCase())
}

/**
 * The tray program of a browser app: a Python program whose script argument (the first one after the interpreter, not
 * any argument or option that holds the text) is the app's own rulz_tray.py, in the install folder `roots`.
 */
export function isTray(p: ProcInfo, roots: string[] = []): boolean {
  if (!isPython(p.cmd)) return false
  const t = launchTarget(p.cmd)
  return !!t && t.kind === 'script' && ownScript(p, t.value, 'rulz_tray.py', roots)
}

/**
 * The server of a browser app as its start file names it (`webui.entry` in the catalog): "-m module" with exactly that
 * module, or a script that is the first script argument and the app's own file in the install folder (not any other
 * argument, such as `--input webui.py`).
 */
export function isServerEntry(p: ProcInfo, entry: string | undefined, roots: string[] = []): boolean {
  if (!entry) return false
  const t = launchTarget(p.cmd)
  if (!t) return false
  const module = /^-m\s+(\S+)$/.exec(entry)?.[1]
  if (module) return t.kind === 'module' && t.value.toLowerCase() === module.toLowerCase()
  return t.kind === 'script' && ownScript(p, t.value, entry, roots)
}

/**
 * What a Stop of a browser app is about. With a tray: the tray and what it started inside the folder. Without one
 * (started with --console): the recognised server (a program nothing else in the folder started that matches the app's
 * entry) and what it started. Every other program of the folder is `others`: left alone, and named in the result.
 */
export function browserScope(procs: ProcInfo[], entry: string | undefined, dirs: string[] = []): { scope: ProcInfo[]; others: ProcInfo[] } {
  const own = procs.filter((p) => !p.outside)
  const trays = own.filter((p) => isTray(p, dirs))
  const roots = trays.length ? trays : own.filter((p) => !hasParentIn(p, own) && isServerEntry(p, entry, dirs))
  const scope = [...roots, ...descendantsOf(roots, own)]
  const inScope = new Set(scope.map((p) => p.pid))
  return { scope, others: own.filter((p) => !inScope.has(p.pid)) }
}

/**
 * The port named on the command line of the app's tray program or, without a tray, of its recognised server. More than
 * one different port is ambiguous: null, and the port is then only a guess like a saved or default one.
 */
export function portFromProcesses(procs: ProcInfo[], entry?: string, dirs: string[] = []): number | null {
  const own = procs.filter((p) => !p.outside)
  const trays = own.filter((p) => isTray(p, dirs))
  const askers = trays.length ? trays : own.filter((p) => !hasParentIn(p, own) && isServerEntry(p, entry, dirs))
  const ports = new Set(askers.flatMap((p) => portsOnCommandLine(p.cmd)))
  return ports.size === 1 ? [...ports][0] : null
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

/** The port to try, in order: the command line of the running programs, the app's saved setting, the default. */
export function chooseBrowserPort(fromCommandLine: number | null, saved: number | null, fallback: number): number {
  return fromCommandLine ?? saved ?? fallback
}

/** How an app's port was found: a port from a command line is certainly the app's; a saved or default one is only a guess. */
export interface BrowserPort {
  port: number
  fromCommandLine: boolean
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
 * What GET /_rulz/status answered: the status code, whether the body was a status object (a JSON object with a boolean
 * `busy`), and the work it names (null: idle).
 */
export interface StatusAnswer {
  status: number
  json: boolean
  busy: string | null
}

/** Reads a status answer's body: a status object or not, and the busy text. */
export function readStatusAnswer(status: number, body: string): StatusAnswer {
  let json = false
  try {
    const o = JSON.parse(body) as { busy?: unknown } | null
    json = !!o && typeof o === 'object' && !Array.isArray(o) && typeof o.busy === 'boolean'
  } catch {
    json = false
  }
  return { status, json, busy: json ? parseBusy(body) : null }
}

/** The status page is a real one: 200 and a status object. Only then is a port that was merely guessed taken for the app's. */
export function statusPageAnswers(answer: StatusAnswer | null): boolean {
  return !!answer && answer.status === 200 && answer.json
}

/**
 * What the status answer says about work going on. Only a status object (a boolean `busy`) is known; no answer, a 404,
 * a page that is not JSON or any other object says nothing: unknown, and the Stop question warns that a running job
 * would end. (`fromCommandLine` is no longer used to excuse a missing route.)
 */
export function busyFromStatus(answer: StatusAnswer | null): { busy: string | null; unknown: boolean } {
  if (answer && statusPageAnswers(answer)) return { busy: answer.busy, unknown: false }
  return { busy: null, unknown: true }
}

// ---------- Stop ----------

export type StopKind = 'browser' | 'window'

export function stopKind(app: CatalogApp): StopKind {
  return app.webui ? 'browser' : 'window'
}

/** Programs of the list whose parent is not in it: the ones that were started from outside the app's folder. */
export function rootProcesses(procs: ProcInfo[]): ProcInfo[] {
  return procs.filter((p) => !hasParentIn(p, procs))
}

/** What a Stop works on and how, from the programs found running from the app's folder. */
export interface StopPlan {
  /** What the stop is about: all of a window app's programs; of a browser app the tray (or recognised server) and what it started. */
  scope: ProcInfo[]
  /** Other programs of the folder that are not part of it (a browser app's independent processes): left alone and named. */
  others: ProcInfo[]
  /** Window apps: asked to close, by the programs that own a window. */
  close: ProcInfo[]
  /** Ended one by one (never with taskkill /T, which would follow the process tree out of the folder). */
  kill: ProcInfo[]
  /** A window app has a verified window owner, so a clean close is possible. */
  canClose: boolean
}

/**
 * A browser app, and a Force stop, end the programs of the scope one by one, the tray first so it cannot start the
 * server again. A window app is first asked to close through the programs that own a window; with none there is no
 * clean close, and the caller offers Force stop straight away.
 */
export function stopTargets(kind: StopKind, procs: ProcInfo[], force: boolean, entry?: string, dirs: string[] = []): StopPlan {
  const own = procs.filter((p) => !p.outside)
  if (kind === 'browser') {
    const { scope, others } = browserScope(own, entry, dirs)
    const trays = scope.filter((p) => isTray(p, dirs))
    return { scope, others, close: [], kill: [...trays, ...scope.filter((p) => !trays.includes(p))], canClose: false }
  }
  const owners = own.filter((p) => p.window)
  return { scope: own, others: [], close: force ? [] : owners, kill: force ? own : [], canClose: owners.length > 0 }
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

/** What the user was shown when the Stop question was asked (kept in the main process, per app). */
export interface ConfirmRecord {
  at: number
  /** The programs the stop is about, as they were then. */
  ids: ProcInfo[]
  /** The work the app said it was doing (null: idle or not said). */
  busy: string | null
  /** A clean close was tried under this record, so a Force stop may follow. */
  closeTried: boolean
}

export type ConfirmCheck = 'ok' | 'none' | 'old' | 'changed' | 'busy' | 'force-first'

/**
 * May a Stop go ahead on the strength of the question that was asked? Not without a question from the last two minutes,
 * not when something new runs in its scope or the app is busy now and was not at the question, and a Force stop only
 * after a clean close was tried (or when there is no window to close).
 */
export function checkConfirm(
  rec: ConfirmRecord | undefined,
  now: number,
  facts: { scope: ProcInfo[]; busy: string | null; force: boolean; kind: StopKind; canClose: boolean }
): ConfirmCheck {
  if (!rec) return 'none'
  if (now - rec.at > CONFIRM_TTL_MS || now < rec.at) return 'old'
  if (newcomers(facts.scope, rec.ids).length) return 'changed'
  if (facts.busy && !rec.busy) return 'busy'
  if (facts.force && facts.kind === 'window' && facts.canClose && !rec.closeTried) return 'force-first'
  return 'ok'
}

/** "left running: a.exe, b.exe", for what an app started outside its folder that a stop does not end; null when there is none. */
export function leftRunningText(names: string[]): string | null {
  return names.length ? `left running: ${[...new Set(names)].sort().join(', ')}` : null
}

/** The question's text parts, so the dialog and the tests agree on what is said. */
export interface StopWarning {
  /** Always shown: what Stop does. */
  lead: string
  /** Shown when work is going on or may be: what is lost. */
  work: string | null
  /** A window app that does not close: what a forced stop risks. */
  force: string
}

export function stopWarning(app: CatalogApp, info: { kind: StopKind; busy: string | null; statusUnknown: boolean }): StopWarning {
  const long = !!(app.longJob || app.gpuHeavy)
  const lead =
    info.kind === 'browser'
      ? `${app.name} and its tray icon are closed, with every program it started from its own folder.`
      : `${app.name} is asked to close, as if you closed its window. It may ask you first.`
  let work: string | null = null
  if (info.busy) {
    work =
      `${info.busy} is still running. Stopping ${app.name} ends it` +
      (app.longJob ? ', and the work since its last saved checkpoint is lost.' : ', and what it has not saved is lost.')
  } else if (info.statusUnknown && info.kind === 'browser' && long) {
    work = `${app.name} did not say whether it is busy. If a job is running, it ends, and the work since its last saved checkpoint is lost.`
  }
  const force = long
    ? `A forced stop ends ${app.name} at once and can lose the current step or the job in progress.`
    : `A forced stop ends ${app.name} at once; what it has not saved is lost.`
  return { lead, work, force }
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
