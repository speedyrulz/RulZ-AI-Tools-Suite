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

/** The programs of `rows` that `roots` started, directly or through other programs of `rows` (a program is never its own). */
export function descendantsOf(roots: ProcInfo[], rows: ProcInfo[]): ProcInfo[] {
  const ids = new Set(roots.map((p) => p.pid))
  const found: ProcInfo[] = []
  for (let grew = true; grew; ) {
    grew = false
    for (const p of rows) {
      if (ids.has(p.pid) || !ids.has(p.ppid)) continue
      ids.add(p.pid)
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
export function targetUsable(t: { dir: string; managed: boolean }): boolean {
  return usableDir(t.dir, t.managed ? MANAGED_MIN_DEPTH : 1)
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
  for (let grew = true; grew; ) {
    grew = false
    for (const p of procs) {
      if (own.has(p.pid) || keep.has(p.pid) || !own.has(p.ppid)) continue
      own.add(p.pid)
      grew = true
    }
  }
  return procs.filter((p) => !own.has(p.pid) && !sameFile(p.path, self.exe))
}

/**
 * Hands each program to the app it belongs to. A launcher-installed app owns every program under its folder; an
 * install made outside the launcher owns only its own program file and what that started from inside its folder
 * ("anything under the folder" could be half of Program Files). An app whose folder lies inside another's (a nested
 * install) gets the programs of the deepest folder only. Targets whose folder is too broad get nothing.
 */
export function assignProcesses(procs: ProcInfo[], targets: RunTarget[]): Map<string, ProcInfo[]> {
  const owner = new Map<number, string>()
  const ordered = targets.filter(targetUsable).sort((a, b) => norm(b.dir).length - norm(a.dir).length)
  for (const t of ordered) {
    let ids: Set<number>
    if (t.managed) {
      ids = new Set(procs.filter((p) => insideDir(p.path, t.dir)).map((p) => p.pid))
    } else {
      const exe = t.exe
      if (!exe) continue
      const roots = procs.filter((p) => sameFile(p.path, exe))
      const inFolder = procs.filter((p) => insideDir(p.path, t.dir))
      ids = new Set([...roots, ...descendantsOf(roots, inFolder)].map((p) => p.pid))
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

/** The port after `--port` / `--port=` / `-Port` in a command line, or null. */
export function portFromCommandLine(cmd: string): number | null {
  const m = /(?:^|\s)(?:--port|-port)(?:=|\s+)"?(\d{1,5})"?(?=\s|$)/i.exec(cmd)
  if (!m) return null
  const port = Number(m[1])
  return port >= 1 && port <= 65535 ? port : null
}

/** The tray program of a browser app: rulz_tray.py, which starts the server and names its port. */
export function isTray(p: ProcInfo): boolean {
  return /rulz_tray\.py/i.test(p.cmd)
}

/**
 * The port named on the command line of the app's tray program or of its server. The server is the tray's own child;
 * without a tray (started with --console) it is a program that nothing else in the folder started. No other program of
 * the folder is asked: a training run or a helper may carry a --port of its own that is not the page's.
 */
export function portFromProcesses(procs: ProcInfo[]): number | null {
  const own = procs.filter((p) => !p.outside)
  const ids = new Set(own.map((p) => p.pid))
  const trays = own.filter(isTray)
  const trayIds = new Set(trays.map((p) => p.pid))
  const servers = trays.length ? own.filter((p) => trayIds.has(p.ppid) && !trayIds.has(p.pid)) : own.filter((p) => !ids.has(p.ppid))
  for (const p of [...trays, ...servers]) {
    const port = portFromCommandLine(p.cmd)
    if (port) return port
  }
  return null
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

/** What GET /_rulz/status answered: the status code, whether the body was a JSON object, and the work it names (null: idle). */
export interface StatusAnswer {
  status: number
  json: boolean
  busy: string | null
}

/** Reads a status answer's body: JSON or not, and the busy text. */
export function readStatusAnswer(status: number, body: string): StatusAnswer {
  let json = false
  try {
    const o = JSON.parse(body) as unknown
    json = !!o && typeof o === 'object' && !Array.isArray(o)
  } catch {
    json = false
  }
  return { status, json, busy: json ? parseBusy(body) : null }
}

/** The status page is a real one: 200 and a JSON object. Only then is a port that was merely guessed taken for the app's. */
export function statusPageAnswers(answer: StatusAnswer | null): boolean {
  return !!answer && answer.status === 200 && answer.json
}

/**
 * What the status answer says about work going on. On a port named on the command line, an app without the route (a
 * 404, or a page that is not JSON) is simply idle, as the tray's Quit reads it. On a guessed port the same answer may
 * be another program's, so it says nothing: unknown, and the Stop question warns that a running job would end.
 */
export function busyFromStatus(answer: StatusAnswer | null, fromCommandLine: boolean): { busy: string | null; unknown: boolean } {
  if (!answer) return { busy: null, unknown: true }
  if (statusPageAnswers(answer)) return { busy: answer.busy, unknown: false }
  const noRoute = answer.status === 404 || (answer.status === 200 && !answer.json)
  return { busy: null, unknown: !(fromCommandLine && noRoute) }
}

// ---------- Stop ----------

export type StopKind = 'browser' | 'window'

export function stopKind(app: CatalogApp): StopKind {
  return app.webui ? 'browser' : 'window'
}

/** Programs of the list whose parent is not in it: the ones that were started from outside the app's folder. */
export function rootProcesses(procs: ProcInfo[]): ProcInfo[] {
  const ids = new Set(procs.map((p) => p.pid))
  return procs.filter((p) => !ids.has(p.ppid))
}

/**
 * The processes a stop of one app works on, taken from the programs found running from its folder (never one from
 * outside it, and never with taskkill /T, which would follow the process tree out of the folder). A browser app, and
 * a Force stop, end every program of the folder one by one (the tray first, so it cannot start the server again):
 * the server and anything it started there, such as a training run. A window app is first asked to close through
 * the programs that own a window (without one, through the roots, which will refuse: the wait runs out and Force
 * stop is offered).
 */
export function stopTargets(kind: StopKind, procs: ProcInfo[], force: boolean): { close: number[]; kill: number[] } {
  const own = procs.filter((p) => !p.outside)
  if (kind === 'browser' || force) {
    const trays = own.filter(isTray)
    return { close: [], kill: [...trays, ...own.filter((p) => !trays.includes(p))].map((p) => p.pid) }
  }
  const windowed = own.filter((p) => p.window)
  return { close: (windowed.length ? windowed : rootProcesses(own)).map((p) => p.pid), kill: [] }
}

/** The very program that was listed: same id, same program file, same start time (an id is handed out again after a program ends). */
export function sameProcess(a: ProcInfo, b: ProcInfo): boolean {
  return a.pid === b.pid && sameFile(a.path, b.path) && a.created === b.created
}

/** Of the planned ids, the ones that are still the same program in a fresh listing: the only ones that may be ended. */
export function stillThere(planned: number[], before: ProcInfo[], fresh: ProcInfo[]): number[] {
  return planned.filter((pid) => {
    const was = before.find((p) => p.pid === pid)
    const now = fresh.find((p) => p.pid === pid)
    return !!was && !!now && sameProcess(was, now)
  })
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
