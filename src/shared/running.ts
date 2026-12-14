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
    let o: { p?: unknown; q?: unknown; x?: unknown; c?: unknown; w?: unknown }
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
      window: o.w === 1 || o.w === true
    })
  }
  return list
}

function norm(path: string): string {
  return path.replace(/\//g, '\\').replace(/\\+$/, '').toLowerCase()
}

/** A folder worth looking in: not a drive root, so no app "runs from" half the PC. */
export function usableDir(dir: string | null | undefined): dir is string {
  if (!dir) return false
  const d = norm(dir)
  return /^[a-z]:\\.+/.test(d) || /^\\\\[^\\]+\\[^\\]+\\.+/.test(d)
}

/** True when `path` is a file inside `dir` (or deeper). Case and slash direction do not matter. */
export function insideDir(path: string, dir: string): boolean {
  return norm(path).startsWith(norm(dir) + '\\')
}

/**
 * Hands each program to the app whose folder it runs from. An app whose folder lies inside another's (a nested
 * install) gets the programs of the deepest folder only.
 */
export function assignProcesses(procs: ProcInfo[], apps: { id: string; dir: string }[]): Map<string, ProcInfo[]> {
  const by = new Map<string, ProcInfo[]>()
  const ordered = [...apps].sort((a, b) => norm(b.dir).length - norm(a.dir).length)
  for (const p of procs) {
    const owner = ordered.find((a) => insideDir(p.path, a.dir))
    if (!owner) continue
    const list = by.get(owner.id)
    if (list) list.push(p)
    else by.set(owner.id, [p])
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

/** The tray program of a browser app (rulz_tray.py) names the port of its server; any program of the app that names one will do. */
export function portFromProcesses(procs: ProcInfo[]): number | null {
  const tray = procs.filter((p) => /rulz_tray\.py/i.test(p.cmd))
  for (const p of [...tray, ...procs.filter((p) => !tray.includes(p))]) {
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
 * The processes a stop of one app works on, taken from the programs found running from its folder. A browser app is
 * stopped like its tray's Quit does it: the tray program and everything it started (taskkill /T /F); without a tray
 * (started with --console) the programs that nothing else in the folder started. A window app is closed through its
 * windows; Force stop takes the same roots as a browser app.
 */
export function stopTargets(kind: StopKind, procs: ProcInfo[], force: boolean): { close: number[]; kill: number[] } {
  const roots = rootProcesses(procs)
  const trays = procs.filter((p) => /rulz_tray\.py/i.test(p.cmd))
  const kill = (trays.length ? trays : roots).map((p) => p.pid)
  if (kind === 'browser' || force) return { close: [], kill }
  // A clean close is asked of the programs that own a window; without one, of the roots (which will refuse: the
  // wait runs out and Force stop is offered).
  const windowed = procs.filter((p) => p.window)
  return { close: (windowed.length ? windowed : roots).map((p) => p.pid), kill: [] }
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
      ? `${app.name} and its tray icon are closed.`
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
