// Remembers the shells this app starts for background commands and "Run my app", and the desktop apps it tries
// out, so the ones left behind when the app crashes (or is killed) are stopped the next time it starts.
import { execFile, spawn, spawnSync } from 'node:child_process'
import { existsSync, promises as fs } from 'node:fs'
import { join } from 'node:path'
import { readJson, writeJsonAtomic } from '../util/jsonFile'

/**
 * Windows PowerShell by its full path: for a bare name Windows looks in the folder the command runs
 * in first, so a powershell.exe in the project would be started instead.
 */
export function windowsPowerShell(): string {
  const exe = join(process.env.SystemRoot || process.env.windir || 'C:\\Windows', 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe')
  return existsSync(exe) ? exe : 'powershell.exe'
}

/** Running PowerShell processes: PID → when the process started (ms since 1970). */
export type ShellList = Map<number, number>

interface Recorded {
  pid: number
  /** When it was recorded, just after it started. Missing in records written before 0.19.0. */
  at?: number
  /** A desktop app that was tried out (since 0.41.0): the program file it runs. Missing: a PowerShell. */
  program?: string
}

/**
 * A recorded shell is the same process when one with its PID started at about the time it was
 * recorded; Windows reuses PIDs, so a PowerShell window the owner opened since may have it now.
 */
const START_SLACK_MS = 10_000
function sameProcess(r: Recorded, started: number | undefined): boolean {
  if (started === undefined) return false
  if (r.at === undefined) return true
  return started >= r.at - START_SLACK_MS && started <= r.at + 2000
}

/** Reads `<pid> <start ms>` lines (the query in runningShells). */
export function parseShellList(out: string): ShellList {
  const list: ShellList = new Map()
  for (const line of out.split(/\r?\n/)) {
    const m = /^(\d+) (\d+)$/.exec(line.trim())
    if (m) list.set(Number(m[1]), Number(m[2]))
  }
  return list
}

function runningShells(): Promise<ShellList> {
  if (process.platform !== 'win32') return Promise.resolve(new Map())
  const script =
    `Get-CimInstance Win32_Process -Filter "Name='powershell.exe' OR Name='pwsh.exe'" | ` +
    `ForEach-Object { '{0} {1}' -f $_.ProcessId, ([DateTimeOffset]$_.CreationDate).ToUnixTimeMilliseconds() }`
  return new Promise((resolve) =>
    execFile(windowsPowerShell(), ['-NoProfile', '-NonInteractive', '-Command', script], { windowsHide: true, timeout: 20_000 }, (_err, stdout) =>
      resolve(parseShellList(String(stdout ?? '')))
    )
  )
}

/** A running program, as the system lists it. */
export interface ProcessInfo {
  pid: number
  ppid: number
  /** When it started (ms since 1970). */
  started: number
  /** The program file; '' when the system doesn't say (it belongs to another user, say). */
  program: string
  /** Its command line; '' when the system doesn't say. */
  command: string
  /** Linux: it was started with the variable the caller asked about. */
  marked?: boolean
}

/** Reads `<pid> TAB <parent> TAB <start ms> TAB <program> TAB <command line>` lines (the query in listProcesses). */
export function parseProcessList(out: string): ProcessInfo[] {
  return out.split(/\r?\n/).flatMap((line) => {
    const m = /^(\d+)\t(\d+)\t(\d+)\t([^\t]*)\t(.*)$/.exec(line)
    return m ? [{ pid: Number(m[1]), ppid: Number(m[2]), started: Number(m[3]), program: m[4], command: m[5].trim() }] : []
  })
}

/** Everything running on this computer, or null when that can't be found out. `mark`: a NAME=value to look for in their variables (Linux only). */
export async function listProcesses(mark?: string): Promise<ProcessInfo[] | null> {
  if (process.platform === 'linux') return listLinux(mark)
  if (process.platform !== 'win32') return null
  const script =
    `[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; ` +
    `Get-CimInstance Win32_Process -Property ProcessId,ParentProcessId,CreationDate,ExecutablePath,CommandLine | Where-Object { $_.CreationDate } | ` +
    `ForEach-Object { "{0}\`t{1}\`t{2}\`t{3}\`t{4}" -f $_.ProcessId, $_.ParentProcessId, ([DateTimeOffset]$_.CreationDate).ToUnixTimeMilliseconds(), $_.ExecutablePath, ($_.CommandLine -replace '[\\r\\n\\t]+', ' ') }`
  const out = await powershell(script)
  const list = parseProcessList(out)
  // This program is always in a list that worked.
  return list.some((p) => p.pid === process.pid) ? list : null
}

function powershell(script: string): Promise<string> {
  return new Promise((resolve) =>
    execFile(windowsPowerShell(), ['-NoProfile', '-NonInteractive', '-Command', script], { windowsHide: true, timeout: 20_000, maxBuffer: 32 * 1024 * 1024 }, (_err, stdout) => resolve(String(stdout ?? '')))
  )
}

/** When this computer started (ms); read once, so two lists give a process the same start time. */
let bootTime: Promise<number> | undefined

async function listLinux(mark?: string): Promise<ProcessInfo[] | null> {
  bootTime ??= fs.readFile('/proc/stat', 'utf8').then((s) => Number(/^btime (\d+)/m.exec(s)?.[1] ?? 0) * 1000, () => 0)
  const boot = await bootTime
  const names = await fs.readdir('/proc').catch((): string[] => [])
  const read = async (pid: string): Promise<ProcessInfo | null> => {
    const stat = await linuxStat(pid)
    if (!stat) return null
    const [program, command, env] = await Promise.all([
      fs.readlink(`/proc/${pid}/exe`).catch(() => ''),
      fs.readFile(`/proc/${pid}/cmdline`, 'utf8').catch(() => ''),
      mark ? fs.readFile(`/proc/${pid}/environ`, 'utf8').catch(() => '') : ''
    ])
    return { pid: Number(pid), ppid: stat.ppid, started: boot + stat.ticks * 10, program, command: command.split('\0').join(' ').trim(), ...(mark && env.split('\0').includes(mark) ? { marked: true } : {}) }
  }
  const list = (await Promise.all(names.filter((n) => /^\d+$/.test(n)).map(read))).filter((p) => p !== null)
  return list.length ? list : null
}

/** The parent and start (in ticks since the computer started) of a Linux process that hasn't ended. */
async function linuxStat(pid: number | string): Promise<{ ppid: number; ticks: number } | null> {
  const stat = await fs.readFile(`/proc/${pid}/stat`, 'utf8').catch(() => '')
  // The name in brackets may hold spaces and brackets of its own.
  const f = stat.slice(stat.lastIndexOf(')') + 2).split(' ')
  return f.length < 20 || f[0] === 'Z' || f[0] === 'X' ? null : { ppid: Number(f[1]), ticks: Number(f[19]) }
}

/** Two start times of one process, read at different times or in different ways, are at most this far apart. */
const SAME_START_MS = 500

/** A process known to belong to something this app started. `ended`: when it was first seen to be gone. */
export interface KnownProcess {
  pid: number
  started: number
  ended?: number
}

/**
 * The processes of `list` that belong to what this app started: the known ones, the ones `isOurs` says yes to, and
 * whatever those started, also when the one in between is gone. A process id is never enough: ids are reused, so the
 * start times must fit too.
 */
export function ownProcesses(list: ProcessInfo[], known: KnownProcess[], isOurs: (p: ProcessInfo) => boolean = () => false): ProcessInfo[] {
  const byPid = new Map(list.map((p) => [p.pid, p]))
  const verdicts = new Map<number, boolean>()
  const ours = (p: ProcessInfo): boolean => {
    const before = verdicts.get(p.pid)
    if (before !== undefined) return before
    verdicts.set(p.pid, false) // while it is worked out: ends a circle
    const parent = byPid.get(p.ppid)
    const yes =
      known.some((k) => k.pid === p.pid && Math.abs(k.started - p.started) <= SAME_START_MS) ||
      isOurs(p) ||
      // A "parent" that started after it only has its real parent's old id.
      (parent && parent !== p && parent.started <= p.started + SAME_START_MS
        ? ours(parent)
        : known.some((k) => k.pid === p.ppid && k.started <= p.started + SAME_START_MS && (k.ended === undefined || p.started <= k.ended)))
    verdicts.set(p.pid, yes)
    return yes
  }
  return list.filter((p) => p.pid > 1 && p.pid !== process.pid && ours(p))
}

/** Ends exactly these processes. Each one's start time is checked once more, so an id that was reused since the list was made is left alone. */
export async function killProcesses(list: Pick<ProcessInfo, 'pid' | 'started'>[]): Promise<void> {
  if (!list.length) return
  if (process.platform === 'win32') return void (await powershell(killScript(list)))
  const boot = (await bootTime) ?? 0
  await Promise.all(
    list.map(async (p) => {
      const stat = await linuxStat(p.pid)
      if (!stat || Math.abs(boot + stat.ticks * 10 - p.started) > SAME_START_MS) return
      try {
        process.kill(p.pid, 'SIGKILL')
      } catch {
        // it just ended
      }
    })
  )
}

/** PowerShell that ends processes by id and start time. Opening the process first keeps its id from being reused in between. */
export function killScript(list: Pick<ProcessInfo, 'pid' | 'started'>[]): string {
  const pairs = list.map((p) => `${Math.trunc(p.pid)}:${Math.trunc(p.started)}`).join(',')
  return (
    `foreach ($e in '${pairs}'.Split(',')) { $a = $e.Split(':'); try { $p = [System.Diagnostics.Process]::GetProcessById([int]$a[0]); $h = $p.Handle; ` +
    `if ([Math]::Abs(([DateTimeOffset]$p.StartTime).ToUnixTimeMilliseconds() - [long]$a[1]) -le ${SAME_START_MS}) { $p.Kill() } } catch { } }`
  )
}

/** Whether two paths name the same program file (Windows ignores case). */
export function sameProgram(a: string, b: string): boolean {
  const norm = (p: string): string => (process.platform === 'win32' ? p.replace(/^\\\\\?\\/, '').replace(/\//g, '\\').toLowerCase() : p)
  return a !== '' && norm(a) === norm(b)
}

function toRecords(value: unknown): Recorded[] {
  if (!Array.isArray(value)) return []
  return value.flatMap((v): Recorded[] => {
    if (typeof v === 'number') return [{ pid: v }]
    if (v && typeof v === 'object' && typeof (v as Recorded).pid === 'number') {
      const { pid, at, program } = v as Recorded
      // A tried-out app without a time or with a broken path is never touched: it can't be told from the owner's own copy.
      if (program !== undefined) return typeof program === 'string' && program && typeof at === 'number' ? [{ pid, at, program }] : []
      return [{ pid, ...(typeof at === 'number' ? { at } : {}) }]
    }
    return []
  })
}

export class ChildPids {
  private file: string | null = null
  private pids = new Map<number, { at: number; program?: string }>()

  /**
   * Starts recording to `file`, first stopping the shells (and what they started) recorded there by
   * an earlier run that didn't get to stop them. Only PIDs that still belong to a PowerShell process
   * started when the PID was recorded are touched, so a PID Windows has since given to another
   * program, or to another PowerShell, is left alone. A tried-out desktop app is stopped the same way,
   * with what it started, and only when its program file is the recorded one as well.
   */
  async init(
    file: string,
    kill: (pid: number) => void = killTreeSync,
    shells: () => ShellList | Promise<ShellList> = runningShells,
    processes: () => Promise<ProcessInfo[] | null> = listProcesses,
    killApps: (list: ProcessInfo[]) => Promise<void> = killProcesses
  ): Promise<number[]> {
    const all = toRecords(await readJson<unknown>(file, []).catch((): unknown => []))
    const left = all.filter((r) => r.program === undefined)
    const apps = all.filter((r) => r.program !== undefined)
    const live = left.length ? await shells() : new Map<number, number>()
    const killed = left.filter((r) => sameProcess(r, live.get(r.pid))).map((r) => r.pid)
    for (const pid of killed) kill(pid)
    if (apps.length) {
      const listed = await processes().catch(() => null)
      // Not found out this time: the record is kept, so the next start tries again.
      if (!listed) for (const r of apps) if (!this.pids.has(r.pid)) this.pids.set(r.pid, { at: r.at ?? 0, program: r.program })
      const running = listed ?? []
      const found = running.filter((p) => apps.some((r) => r.pid === p.pid && sameProcess(r, p.started) && sameProgram(p.program, r.program ?? '')))
      if (found.length) await killApps(ownProcesses(running, found)).catch(() => undefined)
      killed.push(...found.map((p) => p.pid))
    }
    this.file = file
    await this.save()
    return killed
  }

  add(pid: number | undefined): void {
    if (!pid) return
    this.pids.set(pid, { at: Date.now() })
    void this.save()
  }

  /** Records a desktop app that is being tried out. `program`: the file it runs; `started`: its start time, once the system has said it. */
  addApp(pid: number | undefined, program: string, started = Date.now()): void {
    if (!pid || !program) return
    this.pids.set(pid, { at: started, program })
    void this.save()
  }

  remove(pid: number | undefined): void {
    if (!pid || !this.pids.delete(pid)) return
    void this.save()
  }

  private save(): Promise<void> {
    if (!this.file) return Promise.resolve()
    return writeJsonAtomic(this.file, [...this.pids].map(([pid, r]) => ({ pid, ...r }))).catch(() => undefined)
  }
}

function killTreeSync(pid: number): void {
  if (process.platform === 'win32') spawnSync('taskkill', ['/pid', String(pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' })
  else spawn('kill', ['-9', String(pid)], { stdio: 'ignore' }).on('error', () => undefined)
}

/** The app's one record (set up in main; without init, as in tests, nothing is written). */
export const childPids = new ChildPids()
