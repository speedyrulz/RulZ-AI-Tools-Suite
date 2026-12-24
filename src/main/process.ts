import { execFile, spawn, type ChildProcess, type ExecFileException } from 'node:child_process'
import { existsSync } from 'node:fs'
import { get as httpGet } from 'node:http'
import { isAbsolute, join } from 'node:path'
import { StringDecoder } from 'node:string_decoder'
import {
  descendantsOf,
  gpuErrorText,
  insideDir,
  parseActLines,
  parseNvidiaCsv,
  parseProcessLines,
  parseTrayLines,
  programNames,
  PROBE_TIMEOUT_MS,
  readStatusAnswer,
  usableDir,
  type ActItem,
  type ActOutcome,
  type ProcInfo,
  type ProcLink,
  type StatusAnswer,
  type TrayNames,
  type TraySignal,
  type TrayState
} from '@shared/running'
import type { GpuStatus } from '@shared/types'
import { KeptPowerShell } from './keptPowerShell'

/** Quotes one argument the way CommandLineToArgvW (and so most Windows programs) reads it back. */
export function quoteArg(arg: string): string {
  if (arg && !/[\s"]/.test(arg)) return arg
  return `"${arg.replace(/(\\*)"/g, '$1$1\\"').replace(/(\\+)$/, '$1$1')}"`
}

/**
 * Quotes one argument for a command line that cmd.exe reads first (a .bat or .cmd): besides spaces, its own special
 * characters and separators need quotes, or "D:\R&D\run.bat" runs "D:\R" and then "D\run.bat", and "D:\a,b\run.bat"
 * runs "D:\a". (A %NAME% is replaced even inside quotes; installFolder refuses folders with one.)
 */
export function quoteCmdArg(arg: string): string {
  return /[&|<>^(),;=]/.test(arg) && !/[\s"]/.test(arg) ? `"${arg.replace(/(\\+)$/, '$1$1')}"` : quoteArg(arg)
}

function isBatch(path: string): boolean {
  return /\.(bat|cmd)$/i.test(path)
}

/** A program path from the catalog: relative paths (or bare names of files in `cwd`) resolve in `cwd`. */
export function resolveProgram(program: string, cwd: string): string {
  if (isAbsolute(program)) return program
  // Only a program file counts: a bare "winget" must not match a folder of that name in cwd.
  if (/[\\/]/.test(program) || (/\.(exe|bat|cmd)$/i.test(program) && existsSync(join(cwd, program)))) {
    return join(cwd, program)
  }
  return program
}

/** spawn() arguments that run `program` (a .bat/.cmd goes through cmd.exe, with its quoting rules). */
export function spawnArgs(program: string, args: string[]): { file: string; args: string[]; verbatim: boolean } {
  if (!isBatch(program)) return { file: program, args, verbatim: false }
  // cmd /s /c "<line>" strips the outer quotes and runs <line> as typed.
  const line = [program, ...args].map(quoteCmdArg).join(' ')
  return { file: process.env.ComSpec || 'cmd.exe', args: ['/d', '/s', '/c', `"${line}"`], verbatim: true }
}

export interface RunOptions {
  cwd: string
  env?: NodeJS.ProcessEnv
  signal?: AbortSignal
  onLine?: (line: string) => void
  /**
   * A setup program or uninstaller: arguments are passed exactly as given (NSIS reads /D="C: b" itself) and
   * output isn't captured (electron-builder's NSIS setup crashes when its output is redirected).
   */
  gui?: boolean
}

/**
 * Turns a stream's chunks into lines (\n, \r\n, or a lone \r as progress bars use), blank ones skipped. The decoder
 * keeps a character whose bytes are split across two chunks whole; `end` passes on the line left without a break.
 */
export function lineSplitter(onLine?: (line: string) => void): { write: (chunk: Buffer) => void; end: () => void } {
  const decoder = new StringDecoder('utf8')
  let rest = ''
  const take = (text: string, last: boolean): void => {
    const parts = (rest + text).split(/\r\n|\r|\n/)
    rest = last ? '' : (parts.pop() ?? '')
    for (const p of parts) if (p.trim()) onLine?.(p)
  }
  return { write: (chunk) => take(decoder.write(chunk), false), end: () => take(decoder.end(), true) }
}

/** Runs a command to completion, streaming its output line by line. Resolves with the exit code. */
export function runCommand(run: string[], opts: RunOptions): Promise<number> {
  const program = resolveProgram(run[0], opts.cwd)
  const { file, args, verbatim } = opts.gui
    ? { file: program, args: run.slice(1), verbatim: true }
    : spawnArgs(program, run.slice(1))
  return new Promise((resolve, reject) => {
    if (opts.signal?.aborted) return reject(new Error('Cancelled'))
    let child: ChildProcess
    try {
      child = spawn(file, args, {
        cwd: opts.cwd,
        env: { ...process.env, PYTHONUNBUFFERED: '1', PYTHONIOENCODING: 'utf-8', ...opts.env },
        stdio: opts.gui ? 'ignore' : ['ignore', 'pipe', 'pipe'],
        windowsHide: !opts.gui,
        windowsVerbatimArguments: verbatim,
        // Verbatim arguments include argv[0], so the program path needs its quotes here.
        ...(opts.gui ? { argv0: quoteArg(file) } : {})
      })
    } catch (e) {
      return reject(e)
    }
    const onAbort = (): void => killTree(child.pid)
    opts.signal?.addEventListener('abort', onAbort, { once: true })

    const out = lineSplitter(opts.onLine)
    const err = lineSplitter(opts.onLine)
    child.stdout?.on('data', out.write)
    child.stderr?.on('data', err.write)
    child.on('error', (e) => {
      opts.signal?.removeEventListener('abort', onAbort)
      reject(new Error(`Couldn't run ${run[0]}: ${e.message}`))
    })
    child.on('close', (code) => {
      // The last line often has no line break (a final error message); it counts too.
      out.end()
      err.end()
      opts.signal?.removeEventListener('abort', onAbort)
      if (opts.signal?.aborted) reject(new Error('Cancelled'))
      else resolve(code ?? 1)
    })
  })
}

/** Why a command gave no answer: how it ended and the end of what it wrote. Not err.message, which holds the whole script. */
function failureText(err: ExecFileException, timeoutMs: number, stdout: string, stderr: string): string {
  // (a crash of a Windows program is a number such as 0xC0000142, which nobody knows in decimal)
  const code = typeof err.code === 'number' && err.code > 0xffff ? `0x${err.code.toString(16).toUpperCase()}` : err.code
  const how = err.killed ? `ended after its limit of ${timeoutMs} ms` : typeof err.code === 'number' ? `exit code ${code}` : `${code ?? err.signal ?? 'unknown error'}`
  const tail = (name: string, text: string): string => `${name}: ${text.trim().slice(-2000) || '(empty)'}`
  return `${how}; ${tail('stderr', stderr)}; ${tail('stdout', stdout)}`
}

/**
 * Runs a short command and returns its trimmed stdout, or null if it fails or isn't found. A command that wrote nothing
 * there gives its stderr instead (some print their version to it); `stdoutOnly` when an empty answer means something.
 * `failed` is told why there is no answer.
 */
export function capture(
  file: string, args: string[], timeoutMs = 8000, env?: Record<string, string>, stdoutOnly = false, failed?: (why: string) => void
): Promise<string | null> {
  return new Promise((resolve) => {
    const options = { timeout: timeoutMs, windowsHide: true, ...(env ? { env: { ...process.env, ...env } } : {}) }
    execFile(file, args, options, (err, stdout, stderr) => {
      if (err) {
        failed?.(failureText(err, timeoutMs, String(stdout), String(stderr)))
        resolve(null)
      } else resolve((stdout || (stdoutOnly ? '' : stderr)).toString().trim())
    })
  })
}

/**
 * How long PowerShell may take to list a process tree. A cold PowerShell start on a busy PC (or CI runner) has taken
 * more than 8 s, and a tree that could not be listed counts as not ended: the Maintenance check then called a Python
 * probe stuck that had been ended.
 */
export const TREE_LIST_TIMEOUT_MS = 20_000

/** Every process of this PC, one "id,parent id,start time" per line. */
const TREE_LIST_SCRIPT =
  "$ErrorActionPreference = 'Stop'; foreach ($r in (Get-CimInstance Win32_Process)) { '{0},{1},{2}' -f $r.ProcessId, $r.ParentProcessId, " +
  "$(if ($r.CreationDate) { $r.CreationDate.ToUniversalTime().ToString('o') } else { '' }) }"

/** The rows of TREE_LIST_SCRIPT's output; null when there are none or a line is not one of ours (then nothing is known). */
export function parseTreeRows(out: string): ProcLink[] | null {
  const rows: ProcLink[] = []
  for (const raw of out.split(/\r?\n/)) {
    const line = raw.trim()
    if (!line) continue
    const m = /^(\d+),(\d+),(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{7}Z)?$/.exec(line)
    if (!m) return null
    rows.push({ pid: Number(m[1]), ppid: Number(m[2]), created: m[3] ?? '' })
  }
  return rows.length ? rows : null
}

/** One process of the PC with its file name ("RulZ Studio.exe"), whoever it belongs to. */
export interface NamedProc extends ProcLink {
  name: string
}

/** As TREE_LIST_SCRIPT, with the file name as the last value (a name may hold a comma). */
const NAMED_LIST_SCRIPT =
  "$ErrorActionPreference = 'Stop'; foreach ($r in (Get-CimInstance Win32_Process)) { '{0},{1},{2},{3}' -f $r.ProcessId, $r.ParentProcessId, " +
  "$(if ($r.CreationDate) { $r.CreationDate.ToUniversalTime().ToString('o') } else { '' }), $r.Name }"

/** The rows of NAMED_LIST_SCRIPT's output; null when there are none or a line is not one of ours (then nothing is known). */
export function parseNamedRows(out: string): NamedProc[] | null {
  const rows: NamedProc[] = []
  for (const raw of out.split(/\r?\n/)) {
    const line = raw.trim()
    if (!line) continue
    const m = /^(\d+),(\d+),(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{7}Z)?,(.+)$/.exec(line)
    if (!m) return null
    rows.push({ pid: Number(m[1]), ppid: Number(m[2]), created: m[3] ?? '', name: m[4] })
  }
  return rows.length ? rows : null
}

/** Every process of this PC with its file name; null when they could not be listed. */
export async function listEveryProcess(): Promise<NamedProc[] | null> {
  if (process.platform !== 'win32') return null
  const out = await powershell(NAMED_LIST_SCRIPT, TREE_LIST_TIMEOUT_MS)
  return out === null ? null : parseNamedRows(out)
}

/** Every process of this PC; null when they could not be listed (also when WMI fails). */
export function listTreeRows(): Promise<ProcLink[] | null> {
  return new Promise((resolve) => {
    execFile('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', TREE_LIST_SCRIPT], { windowsHide: true, timeout: TREE_LIST_TIMEOUT_MS }, (err, stdout) => {
      resolve(err ? null : parseTreeRows(String(stdout)))
    })
  })
}

/**
 * The process ids below `pid` (children, grandchildren...) in a listing made before the tree is ended.
 *
 * The parent id alone does not make a child: Windows hands out the id of an ended process again, often at once, and a
 * program keeps its parent's id after that parent has ended. Going by the id alone, killTreeAndWait now and then waited
 * for programs that had nothing to do with the tree, and said that a process it had ended was still there. Measured on
 * GitHub's Windows runners (2026-12-22): 2 of 582 runs, where PING.EXE or its conhost.exe got the id of the ended parent of
 * the PC's own csrss.exe and winlogon.exe; every real child was gone within 1 ms of taskkill's end. So a program that
 * started before the one that holds its parent's id is no child (see startedBy); `taskkill /t` leaves it alone too. A start
 * time that is not known proves nothing: that program counts.
 */
export function pidsBelow(rows: ProcLink[], pid: number): number[] {
  const root = rows.find((r) => r.pid === pid) ?? { pid, ppid: 0, created: '' }
  return descendantsOf([root], rows).map((r) => r.pid)
}

/** Whether a process has this id now (it can be a later one than the one meant: Windows uses ids again). */
export function pidAlive(pid: number): boolean {
  try {
    process.kill(pid, 0)
    return true
  } catch (e) {
    return (e as NodeJS.ErrnoException).code === 'EPERM'
  }
}

/**
 * Ends a process tree and waits for taskkill to finish. Resolves true when the process is gone afterwards (checked by
 * asking the system, up to `waitMs`), false when it is still there or taskkill failed.
 */
export async function killTreeAndWait(
  pid: number | undefined,
  waitMs = 2000,
  list: () => Promise<ProcLink[] | null> = listTreeRows
): Promise<boolean> {
  if (!pid) return true
  // Read the tree first: afterwards the links between a child and its parent are gone. A tree that can't be listed is not
  // proven gone, so it counts as not ended when anything of it could still be running.
  const rows = await list()
  const kids = rows && pidsBelow(rows, pid)
  const tree = await killOne(pid, waitMs)
  if (!tree) return false
  if (kids === null) return false
  const start = Date.now()
  for (;;) {
    if (!kids.some(pidAlive)) return true
    if (Date.now() - start >= waitMs) return false
    await new Promise((r) => setTimeout(r, 50))
  }
}

function killOne(pid: number, waitMs: number): Promise<boolean> {
  return new Promise((resolve) => {
    execFile('taskkill', ['/pid', String(pid), '/t', '/f'], { windowsHide: true, timeout: 5000 }, (err, stdout, stderr) => {
      // taskkill says which processes of the tree it could not end ("ERROR: ..."), and fails with 128 when the process is
      // already gone; any other failure, or an ERROR line, means something of the tree may still be running.
      const code = (err as (Error & { code?: unknown }) | null)?.code
      const reported = /ERROR/i.test(String(stdout) + String(stderr))
      const failed = (err !== null && code !== 128) || (reported && code !== 128)
      const start = Date.now()
      const look = (): void => {
        if (failed) return resolve(false)
        if (!pidAlive(pid)) return resolve(true)
        if (Date.now() - start >= waitMs) return resolve(false)
        setTimeout(look, 50)
      }
      look()
    })
  })
}

export function killTree(pid: number | undefined): void {
  if (!pid) return
  execFile('taskkill', ['/pid', String(pid), '/t', '/f'], { windowsHide: true }, () => undefined)
}

/**
 * Starts an app on its own (it keeps running after the launcher closes). Batch files get a console window. `env` is
 * added to the launcher's environment.
 */
export function launchDetached(target: string, args: string[], cwd: string, env?: Record<string, string>): ChildProcess {
  const { file, args: argv, verbatim } = spawnArgs(target, args)
  const child = spawn(file, argv, {
    cwd,
    env: env && Object.keys(env).length ? { ...process.env, ...env } : process.env,
    detached: true,
    stdio: 'ignore',
    windowsHide: false,
    windowsVerbatimArguments: verbatim
  })
  child.unref()
  return child
}

/**
 * Runs a PowerShell script and returns its trimmed output (null when it fails). The output is UTF-8: by default
 * PowerShell writes the console's code page, which turns "C:\Users\José" into "C:\Users\Jos?" (reg.exe does too).
 * `failed` is told why it failed.
 */
export function powershell(script: string, timeoutMs = 20000, env?: Record<string, string>, failed?: (why: string) => void): Promise<string | null> {
  return capture(
    'powershell.exe',
    ['-NoProfile', '-NonInteractive', '-Command', `[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; ${script}`],
    timeoutMs,
    env,
    false,
    failed
  )
}

/** The quote characters PowerShell reads as a single quote: ' and the typographic U+2018, U+2019, U+201A and U+201B. */
const PS_QUOTES = new RegExp(`['${String.fromCharCode(0x2018, 0x2019, 0x201a, 0x201b)}]`, 'g')

/**
 * A single-quoted PowerShell string. Each quote character is doubled, the typographic ones too: PowerShell ends the
 * string at one of those as it does at a plain '. (Text that came from outside should go in through the environment
 * instead, as the process listing does.)
 */
export function psString(text: string): string {
  return `'${text.replace(PS_QUOTES, (q) => q + q)}'`
}

/** Separates the machine and user PATH in refreshPath's PowerShell output. */
const PATH_SPLIT = '<<rulz-user-path>>'

/**
 * Reloads PATH from the registry, so tools installed while the launcher runs (winget, Python's installer)
 * are found without a restart. Entries only present in the current PATH are kept.
 */
export async function refreshPath(): Promise<void> {
  // GetValue expands %VARIABLES% in REG_EXPAND_SZ values, with this process's environment.
  const out = await powershell(
    "$m = (Get-Item 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Environment').GetValue('Path'); " +
      "$k = Get-Item 'HKCU:\\Environment' -ErrorAction SilentlyContinue; " +
      "$u = if ($k) { $k.GetValue('Path') } else { '' }; " +
      `"$m${PATH_SPLIT}$u"`
  )
  if (!out) return
  const [machine = '', user = ''] = out.split(PATH_SPLIT)
  const seen = new Set<string>()
  const merged: string[] = []
  for (const entry of [machine, user, process.env.PATH ?? ''].join(';').split(';')) {
    const e = entry.trim()
    if (!e || seen.has(e.toLowerCase())) continue
    seen.add(e.toLowerCase())
    merged.push(e)
  }
  process.env.PATH = merged.join(';')
}

/**
 * Programs running from inside an app's folder, whoever started them: the launcher only knows about the apps it
 * started since it opened, and "close on launch" means it often didn't. Empty when the list can't be read.
 */
export async function programsRunningFrom(dir: string): Promise<string[]> {
  const procs = await listProcessesIn([dir])
  return procs ? programNames(procs) : []
}

/** The listings wait for each other: two PowerShell + WMI runs at once would only slow both (and the PC) down. */
let listingGate: Promise<unknown> = Promise.resolve()

/**
 * The WQL LIKE pattern for the programs under one folder: \ and ' escaped, and the wildcards of LIKE itself ([ and %)
 * made harmless. It goes to the script in the environment, as data (see listingScript).
 */
export function likePattern(dir: string): string {
  const d = dir.replace(/\//g, '\\').replace(/\\+$/, '').replace(/[[%]/g, '_')
  return `${d.replace(/\\/g, '\\\\').replace(/'/g, "\\'")}\\\\%`
}

/**
 * The PowerShell script of listProcessesIn: one JSON line per program running from one of the folders. The script is
 * the same for every call: the folders arrive as JSON in the RULZ_DIRS environment variable ({"dirs": [LIKE patterns]})
 * and are read with ConvertFrom-Json, so no folder name is ever part of the script's text. With `detail` it also says
 * which programs show a window (only a Stop asks: it costs another look at the PC's programs).
 */
export function listingScript(detail: boolean): string {
  // Any error (a query that fails, a folder list that can't be read) ends the script with a non-zero exit: the listing
  // is then null, never an empty list that would read as "nothing runs".
  return `$ErrorActionPreference = 'Stop'; try { ${listingBody(detail)} } catch { [Console]::Error.WriteLine($_.Exception.Message); exit 1 }`
}

/** What listingScript runs, without what it does with an error (the kept PowerShell runs it too, see keepListing). */
function listingBody(detail: boolean): string {
  const query =
    "'SELECT ProcessId,ParentProcessId,ExecutablePath,CommandLine,CreationDate FROM Win32_Process WHERE ' + " +
    '(($dirs | ForEach-Object { "ExecutablePath LIKE \'$_\'" }) -join \' OR \')'
  // A program that ended between the two looks has no window flag; any other error fails the whole listing.
  const win = detail
    ? '$win = @{}; foreach ($r in $rows) { try { $p = Get-Process -Id ([int]$r.ProcessId) -ErrorAction Stop; ' +
      'if ($p.MainWindowHandle.ToInt64() -ne 0) { $win[[int]$p.Id] = 1 } } ' +
      'catch [Microsoft.PowerShell.Commands.ProcessCommandException] { } }; '
    : '$win = @{}; '
  return (
    '$dirs = @(($env:RULZ_DIRS | ConvertFrom-Json).dirs); ' +
    `$rows = @(Get-CimInstance -ErrorAction Stop -Query (${query})); ${win}` +
    'foreach ($r in $rows) { ConvertTo-Json -Compress @{ p = [int]$r.ProcessId; q = [int]$r.ParentProcessId; ' +
    "x = [string]$r.ExecutablePath; c = [string]$r.CommandLine; w = [int]$win.ContainsKey([int]$r.ProcessId); " +
    "d = $(if ($r.CreationDate) { $r.CreationDate.ToUniversalTime().ToString('o') } else { '' }) } }"
  )
}

/** The PowerShell that stays open for the regular looks at the running apps. */
const keptListing = new KeptPowerShell({ body: listingBody(false), variable: 'RULZ_DIRS' })

/**
 * On while the launcher's window can be seen, when it looks every few seconds: the plain listings then share one
 * PowerShell that stays open. Off (as at the start), each listing starts its own.
 */
export function keepListing(on: boolean): void {
  if (process.platform === 'win32') keptListing.keep(on)
}

/**
 * The programs running from inside any of the folders, with their parent, command line and start time: one look for
 * all of them (the apps' folders are told apart afterwards). With `detail` also whether they show a window. Null when
 * the list can't be read. One look at a time, in turn.
 */
export function listProcessesIn(dirs: string[], detail = false): Promise<ProcInfo[] | null> {
  if (process.platform !== 'win32') return Promise.resolve([])
  const usable = [...new Set(dirs.filter((d) => usableDir(d)))]
  if (!usable.length) return Promise.resolve([])
  const run = async (): Promise<ProcInfo[] | null> => {
    const asked = { dirs: usable.map(likePattern) }
    // A listing for a Stop (detail) always has a PowerShell of its own; so has one the kept PowerShell could not answer.
    const kept = detail ? 'unusable' : await keptListing.ask(asked)
    const out = kept !== 'unusable' ? kept.text : await powershell(listingScript(detail), 60_000, { RULZ_DIRS: JSON.stringify(asked) })
    if (out === null) return null
    // WQL LIKE is a superset (an underscore matches any one character): the exact test is made here.
    return parseProcessLines(out).filter((p) => usable.some((d) => insideDir(p.path, d)))
  }
  const turn = listingGate.then(run, run)
  listingGate = turn.catch(() => undefined)
  return turn
}

/**
 * How far the start time WMI gave (CreationDate) may be from .NET's Process.StartTime for the same process. Measured on
 * this PC over 12 processes: at most 0.0008 ms (both come from the same kernel FILETIME, 100 ns), so 2 ms is generous
 * and far below the time in which an id is handed out again.
 */
export const START_TIME_TOLERANCE_MS = 2

/**
 * The PowerShell script of actOnProcesses. The programs arrive as JSON in the RULZ_ACT environment variable
 * ({"items": [{pid, path, created, mode}]}), never in the script's text. Each is looked up as a process object; only
 * when its program file and start time are the ones that were listed is that same object ended (Kill) or asked to close
 * (CloseMainWindow). A program whose file or start time cannot be read is left alone (fail closed).
 */
export const ACT_SCRIPT =
  "$ErrorActionPreference = 'Stop'; try { " +
  '$items = @(($env:RULZ_ACT | ConvertFrom-Json).items); ' +
  'foreach ($i in $items) { $s = "error"; ' +
  'try { $p = Get-Process -Id ([int]$i.pid) -ErrorAction Stop; ' +
  '$path = $p.Path; $made = [string]$i.created; ' +
  'if (-not $path -or -not $made) { $s = "unverified" } else { ' +
  '$want = [datetime]::Parse($made, [Globalization.CultureInfo]::InvariantCulture, [Globalization.DateTimeStyles]::RoundtripKind).ToUniversalTime(); ' +
  '$got = $p.StartTime.ToUniversalTime(); ' +
  'if (($path -ine [string]$i.path) -or ([math]::Abs(($got - $want).TotalMilliseconds) -gt ' + START_TIME_TOLERANCE_MS + ')) { $s = "mismatch" } ' +
  'elseif ([string]$i.mode -eq "kill") { $p.Kill(); $s = "done" } ' +
  'elseif ($p.CloseMainWindow()) { $s = "done" } else { $s = "nowindow" } } } ' +
  'catch [Microsoft.PowerShell.Commands.ProcessCommandException] { $s = "gone" } ' +
  'catch { $s = "error" } ' +
  'ConvertTo-Json -Compress @{ p = [int]$i.pid; s = $s } } ' +
  '} catch { [Console]::Error.WriteLine($_.Exception.Message); exit 1 }'

/**
 * Ends programs, or asks them to close, by identity: one PowerShell run for the round. Each program is acted on only
 * if the process with that id still has the program file and start time it was listed with, and the action is made on
 * that same process object, so a program that took over a freed id is never touched. Null when the run itself failed
 * (then nothing is known to have happened); `log` is told why.
 */
export async function actOnProcesses(items: ActItem[], log: (line: string) => void = (line) => console.warn(line)): Promise<ActOutcome[] | null> {
  if (process.platform !== 'win32' || !items.length) return []
  const out = await powershell(ACT_SCRIPT, 60_000, { RULZ_ACT: JSON.stringify({ items }) }, (why) =>
    log(`PowerShell failed while ending programs: ${why}`)
  )
  if (out === null) return null
  // A program the script said nothing about was not acted on: an error, never a success.
  const said = parseActLines(out)
  return items.map((i) => said.find((o) => o.pid === i.pid) ?? { pid: i.pid, status: 'error' as const })
}

// ---------- The tray of a browser app (its named mutex and quit event, see rulz_tray.py) ----------

/**
 * Runs a PowerShell script and gives its exit code and output. `code` is null when it could not run or ran out of
 * time (then nothing is known).
 */
export function powershellCode(script: string, timeoutMs: number, env: Record<string, string>): Promise<{ code: number | null; out: string }> {
  return new Promise((resolve) => {
    execFile(
      'powershell.exe',
      ['-NoProfile', '-NonInteractive', '-Command', `[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; ${script}`],
      { timeout: timeoutMs, windowsHide: true, env: { ...process.env, ...env } },
      (err, stdout) => {
        const raw = (err as (Error & { code?: unknown; killed?: boolean }) | null)?.code
        const code = !err ? 0 : typeof raw === 'number' && !(err as { killed?: boolean }).killed ? raw : null
        resolve({ code, out: String(stdout ?? '') })
      }
    )
  })
}

/**
 * The PowerShell script of probeTrays. The names arrive as JSON in RULZ_TRAYS ({"trays": [{m, a}]}: the mutex and the
 * quit event), never in the script's text. Every handle is opened and closed at once (an open handle would keep the
 * mutex alive). One line per tray: "ready" (mutex and event), "old" (the mutex without its event: a tray from before
 * the event), "gone" (the mutex cannot be opened: no such tray) or "error" (anything else, such as no access).
 */
export const TRAY_PROBE_SCRIPT =
  "$ErrorActionPreference = 'Stop'; try { " +
  '$trays = @(($env:RULZ_TRAYS | ConvertFrom-Json).trays); $i = 0; ' +
  "foreach ($t in $trays) { $s = 'error'; " +
  'try { $m = [System.Threading.Mutex]::OpenExisting([string]$t.m); $m.Dispose(); ' +
  "$s = 'ready'; " +
  'try { $h = [System.Threading.EventWaitHandle]::OpenExisting([string]$t.a); $h.Dispose() } ' +
  "catch [System.Threading.WaitHandleCannotBeOpenedException] { $s = 'old' } } " +
  "catch [System.Threading.WaitHandleCannotBeOpenedException] { $s = 'gone' } " +
  "catch { $s = 'error' } " +
  'ConvertTo-Json -Compress @{ i = $i; s = $s }; $i++ } ' +
  '} catch { [Console]::Error.WriteLine($_.Exception.Message); exit 1 }'

/** Exit codes of TRAY_SIGNAL_SCRIPT. Any other code (or none) is an error: nothing is known. */
export const TRAY_EXIT = { gone: 10, noEvents: 11, signalled: 12 } as const

/**
 * The PowerShell script of signalTray: the mutex and the event come in RULZ_TRAY_MUTEX and RULZ_TRAY_EVENT. The mutex
 * cannot be opened: exit 10 (the tray has ended). The event cannot be opened: exit 11 (an older tray). The event was set:
 * exit 12. Anything else: exit 1.
 */
export const TRAY_SIGNAL_SCRIPT =
  "$ErrorActionPreference = 'Stop'; $code = 1; try { " +
  'try { $m = [System.Threading.Mutex]::OpenExisting([string]$env:RULZ_TRAY_MUTEX); $m.Dispose() } ' +
  `catch [System.Threading.WaitHandleCannotBeOpenedException] { exit ${TRAY_EXIT.gone} } ` +
  'try { $e = [System.Threading.EventWaitHandle]::OpenExisting([string]$env:RULZ_TRAY_EVENT) } ' +
  `catch [System.Threading.WaitHandleCannotBeOpenedException] { exit ${TRAY_EXIT.noEvents} } ` +
  `try { if ($e.Set()) { $code = ${TRAY_EXIT.signalled} } } finally { $e.Dispose() } ` +
  '} catch { [Console]::Error.WriteLine($_.Exception.Message); exit 1 }; exit $code'

/** Looks for trays by their mutex, all in one PowerShell run. Null when the run failed (nothing is known). */
export async function probeTrays(trays: TrayNames[]): Promise<TrayState[] | null> {
  if (!trays.length) return []
  if (process.platform !== 'win32') return trays.map(() => 'gone' as const)
  const r = await powershellCode(TRAY_PROBE_SCRIPT, 20_000, {
    RULZ_TRAYS: JSON.stringify({ trays: trays.map((t) => ({ m: t.mutex, a: t.quitAsk })) })
  })
  if (r.code !== 0) return null
  const said = parseTrayLines(r.out)
  return trays.map((_, i) => said.get(i) ?? 'error')
}

/** Sets the quit event of a tray whose mutex is open. */
export async function signalTray(mutex: string, event: string): Promise<TraySignal> {
  if (process.platform !== 'win32') return 'gone'
  const r = await powershellCode(TRAY_SIGNAL_SCRIPT, 20_000, { RULZ_TRAY_MUTEX: mutex, RULZ_TRAY_EVENT: event })
  if (r.code === TRAY_EXIT.gone) return 'gone'
  if (r.code === TRAY_EXIT.noEvents) return 'old'
  if (r.code === TRAY_EXIT.signalled) return 'signalled'
  return 'error'
}

type LocalAnswer = { status: number; body: string } | 'refused' | 'silent'

/** One GET on this PC: the answer, or whether nothing listens there ('refused') or nothing came in time ('silent'). */
function getOnce(port: number, path: string, timeoutMs: number): Promise<LocalAnswer> {
  return new Promise((resolve) => {
    let settled = false
    const done = (v: LocalAnswer): void => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      resolve(v)
    }
    const req = httpGet({ host: '127.0.0.1', port, path, agent: false, headers: { Accept: '*/*' } }, (res) => {
      const chunks: Buffer[] = []
      let size = 0
      res.on('data', (c: Buffer) => {
        size += c.length
        if (size <= 65536) chunks.push(c)
        else res.destroy()
      })
      const finish = (): void => done({ status: res.statusCode ?? 0, body: Buffer.concat(chunks).toString('utf8') })
      res.on('end', finish)
      res.on('close', finish)
      res.on('error', finish)
    })
    const timer = setTimeout(() => {
      req.destroy()
      done('silent')
    }, timeoutMs)
    req.on('error', (e: NodeJS.ErrnoException) => done(e.code === 'ECONNREFUSED' ? 'refused' : 'silent'))
  })
}

/** GET on this PC only: the response's status and the start of its body, or null when nothing answered within `timeoutMs`. */
export async function localGet(port: number, path: string, timeoutMs: number): Promise<{ status: number; body: string } | null> {
  const r = await getOnce(port, path, timeoutMs)
  return typeof r === 'string' ? null : r
}

/** What GET /_rulz/status of a browser app on this PC's port answers; null when nothing answers within the time. */
export async function statusPage(port: number): Promise<StatusAnswer | null> {
  const r = await localGet(port, '/_rulz/status', PROBE_TIMEOUT_MS)
  return r ? readStatusAnswer(r.status, r.body) : null
}

/** How long the question about running work waits: a busy app answers late. */
const WORK_TIMEOUT_MS = 5000

/** The same page asked about running work, where "nothing listens" and "no answer in time" mean different things. */
export async function workPage(port: number): Promise<StatusAnswer | 'refused' | 'silent'> {
  const r = await getOnce(port, '/_rulz/status', WORK_TIMEOUT_MS)
  return typeof r === 'string' ? r : readStatusAnswer(r.status, r.body)
}

/** nvidia-smi's cards, or why there are none: not installed ("No NVIDIA GPU found") or its short error. */
export function nvidiaStatus(): Promise<GpuStatus> {
  // One nvidia-smi at a time: two panels, or a reopened one, asking meanwhile share the read in progress.
  if (!nvidiaRead) {
    const read: Promise<GpuStatus> = readNvidia().finally(() => {
      if (nvidiaRead === read) nvidiaRead = null
    })
    nvidiaRead = read
  }
  return nvidiaRead
}

let nvidiaRead: Promise<GpuStatus> | null = null

interface NvidiaRun {
  out: string
  err: string
  missing: boolean
  ok: boolean
}

/** Runs nvidia-smi with these arguments: from PATH, else from the driver's own folder (where older drivers keep it). */
async function runNvidia(args: string[]): Promise<NvidiaRun> {
  const run = (file: string): Promise<NvidiaRun> =>
    new Promise((resolve) => {
      execFile(file, args, { timeout: 3000, windowsHide: true }, (e, stdout, stderr) => {
        const code = (e as (Error & { code?: unknown }) | null)?.code
        resolve({ out: String(stdout), err: String(stderr || (e ? e.message : '')), missing: code === 'ENOENT', ok: !e })
      })
    })
  let r = await run('nvidia-smi')
  if (r.missing) {
    const fallback = join(process.env.ProgramFiles ?? 'C:\\Program Files', 'NVIDIA Corporation', 'NVSMI', 'nvidia-smi.exe')
    if (existsSync(fallback)) r = await run(fallback)
  }
  return r
}

/** The plain `nvidia-smi` text, whose header names the driver's CUDA version; null when there is no working nvidia-smi. */
export async function nvidiaSmiText(): Promise<string | null> {
  const r = await runNvidia([])
  return r.ok ? r.out : null
}

async function readNvidia(): Promise<GpuStatus> {
  const r = await runNvidia(['--query-gpu=index,name,memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'])
  if (r.ok) {
    const gpus = parseNvidiaCsv(r.out)
    return gpus.length ? { gpus, error: null } : { gpus: [], error: 'No NVIDIA GPU found' }
  }
  return { gpus: [], error: gpuErrorText(r.missing, r.err) }
}
