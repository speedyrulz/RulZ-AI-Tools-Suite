// Runs PowerShell commands in the project folder: streamed output, time limits, and killing the
// whole process tree on Stop.
import { execFile, spawn, type ChildProcess } from 'node:child_process'
import { existsSync, readdirSync } from 'node:fs'
import { delimiter, join } from 'node:path'
import { childPids, windowsPowerShell } from './childPids'

/** Cap for one tool result sent to the model. */
export const MAX_RESULT_CHARS = 20_000

/**
 * Whether a cut at `at` would split a character stored as two halves (an emoji). Half a character
 * in a request makes the model's server refuse all of it.
 */
const splitsCharacter = (text: string, at: number): boolean => /^[\ud800-\udbff][\udc00-\udfff]$/.test(text.slice(Math.max(0, at - 1), at + 1))

/** The last `max` characters, or one fewer when that would start with half a character. */
export function lastChars(text: string, max: number): string {
  const at = Math.max(0, text.length - max)
  return text.slice(splitsCharacter(text, at) ? at + 1 : at)
}

/** Keeps the start and the end of a long text. */
export function headTail(text: string, max = MAX_RESULT_CHARS): string {
  if (text.length <= max) return text
  const at = Math.floor(max * 0.4)
  const head = text.slice(0, splitsCharacter(text, at) ? at - 1 : at)
  const tail = lastChars(text, max - at)
  const omitted = text.length - head.length - tail.length
  return `${head}\n[… ${omitted.toLocaleString('en-US')} characters omitted …]\n${tail}`
}

// eslint-disable-next-line no-control-regex
const ANSI = /\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]/g

/** Removes colour codes and collapses carriage-return progress lines to their final state. */
export function cleanOutput(text: string): string {
  return text
    .replace(ANSI, '')
    .split('\n')
    .map((line) => {
      // Some Windows programs end lines with \r\r\n: every trailing \r goes, or the line would count as overwritten.
      const parts = line.replace(/\r+$/, '').split('\r')
      return parts[parts.length - 1]
    })
    .join('\n')
}

/** Extra folders where Node.js, npm and Python usually live, so fresh installs are found. */
export function extraPathDirs(env: NodeJS.ProcessEnv = process.env): string[] {
  const dirs: string[] = []
  const pf = env.ProgramFiles ?? 'C:\\Program Files'
  const local = env.LOCALAPPDATA
  const roaming = env.APPDATA
  dirs.push(join(pf, 'nodejs'), join(pf, 'Git', 'cmd'))
  if (roaming) dirs.push(join(roaming, 'npm'))
  if (local) {
    const pyRoot = join(local, 'Programs', 'Python')
    try {
      for (const d of readdirSync(pyRoot).filter((n) => /^Python3\d+/i.test(n)).sort().reverse()) {
        dirs.push(join(pyRoot, d), join(pyRoot, d, 'Scripts'))
      }
    } catch {
      // no per-user Python
    }
    dirs.push(join(local, 'Microsoft', 'WindowsApps'))
  }
  return dirs.filter((d) => existsSync(d))
}

/** Environment for commands: the app's own Electron settings removed, quiet tools, PATH extended. */
export function commandEnv(base: NodeJS.ProcessEnv = process.env): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = {}
  for (const [k, v] of Object.entries(base)) if (!/^ELECTRON_/i.test(k) && k.toUpperCase() !== 'NODE_OPTIONS') env[k] = v
  const pathKey = Object.keys(env).find((k) => k.toUpperCase() === 'PATH') ?? 'Path'
  const current = (env[pathKey] ?? '').split(delimiter).filter(Boolean)
  const have = new Set(current.map((p) => p.toLowerCase()))
  env[pathKey] = [...current, ...extraPathDirs(base).filter((d) => !have.has(d.toLowerCase()))].join(delimiter)
  Object.assign(env, {
    npm_config_yes: 'true',
    npm_config_fund: 'false',
    npm_config_audit: 'false',
    npm_config_update_notifier: 'false',
    PIP_DISABLE_PIP_VERSION_CHECK: '1',
    PYTHONIOENCODING: 'utf-8',
    PYTHONUNBUFFERED: '1',
    NO_COLOR: '1',
    FORCE_COLOR: '0'
  })
  return env
}

/**
 * PowerShell arguments for a command, its text base64-encoded so no quoting can break it.
 * `waitForStarted` keeps PowerShell running until the programs it started have closed: PowerShell
 * doesn't wait for programs with a window (a packaged .exe, Start-Process), so without it "Stop"
 * would find PowerShell already gone and leave the window open.
 */
export function powershellArgs(command: string, opts: { waitForStarted?: boolean } = {}): string[] {
  const script = [
    "$ProgressPreference = 'SilentlyContinue'",
    '[Console]::OutputEncoding = [System.Text.Encoding]::UTF8',
    // Without a byte-order mark, which would end up in front of text piped to a program.
    '$OutputEncoding = New-Object System.Text.UTF8Encoding $false',
    command,
    '$__ok = $?',
    '$__code = $LASTEXITCODE',
    ...(opts.waitForStarted
      ? [
          'do {',
          `  $__kids = @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$PID" | Where-Object { $_.Name -ne 'conhost.exe' })`,
          '  foreach ($__k in $__kids) { Wait-Process -Id $__k.ProcessId -ErrorAction SilentlyContinue }',
          '} while ($__kids.Count)'
        ]
      : []),
    'if ($__code) { exit $__code }',
    'if (-not $__ok) { exit 1 }'
  ].join('\n')
  // Decoded and run by -Command, not given to -EncodedCommand: with that, Windows PowerShell 5.1 writes its
  // errors as XML (CLIXML), whatever -OutputFormat says.
  const encoded = Buffer.from(script, 'utf16le').toString('base64')
  const run = `. ([ScriptBlock]::Create([Text.Encoding]::Unicode.GetString([Convert]::FromBase64String('${encoded}'))))`
  return ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-Command', run]
}

/** Kills a process and everything it started; resolves once it has exited (or after 5 s). */
export function killTree(child: ChildProcess): Promise<void> {
  if (child.pid === undefined || child.exitCode !== null || child.signalCode !== null) return Promise.resolve()
  return new Promise((resolve) => {
    const done = (): void => {
      clearTimeout(timer)
      resolve()
    }
    const timer = setTimeout(done, 5000)
    child.once('close', done)
    if (process.platform === 'win32') {
      spawn('taskkill', ['/pid', String(child.pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' }).on('error', () => child.kill())
    } else {
      child.kill('SIGKILL')
    }
  })
}

/** Kills one process and everything it started; resolves when taskkill is done. */
function killPid(pid: number): Promise<void> {
  return new Promise((resolve) => {
    const p = spawn('taskkill', ['/pid', String(pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' })
    p.on('error', () => resolve())
    p.on('exit', () => resolve())
  })
}

/**
 * Programs that `pid` started which are still running after it exited (Windows keeps their parent
 * id). Only those started at or after `since` count, so a reused process id can't pick up strangers.
 */
export async function leftoverChildren(pid: number, since: number): Promise<{ pid: number; name: string }[]> {
  if (process.platform !== 'win32') return []
  const script =
    `Get-CimInstance Win32_Process -Filter "ParentProcessId=${pid}" | ` +
    `ForEach-Object { '{0} {1} {2}' -f $_.ProcessId, ([DateTimeOffset]$_.CreationDate).ToUnixTimeMilliseconds(), $_.Name }`
  const out = await new Promise<string>((resolve) =>
    execFile(windowsPowerShell(), ['-NoProfile', '-NonInteractive', '-Command', script], { windowsHide: true, timeout: 20_000 }, (_err, stdout) =>
      resolve(String(stdout ?? ''))
    )
  )
  return out.split(/\r?\n/).flatMap((line) => {
    const m = /^(\d+) (\d+) (.+)$/.exec(line.trim())
    if (!m || Number(m[2]) < since - 1000 || /^conhost\.exe$/i.test(m[3])) return []
    return [{ pid: Number(m[1]), name: m[3] }]
  })
}

/**
 * What a PowerShell that has already exited left running and holding its output open (such as
 * `Start-Process -NoNewWindow`), with a note for the model about it.
 */
async function findLeftovers(child: ChildProcess, since: number): Promise<{ kids: { pid: number; name: string }[]; note: string }> {
  const kids = child.pid === undefined ? [] : await leftoverChildren(child.pid, since)
  if (!kids.length) {
    return {
      kids,
      note: '\n[PowerShell finished, but a program it started is still running and holding on to its output, so it was left running. Use start_background_command for programs that keep running.]'
    }
  }
  const names = [...new Set(kids.map((k) => k.name))].join(', ')
  return { kids, note: `\n[PowerShell finished, but a program it started (${names}) kept running, so it was stopped. Use start_background_command for programs that keep running.]` }
}

/** Stops the leftovers, then lets go of the output (anything that couldn't be found isn't waited for). */
async function endLeftovers(child: ChildProcess, kids: { pid: number }[]): Promise<void> {
  await Promise.all(kids.map((k) => killPid(k.pid)))
  await new Promise((r) => setTimeout(r, 500))
  child.stdout?.destroy()
  child.stderr?.destroy()
}

/**
 * Stops a shell and everything it started. When PowerShell is gone but its output is still open,
 * what it started (e.g. through Start-Process -NoNewWindow) is still running, and killing
 * PowerShell's tree can't reach it. `since`: when the shell was started.
 */
export async function stopShell(child: ChildProcess, since: number): Promise<void> {
  if (child.exitCode === null && child.signalCode === null) {
    await killTree(child)
    // Something out of reach may still hold the output of a shell that is gone now: that isn't waited for.
    if (child.exitCode !== null || child.signalCode !== null) {
      child.stdout?.destroy()
      child.stderr?.destroy()
    }
    return
  }
  await endLeftovers(child, (await findLeftovers(child, since)).kids)
}

/** How long an exited PowerShell's output may stay open (a program it started holds it) before that program is stopped. */
export const EXIT_GRACE_MS = 3000
/** After killTree has given up, how much longer a command that won't stop is waited for before it is reported as left running. */
export const STOP_GIVE_UP_MS = 5000

export function startShell(command: string, cwd: string, opts: { waitForStarted?: boolean } = {}): ChildProcess {
  const shell = process.platform === 'win32' ? windowsPowerShell() : 'pwsh'
  return spawn(shell, powershellArgs(command, opts), {
    cwd,
    env: commandEnv(),
    windowsHide: true,
    stdio: ['ignore', 'pipe', 'pipe']
  })
}

export interface CommandResult {
  exitCode: number | null
  output: string
  timedOut: boolean
  stopped: boolean
}

/** Runs a command to completion (or until the time limit or `signal`), streaming its output. */
export function runCommand(
  command: string,
  opts: { cwd: string; timeoutMs: number; signal?: AbortSignal; onOutput?: (chunk: string) => void; start?: typeof startShell }
): Promise<CommandResult> {
  return new Promise((resolve) => {
    let output = ''
    let timedOut = false
    let stopped = false
    let settled = false
    let note = ''
    let exited = false
    let exitCode: number | null = null
    let graceTimer: NodeJS.Timeout | undefined
    let cleaning: Promise<void> | null = null
    let child: ChildProcess
    const startedAt = Date.now()
    try {
      child = (opts.start ?? startShell)(command, opts.cwd)
    } catch (e) {
      resolve({ exitCode: null, output: `Could not start PowerShell: ${(e as Error).message}`, timedOut: false, stopped: false })
      return
    }
    // Recorded while it runs, so a shell left behind (by a crash, or one that couldn't be stopped)
    // is stopped the next time the app starts.
    childPids.add(child.pid)
    const take = (decoder: InstanceType<typeof TextDecoder>) => (buf: Buffer) => {
      const chunk = decoder.decode(buf, { stream: true })
      if (!chunk) return
      output += chunk
      // Keep memory bounded for chatty commands; the head and tail are what get reported.
      if (output.length > MAX_RESULT_CHARS * 20) output = headTail(output, MAX_RESULT_CHARS * 10)
      opts.onOutput?.(chunk)
    }
    child.stdout?.on('data', take(new TextDecoder()))
    child.stderr?.on('data', take(new TextDecoder()))

    const finish = (code: number | null, extra = '', leftRunning = false): void => {
      if (settled) return
      settled = true
      if (!leftRunning) childPids.remove(child.pid)
      clearTimeout(timer)
      clearTimeout(graceTimer)
      opts.signal?.removeEventListener('abort', onAbort)
      resolve({ exitCode: code, output: cleanOutput(output + extra + note), timedOut, stopped })
    }
    // Once PowerShell has exited, its output closing is all that is left to wait for; a program it
    // started can hold that open for good, and killing PowerShell's tree can't reach it any more.
    const cleanUpAfterExit = (): Promise<void> =>
      (cleaning ??= (async () => {
        const found = await findLeftovers(child, startedAt)
        if (settled) return
        // Set before the output closes, so the report that follows includes it.
        note = found.note
        await endLeftovers(child, found.kids)
        finish(exitCode)
      })())
    const stopAll = (): void => {
      if (exited) void cleanUpAfterExit()
      else
        void killTree(child).then(() => {
          // killTree gives up after 5 s; a PowerShell that still hasn't exited (taskkill refused,
          // a process stuck in the system) mustn't keep the task waiting for good.
          if (!settled && !exited) setTimeout(() => finish(null, '\n[The command could not be stopped and was left running.]', true), STOP_GIVE_UP_MS)
        })
    }
    const timer = setTimeout(() => {
      timedOut = true
      stopAll()
    }, opts.timeoutMs)
    const onAbort = (): void => {
      stopped = true
      stopAll()
    }
    if (opts.signal?.aborted) onAbort()
    else opts.signal?.addEventListener('abort', onAbort, { once: true })

    child.on('error', (e) => finish(null, `\n${e.message}`))
    child.on('exit', (code) => {
      exited = true
      exitCode = code
      if (!settled) graceTimer = setTimeout(() => void cleanUpAfterExit(), EXIT_GRACE_MS)
    })
    child.on('close', (code) => finish(code ?? exitCode))
  })
}

/**
 * Advice for known stumbling blocks in command output: npm 11 skipping install scripts until they
 * are approved (Electron then never downloads itself), and files locked by a program still running.
 */
export function commandHints(output: string, background: { id: string; command: string }[] = []): string {
  const hints: string[] = []
  const skipped = [...new Set([...output.matchAll(/allow-scripts\s+(@?[^\s@]+)@\S+\s+\((?:pre|post)?install\b/g)].map((m) => m[1]))]
  if (skipped.length) {
    hints.push(
      `npm skipped the install scripts of: ${skipped.join(', ')} (npm on this computer runs them only once approved). ` +
        `If the app needs them (Electron does: its script downloads Electron itself), run: ` +
        `npm install-scripts approve ${skipped.join(' ')}; npm rebuild ${skipped.join(' ')}`
    )
  }
  if (!skipped.length && /Electron failed to install correctly/i.test(output)) {
    hints.push(
      "Electron's own download never ran (npm on this computer skips install scripts until they are approved). " +
        'Fix it with: npm install-scripts approve electron; npm rebuild electron'
    )
  }
  if (/\b(EBUSY|EPERM)\b|being used by another process|resource busy or locked/i.test(output) && background.length) {
    hints.push(
      `Some files are locked, probably by a program you started that is still running (${background.map((b) => `${b.id}: ${b.command}`).join('; ')}). ` +
        'Stop it with stop_background_command, then try again.'
    )
  }
  return hints.length ? `\n\nNote: ${hints.join('\n\nNote: ')}` : ''
}

/** Plain report of a finished command for the model. */
export function commandReport(r: CommandResult, timeoutMs: number): { text: string; isError: boolean } {
  const out = headTail(r.output.trim()) || '(no output)'
  if (r.stopped) return { text: `The owner stopped this command.\nOutput so far:\n${out}`, isError: true }
  if (r.timedOut) {
    const mins = Math.round(timeoutMs / 60000)
    const limit = mins >= 1 ? `${mins} minute${mins === 1 ? '' : 's'}` : `${Math.round(timeoutMs / 1000)} seconds`
    return {
      text:
        `The command was stopped after ${limit} because it was still running. If it starts an app or a server that keeps running, ` +
        `use start_background_command instead.\nOutput so far:\n${out}`,
      isError: true
    }
  }
  return { text: `Exit code: ${r.exitCode ?? 'unknown'}\n${out}`, isError: r.exitCode !== 0 }
}

interface BackgroundProc {
  id: string
  command: string
  child: ChildProcess
  output: string
  /** How much of `output` the model has already seen. */
  seen: number
  exitCode: number | null
  running: boolean
  startedAt: number
}

/** Long-running commands (apps, dev servers) the agent starts and checks on later. */
export class BackgroundCommands {
  private procs = new Map<string, BackgroundProc>()
  private counter = 0

  constructor(private readonly start: typeof startShell = startShell) {}

  run(command: string, cwd: string, onOutput?: (chunk: string) => void): string {
    const id = `bg${++this.counter}`
    const child = this.start(command, cwd, { waitForStarted: true })
    // Recorded so a crash doesn't leave it running for good (stopped at the next start).
    childPids.add(child.pid)
    const proc: BackgroundProc = { id, command, child, output: '', seen: 0, exitCode: null, running: true, startedAt: Date.now() }
    const take = (decoder: InstanceType<typeof TextDecoder>) => (buf: Buffer) => {
      const chunk = decoder.decode(buf, { stream: true })
      proc.output += chunk
      if (proc.output.length > 200_000) {
        const kept = lastChars(proc.output, 100_000)
        const cut = proc.output.length - kept.length
        proc.output = kept
        proc.seen = Math.max(0, proc.seen - cut)
      }
      onOutput?.(chunk)
    }
    child.stdout?.on('data', take(new TextDecoder()))
    child.stderr?.on('data', take(new TextDecoder()))
    child.on('error', (e) => {
      proc.output += `\n${e.message}`
      proc.running = false
      childPids.remove(child.pid)
    })
    child.on('close', (code) => {
      proc.exitCode = code
      proc.running = false
      childPids.remove(child.pid)
    })
    this.procs.set(id, proc)
    return id
  }

  has(id: string): boolean {
    return this.procs.has(id)
  }

  /** A command's whole output so far and whether it still runs, without marking anything as seen (null: no such command). */
  peek(id: string): { output: string; running: boolean; exitCode: number | null } | null {
    const proc = this.procs.get(id)
    return proc ? { output: cleanOutput(proc.output), running: proc.running, exitCode: proc.exitCode } : null
  }

  /** Waits up to `waitMs` (less if it exits), then reports what is new since the last check. */
  async check(id: string, waitMs: number, signal?: AbortSignal): Promise<{ text: string; isError: boolean }> {
    const proc = this.procs.get(id)
    if (!proc) return { text: `There is no background command "${id}". Ids look like "bg1".`, isError: true }
    const until = Date.now() + waitMs
    while (proc.running && Date.now() < until && !signal?.aborted) await new Promise((r) => setTimeout(r, 200))
    const fresh = cleanOutput(proc.output.slice(proc.seen)).trim()
    proc.seen = proc.output.length
    const state = proc.running ? 'Still running.' : `It has stopped (exit code ${proc.exitCode ?? 'unknown'}).`
    return { text: `${state}\nNew output:\n${headTail(fresh) || '(nothing new)'}`, isError: !proc.running && proc.exitCode !== 0 }
  }

  async stop(id: string): Promise<{ text: string; isError: boolean }> {
    const proc = this.procs.get(id)
    if (!proc) return { text: `There is no background command "${id}".`, isError: true }
    this.procs.delete(id)
    const { child } = proc
    if (proc.running) {
      const exited = child.exitCode !== null || child.signalCode !== null
      await stopShell(child, proc.startedAt)
      if (exited) proc.running = false
    }
    return { text: `Stopped ${id} (${proc.command}).`, isError: false }
  }

  async stopAll(): Promise<void> {
    await Promise.all([...this.procs.keys()].map((id) => this.stop(id)))
  }

  running(): { id: string; command: string; startedAt: number }[] {
    return [...this.procs.values()].filter((p) => p.running).map((p) => ({ id: p.id, command: p.command, startedAt: p.startedAt }))
  }
}
