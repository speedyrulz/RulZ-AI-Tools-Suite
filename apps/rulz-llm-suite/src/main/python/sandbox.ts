// The run_python tool (0.78.0): Python in a sandbox. Each call has a fresh process (the app's own executable as Node,
// with Node's permission model) that runs the code in Pyodide, Python compiled to WebAssembly: no files of this PC, no
// programs, no network, in-memory files only. See resources/python-sandbox/runner.cjs for the layers. The process is
// killed at the time limit. Loading Pyodide takes much longer than a short piece of code, so after a call the next
// process is started ahead (SpareSandbox).
import { spawn as nodeSpawn, type ChildProcess, type SpawnOptions } from 'node:child_process'
import { dirname } from 'node:path'
import { cutAt } from '@shared/tools'

export const PYTHON_TOOL_DEF = {
  name: 'run_python',
  description:
    'Run Python 3 code in a sandbox and get what it prints. Standard library only (math, statistics, decimal, fractions, datetime, json, re, ' +
    'itertools, collections, csv...); no internet, no files of this computer (files you write exist only during this call), and each call ' +
    'starts fresh. Use print() for output; the value of the last line is returned too. Good for exact arithmetic, dates, data ' +
    'wrangling and checking an idea.',
  inputSchema: {
    type: 'object',
    properties: {
      code: { type: 'string', description: 'The Python code to run.' },
      timeout_seconds: { type: 'integer', description: 'Stop after this many seconds (default 30, at most the limit set in Settings).' }
    },
    required: ['code']
  }
}

export interface PythonSandboxPaths {
  /** The executable that runs as Node (process.execPath of Electron, with ELECTRON_RUN_AS_NODE). */
  execPath: string
  runner: string
  pyodideDir: string
}

export interface PythonRunResult {
  ok: boolean
  /** False when the sandbox itself could not start or lock down (the code did not run). */
  sandbox: boolean
  stdout: string
  stderr: string
  result: string | null
  timedOut?: boolean
}

export const MAX_CODE_CHARS = 100_000
const MAX_TOOL_TEXT = 20_000
/** How long a spare process waits for the next call; it holds about 170 MB. */
export const SPARE_IDLE_MS = 5 * 60_000

export type SpawnFn = (cmd: string, args: string[], opts: SpawnOptions) => ChildProcess

export interface PythonDeps {
  paths: () => PythonSandboxPaths
  settings: () => { enabled: boolean; timeoutSeconds: number }
  spawn?: SpawnFn
  /** Keeps a process ready between calls; without it every call waits for its own process to start. */
  spare?: SpareSandbox
}

/** Starts a sandbox process: it loads and locks itself down, then waits for its code on stdin. */
function startSandbox(paths: PythonSandboxPaths, spawn: SpawnFn): ChildProcess {
  const env: NodeJS.ProcessEnv = { ELECTRON_RUN_AS_NODE: '1' }
  // Windows needs these two for the process to start at all; nothing else of the app's environment goes in.
  if (process.env.SYSTEMROOT) env.SYSTEMROOT = process.env.SYSTEMROOT
  if (process.env.WINDIR) env.WINDIR = process.env.WINDIR
  return spawn(
    paths.execPath,
    ['--permission', `--allow-fs-read=${dirname(paths.runner)}`, `--allow-fs-read=${paths.pyodideDir}`, '--max-old-space-size=512', paths.runner, paths.pyodideDir],
    { env, stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true }
  )
}

function killSandbox(child: ChildProcess): void {
  try {
    child.kill('SIGKILL')
  } catch {
    // already gone
  }
}

const pathsKey = (p: PythonSandboxPaths): string => JSON.stringify([p.execPath, p.runner, p.pyodideDir])

/**
 * One sandbox process that is started ahead of the next call, so the call does not wait for Pyodide to load. It has seen
 * no code: each process still runs one piece of code and ends. It is ended after idleMs without a call.
 */
export class SpareSandbox {
  private child: ChildProcess | null = null
  private key = ''
  private idleTimer: ReturnType<typeof setTimeout> | null = null
  private disposed = false

  constructor(
    private readonly spawn: SpawnFn = nodeSpawn,
    private readonly idleMs = SPARE_IDLE_MS
  ) {}

  /** The waiting process, which is the caller's from now on; null when there is none for these paths. */
  take(paths: PythonSandboxPaths): ChildProcess | null {
    const child = this.child
    if (!child || this.key !== pathsKey(paths) || child.exitCode !== null || child.signalCode !== null) {
      this.stop()
      return null
    }
    this.forget()
    return child
  }

  /** Starts a process for the next call unless one waits already; it then waits idleMs from now on. */
  prepare(paths: PythonSandboxPaths): void {
    if (this.disposed) return
    if (this.child && this.key !== pathsKey(paths)) this.stop()
    if (!this.child) {
      let child: ChildProcess
      try {
        child = startSandbox(paths, this.spawn)
      } catch {
        // The next call starts its own process and says what is wrong.
        return
      }
      const gone = (): void => {
        if (this.child === child) this.forget()
      }
      child.on('error', gone)
      child.on('exit', gone)
      // Writing to a process that has just died; the call then sees that it ended without an answer.
      child.stdin?.on('error', () => undefined)
      this.child = child
      this.key = pathsKey(paths)
    }
    if (this.idleTimer) clearTimeout(this.idleTimer)
    this.idleTimer = setTimeout(() => this.stop(), this.idleMs)
    this.idleTimer.unref?.()
  }

  /** Ends the waiting process (the tool was switched off); a later call may prepare one again. */
  stop(): void {
    const child = this.child
    this.forget()
    if (child) killSandbox(child)
  }

  /** For app quit: ends the waiting process and starts none any more. */
  dispose(): void {
    this.disposed = true
    this.stop()
  }

  private forget(): void {
    if (this.idleTimer) clearTimeout(this.idleTimer)
    this.idleTimer = null
    this.child = null
  }
}

/** Runs code in a sandbox process that has run nothing before: a spare one that waits, or a new one. */
export function runInSandbox(code: string, timeoutMs: number, paths: PythonSandboxPaths, spawn: SpawnFn = nodeSpawn, signal?: AbortSignal, spare?: ChildProcess | null): Promise<PythonRunResult> {
  return new Promise((resolve) => {
    const child = spare ?? startSandbox(paths, spawn)
    let out = ''
    let err = ''
    let done = false
    let timedOut = false
    const finish = (r: PythonRunResult): void => {
      if (done) return
      done = true
      clearTimeout(timer)
      signal?.removeEventListener('abort', onAbort)
      resolve(r)
    }
    const onAbort = (): void => {
      killSandbox(child)
      finish({ ok: false, sandbox: true, stdout: '', stderr: 'The run was stopped.', result: null })
    }
    signal?.addEventListener('abort', onAbort)
    const timer = setTimeout(() => {
      timedOut = true
      killSandbox(child)
    }, timeoutMs)
    child.stdout?.setEncoding('utf8')
    child.stderr?.setEncoding('utf8')
    child.stdout?.on('data', (c: string) => (out = (out + c).slice(-1_000_000)))
    child.stderr?.on('data', (c: string) => (err = (err + c).slice(-20_000)))
    child.on('error', (e) => finish({ ok: false, sandbox: false, stdout: '', stderr: `The Python sandbox could not start: ${e.message}`, result: null }))
    child.on('close', () => {
      if (timedOut) return finish({ ok: false, sandbox: true, stdout: '', stderr: `Stopped after ${Math.round(timeoutMs / 1000)} seconds (the time limit).`, result: null, timedOut: true })
      const line = out.trim().split('\n').pop() ?? ''
      try {
        const j = JSON.parse(line) as Partial<PythonRunResult>
        finish({ ok: j.ok === true, sandbox: j.sandbox !== false, stdout: String(j.stdout ?? ''), stderr: String(j.stderr ?? ''), result: typeof j.result === 'string' ? j.result : null })
      } catch {
        // The runner writes an empty line once it has the code: with it, the code itself ended the process.
        finish({ ok: false, sandbox: out !== '', stdout: '', stderr: `The Python sandbox ended without an answer.${err.trim() ? ` ${err.trim().split('\n').slice(-3).join(' ')}` : ''}`, result: null })
      }
    })
    child.stdin?.on('error', () => undefined)
    child.stdin?.end(JSON.stringify({ code }))
  })
}

/** What the model reads. */
export function formatRun(r: PythonRunResult): string {
  const parts: string[] = []
  if (r.stdout.trim()) parts.push(r.stdout.replace(/\n$/, ''))
  if (r.result !== null && r.result !== '') parts.push(`[last value] ${r.result}`)
  if (r.stderr.trim()) parts.push(`[stderr]\n${r.stderr.replace(/\n$/, '')}`)
  const text = parts.join('\n') || '(no output)'
  return text.length > MAX_TOOL_TEXT ? `${text.slice(0, cutAt(text, MAX_TOOL_TEXT))}\n…[output cut at ${MAX_TOOL_TEXT.toLocaleString('en-US')} characters]` : text
}

/** The run_python tool, or null when `name` is another tool. */
export function runPythonTool(name: string, args: Record<string, unknown>, deps: PythonDeps | undefined, signal?: AbortSignal): Promise<{ text: string; isError: boolean }> | null {
  if (name !== 'run_python') return null
  if (!deps || !deps.settings().enabled) return Promise.resolve({ text: 'The Python tool is off (Settings > Built-in tools).', isError: true })
  const code = typeof args.code === 'string' ? args.code : ''
  if (!code.trim()) return Promise.resolve({ text: 'Give the Python code to run in code.', isError: true })
  if (code.length > MAX_CODE_CHARS) return Promise.resolve({ text: `The code is longer than ${MAX_CODE_CHARS.toLocaleString('en-US')} characters.`, isError: true })
  const limit = deps.settings().timeoutSeconds
  const asked = typeof args.timeout_seconds === 'number' && Number.isFinite(args.timeout_seconds) ? Math.floor(args.timeout_seconds) : 30
  const seconds = Math.max(1, Math.min(limit, asked))
  return runWithSpare(code, seconds * 1000, deps, signal).then((r) => ({ text: formatRun(r), isError: !r.ok }))
}

/** Runs the code in the spare process when one waits, and prepares the next one once the code has run. */
async function runWithSpare(code: string, timeoutMs: number, deps: PythonDeps, signal?: AbortSignal): Promise<PythonRunResult> {
  const paths = deps.paths()
  const waiting = deps.spare?.take(paths)
  let r = await runInSandbox(code, timeoutMs, paths, deps.spawn, signal, waiting)
  // The spare process had died unnoticed, before it could take the code.
  if (waiting && !r.sandbox) r = await runInSandbox(code, timeoutMs, paths, deps.spawn, signal)
  // After a call, so that it does not compete with the one the model waits for. Not when the sandbox does not work here.
  if (r.sandbox && !signal?.aborted && deps.settings().enabled) deps.spare?.prepare(paths)
  return r
}
