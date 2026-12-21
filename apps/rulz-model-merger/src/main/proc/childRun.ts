// The child-process core shared by the services that run a Python script on Windows (Extract a LoRA, Compare models, the
// scores of a sweep): start it through the process host (inside a job object that ends it and everything it started, with
// an optional memory limit, no window), split its output into lines, and stop it the way the host does: Ctrl+C, then
// closing the job, then taskkill. A service never signals a process by number: it only asks the host it started.
import { LineSplitter } from '../quant/logic'
import { startHostedProcess, type HostedProcess, type HostedSpec } from '../win/processHost'

/** What to run: the interpreter and its arguments, as the process host gets them. */
export interface ChildSpec {
  /** The interpreter (an absolute path). */
  python: string
  /** The arguments after the interpreter: the script first. */
  args: string[]
  cwd?: string
  /** The whole environment (see pythonEnv). */
  env?: NodeJS.ProcessEnv
  /** Per-process memory limit (a job object counts committed memory); 0 or undefined: none. */
  memLimitBytes?: number
}

/** The running Python process. */
export interface Proc {
  hosted: HostedProcess
  exited: boolean
  stopping: boolean
  /** Ends the wait when the process could not be ended, so it is not known whether it is still there. */
  giveUp: () => void
}

/** What a service keeps for its running job. */
export interface ChildState {
  proc: Proc | null
  cancelled: boolean
}

export interface ChildContext {
  /** The folder with winhost.py and ctrlc.py (engine/win). */
  helpersDir: string
  /** How long each step of a stop waits before the next one (Ctrl+C, closing the job, taskkill). */
  killMs: number
  /** Test hook: starts the program (default: startHostedProcess). */
  start?: (spec: HostedSpec) => HostedProcess
}

export interface ChildOutcome {
  code: number | null
  /** The process could not be ended, so it is not known whether it ended. */
  lost: boolean
  /** The last non-empty line of stderr. */
  lastErrLine: string
}

/** 0xC0000017 (no memory) and 0xC000012D (commit limit): how Windows ends a process that cannot get memory. */
const OUT_OF_MEMORY_EXIT_CODES: ReadonlySet<number> = new Set([3221225495, 3221225773])

/**
 * A stderr line that says memory ran out: Python's MemoryError, torch's allocator, Windows' "paging file too small", and
 * OpenBLAS when it cannot get its buffers (seen at `import torch` under a job-object limit of 1.5 GB, 2026-12-21).
 */
const OUT_OF_MEMORY_TEXT = /\bMemoryError\b|not enough memory|allocate memory|WinError 1455|paging file is too small|Memory allocation still failed/i

/** The exit code of a process that ran out of memory (also in its signed form). */
export function isOutOfMemoryExit(code: number | null): boolean {
  if (code === null) return false
  return OUT_OF_MEMORY_EXIT_CODES.has(code < 0 ? code + 2 ** 32 : code)
}

/** The script's exit code or its last stderr line say that it ran out of memory. */
export function ranOutOfMemory(code: number | null, lastErrLine: string): boolean {
  return isOutOfMemoryExit(code) || OUT_OF_MEMORY_TEXT.test(lastErrLine)
}

/** What the process host needs for this spec. */
export function hostedSpecOf(spec: ChildSpec, helpersDir: string): HostedSpec {
  return { python: spec.python, helpersDir, target: [spec.python, ...spec.args], cwd: spec.cwd, env: spec.env, memLimitBytes: spec.memLimitBytes }
}

/**
 * Ends this job's process: Ctrl+C to it, then closing its job (Windows ends the whole tree), then taskkill; each after a
 * wait of killMs. When even that does not end it, the wait for it is given up (`lost`). Before the host said which
 * process it started, Ctrl+C is skipped and the job is closed at once.
 */
export async function stopChild(state: ChildState, ctx: ChildContext): Promise<void> {
  const p = state.proc
  if (!p || p.exited || p.stopping) return
  p.stopping = true
  const r = await p.hosted.stop({ ctrlCTimeoutMs: ctx.killMs, closeTimeoutMs: ctx.killMs, killTimeoutMs: ctx.killMs }).catch(() => ({ exited: false }))
  if (!r.exited && !p.exited) p.giveUp()
}

/** Runs the script to its end. `onLine` gets every stdout line of the script. */
export async function runChild(state: ChildState, ctx: ChildContext, spec: ChildSpec, onLine: (line: string) => void): Promise<ChildOutcome> {
  // Cancelled before it could start: nothing is started.
  if (state.cancelled) return { code: null, lost: false, lastErrLine: '' }
  let lastErrLine = ''
  let hosted: HostedProcess
  try {
    hosted = (ctx.start ?? ((s) => startHostedProcess(s)))(hostedSpecOf(spec, ctx.helpersDir))
  } catch (e) {
    throw new Error(`The program could not be started: ${(e as Error).message}`)
  }
  let lost = false
  let giveUp: () => void = () => undefined
  const gaveUp = new Promise<void>((resolve) => {
    giveUp = () => {
      lost = true
      resolve()
    }
  })
  const proc: Proc = { hosted, exited: false, stopping: false, giveUp: () => giveUp() }
  state.proc = proc
  const out = new LineSplitter()
  const err = new LineSplitter()
  const clean = (line: string): string => line.replace(/\0/g, '')
  const onOut = (line: string): void => onLine(clean(line))
  const onErr = (line: string): void => {
    if (line.trim()) lastErrLine = clean(line).trim()
  }
  // Attached in the same tick as the start: nothing is buffered before a listener exists.
  hosted.on('stdout', (text: string) => {
    for (const l of out.push(text)) onOut(l)
  })
  hosted.on('stderr', (text: string) => {
    for (const l of err.push(text)) onErr(l)
  })
  const exit = await Promise.race([hosted.done, gaveUp.then(() => null)])
  if (lost) {
    hosted.closeStdin()
    proc.exited = true
    state.proc = null
    return { code: null, lost: true, lastErrLine }
  }
  for (const l of out.flush()) onOut(l)
  for (const l of err.flush()) onErr(l)
  proc.exited = true
  state.proc = null
  // The host could not start the program (its own message), unless the job was cancelled meanwhile.
  const startError = await hosted.started.then(
    () => null,
    (e: unknown) => e as Error
  )
  if (startError && !state.cancelled) throw new Error(startError.message)
  return { code: exit ? exit.code : null, lost: false, lastErrLine }
}
