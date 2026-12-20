// Runs one command of `python -m rulztrainer.scorecli` as a child process and follows its `@rulz-score ` lines.
// The child is told nothing but its arguments; stdin stays open as a pipe, because the command ends itself when it closes
// (--watch-stdin), so a crashed Studio leaves no Python behind. Spawn, timers and the clock are passed in, so tests need no Python.
import { StringDecoder } from 'node:string_decoder'
import type { Trainer } from './trainer'

export const LINE_PREFIX = '@rulz-score '
export const IDLE_MS = 10 * 60_000
/** The same step for this long is a hang: the command repeats its step every 20 s from its own thread. */
export const STALL_MS = 30 * 60_000
export const CHECK_MS = 60_000
export const CANCEL_GRACE_MS = 3000
/** After the kill: how long to wait for the pipes to close before the run is given up. */
export const FORCE_MS = 5000
const STDERR_KEEP = 4096
const STALLED = 'RulZ AI Trainer was stuck at the same step for 30 minutes, so it was stopped.'
const MAX_LINE = 1_000_000

/** The part of a ChildProcess the runner uses. */
export interface ChildLike {
  /** Set once the process has started; without it an 'error' event means it could not be started. */
  pid?: number
  stdout: { on(event: 'data', cb: (chunk: Uint8Array | string) => void): unknown } | null
  stderr: { on(event: 'data', cb: (chunk: Uint8Array | string) => void): unknown } | null
  stdin: { end(): unknown; on(event: 'error', cb: (e: Error) => void): unknown } | null
  kill(): unknown
  on(event: 'close', cb: (code: number | null) => void): unknown
  on(event: 'error', cb: (e: Error) => void): unknown
}

export type SpawnLike = (
  command: string,
  args: string[],
  options: { cwd: string; env: NodeJS.ProcessEnv; windowsHide: true; stdio: ['pipe', 'pipe', 'pipe'] }
) => ChildLike

export interface RunnerTimers {
  set(fn: () => void, ms: number): unknown
  clear(handle: unknown): void
}

export interface RunnerDeps {
  spawn: SpawnLike
  timers: RunnerTimers
  /** The environment the child starts from (process.env). */
  env: NodeJS.ProcessEnv
  /** Ends a process and everything it started (Windows: a venv's python.exe only starts the real one). Calls `failed`
   *  when that did not work. Without it the child alone is killed. */
  killTree?: (pid: number, failed: () => void) => void
}

export type CliEvent = { event: string } & Record<string, unknown>

export interface CliOutcome {
  kind: 'ok' | 'error' | 'canceled'
  /** kind 'error': one plain sentence. */
  message?: string
  /** kind 'error' from an error event of the command: its code. */
  code?: string
  /** Every event except progress, in order. */
  events: CliEvent[]
}

export interface CliRun {
  done: Promise<CliOutcome>
  /** Closes stdin (the command ends itself); kills the child when it is still there `graceMs` later. */
  cancel(graceMs?: number): void
}

export interface CliOptions {
  trainer: Trainer
  /** `check`, `download` or `score`, then its own arguments. */
  args: string[]
  /** No event for this long ends the run. */
  idleMs: number
  /** Said when the idle time is over. */
  timeoutMessage: string
  onEvent?: (e: CliEvent) => void
}

/** The environment of the child: CPU only, UTF-8, and never Electron's node mode. */
export function childEnv(base: NodeJS.ProcessEnv): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = { ...base, CUDA_VISIBLE_DEVICES: '-1', PYTHONUTF8: '1', PYTHONUNBUFFERED: '1' }
  delete env.ELECTRON_RUN_AS_NODE
  return env
}

export function runCli(d: RunnerDeps, o: CliOptions): CliRun {
  const events: CliEvent[] = []
  const args = ['-m', 'rulztrainer.scorecli', ...o.args, '--watch-stdin']
  if (o.trainer.modelsDir) args.push('--models-dir', o.trainer.modelsDir)

  let settle!: (r: CliOutcome) => void
  const done = new Promise<CliOutcome>((resolve) => (settle = resolve))
  let finished = false
  let canceled = false
  let timedOut = false
  let stalled = false
  let ending = false
  let lastStep = ''
  let stall: unknown
  let errorEvent: { message: string; code?: string } | undefined
  let stderrTail = ''
  let idle: unknown
  let graceTimer: unknown
  let forceTimer: unknown

  const finish = (r: CliOutcome): void => {
    if (finished) return
    finished = true
    d.timers.clear(idle)
    d.timers.clear(stall)
    d.timers.clear(graceTimer)
    d.timers.clear(forceTimer)
    settle(r)
  }

  let child: ChildLike
  try {
    child = d.spawn(o.trainer.python, args, { cwd: o.trainer.dir, env: childEnv(d.env), windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] })
  } catch (e) {
    console.warn('RulZ Render: the scoring command could not be started:', e instanceof Error ? e.message : e)
    finish({ kind: 'error', message: 'RulZ AI Trainer could not be started.', events })
    return { done, cancel: () => undefined }
  }

  const kill = (): void => {
    const alone = (): void => {
      try {
        child.kill()
      } catch {
        // already gone
      }
    }
    if (d.killTree && child.pid !== undefined) d.killTree(child.pid, alone)
    else alone()
  }
  /** Ends the child the way a cancel does: stdin closed (it ends itself), killed when it is still there `graceMs` later,
   *  and given up on when even the pipes do not close after that. */
  const endChild = (graceMs: number): void => {
    ending = true
    d.timers.clear(stall)
    try {
      child.stdin?.end()
    } catch {
      // the pipe is already closed
    }
    d.timers.clear(idle)
    d.timers.clear(graceTimer)
    graceTimer = d.timers.set(() => {
      kill()
      d.timers.clear(forceTimer)
      forceTimer = d.timers.set(() => conclude(null), FORCE_MS)
    }, graceMs)
  }
  const armIdle = (): void => {
    if (ending || finished) return
    d.timers.clear(idle)
    idle = d.timers.set(() => {
      timedOut = true
      endChild(CANCEL_GRACE_MS)
    }, o.idleMs)
  }
  const armStall = (): void => {
    if (ending || finished) return
    d.timers.clear(stall)
    stall = d.timers.set(() => {
      timedOut = stalled = true
      endChild(CANCEL_GRACE_MS)
    }, STALL_MS)
  }
  armIdle()
  armStall()

  // a closed pipe must never raise an unhandled error in the app
  child.stdin?.on('error', () => undefined)

  const decoder = new StringDecoder('utf8')
  let buf = ''
  const handleLine = (line: string): void => {
    if (!line.startsWith(LINE_PREFIX)) return
    let e: unknown
    try {
      e = JSON.parse(line.slice(LINE_PREFIX.length))
    } catch {
      return
    }
    if (!e || typeof e !== 'object' || Array.isArray(e) || typeof (e as { event?: unknown }).event !== 'string') return
    const ev = e as CliEvent
    armIdle()
    if (line !== lastStep) {
      lastStep = line
      armStall()
    }
    if (ev.event === 'error') {
      errorEvent = {
        message: typeof ev.message === 'string' && ev.message.trim() ? ev.message : 'The scoring failed.',
        ...(typeof ev.code === 'string' ? { code: ev.code } : {})
      }
    }
    if (ev.event !== 'progress') events.push(ev)
    try {
      o.onEvent?.(ev)
    } catch {
      // a listener must not stop the run
    }
  }
  const feed = (chunk: Uint8Array | string): void => {
    if (finished) return // given up on: what it still says belongs to no run
    buf += typeof chunk === 'string' ? chunk : decoder.write(chunk)
    let i: number
    while ((i = buf.indexOf('\n')) >= 0) {
      handleLine(buf.slice(0, i).replace(/\r$/, ''))
      buf = buf.slice(i + 1)
    }
    if (buf.length > MAX_LINE) buf = ''
  }
  child.stdout?.on('data', feed)
  // library output goes to stderr: it is drained so the pipe never fills, and the last part is kept for diagnosis
  child.stderr?.on('data', (chunk) => {
    stderrTail = (stderrTail + (typeof chunk === 'string' ? chunk : Buffer.from(chunk).toString('utf8'))).slice(-STDERR_KEEP)
  })
  child.on('error', (e) => {
    // only a failure to start ends the run; an error of a child that runs (a kill that failed) is looked at and nothing more
    if (child.pid !== undefined) {
      console.warn('RulZ Render: an error of the scoring command:', e.message)
      return
    }
    console.warn('RulZ Render: the scoring command could not be started:', e.message)
    finish({ kind: 'error', message: 'RulZ AI Trainer could not be started.', events })
  })
  function conclude(code: number | null): void {
    if (finished) return
    const rest = buf + decoder.end()
    buf = ''
    if (rest) handleLine(rest.replace(/\r$/, ''))
    if (canceled) return finish({ kind: 'canceled', events })
    if (errorEvent) return finish({ kind: 'error', message: errorEvent.message, code: errorEvent.code, events })
    if (timedOut) return finish({ kind: 'error', message: stalled ? STALLED : o.timeoutMessage, events })
    if (code === 0) return finish({ kind: 'ok', events })
    if (stderrTail) console.warn('RulZ Render: the scoring command stopped (exit code %s). Its last output:\n%s', String(code), stderrTail)
    finish({ kind: 'error', message: 'The scoring command stopped without a result.', events })
  }
  child.on('close', conclude)

  return {
    done,
    cancel(graceMs = CANCEL_GRACE_MS) {
      if (finished || canceled) return
      canceled = true
      endChild(graceMs)
    }
  }
}
