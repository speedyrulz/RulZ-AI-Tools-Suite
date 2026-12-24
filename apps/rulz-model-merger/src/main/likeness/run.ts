// Runs one command of `python -m rulztrainer.scorecli` through the app's process host (proc/childRun.ts) and follows its
// `@rulz-score ` lines. The host gives the program no stdin, so --watch-stdin is not used: the host's job object is what
// ends the program when the app is gone. Nothing of its output is logged (it can name the reference photos).
import { ranOutOfMemory, runChild, stopChild, type ChildContext, type ChildOutcome, type ChildState } from '../proc/childRun'
import { pythonEnv } from '../win/env'
import type { Trainer } from './trainer'

export const LINE_PREFIX = '@rulz-score '
/** No event for this long ends the run. */
export const IDLE_MS = 10 * 60_000
/** The same line for this long is a hang: the command repeats its step every 20 s from its own thread. */
export const STALL_MS = 30 * 60_000
export const CHECK_MS = 60_000

export const NOT_STARTED = 'RulZ AI Trainer could not be started.'
export const LOST = 'Windows did not confirm that the process of RulZ AI Trainer ended. It may go on using the processor for a while.'
export const NO_RESULT = 'The command of RulZ AI Trainer stopped without a result.'
export const OUT_OF_MEMORY = 'RulZ AI Trainer ran out of memory. Close other large programs and try again.'

export type CliEvent = { event: string } & Record<string, unknown>

export interface CliOutcome {
  kind: 'ok' | 'error' | 'cancelled'
  /** kind 'error': one plain sentence. */
  message?: string
  /** Every event except progress, in order. */
  events: CliEvent[]
}

export interface CliRun {
  done: Promise<CliOutcome>
  /** Stops the program the way the host does; `done` then says 'cancelled'. */
  cancel(): void
}

export interface CliOptions {
  ctx: ChildContext
  trainer: Trainer
  /** `check`, `download` or `score`, then its own arguments. */
  args: string[]
  idleMs: number
  stallMs: number
  /** Said when the idle time is over. */
  timeoutMessage: string
  baseEnv?: NodeJS.ProcessEnv
  onEvent?: (e: CliEvent) => void
}

export function runCli(o: CliOptions): CliRun {
  const state: ChildState = { proc: null, cancelled: false }
  const events: CliEvent[] = []
  let timedOut: string | null = null
  let errorText: string | null = null
  let ended = false
  let lastLine = ''
  let idle: ReturnType<typeof setTimeout> | undefined
  let stall: ReturnType<typeof setTimeout> | undefined
  const clear = (): void => {
    clearTimeout(idle)
    clearTimeout(stall)
  }
  const giveUp = (why: string): void => {
    if (ended || state.cancelled) return
    timedOut = why
    clear()
    void stopChild(state, o.ctx)
  }
  const armIdle = (): void => {
    clearTimeout(idle)
    idle = setTimeout(() => giveUp(o.timeoutMessage), o.idleMs)
  }
  const armStall = (): void => {
    clearTimeout(stall)
    stall = setTimeout(() => giveUp(`RulZ AI Trainer was stuck at the same step for ${Math.round(o.stallMs / 60_000)} minutes, so it was stopped.`), o.stallMs)
  }
  const onLine = (line: string): void => {
    if (ended || timedOut || state.cancelled || !line.startsWith(LINE_PREFIX)) return
    let e: unknown
    try {
      e = JSON.parse(line.slice(LINE_PREFIX.length))
    } catch {
      return
    }
    if (!e || typeof e !== 'object' || Array.isArray(e) || typeof (e as { event?: unknown }).event !== 'string') return
    const ev = e as CliEvent
    armIdle()
    if (line !== lastLine) {
      lastLine = line
      armStall()
    }
    if (ev.event === 'error') errorText = typeof ev.message === 'string' && ev.message.trim() ? ev.message.slice(0, 500) : 'The scoring failed.'
    if (ev.event !== 'progress') events.push(ev)
    try {
      o.onEvent?.(ev)
    } catch {
      // a listener must not stop the run
    }
  }

  const conclude = (exit: ChildOutcome | null): CliOutcome => {
    ended = true
    clear()
    if (exit?.lost) return { kind: 'error', message: LOST, events }
    if (state.cancelled) return { kind: 'cancelled', events }
    if (errorText) return { kind: 'error', message: errorText, events }
    if (timedOut) return { kind: 'error', message: timedOut, events }
    if (!exit) return { kind: 'error', message: NOT_STARTED, events }
    if (exit.code === 0) return { kind: 'ok', events }
    return { kind: 'error', message: ranOutOfMemory(exit.code, exit.lastErrLine) ? OUT_OF_MEMORY : NO_RESULT, events }
  }

  armIdle()
  armStall()
  const env = pythonEnv({ CUDA_VISIBLE_DEVICES: '-1', ELECTRON_RUN_AS_NODE: undefined }, o.baseEnv)
  const done = runChild(state, o.ctx, { python: o.trainer.python, args: ['-m', 'rulztrainer.scorecli', ...o.args], cwd: o.trainer.dir, env }, onLine).then(
    conclude,
    () => conclude(null)
  )
  return {
    done,
    cancel() {
      if (ended || state.cancelled) return
      state.cancelled = true
      clear()
      void stopChild(state, o.ctx)
    }
  }
}
