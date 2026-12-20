// The child-process core shared by the services that run a Python script in WSL (Extract a LoRA, Compare models): start it,
// split its output into lines, learn its pid and start time (RULZ_PID / RULZ_START, which the script prints first), and
// stop it with SIGINT and then SIGKILL, by pid + start time, so a reused pid is never signalled.
import { StringDecoder } from 'node:string_decoder'
import { LineSplitter } from '../quant/logic'
import { buildQuantStopScript } from '../quant/scripts'
import type { WslRunner } from '../server/wsl'

/** The running Python process. A signal goes only to this pid with this start time. */
export interface Proc {
  pid: number | null
  start: string | null
  exited: boolean
  stopping: boolean
  /** Ends the wait when the process cannot be reached any more. */
  giveUp: () => void
}

/** What a service keeps for its running job. */
export interface ChildState {
  proc: Proc | null
  cancelled: boolean
}

export interface ChildContext {
  wsl: WslRunner
  distro: string
  /** How long after SIGINT a still running process is killed. */
  killMs: number
}

export interface ChildOutcome {
  code: number | null
  /** The process could not be reached to stop it, so it is not known whether it ended. */
  lost: boolean
  /** The last non-empty line of stderr. */
  lastErrLine: string
}

/** SIGINT to this job's process, SIGKILL when it is still there after killMs; then stop waiting for it. */
export async function stopChild(state: ChildState, ctx: ChildContext): Promise<void> {
  const p = state.proc
  if (!p || p.exited || p.stopping) return
  // Not named yet: the start line calls this again. Without one, stop waiting after a while.
  const named = p.pid !== null && p.start !== null
  const wait = (): Promise<void> => new Promise((r) => setTimeout(r, ctx.killMs))
  if (!named) {
    await wait()
    if (!p.exited && !p.stopping) p.giveUp()
    return
  }
  p.stopping = true
  for (const signal of ['INT', 'KILL'] as const) {
    await ctx.wsl.run(ctx.distro, buildQuantStopScript(p.pid as number, signal, p.start as string), { timeoutMs: 15000 }).catch(() => undefined)
    if (p.exited) return
    await wait()
    if (p.exited) return
  }
  p.giveUp()
}

/** Runs the script to its end. `onLine` gets every stdout line except the pid and start lines. */
export async function runChild(state: ChildState, ctx: ChildContext, script: string, onLine: (line: string) => void): Promise<ChildOutcome> {
  let lastErrLine = ''
  let lost = false
  const code = await new Promise<number | null>((resolve, reject) => {
    const child = ctx.wsl.spawn(ctx.distro, script)
    const proc: Proc = { pid: null, start: null, exited: false, stopping: false, giveUp: () => undefined }
    state.proc = proc
    const onOut = (line: string): void => {
      let m = /^RULZ_PID=(\d+)$/.exec(line)
      if (m) {
        proc.pid = Number(m[1])
        return
      }
      m = /^RULZ_START=(\d+)$/.exec(line)
      if (m) {
        proc.start = m[1]
        // Cancelled before the process could be named.
        if (state.cancelled) void stopChild(state, ctx)
        return
      }
      onLine(line)
    }
    const onErr = (line: string): void => {
      if (line.trim()) lastErrLine = line.trim()
    }
    const streams = [
      { from: child.stdout, dec: new StringDecoder('utf8'), split: new LineSplitter(), handle: onOut },
      { from: child.stderr, dec: new StringDecoder('utf8'), split: new LineSplitter(), handle: onErr }
    ]
    for (const st of streams) {
      st.from?.on('data', (c: Buffer | string) => {
        for (const l of st.split.push(typeof c === 'string' ? c : st.dec.write(c))) st.handle(l.replace(/\0/g, ''))
      })
    }
    const finish = (exit: number | null): void => {
      if (proc.exited) return
      for (const st of streams) for (const l of [...st.split.push(st.dec.end()), ...st.split.flush()]) st.handle(l.replace(/\0/g, ''))
      proc.exited = true
      state.proc = null
      resolve(exit)
    }
    proc.giveUp = () => {
      lost = true
      child.kill()
      finish(null)
    }
    child.on('error', (e) => {
      proc.exited = true
      state.proc = null
      reject(new Error(`WSL could not be started: ${e.message}`))
    })
    child.on('close', finish)
  })
  return { code, lost, lastErrLine }
}
