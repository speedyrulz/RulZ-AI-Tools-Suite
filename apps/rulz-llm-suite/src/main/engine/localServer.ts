// The local ServerHandle: a llama-server (or Basalt) child process on this PC, plus the pid file and orphan cleanup that only
// make sense for processes of this PC (docs/vast-design.md, section 7).
import { spawn, type ChildProcess } from 'node:child_process'
import { dirname } from 'node:path'
import { readJson, writeJsonAtomic } from '../util/jsonFile'
import { sendCtrlBreak } from './ctrlBreak'
import { engineEnv, isPidAlive, killTree, serverPids } from './process'
import type { NormalClose, ServerExit, ServerHandle } from './serverHandle'

/** How long stop() waits for llama-server to exit after the first kill, and again after a forced one. */
export const UNLOAD_WAIT_MS = 8000
export const FORCED_UNLOAD_WAIT_MS = 5000
/** How long a normal close may go on without any progress, and in total, before the server is killed after all. */
export const CLOSE_QUIET_MS = 15_000
export const CLOSE_TOTAL_MS = 60_000
const CLOSE_POLL_MS = 500
/** How long the last output may still arrive after the process has ended. */
const LAST_OUTPUT_MS = 250

export interface LocalServerOptions {
  exe: string
  args: string[]
  port: number
  /** The folder it runs in; its own when left out. */
  cwd?: string
  /** engineEnv() when left out. */
  env?: NodeJS.ProcessEnv
  /** Starts the server; injectable for tests. */
  spawnServer?: (exe: string, args: string[], where: { cwd: string; env: NodeJS.ProcessEnv }) => ChildProcess
  /** Kills a server's process tree (`force` = synchronous); injectable for tests. */
  killProcess?: (proc: ChildProcess, force: boolean) => void
  /** Overrides the stop waits [first, after forcing] in ms; for tests. */
  unloadWaitMs?: [number, number]
  /** Asks the server to shut down normally, once; true when it was asked. Injectable for tests. */
  sendBreak?: (proc: ChildProcess) => Promise<boolean>
  /** Overrides the normal close limits [without progress, in total] in ms; for tests. */
  closeWaitMs?: [number, number]
}

/** Starts a model's server as a child process of the app. */
export function startLocalServer(opts: LocalServerOptions): ServerHandle {
  const where = { cwd: opts.cwd ?? dirname(opts.exe), env: opts.env ?? engineEnv() }
  const proc = opts.spawnServer ? opts.spawnServer(opts.exe, opts.args, where) : spawn(opts.exe, opts.args, { ...where, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] })
  return new LocalServerHandle(proc, opts.port, opts)
}

export class LocalServerHandle implements ServerHandle {
  readonly pid: number | null
  /** Output from before anyone listened; delivered to the first listener. */
  private early: string[] | null = []
  private outputFns: ((chunk: string) => void)[] = []
  private exitFns: ((exit: ServerExit) => void)[] = []
  private exitInfo: ServerExit | null = null
  private waiters: (() => void)[] = []
  /** The stop under way, or done: every further call joins it. Cleared when it failed, so that it can be tried again. */
  private stopping: Promise<void> | null = null
  /** It was asked to close normally. Never twice: a second Ctrl+Break ends llama-server at once. */
  private asked = false
  /** Counts output, as a sign of progress during a normal close. */
  private chunks = 0

  constructor(
    private readonly proc: ChildProcess,
    readonly port: number,
    private readonly opts: Pick<LocalServerOptions, 'killProcess' | 'unloadWaitMs' | 'sendBreak' | 'closeWaitMs'> = {}
  ) {
    this.pid = proc.pid ?? null
    // Decoded as streams, so a character split between two chunks (non-ASCII file names) isn't garbled.
    proc.stdout?.setEncoding?.('utf8')
    proc.stderr?.setEncoding?.('utf8')
    proc.stdout?.on('data', (c: Buffer | string) => this.deliver(String(c)))
    proc.stderr?.on('data', (c: Buffer | string) => this.deliver(String(c)))
    // The leading newline ends whatever line was half written, like flushing the splitter would.
    proc.on('error', (err) => {
      this.deliver(`\n[failed to start] ${err.message}\n`)
      this.finish({ code: null })
    })
    proc.on('exit', (code) => {
      const end = (): void => {
        this.deliver(`\n[process exited with code ${code}]\n`)
        this.finish({ code })
      }
      // Its last output, which says why it ended, may arrive after this event; 'close' follows it. The timer is for a
      // pipe that something else keeps open.
      if (![proc.stdout, proc.stderr].some((s) => s?.readableEnded === false)) return end()
      const timer = setTimeout(end, LAST_OUTPUT_MS)
      proc.once('close', () => {
        clearTimeout(timer)
        end()
      })
    })
  }

  onOutput(fn: (chunk: string) => void): void {
    this.outputFns.push(fn)
    if (this.early) {
      const early = this.early
      this.early = null
      for (const c of early) fn(c)
    }
  }

  onExit(fn: (exit: ServerExit) => void): void {
    if (this.exitInfo) fn(this.exitInfo)
    else this.exitFns.push(fn)
  }

  reconnecting(): boolean {
    return false
  }

  stop(normal?: NormalClose): Promise<void> {
    this.stopping ??= this.end(normal).catch((err) => {
      this.stopping = null
      throw err
    })
    return this.stopping
  }

  private async end(normal?: NormalClose): Promise<void> {
    if (this.exitInfo) return
    if (normal && !this.asked) {
      this.asked = true
      await this.closeNormally(normal).catch((err) => console.error('Could not close llama-server normally:', err))
      if (this.exitInfo) return
    }
    this.kill(false)
    const [firstWait, forcedWait] = this.opts.unloadWaitMs ?? [UNLOAD_WAIT_MS, FORCED_UNLOAD_WAIT_MS]
    if (!(await this.waitExit(firstWait)) && isPidAlive(this.proc.pid)) {
      // Still holding its memory: force-kill the whole tree and wait again before the caller loads
      // the next model into the same VRAM.
      this.deliver('\n[did not exit in time; forcing]\n')
      this.kill(true)
      await this.waitExit(forcedWait)
    }
    // A process that never confirms its exit is treated as gone, as it always was here.
    if (!this.exitInfo) this.finish(isPidAlive(this.proc.pid) ? { code: null, assumed: true } : { code: null })
  }

  /** Asks for a normal shutdown and waits while it makes progress. Returns when it is gone, or when it has to be killed. */
  private async closeNormally(normal: NormalClose): Promise<void> {
    const ask = this.opts.sendBreak ?? askToClose
    if (!(await ask(this.proc))) {
      this.deliver('\n[could not ask it to close normally; ending it]\n')
      return
    }
    const [quiet, total] = this.opts.closeWaitMs ?? [CLOSE_QUIET_MS, CLOSE_TOTAL_MS]
    const poll = Math.min(CLOSE_POLL_MS, Math.max(1, quiet / 4))
    const start = Date.now()
    let moved = start
    let seen = ''
    let files = ''
    while (!this.exitInfo) {
      const now = Date.now()
      if (now - start >= total || now - moved >= quiet) {
        this.deliver('\n[did not close in time; ending it]\n')
        return
      }
      // A disk that does not answer is no progress, and must not hold up the limits.
      files = await Promise.race([normal.progress().catch(() => files), new Promise<string>((r) => setTimeout(() => r(files), poll * 2))])
      const state = `${this.chunks} ${files}`
      if (state !== seen) {
        seen = state
        moved = Date.now()
      }
      await this.waitExit(poll)
    }
  }

  detachSync(): void {
    this.kill(true)
  }

  private kill(force: boolean): void {
    if (this.opts.killProcess) this.opts.killProcess(this.proc, force)
    else killTree(this.proc.pid, force)
  }

  private deliver(chunk: string): void {
    if (this.exitInfo) return
    this.chunks++
    if (this.early) this.early.push(chunk)
    else for (const fn of this.outputFns) fn(chunk)
  }

  private finish(exit: ServerExit): void {
    if (this.exitInfo) return
    this.exitInfo = exit
    for (const w of this.waiters.splice(0)) w()
    for (const fn of this.exitFns.splice(0)) fn(exit)
  }

  /** Resolves true once the process exits, or false after `ms`. */
  private waitExit(ms: number): Promise<boolean> {
    return new Promise((resolve) => {
      if (this.exitInfo) return resolve(true)
      const timer = setTimeout(() => {
        this.waiters = this.waiters.filter((w) => w !== onExit)
        resolve(false)
      }, ms)
      const onExit = (): void => {
        clearTimeout(timer)
        resolve(true)
      }
      this.waiters.push(onExit)
    })
  }
}

/** A Ctrl+Break on Windows; elsewhere SIGTERM is a normal close already. */
async function askToClose(proc: ChildProcess): Promise<boolean> {
  if (!proc.pid) return false
  if (process.platform === 'win32') return sendCtrlBreak(proc.pid)
  return proc.kill('SIGTERM')
}

/** Writes the pids of the app's own server processes, so a crash can be cleaned up after. Never throws. */
export function savePidFile(path: string, pids: number[]): Promise<void> {
  return writeJsonAtomic(path, pids).catch(() => undefined)
}

/** Kills the servers (of llama.cpp and of Basalt) left behind if the app crashed last time. */
export async function killOrphanProcesses(path: string): Promise<void> {
  // A locked PID file mustn't stop the app from starting; orphans then wait for the next start.
  const pids = await readJson<number[]>(path, []).catch(() => [] as number[])
  if (!pids.length) return
  // One process listing per program for all of them; only PIDs that still belong to one of the two are killed.
  const live = new Set([...serverPids('llama-server'), ...serverPids('basalt')])
  for (const pid of pids) if (live.has(pid)) killTree(pid, true)
}
