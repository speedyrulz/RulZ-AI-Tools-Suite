// Runs the short-lived programs that installing and checking Basalt needs (basalt.exe, uv, Windows' tar): output line by
// line, a time limit, and an end to the whole process tree when the work is stopped.
import { spawn, type ChildProcess } from 'node:child_process'
import { killTree } from '../engine/process'

export type SpawnChild = (command: string, args: string[], opts: { cwd: string; env: NodeJS.ProcessEnv }) => ChildProcess

export interface RunOptions {
  cwd: string
  env: NodeJS.ProcessEnv
  timeoutMs: number
  signal?: AbortSignal
  onLine?: (line: string) => void
}

export interface RunResult {
  /** Null when it did not start or was ended here. */
  code: number | null
  stdout: string
  /** The last lines of both streams, oldest first. */
  lines: string[]
  /** Why it did not start. */
  error: Error | null
  timedOut: boolean
}

const KEEP_LINES = 60
/** After a kill the result comes at the latest after this time, also when Windows never reports the end. */
const AFTER_KILL_MS = 10_000

const spawnHidden: SpawnChild = (command, args, opts) => spawn(command, args, { ...opts, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] })

export class Runner {
  private readonly running = new Set<ChildProcess>()
  private closed = false

  constructor(
    private readonly start: SpawnChild = spawnHidden,
    private readonly kill: (pid: number | undefined, sync?: boolean) => void = killTree
  ) {}

  /** Runs a program to its end. Never rejects. */
  run(command: string, args: string[], o: RunOptions): Promise<RunResult> {
    return new Promise((resolve) => {
      let stdout = ''
      const lines: string[] = []
      const nothing = (error: Error | null): RunResult => ({ code: null, stdout, lines, error, timedOut: false })
      if (this.closed || o.signal?.aborted) return resolve(nothing(null))
      let child: ChildProcess
      try {
        child = this.start(command, args, { cwd: o.cwd, env: o.env })
      } catch (e) {
        return resolve(nothing(e as Error))
      }
      this.running.add(child)
      let timedOut = false
      let settled = false
      let late: NodeJS.Timeout | undefined
      const finish = (code: number | null, error: Error | null = null): void => {
        if (settled) return
        settled = true
        clearTimeout(limit)
        clearTimeout(late)
        o.signal?.removeEventListener('abort', stop)
        this.running.delete(child)
        resolve({ code: timedOut ? null : code, stdout, lines, error, timedOut })
      }
      const stop = (): void => {
        this.kill(child.pid)
        late ??= setTimeout(() => finish(null), AFTER_KILL_MS)
      }
      const limit = setTimeout(() => {
        timedOut = true
        stop()
      }, o.timeoutMs)
      o.signal?.addEventListener('abort', stop)

      const take = (line: string): void => {
        if (!line.trim()) return
        lines.push(line)
        if (lines.length > KEEP_LINES) lines.shift()
        o.onLine?.(line)
      }
      // Each stream keeps its own unfinished line, so that the two never run into each other.
      const rests: (() => void)[] = []
      for (const stream of [child.stdout, child.stderr]) {
        if (!stream) continue
        let rest = ''
        stream.setEncoding('utf8')
        stream.on('data', (text: string) => {
          if (stream === child.stdout) stdout += text
          const parts = (rest + text).split(/\r?\n/)
          rest = parts.pop() ?? ''
          parts.forEach(take)
        })
        rests.push(() => take(rest))
      }
      child.once('error', (e) => finish(null, e))
      child.once('close', (code) => {
        rests.forEach((last) => last())
        finish(code)
      })
    })
  }

  /** Ends everything that still runs, before it returns, and starts nothing more; for the quit teardown. */
  killAllSync(): void {
    this.closed = true
    for (const child of this.running) this.kill(child.pid, true)
    this.running.clear()
  }
}
