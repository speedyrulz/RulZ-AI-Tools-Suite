// Runs the short-lived programs of the install and of the checks: output line by line, a time limit, and an end to the
// whole process tree when the work is stopped.
import { spawn, type ChildProcess } from 'node:child_process'
import { killTree } from '../engine/kill'
import { Lines } from '../engine/lines'

export interface RunOptions {
  cwd: string
  env: Record<string, string>
  timeoutMs: number
  signal?: AbortSignal
  onLine?: (line: string) => void
}

export interface RunResult {
  /** null when it did not start or was ended here. */
  code: number | null
  stdout: string
  /** The last lines of both streams, oldest first. */
  lines: string[]
  /** Why it did not start. */
  error: Error | null
  timedOut: boolean
}

export type Run = (command: string, args: string[], options: RunOptions) => Promise<RunResult>

const KEEP_LINES = 100
/** After a kill the result comes at the latest after this time, also when Windows never reports the end. */
const AFTER_KILL_MS = 10_000

export class Runner {
  private readonly running = new Set<ChildProcess>()
  private closed = false

  constructor(
    private readonly start: (command: string, args: string[], o: { cwd: string; env: Record<string, string> }) => ChildProcess = (command, args, o) =>
      spawn(command, args, { ...o, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] })
  ) {}

  /** Runs a program to its end. Never rejects. */
  readonly run: Run = (command, args, o) =>
    new Promise((resolve) => {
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
        resolve({ code: timedOut || o.signal?.aborted ? null : code, stdout, lines, error, timedOut })
      }
      const stop = (): void => {
        killTree(child)
        late ??= setTimeout(() => finish(null), AFTER_KILL_MS)
      }
      const limit = setTimeout(() => {
        timedOut = true
        stop()
      }, o.timeoutMs)
      o.signal?.addEventListener('abort', stop)

      const take = (line: string): void => {
        lines.push(line)
        if (lines.length > KEEP_LINES) lines.shift()
        o.onLine?.(line)
      }
      // Each stream keeps its own unfinished line, so that the two never run into each other.
      const out = new Lines((line) => {
        stdout += `${line}\n`
        take(line)
      })
      const err = new Lines(take, true)
      child.stdout?.on('data', (chunk: Buffer) => out.push(chunk))
      child.stderr?.on('data', (chunk: Buffer) => err.push(chunk))
      child.once('error', (e) => finish(null, e))
      child.once('close', (code) => {
        out.end()
        err.end()
        finish(code)
      })
    })

  /** Ends everything that still runs, before it returns, and starts nothing more. */
  killAllSync(): void {
    this.closed = true
    for (const child of this.running) killTree(child, true)
    this.running.clear()
  }
}
