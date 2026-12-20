import { spawn, type ChildProcess } from 'node:child_process'
import { knownEvent, LINE_MAX, readLine, type JobEvent } from '@shared/flow/contract'

/** A job command as it is started: `<program> <args> run --kind ... --request ...`. */
export interface CommandSpec {
  program: string
  args: string[]
  cwd: string
  /** Every line it prints, cut off at LINE_MAX. */
  onLine: (line: string) => void
  /** A valid event on its stdout. Unknown ones are left out. */
  onEvent: (e: JobEvent) => void
}

export interface CommandEnd {
  /** Null when it could not be started, or was ended without a code. */
  code: number | null
  /** The last valid event it printed. */
  last: JobEvent | null
  endedAt: number
  /** Why it could not be started. */
  notStarted?: string
}

export interface Running {
  /** Null when it could not be started. */
  pid: number | null
  startedAt: number
  startedBy: number
  ended: Promise<CommandEnd>
  /** Closes its input: for the command, the runner is gone. */
  letGo(): void
  /** Ends this one program, not what it started. */
  kill(): void
}

/**
 * Turns a stream into lines without keeping more than LINE_MAX of one, however long it is. `whole` is false for a line
 * that was cut off.
 */
export function cappedLines(onLine: (line: string, whole: boolean) => void, max = LINE_MAX): { write: (chunk: Buffer) => void; end: () => void } {
  let parts: Buffer[] = []
  let size = 0
  let cut = false
  const take = (b: Buffer): void => {
    const room = max - size
    if (b.length > room) cut = true
    // (a copy: a slice would keep its whole chunk in memory)
    if (room > 0 && b.length) parts.push(Buffer.from(b.subarray(0, room)))
    size += Math.min(b.length, room)
  }
  const flush = (): void => {
    const line = Buffer.concat(parts).toString('utf8')
    const whole = !cut
    parts = []
    size = 0
    cut = false
    if (line.trim()) onLine(line, whole)
  }
  return {
    write(chunk) {
      let from = 0
      for (let i = 0; i < chunk.length; i++) {
        // (a lone \r too, as progress bars use; neither byte is ever part of another character in UTF-8)
        if (chunk[i] !== 10 && chunk[i] !== 13) continue
        take(chunk.subarray(from, i))
        flush()
        from = i + 1
      }
      take(chunk.subarray(from))
    },
    end: flush
  }
}

/** How long the last lines are waited for once the program has ended: what it started may hold its output open for days. */
const DRAIN_MS = 2000

export function commandEnv(env: NodeJS.ProcessEnv): NodeJS.ProcessEnv {
  const out: NodeJS.ProcessEnv = { ...env, RULZ_BACKGROUND: '1', PYTHONUTF8: '1', PYTHONUNBUFFERED: '1' }
  // (the runner itself is the launcher's program in Node mode; an Electron app a command starts must not be)
  for (const k of Object.keys(out)) if (k.toUpperCase() === 'ELECTRON_RUN_AS_NODE') delete out[k]
  return out
}

/** Starts a job command. Its input is a pipe that is held open and never written to: its end means the runner is gone. */
export function startCommand(spec: CommandSpec): Running {
  const startedAt = Date.now()
  let child: ChildProcess
  let last: JobEvent | null = null
  const failed = (why: string): Running => ({
    pid: null, startedAt, startedBy: Date.now(), ended: Promise.resolve({ code: null, last: null, endedAt: Date.now(), notStarted: why }),
    letGo: () => undefined, kill: () => undefined
  })
  try {
    child = spawn(spec.program, spec.args, { cwd: spec.cwd, env: commandEnv(process.env), stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true })
  } catch (e) {
    return failed(e instanceof Error ? e.message : String(e))
  }
  const startedBy = Date.now()
  /** Its end was told: what it left running may go on printing, but speaks for it no more. */
  let over = false
  const out = cappedLines((line, whole) => {
    spec.onLine(line)
    if (over) return
    const e = whole ? readLine(line) : null
    if (!e || !knownEvent(e.event)) return
    last = e
    spec.onEvent(e)
  })
  const err = cappedLines((line) => spec.onLine(line))
  // Always read, also after the end: a program it left running must not be stopped by a full pipe.
  child.stdout?.on('data', out.write)
  child.stderr?.on('data', err.write)
  for (const s of [child.stdin, child.stdout, child.stderr]) s?.on('error', () => undefined)

  const ended = new Promise<CommandEnd>((resolve) => {
    const settle = (end: Omit<CommandEnd, 'last' | 'endedAt'>, endedAt: number): void => {
      if (over) return
      // (a last line without its end still counts)
      out.end()
      err.end()
      over = true
      resolve({ ...end, last, endedAt })
    }
    // (an error after the start, such as a failed kill, ends nothing)
    child.on('error', (e) => {
      if (child.pid === undefined) settle({ code: null, notStarted: e.message }, Date.now())
    })
    child.on('exit', (code) => {
      const endedAt = Date.now()
      child.on('close', () => settle({ code }, endedAt))
      setTimeout(() => settle({ code }, endedAt), DRAIN_MS)
    })
  })
  return {
    pid: child.pid ?? null,
    startedAt,
    startedBy,
    ended,
    letGo: () => void child.stdin?.destroy(),
    kill: () => void child.kill()
  }
}
