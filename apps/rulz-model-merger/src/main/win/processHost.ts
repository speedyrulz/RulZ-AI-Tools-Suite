// Runs a program through engine/win/winhost.py: inside a Windows job object that ends the program and everything it
// started as soon as winhost ends (the app closes winhost's stdin, the app is gone, or winhost is killed), with an
// optional per-process memory limit, without any window.
//
// Stop order (stop()): Ctrl+C through engine/win/ctrlc.py to the process the program really runs as, wait; then close
// winhost's stdin (the job closes and Windows ends the whole tree), wait; then end winhost itself, wait. `done`
// resolves only once the process has exited.
//
// No step can reach another program that got a process number after ours ended:
// - Ctrl+C names the process by number AND creation time (winhost's real_created); ctrlc.py checks both on an open
//   handle and sends nothing when they differ. winhost also keeps that process open while it runs.
// - The last step ends winhost through Node's own handle to it (ChildProcess.kill: TerminateProcess on that handle),
//   never by number; Windows then ends everything in winhost's job (the tree). Once winhost's own exit was seen,
//   nothing is sent at all.
import { execFile, spawn, type ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { win32 } from 'node:path'
import { StringDecoder } from 'node:string_decoder'

/** What winhost says about the program it started (its first stdout line). */
export interface WinhostInfo {
  winhostPid: number
  /** The process winhost started (for a venv's python.exe: the small launcher). */
  targetPid: number
  /** The process the program really runs as (for a venv: the interpreter the launcher started). */
  realPid: number
  /**
   * realPid's creation time as winhost read it from its own handle, in processInfo.ts's form (UTC, ISO 8601, 7
   * decimals). Null or absent: unknown, and then no Ctrl+C is sent (a process number alone is not proof).
   */
  realCreated?: string | null
  /** True when targetPid is a venv launcher and realPid its interpreter. */
  launcher: boolean
  memLimit: number
}

export interface HostedSpec {
  /** The Python that runs winhost.py (the same as the program's, so no other Python is needed). */
  python: string
  /** Folder with winhost.py and ctrlc.py (engine/win). */
  helpersDir: string
  /** The program and its arguments. */
  target: string[]
  cwd?: string
  /** The whole environment for winhost and the program (see pythonEnv). */
  env?: NodeJS.ProcessEnv
  /** Per-process memory limit (job object); 0 or undefined: none. A process over it gets a MemoryError. */
  memLimitBytes?: number
}

export interface StopOptions {
  /** How long to wait after Ctrl+C before winhost's stdin is closed. 0: skip Ctrl+C. */
  ctrlCTimeoutMs: number
  /** How long to wait after closing stdin before taskkill. Default 5 s. */
  closeTimeoutMs?: number
  /** How long to wait after taskkill. Default 5 s. */
  killTimeoutMs?: number
}

/** 'taskkill' (the name is kept for callers): winhost was ended through its own handle and the job ended the tree. */
export type StopStep = 'already' | 'ctrl-c' | 'stdin-closed' | 'taskkill'

export interface StopResult {
  /** The process has exited. False only when even taskkill did not end it in time. */
  exited: boolean
  /** The step that ended it (or the last one tried). */
  step: StopStep
}

export interface HostedExit {
  code: number | null
  signal: NodeJS.Signals | null
}

/** Ways a process host reaches Windows; replaced by fakes in tests. */
export interface ProcessHostDeps {
  spawn?: (file: string, args: string[], opts: { cwd?: string; env?: NodeJS.ProcessEnv }) => ChildProcess
  /** Runs ctrlc.py for `pid` with its creation time; resolves with its exit code (null when it could not run). */
  sendCtrlC?: (pid: number, created: string) => Promise<number | null>
  /** Ends winhost. Default: ChildProcess.kill (TerminateProcess on Node's own handle, never by number). */
  endHost?: (child: ChildProcess) => boolean
  /** How long after winhost's exit the pipes may stay open before `done` resolves anyway. Default 2 s. */
  drainMs?: number
}

export const CTRLC_EXIT = { ok: 0, badArgs: 2, notWindows: 9, attachFailed: 10, sendFailed: 11, notThatProcess: 12 } as const

/** processInfo.ts's form of a creation time; anything else is not passed on. */
const CREATED_RE = /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d{1,7})?Z$/

/** Runs a small Windows program hidden; resolves with its exit code, or null when it could not start or timed out. */
export function runHidden(file: string, args: string[], opts: { env?: NodeJS.ProcessEnv; timeoutMs?: number } = {}): Promise<number | null> {
  return new Promise((resolve) => {
    execFile(file, args, { windowsHide: true, env: opts.env, timeout: opts.timeoutMs ?? 15_000 }, (err) => {
      if (!err) return resolve(0)
      const code = (err as NodeJS.ErrnoException & { code?: unknown }).code
      resolve(typeof code === 'number' ? code : null)
    })
  })
}

/**
 * Ctrl+C to the console of `pid` through ctrlc.py (`python -I ctrlc.py --send-ctrl-c <pid> [--created <time>]`). With
 * `created` (processInfo.ts's form), ctrlc.py sends it only when the process with that number was created then
 * (exit 12 otherwise), checked on an open handle so the number cannot pass on in between.
 */
export function sendCtrlC(python: string, helpersDir: string, pid: number, env?: NodeJS.ProcessEnv, created?: string): Promise<number | null> {
  if (!Number.isInteger(pid) || pid <= 0) return Promise.resolve(CTRLC_EXIT.badArgs)
  if (created !== undefined && !CREATED_RE.test(created)) return Promise.resolve(CTRLC_EXIT.badArgs)
  const when = created !== undefined ? ['--created', created] : []
  return runHidden(python, ['-I', win32.join(helpersDir, 'ctrlc.py'), '--send-ctrl-c', String(pid), ...when], { env, timeoutMs: 15_000 })
}

/** Ends a process and every process it started (`taskkill /PID <pid> /T /F`). */
export async function killProcessTree(pid: number): Promise<boolean> {
  if (!Number.isInteger(pid) || pid <= 0) return false
  return (await runHidden('taskkill.exe', ['/PID', String(pid), '/T', '/F'], { timeoutMs: 15_000 })) === 0
}

/** winhost's arguments: `-I <helpers>\winhost.py [--mem-limit-bytes N] -- <program> [args...]`. */
export function winhostArgs(spec: Pick<HostedSpec, 'helpersDir' | 'target' | 'memLimitBytes'>): string[] {
  if (!spec.target.length) throw new Error('No program was given to start.')
  const mem = spec.memLimitBytes && spec.memLimitBytes > 0 ? ['--mem-limit-bytes', String(Math.floor(spec.memLimitBytes))] : []
  return ['-I', win32.join(spec.helpersDir, 'winhost.py'), ...mem, '--', ...spec.target]
}

/** Parses winhost's first line. Throws with winhost's own message for a "winhost-error" line. */
export function parseWinhostLine(line: string): WinhostInfo {
  let o: Record<string, unknown>
  try {
    o = JSON.parse(line) as Record<string, unknown>
  } catch {
    throw new Error(`The process host said something unexpected: ${line.slice(0, 300)}`)
  }
  if (o.event === 'winhost-error') throw new Error(typeof o.message === 'string' ? o.message : 'The process host could not start the program.')
  const n = (v: unknown): number => (typeof v === 'number' && Number.isInteger(v) && v > 0 ? v : 0)
  if (o.event !== 'winhost' || !n(o.real_pid) || !n(o.target_pid)) throw new Error(`The process host said something unexpected: ${line.slice(0, 300)}`)
  return {
    winhostPid: n(o.winhost_pid),
    targetPid: n(o.target_pid),
    realPid: n(o.real_pid),
    realCreated: typeof o.real_created === 'string' && CREATED_RE.test(o.real_created) ? o.real_created : null,
    launcher: o.launcher === true,
    memLimit: typeof o.mem_limit === 'number' ? o.mem_limit : 0
  }
}

const MAX_FIRST_LINE = 64 * 1024

/**
 * A program started through winhost. Events: 'stdout' and 'stderr' (decoded text of the program; winhost's own first
 * line is never emitted), 'info' (WinhostInfo), 'exit' (HostedExit, once).
 */
export class HostedProcess extends EventEmitter {
  readonly child: ChildProcess
  /** Resolves with winhost's info; rejects when winhost ends or fails before saying it (with winhost's message). */
  readonly started: Promise<WinhostInfo>
  /** Resolves once the process has exited (and its output was read, or after a short grace). Never rejects. */
  readonly done: Promise<HostedExit>
  private infoValue: WinhostInfo | null = null
  private exitValue: HostedExit | null = null
  /** winhost's own 'exit' (or a failed spawn) was seen: from then on nothing is sent to any process number. */
  private hostGone = false
  private firstLine = ''
  private firstDone = false
  private stopping: Promise<StopResult> | null = null
  private resolveStarted!: (i: WinhostInfo) => void
  private rejectStarted!: (e: Error) => void
  private resolveDone!: (e: HostedExit) => void
  private startError: string | null = null

  constructor(
    private readonly spec: HostedSpec,
    private readonly deps: ProcessHostDeps = {}
  ) {
    super()
    this.started = new Promise<WinhostInfo>((res, rej) => {
      this.resolveStarted = res
      this.rejectStarted = rej
    })
    this.started.catch(() => undefined) // a caller that never asks must not see an unhandled rejection
    this.done = new Promise<HostedExit>((res) => (this.resolveDone = res))
    const doSpawn =
      deps.spawn ??
      ((file, args, opts) =>
        spawn(file, args, { cwd: opts.cwd, env: opts.env, windowsHide: true, detached: false, stdio: ['pipe', 'pipe', 'pipe'] }))
    this.child = doSpawn(spec.python, winhostArgs(spec), { cwd: spec.cwd, env: spec.env })
    const outDec = new StringDecoder('utf8')
    const errDec = new StringDecoder('utf8')
    this.child.stdout?.on('data', (c: Buffer | string) => this.onStdout(typeof c === 'string' ? c : outDec.write(c)))
    this.child.stderr?.on('data', (c: Buffer | string) => {
      const text = typeof c === 'string' ? c : errDec.write(c)
      if (!this.firstDone) this.startError = `${this.startError ?? ''}${text}`.slice(-4000)
      if (text) this.emit('stderr', text)
    })
    // Nothing is ever written to winhost's stdin; an error on it (the pipe closed) is expected at the end.
    this.child.stdin?.on('error', () => undefined)
    let graceTimer: ReturnType<typeof setTimeout> | null = null
    const finish = (code: number | null, signal: NodeJS.Signals | null): void => {
      if (this.exitValue) return
      if (graceTimer) clearTimeout(graceTimer)
      this.exitValue = { code, signal }
      const tail = outDec.end()
      if (tail) this.onStdout(tail)
      if (!this.firstDone) {
        this.firstDone = true
        const said = this.startError?.trim()
        this.rejectStarted(new Error(said ? `The program could not be started: ${said}` : `The program ended before it started (exit code ${code ?? signal ?? 'unknown'}).`))
      }
      this.emit('exit', this.exitValue)
      this.resolveDone(this.exitValue)
    }
    this.child.once('error', (e) => {
      this.hostGone = true
      this.startError = e.message
      finish(null, null)
    })
    // 'close' comes once the pipes are closed too; 'exit' plus a short grace covers pipes another program keeps open.
    // `done` can lag 'exit' by that grace, so whether winhost has ended is its own flag, set at 'exit'.
    this.child.once('exit', (code, signal) => {
      this.hostGone = true
      graceTimer = setTimeout(() => finish(code, signal), deps.drainMs ?? 2000)
    })
    this.child.once('close', (code, signal) => {
      this.hostGone = true
      finish(code, signal)
    })
  }

  get pid(): number | undefined {
    return this.child.pid
  }

  info(): WinhostInfo | null {
    return this.infoValue
  }

  hasExited(): boolean {
    return this.exitValue !== null
  }

  private onStdout(text: string): void {
    if (!text) return
    if (this.firstDone) {
      this.emit('stdout', text)
      return
    }
    this.firstLine += text
    const nl = this.firstLine.indexOf('\n')
    if (nl < 0) {
      if (this.firstLine.length > MAX_FIRST_LINE) this.failFirst(new Error('The process host did not say which process it started.'))
      return
    }
    const line = this.firstLine.slice(0, nl).replace(/\r$/, '')
    const rest = this.firstLine.slice(nl + 1)
    this.firstLine = ''
    this.firstDone = true
    try {
      this.infoValue = parseWinhostLine(line)
    } catch (e) {
      this.failFirst(e as Error, true)
      if (rest) this.emit('stdout', rest)
      return
    }
    this.resolveStarted(this.infoValue)
    this.emit('info', this.infoValue)
    if (rest) this.emit('stdout', rest)
  }

  private failFirst(e: Error, already = false): void {
    if (!already) this.firstDone = true
    this.rejectStarted(e)
    this.closeStdin() // never keep a program running whose host cannot be understood
  }

  /** Closes winhost's stdin: winhost exits and Windows ends every process in its job. */
  closeStdin(): void {
    try {
      this.child.stdin?.end()
      this.child.stdin?.destroy()
    } catch {
      // already closed
    }
  }

  private waitExit(ms: number): Promise<boolean> {
    if (this.exitValue) return Promise.resolve(true)
    return new Promise((resolve) => {
      const timer = setTimeout(() => resolve(this.exitValue !== null), ms)
      void this.done.then(() => {
        clearTimeout(timer)
        resolve(true)
      })
    })
  }

  /**
   * Ctrl+C, then closing stdin, then ending winhost; each after a wait. Calls while a stop runs get the same result; a call
   * after one that could not confirm the end takes the steps again (they only ever reach this process).
   */
  stop(opts: StopOptions): Promise<StopResult> {
    if (this.exitValue) return Promise.resolve({ exited: true, step: 'already' })
    this.stopping ??= this.runStop(opts).then((r) => {
      if (!r.exited) this.stopping = null
      return r
    })
    return this.stopping
  }

  private async runStop(opts: StopOptions): Promise<StopResult> {
    if (this.hostGone) {
      // winhost has ended (only its output may still be draining): nothing to send, nothing was ended by this stop.
      await this.done
      return { exited: true, step: 'already' }
    }
    const info = this.infoValue
    // Only with the creation time: ctrlc.py then refuses a process number that belongs to another program now.
    if (info?.realCreated && opts.ctrlCTimeoutMs > 0 && !this.hostGone) {
      const created = info.realCreated
      const send =
        this.deps.sendCtrlC ?? ((pid: number, when: string) => sendCtrlC(this.spec.python, this.spec.helpersDir, pid, this.spec.env, when))
      await send(info.realPid, created).catch(() => null)
      if (await this.waitExit(opts.ctrlCTimeoutMs)) return { exited: true, step: 'ctrl-c' }
    }
    this.closeStdin()
    if (await this.waitExit(opts.closeTimeoutMs ?? 5000)) return { exited: true, step: 'stdin-closed' }
    // Through Node's own handle to winhost, never by number, and not at all once winhost's exit was seen.
    if (!this.hostGone) {
      const endHost = this.deps.endHost ?? ((c: ChildProcess) => c.kill('SIGKILL'))
      try {
        endHost(this.child)
      } catch {
        // already gone
      }
    }
    return { exited: await this.waitExit(opts.killTimeoutMs ?? 5000), step: 'taskkill' }
  }
}

export function startHostedProcess(spec: HostedSpec, deps?: ProcessHostDeps): HostedProcess {
  return new HostedProcess(spec, deps)
}

// ---- a run that rents a machine ----

/** How long winhost --rental waits for the program after the app let go of it, before it ends (its default as well). */
export const RENTAL_GRACE_SECONDS = 900

export type RentalSpec = Omit<HostedSpec, 'memLimitBytes'>

export interface RentalStop {
  /** winhost said the Ctrl+C reached the program (now or by an earlier request). */
  delivered: boolean
  /** The program had ended already, or ended while this was asked. */
  ended: boolean
}

/** Ways a rental process reaches Windows; replaced by fakes in tests. */
export interface RentalProcessDeps {
  spawn?: ProcessHostDeps['spawn']
  /** How long a stop request waits for winhost's answer. Default 30 s. */
  stopAnswerMs?: number
}

/** What a service may do with a run that rents a machine. There is deliberately no way to end it by force. */
export interface RentalProcess extends EventEmitter {
  readonly started: Promise<WinhostInfo>
  readonly done: Promise<HostedExit>
  info(): WinhostInfo | null
  hasExited(): boolean
  neverStarted(): boolean
  requestStop(): Promise<RentalStop>
  letGo(): void
}

/** `-I <helpers>\winhost.py --rental --grace-seconds 900 -- <program> [args...]`. */
export function rentalHostArgs(spec: Pick<RentalSpec, 'helpersDir' | 'target'>): string[] {
  if (!spec.target.length) throw new Error('No program was given to start.')
  return ['-I', win32.join(spec.helpersDir, 'winhost.py'), '--rental', '--grace-seconds', String(RENTAL_GRACE_SECONDS), '--', ...spec.target]
}

/** winhost's answer to a stop, on stderr. It can follow a piece of the program's own unfinished line. */
const HOST_STOP_RE = /RULZ_HOST_STOP (\{[^{}]*\})[ \t]*$/

function parseHostStop(json: string): boolean | null {
  try {
    const o = JSON.parse(json) as { sent?: unknown; why?: unknown }
    return typeof o.sent === 'boolean' && (o.why === 'asked' || o.why === 'app-gone') ? o.sent : null
  } catch {
    return null
  }
}

/**
 * A program that rents a machine, started through `winhost.py --rental`. Ending it by force could leave the machine
 * running, so this type has no kill, no close-the-job and no tree kill, and it hands out no handle to one (the child is
 * private): it can only be asked to stop (requestStop: one Ctrl+C, after which the engine destroys the machine and ends
 * by itself) or be let go (letGo: winhost sends that Ctrl+C when none was delivered and gives the program the grace time).
 *
 * Events: 'stdout' and 'stderr' (the program's text; winhost's first line and its RULZ_HOST_STOP lines are never
 * emitted), 'info', 'exit' (once).
 */
class RentalHost extends EventEmitter implements RentalProcess {
  /** Resolves with winhost's info; rejects when winhost ends or fails before saying it. */
  readonly started: Promise<WinhostInfo>
  /** Resolves once the program and its host have ended and all output was read. Never rejects. */
  readonly done: Promise<HostedExit>
  readonly #child: ChildProcess
  readonly #answerMs: number
  #info: WinhostInfo | null = null
  #exit: HostedExit | null = null
  #first = ''
  #firstDone = false
  #notStarted = false
  #err = ''
  #said = ''
  #delivered = false
  #letGo = false
  #asking: Promise<RentalStop> | null = null
  #answer: ((sent: boolean) => void) | null = null
  #resolveStarted!: (i: WinhostInfo) => void
  #rejectStarted!: (e: Error) => void
  #resolveDone!: (e: HostedExit) => void

  constructor(spec: RentalSpec, deps: RentalProcessDeps = {}) {
    super()
    this.#answerMs = deps.stopAnswerMs ?? 30_000
    this.started = new Promise<WinhostInfo>((res, rej) => {
      this.#resolveStarted = res
      this.#rejectStarted = rej
    })
    this.started.catch(() => undefined)
    this.done = new Promise<HostedExit>((res) => (this.#resolveDone = res))
    const doSpawn =
      deps.spawn ??
      ((file, args, opts) =>
        spawn(file, args, { cwd: opts.cwd, env: opts.env, windowsHide: true, detached: false, stdio: ['pipe', 'pipe', 'pipe'] }))
    this.#child = doSpawn(spec.python, rentalHostArgs(spec), { cwd: spec.cwd, env: spec.env })
    const outDec = new StringDecoder('utf8')
    const errDec = new StringDecoder('utf8')
    this.#child.stdout?.on('data', (c: Buffer | string) => this.#onStdout(typeof c === 'string' ? c : outDec.write(c)))
    this.#child.stderr?.on('data', (c: Buffer | string) => this.#onStderr(typeof c === 'string' ? c : errDec.write(c)))
    this.#child.stdin?.on('error', () => undefined)
    const finish = (code: number | null, signal: NodeJS.Signals | null): void => {
      if (this.#exit) return
      this.#exit = { code, signal }
      this.#onStdout(outDec.end())
      this.#onStderr(errDec.end())
      if (this.#err) this.emit('stderr', this.#err)
      this.#err = ''
      if (!this.#firstDone) {
        this.#firstDone = true
        const said = this.#said.trim()
        this.#rejectStarted(new Error(said ? `The program could not be started: ${said}` : `The program ended before it started (exit code ${code ?? signal ?? 'unknown'}).`))
      }
      this.#answer?.(false)
      this.emit('exit', this.#exit)
      this.#resolveDone(this.#exit)
    }
    this.#child.once('error', (e) => {
      // Only a spawn that failed: no process, so no 'close' will come.
      if (this.#child.pid !== undefined) return
      this.#notStarted = true
      this.#said = e.message
      finish(null, null)
    })
    // 'close', not 'exit': winhost runs in two stages on the same pipes. When only the first one was ended (its 'exit'),
    // the second goes on until the engine has destroyed the machine; the run is over when the pipes are closed too.
    this.#child.once('close', (code, signal) => finish(code, signal))
  }

  info(): WinhostInfo | null {
    return this.#info
  }

  hasExited(): boolean {
    return this.#exit !== null
  }

  /** The program certainly never ran: winhost said so, or winhost itself could not be started. */
  neverStarted(): boolean {
    return this.#notStarted
  }

  #onStdout(text: string): void {
    if (!text) return
    if (this.#firstDone) {
      this.emit('stdout', text)
      return
    }
    this.#first += text
    const nl = this.#first.indexOf('\n')
    if (nl < 0) {
      if (this.#first.length > MAX_FIRST_LINE) this.#badStart(new Error('The process host did not say which process it started.'))
      return
    }
    const line = this.#first.slice(0, nl).replace(/\r$/, '')
    const rest = this.#first.slice(nl + 1)
    this.#first = ''
    this.#firstDone = true
    try {
      this.#info = parseWinhostLine(line)
      this.#resolveStarted(this.#info)
      this.emit('info', this.#info)
    } catch (e) {
      if (/^\{"event":\s*"winhost-error"/.test(line)) this.#notStarted = true
      this.#badStart(e as Error)
    }
    if (rest) this.emit('stdout', rest)
  }

  #badStart(e: Error): void {
    this.#firstDone = true
    this.#rejectStarted(e)
    this.letGo() // a run whose host cannot be understood is stopped the gentle way
  }

  /** Passes on whole lines without winhost's own; an unfinished last line waits for its end. */
  #onStderr(text: string): void {
    if (!text) return
    if (!this.#firstDone) this.#said = `${this.#said}${text}`.slice(-4000)
    this.#err += text
    let out = ''
    for (;;) {
      const m = /\r\n|\n|\r(?!$)/.exec(this.#err)
      if (!m) break
      const line = this.#err.slice(0, m.index)
      this.#err = this.#err.slice(m.index + m[0].length)
      const own = HOST_STOP_RE.exec(line)
      const sent = own ? parseHostStop(own[1]) : null
      if (own && sent !== null) {
        out += line.slice(0, own.index)
        if (sent) this.#delivered = true
        this.#answer?.(sent)
      } else out += line + m[0]
    }
    if (out) this.emit('stderr', out)
  }

  /**
   * Asks winhost for one Ctrl+C to the program (the line `stop`) and waits for its answer. Before winhost said that the
   * program runs, the request waits for that. Once one was delivered nothing is sent again; one that was not delivered
   * can be asked for again. Calls while one is out share it.
   */
  requestStop(): Promise<RentalStop> {
    this.#asking ??= this.#ask().finally(() => {
      this.#asking = null
    })
    return this.#asking
  }

  async #ask(): Promise<RentalStop> {
    await Promise.race([this.started.catch(() => undefined), this.done])
    if (this.#exit) return { delivered: this.#delivered, ended: true }
    if (this.#delivered) return { delivered: true, ended: false }
    const stdin = this.#child.stdin
    if (this.#letGo || !stdin || stdin.destroyed || !stdin.writable) return { delivered: false, ended: false }
    const sent = await new Promise<boolean>((resolve) => {
      const timer = setTimeout(() => settle(false), this.#answerMs)
      const settle = (ok: boolean): void => {
        clearTimeout(timer)
        this.#answer = null
        resolve(ok)
      }
      this.#answer = settle
      stdin.write('stop\n', (e) => {
        if (e) settle(false)
      })
    })
    return { delivered: sent || this.#delivered, ended: this.hasExited() }
  }

  /**
   * Closes winhost's stdin: the app no longer waits for this run. It does not end the program: winhost sends the Ctrl+C
   * when none was delivered yet and gives the program the grace time to destroy the machine.
   */
  letGo(): void {
    this.#letGo = true
    try {
      this.#child.stdin?.end()
    } catch {
      // already closed
    }
  }
}

export function startRentalProcess(spec: RentalSpec, deps?: RentalProcessDeps): RentalProcess {
  return new RentalHost(spec, deps)
}
