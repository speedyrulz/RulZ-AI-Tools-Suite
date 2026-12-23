// A stand-in for a program started through the process host (winhost): tests say what it prints and when it ends, and see
// how the service stopped it. Nothing is started.
import { EventEmitter } from 'node:events'
import type { HostedExit, HostedProcess, HostedSpec, StopOptions, StopResult, WinhostInfo } from '../../src/main/win/processHost'

export const INFO: WinhostInfo = { winhostPid: 11, targetPid: 22, realPid: 33, launcher: true, memLimit: 0 }

/** The exit code Windows gives a console program that Ctrl+C ended (STATUS_CONTROL_C_EXIT). */
export const CTRL_C_EXIT = 3221225786

export class FakeHosted extends EventEmitter {
  readonly started: Promise<WinhostInfo>
  readonly done: Promise<HostedExit>
  stops: StopOptions[] = []
  stdinClosed = 0
  private infoValue: WinhostInfo | null = null
  private exitValue: HostedExit | null = null
  private resolveStarted!: (i: WinhostInfo) => void
  private rejectStarted!: (e: Error) => void
  private resolveDone!: (e: HostedExit) => void
  /** What stop() does. Default: Ctrl+C ends the program at once. */
  onStop: (h: FakeHosted, opts: StopOptions) => StopResult | Promise<StopResult> = (h) => {
    h.exit(CTRL_C_EXIT)
    return { exited: true, step: 'ctrl-c' }
  }

  constructor(readonly spec: HostedSpec) {
    super()
    this.started = new Promise<WinhostInfo>((res, rej) => {
      this.resolveStarted = res
      this.rejectStarted = rej
    })
    this.started.catch(() => undefined)
    this.done = new Promise<HostedExit>((res) => (this.resolveDone = res))
  }

  /** The host said which process it started. */
  named(): void {
    if (this.infoValue || this.exitValue) return
    this.infoValue = INFO
    this.resolveStarted(INFO)
    this.emit('info', INFO)
  }

  /** The host could not start the program (or ended before it said so). */
  failStart(message: string, code = 4): void {
    this.rejectStarted(new Error(message))
    this.exit(code)
  }

  say(text: string): void {
    this.emit('stdout', text)
  }

  err(text: string): void {
    this.emit('stderr', text)
  }

  exit(code: number | null): void {
    if (this.exitValue) return
    this.exitValue = { code, signal: null }
    if (!this.infoValue) this.rejectStarted(new Error(`The program ended before it started (exit code ${code}).`))
    this.emit('exit', this.exitValue)
    this.resolveDone(this.exitValue)
  }

  info(): WinhostInfo | null {
    return this.infoValue
  }

  hasExited(): boolean {
    return this.exitValue !== null
  }

  closeStdin(): void {
    this.stdinClosed++
  }

  stop(opts: StopOptions): Promise<StopResult> {
    this.stops.push(opts)
    return Promise.resolve(this.onStop(this, opts))
  }
}

/** Gives a service its hosted programs: `start` goes into the service's deps. */
export class FakeHostFactory {
  runs: FakeHosted[] = []
  /** Do not say "started" for the next programs: the host's first line is still on its way. */
  holdName = false
  /** Make the start itself throw. */
  throwOnStart: Error | null = null
  /** What the next programs do when stopped (default: Ctrl+C ends them). */
  onStop: FakeHosted['onStop'] | null = null

  start = (spec: HostedSpec): HostedProcess => {
    if (this.throwOnStart) throw this.throwOnStart
    const h = new FakeHosted(spec)
    if (this.onStop) h.onStop = this.onStop
    this.runs.push(h)
    if (!this.holdName) h.named()
    return h as unknown as HostedProcess
  }

  get last(): FakeHosted {
    const h = this.runs[this.runs.length - 1]
    if (!h) throw new Error('No program was started.')
    return h
  }
}
