// The engine's process: starts it, sends commands and reads its lines (docs/engine-protocol.md). One process serves many
// videos, because loading WanGP is slow.
import { spawn, type ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { codeOf, EngineEnded, UserError } from '../errors'
import { isRecord } from '../files'
import { explainExit } from './failure'
import { killTree } from './kill'
import { Lines } from './lines'

const PROTOCOL = 1
const HELLO_MS = 30_000
/** After its input closed the engine leaves by itself; then it is ended. */
const CLOSE_MS = 5_000
/** Windows reports the end of a process that was killed at the latest after this time, or never. */
const GONE_MS = 5_000
const LOG_LINES = 2000
const LOG_LINE = 4000

export interface EngineSpec {
  command: string
  args: string[]
  env: Record<string, string>
  cwd: string
}

/** The engine's own answer that something did not work. */
export class EngineError extends UserError {
  constructor(
    readonly kind: string,
    message: string
  ) {
    super(message)
  }
}

export interface EngineExit {
  /** Asked for by the app. */
  wanted: boolean
  code: number | null
}

interface Waiting {
  cmd: string
  done: (result: unknown) => void
  failed: (e: Error) => void
  timer: NodeJS.Timeout | null
}

interface Running {
  child: ChildProcess
  key: string
  /** Settles when the engine said hello, or did not. */
  ready: Promise<void>
  gone: Promise<void>
  waiting: Map<number, Waiting>
  wanted: boolean
}

export interface HostDeps {
  spawn?: (spec: EngineSpec) => ChildProcess
  kill?: (child: ChildProcess, sync?: boolean) => void
  helloMs?: number
  closeMs?: number
}

interface HostEvents {
  /** A line {"event":"job","job":{...}}. */
  job: [job: Record<string, unknown>]
  /** WanGP was loaded, or graphics memory taken or given back. */
  memory: [loaded: boolean, held: boolean]
  /** How much of a shot a face was followed through. */
  follow: [share: number]
  running: [running: boolean]
  exit: [exit: EngineExit]
}

const start = (spec: EngineSpec): ChildProcess => spawn(spec.command, spec.args, { cwd: spec.cwd, env: spec.env, windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] })

export class EngineHost extends EventEmitter<HostEvents> {
  private now: Running | null = null
  private nextId = 1
  private lines: string[] = []
  private closed = false
  private readonly d: Required<HostDeps>

  constructor(deps: HostDeps = {}) {
    super()
    this.d = { spawn: deps.spawn ?? start, kill: deps.kill ?? killTree, helloMs: deps.helloMs ?? HELLO_MS, closeMs: deps.closeMs ?? CLOSE_MS }
  }

  get running(): boolean {
    return this.now !== null
  }

  log(): string[] {
    return [...this.lines]
  }

  /** True when the running engine was started this way. */
  runs(spec: EngineSpec): boolean {
    return this.now?.key === keyOf(spec)
  }

  /** Starts the engine, or waits for the one that starts. An engine with other settings is closed first. */
  async ensure(spec: EngineSpec): Promise<void> {
    if (this.closed) throw new UserError('The app is closing.')
    if (this.now && !this.runs(spec)) await this.close()
    // Another caller may have started one while this one waited.
    if (this.now) return this.ready(this.now)
    const me = this.begin(spec)
    this.now = me
    this.emit('running', true)
    return this.ready(me)
  }

  private async ready(me: Running): Promise<void> {
    await me.ready
  }

  /** `timeoutMs` null: as long as it takes. Rejects with a sentence. */
  request(cmd: string, fields: Record<string, unknown> = {}, timeoutMs: number | null = 60_000): Promise<unknown> {
    const me = this.now
    if (!me) return Promise.reject(new UserError('The engine is not running.'))
    return me.ready.then(
      () =>
        new Promise((done, failed) => {
          if (this.now !== me) return failed(new EngineEnded('The engine was closed.'))
          const id = this.nextId++
          const timer =
            timeoutMs === null
              ? null
              : setTimeout(() => {
                  me.waiting.delete(id)
                  failed(new UserError('The engine did not answer in time. Try again. If it happens again, look at the log on the Engine page.'))
                }, timeoutMs)
          me.waiting.set(id, { cmd, done, failed, timer })
          me.child.stdin?.write(`${JSON.stringify({ id, cmd, ...fields })}\n`)
        })
    )
  }

  /** Closes the engine's input and waits until it is gone; ends it when it stays. */
  async close(): Promise<void> {
    const me = this.now
    if (!me) return
    me.wanted = true
    me.child.stdin?.end()
    if (await within(me.gone, this.d.closeMs)) return
    await this.end(me)
  }

  /** Ends the engine and everything it started. */
  async kill(): Promise<void> {
    if (this.now) await this.end(this.now)
  }

  /** For the quit: no further engine starts. */
  async dispose(): Promise<void> {
    this.closed = true
    await this.close()
  }

  /** For the end of the Windows session, when nothing can be waited for. */
  killSync(): void {
    this.closed = true
    if (!this.now) return
    this.now.wanted = true
    this.d.kill(this.now.child, true)
  }

  private async end(me: Running): Promise<void> {
    me.wanted = true
    this.d.kill(me.child)
    if (!(await within(me.gone, GONE_MS))) this.finish(me, null)
  }

  private begin(spec: EngineSpec): Running {
    this.say(`Starting ${spec.command}`)
    const child = this.spawn(spec)
    let hello: () => void = () => undefined
    let noHello: (e: Error) => void = () => undefined
    const ready = new Promise<void>((done, failed) => {
      hello = done
      noHello = failed
    })
    // Whoever waits for it gets the failure; without anyone waiting it is no crash of the app.
    ready.catch(() => undefined)
    let over: () => void = () => undefined
    const me: Running = { child, key: keyOf(spec), ready, gone: new Promise((done) => (over = done)), waiting: new Map(), wanted: false }

    const limit = setTimeout(() => {
      noHello(new UserError('The engine did not start within 30 seconds. A virus scanner may still be checking it. Try again in a moment.'))
      void this.end(me)
    }, this.d.helloMs)

    const out = new Lines((line) => {
      const message = parse(line)
      if (!message) return this.say(line)
      if (message.event === 'hello') {
        clearTimeout(limit)
        if (message.protocol === PROTOCOL) return hello()
        noHello(new UserError('The engine and the app do not fit together. Install the app again.'))
        void this.end(me)
      } else this.take(me, message)
    })
    const err = new Lines((line) => this.say(line), true)
    child.stdout?.on('data', (chunk: Buffer) => out.push(chunk))
    child.stderr?.on('data', (chunk: Buffer) => err.push(chunk))
    // The engine may be gone while something is written to it; its end is reported below.
    child.stdin?.on('error', () => undefined)

    let ended = false
    const end = (code: number | null, problem?: string): void => {
      if (ended) return
      ended = true
      clearTimeout(limit)
      out.end()
      err.end()
      noHello(new UserError(problem ?? (me.wanted ? 'The engine was closed.' : explainExit(code, this.lines, 'while it was starting'))))
      this.finish(me, code)
      over()
    }
    child.once('error', (e) => {
      if (child.pid !== undefined) return
      this.say(String(e))
      end(null, notStarted(e))
    })
    child.once('close', (code) => end(code))
    // A program the engine started can hold its output open after it is gone.
    child.once('exit', (code) => setTimeout(() => end(code), 1000).unref())
    return me
  }

  /** Windows refuses some programs at once and not with an event. */
  private spawn(spec: EngineSpec): ChildProcess {
    try {
      return this.d.spawn(spec)
    } catch (e) {
      this.say(String(e))
      throw new UserError(notStarted(e))
    }
  }

  private finish(me: Running, code: number | null): void {
    if (this.now !== me) return
    this.now = null
    const why = me.wanted ? 'The engine was closed.' : explainExit(code, this.lines, 'while it was working')
    for (const w of me.waiting.values()) {
      if (w.timer) clearTimeout(w.timer)
      w.failed(new EngineEnded(why))
    }
    me.waiting.clear()
    this.say(me.wanted ? 'The engine was closed.' : `The engine ended with exit code ${code}.`)
    this.emit('exit', { wanted: me.wanted, code })
    this.emit('running', false)
  }

  private take(me: Running, message: Record<string, unknown>): void {
    if (typeof message.id === 'number') {
      const w = me.waiting.get(message.id)
      if (!w) return
      me.waiting.delete(message.id)
      if (w.timer) clearTimeout(w.timer)
      if (message.ok === true) return w.done(message.result)
      const error = isRecord(message.error) ? message.error : {}
      const text = typeof error.message === 'string' && error.message ? error.message : 'The engine could not do this. Look at the log on the Engine page.'
      return w.failed(new EngineError(typeof error.kind === 'string' ? error.kind : 'bug', text))
    }
    if (message.event === 'job' && isRecord(message.job)) this.emit('job', message.job)
    else if (message.event === 'engine') this.emit('memory', message.loaded === true, message.held === true)
    else if (message.event === 'follow' && typeof message.share === 'number') this.emit('follow', message.share)
  }

  private say(line: string): void {
    this.lines.push(line.length > LOG_LINE ? `${line.slice(0, LOG_LINE)}...` : line)
    if (this.lines.length > LOG_LINES) this.lines.splice(0, this.lines.length - LOG_LINES)
  }
}

const notStarted = (e: unknown): string => `The engine could not be started (${codeOf(e) || String(e)}). A virus scanner may have blocked it. Check the engine on the Engine page.`

const keyOf = (spec: EngineSpec): string => JSON.stringify([spec.command, spec.args, spec.cwd, Object.entries(spec.env).filter(([k]) => /^(CUDA|PATH$)/i.test(k))])

function parse(line: string): Record<string, unknown> | null {
  if (!line.startsWith('{')) return null
  try {
    const value: unknown = JSON.parse(line)
    return isRecord(value) && ('id' in value || 'event' in value) ? value : null
  } catch {
    return null
  }
}

/** Whether the promise settled in time. */
async function within(promise: Promise<unknown>, ms: number): Promise<boolean> {
  let timer: NodeJS.Timeout | undefined
  const late = new Promise<false>((done) => (timer = setTimeout(() => done(false), ms)))
  const settled = await Promise.race([promise.then(() => true as const), late])
  clearTimeout(timer)
  return settled
}
