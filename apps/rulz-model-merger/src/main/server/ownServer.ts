// The app's own ComfyUI server on Windows: start, watch until ready, stop (Ctrl+C first, then the job object ends it).
//
// The server runs through the process host (engine/win/winhost.py): inside a job object that ends ComfyUI and
// everything it started when the host ends, also when the app crashes. Every start creates one immutable "launch": a
// snapshot of the settings plus, once the host has said it, the process record (absolute base folder, pid). Stopping
// only ever uses that launch, never the current settings. Start, stop and dispose run one at a time; stop cancels a
// start in flight.
import { EventEmitter } from 'node:events'
import { STOP_UNCONFIRMED, type OwnServerSettings, type ServerState } from '@shared/types'
import type { HostedExit, StopOptions, StopResult, WinhostInfo } from '../win/processHost'
import type { ProcessQuery } from '../win/processInfo'
import { buildServerArgs, baseDirOf, USER_COMFY_PORT, type ServerLaunch } from './launch'
import { argvHasBase, argvHasPort, fsServerFiles, staleMismatch, type ServerFiles, type ServerRecord } from './serverRecord'

/** The part of a HostedProcess the server uses (a fake in tests). */
export interface ServerProcess {
  on(event: 'stdout' | 'stderr', listener: (text: string) => void): unknown
  on(event: 'info', listener: (info: WinhostInfo) => void): unknown
  on(event: 'exit', listener: (exit: HostedExit) => void): unknown
  info(): WinhostInfo | null
  hasExited(): boolean
  stop(opts: StopOptions): Promise<StopResult>
  /** Rejects with the host's own message when the program could not be started. */
  readonly started?: Promise<WinhostInfo>
}

export interface OwnServerDeps {
  settings: () => OwnServerSettings
  /** GET /system_stats of the server at `url`: its argv and device names, or null when nothing (that looks like ComfyUI) answers. */
  probe: (url: string) => Promise<{ argv: string[]; devices: string[] } | null>
  /** Starts ComfyUI through the process host: job object with kill on close, no memory limit. */
  startProcess: (launch: ServerLaunch) => ServerProcess
  /** Win32_Process facts of a pid (creation date, command line). */
  queryProcess: (pid: number) => Promise<ProcessQuery>
  /**
   * Ctrl+C to a leftover server (ctrlc.py with `--created`): sent only when the process with this number was created
   * at `creationDate` (processInfo.ts's form), checked by ctrlc.py on an open handle.
   */
  sendCtrlC: (pid: number, creationDate: string) => Promise<number | null>
  /** `taskkill /PID <pid> /T /F` for a leftover server. */
  killTree: (pid: number) => Promise<boolean>
  /** The second server only: the first one's input folder, passed as --input-directory. Asked once per start. */
  inputDirectory?: () => string | null
  /** Runs right before the process is started, after a leftover server in this base folder was stopped. */
  beforeStart?: (baseDir: string) => Promise<void>
  files?: ServerFiles
  now?: () => number
  /** Test hooks. Defaults: 500 ms and 180 s. */
  pollMs?: number
  readyTimeoutMs?: number
}

export interface LaunchRecord {
  /** Absolute base folder the server was given. */
  readonly baseDir: string
  /** The process ComfyUI runs as. */
  readonly pid: number
}

interface Launch {
  readonly settings: OwnServerSettings
  readonly port: number
  readonly url: string
  readonly baseDir: string
  proc: ServerProcess | null
  exited: boolean
  rec: LaunchRecord | null
  /** The record written to server.json (null until written): endUnconfirmed looks for that process again. */
  written: ServerRecord | null
  cancelled: boolean
}

const MAX_LOG_LINES = 2000
const MAX_LOG_LINE_CHARS = 8192
const EMPTY_STATE: ServerState = { status: 'stopped', port: null, url: null, pid: null, device: null, startedAt: null, error: null }

/** The next start only finds a server that server.json names. */
const unconfirmedMessage = (l: Launch): string =>
  `ComfyUI (pid ${l.rec?.pid ?? 'unknown'}) ${STOP_UNCONFIRMED}, so you may still have a server running. End it in Task Manager${l.written ? ', or start the server again: the start stops the old one first' : ''}.`

const sleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))

const escapeRegExp = (s: string): string => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

/**
 * Whether ComfyUI's device name ("cuda:1 NVIDIA GeForce RTX 4060 Ti : cudaMallocAsync") is the card `gpuName`
 * ("NVIDIA GeForce RTX 4060 Ti"). The name must stand on its own: "RTX 5060" does not match "RTX 5060 Ti".
 */
export function deviceIsCard(device: string, gpuName: string): boolean {
  const name = gpuName.trim()
  if (!name) return false
  return new RegExp(`(^|\\s)${escapeRegExp(name)}(\\s*:|\\s*$)`, 'i').test(device.trim())
}

export class OwnServer extends EventEmitter {
  private st: ServerState = { ...EMPTY_STATE }
  private lines: string[] = []
  private partial = ''
  private launch: Launch | null = null
  private chain: Promise<unknown> = Promise.resolve()
  /** Counts stop() calls; a start queued before a stop() is cancelled by it even if it has not begun. */
  private stopTicket = 0
  private stopDone: Promise<ServerState> = Promise.resolve({ ...EMPTY_STATE })
  /** A launch whose stop could not be confirmed: its process may still run. Kept until it is known to be gone. */
  private unconfirmed: Launch | null = null
  /** The clean-up of a leftover that runs outside a start (cleanStale, confirmStopped); stop() ends its waits. */
  private cleaning: Launch | null = null

  constructor(private readonly d: OwnServerDeps) {
    super()
  }

  private get files(): ServerFiles {
    return this.d.files ?? fsServerFiles
  }

  state(): ServerState {
    return { ...this.st }
  }

  /** The running (or starting) launch's process record: absolute base folder and pid. Null before the host said it. */
  record(): LaunchRecord | null {
    return this.launch?.rec ?? null
  }

  /** The settings the running (or starting) server was started with, as a copy; null when there is none. */
  launchSettings(): OwnServerSettings | null {
    const l = this.launch
    if (!l || l.cancelled || (this.st.status !== 'starting' && this.st.status !== 'running')) return null
    return structuredClone(l.settings)
  }

  logTail(): string {
    return this.lines.length ? `${this.lines.join('\n')}\n${this.partial}` : this.partial
  }

  private now(): number {
    return (this.d.now ?? Date.now)()
  }

  private pollMs(): number {
    return this.d.pollMs ?? 500
  }

  /** Sets the state. A launch that is no longer the current one cannot change it. */
  private set(launch: Launch | null, patch: Partial<ServerState>): void {
    if (launch !== null && this.launch !== launch) return
    this.st = { ...this.st, ...patch }
    this.emit('state', this.state())
  }

  private appendLog(raw: string): void {
    const text = raw.replace(/\0/g, '')
    if (!text) return
    const parts = (this.partial + text).split('\n')
    // ComfyUI's progress bars rewrite one line with \r, so a "line" can grow without end: keep only the last 8 KB of it.
    const capLine = (s: string): string => (s.length > MAX_LOG_LINE_CHARS ? `…${s.slice(-MAX_LOG_LINE_CHARS)}` : s)
    this.partial = capLine(parts.pop() ?? '')
    for (const p of parts) this.lines.push(capLine(p))
    if (this.lines.length > MAX_LOG_LINES) this.lines.splice(0, this.lines.length - MAX_LOG_LINES)
    this.emit('log', text)
  }

  /** A line of the app's own in the server's log. */
  note(text: string): void {
    this.appendLog(`[model merger] ${text}\n`)
  }

  private lastLogLines(n = 15): string {
    const all = (this.partial ? [...this.lines, this.partial] : this.lines).map((l) => l.replace(/\r/g, '\n').trim()).filter(Boolean)
    return all.slice(-n).join('\n')
  }

  private markExited(launch: Launch): void {
    if (launch.exited) return
    launch.exited = true
    if (this.launch === launch && this.st.status === 'running') {
      this.set(launch, { status: 'error', pid: null, error: `The ComfyUI server stopped unexpectedly.\n${this.lastLogLines()}`.trim() })
    }
    // The process is certainly gone (the state 'error' or 'stopped' alone does not say that).
    this.emit('exited', launch.url)
  }

  /** True while the recorded leftover still runs as that same process; also true when Windows cannot be asked. */
  private async staleAlive(rec: ServerRecord): Promise<boolean> {
    const q = await this.d.queryProcess(rec.pid).catch((e: Error) => ({ status: 'unknown', error: e.message }) as ProcessQuery)
    if (q.status === 'none') return false
    if (q.status === 'unknown') return true
    return q.info.creationDate === rec.creationDate
  }

  /** Asked again right before a signal: the recorded process still runs and every rule of staleMismatch holds. */
  private async staleStillOurs(rec: ServerRecord, baseDir: string): Promise<boolean> {
    const q = await this.d.queryProcess(rec.pid).catch((e: Error) => ({ status: 'unknown', error: e.message }) as ProcessQuery)
    return q.status === 'found' && staleMismatch(rec, baseDir, q.info) === null
  }

  private async waitStaleGone(rec: ServerRecord, ms: number, abort: () => boolean): Promise<boolean> {
    const deadline = this.now() + ms
    for (;;) {
      if (!(await this.staleAlive(rec))) return true
      if (abort() || this.now() >= deadline) return false
      await sleep(this.pollMs())
    }
  }

  /** A leftover server of this app from an earlier session, named by server.json: stop it when (and only when) it is ours. */
  private async killStale(launch: Launch): Promise<void> {
    const rec = await this.files.readRecord(launch.baseDir).catch(() => null)
    if (!rec || launch.cancelled) return
    const q = await this.d.queryProcess(rec.pid).catch((e: Error) => ({ status: 'unknown', error: e.message }) as ProcessQuery)
    if (launch.cancelled) return
    if (q.status === 'none') {
      await this.files.removeRecord(launch.baseDir, rec.pid).catch(() => undefined)
      return
    }
    if (q.status === 'unknown') {
      this.note(`Could not check whether the server of an earlier session (pid ${rec.pid}) still runs (${q.error}); it is left alone.`)
      return
    }
    const why = staleMismatch(rec, launch.baseDir, q.info)
    if (why) {
      if (q.info.creationDate !== rec.creationDate) await this.files.removeRecord(launch.baseDir, rec.pid).catch(() => undefined)
      else this.note(`server.json names pid ${rec.pid}, but ${why}; it is left alone.`)
      return
    }
    this.note(`Found a leftover server of this app (pid ${rec.pid}); stopping it.`)
    const timeoutSec = Math.max(1, launch.settings.stopTimeoutSec)
    // Checked again right before each signal: the process must still be that same process. The Ctrl+C also carries
    // the creation date, which ctrlc.py checks on an open handle, so a number that passed on in between gets nothing.
    if (await this.staleStillOurs(rec, launch.baseDir)) {
      if (launch.cancelled) return
      await this.d.sendCtrlC(rec.pid, rec.creationDate).catch(() => null)
    }
    let gone = await this.waitStaleGone(rec, timeoutSec * 1000, () => launch.cancelled)
    if (launch.cancelled) return
    if (!gone) {
      if (await this.staleStillOurs(rec, launch.baseDir)) {
        this.note(`The leftover server (pid ${rec.pid}) did not stop within ${timeoutSec} s; ending it.`)
        await this.d.killTree(rec.pid).catch(() => false)
      }
      gone = await this.waitStaleGone(rec, 5000, () => launch.cancelled)
    }
    if (launch.cancelled) return
    if (!gone) throw new Error(`A leftover ComfyUI server of this app (pid ${rec.pid}) would not stop. End it in Task Manager and try again.`)
    await this.files.removeRecord(launch.baseDir, rec.pid).catch(() => undefined)
    this.note(`The leftover server (pid ${rec.pid}) has stopped.`)
  }

  /** server.json for the stale check of a later session: the pid with its creation date as Windows reports it. */
  private async writeRecord(launch: Launch, rec: LaunchRecord): Promise<void> {
    const q = await this.d.queryProcess(rec.pid).catch((e: Error) => ({ status: 'unknown', error: e.message }) as ProcessQuery)
    if (q.status !== 'found') {
      if (!launch.exited) this.note(`Could not record the server's process for a later clean-up (${q.status === 'unknown' ? q.error : 'not found'}).`)
      return
    }
    if (launch.exited || this.launch !== launch) return
    const written: ServerRecord = { pid: rec.pid, creationDate: q.info.creationDate, port: launch.port, baseDir: launch.baseDir }
    try {
      await this.files.writeRecord(launch.baseDir, written)
      launch.written = written
    } catch (e) {
      this.note(`Could not write server.json: ${(e as Error).message}`)
    }
  }

  /** Ends the launched process. `ok` false means it could not be confirmed gone. */
  private async terminate(launch: Launch): Promise<{ ok: boolean; message: string }> {
    const proc = launch.proc
    if (proc && !launch.exited) {
      const timeoutSec = Math.max(1, launch.settings.stopTimeoutSec)
      const r = await proc.stop({ ctrlCTimeoutMs: timeoutSec * 1000 })
      if (r.exited && r.step !== 'ctrl-c' && r.step !== 'already') {
        this.note(`The server did not stop within ${timeoutSec} s; it was ended.`)
      }
      if (!r.exited) {
        this.unconfirmed = launch
        return { ok: false, message: unconfirmedMessage(launch) }
      }
      this.markExited(launch)
    }
    if (launch.rec) await this.files.removeRecord(launch.baseDir, launch.rec.pid).catch(() => undefined)
    if (this.unconfirmed === launch) this.unconfirmed = null
    return { ok: true, message: '' }
  }

  /** Runs killStale outside a start, with a launch of its own (`stop()` can end its waits). Throws what killStale throws. */
  private async cleanWith(settings: OwnServerSettings, port: number): Promise<void> {
    const l: Launch = {
      settings,
      port,
      url: `http://127.0.0.1:${port}`,
      baseDir: baseDirOf(settings),
      proc: null,
      exited: true,
      rec: null,
      written: null,
      cancelled: false
    }
    this.cleaning = l
    try {
      await this.killStale(l)
      if (l.cancelled) throw new Error('The clean-up was stopped.')
    } finally {
      this.cleaning = null
    }
  }

  /**
   * Stops a leftover server of an earlier session in this base folder, by exactly the rules of a start (staleMismatch), without
   * starting anything. Does nothing while a server of this session runs. Never rejects; a leftover that would not stop is
   * noted in the log.
   */
  cleanStale(settings: OwnServerSettings = this.d.settings()): Promise<void> {
    const s = structuredClone(settings)
    const ticket = this.stopTicket
    return this.enqueue(async () => {
      if (this.launch || ticket !== this.stopTicket) return
      try {
        await this.cleanWith(s, s.portStart)
      } catch (e) {
        this.note((e as Error).message)
      }
    })
  }

  /** No server runs or starts, and the last one is known to be gone (a stop that could not be confirmed does not count). */
  isConfirmedStopped(): boolean {
    return this.launch === null && (this.unconfirmed === null || this.unconfirmed.exited)
  }

  /**
   * After stop(): whether the server is gone. One whose stop could not be confirmed is tried again (endUnconfirmed).
   * Resolves false while it may still run.
   */
  confirmStopped(): Promise<boolean> {
    return this.enqueue(async () => {
      if (this.launch) return false
      const l = this.unconfirmed
      if (!l) return true
      if (!(await this.endUnconfirmed(l)).ok) return false
      if (this.st.status === 'error') this.set(null, { ...EMPTY_STATE })
      return true
    })
  }

  /**
   * Tries again to end a server whose stop could not be confirmed: through its server.json, by exactly the rules for a
   * leftover, and when that does not settle it (server.json was never written, the rules leave it alone, Windows could not be
   * asked) through the launch's own process host, which can only reach that process.
   */
  private async endUnconfirmed(l: Launch): Promise<{ ok: boolean; message: string }> {
    if (!l.exited) {
      const ticket = this.stopTicket
      let gone = false
      if (l.written) {
        await this.cleanWith(l.settings, l.port).catch(() => undefined)
        gone = l.exited || !(await this.staleAlive(l.written))
        // A newer stop() (the app closes) ended the wait and tries by itself.
        if (!gone && ticket !== this.stopTicket) return { ok: false, message: unconfirmedMessage(l) }
      }
      if (!gone) {
        const r = await this.terminate(l)
        if (!r.ok) return r
      }
    }
    if (l.rec) await this.files.removeRecord(l.baseDir, l.rec.pid).catch(() => undefined)
    if (this.unconfirmed === l) this.unconfirmed = null
    return { ok: true, message: '' }
  }

  /** Take this before any await that precedes start(): a stop() or dispose() after it cancels that start. */
  beginStart(): number {
    return this.stopTicket
  }

  /** `ticket` from beginStart(); `expected` = the settings that were checked, refused if they changed since. */
  start(port: number, ticket: number = this.stopTicket, expected?: OwnServerSettings): Promise<ServerState> {
    const status = this.st.status
    if (status !== 'stopped' && status !== 'error') {
      return Promise.reject(new Error(`The server cannot be started while it is ${status}.`))
    }
    const run = this.enqueue(() => this.doStart(port, ticket, expected))
    return run.then(async (r) => {
      if (r.cancelled) await this.stopDone
      return r.cancelled ? this.state() : r.state
    })
  }

  stop(): Promise<ServerState> {
    this.stopTicket++
    if (this.launch) this.launch.cancelled = true // cancels a start in flight; it ends at its next checkpoint
    if (this.cleaning) this.cleaning.cancelled = true
    if (this.st.status === 'starting' || this.st.status === 'running') this.set(null, { status: 'stopping' })
    const p = this.enqueue(() => this.doStop())
    this.stopDone = p
    return p
  }

  async dispose(): Promise<void> {
    await this.stop()
    await this.chain
  }

  private enqueue<T>(fn: () => Promise<T>): Promise<T> {
    const p = this.chain.then(fn)
    this.chain = p.catch(() => undefined)
    return p
  }

  private async doStop(): Promise<ServerState> {
    const l = this.launch
    let r = { ok: true, message: '' }
    if (l) {
      this.set(null, { status: 'stopping' })
      r = await this.terminate(l)
      this.launch = null
    }
    // A server whose earlier stop could not be confirmed may still run: "stopped" would hide it.
    const left = this.unconfirmed
    if (r.ok && left) {
      if (!left.exited) this.set(null, { status: 'stopping', error: null })
      r = await this.endUnconfirmed(left)
    }
    if (!r.ok) this.set(null, { ...EMPTY_STATE, status: 'error', error: r.message })
    else if (this.st.status !== 'stopped') this.set(null, { ...EMPTY_STATE })
    return this.state()
  }

  private async doStart(port: number, ticket: number, expected?: OwnServerSettings): Promise<{ state: ServerState; cancelled: boolean }> {
    if (ticket !== this.stopTicket) return { state: this.state(), cancelled: true }
    if (this.st.status !== 'stopped' && this.st.status !== 'error') {
      throw new Error(`The server cannot be started while it is ${this.st.status}.`)
    }
    const s: OwnServerSettings = JSON.parse(JSON.stringify(this.d.settings())) as OwnServerSettings
    if (expected && JSON.stringify(expected) !== JSON.stringify(s)) {
      throw new Error('The server settings changed while they were checked; start again.')
    }
    const url = `http://127.0.0.1:${port}`
    const launch: Launch = {
      settings: s,
      port,
      url,
      baseDir: baseDirOf(s),
      proc: null,
      exited: true,
      rec: null,
      written: null,
      cancelled: false
    }
    this.launch = launch
    // A new start is a new log: an error must not quote the run before it.
    this.lines = []
    this.partial = ''
    this.set(launch, { status: 'starting', port, url, pid: null, device: s.device, startedAt: null, error: null })

    const cancelled = (): { state: ServerState; cancelled: boolean } => ({ state: this.state(), cancelled: true })
    const fail = async (message: string): Promise<{ state: ServerState; cancelled: boolean }> => {
      const r = await this.terminate(launch)
      if (this.launch === launch) {
        this.launch = null
        this.set(null, { status: 'error', pid: null, startedAt: null, error: r.ok ? message : `${message}\n${r.message}` })
      }
      return { state: this.state(), cancelled: false }
    }

    try {
      if (port === USER_COMFY_PORT) return await fail(`Port ${USER_COMFY_PORT} belongs to your own ComfyUI; the app never starts its server there.`)
      await this.killStale(launch)
      if (launch.cancelled) return cancelled()

      const spec = buildServerArgs(s, port, this.d.inputDirectory?.() ?? null)
      await this.files.prepare(spec.baseDir, spec.extraPathsYaml)
      if (launch.cancelled) return cancelled()
      if (this.d.beforeStart) {
        // Only tidies up: it never stops a start.
        await this.d.beforeStart(spec.baseDir).catch(() => undefined)
        if (launch.cancelled) return cancelled()
      }

      const proc = this.d.startProcess(spec)
      launch.proc = proc
      launch.exited = false
      proc.on('stdout', (t: string) => this.appendLog(t))
      proc.on('stderr', (t: string) => this.appendLog(t))
      proc.on('info', (info: WinhostInfo) => {
        if (launch.rec) return
        const rec: LaunchRecord = Object.freeze({ baseDir: launch.baseDir, pid: info.realPid })
        launch.rec = rec
        this.set(launch, { pid: rec.pid })
        void this.writeRecord(launch, rec)
      })
      proc.on('exit', () => this.markExited(launch))
      proc.started?.catch((e: Error) => this.note(e.message))
      if (proc.hasExited()) this.markExited(launch)

      const pollMs = this.pollMs()
      const timeoutMs = this.d.readyTimeoutMs ?? 180000
      const t0 = this.now()
      for (;;) {
        if (launch.cancelled) return cancelled()
        if (launch.exited) return await fail(`ComfyUI exited before it was ready.\n${this.lastLogLines()}`.trim())
        let info: { argv: string[]; devices: string[] } | null = null
        try {
          info = await this.d.probe(url)
        } catch {
          info = null
        }
        if (launch.cancelled) return cancelled()
        if (info && launch.rec) {
          if (launch.exited) return await fail(`ComfyUI exited before it was ready.\n${this.lastLogLines()}`.trim())
          if (!argvHasBase(info.argv, launch.baseDir) || !argvHasPort(info.argv, port)) {
            return await fail(
              `Another program is already answering on port ${port}, so the ComfyUI server of this app cannot use it. Choose another start port in the settings and try again.`
            )
          }
          // Before anything can load a model on it: the card ComfyUI uses must be the one that was chosen.
          if (s.device.kind === 'gpu') {
            const device = info.devices[0] ?? ''
            if (!deviceIsCard(device, s.device.name)) {
              return await fail(
                `ComfyUI started on ${device ? `"${device}"` : 'an unknown device'} instead of ${s.device.name}, so it was stopped before it loaded anything. Pick the GPU again on the Server page and start again.`
              )
            }
          }
          this.set(launch, { status: 'running', startedAt: this.now(), error: null })
          return { state: this.state(), cancelled: false }
        }
        if (this.now() - t0 >= timeoutMs) {
          return await fail(`ComfyUI did not answer within ${Math.round(timeoutMs / 1000)} s.\n${this.lastLogLines()}`.trim())
        }
        await sleep(pollMs)
      }
    } catch (e) {
      if (launch.cancelled) return cancelled()
      return fail(`The server could not be started: ${(e as Error).message}`)
    }
  }
}
