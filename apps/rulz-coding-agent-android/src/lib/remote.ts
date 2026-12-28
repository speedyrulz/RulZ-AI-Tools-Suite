import { REMOTE_PROTOCOL } from '@shared/defaults'
import type { EventChannel, InvokeChannel, IpcEvents, IpcInvoke, RulzApi } from '@shared/ipc'
import { socketUrl, type Computer } from './computers'

// The phone's end of the connection to RulZ Coding Agent on the computer (see the desktop app's
// src/main/remote/server.ts for the other end and the message format).

export type LinkState =
  | { kind: 'idle' }
  | { kind: 'connecting'; attempt: number; error?: string }
  | { kind: 'connected'; name: string; version: string }
  /** The computer turned the phone away; trying again won't help until the owner fixes it. */
  | { kind: 'denied'; reason: 'wrong-code' | 'locked' | 'timeout' | 'bad-hello' | string }
  /** The phone app and the computer app don't speak the same version. */
  | { kind: 'outdated'; theirs: number; ours: number }

/**
 * A request that went out, but whose answer never came (the connection dropped, or it took too long): the computer
 * may have done it. A request the computer refused, or that was never sent, fails with a plain Error.
 */
export class UnconfirmedError extends Error {}

const OPEN_TIMEOUT_MS = 8000
const REQUEST_TIMEOUT_MS = 120_000
/** Channels that load or restart a model (task:start waits for one that is loading), or finish a big upload: they can take minutes on the computer. */
const SLOW_REQUEST_TIMEOUT_MS = 600_000
const SLOW_CHANNELS: ReadonlySet<string> = new Set(['models:reloadMode', 'models:setLoadSettings', 'pdf:uploadEnd', 'task:start'])

/** How long to wait for the computer's answer to a channel. */
export function requestTimeoutFor(channel: string): number {
  return SLOW_CHANNELS.has(channel) ? SLOW_REQUEST_TIMEOUT_MS : REQUEST_TIMEOUT_MS
}
const MAX_BACKOFF_MS = 15_000
/** How long the computer may take to answer a check that the connection still works. */
const CHECK_TIMEOUT_MS = 10_000
/** The same while a big request (a piece of a PDF) is still going out: over a slow connection the check waits behind it. */
const BUSY_CHECK_TIMEOUT_MS = 60_000
/**
 * Channels whose answer can be megabytes (a whole project, a picture of the app's page, 200 saved batch runs): the
 * check's own answer waits behind it.
 */
const BIG_ANSWER_CHANNELS: ReadonlySet<string> = new Set(['projects:current', 'projects:open', 'projects:create', 'run:screenshot', 'batch:state'])
/** How long after such a request the connection may stay silent, and how long when the owner has just come back to the app. */
const BIG_ANSWER_MS = 30_000
const BIG_ANSWER_RESUME_MS = 15_000
/** A picture of the page takes the computer up to 30 seconds before its answer even starts, so it gets that much more. */
const SHOT_TAKING_MS = 30_000
/** The check when the app comes back to the front: the owner is looking at it. */
export const RESUME_CHECK_TIMEOUT_MS = 5000
/** A socket that has not opened after this long is given up when the owner comes back or presses Try again. */
const STUCK_OPEN_MS = 2000
/** A connection that lasted this long and then dropped is tried again at once (one that never lasts is not, or it would go round and round). */
const LASTED_MS = 10_000
/** A request of at least this many characters is a big one. */
const BIG_REQUEST_CHARS = 100_000

interface Pending {
  resolve: (v: unknown) => void
  reject: (e: Error) => void
  timer: ReturnType<typeof setTimeout>
  /** So much to send that the requests after it have to wait on a slow connection. */
  big: boolean
  /** When it was sent, if its answer can be big. */
  bigAnswerSince: number | null
  /** The question of a connection check. */
  check: boolean
}

type SocketLike = Pick<WebSocket, 'send' | 'close' | 'readyState'> & {
  onopen: ((ev: Event) => void) | null
  onmessage: ((ev: MessageEvent) => void) | null
  onclose: ((ev: CloseEvent) => void) | null
  onerror: ((ev: Event) => void) | null
}

export class RemoteLink implements RulzApi {
  state: LinkState = { kind: 'idle' }
  private computer: Computer | null = null
  private device = 'Android phone'
  private ws: SocketLike | null = null
  private attempt = 0
  /** Which of the computer's addresses is next: the one that worked last (0), then the other, in turn. */
  private turn = 0
  /** The address that connected last. */
  private goodHost: string | null = null
  /** When the socket was made, while it has not opened yet. */
  private openingSince: number | null = null
  private retryTimer: ReturnType<typeof setTimeout> | null = null
  private heartbeat: ReturnType<typeof setInterval> | null = null
  private nextId = 1
  /** Counts the messages from the computer: any of them shows the connection still works. */
  private received = 0
  /** The check waiting for an answer, and on which socket: one at a time, whoever asks meanwhile waits for it too. */
  private checking: { socket: SocketLike; done: Promise<boolean> } | null = null
  backgroundIdle = false
  /** The longest wait between tries while the app is open (watchers of other computers wait longer, to save battery). */
  maxBackoffMs = MAX_BACKOFF_MS
  private readonly pending = new Map<string, Pending>()
  private readonly listeners = new Map<string, Set<(payload: unknown) => void>>()
  private readonly stateListeners = new Set<(s: LinkState) => void>()

  constructor(private readonly makeSocket: (url: string) => SocketLike = (url) => new WebSocket(url)) {}

  get connected(): boolean {
    return this.state.kind === 'connected'
  }

  /** The computer this connects to, or null after disconnect. */
  get target(): Computer | null {
    return this.computer
  }

  /** Whether the computer's Tailscale name connected last, and not its address. */
  get overName(): boolean {
    return !!this.goodHost && this.goodHost === this.computer?.dns
  }

  /** Connects to a computer (dropping any other), and keeps reconnecting until told to stop. */
  connect(computer: Computer, device: string): void {
    this.drop()
    this.computer = computer
    this.device = device
    this.attempt = 0
    this.turn = 0
    this.open()
  }

  /**
   * Takes a computer that turned this phone away before (saved as denied) without trying it: the state says
   * denied until the owner tries on purpose (retryNow, connect). A try would count towards its wrong-code limit.
   */
  hold(computer: Computer, device: string, reason: string): void {
    this.drop()
    this.computer = computer
    this.device = device
    this.attempt = 0
    this.setState({ kind: 'denied', reason })
  }

  /** A new name for this phone: the computer gets it with the next (re)connection. */
  setDevice(device: string): void {
    this.device = device
  }

  disconnect(): void {
    this.drop()
    this.computer = null
    this.setState({ kind: 'idle' })
  }

  /** Tries again right away (the app came back to the front, or the owner pressed Try again). */
  retryNow(): void {
    if (!this.computer || this.connected) return
    if (this.ws && this.state.kind === 'connecting' && (this.openingSince === null || Date.now() - this.openingSince < STUCK_OPEN_MS)) return
    this.attempt = 0
    this.turn = 0
    this.drop()
    this.open()
  }

  /**
   * After the phone slept, the connection can look open but be dead; a quick request tells. `limitMs`: how long the
   * answer may take when nothing else is on its way. Resolves true when the computer answered: everything it said before
   * that has arrived too. False: not connected, or no answer in time (slow, or dead and being connected again).
   */
  check(limitMs = CHECK_TIMEOUT_MS): Promise<boolean> {
    // A refused code isn't tried again by itself: each try would count towards the computer's
    // wrong-code limit. The banner's "Try again" (retryNow) does it on purpose.
    const socket = this.ws
    if (!socket || !this.connected) {
      if (this.state.kind !== 'denied') this.retryNow()
      return Promise.resolve(false)
    }
    if (this.checking?.socket === socket) {
      // A shorter check doesn't wait for the longer one under way. Whichever ends first reconnects; the other then sees another socket.
      return limitMs < CHECK_TIMEOUT_MS ? this.checkSocket(socket, limitMs) : this.checking.done
    }
    const done = this.checkSocket(socket, limitMs).finally(() => {
      if (this.checking?.socket === socket) this.checking = null
    })
    this.checking = { socket, done }
    return done
  }

  /** How long the computer may take to answer a check now, given what else is on its way. */
  private checkTimeout(limitMs: number): number {
    // Not another check's own question: that says nothing about the connection.
    const pending = [...this.pending.values()].filter((p) => !p.check)
    if (pending.some((p) => p.big)) return BUSY_CHECK_TIMEOUT_MS
    const since = pending.flatMap((p) => p.bigAnswerSince ?? [])
    if (since.length) {
      // Counted from the request (a picture of the page: from when it can be ready), so one sent before the phone slept gets no more time.
      const age = Date.now() - Math.max(...since)
      // The owner is looking: no extra wait for a picture still being taken, which holds up no other answer.
      return Math.max(CHECK_TIMEOUT_MS, limitMs < CHECK_TIMEOUT_MS ? BIG_ANSWER_RESUME_MS - Math.max(0, age) : BIG_ANSWER_MS - age)
    }
    return pending.length ? Math.max(CHECK_TIMEOUT_MS, limitMs) : limitMs
  }

  private async checkSocket(socket: SocketLike, limitMs: number): Promise<boolean> {
    const before = this.received
    try {
      // Any answer will do, so the smallest one: server:status would send the computer's whole model list each time.
      await this.request('app:info', [], this.checkTimeout(limitMs), true)
      return true
    } catch {
      if (!this.computer || this.ws !== socket) return false
      // Something else arrived meanwhile: slow, not dead. Dropping it would fail everything on its way.
      if (this.received !== before) return false
      this.drop()
      this.open()
      return false
    }
  }

  invoke<K extends InvokeChannel>(channel: K, ...args: Parameters<IpcInvoke[K]>): Promise<Awaited<ReturnType<IpcInvoke[K]>>> {
    return this.request(channel, args, requestTimeoutFor(channel)) as Promise<Awaited<ReturnType<IpcInvoke[K]>>>
  }

  on<K extends EventChannel>(channel: K, listener: (payload: IpcEvents[K]) => void): () => void {
    let set = this.listeners.get(channel)
    if (!set) this.listeners.set(channel, (set = new Set()))
    const l = listener as (payload: unknown) => void
    set.add(l)
    return () => set.delete(l)
  }

  /** Only the computer's own window knows a dropped file's path; a phone file has none (it is uploaded instead). */
  pathForFile(): string {
    return ''
  }

  onState(listener: (s: LinkState) => void): () => void {
    this.stateListeners.add(listener)
    return () => this.stateListeners.delete(listener)
  }

  private request(channel: string, args: unknown[], timeoutMs: number, check = false): Promise<unknown> {
    const ws = this.ws
    if (!ws || !this.connected) return Promise.reject(new Error(`Not connected to ${this.computer?.name ?? 'your computer'}.`))
    const id = String(this.nextId++)
    const data = JSON.stringify({ t: 'invoke', id, channel, args })
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id)
        reject(new UnconfirmedError('Your computer took too long to answer.'))
      }, timeoutMs)
      this.pending.set(id, { resolve, reject, timer, big: data.length >= BIG_REQUEST_CHARS, bigAnswerSince: BIG_ANSWER_CHANNELS.has(channel) ? Date.now() + (channel === 'run:screenshot' ? SHOT_TAKING_MS : 0) : null, check })
      try {
        ws.send(data)
      } catch (e) {
        clearTimeout(timer)
        this.pending.delete(id)
        reject(e instanceof Error ? e : new Error(String(e)))
      }
    })
  }

  private setState(s: LinkState): void {
    this.state = s
    for (const l of this.stateListeners) l(s)
  }

  private nextHost(): string {
    const c = this.computer!
    const hosts = [c.host, c.dns].filter((h): h is string => !!h)
    if (hosts.length > 1 && (this.goodHost && hosts.includes(this.goodHost) ? this.goodHost === hosts[1] : c.nameFirst)) hosts.reverse()
    return hosts[this.turn % hosts.length]
  }

  private open(): void {
    const c = this.computer
    if (!c) return
    const attempt = this.attempt
    this.setState({ kind: 'connecting', attempt, error: this.state.kind === 'connecting' ? this.state.error : undefined })
    const host = this.nextHost()
    let ws: SocketLike
    try {
      ws = this.makeSocket(socketUrl(host, c.port))
    } catch (e) {
      this.lost(e instanceof Error ? e.message : String(e))
      return
    }
    this.ws = ws
    this.openingSince = Date.now()
    let settled = false
    let welcomedAt: number | null = null
    const openTimer = setTimeout(() => ws.close(), OPEN_TIMEOUT_MS)

    ws.onopen = () => {
      if (this.ws === ws) this.openingSince = null
      ws.send(JSON.stringify({ t: 'hello', token: c.token, device: this.device, protocol: REMOTE_PROTOCOL }))
    }
    ws.onmessage = (ev) => {
      if (this.ws !== ws) return
      this.received++
      let msg: Record<string, unknown>
      try {
        msg = JSON.parse(String(ev.data)) as Record<string, unknown>
      } catch {
        return
      }
      switch (msg.t) {
        case 'welcome':
          clearTimeout(openTimer)
          settled = true
          if (msg.protocol !== REMOTE_PROTOCOL) {
            // The computer is kept: once it is updated, coming back to the app (check) or Try again connects. Nothing retries by itself.
            this.drop()
            this.setState({ kind: 'outdated', theirs: Number(msg.protocol), ours: REMOTE_PROTOCOL })
            return
          }
          this.attempt = 0
          this.turn = 0
          this.goodHost = host
          welcomedAt = Date.now()
          this.setState({ kind: 'connected', name: String(msg.name ?? c.name), version: String(msg.version ?? '') })
          this.heartbeat = setInterval(() => void this.check(), 40_000)
          break
        case 'denied':
          clearTimeout(openTimer)
          settled = true
          this.drop()
          if (msg.reason === 'timeout' || msg.reason === 'bad-hello') this.lost('The connection dropped.')
          else this.setState({ kind: 'denied', reason: String(msg.reason) })
          break
        case 'result': {
          const p = this.pending.get(String(msg.id))
          if (!p) return
          this.pending.delete(String(msg.id))
          clearTimeout(p.timer)
          if (msg.ok) p.resolve(msg.value)
          else p.reject(new Error(String(msg.error ?? 'Something went wrong on your computer.')))
          break
        }
        case 'event':
          for (const l of [...(this.listeners.get(String(msg.channel)) ?? [])]) {
            try {
              l(msg.payload)
            } catch (e) {
              console.error(`Listener for ${String(msg.channel)} failed`, e)
            }
          }
          break
      }
    }
    ws.onerror = () => undefined
    ws.onclose = () => {
      clearTimeout(openTimer)
      if (this.ws !== ws) return
      this.ws = null
      if (this.heartbeat) clearInterval(this.heartbeat)
      this.heartbeat = null
      this.failPending(`Lost the connection to ${c.name}.`)
      const lasted = welcomedAt !== null && Date.now() - welcomedAt >= LASTED_MS
      this.lost(settled ? 'The connection dropped.' : `Can't reach ${c.name}.`, lasted)
    }
  }

  /** The socket closed on its own: try again later, a little slower each time. `lasted`: after a good connection the same address is tried first, and at once. */
  private lost(error: string, lasted = false): void {
    if (!this.computer) return
    this.attempt++
    this.turn = lasted ? 0 : this.turn + 1
    const delay = lasted && !this.backgroundIdle ? 0 : Math.min(1000 * 2 ** Math.min(this.attempt - 1, 7), this.backgroundIdle ? Math.max(90_000, this.maxBackoffMs) : this.maxBackoffMs)
    this.setState({ kind: 'connecting', attempt: this.attempt, error })
    this.retryTimer = setTimeout(() => {
      this.retryTimer = null
      this.open()
    }, delay)
  }

  /** Closes the socket without retrying. */
  private drop(): void {
    if (this.heartbeat) clearInterval(this.heartbeat)
    this.heartbeat = null
    if (this.retryTimer) clearTimeout(this.retryTimer)
    this.retryTimer = null
    const ws = this.ws
    this.ws = null
    if (ws) {
      ws.onclose = null
      ws.onmessage = null
      ws.close()
    }
    this.failPending('The connection was closed.')
  }

  private failPending(message: string): void {
    for (const p of this.pending.values()) {
      clearTimeout(p.timer)
      p.reject(new UnconfirmedError(message))
    }
    this.pending.clear()
  }
}

export const link = new RemoteLink()
