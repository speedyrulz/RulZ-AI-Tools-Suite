import { PHONE_PROTOCOL, type PhoneEventChannel, type PhoneEvents, type PhoneInvoke, type PhoneInvokeChannel } from '@shared/phone'
import { socketUrl, type Computer } from './computers'

// The phone's end of the connection to RulZ LLM Suite on the computer (the message format is in
// src/shared/phone.ts; the desktop's end is in its src/main/phone/).

export type LinkState =
  | { kind: 'idle' }
  | { kind: 'connecting'; attempt: number; error?: string }
  | { kind: 'connected'; name: string; version: string }
  /** The computer turned the phone away; trying again won't help until the owner fixes it. */
  | { kind: 'denied'; reason: 'wrong-code' | 'locked' | 'timeout' | 'bad-hello' | string }
  /** The phone app and the computer app don't speak the same version. */
  | { kind: 'outdated'; theirs: number; ours: number }

const OPEN_TIMEOUT_MS = 8000
const REQUEST_TIMEOUT_MS = 120_000
const MAX_BACKOFF_MS = 15_000

/** The computer answered, but with an error: the link itself is fine. */
export class RemoteError extends Error {
  /** Told by this mark (see isRefused in autosave.ts), not by the class. */
  readonly refused = true
}

/**
 * The request never left the phone, so the computer did nothing with it. Any other failure (a lost connection, no
 * answer in time) says nothing about what the computer did.
 */
export class NotSentError extends Error {
  /** Told by this mark (see isNotSent in autosave.ts), not by the class. */
  readonly notSent = true
}

/** The computer closes the connection for a longer message (maxPayload in the desktop's src/main/phone/server.ts). */
const MAX_MESSAGE_BYTES = 4 * 1024 * 1024

export const TOO_LARGE = 'This text is too long to send to your computer in one piece (more than 4 MB). Shorten it, or move a part of it to another scene or entry.'

/** Refused on the phone, for the computer: sending it would only cost the connection, every time. */
export class TooLargeError extends RemoteError {
  /** Told by this mark (see isTooLarge in autosave.ts), not by the class. */
  readonly tooLarge = true
  constructor() {
    super(TOO_LARGE)
  }
}

/** A character is three bytes at most, so a short message needs no counting. */
const tooLarge = (message: string): boolean =>
  message.length * 3 > MAX_MESSAGE_BYTES && (message.length > MAX_MESSAGE_BYTES || new TextEncoder().encode(message).length > MAX_MESSAGE_BYTES)

/** Asked by the heartbeat: the computer answers null for it from a map lookup, which is as cheap as a request gets. */
const HEARTBEAT_JOB = 'rulz-heartbeat'
/** How long check() waits for an answer. A big one on the way holds up everything behind it, and the browser says nothing
 *  about a message before all of it is in: 0.5 MB takes 50 s on weak mobile data. */
const CHECK_TIMEOUT_MS = 10_000
const CHECK_TIMEOUT_TRANSFER_MS = 90_000
/** Requests whose answer can be a whole story, or a long part of one. (stores/projectUse.ts adds the one it sends.) */
export const BIG_CHANNELS: Set<string> = new Set([
  'adventure:get', 'adventure:exportMarkdown', 'novel:readFile', 'novel:readSnapshot',
  'guided:get', 'guided:scenes', 'guided:scene', 'guided:versionText', 'guided:replyText', 'guided:book', 'guided:bookText'
])

interface Pending {
  channel: string
  resolve: (v: unknown) => void
  reject: (e: Error) => void
  timer: ReturnType<typeof setTimeout>
}

type SocketLike = Pick<WebSocket, 'send' | 'close' | 'readyState'> & {
  onopen: ((ev: Event) => void) | null
  onmessage: ((ev: MessageEvent) => void) | null
  onclose: ((ev: CloseEvent) => void) | null
  onerror: ((ev: Event) => void) | null
}

export class RemoteLink {
  state: LinkState = { kind: 'idle' }
  private computer: Computer | null = null
  private device = 'Android phone'
  private ws: SocketLike | null = null
  private attempt = 0
  private retryTimer: ReturnType<typeof setTimeout> | null = null
  private heartbeat: ReturnType<typeof setInterval> | null = null
  private nextId = 1
  backgroundIdle = false
  private readonly pending = new Map<string, Pending>()
  /** Messages received on any connection: check() sees by it that a slow line still moves. */
  private received = 0
  /** The connection check() is asking about now: the heartbeat does not ask twice at the same time. */
  private checking: SocketLike | null = null
  private readonly listeners = new Map<string, Set<(payload: unknown) => void>>()
  private readonly stateListeners = new Set<(s: LinkState) => void>()

  constructor(private readonly makeSocket: (url: string) => SocketLike = (url) => new WebSocket(url)) {}

  get connected(): boolean {
    return this.state.kind === 'connected'
  }

  /** The computer requests go to (connected or not); null when there is none. */
  get computerId(): string | null {
    return this.computer?.id ?? null
  }

  /** Connects to a computer (dropping any other), and keeps reconnecting until told to stop. */
  connect(computer: Computer, device: string): void {
    this.drop()
    this.computer = computer
    this.device = device
    this.attempt = 0
    this.open()
  }

  disconnect(): void {
    this.drop()
    this.computer = null
    this.setState({ kind: 'idle' })
  }

  /** Tries again right away (the app came back to the front, or the owner pressed Try again). */
  retryNow(): void {
    if (!this.computer || this.connected) return
    if (this.ws && this.state.kind === 'connecting') return
    this.attempt = 0
    this.drop()
    this.open()
  }

  /** After the phone slept, the connection can look open but be dead; a quick request tells. */
  async check(): Promise<void> {
    // A refused code isn't tried again by itself: each try would count towards the computer's
    // wrong-code limit. The banner's "Try again" (retryNow) does it on purpose.
    if (!this.connected) return this.state.kind === 'denied' || this.state.kind === 'outdated' ? undefined : this.retryNow()
    const socket = this.ws
    if (!socket || this.checking === socket) return
    this.checking = socket
    try {
      if ((await this.answers(socket)) || !this.computer || this.ws !== socket) return
      this.drop()
      this.open()
    } finally {
      if (this.checking === socket) this.checking = null
    }
  }

  /** Whether the computer answers a quick request, however long that takes while the line is moving data. */
  private async answers(socket: SocketLike): Promise<boolean> {
    for (;;) {
      const received = this.received
      const transfer = [...this.pending.values()].some((p) => BIG_CHANNELS.has(p.channel))
      try {
        await this.request('writing:job', [HEARTBEAT_JOB], transfer ? CHECK_TIMEOUT_TRANSFER_MS : CHECK_TIMEOUT_MS)
        return true
      } catch (e) {
        // An answer, even an error, means the connection works; only a timeout or a closed socket doesn't.
        if (e instanceof RemoteError) return true
        // Slow, not dead: something came in meanwhile.
        if (this.ws === socket && this.received !== received) continue
        return false
      }
    }
  }

  invoke<K extends PhoneInvokeChannel>(channel: K, ...args: Parameters<PhoneInvoke[K]>): Promise<Awaited<ReturnType<PhoneInvoke[K]>>> {
    return this.request(channel, args, REQUEST_TIMEOUT_MS) as Promise<Awaited<ReturnType<PhoneInvoke[K]>>>
  }

  on<K extends PhoneEventChannel>(channel: K, listener: (payload: PhoneEvents[K]) => void): () => void {
    let set = this.listeners.get(channel)
    if (!set) this.listeners.set(channel, (set = new Set()))
    const l = listener as (payload: unknown) => void
    set.add(l)
    return () => set.delete(l)
  }

  onState(listener: (s: LinkState) => void): () => void {
    this.stateListeners.add(listener)
    return () => this.stateListeners.delete(listener)
  }

  private request(channel: string, args: unknown[], timeoutMs: number): Promise<unknown> {
    const ws = this.ws
    if (!ws || !this.connected) return Promise.reject(new NotSentError(`Not connected to ${this.computer?.name ?? 'your computer'}.`))
    const id = String(this.nextId++)
    const message = JSON.stringify({ t: 'invoke', id, channel, args })
    if (tooLarge(message)) return Promise.reject(new TooLargeError())
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id)
        reject(new Error('Your computer took too long to answer.'))
      }, timeoutMs)
      this.pending.set(id, { channel, resolve, reject, timer })
      try {
        ws.send(message)
      } catch {
        // The socket is closing under us: nothing will ever answer this request.
        clearTimeout(timer)
        this.pending.delete(id)
        reject(new NotSentError(`Lost the connection to ${this.computer?.name ?? 'your computer'}.`))
      }
    })
  }

  private setState(s: LinkState): void {
    this.state = s
    for (const l of this.stateListeners) l(s)
  }

  private hostFor(attempt: number): string {
    const c = this.computer!
    const hosts = [c.host, c.dns].filter((h): h is string => !!h)
    return hosts[attempt % hosts.length]
  }

  private open(): void {
    const c = this.computer
    if (!c) return
    const attempt = this.attempt
    this.setState({ kind: 'connecting', attempt, error: this.state.kind === 'connecting' ? this.state.error : undefined })
    let ws: SocketLike
    try {
      ws = this.makeSocket(socketUrl(this.hostFor(attempt), c.port))
    } catch (e) {
      this.lost(e instanceof Error ? e.message : String(e))
      return
    }
    this.ws = ws
    let settled = false
    const openTimer = setTimeout(() => ws.close(), OPEN_TIMEOUT_MS)

    ws.onopen = () => {
      ws.send(JSON.stringify({ t: 'hello', token: c.token, device: this.device, protocol: PHONE_PROTOCOL }))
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
          if (msg.protocol !== PHONE_PROTOCOL) {
            this.computer = null
            this.drop()
            this.setState({ kind: 'outdated', theirs: Number(msg.protocol), ours: PHONE_PROTOCOL })
            return
          }
          this.attempt = 0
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
          else p.reject(new RemoteError(String(msg.error ?? 'Something went wrong on your computer.')))
          break
        }
        case 'event':
          for (const l of this.listeners.get(String(msg.channel)) ?? []) l(msg.payload)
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
      this.lost(settled ? 'The connection dropped.' : `Can't reach ${c.name}.`)
    }
  }

  /** The socket closed on its own: try again later, a little slower each time. */
  private lost(error: string): void {
    if (!this.computer) return
    this.attempt++
    const delay = Math.min(1000 * 2 ** Math.min(this.attempt - 1, 7), this.backgroundIdle ? 90_000 : MAX_BACKOFF_MS)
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
      p.reject(new Error(message))
    }
    this.pending.clear()
  }
}

export const link = new RemoteLink()
