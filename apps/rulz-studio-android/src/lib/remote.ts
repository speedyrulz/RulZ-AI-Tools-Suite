import { PHONE_PROTOCOL, type PhoneEventChannel, type PhoneEvents, type PhoneInvoke, type PhoneInvokeChannel } from '@shared/phone'
import { socketUrl, type Computer } from './computers'

// The phone's end of the connection to RulZ Studio on the computer (the message format is in
// src/shared/phone.ts; the desktop's end is in its src/main/phone/).

export type LinkState =
  | { kind: 'idle' }
  | { kind: 'connecting'; attempt: number; error?: string }
  | { kind: 'connected'; name: string; version: string }
  /** The computer turned the phone away; trying again won't help until the owner fixes it. */
  | { kind: 'denied'; reason: 'wrong-code' | 'locked' | 'timeout' | 'bad-hello' | 'disconnected' | string }
  /** The phone app and the computer app don't speak the same version. */
  | { kind: 'outdated'; theirs: number; ours: number }

const OPEN_TIMEOUT_MS = 8000
const REQUEST_TIMEOUT_MS = 120_000
const MAX_BACKOFF_MS = 15_000
/** How long check() waits for an answer. A big piece on the way holds up everything behind it: 2 MB (2.8 MB as sent) takes
 *  22 s at 1 Mbit/s, and the browser says nothing about a message before all of it is in. */
const CHECK_TIMEOUT_MS = 10_000
const CHECK_TIMEOUT_TRANSFER_MS = 45_000
/** Requests whose question or answer is big. */
const BIG_CHANNELS: ReadonlySet<string> = new Set(['phone.chunk', 'phone.uploadChunk', 'phone.preview'])
/** The computer refuses a request beyond 8 in flight per connection; the phone keeps to 6 and queues the rest. */
export const MAX_IN_FLIGHT = 6
/** What the computer answers when it is asked for too much at once; asked again after a short wait. */
export const TOO_MANY_MESSAGE = 'Too many requests at once.'
const TOO_MANY_DELAYS_MS = [300, 800, 2000]

/** The computer answered, but with an error: the link itself is fine. */
export class RemoteError extends Error {}

interface Queued {
  /** The connection (RemoteLink.generation) the request was made on. */
  generation: number
  channel: string
  args: unknown[]
  resolve: (v: unknown) => void
  reject: (e: Error) => void
}

interface Pending {
  channel: string
  resolve: (v: unknown) => void
  reject: (e: Error) => void
  timer: ReturnType<typeof setTimeout>
}

type SocketLike = Pick<WebSocket, 'send' | 'close' | 'readyState' | 'bufferedAmount'> & {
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
  /** Requests sent by invoke() that have not been answered yet, and those waiting for a free place (first in, first out). */
  private inFlight = 0
  /** Counts the connections closed so far: a request belongs to the connection it was made on, never to a later one. */
  private generation = 0
  private queue: Queued[] = []
  private readonly listeners = new Map<string, Set<(payload: unknown) => void>>()
  private readonly stateListeners = new Set<(s: LinkState) => void>()

  constructor(private readonly makeSocket: (url: string) => SocketLike = (url) => new WebSocket(url)) {}

  get connected(): boolean {
    return this.state.kind === 'connected'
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
    // An "outdated" answer is tried again (the other app may have been updated meanwhile): it costs no wrong-code try.
    if (!this.connected) return this.state.kind === 'denied' ? undefined : this.retryNow()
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
      // app.version is the cheapest request the contract has: it only returns a string.
      const answer = this.request('app.version', [], transfer ? CHECK_TIMEOUT_TRANSFER_MS : CHECK_TIMEOUT_MS)
      const unsent = socket.bufferedAmount
      try {
        await answer
        return true
      } catch (e) {
        // An answer, even an error, means the connection works; only a timeout or a closed socket doesn't.
        if (e instanceof RemoteError) return true
        // Slow, not dead: something came in, or part of what was waiting went out.
        if (this.ws === socket && (this.received !== received || socket.bufferedAmount < unsent)) continue
        return false
      }
    }
  }

  /**
   * Calls a channel on the computer. At most MAX_IN_FLIGHT requests are on the way at once; the rest wait their turn
   * (and fail with the rest when the connection closes). A "Too many requests at once." answer is asked again after a
   * short wait, a few times.
   */
  async invoke<K extends PhoneInvokeChannel>(channel: K, ...args: Parameters<PhoneInvoke[K]>): Promise<Awaited<ReturnType<PhoneInvoke[K]>>> {
    const generation = this.generation
    for (let attempt = 0; ; attempt++) {
      try {
        return (await this.limited(channel, args, generation)) as Awaited<ReturnType<PhoneInvoke[K]>>
      } catch (e) {
        if (!(e instanceof RemoteError) || e.message !== TOO_MANY_MESSAGE || attempt >= TOO_MANY_DELAYS_MS.length) throw e
        await new Promise((resolve) => setTimeout(resolve, TOO_MANY_DELAYS_MS[attempt]))
        // The connection changed during the wait (another computer, or the same one after a drop): its answer to this
        // request, if any, was lost with it. Asking again could act on the wrong computer, so the request fails.
        if (generation !== this.generation) throw new Error(this.lostMessage())
      }
    }
  }

  private lostMessage(): string {
    return 'The connection changed before the request could be sent again.'
  }

  private limited(channel: string, args: unknown[], generation: number): Promise<unknown> {
    if (generation !== this.generation) return Promise.reject(new Error(this.lostMessage()))
    if (!this.ws || !this.connected) return Promise.reject(new Error(`Not connected to ${this.computer?.name ?? 'your computer'}.`))
    return new Promise((resolve, reject) => {
      this.queue.push({ generation, channel, args, resolve, reject })
      this.pump()
    })
  }

  private pump(): void {
    while (this.inFlight < MAX_IN_FLIGHT && this.queue.length > 0) {
      const next = this.queue.shift()!
      if (next.generation !== this.generation) {
        next.reject(new Error(this.lostMessage()))
        continue
      }
      this.inFlight++
      this.request(next.channel, next.args, REQUEST_TIMEOUT_MS)
        .then(next.resolve, next.reject)
        .finally(() => {
          this.inFlight--
          this.pump()
        })
    }
  }

  /** Waiting requests fail with the connection (the ones already sent are failed by failPending). */
  private failQueued(message: string): void {
    const waiting = this.queue
    this.queue = []
    for (const q of waiting) q.reject(new Error(message))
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
    if (!ws || !this.connected) return Promise.reject(new Error(`Not connected to ${this.computer?.name ?? 'your computer'}.`))
    const id = String(this.nextId++)
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id)
        reject(new Error('Your computer took too long to answer.'))
      }, timeoutMs)
      this.pending.set(id, { channel, resolve, reject, timer })
      try {
        ws.send(JSON.stringify({ t: 'invoke', id, channel, args }))
      } catch {
        // The socket is closing under us: nothing will ever answer this request.
        clearTimeout(timer)
        this.pending.delete(id)
        reject(new Error(`Lost the connection to ${this.computer?.name ?? 'your computer'}.`))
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
            // The computer stays chosen: "Try again" (retryNow) and coming back to the app ask again, in case the
            // other app was updated meanwhile.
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
      this.generation++
      if (this.heartbeat) clearInterval(this.heartbeat)
      this.heartbeat = null
      this.failQueued(`Lost the connection to ${c.name}.`)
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
    this.generation++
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
    this.failQueued('The connection was closed.')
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
