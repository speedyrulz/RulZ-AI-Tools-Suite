// The /api/v1/live WebSocket client (docs/new-ui-contract.md, "Live connection").

export const BACKOFF_START_MS = 1000
export const BACKOFF_MAX_MS = 15_000
export const CLOSE_TOKEN = 4401
export const CLOSE_ORIGIN = 4403

/** 1 s, 2 s, 4 s ... 15 s at most, for the n-th retry in a row (n counts from 0). */
export function backoffMs(attempt: number): number {
  return Math.min(BACKOFF_MAX_MS, BACKOFF_START_MS * 2 ** Math.max(0, attempt))
}

export interface SocketLike {
  onopen: ((ev: unknown) => void) | null
  onmessage: ((ev: { data: unknown }) => void) | null
  onclose: ((ev: { code: number }) => void) | null
  onerror: ((ev: unknown) => void) | null
  send(data: string): void
  close(): void
}

export interface LiveOptions {
  url: string
  token: string
  topics: string[]
  createSocket: (url: string) => SocketLike
  setTimer: (fn: () => void, ms: number) => unknown
  clearTimer: (h: unknown) => void
  onEvent: (topic: string, data: unknown) => void
  /** true once the server answered hello; false on any close. */
  onConnection: (connected: boolean) => void
  /** The server closed with 4401 (token unknown) or 4403 (origin refused): the client stops and does not reconnect. */
  onFatal: (code: number) => void
}

export class LiveClient {
  private sock: SocketLike | null = null
  private attempt = 0
  private timer: unknown = null
  private stopped = false
  private helloed = false
  private topics: string[]
  private run: string | undefined

  constructor(private readonly o: LiveOptions) {
    this.topics = o.topics
  }

  /** Replace the subscription: sent at once when the server's hello came, else with the hello. Same set: nothing. */
  setSubscription(topics: string[], run?: string): void {
    if (run === this.run && topics.length === this.topics.length && topics.every((t, i) => t === this.topics[i])) return
    this.topics = topics
    this.run = run
    if (this.helloed && this.sock) this.sock.send(this.subscribeMessage())
  }

  private subscribeMessage(): string {
    return JSON.stringify(this.run ? { type: 'subscribe', topics: this.topics, run: this.run } : { type: 'subscribe', topics: this.topics })
  }

  start(): void {
    this.stopped = false
    this.open()
  }

  stop(): void {
    this.stopped = true
    this.helloed = false
    if (this.timer != null) this.o.clearTimer(this.timer)
    this.timer = null
    const s = this.sock
    this.sock = null
    if (s) {
      s.onopen = null
      s.onmessage = null
      s.onclose = null
      s.onerror = null
      s.close()
    }
  }

  private open(): void {
    const s = this.o.createSocket(this.o.url)
    this.sock = s
    s.onopen = () => {
      if (this.sock === s) s.send(JSON.stringify({ type: 'hello', token: this.o.token }))
    }
    s.onmessage = (ev) => {
      if (this.sock !== s) return
      let msg: { type?: string; topic?: string; data?: unknown }
      try {
        msg = JSON.parse(String(ev.data))
      } catch {
        return
      }
      if (msg.type === 'hello') {
        // The contract's order: the server's hello reply first, then the subscribe.
        s.send(this.subscribeMessage())
        this.helloed = true
        this.attempt = 0
        this.o.onConnection(true)
      } else if (msg.type === 'event' && msg.topic) {
        this.o.onEvent(msg.topic, msg.data)
      }
      // "ping" and anything unknown: nothing to do
    }
    s.onclose = (ev) => {
      if (this.sock !== s) return // an old socket: nothing to do
      this.sock = null
      this.helloed = false
      this.o.onConnection(false)
      if (ev.code === CLOSE_TOKEN || ev.code === CLOSE_ORIGIN) {
        this.stopped = true
        this.o.onFatal(ev.code)
        return
      }
      this.schedule()
    }
    s.onerror = () => {
      /* a close always follows */
    }
  }

  private schedule(): void {
    if (this.stopped || this.timer != null) return
    const wait = backoffMs(this.attempt)
    this.attempt += 1
    this.timer = this.o.setTimer(() => {
      this.timer = null
      if (!this.stopped) this.open()
    }, wait)
  }
}

export function liveUrl(loc: { protocol: string; host: string }): string {
  return `${loc.protocol === 'https:' ? 'wss:' : 'ws:'}//${loc.host}/api/v1/live`
}
