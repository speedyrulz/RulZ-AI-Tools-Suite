import { createHash, randomBytes, randomUUID, timingSafeEqual } from 'node:crypto'
import { createServer, type IncomingMessage, type Server } from 'node:http'
import type { AddressInfo } from 'node:net'
import type { Duplex } from 'node:stream'
import { WebSocket, WebSocketServer, type RawData } from 'ws'
import type { NovelChange } from '@shared/novel'
import { PHONE_EVENTS, PHONE_FEATURE_WORDS, PHONE_PATH, PHONE_PROTOCOL, type PhoneClient, type PhoneEventChannel } from '@shared/phone'
import { markAnswer, StateEvent, type SentStates } from './projectStates'

// The phone app talks to this computer over a WebSocket on the Tailscale address only. Tailscale encrypts the
// traffic; the pairing code proves it is the owner's phone. Only the channels in PHONE_INVOKE are answered and only
// the events in PHONE_EVENTS are sent (contract: src/shared/phone.ts).
//
// Phone → computer:  { t: 'hello', token, device, protocol, features? }   then   { t: 'invoke', id, channel, args }
// Computer → phone:  { t: 'welcome', protocol, version, name }  { t: 'result', id, ok, value | error }
//                    { t: 'event', channel, payload }           { t: 'denied', reason }

const HELLO_TIMEOUT_MS = 10_000
const PING_MS = 25_000
/** A phone this far behind (slow network) is dropped; it reconnects and reloads. */
const MAX_BUFFERED = 16 * 1024 * 1024
const MAX_FAILURES = 10
const LOCKOUT_MS = 10 * 60_000
/** Connections that haven't said hello yet, at most (each is dropped after HELLO_TIMEOUT_MS anyway). */
const MAX_PENDING = 16
/** The same from one address (one of your devices), so a single device can't fill every slot and keep your phone out. */
const MAX_PENDING_PER_ADDRESS = 8

/**
 * Pages allowed to connect: the phone app (its WebView serves the app from http://localhost) and
 * clients that aren't browsers (no Origin). A web page open in a browser on a device in the
 * tailnet can't connect, so it can't use up the wrong-code limit and lock the phone out.
 */
export function originAllowed(origin: string | undefined): boolean {
  if (!origin) return true
  return /^(https?|capacitor):\/\/localhost(:\d+)?$/i.test(origin)
}

export interface PhoneHost {
  /** Answers one phone request. `owner` is 'phone:<clientId>'. Refusals and failures throw. */
  invoke(owner: string, channel: string, args: unknown[]): Promise<unknown>
  /** `folder`: the project a guided event belongs to (S3, docs/guided-writing-design.md 11.3). */
  subscribe(listener: (channel: string, payload: unknown, folder?: string) => void): () => void
  /**
   * S3: whether a phone holds a project open. Every guided:* event goes only to the connections that hold its folder,
   * checked per event; without this hook no guided event is sent to any phone.
   */
  ownsProject?(owner: string, folder: string): boolean
  /** A phone's connection ended: release what it held (open projects). Must be safe to call twice. */
  release?(owner: string): void | Promise<void>
  version: string
  /** This computer's name, shown on the phone. */
  name: string
}

interface Conn {
  info: PhoneClient
  ws: WebSocket
  alive: boolean
  owner: string
  /** The order in which connections were opened (not the one in which they paired). */
  opened: number
  /** Its requests that are running. */
  running: Set<Promise<void>>
  /** The project states it was sent; null for a phone that can't take word counts alone (projectStates.ts). */
  states: SentStates | null
}

export function newToken(): string {
  return randomBytes(32).toString('base64url')
}

const digest = (s: string): Buffer => createHash('sha256').update(s).digest()
export function tokenMatches(given: unknown, expected: string): boolean {
  return typeof given === 'string' && !!expected && timingSafeEqual(digest(given), digest(expected))
}

export class PhoneServer {
  private servers: Server[] = []
  /**
   * What goes to a phone that offers it is compressed: a big reply (a whole adventure, a long scene) about 4 times
   * smaller. On a slow mobile link the phone's own sign-of-life request waits behind such a reply, and it gives up on
   * the connection when that takes too long. The compressor keeps its window between messages (about 300 KB of memory
   * per phone), because text that streams is sent whole about 4 times a second and each time differs from the last by a
   * few words. serverNoContextTakeover is left out, not false: with false a phone that asks for it would be refused.
   * The threshold only counts for such a phone. `maxPayload` counts the size after unpacking.
   */
  private readonly wss = new WebSocketServer({
    noServer: true,
    maxPayload: 4 * 1024 * 1024,
    perMessageDeflate: { threshold: 1024, zlibDeflateOptions: { level: 3 }, clientNoContextTakeover: true }
  })
  private readonly conns = new Map<string, Conn>()
  /** Connections waiting for their pairing code, and where each comes from. */
  private readonly pending = new Map<WebSocket, string>()
  private readonly failures = new Map<string, { count: number; until: number }>()
  private token = ''
  private openedCount = 0
  private unsubscribe: (() => void) | null = null
  private pinger: NodeJS.Timeout | null = null

  constructor(
    private readonly host: PhoneHost,
    private readonly onClientsChanged: (clients: PhoneClient[]) => void
  ) {}

  get listening(): boolean {
    return this.servers.length > 0
  }

  /** The port actually listened on (differs from the one asked for only when that was 0, in tests). */
  get port(): number | undefined {
    return (this.servers[0]?.address() as AddressInfo | null)?.port
  }

  clients(): PhoneClient[] {
    return [...this.conns.values()].map((c) => c.info)
  }

  /** Listens on each address (all must work), replacing any earlier listening. */
  async listen(addresses: string[], port: number, token: string): Promise<void> {
    await this.close()
    this.token = token
    try {
      for (const address of addresses) this.servers.push(await this.listenOn(address, port))
    } catch (e) {
      await this.close()
      const code = (e as NodeJS.ErrnoException).code
      if (code === 'EADDRINUSE') throw new Error(`Port ${port} is already used by another program. Choose another port.`)
      if (code === 'EADDRNOTAVAIL') throw new Error('The Tailscale address is not available. Is Tailscale connected?')
      throw e
    }
    this.unsubscribe = this.host.subscribe((channel, payload, folder) => this.send(channel, payload, folder))
    this.pinger = setInterval(() => this.ping(), PING_MS)
  }

  /** Phones must use the new code from now on; those connected with the old one are disconnected. */
  setToken(token: string): void {
    this.token = token
    for (const c of this.conns.values()) c.ws.close(4001, 'The pairing code changed.')
  }

  /** Disconnects one phone. */
  disconnect(clientId: string): void {
    this.conns.get(clientId)?.ws.close(4002, 'Disconnected on the computer.')
  }

  async close(): Promise<void> {
    this.unsubscribe?.()
    this.unsubscribe = null
    if (this.pinger) clearInterval(this.pinger)
    this.pinger = null
    const gone = [...this.conns.values()]
    for (const c of gone) c.ws.terminate()
    this.conns.clear()
    for (const c of gone) this.release(c)
    for (const ws of this.pending.keys()) ws.terminate()
    this.pending.clear()
    const servers = this.servers
    this.servers = []
    await Promise.all(
      servers.map(
        (s) =>
          new Promise<void>((r) => {
            s.close(() => r())
            // A peer that holds a plain HTTP connection open must not stall the close (and the queue behind it).
            s.closeAllConnections?.()
          })
      )
    )
  }

  /**
   * Lets go of what a connection held, once its running requests are done: a project dropped while one of them still
   * writes could be opened again beside it, and the late write would undo what was saved meanwhile.
   */
  private release(conn: Conn): void {
    if (conn.running.size) return void Promise.allSettled([...conn.running]).then(() => this.releaseNow(conn))
    this.releaseNow(conn)
  }

  private releaseNow(conn: Conn): void {
    try {
      void Promise.resolve(this.host.release?.(conn.owner)).catch(() => undefined)
    } catch {
      // Releasing is best effort; the project is dropped at quit anyway.
    }
  }

  private listenOn(address: string, port: number): Promise<Server> {
    const server = createServer((req, res) => {
      // A plain request answers "is this RulZ LLM Suite?" and nothing else.
      if (req.method === 'GET' && (req.url === '/' || req.url === PHONE_PATH)) {
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end(JSON.stringify({ app: 'rulz-llm-suite', protocol: PHONE_PROTOCOL }))
      } else {
        res.writeHead(404).end()
      }
    })
    server.on('upgrade', (req, socket, head) => this.upgrade(req, socket, head))
    return new Promise((resolve, reject) => {
      server.once('error', reject)
      server.listen(port, address, () => {
        server.off('error', reject)
        resolve(server)
      })
    })
  }

  private upgrade(req: IncomingMessage, socket: Duplex, head: Buffer): void {
    // Node stops listening for errors once it hands the socket over: a client that resets the connection while it is
    // refused would otherwise be an uncaught error in the whole app.
    socket.on('error', () => socket.destroy())
    const path = (req.url ?? '').split('?')[0]
    if (path !== PHONE_PATH) {
      socket.end('HTTP/1.1 404 Not Found\r\n\r\n')
      return
    }
    if (!originAllowed(req.headers.origin)) {
      socket.end('HTTP/1.1 403 Forbidden\r\n\r\n')
      return
    }
    const address = req.socket.remoteAddress ?? ''
    let fromHere = 0
    for (const a of this.pending.values()) if (a === address) fromHere++
    if (this.pending.size >= MAX_PENDING || fromHere >= MAX_PENDING_PER_ADDRESS) {
      socket.end('HTTP/1.1 503 Service Unavailable\r\n\r\n')
      return
    }
    this.wss.handleUpgrade(req, socket, head, (ws) => this.accept(ws, address))
  }

  private lockedOut(address: string): boolean {
    const f = this.failures.get(address)
    if (!f) return false
    if (f.until && f.until < Date.now()) {
      this.failures.delete(address)
      return false
    }
    return f.count >= MAX_FAILURES
  }

  private failed(address: string): void {
    const f = this.failures.get(address) ?? { count: 0, until: 0 }
    f.count++
    if (f.count >= MAX_FAILURES) f.until = Date.now() + LOCKOUT_MS
    this.failures.set(address, f)
  }

  private accept(ws: WebSocket, address: string): void {
    const deny = (reason: 'wrong-code' | 'locked' | 'timeout' | 'bad-hello'): void => {
      // No longer waiting for a code (closing can take a while, and mustn't hold a slot meanwhile).
      this.pending.delete(ws)
      ws.send(JSON.stringify({ t: 'denied', reason }))
      ws.close(4001, reason)
    }
    // First: a socket that errors before anything else is set up must not crash or linger.
    ws.on('error', () => ws.terminate())
    if (this.lockedOut(address)) return deny('locked')
    this.pending.set(ws, address)
    const opened = ++this.openedCount
    const timer = setTimeout(() => deny('timeout'), HELLO_TIMEOUT_MS)
    ws.once('close', () => {
      clearTimeout(timer)
      this.pending.delete(ws)
    })

    ws.once('message', (data) => {
      clearTimeout(timer)
      this.pending.delete(ws)
      // Already refused (the hello came too late, while the socket was closing).
      if (ws.readyState !== WebSocket.OPEN) return
      const msg = parse(data)
      if (msg?.t !== 'hello') return deny('bad-hello')
      // Checked again here: connections opened side by side would each get a guess past the limit.
      if (this.lockedOut(address)) return deny('locked')
      if (!tokenMatches(msg.token, this.token)) {
        this.failed(address)
        return deny(this.lockedOut(address) ? 'locked' : 'wrong-code')
      }
      this.failures.delete(address)
      const device = typeof msg.device === 'string' && msg.device.trim() ? msg.device.trim().slice(0, 60) : 'Phone'
      if (!this.dropEarlier(address, device, opened)) return ws.terminate()
      const id = randomUUID()
      const states = Array.isArray(msg.features) && msg.features.includes(PHONE_FEATURE_WORDS) ? new Map() : null
      const conn: Conn = { info: { id, device, address, connectedAt: Date.now() }, ws, alive: true, owner: `phone:${id}`, opened, running: new Set(), states }
      this.conns.set(id, conn)
      ws.on('pong', () => (conn.alive = true))
      ws.on('message', (d) => {
        // Closed by this computer (dropEarlier, a new code, Disconnect): what was still on its way is not run. A phone
        // that closes the connection itself is still open here when its last requests arrive, so those are.
        if (ws.readyState !== WebSocket.OPEN) return
        const run: Promise<void> = this.request(conn, parse(d)).finally(() => conn.running.delete(run))
        conn.running.add(run)
      })
      ws.on('close', () => {
        if (this.conns.delete(id)) {
          this.release(conn)
          this.onClientsChanged(this.clients())
        }
      })
      ws.send(JSON.stringify({ t: 'welcome', protocol: PHONE_PROTOCOL, version: this.host.version, name: this.host.name }))
      this.onClientsChanged(this.clients())
    })
  }

  /**
   * A phone that connects again has lost the connection it had, which can look open here until the next pings. A save
   * still on its way there must not run any more: the phone may have gone back to the text that save was based on, so
   * its baseHash would fit and the old text would replace the newer one. (A request that had already arrived goes on;
   * the store runs the phone's next read or save of that file after it.) False when the phone has a connection that
   * was opened after this one: this one is the old one then, and only its hello was late.
   * The phone is known by its Tailscale address, which no other device has, and its name, so phones that share an
   * address behind a router stay apart.
   */
  private dropEarlier(address: string, device: string, opened: number): boolean {
    const others = [...this.conns.values()].filter((c) => c.info.address === address && c.info.device === device)
    if (others.some((c) => c.opened > opened)) return false
    for (const c of others) {
      this.conns.delete(c.info.id)
      c.ws.terminate()
      this.release(c)
    }
    return true
  }

  private async request(conn: Conn, msg: Record<string, unknown> | null): Promise<void> {
    if (msg?.t !== 'invoke' || typeof msg.id !== 'string' || typeof msg.channel !== 'string') return
    const { id, channel } = msg
    const args = Array.isArray(msg.args) ? msg.args : []
    let reply: object
    try {
      const value = await this.host.invoke(conn.owner, channel, args)
      reply = { t: 'result', id, ok: true, value: conn.states ? markAnswer(conn.states, value) : value }
    } catch (e) {
      reply = { t: 'result', id, ok: false, error: e instanceof Error ? e.message : String(e) }
    }
    if (conn.ws.readyState === WebSocket.OPEN) conn.ws.send(JSON.stringify(reply))
  }

  private send(channel: string, payload: unknown, folder?: string): void {
    if (!PHONE_EVENTS.has(channel as PhoneEventChannel) || !this.conns.size) return
    // S3 (11.3): guided events carry story text and raw replies, so each goes only to the phones that hold its
    // project, checked per event and per connection. The folder is the one given, else the payload's own; an event
    // with neither is not sent. Other events (novel:changed, writing:job, the Adventure events) go to every phone.
    let guidedFolder: string | null = null
    if (channel.startsWith('guided:')) {
      const f = folder ?? (payload && typeof payload === 'object' ? (payload as { folder?: unknown }).folder : undefined)
      if (typeof f !== 'string' || f === '' || !this.host.ownsProject) return
      guidedFolder = f
    }
    const change = channel === 'novel:changed' ? (payload as NovelChange) : null
    let text: string | undefined
    let state: StateEvent | undefined
    for (const c of this.conns.values()) {
      if (c.ws.readyState !== WebSocket.OPEN) continue
      if (guidedFolder !== null && !this.ownsSafe(c.owner, guidedFolder)) continue
      if (c.ws.bufferedAmount > MAX_BUFFERED) c.ws.terminate()
      else if (c.states && change?.kind === 'state') c.ws.send((state ??= new StateEvent(change.state)).textFor(c.states))
      else c.ws.send((text ??= JSON.stringify({ t: 'event', channel, payload })))
    }
  }

  private ownsSafe(owner: string, folder: string): boolean {
    try {
      return this.host.ownsProject?.(owner, folder) === true
    } catch {
      return false
    }
  }

  private ping(): void {
    for (const c of this.conns.values()) {
      if (!c.alive) {
        c.ws.terminate()
        continue
      }
      c.alive = false
      c.ws.ping()
    }
  }
}

function parse(data: RawData): Record<string, unknown> | null {
  try {
    const v: unknown = JSON.parse(data.toString())
    return v && typeof v === 'object' ? (v as Record<string, unknown>) : null
  } catch {
    return null
  }
}
