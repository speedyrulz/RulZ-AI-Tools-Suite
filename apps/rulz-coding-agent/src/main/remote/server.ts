import { createHash, randomBytes, randomUUID, timingSafeEqual } from 'node:crypto'
import { createServer, type IncomingMessage, type Server } from 'node:http'
import type { AddressInfo, Socket } from 'node:net'
import type { Duplex } from 'node:stream'
import { WebSocket, WebSocketServer, type RawData } from 'ws'
import { REMOTE_PROTOCOL } from '@shared/defaults'
import type { EventChannel } from '@shared/ipc'
import type { AgentEvent, AppSettings, RemoteClient, RunEvent } from '@shared/types'

// The phone app talks to the same handlers as this computer's window, over a WebSocket on the
// Tailscale address only. Tailscale encrypts the traffic; the pairing code proves it is the owner's phone.
//
// Phone → computer:  { t: 'hello', token, device, protocol }   then   { t: 'invoke', id, channel, args }
// Computer → phone:  { t: 'welcome', protocol, version, name }  { t: 'result', id, ok, value | error }
//                    { t: 'event', channel, payload }           { t: 'denied', reason }

export const REMOTE_PATH = '/rulz'

/**
 * Requests that only make sense on this computer (dialogs, its own browser and Explorer, phone access itself, the saved
 * checks list), and Save to GitHub: it sends the owner's code to the internet, so only this computer's window starts it.
 */
const COMPUTER_ONLY = new Set([
  'dialog:pickFolder',
  'dialog:pickFile',
  'dialog:pickPdfs',
  'shell:showItem',
  'shell:openUrl',
  'pdf:attachPath',
  // "Build this": the box the plan is read and changed in is this computer's window.
  'task:buildPlan',
  // "Bring it back": its button and the warning before a delete are in this computer's window.
  'task:bringBack',
  // "Second look": the report and its buttons are this computer's window.
  'review:start',
  'review:stop',
  'review:fix',
  // The preview is a window on this computer, and its pages are only shown here.
  'run:preview',
  'run:openInBrowser',
  'run:fixPage',
  'run:point',
  'run:cancelPoint',
  'run:pointPicture',
  'checks:list',
  'checks:run',
  'checks:delete',
  'github:status',
  'github:prepare',
  'github:save',
  'github:leaveOut',
  // Coding practice: the phone reads the kit and the runs (coding:kit, coding:state, coding:changed), never starts, stops or deletes.
  'coding:start',
  'coding:stop',
  'coding:delete'
])
export const isComputerOnly = (channel: string): boolean => COMPUTER_ONLY.has(channel) || channel.startsWith('remote:') || channel.startsWith('github:')

/** Events the phone doesn't get ('settings:changed' holds the API key and the pairing code). */
const NOT_SENT = new Set<EventChannel>(['remote:changed', 'settings:changed'])

const HELLO_TIMEOUT_MS = 10_000
const PING_MS = 25_000
/** A phone this far behind (slow network) is dropped; it reconnects and reloads. */
const MAX_BUFFERED = 16 * 1024 * 1024
/**
 * Streamed text waits this long for more of the same and goes out as one message: a model writes dozens of pieces a
 * second, each would be a message of its own, and the phone draws them in larger steps anyway.
 */
const MERGE_MS = 100
/** Text that waits is sent at once when it gets this long (a command that prints a lot). */
const MERGE_MAX_CHARS = 64 * 1024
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

export interface RemoteHost {
  /** `caller` is the id of the phone connection that asked (uploads belong to it). */
  invoke(channel: string, args: unknown[], caller?: string): Promise<unknown>
  /** A phone connection ended: whatever it had under way (uploads) is dropped. */
  disconnected?(caller: string): void
  subscribe(listener: (channel: EventChannel, payload: unknown) => void): () => void
  version: string
  /** This computer's name, shown on the phone. */
  name: string
}

/** Text on its way to the phones, still waiting for more of the same. */
interface HeldText {
  text: string
  /** The event with this text in it. */
  event(text: string): { channel: EventChannel; payload: unknown }
}

/** For an event that only adds text to something: what it adds to (`key`) and the text. Null for every other event. */
function addedText(channel: EventChannel, payload: unknown): (HeldText & { key: string }) | null {
  if (channel === 'run:event') {
    const e = payload as RunEvent
    return e.type === 'output' ? { key: `run\0${e.projectPath}`, text: e.chunk, event: (chunk) => ({ channel, payload: { ...e, chunk } }) } : null
  }
  if (channel !== 'agent:event') return null
  const e = payload as AgentEvent
  if (e.type === 'output') return { key: `output\0${e.projectPath}\0${e.stepId}`, text: e.chunk, event: (chunk) => ({ channel, payload: { ...e, chunk } }) }
  if (e.type !== 'delta' && e.type !== 'reasoning') return null
  return { key: `${e.type}\0${e.projectPath}\0${e.itemId}`, text: e.text, event: (text) => ({ channel, payload: { ...e, text } }) }
}

interface Conn {
  info: RemoteClient
  ws: WebSocket
  alive: boolean
}

export function newToken(): string {
  return randomBytes(24).toString('base64url')
}

const digest = (s: string): Buffer => createHash('sha256').update(s).digest()
export function tokenMatches(given: unknown, expected: string): boolean {
  return typeof given === 'string' && !!expected && timingSafeEqual(digest(given), digest(expected))
}

/** Settings as the phone sees them: no pairing code, and no RulZ LLM Suite API key (the phone never needs it). */
export function settingsForPhone(s: AppSettings): AppSettings {
  return { ...s, remoteToken: '', apiKey: '' }
}

/**
 * Settings only this computer changes, besides the phone-access ones: the RulZ LLM Suite API key and
 * the addresses it is sent to. The phone sees the key as empty, so it must not be able to send it back;
 * and an address set from the phone would make this computer send the key to that server (the saved
 * and the last-used address are both tried with the key when connecting).
 */
const COMPUTER_ONLY_SETTINGS: ReadonlySet<string> = new Set<keyof AppSettings>(['apiKey', 'serverUrl', 'lastServerUrl'])

/** A settings change from the phone, without the settings only this computer changes. */
export function settingsPatchFromPhone(patch: unknown): Partial<AppSettings> {
  if (!patch || typeof patch !== 'object') return {}
  return Object.fromEntries(
    Object.entries(patch).filter(([k]) => !k.startsWith('remote') && !COMPUTER_ONLY_SETTINGS.has(k))
  ) as Partial<AppSettings>
}

export class RemoteServer {
  private servers: Server[] = []
  /** Every open connection, also one that has not sent anything yet: Node's close() would wait for those. */
  private readonly sockets = new Set<Socket>()
  /**
   * Big messages (the whole project's state: text and code) are compressed for a phone that offers it, about 3 times
   * smaller on mobile data. Streamed text stays under the threshold. `maxPayload` counts the size after unpacking.
   */
  private readonly wss = new WebSocketServer({
    noServer: true,
    maxPayload: 4 * 1024 * 1024,
    perMessageDeflate: { threshold: 16 * 1024, zlibDeflateOptions: { level: 3 }, serverNoContextTakeover: true, clientNoContextTakeover: true }
  })
  private readonly conns = new Map<string, Conn>()
  /** Connections still waiting for their hello. */
  /** Connections waiting for their pairing code, and where each comes from. */
  private readonly pending = new Map<WebSocket, string>()
  private readonly failures = new Map<string, { count: number; until: number; last: number }>()
  private token = ''
  private unsubscribe: (() => void) | null = null
  private pinger: NodeJS.Timeout | null = null
  /**
   * Streamed text not sent yet, by what it belongs to. Everything else that is sent (an event, an answer, a welcome)
   * sends this first, so a phone gets the same things in the same order as without the wait.
   */
  private readonly held = new Map<string, HeldText>()
  private heldTimer: NodeJS.Timeout | null = null

  constructor(
    private readonly host: RemoteHost,
    private readonly onClientsChanged: (clients: RemoteClient[]) => void
  ) {}

  get listening(): boolean {
    return this.servers.length > 0
  }

  /** The port actually listened on (differs from the one asked for only when that was 0, in tests). */
  get port(): number | undefined {
    return (this.servers[0]?.address() as AddressInfo | null)?.port
  }

  clients(): RemoteClient[] {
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
      if (code === 'EADDRINUSE') throw new Error(`Port ${port} is already used by another program. Close that program; phone access tries again by itself.`)
      if (code === 'EADDRNOTAVAIL') throw new Error('The Tailscale address is not available. Is Tailscale connected?')
      throw e
    }
    this.unsubscribe = this.host.subscribe((channel, payload) => this.send(channel, payload))
    this.pinger = setInterval(() => this.ping(), PING_MS)
  }

  /** Phones must use the new code from now on; those connected with the old one are disconnected. */
  setToken(token: string): void {
    this.sendHeld()
    this.token = token
    // A phone that kept trying the old code must not stay locked out with the new one.
    this.failures.clear()
    for (const c of this.conns.values()) c.ws.close(4001, 'The pairing code changed.')
  }

  async close(): Promise<void> {
    this.unsubscribe?.()
    this.unsubscribe = null
    this.sendHeld()
    if (this.pinger) clearInterval(this.pinger)
    this.pinger = null
    for (const c of this.conns.values()) c.ws.terminate()
    this.conns.clear()
    for (const ws of this.pending.keys()) ws.terminate()
    this.pending.clear()
    const servers = this.servers
    this.servers = []
    const closed = Promise.all(servers.map((s) => new Promise<void>((r) => s.close(() => r()))))
    // Off means off now: a connection still waiting to say hello is cut too.
    for (const socket of this.sockets) socket.destroy()
    await closed
  }

  private listenOn(address: string, port: number): Promise<Server> {
    const server = createServer((req, res) => {
      // A plain request answers "is this RulZ Coding Agent?" and nothing else.
      if (req.method === 'GET' && (req.url === '/' || req.url === REMOTE_PATH)) {
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end(JSON.stringify({ app: 'rulz-coding-agent', protocol: REMOTE_PROTOCOL }))
      } else {
        res.writeHead(404).end()
      }
    })
    server.on('connection', (socket) => {
      this.sockets.add(socket)
      socket.once('close', () => this.sockets.delete(socket))
    })
    server.on('upgrade', (req, socket, head) => {
      if (server.listening) this.upgrade(req, socket, head)
      else socket.destroy()
    })
    return new Promise((resolve, reject) => {
      server.once('error', reject)
      server.listen(port, address, () => {
        server.off('error', reject)
        resolve(server)
      })
    })
  }

  private upgrade(req: IncomingMessage, socket: Duplex, head: Buffer): void {
    // Node takes its own error listener off the socket for an upgrade; a client that resets the connection
    // would otherwise raise an uncaught ECONNRESET in the main process. ws sets its own after handleUpgrade.
    const onError = (): void => {
      socket.destroy()
    }
    socket.on('error', onError)
    const path = (req.url ?? '').split('?')[0]
    if (path !== REMOTE_PATH) {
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
    socket.off('error', onError)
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
    // Forget addresses whose wrong codes and lockout are long past, so the list can't keep growing.
    const now = Date.now()
    for (const [a, old] of this.failures) if (old.until < now && now - old.last > LOCKOUT_MS) this.failures.delete(a)
    let f = this.failures.get(address) ?? { count: 0, until: 0, last: 0 }
    // Wrong codes from long ago don't count towards a lockout.
    if (f.last && f.until === 0 && Date.now() - f.last > LOCKOUT_MS) f = { count: 0, until: 0, last: 0 }
    f.last = Date.now()
    f.count++
    if (f.count >= MAX_FAILURES) f.until = Date.now() + LOCKOUT_MS
    this.failures.set(address, f)
  }

  private accept(ws: WebSocket, address: string): void {
    // First of all: a refused connection still reads frames while it closes, and a bad one without a listener would be an
    // uncaught error in the main process.
    ws.on('error', () => ws.terminate())
    const deny = (reason: 'wrong-code' | 'locked' | 'timeout' | 'bad-hello'): void => {
      // No longer waiting for a code (closing can take a while, and mustn't hold a slot meanwhile).
      this.pending.delete(ws)
      ws.send(JSON.stringify({ t: 'denied', reason }))
      ws.close(4001, reason)
    }
    if (this.lockedOut(address)) return deny('locked')
    this.pending.set(ws, address)
    ws.once('close', () => this.pending.delete(ws))
    const timer = setTimeout(() => deny('timeout'), HELLO_TIMEOUT_MS)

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
      const conn: Conn = { info: { id: randomUUID(), device, address, since: Date.now() }, ws, alive: true }
      // Text from before this phone was here is for the others only.
      this.sendHeld()
      this.conns.set(conn.info.id, conn)
      ws.on('pong', () => (conn.alive = true))
      ws.on('message', (d) => {
        // A request that was still on its way when phone access was turned off or the pairing code changed is not run.
        if (ws.readyState === WebSocket.OPEN && this.conns.has(conn.info.id)) void this.request(conn, parse(d))
      })
      ws.on('close', () => {
        this.host.disconnected?.(conn.info.id)
        if (this.conns.delete(conn.info.id)) this.onClientsChanged(this.clients())
      })
      ws.send(JSON.stringify({ t: 'welcome', protocol: REMOTE_PROTOCOL, version: this.host.version, name: this.host.name }))
      this.onClientsChanged(this.clients())
    })
  }

  private async request(conn: Conn, msg: Record<string, unknown> | null): Promise<void> {
    if (msg?.t !== 'invoke' || typeof msg.id !== 'string' || typeof msg.channel !== 'string') return
    const { id, channel } = msg
    const args = Array.isArray(msg.args) ? msg.args : []
    let reply: object
    try {
      if (isComputerOnly(channel)) throw new Error('That can only be done on the computer.')
      const value = await this.host.invoke(channel, channel === 'settings:update' ? [settingsPatchFromPhone(args[0])] : args, conn.info.id)
      const isSettings = channel === 'settings:get' || channel === 'settings:update'
      reply = { t: 'result', id, ok: true, value: isSettings && value ? settingsForPhone(value as AppSettings) : value }
    } catch (e) {
      reply = { t: 'result', id, ok: false, error: e instanceof Error ? e.message : String(e) }
    }
    // An answer can hold the text that still waits (the project's state): sent after it, that text would show twice.
    this.sendHeld()
    if (conn.ws.readyState === WebSocket.OPEN) conn.ws.send(JSON.stringify(reply))
  }

  private send(channel: EventChannel, payload: unknown): void {
    if (NOT_SENT.has(channel) || !this.conns.size) return
    const added = addedText(channel, payload)
    if (!added) {
      this.sendHeld()
      this.sendNow(channel, payload)
      return
    }
    const { key, ...held } = added
    const text = (this.held.get(key)?.text ?? '') + held.text
    this.held.set(key, { ...held, text })
    if (text.length >= MERGE_MAX_CHARS) this.sendHeld()
    else this.heldTimer ??= setTimeout(() => this.sendHeld(), MERGE_MS)
  }

  /** Sends the streamed text that waits. Texts for different things don't depend on each other, so only the order within one counts. */
  private sendHeld(): void {
    if (this.heldTimer) clearTimeout(this.heldTimer)
    this.heldTimer = null
    const waiting = [...this.held.values()]
    this.held.clear()
    for (const { text, event } of waiting) {
      const { channel, payload } = event(text)
      this.sendNow(channel, payload)
    }
  }

  private sendNow(channel: EventChannel, payload: unknown): void {
    const text = JSON.stringify({ t: 'event', channel, payload })
    for (const c of this.conns.values()) {
      if (c.ws.readyState !== WebSocket.OPEN) continue
      if (c.ws.bufferedAmount > MAX_BUFFERED) c.ws.terminate()
      else c.ws.send(text)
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
