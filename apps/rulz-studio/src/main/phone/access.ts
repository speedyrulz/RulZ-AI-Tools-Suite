// Turns phone access on and off, keeps it listening on the Tailscale address, and makes pairing codes.
// Adapted from RulZ LLM Suite's src/main/phone/access.ts (Studio's settings store is synchronous).
import { hostname } from 'node:os'
import QRCode from 'qrcode'
import { PHONE_LINK_SCHEME, type PhonePairing, type PhoneStatus } from '@shared/phone'
import type { PhoneAccessSettings } from '../settings'
import { newToken, PhoneServer, type PhoneHost } from './server'
import { tailscaleAddresses, tailscaleDnsName } from './tailscale'

/** How often to look for Tailscale coming up (or its address changing) while phone access is on. */
const WATCH_MS = 15_000

export interface PhoneAccessOptions {
  settings: { phone(): PhoneAccessSettings; setPhone(patch: Partial<PhoneAccessSettings>): PhoneAccessSettings }
  host: PhoneHost
  emit: (status: PhoneStatus) => void
  /** Addresses to listen on; tests pass 127.0.0.1. */
  addresses?: () => string[]
  dnsName?: () => Promise<string | undefined>
  /** This computer's name for the pairing link (default: the MagicDNS short name, else the host name). */
  name?: () => string
}

export class PhoneAccess {
  private readonly server: PhoneServer
  private readonly addresses: () => string[]
  private readonly dnsName: () => Promise<string | undefined>
  private listeningOn: string[] = []
  private listeningPort = 0
  /** The pairing code the server holds. */
  private serverToken = ''
  private watch: NodeJS.Timeout | null = null
  private state: PhoneStatus['state'] = 'off'
  private error: string | undefined
  private dns: string | undefined
  private busy: Promise<void> = Promise.resolve()
  private disposed = false

  constructor(private readonly opts: PhoneAccessOptions) {
    this.addresses = opts.addresses ?? (() => tailscaleAddresses())
    this.dnsName = opts.dnsName ?? tailscaleDnsName
    this.server = new PhoneServer(opts.host, () => this.changed())
  }

  /** The port the server really listens on (tests ask for port 0). */
  get listeningPortNow(): number | undefined {
    return this.server.port
  }

  status(): PhoneStatus {
    const s = this.opts.settings.phone()
    return {
      enabled: s.phoneEnabled,
      state: this.state,
      port: s.phonePort,
      addresses: this.listeningOn.length ? this.listeningOn : this.addresses(),
      ...(this.dns ? { dnsName: this.dns } : {}),
      clients: this.server.clients(),
      ...(this.error ? { error: this.error } : {})
    }
  }

  /** Phones connected now. */
  clientCount(): number {
    return this.server.clients().length
  }

  /** Disconnects one paired phone (it can connect again with the same code). */
  disconnect(clientId: string): void {
    this.server.disconnect(clientId)
  }

  /** Starts listening if phone access was left on. */
  start(): Promise<void> {
    return this.serial(() => this.apply())
  }

  async setEnabled(enabled: boolean): Promise<PhoneStatus> {
    await this.serial(async () => {
      this.opts.settings.setPhone({ phoneEnabled: enabled })
      await this.apply()
    })
    return this.status()
  }

  async setPort(port: number): Promise<PhoneStatus> {
    await this.serial(async () => {
      this.opts.settings.setPhone({ phonePort: port })
      await this.apply()
    })
    return this.status()
  }

  pairing(): Promise<PhonePairing> {
    return this.serial(() => this.pairingNow())
  }

  newToken(): Promise<PhonePairing> {
    return this.serial(async () => {
      this.opts.settings.setPhone({ phoneToken: newToken() })
      return this.pairingNow()
    })
  }

  /** Stops listening for good (quit): every phone is disconnected. */
  async dispose(): Promise<void> {
    this.disposed = true
    this.stopWatch()
    await this.serial(() => this.server.close())
  }

  /** Runs one step at a time (settings changes, token changes and the listening state never interleave). */
  private serial<T>(fn: () => Promise<T>): Promise<T> {
    const run = this.busy.then(fn, fn)
    this.busy = run.then(
      () => undefined,
      () => undefined
    )
    return run
  }

  /** The pairing code: made here if it is missing, and handed to the server whenever it differs from the one it holds. */
  private currentToken(): string {
    if (!this.opts.settings.phone().phoneToken) this.opts.settings.setPhone({ phoneToken: newToken() })
    const token = this.opts.settings.phone().phoneToken
    if (token !== this.serverToken) {
      this.serverToken = token
      this.server.setToken(token)
    }
    return token
  }

  private async pairingNow(): Promise<PhonePairing> {
    const token = this.currentToken()
    const s = this.opts.settings.phone()
    const host = this.status().addresses[0] ?? ''
    const name = this.opts.name?.() || this.dns?.split('.')[0] || hostname()
    const params = new URLSearchParams({ host, port: String(s.phonePort), token, name })
    const url = `${PHONE_LINK_SCHEME}://pair?${params}`
    const qrSvg = await QRCode.toString(url, { type: 'svg', margin: 1, errorCorrectionLevel: 'M' })
    return { url, qrSvg, host, port: s.phonePort, token, name }
  }

  private changed(): void {
    try {
      this.opts.emit(this.status())
    } catch {
      /* the window is closing */
    }
  }

  private stopWatch(): void {
    if (this.watch) clearInterval(this.watch)
    this.watch = null
  }

  /** Brings the server in line with the settings and the current Tailscale addresses. */
  private async apply(): Promise<void> {
    let s = this.opts.settings.phone()
    if (!s.phoneEnabled || this.disposed) {
      this.stopWatch()
      await this.server.close()
      this.listeningOn = []
      this.state = 'off'
      this.error = undefined
      this.changed()
      return
    }
    // Turning on makes the first pairing code.
    this.currentToken()
    s = this.opts.settings.phone()
    this.watch ??= setInterval(() => void this.serial(() => this.apply()), WATCH_MS)
    const addresses = this.addresses()
    if (!addresses.length) {
      await this.server.close()
      this.listeningOn = []
      this.state = 'no-tailscale'
      this.error = undefined
      this.changed()
      return
    }
    const same = this.server.listening && addresses.join() === this.listeningOn.join() && s.phonePort === this.listeningPort && this.state === 'on'
    if (same) return
    this.state = 'starting'
    this.changed()
    try {
      await this.server.listen(addresses, s.phonePort, s.phoneToken)
      this.serverToken = s.phoneToken
      this.listeningOn = addresses
      this.listeningPort = s.phonePort
      this.state = 'on'
      this.error = undefined
      this.dns = await this.dnsName()
    } catch (e) {
      this.listeningOn = []
      this.state = 'error'
      this.error = e instanceof Error ? e.message : String(e)
    }
    this.changed()
  }
}
