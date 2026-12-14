/** A computer running RulZ Coding Agent that this phone has paired with. */
export interface Computer {
  id: string
  /** Shown in the app, e.g. "my-pc". */
  name: string
  /** Tailscale address, e.g. 100.88.114.32. */
  host: string
  /** Tailscale (MagicDNS) name, tried when the address doesn't answer. */
  dns?: string
  port: number
  token: string
  /**
   * The computer's own notification numbers (see `alertIds` in alerts.ts): given once, kept while it stays saved,
   * so its notifications never depend on which computer is on screen. Missing on computers saved before 0.23.0
   * (`withSlots` gives them one; the first gets 0, which keeps the numbers earlier versions used).
   */
  slot?: number
  /**
   * The computer turned this phone away (wrong pairing code, or locked after too many): it is not tried again
   * by itself, not even after the app restarts, because each try counts towards its wrong-code limit. The owner
   * choosing the computer or pressing Try again tries anyway; the flag is cleared once that connects, or when the
   * computer is paired again.
   */
  denied?: string
}

/** Gives every computer without a slot the lowest free one, in list order. Returns the same array when nothing changed. */
export function withSlots(computers: Computer[]): Computer[] {
  if (computers.every((c) => Number.isInteger(c.slot) && c.slot! >= 0)) return computers
  const used = new Set(computers.filter((c) => Number.isInteger(c.slot) && c.slot! >= 0).map((c) => c.slot!))
  let next = 0
  return computers.map((c) => {
    if (Number.isInteger(c.slot) && c.slot! >= 0) return c
    while (used.has(next)) next++
    used.add(next)
    return { ...c, slot: next }
  })
}

/** The lowest slot no saved computer has. */
export function freeSlot(computers: Pick<Computer, 'slot'>[]): number {
  const used = new Set(computers.map((c) => c.slot))
  let s = 0
  while (used.has(s)) s++
  return s
}

export const DEFAULT_PORT = 7420

/**
 * Reads a pairing link from the computer's QR code:
 * rulzagent://pair?host=100.88.114.32&port=7420&token=…&name=my-pc&dns=my-pc.tail1234.ts.net
 */
export function parsePairingLink(link: string): Omit<Computer, 'id'> | null {
  const m = /^rulzagent:\/\/pair\/?\?(.*)$/i.exec(link.trim())
  if (!m) return null
  const q = new URLSearchParams(m[1])
  const host = q.get('host')?.trim() || q.get('dns')?.trim() || ''
  const token = q.get('token')?.trim() ?? ''
  const port = Number(q.get('port') ?? DEFAULT_PORT)
  const dns = q.get('dns')?.trim() || undefined
  if (!host || !token || !validPort(port) || !validHost(host) || (dns !== undefined && !validHost(dns))) return null
  return { name: q.get('name')?.trim() || dns?.split('.')[0] || host, host, dns: dns !== host ? dns : undefined, port, token }
}

/** A hostname (letters, digits, dots, hyphens), an IPv4 address or a bracket-free IPv6 address: nothing that could change where a socket address points (`1.2.3.4@evil`). */
export function validHost(host: string): boolean {
  if (/^[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)*$/i.test(host)) return true
  if (host.endsWith(':') && !host.endsWith('::')) return false
  if (host.startsWith(':') && !host.startsWith('::')) return false
  return host.includes(':') && /^[0-9a-f:.]+$/i.test(host) && /^[0-9a-f]{0,4}(:[0-9a-f]{0,4}){2,7}(:\d{1,3}(\.\d{1,3}){3})?$/i.test(host)
}

export function validPort(port: number): boolean {
  return Number.isInteger(port) && port > 0 && port < 65536
}

/** Cleans a typed address: no scheme, no path, no port (the port has its own field). */
export function cleanHost(input: string): string {
  const h = input
    .trim()
    .replace(/^[a-z]+:\/\//i, '')
    .replace(/\/.*$/, '')
  // "[v6]:port" -> the bare v6; a bare v6 has several colons and no port to strip.
  const bracketed = /^\[([^\]]*)\](?::\d+)?$/.exec(h)
  if (bracketed) return bracketed[1]
  return h.split(':').length === 2 ? h.replace(/:\d+$/, '') : h
}

/** The WebSocket address for a host (IPv6 addresses need brackets). */
export function socketUrl(host: string, port: number): string {
  const h = host.includes(':') && !host.startsWith('[') ? `[${host}]` : host
  return `ws://${h}:${port}/rulz`
}

/** A web address the computer printed (e.g. http://localhost:5173), as reachable from the phone. */
export function urlOnComputer(url: string, host: string): string {
  try {
    const u = new URL(url)
    if (['localhost', '127.0.0.1', '0.0.0.0', '[::1]', '::1', '[::]'].includes(u.hostname)) u.hostname = host.includes(':') && !host.startsWith('[') ? `[${host}]` : host
    return u.toString()
  } catch {
    return url
  }
}

/** The same computer paired again (a new QR code) replaces the old entry. */
export function sameComputer(a: Pick<Computer, 'host' | 'port'>, b: Pick<Computer, 'host' | 'port'>): boolean {
  return a.host.toLowerCase() === b.host.toLowerCase() && a.port === b.port
}
