import { PHONE_DEFAULT_PORT, PHONE_LINK_SCHEME, PHONE_PATH } from '@shared/phone'

/** A computer running RulZ LLM Suite that this phone has paired with. */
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
}

export const DEFAULT_PORT = PHONE_DEFAULT_PORT

/**
 * Reads a pairing link from the computer's QR code:
 * rulzwriter://pair?host=100.88.114.32&port=7421&token=…&name=my-pc
 */
export function parsePairingLink(link: string): Omit<Computer, 'id'> | null {
  const m = new RegExp(`^${PHONE_LINK_SCHEME}:\\/\\/pair\\/?\\?(.*)$`, 'i').exec(link.trim())
  if (!m) return null
  const q = new URLSearchParams(m[1])
  const host = q.get('host')?.trim() || q.get('dns')?.trim() || ''
  const token = q.get('token')?.trim() ?? ''
  const port = Number(q.get('port') ?? DEFAULT_PORT)
  if (!host || !token || !validPort(port)) return null
  const dns = q.get('dns')?.trim() || undefined
  if (!validHost(host) || (dns && !validHost(dns))) return null
  // A second address (dns) is not taken over from a link: the question before pairing names one address, and the phone
  // would also connect to the other. LLM Suite's own links never have one.
  return { name: q.get('name')?.trim() || dns?.split('.')[0] || host, host, port, token }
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
  // [v6]:port → v6. A bare IPv6 address has several colons and no port, so its last group stays.
  const bracketed = /^\[([^\]]*)\](?::\d+)?$/.exec(h)
  if (bracketed) return bracketed[1]
  return h.split(':').length === 2 ? h.replace(/:\d+$/, '') : h
}

/** A host name or IP address: letters, digits, dots, dashes and underscores, or an IPv6 address. */
const HOST_PATTERN = /^(?:[A-Za-z0-9._-]+|[0-9A-Fa-f:.]+)$/
export const validHost = (h: string): boolean => {
  if (!HOST_PATTERN.test(h)) return false
  try {
    // What the connection would refuse (100.88.114.322, two dots in a row) is no address either.
    new URL(socketUrl(h, DEFAULT_PORT))
  } catch {
    return false
  }
  if (/\.\./.test(h)) return false
  if (!h.includes(':')) return true
  // IPv6: two to eight groups, at most one "::", no ":::".
  const groups = h.split(':').length
  return groups >= 3 && groups <= 9 && !h.includes(':::') && h.split('::').length <= 2
}

/** The WebSocket address for a host (IPv6 addresses need brackets). */
export function socketUrl(host: string, port: number): string {
  const h = host.includes(':') && !host.startsWith('[') ? `[${host}]` : host
  return `ws://${h}:${port}${PHONE_PATH}`
}

/**
 * The saved entry of a computer that is paired again (a new QR code): it is replaced and keeps its id, which the texts
 * waiting on this phone are kept under. The pairing code is the computer's own and stays when its address or port
 * changes, so it is looked at first; the address is what is left when the computer has made a new code.
 */
export function knownAs(computers: readonly Computer[], paired: Omit<Computer, 'id'>): Computer | undefined {
  const byCode = computers.filter((c) => c.token === paired.token)
  return byCode.find((c) => sameComputer(c, paired)) ?? byCode[0] ?? computers.find((c) => sameComputer(c, paired))
}

/** The same address. */
export function sameComputer(a: Pick<Computer, 'host' | 'port'>, b: Pick<Computer, 'host' | 'port'>): boolean {
  return a.host.toLowerCase() === b.host.toLowerCase() && a.port === b.port
}
