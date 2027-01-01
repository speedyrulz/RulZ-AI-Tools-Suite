// Where a server is, by its address alone. Nothing is asked of the network: a name that only looks private counts as online.
import type { HelperPlace, HelperServer } from '@shared/helper'
import { UserError } from '../errors'

export interface Address {
  /** Up to and with /v1, without a slash at the end. */
  url: string
  origin: string
  place: HelperPlace
}

/** Whose servers on the internet answer for a model, also when it is asked for on this PC: Ollama and RulZ LLM Suite (`openrouter/`) pass
 *  the questions on. Either can be behind `other`. In another program such a name is only a name. null: none that its name tells of. A file of
 *  a model is always here. */
export function cloudOf(server: HelperServer, model: string): 'ollama' | 'openrouter' | null {
  const by = (program: HelperServer): boolean => server === program || server === 'other'
  if (by('ollama') && /[:-]cloud$/i.test(model)) return 'ollama'
  return by('llmsuite') && /^openrouter\//i.test(model.trim()) && !/\.(gguf|basalt)$/i.test(model) ? 'openrouter' : null
}

const MOST = 2000
const no = (message: string): never => {
  throw new UserError(message)
}

/** Reads what the person wrote. Throws a sentence when it cannot be used. */
export function readAddress(given: unknown): Address {
  const text = typeof given === 'string' ? given.trim() : ''
  if (!text || text.length > MOST) return no('This is not an address. One looks like http://127.0.0.1:11434/v1.')
  // Without http:// in front, as people write it. A server that is not near needs https.
  if (!text.includes('://')) {
    const near = read(`http://${text}`, true)
    return near ?? read(`https://${text}`)!
  }
  return read(text)!
}

/** nearOnly: null for a server that is not near, instead of a complaint about http. */
function read(text: string, nearOnly = false): Address | null {
  let u: URL
  try {
    u = new URL(text)
  } catch {
    return no('This is not an address. One looks like http://127.0.0.1:11434/v1.')
  }
  if (u.protocol !== 'http:' && u.protocol !== 'https:') return no('The address has to begin with http:// or https://.')
  if (u.username || u.password) return no('Leave name and password out of the address. A key has a field of its own.')
  if (u.search || u.hash) return no('Leave out what comes after ? or # in the address.')
  // "localhost." is the same PC as "localhost", and must not count as another server.
  if (u.hostname.endsWith('.')) u.hostname = u.hostname.replace(/\.+$/, '')
  // Who answers to such a name is up to the network this PC is in just now, and that can be somebody on the internet.
  if (u.hostname.endsWith('.local') && (nearOnly || u.protocol !== 'https:')) return no('A name that ends with .local can lead to another place in another network. Use the number of that PC instead, as in http://192.168.1.20:1234/v1.')
  const place = placeOf(u.hostname)
  if (place === null) return no('This address means every network of a PC, and nobody can be reached there. For this PC it is 127.0.0.1.')
  if (place === 'online' && u.protocol !== 'https:') return nearOnly ? null : no('A server outside your own network needs an address with https://, so that nobody on the way can read along.')
  // People copy the whole address of a call, or only the server.
  const path = u.pathname.replace(/\/+$/, '').replace(/\/(chat\/completions|completions|models)$/, '')
  return { url: `${u.origin}${path || '/v1'}`, origin: u.origin, place }
}

/** `host`: as URL writes it, so 2130706433, 0x7f.1 and 127.1 are 127.0.0.1 by now. null: no address of one machine. */
export function placeOf(host: string): HelperPlace | null {
  const name = host.toLowerCase()
  if (name.startsWith('[')) return placeOf6(name.slice(1, -1))
  const four = /^(\d+)\.(\d+)\.(\d+)\.(\d+)$/.exec(name)
  if (four) return placeOf4(four.slice(1).map(Number))
  if (name === 'localhost') return 'pc'
  return 'online'
}

function placeOf4([a = 0, b = 0]: number[]): HelperPlace | null {
  if (a === 0) return null
  if (a === 127) return 'pc'
  const own = a === 10 || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168) || (a === 169 && b === 254)
  return own ? 'network' : 'online'
}

function placeOf6(text: string): HelperPlace | null {
  const [left = '', right] = text.split('::')
  const groups = (part: string): number[] => (part ? part.split(':').map((g) => parseInt(g, 16)) : [])
  const [start, end] = [groups(left), groups(right ?? '')]
  const all = right === undefined ? start : [...start, ...Array<number>(Math.max(0, 8 - start.length - end.length)).fill(0), ...end]
  const zeros = (to: number): boolean => all.slice(0, to).every((g) => g === 0)
  // ::ffff:127.0.0.1 is the IPv4 address in it.
  if (zeros(5) && all[5] === 0xffff) return placeOf4([all[6]! >> 8, all[6]! & 255])
  if (zeros(7)) return all[7] === 0 ? null : all[7] === 1 ? 'pc' : 'online'
  const first = all[0] ?? 0
  return (first & 0xfe00) === 0xfc00 || (first & 0xffc0) === 0xfe80 ? 'network' : 'online'
}
