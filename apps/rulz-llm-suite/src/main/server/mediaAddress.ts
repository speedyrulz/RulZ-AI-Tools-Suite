// Pictures, sounds and videos a request names by web address. llama-server downloads them itself, from this PC, so for a
// request from a web page or another computer the addresses are checked first: with the same rule as fetch_url, which
// opens only public ones.
import { lookup } from 'node:dns/promises'
import { BlockList, isIP } from 'node:net'
import os from 'node:os'
import { isPrivateAddress } from '../web/tools'

/** The fields of a message part that hold media, in the chat, Responses and Messages formats. */
const MEDIA_FIELDS = ['image_url', 'input_image', 'video_url', 'input_video', 'audio_url', 'input_audio', 'file', 'file_url']

const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v)

/** The web addresses of media in a request, wherever a part can stand: also in a tool's result. */
function mediaUrls(v: unknown): string[] {
  if (Array.isArray(v)) return v.flatMap(mediaUrls)
  if (!isObject(v)) return []
  const named = MEDIA_FIELDS.flatMap((key) => (isObject(v[key]) ? Object.values(v[key]) : [v[key]]))
  // A Messages part has its address in `source`; a source that is plain text only says where a search result is from.
  if (isObject(v.source)) named.push(v.source.url)
  return [...named.filter((s): s is string => typeof s === 'string' && /^\s*https?:/i.test(s)), ...[v.content, v.output, v.source].flatMap(mediaUrls)]
}

/**
 * This PC's own addresses, and the IPv6 network it is in: over IPv6 every device at home has an address that looks public,
 * and a request sent from here reaches it behind the router's firewall.
 */
function ownNetwork(): BlockList {
  const own = new BlockList()
  for (const a of Object.values(os.networkInterfaces()).flatMap((list) => list ?? [])) {
    // Refused already. In this list ::1 would also stand for every IPv4 address (Node compares those as ::ffff:a.b.c.d).
    if (isPrivateAddress(a.address)) continue
    if (a.family === 'IPv6') own.addSubnet(a.address, 64, 'ipv6')
    else own.addAddress(a.address)
  }
  return own
}

/** Whether an address is surely public. One that other programs could read as another host, or that has no address, is not. */
async function isPublic(url: string, own: BlockList): Promise<boolean> {
  let u: URL
  try {
    u = new URL(url)
  } catch {
    return false
  }
  // "http://public.example#@127.0.0.1/" is public.example here and 127.0.0.1 for a simpler reader.
  const authority = /^https?:\/\/([^/]*)/i.exec(url)?.[1]
  if (!authority || /[@#?\\\s]/.test(authority)) return false
  const host = u.hostname.replace(/^\[|\]$/g, '')
  const outside = (address: string): boolean => !isPrivateAddress(address) && !own.check(address, isIP(address) === 6 ? 'ipv6' : 'ipv4')
  if (isIP(host)) return outside(host)
  const found = await lookup(host, { all: true }).catch(() => [])
  return found.length > 0 && found.every((a) => outside(a.address))
}

/** The sentence for a request that names a picture on this PC or the local network, or null when every address is public. */
export async function localMediaRefusal(body: Record<string, unknown>): Promise<string | null> {
  const urls = new Set(Object.values(body).flatMap(mediaUrls))
  if (!urls.size) return null
  const own = ownNetwork()
  for (const url of urls) {
    if (!(await isPublic(url, own))) {
      return 'A web page or another computer can only name pictures and other media at public web addresses, and this address is on this computer or the local network, or was not found. Send the picture itself in the request, as a data: URL or as base64 data.'
    }
  }
  return null
}
