// Pictures, sounds and videos a request names by web address. llama-server downloads them itself, from this PC, so for a
// request from a web page or another computer the addresses are checked first: with the same rule as fetch_url, which
// opens only public ones.
import { lookup } from 'node:dns/promises'
import { isIP } from 'node:net'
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

/** Whether an address is surely public. One that other programs could read as another host, or that has no address, is not. */
async function isPublic(url: string): Promise<boolean> {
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
  if (isIP(host)) return !isPrivateAddress(host)
  const found = await lookup(host, { all: true }).catch(() => [])
  return found.length > 0 && found.every((a) => !isPrivateAddress(a.address))
}

/** The sentence for a request that names a picture on this PC or the local network, or null when every address is public. */
export async function localMediaRefusal(body: Record<string, unknown>): Promise<string | null> {
  for (const url of new Set(Object.values(body).flatMap(mediaUrls))) {
    if (!(await isPublic(url))) {
      return 'A web page or another computer can only name pictures and other media at public web addresses, and this address is on this computer or the local network, or was not found. Send the picture itself in the request, as a data: URL or as base64 data.'
    }
  }
  return null
}
