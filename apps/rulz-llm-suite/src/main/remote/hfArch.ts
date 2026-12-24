// Reads a Hugging Face GGUF's architecture from the first bytes of the file (docs/vast-design.md, section 6), so a remote
// model can be offered the LoRA adapters of its architecture. Ranged GET requests from this PC; the file is never downloaded.
import type { RemoteModelArch } from '@shared/remote'
import { readGgufArchitecture } from '../models/gguf'
import { hfBearer } from './secrets'

const MiB = 1024 * 1024
/** Cumulative end of each read: the start of a file, then more while the architecture has not come. */
export const ARCH_READ_STEPS = [1 * MiB, 4 * MiB, 16 * MiB, 32 * MiB]
const MAX_HOPS = 4
const TIMEOUT_MS = 30_000

const parseUrl = (u: string, base: string): URL | null => (URL.canParse(u, base) ? new URL(u, base) : null)
const isHfHost = (u: URL): boolean => u.protocol === 'https:' && u.hostname === 'huggingface.co' && u.port === ''

type FetchFn = typeof fetch

/** One GET, following redirects by hand: the token goes to huggingface.co only, never to the storage host it redirects to. */
async function get(fetchFn: FetchFn, url: string, range: string, token: string | null, signal: AbortSignal): Promise<Response> {
  let at = url
  for (let hop = 0; ; hop++) {
    const headers: Record<string, string> = { 'User-Agent': 'rulz-llm-suite', Range: range }
    const here = parseUrl(at, at)
    if (token && here && isHfHost(here)) headers.Authorization = hfBearer(token)
    const res = await fetchFn(at, { method: 'GET', redirect: 'manual', headers, signal })
    const loc = res.status >= 300 && res.status < 400 ? res.headers.get('location') : null
    if (!loc) return res
    const next = parseUrl(loc, at)
    await res.body?.cancel().catch(() => undefined)
    if (!next || next.protocol !== 'https:' || hop >= MAX_HOPS) throw new Error('Hugging Face sent an address that cannot be followed.')
    at = next.href
  }
}

/** Reads from a response body until `limit` bytes are held in total (`have` already are), then stops the transfer. */
async function readBody(reader: ReadableStreamDefaultReader<Uint8Array>, have: Buffer, limit: number): Promise<Buffer> {
  const parts: Buffer[] = [have]
  let total = have.length
  while (total < limit) {
    const { done, value } = await reader.read()
    if (done) break
    parts.push(Buffer.from(value))
    total += value.length
  }
  const all = Buffer.concat(parts)
  return all.length > limit ? all.subarray(0, limit) : all
}

export interface ReadArchOptions {
  fetch?: FetchFn
  /** Hugging Face token; tried only after an answer without it was 401, 403 or 404. */
  token?: string | null
  steps?: number[]
}

/**
 * The architecture (and name, when near the start) of the GGUF at a Hugging Face address. Throws a sentence when it cannot
 * be read: refused, not found, not a GGUF, or no architecture within the last step (32 MiB).
 */
export async function readHfArchitecture(url: string, opts: ReadArchOptions = {}): Promise<RemoteModelArch> {
  const fetchFn: FetchFn = opts.fetch ?? ((...a) => fetch(...a))
  const steps = opts.steps ?? ARCH_READ_STEPS
  const signal = AbortSignal.timeout(TIMEOUT_MS)
  let token: string | null = null
  let bytes: Buffer = Buffer.alloc(0)
  // A server that ignores Range answers 200 with the whole file: its body is read on from one open response instead.
  let whole: ReadableStreamDefaultReader<Uint8Array> | null = null
  try {
    for (const limit of steps) {
      if (whole) {
        bytes = await readBody(whole, bytes, limit)
      } else {
        const range = `bytes=${bytes.length}-${limit - 1}`
        let res = await get(fetchFn, url, range, token, signal)
        if (opts.token && !token && (res.status === 401 || res.status === 403 || res.status === 404)) {
          await res.body?.cancel().catch(() => undefined)
          token = opts.token
          res = await get(fetchFn, url, range, token, signal)
        }
        if (res.status !== 200 && res.status !== 206) await res.body?.cancel().catch(() => undefined)
        if (res.status === 401 || res.status === 403) throw new Error('Hugging Face refused access to this file; a gated or private repository needs a token with access.')
        if (res.status === 404) throw new Error('Hugging Face has no such file.')
        if (res.status === 416) throw new Error('The file ended before its architecture was found.')
        if (res.status === 206) {
          // The part must start where the bytes held end; a server that sends another part would corrupt the header.
          const start = /^bytes\s+(\d+)-/i.exec(res.headers.get('content-range') ?? '')
          if (start && Number(start[1]) !== bytes.length) {
            await res.body?.cancel().catch(() => undefined)
            throw new Error('Hugging Face sent a different part of the file than asked for.')
          }
          const reader = res.body?.getReader()
          if (!reader) throw new Error('Hugging Face sent no data.')
          try {
            bytes = await readBody(reader, bytes, limit)
          } finally {
            await reader.cancel().catch(() => undefined)
          }
        } else if (res.status === 200) {
          if (bytes.length > 0) {
            await res.body?.cancel().catch(() => undefined)
            throw new Error('Hugging Face did not honour a range request.')
          }
          whole = res.body?.getReader() ?? null
          if (!whole) throw new Error('Hugging Face sent no data.')
          bytes = await readBody(whole, bytes, limit)
        } else {
          await res.body?.cancel().catch(() => undefined)
          throw new Error(`Hugging Face answered HTTP ${res.status}.`)
        }
      }
      const found = readGgufArchitecture(bytes)
      if (found) return found
      // Fewer bytes than asked for = the file or the body ended; more will not come.
      if (bytes.length < limit) break
    }
  } finally {
    await whole?.cancel().catch(() => undefined)
  }
  throw new Error(`The architecture was not found in the first ${Math.round(bytes.length / MiB)} MB of the file.`)
}
