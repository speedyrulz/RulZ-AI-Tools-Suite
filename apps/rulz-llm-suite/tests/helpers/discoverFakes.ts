// Fakes for the Discover tests: a tiny GGUF builder and a fake Hugging Face (API, resolve redirect, file storage host with
// Range support). No network.
import { createHash } from 'node:crypto'

export const sha256 = (b: Buffer): string => createHash('sha256').update(b).digest('hex')

// ---------- GGUF ----------

function str(s: string): Buffer {
  const b = Buffer.from(s, 'utf8')
  const len = Buffer.alloc(8)
  len.writeBigUInt64LE(BigInt(b.length))
  return Buffer.concat([len, b])
}
const u32 = (n: number): Buffer => {
  const b = Buffer.alloc(4)
  b.writeUInt32LE(n)
  return b
}
const u64 = (n: number): Buffer => {
  const b = Buffer.alloc(8)
  b.writeBigUInt64LE(BigInt(n))
  return b
}

export type Kv = Record<string, { t: 'u32'; v: number } | { t: 'str'; v: string } | { t: 'arr_str'; v: string[] }>

/** A GGUF with the given metadata, tensors (name + offset in the data section) and a zero-filled data section. */
export function buildGguf(kv: Kv, tensors: [string, number][] = [], dataBytes = 0): Buffer {
  const parts: Buffer[] = [u32(0x46554747), u32(3), u64(tensors.length), u64(Object.keys(kv).length)]
  for (const [k, val] of Object.entries(kv)) {
    parts.push(str(k))
    if (val.t === 'u32') parts.push(u32(4), u32(val.v))
    else if (val.t === 'str') parts.push(u32(8), str(val.v))
    else parts.push(u32(9), u32(8), u64(val.v.length), ...val.v.map(str))
  }
  const infos = tensors.map(([name, offset]) => Buffer.concat([str(name), u32(2), u64(4096), u64(4096), u32(12), u64(offset)]))
  const header = Buffer.concat([...parts, ...infos])
  if (!dataBytes) return header
  return Buffer.concat([header, Buffer.alloc((32 - (header.length % 32)) % 32), Buffer.alloc(dataBytes)])
}

export const LLAMA_KV: Kv = {
  'general.architecture': { t: 'str', v: 'llama' },
  'general.name': { t: 'str', v: 'Test Model' },
  'llama.context_length': { t: 'u32', v: 8192 },
  'llama.block_count': { t: 'u32', v: 4 },
  'llama.embedding_length': { t: 'u32', v: 1024 },
  'llama.attention.head_count': { t: 'u32', v: 8 },
  'llama.attention.head_count_kv': { t: 'u32', v: 8 }
}

// ---------- Fake Hub ----------

export interface Seen {
  url: string
  host: string
  method: string
  authorization: string | null
  range: string | null
}

export interface FakeHubOptions {
  repo?: string
  sha?: string
  /** Path in the repository to its bytes. */
  files: Record<string, Buffer>
  /** Lies about the sha256 of these paths (path to hash); default is the real one. */
  shaOverride?: Record<string, string>
  gated?: boolean
  /** Token that opens a gated repository. */
  token?: string
  /** The storage host ignores Range and sends 200 with the whole file. */
  noRange?: boolean
  /** The storage host closes the connection after this many bytes of a response, for the first `dropTimes` responses. */
  dropAfter?: number
  dropTimes?: number
  /** Called for every chunk sent from storage (before it is handed over); may return a promise to hold the transfer. */
  onChunk?: (info: { path: string; sent: number }) => Promise<void> | void
  chunkSize?: number
}

export const CDN_HOST = 'cdn.hf-storage.example'

export function fakeHub(opts: FakeHubOptions): { fetch: typeof fetch; seen: Seen[]; storageRequests: () => Seen[]; dropped: () => number } {
  const repo = opts.repo ?? 'acme/model-GGUF'
  const sha = opts.sha ?? 'a'.repeat(40)
  const seen: Seen[] = []
  let drops = 0
  const chunk = opts.chunkSize ?? 16 * 1024
  const json = (body: unknown, status = 200, headers: Record<string, string> = {}): Response =>
    new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json', ...headers } })

  const body = (path: string, data: Buffer, shouldDrop: boolean): ReadableStream<Uint8Array> => {
    let at = 0
    return new ReadableStream<Uint8Array>({
      async pull(controller) {
        if (shouldDrop && opts.dropAfter !== undefined && at >= opts.dropAfter) {
          controller.error(new TypeError('terminated'))
          return
        }
        if (at >= data.length) {
          controller.close()
          return
        }
        let n = Math.min(chunk, data.length - at)
        if (shouldDrop && opts.dropAfter !== undefined) n = Math.min(n, opts.dropAfter - at)
        await opts.onChunk?.({ path, sent: at })
        controller.enqueue(new Uint8Array(data.subarray(at, at + n)))
        at += n
      }
    })
  }

  const handler = async (input: string | URL | Request, init?: RequestInit): Promise<Response> => {
    const url = new URL(typeof input === 'string' ? input : input instanceof URL ? input.href : input.url)
    const h = new Headers(init?.headers)
    seen.push({ url: url.href, host: url.hostname, method: init?.method ?? 'GET', authorization: h.get('authorization'), range: h.get('range') })
    if (init?.signal?.aborted) throw new DOMException('aborted', 'AbortError')
    const authed = !opts.gated || (!!opts.token && h.get('authorization') === `Bearer ${opts.token}`)

    if (url.hostname === 'huggingface.co') {
      if (url.pathname === '/api/models') return json([])
      if (url.pathname === `/api/models/${repo}`) return json({ id: repo, sha, gated: opts.gated ? 'manual' : false, private: false })
      if (url.pathname === `/api/models/${repo}/tree/${sha}`) {
        return json(
          Object.entries(opts.files).map(([path, data]) => ({
            type: 'file',
            oid: 'b'.repeat(40),
            size: 135,
            lfs: { oid: opts.shaOverride?.[path] ?? sha256(data), size: data.length, pointerSize: 135 },
            path
          }))
        )
      }
      const prefix = `/${repo}/resolve/${sha}/`
      if (url.pathname.startsWith(prefix)) {
        if (!authed) return new Response('no', { status: 401 })
        const path = decodeURIComponent(url.pathname.slice(prefix.length))
        if (!(path in opts.files)) return new Response('no', { status: 404 })
        return new Response(null, { status: 302, headers: { location: `https://${CDN_HOST}/store/${encodeURIComponent(path)}?sig=1` } })
      }
      return new Response('not found', { status: 404 })
    }
    if (url.hostname === CDN_HOST) {
      const path = decodeURIComponent(url.pathname.replace('/store/', ''))
      const data = opts.files[path]
      if (!data) return new Response('no', { status: 404 })
      const range = /^bytes=(\d+)-(\d+)?$/.exec(h.get('range') ?? '')
      const shouldDrop = opts.dropAfter !== undefined && drops < (opts.dropTimes ?? 1)
      if (shouldDrop) drops++
      if (!range || opts.noRange) return new Response(body(path, data, shouldDrop), { status: 200, headers: { 'content-length': String(data.length) } })
      const from = Number(range[1])
      const to = Math.min(data.length - 1, range[2] ? Number(range[2]) : data.length - 1)
      if (from >= data.length) return new Response('bad', { status: 416 })
      return new Response(body(path, data.subarray(from, to + 1), shouldDrop), {
        status: 206,
        headers: { 'content-range': `bytes ${from}-${to}/${data.length}`, 'content-length': String(to - from + 1) }
      })
    }
    return new Response('unknown host', { status: 500 })
  }
  return { fetch: handler as typeof fetch, seen, storageRequests: () => seen.filter((s) => s.host === CDN_HOST), dropped: () => drops }
}

/** Test data of a size, not all one byte. */
export function bytesOf(n: number, seed = 1): Buffer {
  const b = Buffer.alloc(n)
  let x = seed
  for (let i = 0; i < n; i++) {
    x = (x * 1103515245 + 12345) & 0x7fffffff
    b[i] = x >> 16
  }
  return b
}
