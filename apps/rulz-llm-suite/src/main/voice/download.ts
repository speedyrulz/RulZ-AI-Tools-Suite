// Voice (0.81.0): downloads a file to `<dest>.part`, checking its size and sha256 when known, then renames it into place.
import { createHash } from 'node:crypto'
import { createWriteStream, promises as fs } from 'node:fs'
import { Readable, Transform, type TransformCallback } from 'node:stream'
import { pipeline } from 'node:stream/promises'

export interface DownloadOptions {
  url: string
  dest: string
  /** Expected sha256, lower-case hex (checked when given). */
  sha256?: string | null
  size?: number | null
  onProgress?: (done: number, total: number | null) => void
  signal?: AbortSignal
  fetch?: typeof fetch
}

export async function downloadFile(o: DownloadOptions): Promise<void> {
  const f = o.fetch ?? fetch
  const res = await f(o.url, { signal: o.signal, headers: { 'User-Agent': 'RulZ-LLM-Suite' } })
  if (!res.ok || !res.body) throw new Error(`Download failed: ${res.status} ${res.statusText}`.trim())
  const total = Number(res.headers.get('content-length')) || o.size || null
  const part = `${o.dest}.part`
  const hash = createHash('sha256')
  let done = 0
  let last = 0
  const counter = new TransformCounter((chunk) => {
    hash.update(chunk)
    done += chunk.length
    if (Date.now() - last > 250) {
      last = Date.now()
      o.onProgress?.(done, total)
    }
  })
  try {
    await pipeline(Readable.fromWeb(res.body as import('node:stream/web').ReadableStream), counter, createWriteStream(part), { signal: o.signal })
    if (o.size && done !== o.size) throw new Error(`The download is ${done} bytes, not the expected ${o.size}.`)
    const got = hash.digest('hex')
    if (o.sha256 && got !== o.sha256.toLowerCase()) throw new Error('The download does not match its checksum; it was deleted.')
    await fs.rename(part, o.dest)
    o.onProgress?.(done, total)
  } catch (e) {
    await fs.rm(part, { force: true }).catch(() => undefined)
    throw e
  }
}

class TransformCounter extends Transform {
  constructor(private readonly see: (chunk: Buffer) => void) {
    super()
  }
  override _transform(chunk: Buffer, _enc: BufferEncoding, cb: TransformCallback): void {
    this.see(chunk)
    cb(null, chunk)
  }
}

/** A Hugging Face file's URL and its sha256 (from the x-linked-etag header of the redirect, for LFS files). */
export async function hfFileInfo(repo: string, file: string, f: typeof fetch = fetch, signal?: AbortSignal): Promise<{ url: string; sha256: string | null; size: number | null }> {
  const url = `https://huggingface.co/${repo}/resolve/main/${file.split('/').map(encodeURIComponent).join('/')}`
  const res = await f(url, { method: 'HEAD', redirect: 'manual', signal, headers: { 'User-Agent': 'RulZ-LLM-Suite' } })
  const etag = (res.headers.get('x-linked-etag') ?? '').replace(/"/g, '')
  const size = Number(res.headers.get('x-linked-size')) || null
  return { url, sha256: /^[0-9a-f]{64}$/i.test(etag) ? etag.toLowerCase() : null, size }
}

export interface ReleaseAsset {
  name: string
  url: string
  size: number
  sha256: string | null
}

/** The whisper.cpp release asset for Windows: the CUDA build or the CPU one. */
export function pickWhisperAsset(assets: { name: string; browser_download_url: string; size: number; digest?: string | null }[], gpu: boolean): ReleaseAsset | null {
  const cpu = (n: string): boolean => /^whisper-bin-x64\.zip$/i.test(n)
  const cuda = (n: string): boolean => /^whisper-cublas-[\d.]+-bin-x64\.zip$/i.test(n)
  const list = assets.filter((a) => (gpu ? cuda(a.name) : cpu(a.name)))
  // The newest CUDA version first ("12.4.0" after "11.8.0").
  list.sort((a, b) => b.name.localeCompare(a.name, 'en', { numeric: true }))
  const a = list[0]
  if (!a) return null
  const digest = (a.digest ?? '').replace(/^sha256:/i, '')
  return { name: a.name, url: a.browser_download_url, size: a.size, sha256: /^[0-9a-f]{64}$/i.test(digest) ? digest.toLowerCase() : null }
}
