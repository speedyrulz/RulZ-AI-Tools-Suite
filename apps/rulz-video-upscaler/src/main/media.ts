// The upscaler-media: addresses. The window shows files only through them: main registers a file and gets an address with
// a random id, so no page can ask for a file by its path. A <video> asks for byte ranges to play and to seek.
import { randomBytes } from 'node:crypto'
import { createReadStream } from 'node:fs'
import { stat } from 'node:fs/promises'
import { extname } from 'node:path'
import { Readable } from 'node:stream'

export const MEDIA_SCHEME = 'upscaler-media'

const TYPES: Record<string, string> = {
  '.mp4': 'video/mp4',
  '.m4v': 'video/mp4',
  '.mov': 'video/quicktime',
  '.webm': 'video/webm',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.bmp': 'image/bmp',
  '.gif': 'image/gif'
}

export const mediaType = (path: string): string | null => TYPES[extname(path).toLowerCase()] ?? null

interface Entry {
  path: string
  group: string
  /** The file never changes under this address, so the window may keep it. */
  fixed: boolean
}

export class MediaFiles {
  private readonly byId = new Map<string, Entry>()
  private readonly ids = new Map<string, string>()

  /** The address of a file, or null for a type the window cannot show. The same file in the same group keeps its address. */
  add(path: string, group: string, fixed = false): string | null {
    if (!mediaType(path)) return null
    const key = `${group}\0${path}`
    let id = this.ids.get(key)
    if (!id) {
      id = randomBytes(16).toString('hex')
      this.ids.set(key, id)
      this.byId.set(id, { path, group, fixed })
    }
    return `${MEDIA_SCHEME}://file/${id}`
  }

  /** Ends the addresses of a group. */
  drop(group: string): void {
    for (const [id, entry] of this.byId) {
      if (entry.group !== group) continue
      this.byId.delete(id)
      this.ids.delete(`${group}\0${entry.path}`)
    }
  }

  find(url: string): Entry | null {
    let u: URL
    try {
      u = new URL(url)
    } catch {
      return null
    }
    if (u.protocol !== `${MEDIA_SCHEME}:` || u.hostname !== 'file' || u.username || u.password || u.port || u.search) return null
    return this.byId.get(u.pathname.slice(1)) ?? null
  }

  /** The body of protocol.handle. */
  async answer(request: Pick<Request, 'url' | 'method' | 'headers'>): Promise<Response> {
    const entry = this.find(request.url)
    if (!entry || (request.method !== 'GET' && request.method !== 'HEAD')) return new Response('Not found', { status: 404 })
    try {
      return await fileResponse(entry, request.headers.get('Range'), request.method === 'HEAD')
    } catch {
      return new Response('Not found', { status: 404 })
    }
  }
}

/** Both ends count, as in HTTP. */
export interface ByteRange {
  start: number
  end: number
}

/** null: no range, or several of them, and the whole file is sent. */
export function parseRange(header: string | null | undefined, size: number): ByteRange | 'unsatisfiable' | null {
  if (!header) return null
  const wanted = /^\s*bytes\s*=\s*(.+)$/i.exec(header)?.[1]
  if (!wanted) return 'unsatisfiable'
  if (wanted.includes(',')) return null
  const [, from, to] = /^\s*(\d*)\s*-\s*(\d*)\s*$/.exec(wanted) ?? []
  if ((!from && !to) || size <= 0) return 'unsatisfiable'
  if (!from) {
    const last = Number(to)
    return last > 0 ? { start: Math.max(0, size - last), end: size - 1 } : 'unsatisfiable'
  }
  const start = Number(from)
  const end = to ? Math.min(Number(to), size - 1) : size - 1
  return Number.isSafeInteger(start) && start < size && end >= start ? { start, end } : 'unsatisfiable'
}

async function fileResponse(entry: Entry, rangeHeader: string | null, headOnly: boolean): Promise<Response> {
  const found = await stat(entry.path)
  if (!found.isFile()) throw new Error('not a file')
  const size = found.size
  const headers: Record<string, string> = {
    'Content-Type': mediaType(entry.path) ?? 'application/octet-stream',
    'Accept-Ranges': 'bytes',
    'Cache-Control': entry.fixed ? 'max-age=86400' : 'no-store',
    'X-Content-Type-Options': 'nosniff'
  }
  const range = parseRange(rangeHeader, size)
  if (range === 'unsatisfiable') return new Response(null, { status: 416, headers: { ...headers, 'Content-Range': `bytes */${size}` } })
  const part = range ?? { start: 0, end: size - 1 }
  headers['Content-Length'] = String(part.end - part.start + 1)
  if (range) headers['Content-Range'] = `bytes ${part.start}-${part.end}/${size}`
  const status = range ? 206 : 200
  if (headOnly || size === 0) return new Response(null, { status, headers })
  const body = Readable.toWeb(createReadStream(entry.path, part)) as unknown as ReadableStream
  return new Response(body, { status, headers })
}
