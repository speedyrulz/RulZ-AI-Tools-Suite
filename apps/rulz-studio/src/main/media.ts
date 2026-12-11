// Serving video files over studio-media: a <video> element asks for byte ranges (to play, to seek, to show the first
// frame without loading everything) and needs 206 answers with Content-Range. Pure parts first, so they are tested alone.
import { createReadStream } from 'node:fs'
import { stat } from 'node:fs/promises'
import { Readable } from 'node:stream'

export type ByteRange = { start: number; end: number } // inclusive, as in HTTP

/** One range of a `Range: bytes=...` header against a file of `size` bytes.
 *  - a ByteRange for a satisfiable single range;
 *  - 'unsatisfiable' for a range outside the file or a header that is not a byte range;
 *  - null when there is no header, or several ranges (the whole file is then sent, which every client accepts). */
export function parseRange(header: string | null | undefined, size: number): ByteRange | 'unsatisfiable' | null {
  if (!header) return null
  const m = /^\s*bytes\s*=\s*(.+)$/i.exec(header)
  if (!m) return 'unsatisfiable'
  if (m[1].includes(',')) return null
  const r = /^\s*(\d*)\s*-\s*(\d*)\s*$/.exec(m[1])
  if (!r || (r[1] === '' && r[2] === '')) return 'unsatisfiable'
  if (size <= 0) return 'unsatisfiable'
  if (r[1] === '') {
    // the last N bytes
    const n = Number(r[2])
    if (!(n > 0)) return 'unsatisfiable'
    return { start: Math.max(0, size - n), end: size - 1 }
  }
  const start = Number(r[1])
  const end = r[2] === '' ? size - 1 : Math.min(Number(r[2]), size - 1)
  if (!Number.isSafeInteger(start) || start >= size || end < start) return 'unsatisfiable'
  return { start, end }
}

const TYPES: Record<string, string> = { mp4: 'video/mp4', webm: 'video/webm' }

/** The Content-Type of a video file by its extension (video/mp4 for anything else). */
export function videoType(path: string): string {
  return TYPES[/\.([A-Za-z0-9]+)$/.exec(path)?.[1]?.toLowerCase() ?? ''] ?? 'video/mp4'
}

export const isVideoPath = (path: string): boolean => /\.(mp4|webm)$/i.test(path)

/** The answer for a video file: 200 with the whole file, 206 with the asked range, or 416. Streams from disk. */
export async function videoResponse(path: string, rangeHeader: string | null | undefined): Promise<Response> {
  const size = (await stat(path)).size
  const type = videoType(path)
  const range = parseRange(rangeHeader, size)
  if (range === 'unsatisfiable') {
    return new Response(null, { status: 416, headers: { 'Content-Range': `bytes */${size}`, 'Accept-Ranges': 'bytes' } })
  }
  const part = range ?? (size > 0 ? { start: 0, end: size - 1 } : null)
  const headers: Record<string, string> = { 'Content-Type': type, 'Accept-Ranges': 'bytes', 'Content-Length': String(part ? part.end - part.start + 1 : 0) }
  if (!part) return new Response(null, { status: 200, headers })
  if (range) headers['Content-Range'] = `bytes ${part.start}-${part.end}/${size}`
  const body = Readable.toWeb(createReadStream(path, { start: part.start, end: part.end })) as unknown as ReadableStream
  return new Response(body, { status: range ? 206 : 200, headers })
}
