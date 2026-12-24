// The "Ignore areas" editor's rules that need no browser (MaskEditor.tsx): the painted bitmap, strokes, undo, the share
// painted over, and the 1-bit PNG the server takes. The server's mask (ignoremask.py) is white where the photo trains and
// black where it is ignored, exactly as large as the upright photo.
import { dsPath, nameUrlPart } from './datasetModel'

/** What GET /datasets/{id}/mask/{name} answers. */
export interface MaskAnswer {
  width: number
  height: number
  /** Which version of the photo this is about; a save names it, so paint never lands on a photo that replaced it. */
  photo: string
  stamp: string
  /** The mask as base64, or null when there is none or it cannot be used (then `problem` says why). */
  png: string | null
  ignored: number | null
  problem?: string
}

export const maskPath = (id: string, name: string): string => dsPath(id, `/mask/${nameUrlPart(name)}`)

/** Above this share the rest of a photo trains several times harder per cell (ignoremask.py HEAVY). */
export const HEAVY = 0.75
/** The longest side the page paints at. A canvas as large as a camera photo fails on a phone, and the loss reads the mask
 * in cells of 16 training pixels, so finer paint would change nothing. */
export const WORK_SIDE = 2048
export const UNDO_MAX = 50
export const SIZE_MIN = 1
export const SIZE_MAX = 30
export const SIZE_DEFAULT = 6

export function workSize(width: number, height: number): [number, number] {
  const f = Math.min(1, WORK_SIDE / Math.max(width, height, 1))
  return [Math.max(1, Math.round(width * f)), Math.max(1, Math.round(height * f))]
}

/** The brush's radius in bitmap pixels, `size` its width as a percentage of the longer side. */
export const brushRadius = (size: number, w: number, h: number): number => Math.max(0.5, (Math.max(w, h) * size) / 200)

export interface Point { x: number; y: number }
export interface Box { x0: number; y0: number; x1: number; y1: number }

/**
 * Paint (1) or erase (0) every pixel within `radius` of the line from a to b. Changes `bits` (1 = painted); answers how
 * many pixels became painted (negative: how many were cleared) and the box to draw again.
 */
export function stroke(bits: Uint8Array, w: number, h: number, a: Point, b: Point, radius: number, value: 0 | 1): { changed: number; box: Box | null } {
  const x0 = Math.max(0, Math.floor(Math.min(a.x, b.x) - radius))
  const y0 = Math.max(0, Math.floor(Math.min(a.y, b.y) - radius))
  const x1 = Math.min(w, Math.ceil(Math.max(a.x, b.x) + radius))
  const y1 = Math.min(h, Math.ceil(Math.max(a.y, b.y) + radius))
  if (x1 <= x0 || y1 <= y0) return { changed: 0, box: null }
  const dx = b.x - a.x
  const dy = b.y - a.y
  const len = dx * dx + dy * dy
  let changed = 0
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const i = y * w + x
      if (bits[i] === value) continue
      const px = x + 0.5 - a.x
      const py = y + 0.5 - a.y
      const t = len ? Math.max(0, Math.min(1, (px * dx + py * dy) / len)) : 0
      if ((px - t * dx) ** 2 + (py - t * dy) ** 2 > radius * radius) continue
      bits[i] = value
      changed += value ? 1 : -1
    }
  }
  return { changed, box: { x0, y0, x1, y1 } }
}

export function paintedCount(bits: Uint8Array): number {
  let n = 0
  for (let i = 0; i < bits.length; i++) n += bits[i]
  return n
}

export const sameBits = (a: Uint8Array, b: Uint8Array): boolean => a.length === b.length && a.every((v, i) => v === b[i])

/** A bitmap in an eighth of the room, for the undo list. */
export function pack(bits: Uint8Array): Uint8Array {
  const out = new Uint8Array(Math.ceil(bits.length / 8))
  for (let i = 0; i < bits.length; i++) if (bits[i]) out[i >> 3] |= 128 >> (i & 7)
  return out
}

export function unpack(packed: Uint8Array, length: number): Uint8Array {
  const out = new Uint8Array(length)
  for (let i = 0; i < length; i++) out[i] = packed[i >> 3] & (128 >> (i & 7)) ? 1 : 0
  return out
}

/** "12% ignored" (a card, the editor). Never rounded up to 100%: that means the photo is left out. */
export function ignoredText(share: number): string {
  if (share >= 1) return '100% ignored'
  if (share <= 0) return 'Nothing ignored'
  return share < 0.005 ? 'Under 1% ignored' : `${Math.min(99, Math.round(share * 100))}% ignored`
}

// ---------------------------------------------------------------- the PNG

const CRC = Uint32Array.from({ length: 256 }, (_, n) => {
  let c = n
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1
  return c >>> 0
})

function chunk(type: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(data.length + 12)
  const view = new DataView(out.buffer)
  view.setUint32(0, data.length)
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i)
  out.set(data, 8)
  let c = 0xffffffff
  for (let i = 4; i < 8 + data.length; i++) c = CRC[(c ^ out[i]) & 255] ^ (c >>> 8)
  view.setUint32(8 + data.length, (c ^ 0xffffffff) >>> 0)
  return out
}

function join(parts: Uint8Array[]): Uint8Array {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0))
  let at = 0
  for (const p of parts) { out.set(p, at); at += p.length }
  return out
}

/** zlib-compressed bytes, as a PNG's image data is. */
async function deflate(data: Uint8Array): Promise<Uint8Array> {
  if (typeof CompressionStream === 'undefined') throw new Error('This browser is too old to save painted areas. Update it, or use another one.')
  const cs = new CompressionStream('deflate')
  const writer = cs.writable.getWriter()
  void writer.write(data as Uint8Array<ArrayBuffer>)
  void writer.close()
  const reader = cs.readable.getReader()
  const parts: Uint8Array[] = []
  for (;;) {
    const r = await reader.read()
    if (r.done) return join(parts)
    parts.push(r.value)
  }
}

/** The painted bitmap (w x h) as a 1-bit PNG of the photo's size (width x height): white trains, black is ignored. */
export async function encodeMaskPng(bits: Uint8Array, w: number, h: number, width: number, height: number): Promise<Uint8Array> {
  const row = 1 + Math.ceil(width / 8) // a filter byte (0: none), then eight pixels a byte
  const raw = new Uint8Array(row * height)
  let made = -1
  for (let y = 0; y < height; y++) {
    const from = Math.floor((y * h) / height)
    if (from === made) { raw.copyWithin(y * row, (y - 1) * row, y * row); continue }
    made = from
    for (let x = 0; x < width; x++) if (!bits[from * w + Math.floor((x * w) / width)]) raw[y * row + 1 + (x >> 3)] |= 128 >> (x & 7)
  }
  const head = new Uint8Array(13)
  const view = new DataView(head.buffer)
  view.setUint32(0, width)
  view.setUint32(4, height)
  head[8] = 1 // bit depth; colour type 0 (grey) and the rest stay 0
  return join([Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10), chunk('IHDR', head), chunk('IDAT', await deflate(raw)), chunk('IEND', new Uint8Array(0))])
}
