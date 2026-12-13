import { describe, expect, it } from 'vitest'
import { MASK_UNDO_LIMIT, MASK_UNDO_MAX_BYTES, MaskBuffer } from '@renderer/components/edit/maskBuffer'
import { drawOverlay, dabRect, type OverlayCache } from '@renderer/components/edit/MaskPainter'
import { encodeMaskPng, maskToPng } from '@renderer/components/edit/maskExport'

/** A small seeded random generator, so a failure repeats. */
function rng(seed: number): () => number {
  let s = seed >>> 0
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0
    return s / 4294967296
  }
}

function disc(m: MaskBuffer, cx: number, cy: number, r: number, erase: boolean): void {
  m.beginStroke()
  m.stamp(cx, cy, r, erase)
  m.endStroke()
}

describe('A1 mask undo memory', () => {
  it('undo and redo-less history give the same masks as a full copy of every step (strokes, invert, clear)', () => {
    const rand = rng(7)
    // small cap and small mask, so both the index form and the byte-copy form are used
    const m = new MaskBuffer(64, 48)
    const history: Uint8Array[] = []
    for (let step = 0; step < 90; step++) {
      history.push(m.data.slice())
      const pick = rand()
      if (pick < 0.7) {
        m.beginStroke()
        const big = rand() < 0.4
        m.line(rand() * 64, rand() * 48, rand() * 64, rand() * 48, big ? 14 + rand() * 10 : 1 + rand() * 4, rand() < 0.4)
        m.endStroke()
      } else if (pick < 0.85) m.invert()
      else m.clear()
      if (m.data.every((v, i) => v === history[history.length - 1][i])) history.pop() // nothing changed: no undo step
    }
    const kept = Math.min(history.length, MASK_UNDO_LIMIT)
    for (let k = 1; k <= kept; k++) {
      expect(m.undo()).toBe(true)
      expect(Array.from(m.data)).toEqual(Array.from(history[history.length - k]))
    }
    expect(m.undo()).toBe(false)
    expect(m.undoBytes).toBe(0)
  })

  it('a step is stored as the smaller of 4 bytes a changed pixel and a byte copy of the mask', () => {
    const m = new MaskBuffer(100, 100) // 10 000 bytes
    disc(m, 50, 50, 10, false) // ~317 pixels: indexes (about 1.3 kB)
    expect(m.undoBytes).toBeGreaterThan(0)
    expect(m.undoBytes).toBeLessThan(2000)
    m.clear() // 317 painted pixels again
    expect(m.undoBytes).toBeLessThan(4000)
    m.invert() // no data
    const before = m.undoBytes
    disc(m, 50, 50, 45, true) // ~6000 pixels erased: a byte copy (10 000) beats the indexes (24 000)
    expect(m.undoBytes - before).toBe(10000)
  })

  it('caps the history by bytes, dropping the oldest steps first and keeping the newest', () => {
    const cap = 3 * 512 * 512 // three byte copies of a 512 x 512 mask
    const m = new MaskBuffer(512, 512, cap)
    const states: Uint8Array[] = []
    for (let i = 0; i < 10; i++) {
      states.push(m.data.slice())
      disc(m, 256, 256, 200, i % 2 === 1) // paint, erase, paint ...: ~125 000 pixels, a byte copy each
      expect(m.undoBytes).toBeLessThanOrEqual(cap)
    }
    let steps = 0
    while (m.undo()) {
      steps++
      expect(Array.from(m.data)).toEqual(Array.from(states[states.length - steps]))
    }
    expect(steps).toBe(3)
  })

  it('the default cap is 256 MiB and a single step never exceeds a byte copy of the largest mask', () => {
    expect(MASK_UNDO_MAX_BYTES).toBe(256 * 1024 * 1024)
    expect(8192 * 8192).toBeLessThan(MASK_UNDO_MAX_BYTES / 3)
  })

  it('MEASURE: bytes held after 50 large strokes on a 2048 x 2048 mask', () => {
    const m = new MaskBuffer(2048, 2048)
    let before = 0 // the old store: a number[] of the changed indexes, 8 bytes an element
    for (let i = 0; i < 50; i++) {
      const prev = m.data.slice()
      disc(m, 1024, 1024, i % 2 === 0 ? 500 : 520, i % 2 === 1)
      let changed = 0
      for (let p = 0; p < prev.length; p++) if (prev[p] !== m.data[p]) changed++
      before += changed * 8
    }
    const after = m.undoBytes
    // eslint-disable-next-line no-console
    console.log(`undo memory, 50 strokes on 2048x2048: before ${(before / 1048576).toFixed(1)} MiB, after ${(after / 1048576).toFixed(1)} MiB`)
    expect(after).toBeLessThan(before / 1.9)
    expect(after).toBeLessThanOrEqual(MASK_UNDO_MAX_BYTES)
  })

  it('MEASURE: Clear on a large painted mask', () => {
    const m = new MaskBuffer(2048, 2048)
    m.data.fill(255)
    m.clear()
    // before: 4 194 304 numbers x 8 bytes = 32 MiB; now a 4 MiB byte copy
    expect(m.undoBytes).toBe(2048 * 2048)
    expect(m.undo()).toBe(true)
    expect(m.data.every((v) => v === 255)).toBe(true)
  })
})

/** CRC-32 of the chunk type and data, written out here apart from the encoder's own table. */
function crc32(b: Uint8Array): number {
  let c = 0xffffffff
  for (let i = 0; i < b.length; i++) {
    c ^= b[i]
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1
  }
  return (c ^ 0xffffffff) >>> 0
}

/** Inflates a zlib stream with the platform's DecompressionStream; throws on a bad stream or checksum. */
async function inflate(parts: Uint8Array[]): Promise<Uint8Array> {
  const size = parts.reduce((n, p) => n + p.length, 0)
  const joined = new Uint8Array(size)
  let at = 0
  for (const p of parts) {
    joined.set(p, at)
    at += p.length
  }
  const stream = new Blob([joined]).stream().pipeThrough(new DecompressionStream('deflate'))
  return new Uint8Array(await new Response(stream).arrayBuffer())
}

interface Png {
  width: number
  height: number
  colorType: number
  bitDepth: number
  chunkTypes: string[]
  pixels: Uint8Array
}

/** Parses a PNG, checking the signature, every chunk's CRC, the zlib stream and the filter bytes. */
async function parsePng(bytes: Uint8Array): Promise<Png> {
  expect(Array.from(bytes.subarray(0, 8))).toEqual([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  let at = 8
  const types: string[] = []
  const idat: Uint8Array[] = []
  let width = 0
  let height = 0
  let colorType = -1
  let bitDepth = -1
  while (at < bytes.length) {
    const len = view.getUint32(at)
    const type = String.fromCharCode(...bytes.subarray(at + 4, at + 8))
    const body = bytes.subarray(at + 8, at + 8 + len)
    expect(view.getUint32(at + 8 + len)).toBe(crc32(bytes.subarray(at + 4, at + 8 + len)))
    types.push(type)
    if (type === 'IHDR') {
      width = view.getUint32(at + 8)
      height = view.getUint32(at + 12)
      bitDepth = body[8]
      colorType = body[9]
      expect([body[10], body[11], body[12]]).toEqual([0, 0, 0]) // deflate, adaptive filtering, no interlace
    }
    if (type === 'IDAT') idat.push(body)
    at += 12 + len
  }
  expect(at).toBe(bytes.length)
  const raw = await inflate(idat)
  expect(raw.length).toBe(height * (width + 1))
  const pixels = new Uint8Array(width * height)
  for (let y = 0; y < height; y++) {
    expect(raw[y * (width + 1)]).toBe(0) // filter None
    pixels.set(raw.subarray(y * (width + 1) + 1, (y + 1) * (width + 1)), y * width)
  }
  return { width, height, colorType, bitDepth, chunkTypes: types, pixels }
}

describe('A2 the mask PNG', () => {
  it('is an 8-bit grayscale PNG with valid chunks, and every pixel is the mask (128 and up white, the rest black)', async () => {
    const m = new MaskBuffer(37, 23)
    m.beginStroke()
    m.line(3, 4, 30, 18, 4, false)
    m.endStroke()
    const png = await parsePng(await maskToPng(m))
    expect(png).toMatchObject({ width: 37, height: 23, colorType: 0, bitDepth: 8 })
    expect(png.chunkTypes[0]).toBe('IHDR')
    expect(png.chunkTypes[png.chunkTypes.length - 1]).toBe('IEND')
    expect(png.chunkTypes.filter((t) => t === 'IDAT').length).toBeGreaterThanOrEqual(1)
    expect(Array.from(png.pixels)).toEqual(Array.from(m.data))
  })

  it('turns any byte of 128 and up white and the rest black, rows of several batches included', async () => {
    const w = 300
    const h = 5000 // more than one 1 MiB batch of rows
    const data = new Uint8Array(w * h)
    const rand = rng(3)
    for (let i = 0; i < data.length; i++) data[i] = Math.floor(rand() * 256)
    const png = await parsePng(await encodeMaskPng(data, w, h))
    for (let i = 0; i < data.length; i++) if (png.pixels[i] !== (data[i] >= 128 ? 255 : 0)) throw new Error(`pixel ${i} differs`)
  })

  it('is small for a mask (a few kB for 2048 x 2048) and has the right size at the extremes', async () => {
    const m = new MaskBuffer(2048, 2048)
    disc(m, 1000, 1000, 300, false)
    const bytes = await maskToPng(m)
    expect(bytes.length).toBeLessThan(200_000)
    const one = await parsePng(await encodeMaskPng(new Uint8Array([255]), 1, 1))
    expect(Array.from(one.pixels)).toEqual([255])
    await expect(encodeMaskPng(new Uint8Array(5), 2, 2)).rejects.toThrow()
  })
})

/** A canvas with a counting 2d context, in place of the real one (the tests run without a DOM). */
function fakeCanvas(w: number, h: number): { canvas: HTMLCanvasElement; created: number[]; puts: number[][]; pixels: () => Uint8ClampedArray | null } {
  const created: number[] = []
  const puts: number[][] = []
  let last: { data: Uint8ClampedArray } | null = null
  const ctx = {
    createImageData: (cw: number, ch: number) => {
      created.push(cw * ch)
      return { width: cw, height: ch, data: new Uint8ClampedArray(cw * ch * 4) }
    },
    putImageData: (img: { data: Uint8ClampedArray }, dx: number, dy: number, x?: number, y?: number, dw?: number, dh?: number) => {
      last = img
      puts.push(x === undefined ? [0, 0, w, h] : [x, y!, dw!, dh!])
      void dx
      void dy
    }
  }
  const canvas = { width: w, height: h, getContext: () => ctx } as unknown as HTMLCanvasElement
  return { canvas, created, puts, pixels: () => (last ? last.data : null) }
}

describe('A3 overlay redraw', () => {
  const rgb: [number, number, number] = [237, 0, 13]

  it('keeps one ImageData for a whole stroke and only puts the dirty rectangle', () => {
    const mask = new MaskBuffer(4000, 2000)
    const fc = fakeCanvas(1000, 500)
    const cache: OverlayCache = { image: null }
    drawOverlay(fc.canvas, mask, rgb, cache) // first full draw
    mask.beginStroke()
    let prev = { x: 500, y: 500 }
    for (let i = 1; i <= 40; i++) {
      const p = { x: 500 + i * 60, y: 500 + i * 20 }
      mask.line(prev.x, prev.y, p.x, p.y, 80, false)
      drawOverlay(fc.canvas, mask, rgb, cache, dabRect(prev.x, prev.y, p.x, p.y, 80))
      prev = p
    }
    mask.endStroke()
    expect(fc.created).toEqual([1000 * 500]) // one allocation, not one a frame
    const dirtyAreas = fc.puts.slice(1).map(([, , w, h]) => w * h)
    expect(Math.max(...dirtyAreas)).toBeLessThan(1000 * 500 * 0.06)
  })

  it('the incremental picture equals a full redraw (paint, erase, a different scale, edges)', () => {
    for (const [mw, mh, cw, ch] of [[4000, 2000, 1000, 500], [999, 777, 999, 777], [1500, 1100, 1024, 751]]) {
      const mask = new MaskBuffer(mw, mh)
      const fc = fakeCanvas(cw, ch)
      const cache: OverlayCache = { image: null }
      drawOverlay(fc.canvas, mask, rgb, cache)
      const rand = rng(11)
      for (let s = 0; s < 25; s++) {
        const erase = s % 4 === 3
        const r = 3 + rand() * 60
        const x0 = rand() * mw * 1.1 - mw * 0.05
        const y0 = rand() * mh * 1.1 - mh * 0.05
        const x1 = rand() * mw * 1.1 - mw * 0.05
        const y1 = rand() * mh * 1.1 - mh * 0.05
        mask.beginStroke()
        mask.line(x0, y0, x1, y1, r, erase)
        mask.endStroke()
        drawOverlay(fc.canvas, mask, rgb, cache, dabRect(x0, y0, x1, y1, r))
      }
      const fresh = fakeCanvas(cw, ch)
      drawOverlay(fresh.canvas, mask, rgb, { image: null })
      const a = cache.image!.data
      const b = fresh.pixels()!
      let same = a.length === b.length
      for (let i = 0; same && i < a.length; i++) if (a[i] !== b[i]) same = false
      expect(same).toBe(true)
    }
  })

  it('a draw without a rectangle (undo, invert, clear) rewrites the whole image, transparent pixels too', () => {
    const mask = new MaskBuffer(200, 100)
    const fc = fakeCanvas(200, 100)
    const cache: OverlayCache = { image: null }
    disc(mask, 100, 50, 30, false)
    drawOverlay(fc.canvas, mask, rgb, cache)
    mask.undo()
    drawOverlay(fc.canvas, mask, rgb, cache)
    expect(Array.from(cache.image!.data).every((v) => v === 0)).toBe(true)
    expect(fc.created.length).toBe(1)
  })
})
