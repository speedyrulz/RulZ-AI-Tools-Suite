import type { MaskBuffer } from './maskBuffer'

// The parts of the mask painter that need a browser (a canvas). Kept apart from maskBuffer.ts, which is pure.

let crcTable: Uint32Array | null = null

function crc32(parts: Uint8Array[]): number {
  if (!crcTable) {
    crcTable = new Uint32Array(256)
    for (let n = 0; n < 256; n++) {
      let c = n
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1
      crcTable[n] = c >>> 0
    }
  }
  let crc = 0xffffffff
  for (const p of parts) for (let i = 0; i < p.length; i++) crc = crcTable[(crc ^ p[i]) & 255] ^ (crc >>> 8)
  return (crc ^ 0xffffffff) >>> 0
}

function chunk(type: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + data.length)
  const view = new DataView(out.buffer)
  view.setUint32(0, data.length)
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i)
  out.set(data, 8)
  view.setUint32(8 + data.length, crc32([out.subarray(4, 8 + data.length)]))
  return out
}

/** About this many bytes of raw rows go into the compressor at a time, so the whole raw picture is never held. */
const ROW_BATCH_BYTES = 1 << 20

/**
 * An 8-bit grayscale PNG (colour type 0, no alpha) straight from a one-byte-per-pixel mask: 128 and up becomes white (255),
 * the rest black (0). The rows go through the platform's CompressionStream('deflate') (zlib format, as PNG wants) a batch
 * at a time, so memory stays near the size of the mask itself instead of a 4-byte-per-pixel copy plus a canvas.
 */
export async function encodeMaskPng(data: Uint8Array, width: number, height: number): Promise<Uint8Array> {
  if (data.length !== width * height) throw new Error('The mask has another size than its width and height')
  const rowBytes = width + 1
  const rowsPerBatch = Math.max(1, Math.floor(ROW_BATCH_BYTES / rowBytes))
  let nextRow = 0
  const raw = new ReadableStream<Uint8Array>({
    pull(controller) {
      if (nextRow >= height) {
        controller.close()
        return
      }
      const rows = Math.min(rowsPerBatch, height - nextRow)
      const batch = new Uint8Array(rows * rowBytes) // each row starts with filter type 0 (None)
      for (let r = 0; r < rows; r++) {
        const src = (nextRow + r) * width
        const dst = r * rowBytes + 1
        for (let x = 0; x < width; x++) batch[dst + x] = data[src + x] >= 128 ? 255 : 0
      }
      nextRow += rows
      controller.enqueue(batch)
    }
  })
  const reader = raw.pipeThrough(new CompressionStream('deflate') as unknown as ReadableWritablePair<Uint8Array, Uint8Array>).getReader()
  const parts: Uint8Array[] = []
  let size = 0
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    parts.push(value)
    size += value.length
  }
  const idat = new Uint8Array(size)
  let at = 0
  for (const p of parts) {
    idat.set(p, at)
    at += p.length
  }
  const ihdr = new Uint8Array(13)
  const hv = new DataView(ihdr.buffer)
  hv.setUint32(0, width)
  hv.setUint32(4, height)
  ihdr[8] = 8 // bit depth
  ihdr[9] = 0 // colour type 0: grayscale, no alpha
  const signature = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])
  const chunks = [signature, chunk('IHDR', ihdr), chunk('IDAT', idat), chunk('IEND', new Uint8Array(0))]
  const out = new Uint8Array(chunks.reduce((n, c) => n + c.length, 0))
  at = 0
  for (const c of chunks) {
    out.set(c, at)
    at += c.length
  }
  return out
}

/**
 * The mask as a PNG of the source's size: opaque grayscale, white = change, black = keep. Every reader takes the red
 * channel (ComfyUI's LoadImageMask with channel red, loadMaskFromUrl), which a grayscale PNG gives as its gray value; the
 * main process only checks the PNG signature and size.
 */
export async function maskToPng(mask: MaskBuffer): Promise<Uint8Array> {
  return encodeMaskPng(mask.data, mask.width, mask.height)
}

/** Reads a stored mask picture (red channel, 128 and up = painted) into the buffer. Throws when it cannot be read. */
export async function loadMaskFromUrl(url: string, mask: MaskBuffer): Promise<void> {
  const res = await fetch(url)
  if (!res.ok) throw new Error('The stored mask could not be read')
  const bitmap = await createImageBitmap(await res.blob())
  try {
    if (bitmap.width !== mask.width || bitmap.height !== mask.height) throw new Error('The stored mask has another size than the picture')
    const canvas = document.createElement('canvas')
    canvas.width = bitmap.width
    canvas.height = bitmap.height
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    if (!ctx) throw new Error('This window cannot read the mask picture')
    ctx.drawImage(bitmap, 0, 0)
    const rgba = ctx.getImageData(0, 0, bitmap.width, bitmap.height).data
    const red = new Uint8Array(mask.data.length)
    for (let i = 0; i < red.length; i++) red[i] = rgba[i * 4]
    mask.load(red)
  } finally {
    bitmap.close()
  }
}

/** The accent colour as r, g, b, from the page's own token (the painted area is drawn in it). */
export function accentRgb(): [number, number, number] {
  const raw = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim()
  const m = /^#([0-9a-f]{6})$/i.exec(raw)
  if (!m) return [237, 0, 13]
  const n = parseInt(m[1], 16)
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255]
}
