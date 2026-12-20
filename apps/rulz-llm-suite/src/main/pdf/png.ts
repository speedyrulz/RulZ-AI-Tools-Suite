// Turns the pixels pdf.js hands back for an embedded image into a PNG, without a canvas: a scanned page is sent to a
// model that reads images as that page's picture. Pure (zlib only), so it runs in the PDF worker thread and in tests.
import { deflateSync } from 'node:zlib'

/** pdf.js's ImageKind: how the bytes of an image it decoded are laid out. */
export const IMAGE_KIND = { GRAY_1BPP: 1, RGB_24BPP: 2, RGBA_32BPP: 3 } as const

/** An image as pdf.js gives it when no canvas exists: raw rows, top to bottom. */
export interface RawImage {
  width: number
  height: number
  kind: number
  data: Uint8Array | Uint8ClampedArray
}

/** A picture is scaled down until its longer side is at most this: vision encoders shrink a page further anyway. */
export const MAX_IMAGE_SIDE = 2048
/** Pixels of a picture that is read at all (a 600 dpi A3 scan has about 70 million); a larger claim is a damaged or hostile file. */
const MAX_SOURCE_PIXELS = 120_000_000

const CRC = (() => {
  const t = new Uint32Array(256)
  for (let n = 0; n < 256; n++) {
    let c = n
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1
    t[n] = c >>> 0
  }
  return t
})()

function crc32(...parts: Uint8Array[]): number {
  let c = 0xffffffff
  for (const p of parts) for (let i = 0; i < p.length; i++) c = CRC[(c ^ p[i]) & 0xff] ^ (c >>> 8)
  return (c ^ 0xffffffff) >>> 0
}

function chunk(type: string, body: Uint8Array): Buffer {
  const head = Buffer.alloc(8)
  head.writeUInt32BE(body.length, 0)
  head.write(type, 4, 'latin1')
  const tail = Buffer.alloc(4)
  tail.writeUInt32BE(crc32(head.subarray(4), body), 0)
  return Buffer.concat([head, body, tail])
}

/** A PNG of 8-bit pixels: `channels` 1 (grey), 3 (RGB) or 4 (RGBA), rows top to bottom without padding. */
export function encodePng(pixels: Uint8Array, width: number, height: number, channels: 1 | 3 | 4): Buffer {
  const row = width * channels
  if (pixels.length < row * height) throw new Error('The picture has fewer bytes than its size says.')
  // Each row starts with its filter byte; 0 (none) keeps this simple and deflate still shrinks a scan well.
  const raw = Buffer.alloc((row + 1) * height)
  for (let y = 0; y < height; y++) raw.set(pixels.subarray(y * row, (y + 1) * row), y * (row + 1) + 1)
  const ihdr = Buffer.alloc(13)
  ihdr.writeUInt32BE(width, 0)
  ihdr.writeUInt32BE(height, 4)
  ihdr[8] = 8
  ihdr[9] = channels === 1 ? 0 : channels === 3 ? 2 : 6
  return Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk('IHDR', ihdr), chunk('IDAT', deflateSync(raw, { level: 6 })), chunk('IEND', new Uint8Array(0))])
}

/** The channels of an image kind, or 0 for a layout that is not read. */
const channelsOf = (kind: number): 0 | 1 | 3 | 4 => (kind === IMAGE_KIND.GRAY_1BPP ? 1 : kind === IMAGE_KIND.RGB_24BPP ? 3 : kind === IMAGE_KIND.RGBA_32BPP ? 4 : 0)

/** One bit per pixel (rows padded to whole bytes, 1 = white) as one byte per pixel. */
function unpackBits(img: RawImage): Uint8Array {
  const out = new Uint8Array(img.width * img.height)
  const stride = (img.width + 7) >> 3
  for (let y = 0; y < img.height; y++) {
    for (let x = 0; x < img.width; x++) out[y * img.width + x] = img.data[y * stride + (x >> 3)] & (0x80 >> (x & 7)) ? 255 : 0
  }
  return out
}

/** Averages `step` by `step` blocks of pixels into one; the edge that does not fill a block is dropped. */
function shrink(pixels: Uint8Array, width: number, height: number, channels: number, step: number): { pixels: Uint8Array; width: number; height: number } {
  const w = Math.floor(width / step)
  const h = Math.floor(height / step)
  const out = new Uint8Array(w * h * channels)
  const area = step * step
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      for (let c = 0; c < channels; c++) {
        let sum = 0
        for (let dy = 0; dy < step; dy++) {
          const base = ((y * step + dy) * width + x * step) * channels + c
          for (let dx = 0; dx < step; dx++) sum += pixels[base + dx * channels]
        }
        out[(y * w + x) * channels + c] = Math.round(sum / area)
      }
    }
  }
  return { pixels: out, width: w, height: h }
}

/**
 * An image pdf.js decoded as a PNG no larger than `maxSide` on its longer side, or null for a layout that is not read,
 * a size that cannot be real, or bytes that do not match the size.
 */
export function imageToPng(img: RawImage, maxSide: number = MAX_IMAGE_SIDE): { png: Buffer; width: number; height: number } | null {
  const channels = channelsOf(img.kind)
  if (!channels || !Number.isInteger(img.width) || !Number.isInteger(img.height) || img.width < 1 || img.height < 1) return null
  if (img.width * img.height > MAX_SOURCE_PIXELS || !img.data) return null
  const need = img.kind === IMAGE_KIND.GRAY_1BPP ? ((img.width + 7) >> 3) * img.height : img.width * img.height * channels
  if (img.data.length < need) return null
  let pixels: Uint8Array = img.kind === IMAGE_KIND.GRAY_1BPP ? unpackBits(img) : new Uint8Array(img.data.buffer, img.data.byteOffset, need)
  let { width, height } = img
  const step = Math.ceil(Math.max(width, height) / maxSide)
  if (step > 1) ({ pixels, width, height } = shrink(pixels, width, height, channels, step))
  if (width < 1 || height < 1) return null
  return { png: encodePng(pixels, width, height, channels), width, height }
}
