// Pictures the owner attaches and page screenshots: what they are (by their first bytes, never by file name), how big
// they may be, and how they are scaled down and re-encoded before they are stored. The decoding itself is behind
// ImageDecoder (Electron's nativeImage in the app, see ../project/nativeImages.ts), so this file runs anywhere.
// (A relative path, not "@shared": pageWindow.ts imports this file and is bundled on its own by the page tests.)
import { IMAGE_MAX_SIDE, MAX_IMAGE_INPUT_BYTES, MAX_IMAGE_PIXELS } from '../../shared/pdf'

export type ImageFormat = 'png' | 'jpeg' | 'webp'

/** What a decoded picture can do (a thin wrapper over Electron's NativeImage). */
export interface Raster {
  width: number
  height: number
  resize(width: number, height: number): Raster
  png(): Buffer
  jpeg(quality: number): Buffer
  /** True when some pixel is not fully opaque. */
  hasAlpha(): boolean
}

export interface ImageDecoder {
  /** Opens a picture. `maxSide`: a decoder that has to go through a bigger format may already scale down to it. Null: not readable. */
  decode(bytes: Buffer, format: ImageFormat, maxSide: number): Promise<Raster | null>
}

export interface EncodedImage {
  bytes: Buffer
  mime: 'image/png' | 'image/jpeg'
  ext: 'png' | 'jpg'
  width: number
  height: number
}

/** The JPEG quality pictures are stored at. */
export const JPEG_QUALITY = 85
/** A lossless picture stays a PNG when it is at most this many times the size of the JPEG, and at most MAX_PNG_BYTES. */
export const PNG_OVER_JPEG = 3
export const MAX_PNG_BYTES = 4 * 1024 * 1024
/** A see-through picture is not scaled below this (long side) to fit MAX_PNG_BYTES; it is refused instead. */
export const MIN_ALPHA_SIDE = 64

/** PNG, JPEG or WebP by the first bytes of the file, or null for anything else (whatever the file is called). */
export function sniffImage(b: Uint8Array): ImageFormat | null {
  if (b.length >= 8 && b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47 && b[4] === 0x0d && b[5] === 0x0a && b[6] === 0x1a && b[7] === 0x0a) return 'png'
  if (b.length >= 3 && b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) return 'jpeg'
  if (b.length >= 12 && b[0] === 0x52 && b[1] === 0x49 && b[2] === 0x46 && b[3] === 0x46 && b[8] === 0x57 && b[9] === 0x45 && b[10] === 0x42 && b[11] === 0x50) return 'webp'
  return null
}

const u16be = (b: Uint8Array, i: number): number => (b[i] << 8) | b[i + 1]
const u32be = (b: Uint8Array, i: number): number => ((b[i] << 24) | (b[i + 1] << 16) | (b[i + 2] << 8) | b[i + 3]) >>> 0
const u16le = (b: Uint8Array, i: number): number => b[i] | (b[i + 1] << 8)
const u24le = (b: Uint8Array, i: number): number => b[i] | (b[i + 1] << 8) | (b[i + 2] << 16)
const tag = (b: Uint8Array, i: number): string => String.fromCharCode(b[i], b[i + 1], b[i + 2], b[i + 3])

/** The size a picture says it has in its header, read without opening it; null when the header is not a valid one. */
export function readDimensions(b: Uint8Array, format: ImageFormat): { width: number; height: number } | null {
  let width = 0
  let height = 0
  if (format === 'png') {
    if (b.length < 24 || tag(b, 12) !== 'IHDR') return null
    width = u32be(b, 16)
    height = u32be(b, 20)
  } else if (format === 'jpeg') {
    let i = 2
    while (i + 4 <= b.length) {
      if (b[i] !== 0xff) {
        i++
        continue
      }
      const marker = b[i + 1]
      if (marker === 0xff) {
        i++
        continue
      }
      // Markers without a length: padding, restarts, start and end of the picture.
      if (marker === 0x00 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd9)) {
        i += 2
        continue
      }
      // Start of frame (not the table markers 0xC4, 0xC8 and 0xCC).
      if (marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc) {
        if (i + 9 > b.length) return null
        height = u16be(b, i + 5)
        width = u16be(b, i + 7)
        break
      }
      i += 2 + u16be(b, i + 2)
    }
  } else {
    if (b.length < 30) return null
    const kind = tag(b, 12)
    if (kind === 'VP8 ') {
      if (b[23] !== 0x9d || b[24] !== 0x01 || b[25] !== 0x2a) return null
      width = u16le(b, 26) & 0x3fff
      height = u16le(b, 28) & 0x3fff
    } else if (kind === 'VP8L') {
      if (b[20] !== 0x2f) return null
      const bits = (b[21] | (b[22] << 8) | (b[23] << 16) | (b[24] << 24)) >>> 0
      width = (bits & 0x3fff) + 1
      height = ((bits >>> 14) & 0x3fff) + 1
    } else if (kind === 'VP8X') {
      width = u24le(b, 24) + 1
      height = u24le(b, 27) + 1
    } else return null
  }
  return width > 0 && height > 0 ? { width, height } : null
}

/**
 * How a JPEG must be turned to stand upright, from its EXIF orientation tag: 1 (as it is) to 8. Phones store a portrait
 * photo lying on its side with this tag. 1 when there is no tag or it can't be read.
 */
export function jpegOrientation(b: Uint8Array): number {
  let i = 2
  while (i + 4 <= b.length) {
    // A tag comes before the picture data (0xDA) and always in a segment of its own.
    if (b[i] !== 0xff || b[i + 1] === 0xda) return 1
    if (b[i + 1] === 0xff) {
      i++
      continue
    }
    const size = u16be(b, i + 2)
    const end = Math.min(b.length, i + 2 + size)
    const tiff = i + 10
    if (b[i + 1] === 0xe1 && tiff + 8 <= end && tag(b, i + 4) === 'Exif' && b[i + 8] === 0 && b[i + 9] === 0) {
      const little = b[tiff] === 0x49
      const u16 = (at: number): number => (little ? u16le(b, at) : u16be(b, at))
      const u32 = (at: number): number => (little ? u16le(b, at) + u16le(b, at + 2) * 65536 : u32be(b, at))
      const list = tiff + u32(tiff + 4)
      if (list + 2 > end) return 1
      for (let n = u16(list), at = list + 2; n > 0 && at + 12 <= end; n--, at += 12) {
        if (u16(at) !== 0x0112) continue
        const value = u16(at + 8)
        return value >= 1 && value <= 8 ? value : 1
      }
      return 1
    }
    i += 2 + Math.max(2, size)
  }
  return 1
}

/** The size that fits inside maxSide on its long side, keeping the proportions. Never bigger than the picture. */
export function fitInside(width: number, height: number, maxSide: number): { width: number; height: number } {
  const long = Math.max(width, height)
  if (long <= maxSide) return { width, height }
  const k = maxSide / long
  return { width: Math.max(1, Math.round(width * k)), height: Math.max(1, Math.round(height * k)) }
}

/**
 * Scales a picture down to maxSide and picks how it is stored:
 * - a picture with see-through parts is always a PNG (a JPEG would turn them black); one that is bigger than MAX_PNG_BYTES that
 *   way is scaled down further until it fits, so the store never gets a file it would refuse;
 * - a picture that was a JPEG stays a JPEG (quality JPEG_QUALITY);
 * - a lossless picture (PNG, WebP, a page screenshot) stays a PNG while that is not much bigger than the JPEG would be
 *   (at most PNG_OVER_JPEG times, and at most MAX_PNG_BYTES), because flat colours and text stay exact in a PNG.
 * Either way the file is written anew, so metadata of the original (camera, place) is not kept.
 */
export function encodeRaster(img: Raster, opts: { maxSide: number; lossless: boolean }): EncodedImage {
  const target = fitInside(img.width, img.height, opts.maxSide)
  const scaled = target.width === img.width && target.height === img.height ? img : img.resize(target.width, target.height)
  const out = { width: scaled.width, height: scaled.height }
  const asPng = (png: Buffer): EncodedImage => ({ bytes: png, mime: 'image/png', ext: 'png', ...out })
  const asJpeg = (jpeg: Buffer): EncodedImage => ({ bytes: jpeg, mime: 'image/jpeg', ext: 'jpg', ...out })
  if (scaled.hasAlpha()) {
    let png = scaled.png()
    let side = Math.max(scaled.width, scaled.height)
    let fitted = scaled
    while (png.length > MAX_PNG_BYTES) {
      side = Math.floor(side * 0.75)
      if (side < MIN_ALPHA_SIDE) throw new Error('That picture has too much detail to store. Save it as a JPEG, or use a smaller one.')
      const t = fitInside(img.width, img.height, side)
      fitted = img.resize(t.width, t.height)
      png = fitted.png()
    }
    return { bytes: png, mime: 'image/png', ext: 'png', width: fitted.width, height: fitted.height }
  }
  if (!opts.lossless) return asJpeg(scaled.jpeg(JPEG_QUALITY))
  const png = scaled.png()
  const jpeg = scaled.jpeg(JPEG_QUALITY)
  return png.length <= MAX_PNG_BYTES && png.length <= jpeg.length * PNG_OVER_JPEG ? asPng(png) : asJpeg(jpeg)
}

/** Why a picture was refused is always a plain sentence for the owner. */
export async function processImage(bytes: Buffer, decoder: ImageDecoder, opts: { maxSide?: number } = {}): Promise<EncodedImage> {
  const maxSide = opts.maxSide ?? IMAGE_MAX_SIDE
  if (!bytes.length) throw new Error('That picture is empty.')
  if (bytes.length > MAX_IMAGE_INPUT_BYTES) throw new Error('A picture can be at most 10 MB.')
  const format = sniffImage(bytes)
  if (!format) throw new Error('Only PNG, JPEG and WebP pictures can be attached.')
  const dims = readDimensions(bytes, format)
  if (!dims) throw new Error("That picture can't be read (it may be damaged).")
  if (dims.width * dims.height > MAX_IMAGE_PIXELS) throw new Error(`That picture is too big (${dims.width} x ${dims.height} pixels). Use one under 100 megapixels.`)
  const raster = await decoder.decode(bytes, format, maxSide).catch(() => null)
  if (!raster || !(raster.width > 0) || !(raster.height > 0)) throw new Error("That picture can't be read (it may be damaged).")
  return encodeRaster(raster, { maxSide, lossless: format !== 'jpeg' })
}
