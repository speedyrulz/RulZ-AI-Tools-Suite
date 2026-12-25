// Pictures from the phone: what a file really is (by its first bytes, never by its name), and making a picture small
// before it is sent. The picture is drawn and written anew, so where it was made and with which camera stays on the phone.
// The rules match the computer's own (src/main/agent/imageProcess.ts in the desktop app), which does the same again.
import { IMAGE_MAX_SIDE, MAX_IMAGE_PIXELS } from '@shared/pdf'

export type PictureFormat = 'png' | 'jpeg' | 'webp'
/** HEIC, AVIF and GIF are known only to say what to do about them. */
export type FileKind = 'pdf' | PictureFormat | 'heic' | 'avif' | 'gif' | 'other'

/** This much of the start of a file is enough for fileKind. */
export const HEAD_BYTES = 2048
/** A PDF may have other bytes before its header, up to this many (readers accept that, so the computer does too). */
const PDF_HEADER_WITHIN = 1024

const JPEG_QUALITY = 0.9
/** A lossless picture stays a PNG when it is at most this many times the size of the JPEG, and at most MAX_PNG_BYTES. */
const PNG_OVER_JPEG = 3
export const MAX_PNG_BYTES = 4 * 1024 * 1024
/** A see-through picture is not scaled below this (long side) to fit MAX_PNG_BYTES. */
const MIN_ALPHA_SIDE = 64

/** Why a picture can't be made ready, as a sentence. `again` false: trying again can't help. */
export class ShrinkError extends Error {
  constructor(
    message: string,
    readonly again: boolean
  ) {
    super(message)
  }
}

export interface SmallPicture {
  bytes: Uint8Array
  /** What it is written as, so what its name must end in. */
  ext: 'png' | 'jpg'
}

const u16be = (b: Uint8Array, i: number): number => (b[i] << 8) | b[i + 1]
const u32be = (b: Uint8Array, i: number): number => ((b[i] << 24) | (b[i + 1] << 16) | (b[i + 2] << 8) | b[i + 3]) >>> 0
const u16le = (b: Uint8Array, i: number): number => b[i] | (b[i + 1] << 8)
const u24le = (b: Uint8Array, i: number): number => b[i] | (b[i + 1] << 8) | (b[i + 2] << 16)
const tag = (b: Uint8Array, i: number): string => String.fromCharCode(...b.subarray(i, i + 4))

const HEIC_BRANDS = new Set(['heic', 'heix', 'heim', 'heis', 'hevc', 'hevx', 'hevm', 'hevs', 'mif1', 'msf1', 'mif2'])
const AVIF_BRANDS = new Set(['avif', 'avis'])

/** What a file is by its first bytes (HEAD_BYTES of them, or the whole file when it is shorter). */
export function fileKind(b: Uint8Array): FileKind {
  if (b.length >= 8 && u32be(b, 0) === 0x89504e47 && u32be(b, 4) === 0x0d0a1a0a) return 'png'
  if (b.length >= 3 && b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) return 'jpeg'
  if (b.length >= 12 && tag(b, 0) === 'RIFF' && tag(b, 8) === 'WEBP') return 'webp'
  if (b.length >= 4 && tag(b, 0) === 'GIF8') return 'gif'
  if (b.length >= 12 && tag(b, 4) === 'ftyp') {
    // The main brand, then the others it goes by: an AVIF may call itself mif1 first.
    const brands = [tag(b, 8)]
    for (let i = 16; i + 4 <= Math.min(b.length, u32be(b, 0)); i += 4) brands.push(tag(b, i))
    if (brands.some((x) => AVIF_BRANDS.has(x))) return 'avif'
    return brands.some((x) => HEIC_BRANDS.has(x)) ? 'heic' : 'other'
  }
  for (let i = 0; i <= PDF_HEADER_WITHIN && i + 5 <= b.length; i++) {
    if (b[i] === 0x25 && b[i + 4] === 0x2d && tag(b, i) === '%PDF') return 'pdf'
  }
  return 'other'
}

export const isPicture = (kind: FileKind): kind is PictureFormat => kind === 'png' || kind === 'jpeg' || kind === 'webp'

/** The size a picture says it has in its header, read without opening it; null when the header is not a valid one. */
export function pictureSize(b: Uint8Array, format: PictureFormat): { width: number; height: number } | null {
  let width = 0
  let height = 0
  if (format === 'png') {
    if (b.length < 24 || tag(b, 12) !== 'IHDR') return null
    width = u32be(b, 16)
    height = u32be(b, 20)
  } else if (format === 'jpeg') {
    let i = 2
    while (i + 4 <= b.length) {
      const marker = b[i + 1]
      if (b[i] !== 0xff || marker === 0xff) {
        i++
        continue
      }
      // Markers without a length: padding, restarts, start and end of the picture.
      if (marker === 0x00 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd9)) {
        i += 2
        continue
      }
      // Start of frame (not the table markers 0xC4, 0xC8 and 0xCC). A small preview inside the photo data is skipped with it.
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

/** True when a JPEG lies on its side and says so in its EXIF orientation tag (5 to 8), as phones store portrait photos. */
export function liesOnItsSide(b: Uint8Array): boolean {
  let i = 2
  while (i + 4 <= b.length) {
    // The tag comes before the picture data (0xDA) and always in a segment of its own.
    if (b[i] !== 0xff || b[i + 1] === 0xda) return false
    if (b[i + 1] === 0xff) {
      i++
      continue
    }
    const size = u16be(b, i + 2)
    const end = Math.min(b.length, i + 2 + size)
    const tiff = i + 10
    if (b[i + 1] === 0xe1 && tiff + 8 <= end && tag(b, i + 4) === 'Exif') {
      const little = b[tiff] === 0x49
      const u16 = (at: number): number => (little ? u16le(b, at) : u16be(b, at))
      const list = tiff + (little ? u16le(b, tiff + 4) + u16le(b, tiff + 6) * 65536 : u32be(b, tiff + 4))
      if (list + 2 > end) return false
      for (let n = u16(list), at = list + 2; n > 0 && at + 12 <= end; n--, at += 12) {
        if (u16(at) === 0x0112) return u16(at + 8) >= 5 && u16(at + 8) <= 8
      }
      return false
    }
    i += 2 + Math.max(2, size)
  }
  return false
}

/** The size that fits inside maxSide on its long side, keeping the proportions. Never bigger than the picture. */
export function fitInside(width: number, height: number, maxSide: number): { width: number; height: number } {
  const long = Math.max(width, height)
  if (long <= maxSide) return { width, height }
  const k = maxSide / long
  return { width: Math.max(1, Math.round(width * k)), height: Math.max(1, Math.round(height * k)) }
}

/** Whether a picture without loss stays a PNG: flat colours and small text stay exact in one, but a photo would be needlessly big. */
export const keepPng = (png: number, jpeg: number): boolean => png <= MAX_PNG_BYTES && png <= jpeg * PNG_OVER_JPEG

/** The name to send: ends in what the file is, whatever it was called (the computer refuses a name that doesn't match). */
export function sendName(name: string, ext: 'pdf' | 'png' | 'jpg'): string {
  const own = ext === 'pdf' ? /\.pdf$/i : ext === 'png' ? /\.png$/i : /\.jpe?g$/i
  if (own.test(name)) return name
  const base = name.replace(/(\.(pdf|png|jpe?g|jfif|webp|heic|heif))+$/i, '').trim()
  return `${base || (ext === 'pdf' ? 'document' : 'picture')}.${ext}`
}

const NOT_OPENED = 'This picture could not be opened. It may be damaged, or too big for this phone.'

async function open(bytes: Uint8Array, format: PictureFormat, resize: ImageBitmapOptions): Promise<ImageBitmap> {
  const blob = new Blob([bytes as Uint8Array<ArrayBuffer>], { type: `image/${format}` })
  try {
    return await createImageBitmap(blob, { ...resize, imageOrientation: 'from-image' })
  } catch (e) {
    // An older WebView doesn't know that word (a TypeError), but turns the photo upright without it.
    if (e instanceof TypeError) return createImageBitmap(blob, resize)
    throw e
  }
}

const seeThrough = (c: CanvasRenderingContext2D, width: number, height: number): boolean => {
  const { data } = c.getImageData(0, 0, width, height)
  for (let i = 3; i < data.length; i += 4) if (data[i] !== 255) return true
  return false
}

const written = (canvas: HTMLCanvasElement, type: 'image/png' | 'image/jpeg'): Promise<Blob> =>
  new Promise((resolve, reject) => canvas.toBlob((b) => (b && b.type === type ? resolve(b) : reject(new ShrinkError(NOT_OPENED, true))), type, JPEG_QUALITY))

/**
 * Makes a picture at most IMAGE_MAX_SIDE pixels on its long side, upright, and writes it as a new PNG or JPEG without anything
 * else that was in the file. Never makes it bigger. Throws a ShrinkError; the original bytes are never given back. One at a
 * time only: an open picture takes hundreds of MB (the upload queue sees to that).
 */
export async function shrinkPicture(bytes: Uint8Array): Promise<SmallPicture> {
  const format = fileKind(bytes)
  if (!isPicture(format)) throw new ShrinkError('This file is not a PNG, JPEG or WebP picture.', false)
  const size = pictureSize(bytes, format)
  if (!size) throw new ShrinkError('This picture could not be opened. It may be damaged.', false)
  if (size.width * size.height > MAX_IMAGE_PIXELS) throw new ShrinkError(`This picture is too big (${size.width} × ${size.height} pixels). Use one under 100 megapixels.`, false)
  // Only the long side is given, so the picture keeps its proportions whichever way it is turned.
  const upright = format === 'jpeg' && liesOnItsSide(bytes) ? { width: size.height, height: size.width } : size
  const resize: ImageBitmapOptions =
    Math.max(size.width, size.height) <= IMAGE_MAX_SIDE
      ? {}
      : { resizeQuality: 'high', ...(upright.width >= upright.height ? { resizeWidth: IMAGE_MAX_SIDE } : { resizeHeight: IMAGE_MAX_SIDE }) }
  let bitmap: ImageBitmap | null = null
  const canvas = document.createElement('canvas')
  try {
    bitmap = await open(bytes, format, resize)
    const c = canvas.getContext('2d', { willReadFrequently: format !== 'jpeg' })
    if (!c) throw new ShrinkError(NOT_OPENED, true)
    const draw = (maxSide: number): { width: number; height: number } => {
      const to = fitInside(bitmap!.width, bitmap!.height, maxSide)
      // Setting the size also clears it.
      canvas.width = to.width
      canvas.height = to.height
      c.imageSmoothingQuality = 'high'
      c.drawImage(bitmap!, 0, 0, to.width, to.height)
      return to
    }
    let at = draw(IMAGE_MAX_SIDE)
    let out: Blob
    if (format === 'jpeg') out = await written(canvas, 'image/jpeg')
    else if (seeThrough(c, at.width, at.height)) {
      // Always a PNG: a JPEG would turn the see-through parts black. Too big for that: smaller, until it fits.
      out = await written(canvas, 'image/png')
      while (out.size > MAX_PNG_BYTES) {
        const side = Math.floor(Math.max(at.width, at.height) * 0.75)
        if (side < MIN_ALPHA_SIDE) throw new ShrinkError('This picture has too much detail to send. Save it as a JPEG, or use a smaller one.', false)
        at = draw(side)
        out = await written(canvas, 'image/png')
      }
    } else {
      out = await written(canvas, 'image/png')
      const jpeg = await written(canvas, 'image/jpeg')
      if (!keepPng(out.size, jpeg.size)) out = jpeg
    }
    return { bytes: new Uint8Array(await out.arrayBuffer()), ext: out.type === 'image/png' ? 'png' : 'jpg' }
  } catch (e) {
    throw e instanceof ShrinkError ? e : new ShrinkError(NOT_OPENED, true)
  } finally {
    // Given back at once instead of whenever the browser tidies up: the next picture needs the memory.
    bitmap?.close()
    canvas.width = 0
    canvas.height = 0
  }
}
