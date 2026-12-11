import type { MaskBuffer } from './maskBuffer'
import { maskToRgba } from './maskBuffer'

// The parts of the mask painter that need a browser (a canvas). Kept apart from maskBuffer.ts, which is pure.

/** The mask as a PNG of the source's size: opaque, white = change, black = keep. */
export async function maskToPng(mask: MaskBuffer): Promise<Uint8Array> {
  const canvas = document.createElement('canvas')
  canvas.width = mask.width
  canvas.height = mask.height
  const ctx = canvas.getContext('2d')
  if (!ctx) throw new Error('This window cannot make the mask picture')
  const rgba = maskToRgba(mask.data)
  ctx.putImageData(new ImageData(rgba as Uint8ClampedArray<ArrayBuffer>, mask.width, mask.height), 0, 0)
  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'))
  if (!blob) throw new Error('The mask picture could not be made')
  return new Uint8Array(await blob.arrayBuffer())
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
