import { fitWithin } from './video'

// A photo from the phone becomes a start frame: scaled down so its longest side is at most `limit` px (never up), and
// converted to PNG, which is what phone.uploadStart takes. Needs a browser (canvas), so it has no test of its own;
// the sizes come from fitWithin and startFrameLimit in lib/video.ts, which have.

export interface ScaledPhoto {
  png: Uint8Array
  width: number
  height: number
  /** A small preview of the same picture for the form (a data URL). */
  preview: string
}

export async function scalePhoto(file: Blob, limit: number): Promise<ScaledPhoto> {
  // 'from-image' applies the photo's rotation, so a portrait photo is not sideways.
  const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' })
  try {
    const { width, height } = fitWithin(bitmap.width, bitmap.height, limit)
    const canvas = document.createElement('canvas')
    canvas.width = width
    canvas.height = height
    const ctx = canvas.getContext('2d')
    if (!ctx) throw new Error('This phone could not prepare the picture.')
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(bitmap, 0, 0, width, height)
    const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'))
    if (!blob) throw new Error('This phone could not convert the picture to PNG.')
    const small = fitWithin(width, height, 320)
    const thumb = document.createElement('canvas')
    thumb.width = small.width
    thumb.height = small.height
    thumb.getContext('2d')?.drawImage(canvas, 0, 0, small.width, small.height)
    return { png: new Uint8Array(await blob.arrayBuffer()), width, height, preview: thumb.toDataURL('image/jpeg', 0.8) }
  } finally {
    bitmap.close()
  }
}
