// Opens pictures with Electron. nativeImage reads PNG and JPEG; it cannot open WebP and does not turn a phone's
// photo upright (its EXIF orientation), so those go through a hidden window with no network (Chromium decodes them onto
// a canvas, already scaled down and upright) and come back as a PNG.
import { BrowserWindow, nativeImage, type NativeImage } from 'electron'
import { jpegOrientation, type ImageDecoder, type ImageFormat, type Raster } from '../agent/imageProcess'

const WINDOW_TIMEOUT_MS = 20_000

/** A NativeImage as a Raster. Sizes are the ones getSize() reports, which toPNG/toJPEG/toBitmap write at (scale factor 1). */
export function rasterOf(img: NativeImage): Raster {
  const { width, height } = img.getSize()
  return {
    width,
    height,
    resize: (w, h) => rasterOf(img.resize({ width: w, height: h, quality: 'best' })),
    png: () => img.toPNG(),
    jpeg: (quality) => img.toJPEG(quality),
    hasAlpha: () => {
      const bitmap = img.toBitmap()
      for (let i = 3; i < bitmap.length; i += 4) if (bitmap[i] !== 255) return true
      return false
    }
  }
}

/** A WebP or JPEG as an upright PNG no bigger than maxSide on its long side. */
async function windowToPng(bytes: Buffer, format: ImageFormat, maxSide: number): Promise<Buffer> {
  const win = new BrowserWindow({
    show: false,
    width: 64,
    height: 64,
    webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false, backgroundThrottling: false }
  })
  win.webContents.setWindowOpenHandler(() => ({ action: 'deny' }))
  let timer: ReturnType<typeof setTimeout> | undefined
  try {
    await win.loadURL('about:blank')
    const script = `(async () => {
      const bin = atob(${JSON.stringify(bytes.toString('base64'))})
      const data = new Uint8Array(bin.length)
      for (let i = 0; i < bin.length; i++) data[i] = bin.charCodeAt(i)
      const bitmap = await createImageBitmap(new Blob([data], { type: 'image/${format}' }))
      const k = Math.min(1, ${Math.max(1, Math.floor(maxSide))} / Math.max(bitmap.width, bitmap.height))
      const w = Math.max(1, Math.round(bitmap.width * k))
      const h = Math.max(1, Math.round(bitmap.height * k))
      const canvas = document.createElement('canvas')
      canvas.width = w
      canvas.height = h
      const ctx = canvas.getContext('2d')
      ctx.imageSmoothingQuality = 'high'
      ctx.drawImage(bitmap, 0, 0, w, h)
      return canvas.toDataURL('image/png')
    })()`
    const timeout = new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new Error('Opening the picture took too long.')), WINDOW_TIMEOUT_MS)
    })
    const url = (await Promise.race([win.webContents.executeJavaScript(script), timeout])) as string
    return Buffer.from(url.slice(url.indexOf(',') + 1), 'base64')
  } finally {
    if (timer) clearTimeout(timer)
    if (!win.isDestroyed()) win.destroy()
  }
}

export const nativeDecoder: ImageDecoder = {
  async decode(bytes: Buffer, format: ImageFormat, maxSide: number): Promise<Raster | null> {
    const byWindow = format === 'webp' || (format === 'jpeg' && jpegOrientation(bytes) !== 1)
    const img = nativeImage.createFromBuffer(byWindow ? await windowToPng(bytes, format, maxSide) : bytes)
    return img.isEmpty() ? null : rasterOf(img)
  }
}
