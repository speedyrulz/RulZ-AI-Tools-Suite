// Opens pictures with Electron. nativeImage reads PNG and JPEG; it cannot open WebP, so a WebP goes through a hidden
// window with no network (Chromium decodes it onto a canvas, already scaled down) and comes back as a PNG.
import { BrowserWindow, nativeImage, type NativeImage } from 'electron'
import type { ImageDecoder, ImageFormat, Raster } from '../agent/imageProcess'

const WEBP_TIMEOUT_MS = 20_000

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

/** A WebP as a PNG no bigger than maxSide on its long side. */
async function webpToPng(bytes: Buffer, maxSide: number): Promise<Buffer> {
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
      const bitmap = await createImageBitmap(new Blob([data], { type: 'image/webp' }))
      const k = Math.min(1, ${Math.max(1, Math.floor(maxSide))} / Math.max(bitmap.width, bitmap.height))
      const w = Math.max(1, Math.round(bitmap.width * k))
      const h = Math.max(1, Math.round(bitmap.height * k))
      const canvas = document.createElement('canvas')
      canvas.width = w
      canvas.height = h
      canvas.getContext('2d').drawImage(bitmap, 0, 0, w, h)
      return canvas.toDataURL('image/png')
    })()`
    const timeout = new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new Error('Opening the WebP picture took too long.')), WEBP_TIMEOUT_MS)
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
    const img = nativeImage.createFromBuffer(format === 'webp' ? await webpToPng(bytes, maxSide) : bytes)
    return img.isEmpty() ? null : rasterOf(img)
  }
}
