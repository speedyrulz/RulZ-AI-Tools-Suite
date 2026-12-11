// Small copies of the library pictures (Electron's nativeImage), written atomically.
import { randomBytes } from 'node:crypto'
import { mkdir, rename, rm, writeFile } from 'node:fs/promises'
import { dirname } from 'node:path'
import { nativeImage } from 'electron'

/** Resizes `src` to fit `size` x `size` (aspect kept, never enlarged) and writes a JPEG (quality 85) to `dest`. */
export async function makeThumbnail(src: string, dest: string, size: number): Promise<void> {
  const img = nativeImage.createFromPath(src)
  if (img.isEmpty()) throw new Error('The picture could not be read.')
  const { width, height } = img.getSize()
  const scale = Math.min(1, size / Math.max(width, height))
  const small =
    scale < 1 ? img.resize({ width: Math.max(1, Math.round(width * scale)), height: Math.max(1, Math.round(height * scale)), quality: 'good' }) : img
  await mkdir(dirname(dest), { recursive: true })
  const tmp = `${dest}.${randomBytes(4).toString('hex')}.tmp`
  try {
    await writeFile(tmp, small.toJPEG(85))
    await rename(tmp, dest)
  } catch (e) {
    await rm(tmp, { force: true })
    throw e
  }
}
