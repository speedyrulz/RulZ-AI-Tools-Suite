// File naming, atomic writes and picture header reading for the library.
import { constants, existsSync } from 'node:fs'
import { copyFile, link, mkdir, rename, rm, writeFile } from 'node:fs/promises'
import { dirname, join, relative, resolve, isAbsolute } from 'node:path'

/** The files the library keeps next to a settings file: pictures, and (M4) videos. */
export const PICTURE_EXTS = ['png', 'jpg', 'webp', 'mp4', 'webm'] as const

const JOB_ID = /^\d{8}-\d{6}-[0-9a-z]{4}$/
const ITEM_ID = /^(\d{8}-\d{6}-[0-9a-z]{4})-([1-9]\d{0,5})$/

/** True for a library id in the form the scheduler makes: '<yyyyMMdd-HHmmss-xxxx>-<n>' of the given job. */
export function isItemId(id: unknown, jobId: unknown): boolean {
  if (typeof id !== 'string' || typeof jobId !== 'string' || !JOB_ID.test(jobId)) return false
  const m = ITEM_ID.exec(id)
  return !!m && m[1] === jobId
}

/** `child` resolved, when it lies inside `dir` (never `dir` itself); otherwise null. */
export function insideDir(dir: string, child: string): string | null {
  const full = resolve(dir, child)
  const rel = relative(resolve(dir), full)
  if (!rel || rel.startsWith('..') || isAbsolute(rel)) return null
  return full
}

const errCode = (e: unknown): string | undefined => (e as { code?: string } | null)?.code

/**
 * Creates `dest` with `data` only if no file of that name exists; false when one does. Never replaces or removes a
 * file it did not create: the data goes to a temp file first, which is then hard-linked to `dest` (fails if dest
 * exists). Folders without hard links (exFAT, some network shares) get an exclusive copy instead.
 */
export async function createExclusive(dest: string, data: Uint8Array | string): Promise<boolean> {
  await mkdir(dirname(dest), { recursive: true })
  const tmp = `${dest}.${process.pid}.${++tmpCounter}.tmp`
  await writeFile(tmp, data, { flag: 'wx' })
  try {
    try {
      await link(tmp, dest)
      return true
    } catch (e) {
      if (errCode(e) === 'EEXIST') return false
    }
    try {
      await copyFile(tmp, dest, constants.COPYFILE_EXCL)
      return true
    } catch (e) {
      if (errCode(e) === 'EEXIST') return false
      throw e
    }
  } finally {
    await rm(tmp, { force: true }).catch(() => undefined)
  }
}

const p2 = (n: number): string => String(n).padStart(2, '0')

/** YYYY-MM-DD in local time. */
export function dateFolder(ms: number): string {
  const d = new Date(ms)
  return `${d.getFullYear()}-${p2(d.getMonth() + 1)}-${p2(d.getDate())}`
}

/** HHMMSS in local time. */
export function timePrefix(ms: number): string {
  const d = new Date(ms)
  return `${p2(d.getHours())}${p2(d.getMinutes())}${p2(d.getSeconds())}`
}

export function safeName(s: string): string {
  return s.replace(/[^A-Za-z0-9._-]+/g, '-').replace(/^-+|-+$/g, '') || 'x'
}

/** A file stem that no picture or settings file in `dir` uses yet: base, base_2, base_3, ... */
export function uniqueStem(dir: string, base: string): string {
  const taken = (stem: string): boolean =>
    existsSync(join(dir, `${stem}.json`)) || PICTURE_EXTS.some((e) => existsSync(join(dir, `${stem}.${e}`)))
  if (!taken(base)) return base
  for (let n = 2; ; n++) if (!taken(`${base}_${n}`)) return `${base}_${n}`
}

let tmpCounter = 0

/** Writes to a temp file next to the target, then renames over it. */
export async function writeAtomic(path: string, data: Uint8Array | string): Promise<void> {
  await mkdir(dirname(path), { recursive: true })
  const tmp = `${path}.${process.pid}.${++tmpCounter}.tmp`
  try {
    await writeFile(tmp, data)
    await rename(tmp, path)
  } catch (e) {
    await rm(tmp, { force: true }).catch(() => undefined)
    throw e
  }
}

/** The picture that sits next to a settings file (same stem), preferring the extension the file recorded. */
export function pictureForSidecar(sidecarPath: string, preferredExt?: string): string | null {
  const stem = sidecarPath.replace(/\.json$/i, '')
  const exts = preferredExt ? [preferredExt, ...PICTURE_EXTS.filter((e) => e !== preferredExt)] : [...PICTURE_EXTS]
  for (const e of exts) if (existsSync(`${stem}.${e}`)) return `${stem}.${e}`
  return null
}

export function sidecarForPicture(picturePath: string): string {
  return picturePath.replace(/\.[^./\\]+$/, '') + '.json'
}

export function extOf(path: string): string {
  const m = /\.([A-Za-z0-9]+)$/.exec(path)
  return m ? m[1].toLowerCase() : ''
}

/** Width and height from a PNG (IHDR), JPEG (SOF) or WebP header; 0x0 when unreadable. */
export function imageSize(b: Uint8Array): { width: number; height: number } {
  const none = { width: 0, height: 0 }
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength)
  if (b.length >= 24 && b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47) {
    return { width: dv.getUint32(16), height: dv.getUint32(20) }
  }
  if (b.length > 4 && b[0] === 0xff && b[1] === 0xd8) {
    let i = 2
    while (i + 9 < b.length) {
      if (b[i] !== 0xff) {
        i++
        continue
      }
      const marker = b[i + 1]
      if (marker === 0xff) {
        i++
        continue
      }
      if (marker === 0xd8 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) {
        i += 2
        continue
      }
      const len = dv.getUint16(i + 2)
      const isSof = marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc
      if (isSof) return { height: dv.getUint16(i + 5), width: dv.getUint16(i + 7) }
      i += 2 + len
    }
    return none
  }
  const tag = (o: number): string => String.fromCharCode(b[o], b[o + 1], b[o + 2], b[o + 3])
  if (b.length >= 30 && tag(0) === 'RIFF' && tag(8) === 'WEBP') {
    const kind = tag(12)
    if (kind === 'VP8X') {
      return { width: 1 + (b[24] | (b[25] << 8) | (b[26] << 16)), height: 1 + (b[27] | (b[28] << 8) | (b[29] << 16)) }
    }
    if (kind === 'VP8L') {
      const bits = dv.getUint32(21, true)
      return { width: 1 + (bits & 0x3fff), height: 1 + ((bits >> 14) & 0x3fff) }
    }
    if (kind === 'VP8 ') return { width: dv.getUint16(26, true) & 0x3fff, height: dv.getUint16(28, true) & 0x3fff }
  }
  return none
}
