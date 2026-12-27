// The input store: pictures and masks an edit reads, kept as '<libraryDir>/Inputs/<sha256>.png' (+ '<sha256>.json'),
// and the clips an extension goes on from, kept as '<sha256>.mp4' (+ '<sha256>.json') beside them.
// Content-addressed, outside 'Library/' (the gallery index never sees it), and never deleted by Studio.
import { createHash, randomBytes } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { copyFile, mkdir, readdir, readFile, rename, rm, stat, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { CLIP_REF_RE, INPUT_MAX_SIDE, INPUT_REF_RE, type ClipInfo, type ClipRef, type InputInfo, type InputRef, type StudioSettings } from '@shared/types'
import type { InputStore } from './contracts'
import { readMp4Facts } from './workflows/mp4'

export const INPUT_MAX_BYTES = 256 * 1024 * 1024
/** A ComfyUI server takes uploads of up to 100 MiB (its --max-upload-size, form included), so a longer clip could never
 *  be sent. */
export const CLIP_MAX_BYTES = 99 * 1024 * 1024
const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]

export interface InputStoreOptions {
  getSettings: () => StudioSettings
  /** Size of a decodable picture, or null when the bytes are not a picture. */
  decodeImage: (bytes: Uint8Array) => { width: number; height: number } | null
  /** Re-encodes a picture (PNG or JPEG) as PNG, or null when it cannot be read. */
  toPng: (bytes: Uint8Array) => Uint8Array | null
  /** Told about a failed copy to a new library folder (default: console.error). */
  onCopyError?: (message: string) => void
  /** Folder for 'inputs-folders.json' (earlier library folders). Without it the list lives in memory only. */
  appDataDir?: string
}

export type CopyingInputStore = InputStore & {
  /** Resolves when the copies started so far are done (never rejects). */
  whenCopied(): Promise<void>
  /** Call right after the library folder setting changed: starts the copy now. */
  libraryChanged(): void
}

function isPng(b: Uint8Array): boolean {
  return b.length >= 8 && PNG_SIGNATURE.every((v, i) => b[i] === v)
}

/** The size a PNG claims in its IHDR chunk (right after the signature), read without decoding; null when the
 *  bytes have no IHDR there. */
export function pngHeaderSize(b: Uint8Array): { width: number; height: number } | null {
  if (b.length < 24 || b[12] !== 0x49 || b[13] !== 0x48 || b[14] !== 0x44 || b[15] !== 0x52) return null
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength)
  return { width: dv.getUint32(16), height: dv.getUint32(20) }
}

function isJpeg(b: Uint8Array): boolean {
  return b.length >= 3 && b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff
}

/** The file stem of a valid reference ('input:<64 hex>' -> the 64 hex), or null. Never builds a path from other text. */
function stemOf(ref: unknown): string | null {
  if (typeof ref !== 'string' || !INPUT_REF_RE.test(ref)) return null
  return ref.slice('input:'.length)
}

/** The file stem of a valid clip reference ('clip:<64 hex>' -> the 64 hex), or null. */
function clipStemOf(ref: unknown): string | null {
  if (typeof ref !== 'string' || !CLIP_REF_RE.test(ref)) return null
  return ref.slice('clip:'.length)
}

/** An .mp4 starts with an 'ftyp' box (its size, then the four letters). */
function isMp4(b: Uint8Array): boolean {
  return b.length >= 12 && b[4] === 0x66 && b[5] === 0x74 && b[6] === 0x79 && b[7] === 0x70
}

/** The sha in 'studio-media://input/<sha>' as a reference, or null for any other address. */
export function inputRefFromMediaUrl(url: URL): InputRef | null {
  if (url.hostname !== 'input' || url.username || url.password || url.port || url.hash || url.search) return null
  const sha = url.pathname.replace(/^\//, '')
  return /^[0-9a-f]{64}$/.test(sha) ? `input:${sha}` : null
}

/** The sha in 'studio-media://clip/<sha>' as a clip reference, or null for any other address. */
export function clipRefFromMediaUrl(url: URL): ClipRef | null {
  if (url.hostname !== 'clip' || url.username || url.password || url.port || url.hash || url.search) return null
  const sha = url.pathname.replace(/^\//, '')
  return /^[0-9a-f]{64}$/.test(sha) ? `clip:${sha}` : null
}

export function createInputStore(opts: InputStoreOptions): CopyingInputStore {
  // Library folders used earlier, newest first. When the folder changes, the old Inputs are copied (never moved) to the
  // new one in the background; until a picture has been copied it is still found in the old folder. The list is kept in
  // '<appDataDir>/inputs-folders.json', so a restart before the copy finished still finds the files and resumes the
  // copy; a folder leaves the list once a copy from it completed with nothing missing.
  let seen = opts.getSettings().libraryDir
  let previous: string[] = []
  let copying: Promise<void> = Promise.resolve()
  const listFile = opts.appDataDir ? join(opts.appDataDir, 'inputs-folders.json') : null

  const saveList = (): void => {
    if (!listFile) return
    const tmp = `${listFile}.${randomBytes(6).toString('hex')}.tmp`
    try {
      mkdirSync(dirname(listFile), { recursive: true })
      writeFileSync(tmp, JSON.stringify({ folders: previous }), 'utf8')
      renameSync(tmp, listFile)
    } catch (e) {
      try {
        rmSync(tmp, { force: true })
      } catch {
        /* nothing to clean */
      }
      report(`The list of earlier library folders could not be saved: ${e instanceof Error ? e.message : String(e)}`)
    }
  }
  function report(msg: string): void {
    if (opts.onCopyError) opts.onCopyError(msg)
    else console.error(msg)
  }

  /** Copies each picture or clip with its description as a pair (the file first, so a description never lacks its
   *  file), skipping pairs already there. True when nothing is left to copy. */
  const copyInputs = async (from: string, to: string): Promise<boolean> => {
    const put = async (src: string, dest: string): Promise<void> => {
      if (existsSync(dest)) return
      const tmp = `${dest}.${randomBytes(6).toString('hex')}.tmp`
      try {
        await copyFile(src, tmp)
        await rename(tmp, dest)
      } catch (e) {
        await rm(tmp, { force: true }).catch(() => undefined)
        throw e
      }
    }
    let names: Set<string>
    try {
      names = new Set(await readdir(from))
    } catch (e) {
      if ((e as NodeJS.ErrnoException)?.code === 'ENOENT') return true // nothing stored there
      report(`Stored pictures could not be copied to the new library folder: ${e instanceof Error ? e.message : String(e)}`)
      return false
    }
    try {
      await mkdir(to, { recursive: true })
      for (const n of names) {
        const m = /^([0-9a-f]{64})\.(?:png|mp4)$/.exec(n)
        if (!m) continue
        await put(join(from, n), join(to, n))
        if (names.has(`${m[1]}.json`)) await put(join(from, `${m[1]}.json`), join(to, `${m[1]}.json`))
      }
      return true
    } catch (e) {
      report(`Stored pictures could not be copied to the new library folder: ${e instanceof Error ? e.message : String(e)}`)
      return false
    }
  }

  const scheduleCopy = (oldLibrary: string): void => {
    copying = copying.then(async () => {
      const cur = seen
      if (oldLibrary === cur) return
      const ok = await copyInputs(join(oldLibrary, 'Inputs'), join(cur, 'Inputs'))
      // only drop the folder if the library did not move again meanwhile and everything arrived
      if (ok && cur === seen) {
        previous = previous.filter((d) => d !== oldLibrary)
        saveList()
      }
    })
  }

  try {
    if (listFile && existsSync(listFile)) {
      const j = JSON.parse(readFileSync(listFile, 'utf8')) as { folders?: unknown }
      if (Array.isArray(j.folders)) previous = j.folders.filter((d): d is string => typeof d === 'string' && d !== '' && d !== seen)
    }
  } catch {
    /* an unreadable list is the same as none */
  }
  for (const d of [...previous]) scheduleCopy(d)

  /** Notices a changed library folder. Called at the start of every operation. */
  const follow = (): string => {
    const cur = opts.getSettings().libraryDir
    if (cur !== seen) {
      const old = seen
      seen = cur
      previous = previous.filter((d) => d !== cur && d !== old)
      previous.unshift(old)
      saveList()
      for (const d of [...previous]) scheduleCopy(d)
    }
    return join(cur, 'Inputs')
  }
  const dir = (): string => follow()

  /** `png` holds the file of the stem: the picture, or for a clip (ext 'mp4') the .mp4. */
  const filePaths = (stem: string, ext: 'png' | 'mp4' = 'png'): { png: string; json: string } => ({
    png: join(dir(), `${stem}.${ext}`),
    json: join(dir(), `${stem}.json`)
  })

  /** Where a stored picture (or clip) is now: the current folder when it has the file and its description, else an
   *  earlier folder that has both (the copy has not reached it yet). */
  const locate = (stem: string, ext: 'png' | 'mp4' = 'png'): { png: string; json: string } => {
    const cur = filePaths(stem, ext)
    if (existsSync(cur.png) && existsSync(cur.json)) return cur
    for (const d of previous) {
      const p = { png: join(d, 'Inputs', `${stem}.${ext}`), json: join(d, 'Inputs', `${stem}.json`) }
      if (existsSync(p.png) && existsSync(p.json)) return p
    }
    return cur
  }

  const writeAtomic = async (target: string, data: Uint8Array | string): Promise<void> => {
    const tmp = `${target}.${randomBytes(6).toString('hex')}.tmp`
    try {
      await writeFile(tmp, data)
      await rename(tmp, target)
    } catch (e) {
      await rm(tmp, { force: true }).catch(() => undefined)
      throw e
    }
  }

  /** Whether the file is there with exactly these bytes. A damaged one (cut off by a power loss, say) sits under the
   *  right name all the same: it is written again instead of being sent to a server for ever. */
  const holds = async (file: string, bytes: Uint8Array): Promise<boolean> => {
    try {
      if ((await stat(file)).size !== bytes.length) return false
      return (await readFile(file)).equals(bytes)
    } catch {
      return false
    }
  }

  const readMeta = (stem: string): { kind: InputInfo['kind']; width: number; height: number } | null => {
    try {
      const m = JSON.parse(readFileSync(locate(stem).json, 'utf8')) as Record<string, unknown>
      if ((m.kind !== 'image' && m.kind !== 'mask') || !Number.isInteger(m.width) || !Number.isInteger(m.height)) return null
      return { kind: m.kind, width: m.width as number, height: m.height as number }
    } catch {
      return null
    }
  }

  const readClipMeta = (stem: string): Omit<ClipInfo, 'ref' | 'bytes'> | null => {
    try {
      const m = JSON.parse(readFileSync(locate(stem, 'mp4').json, 'utf8')) as Record<string, unknown>
      if (m.kind !== 'clip') return null
      const { width, height, frames, joins } = m
      if (!Number.isInteger(width) || !Number.isInteger(height) || !Number.isInteger(frames)) return null
      if ((width as number) <= 0 || (height as number) <= 0 || (frames as number) <= 0) return null
      if (!Array.isArray(joins) || !joins.every((j) => Number.isInteger(j) && j > 0)) return null
      return { width: width as number, height: height as number, frames: frames as number, joins: joins as number[] }
    } catch {
      return null
    }
  }

  const clipInfoOf = (stem: string): ClipInfo | null => {
    const meta = readClipMeta(stem)
    if (!meta) return null
    try {
      const st = statSync(locate(stem, 'mp4').png)
      if (!st.isFile()) return null
      return { ref: `clip:${stem}`, ...meta, bytes: st.size }
    } catch {
      return null
    }
  }

  const infoOf = (stem: string, kind?: InputInfo['kind']): InputInfo | null => {
    const meta = readMeta(stem)
    if (!meta) return null
    try {
      const st = statSync(locate(stem).png)
      if (!st.isFile()) return null
      return { ref: `input:${stem}`, kind: kind ?? meta.kind, width: meta.width, height: meta.height, bytes: st.size }
    } catch {
      return null
    }
  }

  const store: CopyingInputStore = {
    whenCopied: () => copying,
    libraryChanged: () => void follow(),

    async add(png, kind) {
      if (kind !== 'image' && kind !== 'mask') throw new Error('The input kind must be image or mask.')
      if (!(png instanceof Uint8Array)) throw new Error('The picture must be PNG bytes.')
      if (png.length > INPUT_MAX_BYTES) throw new Error('That picture file is too big (over 256 MiB).')
      if (!isPng(png)) throw new Error('That is not a PNG picture.')
      // Checked before decoding, so a small file that claims a huge size never makes the decoder allocate for it.
      const claimed = pngHeaderSize(png)
      if (claimed) {
        if (!(claimed.width > 0) || !(claimed.height > 0)) throw new Error('That picture could not be read.')
        if (claimed.width > INPUT_MAX_SIDE || claimed.height > INPUT_MAX_SIDE) {
          throw new Error(`That picture is too large: the longest side may be ${INPUT_MAX_SIDE} px.`)
        }
      }
      const size = opts.decodeImage(png)
      if (!size || !(size.width > 0) || !(size.height > 0)) throw new Error('That picture could not be read.')
      if (size.width > INPUT_MAX_SIDE || size.height > INPUT_MAX_SIDE) {
        throw new Error(`That picture is too large: the longest side may be ${INPUT_MAX_SIDE} px.`)
      }
      const stem = createHash('sha256').update(png).digest('hex')
      const p = filePaths(stem)
      await mkdir(dir(), { recursive: true })
      // an existing PNG with the same content is kept as it is
      if (!(await holds(p.png, png))) await writeAtomic(p.png, png)
      let meta = readMeta(stem)
      if (!meta) {
        meta = { kind, width: size.width, height: size.height }
        await writeAtomic(p.json, JSON.stringify(meta))
      }
      const st = await stat(p.png)
      return { ref: `input:${stem}`, kind, width: meta.width, height: meta.height, bytes: st.size }
    },

    async addFile(path, kind) {
      if (typeof path !== 'string' || path === '') throw new Error('The picture file is missing.')
      const st = await stat(path)
      if (!st.isFile()) throw new Error('That is not a file.')
      if (st.size > INPUT_MAX_BYTES) throw new Error('That picture file is too big (over 256 MiB).')
      const bytes = new Uint8Array(await readFile(path))
      if (isPng(bytes)) return store.add(bytes, kind)
      if (!isJpeg(bytes)) throw new Error('Only PNG and JPEG pictures can be used.')
      const png = opts.toPng(bytes)
      if (!png) throw new Error('That picture could not be read.')
      return store.add(png, kind)
    },

    async addClip(path, joins) {
      if (typeof path !== 'string' || path === '') throw new Error('The clip file is missing.')
      const st = await stat(path)
      if (!st.isFile()) throw new Error('That is not a file.')
      if (st.size > CLIP_MAX_BYTES) throw new Error('This clip cannot be extended: its file is over 99 MiB, more than a ComfyUI server takes.')
      const bytes = new Uint8Array(await readFile(path))
      if (!isMp4(bytes)) throw new Error('That is not an mp4 clip.')
      // The frame count comes from the file's own index. Its frame rate is never checked: a joined clip reads 24.003.
      const { width, height, frames } = readMp4Facts(bytes)
      if (!width || !height || !frames) throw new Error('That clip could not be read.')
      if (width > INPUT_MAX_SIDE || height > INPUT_MAX_SIDE) {
        throw new Error(`That clip is too large: the longest side may be ${INPUT_MAX_SIDE} px.`)
      }
      if (!Array.isArray(joins) || !joins.every((j, i) => Number.isInteger(j) && j > 0 && j <= frames && (i === 0 || j > joins[i - 1]))) {
        throw new Error('The places where the clip was joined are not valid.')
      }
      const stem = createHash('sha256').update(bytes).digest('hex')
      const p = filePaths(stem, 'mp4')
      await mkdir(dir(), { recursive: true })
      // an existing file with the same content is kept as it is
      if (!(await holds(p.png, bytes))) await writeAtomic(p.png, bytes)
      let meta = readClipMeta(stem)
      if (!meta || meta.joins.length !== joins.length || meta.joins.some((j, i) => j !== joins[i])) {
        meta = { width, height, frames, joins: [...joins] }
        await writeAtomic(p.json, JSON.stringify({ kind: 'clip', ...meta }))
      }
      const size = await stat(p.png)
      return { ref: `clip:${stem}`, ...meta, bytes: size.size }
    },

    clipInfo(ref) {
      const stem = clipStemOf(ref)
      return stem ? clipInfoOf(stem) : null
    },

    info(ref) {
      const stem = stemOf(ref)
      return stem ? infoOf(stem) : null
    },

    path(ref) {
      const stem = stemOf(ref)
      const clipStem = stem ? null : clipStemOf(ref)
      if (!stem && !clipStem) return null
      // the clip's description must be a clip's, and a picture's a picture's: one never opens the other's file
      if (clipStem && !readClipMeta(clipStem)) return null
      const p = locate((stem ?? clipStem) as string, stem ? 'png' : 'mp4').png
      return existsSync(p) ? p : null
    },

    async read(ref) {
      const p = store.path(ref)
      if (!p) return null
      try {
        return new Uint8Array(await readFile(p))
      } catch (e) {
        // only a missing file is gone: one that is locked for a moment is there, and the caller tries again
        if ((e as { code?: string } | null)?.code === 'ENOENT') return null
        throw e
      }
    }
  }
  return store
}
