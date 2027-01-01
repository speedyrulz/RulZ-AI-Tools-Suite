// Reading and writing the app's own small files. A virus scanner or the search index often holds a file for a moment on
// Windows, so renames and deletes are tried again.
import { randomBytes } from 'node:crypto'
import { copyFileSync, promises as fs, readdirSync, readFileSync, rmSync } from 'node:fs'
import { basename, dirname, isAbsolute, join, relative, sep } from 'node:path'
import { codeOf } from './errors'

const LOCKED = /^(EBUSY|EPERM|EACCES)$/
const wait = (ms: number): Promise<void> => new Promise((done) => setTimeout(done, ms))

export async function retryOnLock<T>(run: () => Promise<T>, attempts = 10, delayMs = 200): Promise<T> {
  for (let left = attempts - 1; ; left--) {
    try {
      return await run()
    } catch (e) {
      if (left <= 0 || !LOCKED.test(codeOf(e))) throw e
      await wait(delayMs)
    }
  }
}

export const move = (from: string, to: string, attempts?: number): Promise<void> => retryOnLock(() => fs.rename(from, to), attempts)

export const removeAll = (path: string): Promise<void> => fs.rm(path, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 })

export const isFile = (path: string): Promise<boolean> =>
  fs.stat(path).then(
    (s) => s.isFile(),
    () => false
  )

export const isFolder = (path: string): Promise<boolean> =>
  fs.stat(path).then(
    (s) => s.isDirectory(),
    () => false
  )

/** Whether writeAtomic left this behind when the PC went down while it wrote `file`. */
export const isHalfOf = (name: string, file: string): boolean => name.startsWith(`.${file}.`) && /^[0-9a-f]+\.new$/.test(name.slice(file.length + 2))

/** Whole or not at all: written beside the file first. `mode`: who may read it, where the system goes by that. */
export async function writeAtomic(file: string, data: string | Uint8Array, mode?: number): Promise<void> {
  await fs.mkdir(dirname(file), { recursive: true })
  const temp = join(dirname(file), `.${basename(file)}.${randomBytes(4).toString('hex')}.new`)
  try {
    await fs.writeFile(temp, data, { flush: true, mode })
    await move(temp, file)
  } catch (e) {
    await fs.rm(temp, { force: true }).catch(() => undefined)
    throw e
  }
}

/** One JSON file of the app. Writes run one after the other, so the last one wins. One that a newer one overtook while it waited is
 * not written: every write goes through to the disk, which takes long on a slow one. */
export class JsonFile {
  private newest: string | null = null
  private last: Promise<void> = Promise.resolve()
  /** What was in the file could not be read. */
  damaged = false

  constructor(readonly path: string) {}

  /** null when there is none. A file that cannot be read as JSON is kept beside it as .bak. */
  read(): unknown {
    let text: string
    try {
      text = readFileSync(this.path, 'utf8')
    } catch (e) {
      this.damaged ||= (e as NodeJS.ErrnoException).code !== 'ENOENT'
      return null
    }
    try {
      return JSON.parse(text.replace(/^\uFEFF/, '')) as unknown
    } catch {
      this.keepDamaged()
      return null
    }
  }

  /** Everything of this kind that the kept .bak still names, in this session and in later ones. null: it is there and cannot be read.
   *  UTF-16, as an editor may have saved it, is the same text with a zero in every letter. */
  inBackup(pattern: RegExp): string[] | null {
    try {
      return readFileSync(`${this.path}.bak`, 'latin1').replaceAll('\0', '').match(pattern) ?? []
    } catch (e) {
      return codeOf(e) === 'ENOENT' ? [] : null
    }
  }

  private isHalf(name: string): boolean {
    return isHalfOf(name, basename(this.path))
  }

  /** Deletes what a crash left half written. Only for the start, when nothing is being written. */
  dropHalves(): void {
    try {
      for (const name of readdirSync(dirname(this.path))) if (this.isHalf(name)) rmSync(join(dirname(this.path), name), { force: true })
    } catch {
      /* the next start tries again */
    }
  }

  keepDamaged(): void {
    this.damaged = true
    try {
      copyFileSync(this.path, `${this.path}.bak`)
    } catch {
      /* it stays where it is until the next write */
    }
  }

  write(value: unknown): Promise<void> {
    this.newest = `${JSON.stringify(value, null, 2)}\n`
    const mine = this.last.then(async () => {
      const text = this.newest
      if (text === null) return // an earlier turn wrote it already
      this.newest = null
      try {
        await writeAtomic(this.path, text)
      } catch (e) {
        this.newest ??= text // whoever waits for the next turn hears of it, or gets it written
        throw e
      }
    })
    this.last = mine.catch(() => undefined)
    return mine
  }

  /** Writes it and deletes what damage or a crash left of older ones beside it, for what has to be gone for good. */
  wipe(value: unknown): Promise<void> {
    const [folder, name] = [dirname(this.path), basename(this.path)]
    const mine = this.write(value).then(async () => {
      const old = (await fs.readdir(folder)).filter((f) => f === `${name}.bak` || this.isHalf(f))
      for (const f of old) await removeAll(join(folder, f))
      this.damaged = false
    })
    this.last = mine.catch(() => undefined) // the next write waits: its own half file must not be taken for an old one
    return mine
  }

  /** What is in memory is all there is: nothing was damaged, and the last write worked. */
  get sure(): boolean {
    return !this.damaged && this.newest === null
  }

  /** Everything asked for so far is on the disk, or could not be written. */
  idle(): Promise<void> {
    return this.last
  }
}

export const isRecord = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v)

/** A full path: on Windows with its drive or server, elsewhere from the root. A server can have dots in its name or be a number, but
 *  \\.\ and \\?\ lead to devices. */
export function isFullPath(path: unknown, platform: string = process.platform): path is string {
  if (typeof path !== 'string' || path.length > 32_000 || path.includes('\0')) return false
  return platform === 'win32' ? /^([A-Za-z]:[\\/]|\\\\(?!\.+[\\/])[^\\/?]+[\\/][^\\/])/.test(path) : path.startsWith('/')
}

/** True for the folder itself and for everything in it. */
export function isAtOrInside(path: string, folder: string): boolean {
  const way = relative(folder, path)
  return way === '' || (way !== '..' && !way.startsWith(`..${sep}`) && !isAbsolute(way))
}

/** Free bytes on the drive of a path that may not exist yet; null when Windows does not say. */
export async function freeBytes(path: string): Promise<number | null> {
  for (let at = path; ; at = dirname(at)) {
    try {
      const s = await fs.statfs(at)
      return s.bavail * s.bsize
    } catch {
      if (dirname(at) === at) return null
    }
  }
}
