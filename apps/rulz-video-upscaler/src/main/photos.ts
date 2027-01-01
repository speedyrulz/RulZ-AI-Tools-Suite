// The photos of the boxes, of TaoMate and of the remembered people and things. Each is copied into the app's data folder under its checksum, so a box keeps its photo when the
// person moves or deletes the file.
import { createHash } from 'node:crypto'
import { promises as fs } from 'node:fs'
import { basename, extname, join } from 'node:path'
import type { Photo } from '@shared/types'
import { codeOf, fileProblem, UserError } from './errors'
import { isFile, isHalfOf, removeAll, retryOnLock, writeAtomic } from './files'
import type { MediaFiles } from './media'
import { withoutNotes } from './photoNotes'

export const PHOTO_TYPES = ['png', 'jpg', 'jpeg', 'webp', 'bmp']
const MAX_BYTES = 40 * 1024 * 1024
const ID = /^[0-9a-f]{64}\.(png|jpg|jpeg|webp|bmp)$/
/** Every id of a photo in a text. */
export const PHOTO_IDS = /[0-9a-f]{64}\.(?:png|jpg|jpeg|webp|bmp)/g

/** Whether the first bytes are those of a picture, whatever its name says. */
export function isPicture(data: Buffer): boolean {
  const starts = (...bytes: number[]): boolean => bytes.every((b, i) => data[i] === b)
  return starts(0x89, 0x50, 0x4e, 0x47) || starts(0xff, 0xd8, 0xff) || starts(0x42, 0x4d) || (data.toString('latin1', 0, 4) === 'RIFF' && data.toString('latin1', 8, 12) === 'WEBP')
}

/** The name a photo is kept under. */
export const photoId = (data: Buffer, type: string): string => `${createHash('sha256').update(data).digest('hex')}.${type}`

export class Photos {
  /** Photos that were deleted for good. Nobody gets one while its file still waits for a program that holds it. */
  private readonly gone = new Set<string>()
  /** The clean-up at the start. A photo that comes meanwhile waits for it, or it would go as one that nobody uses. */
  private tidying: Promise<unknown> = Promise.resolve()

  constructor(
    private readonly folder: string,
    private readonly media: Pick<MediaFiles, 'add' | 'drop'>
  ) {}

  /** Copies the file. Throws a sentence. */
  async add(path: string): Promise<Photo> {
    const name = basename(path)
    const type = extname(path).slice(1).toLowerCase()
    if (!PHOTO_TYPES.includes(type)) throw new UserError(`${name} is not a picture the app can use. Choose a PNG, JPG, WEBP or BMP file.`)
    let data: Buffer
    try {
      if ((await fs.stat(path)).size > MAX_BYTES) throw new UserError(`${name} is larger than 40 MB. Save a smaller copy and choose that one.`)
      data = await fs.readFile(path)
    } catch (e) {
      throw e instanceof UserError ? e : new UserError(fileProblem(e, `${name} could not be read`))
    }
    return this.addData(data, type, name)
  }

  /** Keeps a photo under its checksum, which is always made here. */
  async addData(data: Buffer, type: string, name: string): Promise<Photo> {
    if (!PHOTO_TYPES.includes(type) || !isPicture(data)) throw new UserError(`${name} is damaged or not a picture. Choose another file.`)
    if (data.length > MAX_BYTES) throw new UserError(`${name} is larger than 40 MB. Save a smaller copy and choose that one.`)
    await this.tidying
    const id = photoId(data, type)
    this.gone.delete(id)
    if (!(await isFile(join(this.folder, id)))) {
      await writeAtomic(join(this.folder, id), data).catch((e) => {
        throw new UserError(fileProblem(e, `${name} could not be copied`))
      })
    }
    return this.photo(id, name)
  }

  /** The kept photo, or null when there is none with this id. */
  async find(id: unknown, name: unknown): Promise<Photo | null> {
    if (typeof id !== 'string' || !ID.test(id) || this.gone.has(id) || !(await isFile(join(this.folder, id)))) return null
    return this.photo(id, typeof name === 'string' ? name.slice(0, 200) : '')
  }

  /** The bytes of a kept photo, or null when it is gone. Rejects when it is there and cannot be read: that is no reason to go on
   *  without it. */
  async read(id: string): Promise<Buffer | null> {
    if (!ID.test(id)) return null
    return retryOnLock(() => fs.readFile(join(this.folder, id))).catch((e) => {
      if (codeOf(e) === 'ENOENT') return null
      throw e
    })
  }

  /** The ids of every kept copy of this photo, its own first. A copy has another checksum when it came back through a project file,
   *  which holds no notes, and another id when its file had another ending. */
  async copiesOf(id: string): Promise<string[]> {
    const look = async (one: string): Promise<string | null> => {
      const data = await this.read(one)
      return data && createHash('sha256').update(withoutNotes(data) ?? data).digest('hex')
    }
    try {
      const picture = await look(id)
      const same = [id]
      for (const other of picture ? await this.names() : []) if (ID.test(other) && other !== id && (await look(other)) === picture) same.push(other)
      return same
    } catch (e) {
      throw new UserError(`${fileProblem(e, 'The photos could not be compared')} Nothing was removed. Try again.`)
    }
  }

  private names(): Promise<string[]> {
    return fs.readdir(this.folder).catch(() => [])
  }

  /** The full path, for the engine. */
  path(id: string): string {
    return join(this.folder, id)
  }

  /** Deletes one at once, with what a crash left of it half written. From this call on nobody gets it any more. */
  async remove(id: string): Promise<void> {
    if (!ID.test(id)) return
    this.gone.add(id)
    const halves = (await this.names()).filter((name) => isHalfOf(name, id))
    await Promise.all([id, ...halves].map((name) => retryOnLock(() => fs.rm(join(this.folder, name), { force: true })))).catch((e) => {
      throw new UserError(`${fileProblem(e, 'The photo is not used any more, but it could not be deleted yet')} The app tries again when you close it.`)
    })
  }

  /** Deletes all of them and ends their addresses. */
  async clear(): Promise<void> {
    this.media.drop('photos')
    await removeAll(this.folder)
  }

  /** Deletes the photos nothing uses, and half-written ones. null: nobody knows what is used, so no whole one goes. */
  tidy(used: ReadonlySet<string> | null): Promise<void> {
    const work = this.deleteAllBut(used)
    this.tidying = work
    return work
  }

  private async deleteAllBut(used: ReadonlySet<string> | null): Promise<void> {
    for (const name of await this.names()) {
      const unused = ID.test(name) ? used && !used.has(name) : isHalfOf(name, name.slice(1).split('.', 2).join('.'))
      if (unused) await fs.rm(join(this.folder, name), { force: true }).catch(() => undefined)
    }
  }

  private photo(id: string, name: string): Photo {
    return { id, name, url: this.media.add(join(this.folder, id), 'photos', true) ?? '' }
  }
}
