// The remembered people and things, in people.json: a name, a few words and a photo, kept only when the person asked for it. Using
// one copies it, so nothing here changes a project. The app never recognizes anyone: the person says who is who.
import { randomBytes } from 'node:crypto'
import { MAX_KNOWN, type Known, type Photo } from '@shared/types'
import { fileProblem, UserError } from './errors'
import { isRecord, JsonFile } from './files'
import { PHOTO_IDS } from './photos'
import type { FindPhoto } from './projects'

/** An entry as it is kept: without the address of its photo, which only counts until the app is closed. */
type Kept = Omit<Known, 'photo'> & { photo: Pick<Photo, 'id' | 'name'> | null }

const text = (v: unknown, max: number): string => (typeof v === 'string' ? v.trim().slice(0, max) : '')

function cleanKept(v: unknown): Kept[] {
  if (!isRecord(v) || typeof v.id !== 'string' || !/^[\w-]{1,64}$/.test(v.id)) return []
  const photo = isRecord(v.photo) && typeof v.photo.id === 'string' ? { id: v.photo.id, name: typeof v.photo.name === 'string' ? v.photo.name : '' } : null
  return [{ id: v.id, kind: v.kind === 'thing' ? 'thing' : 'person', name: text(v.name, 80), text: text(v.text, 2000), photo, added: typeof v.added === 'number' ? v.added : 0 }]
}

export class People {
  private readonly file: JsonFile
  private list: Kept[]

  constructor(path: string, private readonly findPhoto: FindPhoto) {
    this.file = new JsonFile(path)
    this.file.dropHalves()
    const read = this.file.read()
    // Something else in the file is damage too: its photos must not be tidied away.
    if (read !== null && (!isRecord(read) || !Array.isArray(read.known))) this.file.keepDamaged()
    this.list = (isRecord(read) && Array.isArray(read.known) ? read.known : []).flatMap(cleanKept)
  }

  /** By name. One whose photo is gone stays, so that it can be forgotten. */
  async view(): Promise<Known[]> {
    const list = await Promise.all(this.list.map(async (k) => ({ ...k, photo: k.photo && (await this.findPhoto(k.photo.id, k.photo.name)) })))
    return list.sort((a, b) => a.name.localeCompare(b.name) || a.added - b.added)
  }

  get(id: unknown): Kept {
    const found = this.list.find((k) => k.id === id)
    if (!found) throw new UserError('This entry is not in the list any more.')
    return found
  }

  /** `agreed`: the person on the photo said yes. It is asked and not kept: it is a reminder, not a proof. `replace`: the entry to
   *  put it in the place of. */
  async remember(given: unknown, agreed: boolean, replace: string | null): Promise<void> {
    const v = isRecord(given) ? given : {}
    const kind = v.kind === 'thing' ? 'thing' : 'person'
    const [name, words] = [text(v.name, 80), text(v.text, 2000)]
    const photo = isRecord(v.photo) ? await this.findPhoto(v.photo.id, v.photo.name) : null
    if (v.photo && !photo) throw new UserError('The photo is not there any more. Add it to the box again first.')
    if (!name) throw new UserError('Give it a name first.')
    if (!words && !photo) throw new UserError('Add a few words or a photo first.')
    if (kind === 'person' && photo && !agreed) throw new UserError('Say first that this person agreed.')
    const rest = this.list.filter((k) => k.id !== replace)
    if (rest.length >= MAX_KNOWN) throw new UserError(`${MAX_KNOWN} people and things are remembered already. Forget one first.`)
    await this.change([...rest, { id: randomBytes(8).toString('hex'), kind, name, text: words, photo: photo && { id: photo.id, name: photo.name }, added: Date.now() }], 'The entry could not be saved')
  }

  /** Counts at once; rejects when it could not be written, and then the entry is back. */
  forget(id: string): Promise<void> {
    return this.change(this.list.filter((k) => k.id !== id), 'The entry could not be removed')
  }

  clear(): Promise<void> {
    this.list = []
    return this.file.wipe({ known: [] })
  }

  /** null when that is not known, as in Projects. */
  usedPhotos(): Set<string> | null {
    const old = this.file.inBackup(PHOTO_IDS)
    return this.file.sure && old ? new Set([...old, ...this.list.flatMap((k) => (k.photo ? [k.photo.id] : []))]) : null
  }

  uses(photo: string): boolean {
    return this.list.some((k) => k.photo?.id === photo)
  }

  idle(): Promise<void> {
    return this.file.idle()
  }

  private async change(list: Kept[], problem: string): Promise<void> {
    const old = this.list
    this.list = list
    await this.file.write({ known: list }).catch((e) => {
      if (this.list === list) this.list = old
      throw new UserError(fileProblem(e, problem))
    })
  }
}
