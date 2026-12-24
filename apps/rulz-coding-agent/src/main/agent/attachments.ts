import { randomBytes } from 'node:crypto'
import { promises as fs } from 'node:fs'
import { basename, join, win32 } from 'node:path'
import { MAX_IMAGE_INPUT_BYTES, MAX_PDF_ATTACH_BYTES, type PdfAttachment } from '@shared/pdf'
import { projectKey } from '../project/store'
import { processImage, sniffImage, type EncodedImage, type ImageDecoder } from './imageProcess'
import type { PdfReader } from '../pdf/reader'
import { localFile, pdfInfo } from '../pdf/tool'

const CHUNK = 524288
/** A stored picture is never bigger than this (a PNG is kept only up to 4 MB, see imageProcess). */
const MAX_IMAGE_STORED_BYTES = 8 * 1024 * 1024
const ID = /^[0-9a-f]{16}$/
const TIMEOUT = 120000
type Timer = ReturnType<typeof setTimeout>
export interface AttachmentOptions {
  /** Opens pictures (Electron's nativeImage in the app). Without it no picture can be attached. */
  images?: ImageDecoder
  now?: () => number
  setTimeout?: (fn: () => void, ms: number) => Timer
  clearTimeout?: (timer: Timer) => void
}
interface Upload {
  id: string; project: string; name: string; rawName: string; fromWindow: boolean; size: number; owner: unknown
  received: number; index: number; temp: string; timer?: Timer; touched: number; busy: boolean
}

/** A file name that is called like a picture (what the owner picked; the picture itself is checked by its first bytes). */
const IMAGE_NAME = /\.(png|jpe?g|jfif|webp)$/i

/** A file name safe to store: no folders, no characters Windows refuses, with the extension of what is stored (pdf, png or jpg). */
function safeName(input: string, ext: 'pdf' | 'png' | 'jpg' = 'pdf'): string {
  let name = basename(win32.basename(String(input))).replace(/[\x00-\x1f\x7f<>:"/\\|?*]/g, '_').trim().replace(/[. ]+$/, '')
  name = name.replace(ext === 'pdf' ? /\.pdf$/i : /\.(png|jpe?g|jfif|webp)$/i, '').slice(0, 116).replace(/[. ]+$/, '')
  if (!name || /^(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?$/i.test(name)) name = 'attachment'
  return `${name}.${ext}`
}

export class AttachmentStore {
  private uploads = new Map<string, Upload>()
  /**
   * Finished uploads (PDFs and pictures) of connected phones that no message has taken yet, by id. A phone forgets its unsent files when the open
   * project changes, so dropProject removes these. In memory only: anything missing here is left to the sweep.
   */
  private unsent = new Map<string, { owner: unknown; project: string }>()
  /** Attachments removed, or being removed right now, by their folder: they no longer count as stored (an id is never used twice). */
  private removed = new Set<string>()
  private now: () => number
  private schedule: (fn: () => void, ms: number) => Timer
  private unschedule: (timer: Timer) => void
  private decoder: ImageDecoder | undefined
  constructor(private dir: string, private reader: PdfReader, options: AttachmentOptions = {}) {
    this.decoder = options.images
    this.now = options.now ?? Date.now
    this.schedule = options.setTimeout ?? setTimeout
    this.unschedule = options.clearTimeout ?? clearTimeout
  }
  private folder(project: string): string { return join(this.dir, 'attachments', projectKey(project)) }
  private async discard(u: Upload): Promise<void> {
    if (this.uploads.get(u.id) !== u) return
    this.uploads.delete(u.id)
    if (u.timer) this.unschedule(u.timer)
    await fs.rm(u.temp, { force: true })
  }
  private arm(u: Upload): void {
    if (u.timer) this.unschedule(u.timer)
    u.touched = this.now()
    u.timer = this.schedule(() => { void this.discard(u) }, TIMEOUT)
  }
  private get(id: string, owner: unknown): Upload {
    const u = this.uploads.get(id)
    if (!u || u.owner !== owner) throw new Error('Upload not found.')
    if (this.now() - u.touched >= TIMEOUT) { void this.discard(u); throw new Error('Upload expired.') }
    if (u.busy) throw new Error('Upload is busy.')
    return u
  }
  /**
   * `fromWindow`: this computer's window uploads it. Anything else is a phone's, and goes when the project closes before a message
   * took it. A file called like a picture is held to the picture limit up front; whether it really is one is decided by its first
   * bytes when it has arrived.
   */
  async begin(projectPath: string, name: string, bytes: number, owner: unknown, fromWindow = false): Promise<{ uploadId: string; chunkBytes: number }> {
    const picture = IMAGE_NAME.test(String(name))
    if (picture && !this.decoder) throw new Error('Pictures can not be attached here.')
    if (picture && Number.isSafeInteger(bytes) && bytes > MAX_IMAGE_INPUT_BYTES) throw new Error('A picture can be at most 10 MB.')
    if (!Number.isSafeInteger(bytes) || bytes < 1 || bytes > MAX_PDF_ATTACH_BYTES) throw new Error('PDF must be between 1 byte and 50 MB.')
    // A new upload takes the place of the same owner's earlier one (cancelled on the phone, which just stops sending).
    await this.discardOf(owner)
    if (this.uploads.size >= 2) throw new Error('Too many uploads are in progress.')
    const id = randomBytes(8).toString('hex')
    const folder = this.folder(projectPath)
    const u: Upload = { id, project: projectKey(projectPath), name: safeName(name), rawName: String(name), fromWindow, size: bytes, owner, received: 0, index: 0, temp: join(folder, `.${id}.part`), touched: this.now(), busy: true }
    this.uploads.set(id, u)
    try {
      await fs.mkdir(folder, { recursive: true })
      await fs.writeFile(u.temp, '', { flag: 'wx' })
      if (this.uploads.get(id) !== u) { await fs.rm(u.temp, { force: true }); throw new Error('Upload cancelled.') }
      u.busy = false
      this.arm(u)
      return { uploadId: id, chunkBytes: CHUNK }
    } catch (e) { await this.discard(u); throw e }
  }
  async chunk(id: string, index: number, base64: string, owner: unknown): Promise<void> {
    const u = this.get(id, owner); u.busy = true
    try {
      if (index !== u.index || typeof base64 !== 'string' || base64.length > Math.ceil(CHUNK / 3) * 4 || !/^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/.test(base64)) throw new Error('Invalid upload chunk.')
      const data = Buffer.from(base64, 'base64')
      if (!data.length || data.length > CHUNK || data.toString('base64') !== base64) throw new Error('Invalid upload chunk size.')
      await this.append(u, data)
    } catch (e) { await this.discard(u); throw e }
  }
  /** Adds bytes to an upload's file. The caller marked it busy, and discards it when this fails. */
  private async append(u: Upload, data: Buffer): Promise<void> {
    if (u.received + data.length > u.size) throw new Error('Invalid upload chunk size.')
    await fs.appendFile(u.temp, data)
    if (this.uploads.get(u.id) !== u) { await fs.rm(u.temp, { force: true }); throw new Error('Upload cancelled.') }
    u.received += data.length; u.index++; u.busy = false; this.arm(u)
  }
  /** `known`: the file's bytes when the caller still has them (attachPath), so they aren't in memory twice. The PDF reader may take them over. */
  async end(id: string, owner: unknown, known?: Buffer): Promise<PdfAttachment> {
    const u = this.get(id, owner); u.busy = true
    // Everything has arrived: counting the pages may wait its turn behind other reads, so the timeout no longer applies.
    if (u.timer) this.unschedule(u.timer)
    let target = ''
    try {
      if (u.received !== u.size) throw new Error('Upload is incomplete.')
      const data = known ?? (await fs.readFile(u.temp))
      // A picture is told by its first bytes, never by its name. It is scaled down and written anew (PNG or JPEG).
      const format = sniffImage(data)
      let item: PdfAttachment
      let picture: EncodedImage | null = null
      if (format) {
        // The phone shrinks what it takes for a picture before sending it, which also leaves out where a photo was made. One that
        // comes under another name went past that, so it is refused rather than kept.
        if (!u.fromWindow && !IMAGE_NAME.test(u.rawName)) throw new Error('This file is a picture, but its name does not end in .png, .jpg or .webp. Rename it, then attach it again.')
        if (!this.decoder) throw new Error('Pictures can not be attached here.')
        picture = await processImage(data, this.decoder)
        item = { id: u.id, name: safeName(u.rawName, picture.ext), pages: 0, bytes: picture.bytes.length, kind: 'image', width: picture.width, height: picture.height, mime: picture.mime }
      } else {
        if (IMAGE_NAME.test(u.rawName)) throw new Error('Only PNG, JPEG and WebP pictures can be attached. This file is not one.')
        const info = await pdfInfo(data, this.reader)
        item = { id: u.id, name: u.name, pages: info.pages, bytes: u.size }
      }
      if (this.uploads.get(id) !== u) throw new Error('Upload cancelled.')
      target = join(this.folderForKey(u.project), u.id)
      await fs.mkdir(target)
      if (picture) await fs.writeFile(join(target, item.name), picture.bytes, { flag: 'wx' })
      else await fs.rename(u.temp, join(target, item.name))
      // Only a phone's (the window's unsent files stay with their project). Noted before attachment.json makes it
      // usable, so taken() always comes after it.
      if (!u.fromWindow) this.unsent.set(u.id, { owner, project: u.project })
      await fs.writeFile(join(target, 'attachment.json'), JSON.stringify(item), { flag: 'wx' })
      if (this.uploads.get(id) !== u) throw new Error('Upload cancelled.')
      await this.discard(u)
      return item
    } catch (e) { this.unsent.delete(u.id); if (target) await fs.rm(target, { recursive: true, force: true }); await this.discard(u); throw e }
  }
  private folderForKey(key: string): string { return join(this.dir, 'attachments', key) }
  async cancel(id: string, owner: unknown): Promise<void> { await this.discard(this.get(id, owner)) }
  /** The project is being closed: stops its uploads, and removes the files phones uploaded to it that were never sent. */
  async dropProject(projectPath: string): Promise<void> {
    const key = projectKey(projectPath)
    const unsent = [...this.unsent].filter(([, a]) => a.project === key).map(([id]) => id)
    await Promise.all([
      ...[...this.uploads.values()].filter((u) => u.project === key).map((u) => this.discard(u)),
      ...unsent.map((id) => this.remove(projectPath, id))
    ])
  }
  async attachPath(projectPath: string, path: string): Promise<PdfAttachment> {
    const real = await localFile(path)
    const st = await fs.stat(real)
    if (!st.isFile() || st.size < 1 || st.size > MAX_PDF_ATTACH_BYTES) throw new Error('Choose a regular PDF file of up to 50 MB, or a picture of up to 10 MB.')
    const owner = Symbol('attachPath')
    // Only the computer's own window attaches by path.
    const { uploadId } = await this.begin(projectPath, path, st.size, owner, true)
    try {
      const data = await fs.readFile(real)
      // The app's own bytes: written as they are, without the base64 pieces and checks a phone's upload needs.
      // (A file emptied meanwhile adds nothing, so end() says it is incomplete.)
      if (data.length) {
        const u = this.get(uploadId, owner); u.busy = true
        await this.append(u, data)
      }
      return await this.end(uploadId, owner, data)
    } catch (e) { const u = this.uploads.get(uploadId); if (u) await this.discard(u); throw e }
  }
  private async metadata(project: string, id: string): Promise<PdfAttachment | null> {
    if (!ID.test(id) || this.wasRemoved(project, id)) return null
    try {
      const folder = join(this.folder(project), id)
      const stat = await fs.lstat(folder)
      if (!stat.isDirectory() || stat.isSymbolicLink()) return null
      const meta = join(folder, 'attachment.json')
      const ms = await fs.lstat(meta)
      if (!ms.isFile() || ms.isSymbolicLink() || ms.size > 4096) return null
      const item = JSON.parse(await fs.readFile(meta, 'utf8')) as PdfAttachment
      if (item.id !== id || typeof item.name !== 'string' || !Number.isSafeInteger(item.bytes) || item.bytes < 1) return null
      if (item.kind === undefined) {
        if (safeName(item.name) !== item.name || !Number.isSafeInteger(item.pages) || item.pages < 1 || item.bytes > MAX_PDF_ATTACH_BYTES) return null
      } else {
        // A picture: stored already scaled down, as a PNG or a JPEG.
        const ext = item.mime === 'image/png' ? 'png' : item.mime === 'image/jpeg' ? 'jpg' : null
        if ((item.kind !== 'image' && item.kind !== 'screenshot') || !ext || safeName(item.name, ext) !== item.name || item.pages !== 0) return null
        if (!Number.isSafeInteger(item.width) || !Number.isSafeInteger(item.height) || item.width! < 1 || item.height! < 1 || item.bytes > MAX_IMAGE_STORED_BYTES) return null
      }
      const file = await fs.lstat(join(folder, item.name))
      if (!file.isFile() || file.isSymbolicLink() || file.size !== item.bytes) return null
      return item
    } catch { return null }
  }
  /** An attached PDF (read_pdf's attachments); a picture is not one. */
  async resolve(projectPath: string, id: string): Promise<{ path: string; name: string; pages: number } | null> {
    const item = await this.metadata(projectPath, id)
    return item && !item.kind ? { path: join(this.folder(projectPath), id, item.name), name: item.name, pages: item.pages } : null
  }
  /** A picture (attached by the owner, or a page screenshot) as the bytes to send, or null when it is gone. */
  async readImage(projectPath: string, id: string): Promise<{ data: Buffer; mime: 'image/png' | 'image/jpeg'; name: string } | null> {
    const item = await this.metadata(projectPath, id)
    if (!item?.kind || !item.mime) return null
    try {
      return { data: await fs.readFile(join(this.folder(projectPath), id, item.name)), mime: item.mime, name: item.name }
    } catch { return null }
  }
  /** Stores a page screenshot (already scaled down by the page window) the same way an attached picture is stored. */
  async addScreenshot(projectPath: string, picture: EncodedImage, label: string): Promise<PdfAttachment> {
    const id = randomBytes(8).toString('hex')
    const target = join(this.folder(projectPath), id)
    const item: PdfAttachment = { id, name: safeName(label, picture.ext), pages: 0, bytes: picture.bytes.length, kind: 'screenshot', width: picture.width, height: picture.height, mime: picture.mime }
    try {
      await fs.mkdir(target, { recursive: true })
      await fs.writeFile(join(target, item.name), picture.bytes, { flag: 'wx' })
      await fs.writeFile(join(target, 'attachment.json'), JSON.stringify(item), { flag: 'wx' })
      return item
    } catch (e) { await fs.rm(target, { recursive: true, force: true }); throw e }
  }
  async list(projectPath: string): Promise<PdfAttachment[]> {
    const names = await fs.readdir(this.folder(projectPath)).catch(() => [] as string[])
    const items = await Promise.all(names.filter((id) => ID.test(id)).map((id) => this.metadata(projectPath, id)))
    return items.filter((item): item is PdfAttachment => item !== null)
  }
  /** Stops every upload of one owner (a phone that disconnected), removing its partial files. */
  async cancelOwner(owner: unknown): Promise<void> {
    for (const [id, a] of this.unsent) if (a.owner === owner) this.unsent.delete(id)
    await this.discardOf(owner)
  }
  private async discardOf(owner: unknown): Promise<void> {
    await Promise.all([...this.uploads.values()].filter((u) => u.owner === owner).map((u) => this.discard(u)))
  }
  /** Stops every upload (the app is closing). */
  async cancelAll(): Promise<void> {
    await Promise.all([...this.uploads.values()].map((u) => this.discard(u)))
  }
  /**
   * Removes what no message uses: attachments whose id is not in `referenced` and that are older than `olderThanMs`,
   * and ".<id>.part" files that do not belong to a running upload. Only ever touches names of that exact shape
   * inside this project's folder. Returns the ids removed.
   */
  async sweep(projectPath: string, referenced: ReadonlySet<string>, olderThanMs: number): Promise<string[]> {
    const folder = this.folder(projectPath)
    const names = await fs.readdir(folder).catch(() => [] as string[])
    const running = new Set([...this.uploads.values()].map((u) => u.temp))
    const removed: string[] = []
    for (const name of names) {
      const path = join(folder, name)
      try {
        if (/^\.[0-9a-f]{16}\.part$/.test(name)) {
          if (!running.has(path)) await fs.rm(path, { force: true })
        } else if (ID.test(name) && !referenced.has(name)) {
          const st = await fs.lstat(path)
          if (this.now() - st.mtimeMs >= olderThanMs) {
            await this.remove(projectPath, name)
            removed.push(name)
          }
        }
      } catch {
        /* left for the next sweep */
      }
    }
    return removed
  }
  /** A message uses these attachments now: they stay when the project closes. */
  taken(ids: Iterable<string>): void {
    for (const id of ids) this.unsent.delete(id)
  }
  /** Whether this attachment was removed since the app started, or is being removed. */
  wasRemoved(projectPath: string, id: string): boolean {
    return this.removed.has(join(this.folder(projectPath), id))
  }
  async remove(projectPath: string, id: string): Promise<void> {
    if (!ID.test(id)) return
    this.unsent.delete(id)
    const folder = join(this.folder(projectPath), id)
    this.removed.add(folder)
    try {
      await fs.rm(folder, { recursive: true, force: true })
    } catch (e) {
      this.removed.delete(folder)
      throw e
    }
  }
}
