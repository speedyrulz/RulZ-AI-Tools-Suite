// Document folders (0.80.0): keeps one index per folder in the app's data (index.json with the chunks, vectors.bin with
// their vectors as float32, in the same order), updates it when files change (by size and modification time), and finds
// the chunks nearest to a message. Never writes to the folders themselves.
import { randomBytes } from 'node:crypto'
import { existsSync, promises as fs, watch, type FSWatcher } from 'node:fs'
import { basename, isAbsolute, join, parse, relative, sep } from 'node:path'
import { decodeText } from '@shared/decodeText'
import {
  embedPrefixes,
  isRagFile,
  RAG_OFFICE_EXTENSIONS,
  RAG_PDF_EXTENSIONS,
  RAG_SKIP_DIRS,
  ragExtension,
  type RagFolder,
  type RagHit
} from '@shared/rag'
import { cutAt } from '@shared/tools'
import { retryTransient } from '../novel/files'
import type { OfficeText } from '../pdf/office'
import { PdfProblem } from '../pdf/text'
import { readJson } from '../util/jsonFile'
import { htmlToText } from '../web/html'
import { chunkOffice, chunkPages, chunkText } from './chunk'
import type { Embedder } from './embedder'
import { parseIndex, readHead, writeIndex, type IndexFile, type StoredChunk } from './indexFile'

/** Bumped when the index format or the chunking changes: older indexes are rebuilt. */
export const RAG_INDEX_VERSION = 1
/**
 * Bumped when text files are decoded in another way. Only the files it can make a difference for are read again then:
 * embedding a big folder anew takes hours on the processor. 2 = also UTF-16 and Windows-1252.
 */
const TEXT_READING = 2
export const MAX_FILES = 20_000
export const MAX_TEXT_BYTES = 5 * 1024 * 1024
export const MAX_PDF_BYTES = 200 * 1024 * 1024
/** A list of folders that could not be read at start-up is tried again this often. */
const LIST_RETRY_MS = 10_000
const WATCH_DELAY_MS = 5_000
/** An index stays in memory this long after its last use (as the embedding server does). */
const KEEP_LOADED_MS = 5 * 60_000
const STAT_AT_ONCE = 16
/** While a folder is indexed, what is done so far is kept this often (less often when that takes long). */
const CHECKPOINT_MS = 120_000
const CHECKPOINT_WAIT_FACTOR = 20
/**
 * One changed file writes the whole index again (55 MB for 2,000 notes), so after a write that took long the next
 * update of a watched folder waits CHECKPOINT_WAIT_FACTOR times as long, at most this.
 */
const WATCH_REST_MAX_MS = 60_000
/** A search of a big folder lets the rest of the app go on after this long, looking at the clock once per this many parts. */
const SEARCH_SLICE_MS = 8
const SEARCH_CLOCK_EVERY = 512

const LIST_FILE = 'folders.json'

interface Loaded {
  index: IndexFile
  /** Chunk i is files[order[i].file].chunks[order[i].k]. */
  order: { file: string; k: number }[]
  vectors: Float32Array
  /** A search used it (an index only read for an update is let go again). */
  searched: boolean
  /** The saved file starts with the line of dates and sizes (indexFile.ts). */
  stamped: boolean
}

/** Where each vector's chunk is: file by file, in the order they were written. */
function orderOf(index: IndexFile): Loaded['order'] {
  const order: Loaded['order'] = []
  for (const [file, f] of Object.entries(index.files)) f.chunks.forEach((_, k) => order.push({ file, k }))
  return order
}

interface FolderRecord {
  id: string
  path: string
  indexedAt: number | null
  model: string | null
  files: number
  chunks: number
  skipped: number
  /** Files only partly indexed (StoredFile.cut). */
  cut?: number
  error?: string
  /** The model of an update that was cut off and left its work in partial.json and partial.bin. */
  partial?: string
}

export interface RagDeps {
  dataDir: string
  embedder: Embedder
  /** Reads a PDF's pages (null = PDFs are skipped). */
  readPdf?: (path: string, signal?: AbortSignal) => Promise<{ page: number; text: string }[]>
  /** Reads a Word, Excel or PowerPoint file by parts (null = they are skipped). */
  readOffice?: (path: string, signal?: AbortSignal) => Promise<Pick<OfficeText, 'kind' | 'parts' | 'cut'>>
  onChange: (folders: RagFolder[]) => void
  /** Watch folders for changes (off in tests). */
  watch?: boolean
  /** For tests: see CHECKPOINT_MS. */
  checkpointMs?: number
}

/** Files to index under `root` (relative paths with forward slashes), skipping hidden and build folders and links. */
export async function listRagFiles(root: string, max = MAX_FILES): Promise<string[]> {
  const out: string[] = []
  const walk = async (dir: string, depth: number): Promise<void> => {
    if (depth > 20 || out.length >= max) return
    let entries: import('node:fs').Dirent[]
    try {
      entries = await fs.readdir(dir, { withFileTypes: true })
    } catch {
      return
    }
    entries.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))
    for (const e of entries) {
      if (out.length >= max) return
      // "~$" is the lock file Office keeps beside an open document.
      if (e.name.startsWith('.') || e.name.startsWith('~$') || e.isSymbolicLink()) continue
      const full = join(dir, e.name)
      if (e.isDirectory()) {
        if (!RAG_SKIP_DIRS.has(e.name.toLowerCase())) await walk(full, depth + 1)
      } else if (e.isFile() && isRagFile(e.name)) out.push(relative(root, full).split(sep).join('/'))
    }
  }
  await walk(root, 0)
  return out
}

const isTextFile = (rel: string): boolean => !RAG_PDF_EXTENSIONS.has(ragExtension(rel)) && !RAG_OFFICE_EXTENSIONS.has(ragExtension(rel))

/**
 * Whether a change reported under a watched folder can change its index. 'folder' = only when the name is a folder's:
 * one that is added, moved, renamed or deleted is reported by its own name only, and "v1.2" looks like a file.
 */
export function watchMatters(event: string, name: string): boolean | 'folder' {
  const parts = name.split(/[\\/]/)
  if (parts.some((p) => p.startsWith('.') || RAG_SKIP_DIRS.has(p.toLowerCase()))) return false
  if (parts[parts.length - 1].startsWith('~$')) return false
  if (isRagFile(name)) return true
  if (event !== 'rename') return false
  return ragExtension(name) === '' || 'folder'
}

/** The vectors of each file of an index. */
function vectorsByFile(l: Loaded | null): Map<string, Float32Array[]> {
  const out = new Map<string, Float32Array[]>()
  l?.order.forEach((o, i) => {
    const v = l.vectors.subarray(i * l.index.dim, (i + 1) * l.index.dim)
    const list = out.get(o.file)
    if (list) list.push(v)
    else out.set(o.file, [v])
  })
  return out
}

const WRITE_BLOCK_BYTES = 1024 * 1024

/** The vectors one after the other in one array, as they are in the file. */
function flatten(vecs: Float32Array[], dim: number): Float32Array {
  const flat = new Float32Array(vecs.length * dim)
  vecs.forEach((v, i) => flat.set(v, i * dim))
  return flat
}

/** Writes vectors one after the other, a block at a time: a copy of all of them is hundreds of MB for a big folder. */
export async function writeVectors(path: string, vecs: Float32Array[], dim: number): Promise<void> {
  // Whole vectors only; one that is bigger than a block gets a block of its own.
  const perBlock = dim > 0 ? Math.max(1, Math.floor(WRITE_BLOCK_BYTES / 4 / dim)) : 0
  const block = new Float32Array(Math.min(perBlock, vecs.length) * dim)
  const fh = await fs.open(path, 'w')
  try {
    for (let i = 0; block.length && i < vecs.length; i += perBlock) {
      const part = vecs.slice(i, i + perBlock)
      block.fill(0)
      part.forEach((v, k) => block.set(v, k * dim))
      // On a handle this goes on where the last write ended, and writes all of it.
      await fh.writeFile(new Uint8Array(block.buffer, 0, part.length * dim * 4))
    }
    await fh.sync()
  } finally {
    await fh.close()
  }
}

export class RagService {
  private folders: FolderRecord[] = []
  private loaded = new Map<string, Loaded>()
  /** Indexes being read now, so that callers arriving together share one copy. */
  private loading = new Map<string, Promise<Loaded | null>>()
  /** Goes up before and after the index files of a folder are replaced, so a read that overlaps it is done again. */
  private replaced = new Map<string, number>()
  /** Folders whose index files cannot be used: their next update does not trust the first line. */
  private damaged = new Set<string>()
  /** Drop an index from `loaded` once it was not used for a while. */
  private keepTimers = new Map<string, NodeJS.Timeout>()
  private indexing = new Map<string, { done: number; total: number }>()
  private queue: { id: string; full: boolean }[] = []
  private runningId: string | null = null
  private ctrl: AbortController | null = null
  private watchers = new Map<string, FSWatcher>()
  private timers = new Map<string, NodeJS.Timeout>()
  /** When the next update of a watched folder may start, after the last write of its index. */
  private restUntil = new Map<string, number>()
  private saving: Promise<void> = Promise.resolve()
  /** Folders left out of folders.json from now on: they go once it is saved without them. */
  private removing = new Set<string>()
  private disposed = false
  /** Why folders.json could not be read. Until it is, nothing is written over it. */
  private listError: string | null = null
  private readingList: Promise<void> | null = null
  /** catchUp was asked for before the list could be read. */
  private catchUpLater = false

  constructor(private readonly deps: RagDeps) {}

  private get listPath(): string {
    return join(this.deps.dataDir, LIST_FILE)
  }

  async init(): Promise<void> {
    await this.readList()
  }

  /** Reads folders.json (callers that arrive together share one read). One that is damaged is set aside, not lost (readJson). */
  private readList(): Promise<void> {
    this.readingList ??= this.readListOnce().finally(() => (this.readingList = null))
    return this.readingList
  }

  private async readListOnce(): Promise<void> {
    let raw: unknown
    try {
      raw = await readJson<unknown>(this.listPath, [])
    } catch (e) {
      this.listError = `The list of document folders could not be read (${(e as Error).message}). Another program may be using the file; the app tries again every ${LIST_RETRY_MS / 1000} seconds.`
      console.warn(this.listError)
      if (this.disposed) return
      clearTimeout(this.timers.get(LIST_FILE))
      const t = setTimeout(() => void this.readList(), LIST_RETRY_MS)
      t.unref?.()
      this.timers.set(LIST_FILE, t)
      return
    }
    if (this.disposed) return
    const late = this.listError !== null
    this.listError = null
    clearTimeout(this.timers.get(LIST_FILE))
    this.timers.delete(LIST_FILE)
    this.folders = Array.isArray(raw) ? raw.filter((f) => f && typeof f.id === 'string' && /^[a-z0-9]+$/.test(f.id) && typeof f.path === 'string') : []
    for (const f of this.folders) this.startWatch(f)
    if (late) this.changed()
    if (this.catchUpLater) this.catchUp()
  }

  /** Takes in the files changed while the app was closed. Call it once the models are known. */
  catchUp(): void {
    this.catchUpLater = this.listError !== null
    const model = this.deps.embedder.name()
    if (!model) return
    // Not for an index of another model (that is a full index, started by hand) or a folder that is not there now.
    // A first index that was cut off goes on.
    for (const f of this.folders) if ((f.model ?? f.partial) === model && existsSync(f.path)) this.reindex(f.id)
  }

  list(): RagFolder[] {
    return this.folders.map((f) => {
      const p = this.indexing.get(f.id)
      return {
        id: f.id,
        path: f.path,
        name: basename(f.path) || f.path,
        state: p ? 'indexing' : f.error ? 'error' : 'idle',
        files: f.files,
        chunks: f.chunks,
        skipped: f.skipped,
        ...(f.cut ? { cut: f.cut } : {}),
        indexedAt: f.indexedAt,
        model: f.model,
        ...(f.error ? { error: f.error } : {}),
        ...(p ? { progress: { ...p } } : {})
      }
    })
  }

  private changed(): void {
    this.deps.onChange(this.list())
  }

  /** Writes folders.json. Rejects when it could not be written. */
  private saveList(): Promise<void> {
    const text = JSON.stringify(this.folders.filter((f) => !this.removing.has(f.id)), null, 2)
    const write = this.saving.then(async () => {
      await fs.mkdir(this.deps.dataDir, { recursive: true })
      const tmp = `${this.listPath}.${randomBytes(3).toString('hex')}.tmp`
      try {
        await fs.writeFile(tmp, text)
        await retryTransient(() => fs.rename(tmp, this.listPath))
      } catch (e) {
        await fs.rm(tmp, { force: true }).catch(() => undefined)
        throw new Error(`The list of document folders could not be saved (${(e as Error).message}).`)
      }
    })
    this.saving = write.catch(() => undefined)
    return write
  }

  /** The same after an index update: what it writes is only counts and dates, so the next update makes up for a failure. */
  private save(): Promise<void> {
    return this.saveList().catch((e: Error) => console.warn(e.message))
  }

  async add(path: string): Promise<{ ok: true; folder: RagFolder } | { ok: false; error: string }> {
    const t = path.trim()
    // The root of a drive keeps its separator: "D:" alone is not a full path.
    const p = parse(t).root === t ? t : t.replace(/[\\/]+$/, '')
    if (!p || !isAbsolute(p) || /^[\\/]{2}/.test(p)) return { ok: false, error: 'Choose a folder on this PC.' }
    try {
      if (!(await fs.stat(p)).isDirectory()) return { ok: false, error: 'That is not a folder.' }
    } catch {
      return { ok: false, error: 'That folder does not exist.' }
    }
    if (this.listError) await this.readList()
    if (this.listError) return { ok: false, error: this.listError }
    const norm = (s: string): string => (process.platform === 'win32' ? s.toLowerCase() : s)
    if (this.folders.some((f) => norm(f.path) === norm(p))) return { ok: false, error: 'That folder is already added.' }
    const rec: FolderRecord = { id: randomBytes(6).toString('hex'), path: p, indexedAt: null, model: null, files: 0, chunks: 0, skipped: 0 }
    this.folders.push(rec)
    try {
      await this.saveList()
    } catch (e) {
      // It would be gone after a restart, so it is not added at all.
      this.folders = this.folders.filter((f) => f !== rec)
      return { ok: false, error: `The folder was not added. ${(e as Error).message}` }
    }
    this.startWatch(rec)
    this.reindex(rec.id)
    return { ok: true, folder: this.list().find((f) => f.id === rec.id)! }
  }

  async remove(id: string): Promise<void> {
    if (this.removing.has(id) || !this.folders.some((f) => f.id === id)) return
    // First the list: a folder that stays in it would come back at the next start, without its index.
    this.removing.add(id)
    try {
      await this.saveList()
    } catch (e) {
      this.removing.delete(id)
      throw new Error(`The folder was not removed. ${(e as Error).message}`)
    }
    this.queue = this.queue.filter((q) => q.id !== id)
    if (this.runningId === id) this.ctrl?.abort()
    this.stopWatch(id)
    this.restUntil.delete(id)
    this.folders = this.folders.filter((f) => f.id !== id)
    this.removing.delete(id)
    this.unload(id)
    await fs.rm(join(this.deps.dataDir, id), { recursive: true, force: true }).catch(() => undefined)
    this.changed()
  }

  /** Queues an index update (changed files only, or all with `full`). */
  reindex(id: string, full = false): void {
    if (!this.folders.some((f) => f.id === id)) return
    // This update also takes in the changes that wait for theirs.
    clearTimeout(this.timers.get(id))
    this.timers.delete(id)
    const q = this.queue.find((x) => x.id === id)
    if (q) q.full ||= full
    else this.queue.push({ id, full })
    if (!this.indexing.has(id)) this.indexing.set(id, { done: 0, total: 0 })
    this.changed()
    void this.pump()
  }

  /** Resolves when nothing is queued or running (for tests). */
  async idle(): Promise<void> {
    while (this.runningId || this.queue.length) await new Promise((r) => setTimeout(r, 20))
  }

  private async pump(): Promise<void> {
    if (this.runningId || this.disposed) return
    const next = this.queue.shift()
    if (!next) return
    this.runningId = next.id
    this.ctrl = new AbortController()
    try {
      await this.build(next.id, next.full, this.ctrl.signal)
    } finally {
      this.runningId = null
      this.ctrl = null
      if (!this.queue.some((q) => q.id === next.id)) this.indexing.delete(next.id)
      this.changed()
      void this.pump()
    }
  }

  private dir(id: string): string {
    return join(this.deps.dataDir, id)
  }

  private unload(id: string): void {
    this.loaded.delete(id)
    // What is being read may be out of date from here on: the next use reads the files again.
    this.loading.delete(id)
    clearTimeout(this.keepTimers.get(id))
    this.keepTimers.delete(id)
  }

  /** Holds an index in memory until it was not used for a while. Not that of a folder removed meanwhile. */
  private keep(id: string, l: Loaded): Loaded {
    if (this.disposed || !this.folders.some((f) => f.id === id)) return l
    this.loaded.set(id, l)
    clearTimeout(this.keepTimers.get(id))
    const t = setTimeout(() => this.unload(id), KEEP_LOADED_MS)
    t.unref?.()
    this.keepTimers.set(id, t)
    return l
  }

  private async load(id: string): Promise<Loaded | null> {
    const hit = this.loaded.get(id)
    if (hit) return this.keep(id, hit)
    const under = this.loading.get(id)
    if (under) return under
    const read = this.read(id).finally(() => {
      if (this.loading.get(id) === read) this.loading.delete(id)
    })
    this.loading.set(id, read)
    return read
  }

  private async read(id: string): Promise<Loaded | null> {
    for (;;) {
      const at = this.replaced.get(id)
      const l = await this.readFiles(id, 'index.json', 'vectors.bin')
      // An update that ended while these files were read has put the newer index here.
      const newer = this.loaded.get(id)
      if (newer) return this.keep(id, newer)
      if (this.replaced.get(id) !== at) continue
      if (l === 'damaged') this.damaged.add(id)
      return typeof l === 'object' && l ? this.keep(id, l) : null
    }
  }

  private async readFiles(id: string, indexName: string, vectorsName: string): Promise<Loaded | 'damaged' | null> {
    try {
      // Both before the parsing, which takes a while.
      const [text, buf] = await Promise.all([indexName, vectorsName].map((n) => fs.readFile(join(this.dir(id), n))))
      const { index, stamped } = await parseIndex(text)
      if (index.version !== RAG_INDEX_VERSION) return null
      // Copied only when the floats do not start where a Float32Array can.
      const vectors = buf.byteOffset % 4 === 0 && buf.byteLength % 4 === 0
        ? new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4)
        : new Float32Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength))
      const order = orderOf(index)
      if (vectors.length !== order.length * index.dim) throw new RangeError('The vectors do not belong to the index.')
      return { index, order, vectors, searched: false, stamped }
    } catch (err) {
      // Not one that is missing or locked now.
      return (err as NodeJS.ErrnoException).code ? null : 'damaged'
    }
  }

  private replacing(id: string): void {
    this.replaced.set(id, (this.replaced.get(id) ?? 0) + 1)
  }

  /** Writes the files embedded so far next to the index, for the next update should this one be cut off. */
  private async checkpoint(rec: FolderRecord, done: IndexFile, vecs: Float32Array[]): Promise<void> {
    const dir = this.dir(rec.id)
    const tmp = randomBytes(3).toString('hex')
    try {
      await fs.mkdir(dir, { recursive: true })
      await writeVectors(join(dir, `partial.bin.${tmp}`), vecs, done.dim)
      await writeIndex(join(dir, `partial.json.${tmp}`), done)
      // The old one goes first, so that the two files always belong together.
      await fs.rm(join(dir, 'partial.json'), { force: true })
      await fs.rename(join(dir, `partial.bin.${tmp}`), join(dir, 'partial.bin'))
      await fs.rename(join(dir, `partial.json.${tmp}`), join(dir, 'partial.json'))
      if (rec.partial !== done.model) {
        rec.partial = done.model
        await this.save()
      }
    } catch {
      // Without it the next update embeds more again.
      await Promise.all(['bin', 'json'].map((x) => fs.rm(join(dir, `partial.${x}.${tmp}`), { force: true }).catch(() => undefined)))
    }
    // Removed while this was written, which made its directory again.
    await this.dropIfRemoved(rec)
  }

  private async dropIfRemoved(rec: FolderRecord): Promise<void> {
    if (!this.folders.includes(rec)) await fs.rm(this.dir(rec.id), { recursive: true, force: true }).catch(() => undefined)
  }

  /** Deletes what an update left half written when the app was closed: for a big folder that is hundreds of MB each time. */
  private async dropLeftovers(rec: FolderRecord): Promise<void> {
    const names = await fs.readdir(this.dir(rec.id)).catch(() => [] as string[])
    const left = names.filter((n) => /^(partial|vectors|index)\.(bin|json)\.[0-9a-f]{6}$/.test(n) || (rec.partial === undefined && /^partial\.(bin|json)$/.test(n)))
    await Promise.all(left.map((n) => fs.rm(join(this.dir(rec.id), n), { force: true }).catch(() => undefined)))
  }

  private async dropPartial(rec: FolderRecord): Promise<void> {
    if (rec.partial === undefined) return
    delete rec.partial
    await Promise.all(['partial.json', 'partial.bin'].map((n) => fs.rm(join(this.dir(rec.id), n), { force: true }).catch(() => undefined)))
  }

  /**
   * What an update of the folder would find, when nothing in it has changed since the saved index was written: told from
   * the index's first line, so the texts and vectors (hundreds of MB for a big folder) stay on the disk. Else null.
   */
  private async unchanged(rec: FolderRecord, model: string, files: string[], signal: AbortSignal): Promise<Pick<FolderRecord, 'files' | 'chunks' | 'skipped'> | null> {
    const head = await readHead(join(this.dir(rec.id), 'index.json'))
    if (!head || head.version !== RAG_INDEX_VERSION || head.reading !== TEXT_READING || head.model !== model) return null
    const vectors = await fs.stat(join(this.dir(rec.id), 'vectors.bin')).catch(() => null)
    if (vectors?.size !== head.chunks * head.dim * 4) return null
    const empty = head.empty ?? {}
    const indexed = Object.keys(head.stamps).length
    // A file that could not be read last time is in neither list, so it is tried again.
    if (files.length !== indexed + Object.keys(empty).length) return null
    for (let i = 0; i < files.length; i += STAT_AT_ONCE) {
      signal.throwIfAborted()
      const same = await Promise.all(
        files.slice(i, i + STAT_AT_ONCE).map(async (rel) => {
          const [mtimeMs, size] = head.stamps[rel] ?? [empty[rel]?.mtimeMs, empty[rel]?.size]
          const st = await fs.stat(join(rec.path, ...rel.split('/'))).catch(() => null)
          return !!st && st.mtimeMs === mtimeMs && st.size === size
        })
      )
      if (same.includes(false)) return null
    }
    return { files: indexed, chunks: head.chunks, skipped: Object.values(empty).filter((e) => e.skipped).length }
  }

  private async chunksOf(full: string, rel: string, size: number, signal: AbortSignal): Promise<{ chunks: StoredChunk[]; cut?: boolean } | null> {
    const ext = ragExtension(rel)
    if (RAG_PDF_EXTENSIONS.has(ext)) {
      if (!this.deps.readPdf || size > MAX_PDF_BYTES) return null
      const pages = await this.deps.readPdf(full, signal)
      return { chunks: chunkPages(pages).map((c) => ({ text: c.text, page: c.page })) }
    }
    if (RAG_OFFICE_EXTENSIONS.has(ext)) {
      if (!this.deps.readOffice || size > MAX_PDF_BYTES) return null
      const office = await this.deps.readOffice(full, signal)
      const chunks = chunkOffice(office.kind, office.parts ?? [])
      // Nothing but a cut (a first line longer than may be read) counts as skipped, not as a file without text.
      if (office.cut && !chunks.length) return null
      return { chunks, cut: office.cut }
    }
    if (size > MAX_TEXT_BYTES) return null
    const buf = await fs.readFile(full)
    let text = decodeText(buf)
    if (text === null) return null
    if (ext === 'html' || ext === 'htm') text = htmlToText(text)
    return { chunks: chunkText(text, ext).map((c) => ({ text: c.text, line0: c.line0, line1: c.line1 })) }
  }

  private async build(id: string, full: boolean, signal: AbortSignal): Promise<void> {
    const rec = this.folders.find((f) => f.id === id)
    if (!rec) return
    const model = this.deps.embedder.name()
    try {
      if (!model) throw new Error('Choose an embedding model in Settings ▸ Document folders first.')
      if (!existsSync(rec.path)) {
        // What watched it does not see a folder that is put back there.
        this.stopWatch(id)
        throw new Error('The folder is gone.')
      }
      const wasLoaded = this.loaded.has(id)
      // A folder that cannot be listed now (a locked drive, say) must not empty its index.
      await fs.readdir(rec.path)
      // It could not be watched when it was not there at the start (a drive that was not connected).
      if (this.folders.includes(rec)) this.startWatch(rec)
      await this.dropLeftovers(rec)
      const files = await listRagFiles(rec.path)
      const found = full || wasLoaded || this.damaged.has(id) ? null : await this.unchanged(rec, model, files, signal)
      if (found) {
        Object.assign(rec, { ...found, indexedAt: Date.now(), model, error: undefined })
        await this.dropPartial(rec)
        return await this.save()
      }
      const old = full ? null : await this.load(id)
      const reuse = old && old.index.model === model ? old : null
      const progress = { done: 0, total: files.length }
      this.indexing.set(id, progress)
      this.changed()
      const prefix = embedPrefixes(model).doc
      const next: IndexFile = { version: RAG_INDEX_VERSION, model, dim: reuse?.index.dim ?? 0, files: {}, skipped: 0, empty: {}, reading: TEXT_READING }
      const vecs: Float32Array[] = []
      const oldVecs = vectorsByFile(reuse)
      if (full) await this.dropPartial(rec)
      // Files embedded by an update that was cut off, and those embedded since it (or since the start).
      const left = rec.partial === model ? await this.readFiles(id, 'partial.json', 'partial.bin') : null
      const kept = left && left !== 'damaged' && left.index.model === model ? left : null
      const keptVecs = vectorsByFile(kept)
      const fresh: IndexFile = { version: RAG_INDEX_VERSION, model, dim: 0, files: {}, skipped: 0, reading: TEXT_READING }
      const freshVecs: Float32Array[] = []
      let checkpointAt = Date.now() + (this.deps.checkpointMs ?? CHECKPOINT_MS)
      let lastEmit = 0
      let same = !!reuse
      // From an index that decoded text in the old way: a file with letters it could not read, and one it took for no text.
      const misread = (from: Loaded | null, rel: string): boolean =>
        !!from && from.index.reading !== TEXT_READING && isTextFile(rel) && (from.index.empty?.[rel]?.skipped || !!from.index.files[rel]?.chunks.some((c) => c.text.includes('\uFFFD')))
      for (const rel of files) {
        signal.throwIfAborted()
        const full = join(rec.path, ...rel.split('/'))
        let st: import('node:fs').Stats
        try {
          st = await fs.stat(full)
        } catch {
          continue
        }
        const again = misread(reuse, rel)
        const prev = again ? undefined : reuse?.index.files[rel]
        const none = again ? undefined : reuse?.index.empty?.[rel]
        if (prev && prev.mtimeMs === st.mtimeMs && prev.size === st.size && oldVecs.has(rel)) {
          next.files[rel] = prev
          vecs.push(...oldVecs.get(rel)!)
        } else if (none && none.mtimeMs === st.mtimeMs && none.size === st.size) {
          next.empty![rel] = none
          if (none.skipped) next.skipped++
        } else if (keptVecs.has(rel) && !misread(kept, rel) && kept!.index.files[rel].mtimeMs === st.mtimeMs && kept!.index.files[rel].size === st.size && (!next.dim || next.dim === kept!.index.dim)) {
          same = false
          next.dim = kept!.index.dim
          fresh.files[rel] = next.files[rel] = kept!.index.files[rel]
          vecs.push(...keptVecs.get(rel)!)
          freshVecs.push(...keptVecs.get(rel)!)
        } else {
          same &&= !prev
          let failed = false
          let chunks: StoredChunk[] | null
          let cut: boolean | undefined
          try {
            const read = await this.chunksOf(full, rel, st.size, signal)
            chunks = read?.chunks ?? null
            cut = read?.cut
          } catch (e) {
            if (signal.aborted) throw e
            chunks = null
            // A password or damage stays until the file itself changes.
            failed = !(e instanceof PdfProblem && (e.code === 'password' || e.code === 'damaged'))
          }
          // One that could not be read (locked, say) is tried again next time.
          if (!failed && !chunks?.length) {
            same = false
            next.empty![rel] = { mtimeMs: st.mtimeMs, size: st.size, skipped: chunks === null }
          }
          if (chunks === null) next.skipped++
          else if (chunks.length) {
            const v = await this.deps.embedder.embed(chunks.map((c) => prefix + c.text), signal)
            if (this.deps.embedder.name() !== model) throw new Error('The embedding model was changed while indexing; index the folder again.')
            if (!next.dim) next.dim = v[0].length
            if (v.some((x) => x.length !== next.dim)) throw new Error('The embedding model changed size while indexing; index the folder again.')
            same = false
            fresh.files[rel] = next.files[rel] = { mtimeMs: st.mtimeMs, size: st.size, chunks, ...(cut ? { cut } : {}) }
            vecs.push(...v)
            freshVecs.push(...v)
            if (Date.now() >= checkpointAt) {
              const from = Date.now()
              fresh.dim = next.dim
              // With those of the update before that this one has not come to yet.
              const waiting = kept?.index.dim === fresh.dim ? Object.entries(kept.index.files).filter(([f]) => !fresh.files[f] && keptVecs.has(f)) : []
              await this.checkpoint(rec, { ...fresh, files: { ...fresh.files, ...Object.fromEntries(waiting) } }, [...freshVecs, ...waiting.flatMap(([f]) => keptVecs.get(f)!)])
              const ms = Date.now() - from
              checkpointAt = Date.now() + (this.deps.checkpointMs ?? Math.max(CHECKPOINT_MS, ms * CHECKPOINT_WAIT_FACTOR))
            }
          }
        }
        progress.done++
        if (Date.now() - lastEmit > 500) {
          lastEmit = Date.now()
          this.changed()
        }
      }
      // The folder may have been removed during the last file.
      signal.throwIfAborted()
      // Nothing changed: the saved index stays as it is (one from before 0.95.5 is written once in the new form).
      if (!same || !reuse!.stamped || reuse!.index.reading !== TEXT_READING || Object.keys(next.files).length !== Object.keys(reuse!.index.files).length) {
        await fs.mkdir(this.dir(id), { recursive: true })
        const tmp = randomBytes(3).toString('hex')
        const from = Date.now()
        await writeVectors(join(this.dir(id), `vectors.bin.${tmp}`), vecs, next.dim)
        const flat = flatten(vecs, next.dim)
        await writeIndex(join(this.dir(id), `index.json.${tmp}`), next)
        this.replacing(id)
        try {
          // Searches use the old index in memory meanwhile: Windows refuses to replace a file that one is reading.
          for (const name of ['vectors.bin', 'index.json']) {
            await retryTransient(() => fs.rename(join(this.dir(id), `${name}.${tmp}`), join(this.dir(id), name)))
          }
        } catch (e) {
          // The next use reads what is on the disk.
          this.unload(id)
          throw e
        }
        this.replacing(id)
        this.restUntil.set(id, Date.now() + (Date.now() - from) * CHECKPOINT_WAIT_FACTOR)
        this.damaged.delete(id)
        // The next search or update uses it as it is, without reading it back.
        this.keep(id, { index: next, order: orderOf(next), vectors: flat, searched: false, stamped: true })
      } else if (!wasLoaded && !this.loaded.get(id)?.searched) this.unload(id)
      Object.assign(rec, { indexedAt: Date.now(), model, files: Object.keys(next.files).length, chunks: vecs.length, skipped: next.skipped, cut: Object.values(next.files).filter((f) => f.cut).length || undefined, error: undefined })
      await this.dropPartial(rec)
    } catch (e) {
      if (!signal.aborted) rec.error = (e as Error).message
    }
    await this.dropIfRemoved(rec)
    await this.save()
  }

  /** The upper limit also holds when the clock was set back. */
  private restLeft(id: string): number {
    return Math.min(WATCH_REST_MAX_MS, (this.restUntil.get(id) ?? 0) - Date.now())
  }

  private reindexSoon(id: string): void {
    if (this.disposed || !this.watchers.has(id)) return
    clearTimeout(this.timers.get(id))
    const t = setTimeout(() => this.reindex(id), Math.max(WATCH_DELAY_MS, this.restLeft(id)))
    t.unref?.()
    this.timers.set(id, t)
  }

  /** Whether `name` under the folder is a folder, or was one with indexed files when it is not there any more. */
  private async isFolder(rec: FolderRecord, name: string): Promise<boolean> {
    try {
      return (await fs.stat(join(rec.path, name))).isDirectory()
    } catch {
      // The index being built may have files of it that the saved one does not.
      if (this.runningId === rec.id) return true
      // Asked for every temporary file that goes away, so the whole index is not read for it.
      const index = this.loaded.get(rec.id)?.index
      const head = index ? null : await readHead(join(this.dir(rec.id), 'index.json'))
      const known = index ?? (head ? { files: head.stamps, empty: head.empty } : (await this.load(rec.id))?.index)
      const under = `${name.split(sep).join('/')}/`
      return !!known && [known.files, known.empty ?? {}].some((l) => Object.keys(l).some((f) => f.startsWith(under)))
    }
  }

  private startWatch(rec: FolderRecord): void {
    if (!this.deps.watch || this.disposed || this.watchers.has(rec.id)) return
    try {
      const w = watch(rec.path, { recursive: true }, (ev, name) => {
        const matters = name ? watchMatters(ev, String(name)) : true
        if (matters === true) this.reindexSoon(rec.id)
        else if (matters) void this.isFolder(rec, String(name)).then((yes) => { if (yes) this.reindexSoon(rec.id) })
      })
      // It reports nothing any more then: the next update of the folder starts another.
      w.on('error', () => {
        if (this.watchers.get(rec.id) === w) this.stopWatch(rec.id)
      })
      this.watchers.set(rec.id, w)
    } catch {
      // A folder that cannot be watched is still indexed on demand.
    }
  }

  private stopWatch(id: string): void {
    this.watchers.get(id)?.close()
    this.watchers.delete(id)
  }

  /** The chunks nearest to `query` in the given folders, best first. */
  async search(folderIds: string[], query: string, k: number, signal?: AbortSignal): Promise<RagHit[]> {
    return (await this.find(folderIds, query, k, signal)).hits
  }

  /** As search, with a `note` for the user when a folder could not be searched. */
  async find(folderIds: string[], query: string, k: number, signal?: AbortSignal): Promise<{ hits: RagHit[]; note?: string }> {
    const model = this.deps.embedder.name()
    if (!model) throw new Error('Choose an embedding model in Settings ▸ Document folders first.')
    const sets: { rec: FolderRecord; l: Loaded }[] = []
    const left: string[] = []
    const leaveOut = (rec: FolderRecord, why: string): void => void left.push(`The folder "${basename(rec.path) || rec.path}" was not searched: ${this.indexing.has(rec.id) ? 'it is still being indexed' : why}.`)
    for (const id of folderIds) {
      const rec = this.folders.find((f) => f.id === id)
      // A folder that is searched does not keep its changes waiting for longer than usual.
      if (rec && this.timers.has(id) && this.restLeft(id) > WATCH_DELAY_MS) {
        this.restUntil.delete(id)
        this.reindexSoon(id)
      }
      const l = rec ? await this.load(id) : null
      if (l) l.searched = true
      // Damaged files (a power cut): made again rather than finding nothing from now on.
      else if (rec?.model === model && this.damaged.has(id)) this.reindex(id)
      if (rec && !l) leaveOut(rec, rec.indexedAt === null ? 'it is not indexed yet' : 'its index could not be read')
      else if (rec && l?.order.length) {
        if (l.index.model === model) sets.push({ rec, l })
        else leaveOut(rec, 'it was indexed with another embedding model. Index it again in Settings ▸ Document folders')
      }
    }
    if (!sets.length || !query.trim()) return { hits: [], ...(left.length ? { note: left.join(' ') } : {}) }
    const [q] = await this.deps.embedder.embed([embedPrefixes(model).query + query.slice(0, cutAt(query, 4000))], signal)
    // The best k so far, best first; of equal ones the first found stays in front.
    let sliceEnd = performance.now() + SEARCH_SLICE_MS
    const best: { score: number; rec: FolderRecord; l: Loaded; i: number }[] = []
    for (const s of sets) {
      const { dim } = s.l.index
      const v = s.l.vectors
      if (dim !== q.length) {
        // The name is the same, so an update would keep the old vectors.
        leaveOut(s.rec, 'the embedding model was replaced by another of the same name. Remove the folder in Settings ▸ Document folders and add it again')
        continue
      }
      for (let i = 0; i < s.l.order.length; i++) {
        if (i % SEARCH_CLOCK_EVERY === 0 && performance.now() > sliceEnd) {
          await new Promise((r) => setImmediate(r))
          signal?.throwIfAborted()
          sliceEnd = performance.now() + SEARCH_SLICE_MS
        }
        let d = 0
        const off = i * dim
        for (let j = 0; j < dim; j++) d += q[j] * v[off + j]
        if (Number.isNaN(d) || (best.length >= k && !(d > best[k - 1]?.score))) continue
        let at = best.length
        while (at > 0 && d > best[at - 1].score) at--
        best.splice(at, 0, { score: d, rec: s.rec, l: s.l, i })
        if (best.length > k) best.pop()
      }
    }
    const hits = best.map(({ score, rec, l, i }): RagHit => {
      const o = l.order[i]
      const c = l.index.files[o.file].chunks[o.k]
      return {
        folderId: rec.id,
        folder: basename(rec.path) || rec.path,
        file: o.file,
        // The lines of a web page are counted in the text taken out of it, not in the file.
        ...(c.page ? { page: c.page } : c.line0 && !/^html?$/.test(ragExtension(o.file)) ? { lines: [c.line0, c.line1 ?? c.line0] as [number, number] } : {}),
        score: Math.round(score * 1000) / 1000,
        text: c.text
      }
    })
    return { hits, ...(left.length ? { note: left.join(' ') } : {}) }
  }

  dispose(): void {
    // Folders still queued would start the embedding server again after the app closed it.
    this.disposed = true
    this.queue = []
    this.ctrl?.abort()
    for (const w of this.watchers.values()) w.close()
    this.watchers.clear()
    for (const t of this.timers.values()) clearTimeout(t)
    for (const id of [...this.loaded.keys()]) this.unload(id)
  }
}
