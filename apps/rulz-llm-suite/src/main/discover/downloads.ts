// The Discover download manager: a queue that downloads one file at a time with several ranged connections, writes
// to "<target>.part", resumes after a break or an app restart, checks the sha256, and only then renames the file into
// place. No Electron here: the Recycle Bin, free-space check, token and fetch are injected.
import { createHash, randomUUID } from 'node:crypto'
import { createReadStream, promises as fs } from 'node:fs'
import { dirname, isAbsolute, parse, resolve } from 'node:path'
import type { DiscoverDownload, DiscoverDownloadState } from '@shared/discover'
import { readJson, writeJsonAtomic } from '../util/jsonFile'
import { isInside, realNearest } from '../util/realPath'
import { BAD_HF_TOKEN } from '../remote/secrets'
import { HubError, hubGet, refusedMessage, resolveUrl, statusMessage, type FetchFn } from './hub'

const MiB = 1024 * 1024
const GB = 1000 * 1000 * 1000
/** Free space that must remain after the download. */
const SPACE_MARGIN = 256 * MiB
const EMIT_EVERY_MS = 400
const SAVE_EVERY_MS = 2000
const SPEED_WINDOW_MS = 4000

export interface EnqueueFile {
  repo: string
  revision: string
  /** Path in the repository. */
  path: string
  /** Where the file goes, relative to the models folder, with forward slashes. */
  target: string
  size: number
  sha256: string | null
  role: 'model' | 'mmproj' | 'draft'
  /** The choice it was asked for with. */
  group: string
  /** An update of a file that is already there: the old file goes to the Recycle Bin once the new one is checked. */
  replace?: boolean
}

/** The room some files still need on the disk. */
export interface DiskRoom {
  /** 0 = every file is in place. */
  needBytes: number
  /** null = cannot be told. */
  freeBytes: number | null
  /** False only when the free space is known to be too little. */
  enough: boolean
}

/** What a finished download was: Discover keeps it to tell later whether the repository changed. */
export interface FinishedFile {
  repo: string
  revision: string
  path: string
  /** Absolute. */
  target: string
  size: number
  /** The Hub's sha256, set only when the file was checked against it. */
  sha256: string | null
}

export interface DownloadDeps {
  fetch: FetchFn
  token: () => Promise<string | null>
  modelsDir: () => string
  /** The JSON file that keeps the queue and its progress between runs. */
  statePath: string
  /** Moves a file to the Recycle Bin. */
  trash: (path: string) => Promise<void>
  /** Free bytes on the drive of `dir`; null = cannot be told (no check). */
  freeBytes?: (dir: string) => Promise<number | null>
  onChange: (list: DiscoverDownload[]) => void
  /** A file was renamed into place (or was already there). `file` is set only for a file this manager downloaded. */
  onDone?: (d: DiscoverDownload, file?: FinishedFile) => void
  /** Parallel connections for one file (default 4). */
  connections?: number
  /** A file is split into several ranges only when every range holds at least this much (default 32 MiB). */
  minChunkBytes?: number
  /** Waits before the retries of a broken connection (default 1, 3, 8 and 20 seconds). */
  retryDelaysMs?: number[]
  sleep?: (ms: number, signal: AbortSignal) => Promise<void>
  now?: () => number
}

interface Chunk {
  start: number
  /** Exclusive. */
  end: number
  done: number
}

interface Item {
  id: string
  repo: string
  revision: string
  path: string
  name: string
  role: 'model' | 'mmproj' | 'draft'
  group: string
  /** Absolute. */
  target: string
  size: number
  sha256: string | null
  replace: boolean
  state: DiscoverDownloadState
  error: string | null
  note: string | null
  verified: boolean | null
  chunks: Chunk[]
  verifiedBytes: number
  createdAt: number
}

class Speed {
  private samples: { at: number; n: number }[] = []
  add(at: number, n: number): void {
    this.samples.push({ at, n })
    while (this.samples.length > 1 && at - this.samples[0].at > SPEED_WINDOW_MS) this.samples.shift()
  }
  rate(now: number): number {
    const live = this.samples.filter((s) => now - s.at <= SPEED_WINDOW_MS)
    if (live.length < 2) return 0
    const span = live[live.length - 1].at - live[0].at
    return span > 0 ? Math.round((live.slice(1).reduce((sum, s) => sum + s.n, 0) * 1000) / span) : 0
  }
}

interface Runtime {
  ctl: AbortController
  stop: 'pause' | 'cancel' | null
  speed: Speed
  connections: number
  restart: boolean
  fail: Error | null
  useToken: boolean
  /** The open partial file while workers write to it. */
  fh: fs.FileHandle | null
}

/** An error that no retry fixes. */
class Fatal extends Error {}
/** The server ignored the Range header: start again as one connection from the first byte. */
class RestartSingle extends Error {}

// ---------- Paths ----------

// eslint-disable-next-line no-control-regex
const BAD_SEGMENT = /[<>:"|?*\\\u0000-\u001f]/
const RESERVED = /^(con|prn|aux|nul|com\d|lpt\d)(\..*)?$/i

/** The parts of a path relative to the models folder; throws when one of them could leave it or is not a Windows file name. */
export function targetSegments(rel: string): string[] {
  const parts = typeof rel === 'string' ? rel.split('/') : []
  if (!parts.length || parts.some((p) => !p || p === '.' || p === '..' || BAD_SEGMENT.test(p) || /[. ]$/.test(p) || RESERVED.test(p))) {
    throw new Error('That file name is not allowed in the models folder.')
  }
  return parts
}

/** Refuses a path that is not inside the models folder once links and junctions are resolved. */
export async function assertInsideModels(root: string, abs: string): Promise<void> {
  if (typeof root !== 'string' || !root.trim() || !isAbsolute(root)) throw new Error('Set the models folder in Settings first.')
  if (!isInside(root, abs) || !isInside(await realNearest(root), await realNearest(abs))) {
    throw new Error('That file would be saved outside the models folder.')
  }
}

/** The absolute target of a relative one, checked to lie inside the models folder. */
export async function resolveTarget(root: string, rel: string): Promise<string> {
  const abs = resolve(root, ...targetSegments(rel))
  await assertInsideModels(root, abs)
  return abs
}

/** Two paths with the same key are the same file. */
const pathKey = (p: string): string => (process.platform === 'win32' ? p.toLowerCase() : p)

const isStopped = (i: Item): boolean => i.state === 'paused' || i.state === 'failed'

/** Whether a listed download and a request are for the same bytes: the same checksum, or the same place in the repository. */
function sameContent(i: Item, f: EnqueueFile): boolean {
  if (i.size !== f.size) return false
  return i.sha256 && f.sha256 ? i.sha256 === f.sha256 : i.repo === f.repo && i.revision === f.revision && i.path === f.path
}

export function planChunks(size: number, connections: number, minChunk: number): Chunk[] {
  const n = Math.max(1, Math.min(connections, Math.floor(size / Math.max(1, minChunk))))
  const each = Math.ceil(size / n)
  const out: Chunk[] = []
  for (let i = 0; i < n; i++) {
    const start = i * each
    if (start < size || i === 0) out.push({ start, end: Math.min(size, start + each), done: 0 })
  }
  return out
}

const gb = (n: number): string => `${(n / GB).toFixed(n >= 10 * GB ? 0 : 1)} GB`

async function defaultFreeBytes(dir: string): Promise<number | null> {
  try {
    const st = await fs.statfs(await existingAncestor(dir))
    return Number(st.bavail) * Number(st.bsize)
  } catch {
    return null
  }
}

async function existingAncestor(p: string): Promise<string> {
  let cur = resolve(p)
  for (;;) {
    if (await fs.stat(cur).then(() => true, () => false)) return cur
    const up = dirname(cur)
    if (up === cur) return cur
    cur = up
  }
}

function friendly(err: unknown): string {
  const e = err as NodeJS.ErrnoException
  if (e?.code === 'ENOSPC') return 'The disk is full.'
  if (e?.code === 'EACCES' || e?.code === 'EPERM') return 'Windows did not allow writing the file. Close other programs that use it, then resume.'
  const m = err instanceof Error ? err.message : String(err)
  if (/^fetch failed$/i.test(m)) return 'The connection to Hugging Face failed. Check your internet connection, then resume.'
  return m.length > 300 ? `${m.slice(0, 300)}...` : m
}

const defaultSleep = (ms: number, signal: AbortSignal): Promise<void> =>
  new Promise((done) => {
    if (signal.aborted) return done()
    const t = setTimeout(done, ms)
    signal.addEventListener('abort', () => (clearTimeout(t), done()), { once: true })
  })

// ---------- The manager ----------

interface StateFile {
  version: 1
  items: Item[]
}

export class DownloadManager {
  private items: Item[] = []
  private rts = new Map<string, Runtime>()
  private current: { id: string; promise: Promise<void> } | null = null
  private lastEmit = 0
  private lastSave = 0
  /** The saved queue could not be read at the start (locked): it is read again before anything is written over it. */
  private unread = false
  private disposed = false
  private saving: Promise<void> = Promise.resolve()
  private enqueuing: Promise<void> = Promise.resolve()
  /** Part-file handles that were synced to disk just before being closed. */
  private finalSynced = new WeakSet<fs.FileHandle>()

  constructor(private readonly deps: DownloadDeps) {}

  private now = (): number => (this.deps.now ?? Date.now)()
  private get connections(): number {
    return Math.max(1, this.deps.connections ?? 4)
  }
  private get minChunk(): number {
    return this.deps.minChunkBytes ?? 32 * MiB
  }
  private get delays(): number[] {
    return this.deps.retryDelaysMs ?? [1000, 3000, 8000, 20000]
  }

  /** Reads the saved queue. Anything that was running or waiting comes back paused: the user resumes it. */
  async init(): Promise<void> {
    let kept: Item[] = []
    try {
      kept = await this.readSaved()
    } catch (err) {
      this.unread = true
      console.warn(`The download list could not be read; it is tried again before it is saved: ${(err as Error).message}`)
    }
    this.items = kept
    // Older versions could save an error that quotes the Hugging Face token.
    const leaked = kept.filter((i) => i.error && /\bBearer /.test(i.error))
    for (const i of leaked) i.error = BAD_HF_TOKEN
    if (leaked.length) this.save(true)
  }

  private async readSaved(): Promise<Item[]> {
    const file = await readJson<Partial<StateFile> | null>(this.deps.statePath, {})
    const kept: Item[] = []
    for (const raw of Array.isArray(file?.items) ? file.items : []) {
      const item = cleanItem(raw)
      if (item && !kept.some((k) => k.id === item.id)) kept.push(item)
    }
    return kept
  }

  /** The queue that was locked at the start, put behind what was added since. Throws while it is still locked. */
  private async readLate(): Promise<Item[]> {
    const late = (await this.readSaved()).filter((s) => !this.items.some((i) => i.id === s.id || i.target.toLowerCase() === s.target.toLowerCase()))
    this.unread = false
    for (const i of late) if (i.error && /\bBearer /.test(i.error)) i.error = BAD_HF_TOKEN
    this.items.push(...late)
    if (late.length) this.touch(true)
    return late
  }

  list(): DiscoverDownload[] {
    return this.items.map((i) => this.view(i))
  }

  private view(i: Item): DiscoverDownload {
    const rt = this.rts.get(i.id)
    const done = i.state === 'done' ? i.size : i.chunks.reduce((sum, c) => sum + c.done, 0)
    return {
      id: i.id,
      repo: i.repo,
      revision: i.revision,
      path: i.path,
      name: i.name,
      role: i.role,
      group: i.group,
      localPath: i.target,
      state: i.state,
      bytesDone: done,
      bytesTotal: i.size,
      speedBps: i.state === 'downloading' && rt ? rt.speed.rate(this.now()) : 0,
      verifiedBytes: i.state === 'verifying' ? i.verifiedBytes : 0,
      connections: i.state === 'downloading' && rt ? rt.connections : 0,
      error: i.error,
      note: i.note,
      verified: i.state === 'done' ? i.verified : null,
      createdAt: i.createdAt
    }
  }

  /** Tells the window about the change; a progress change only about twice a second unless `force`. */
  private touch(force: boolean): void {
    const now = this.now()
    if (!force && now - this.lastEmit < EMIT_EVERY_MS) return
    this.lastEmit = now
    this.deps.onChange(this.list())
  }

  private save(force: boolean): void {
    const now = this.now()
    if (!force && now - this.lastSave < SAVE_EVERY_MS) return
    this.lastSave = now
    const items = this.items.filter((i) => i.state !== 'done' && i.state !== 'cancelled').map((i) => structuredClone(i))
    const open = [...this.rts.values()].map((r) => r.fh)
    // One write after another, so an older list never lands over a newer one. The partial file is flushed to disk
    // first, so the saved progress never claims bytes that a crash or power cut could still lose.
    this.saving = this.saving
      .then(async () => {
        for (const fh of open) {
          if (!fh) continue
          try {
            await fh.datasync()
          } catch (err) {
            // A handle the transfer already synced and closed is fine; any other failure means the bytes may not be on disk.
            if (!this.finalSynced.has(fh)) throw new Error(`the partial file could not be flushed (${(err as Error).message}); progress not saved`)
          }
        }
        if (this.unread) items.push(...(await this.readLate()).map((i) => structuredClone(i)))
        await writeJsonAtomic(this.deps.statePath, { version: 1, items } satisfies StateFile)
      })
      .catch((err) => console.warn(`Could not save the download list: ${(err as Error).message}`))
  }

  /** Resolves when every save asked for so far is on disk. */
  flush(): Promise<void> {
    return this.saving
  }

  /** The room the files still need: one that is in place needs none, and a listed download only what it has not saved yet. */
  async room(files: Pick<EnqueueFile, 'target' | 'size'>[]): Promise<DiskRoom> {
    let dir = this.deps.modelsDir()
    let needBytes = 0
    for (const f of files) {
      const target = await resolveTarget(this.deps.modelsDir(), f.target)
      dir = dirname(target)
      const st = await fs.stat(target).catch(() => null)
      if (st?.isFile() && st.size === f.size) continue
      const listed = this.items.find((i) => pathKey(i.target) === pathKey(target) && i.size === f.size && i.state !== 'done' && i.state !== 'cancelled')
      needBytes += f.size - (listed?.chunks.reduce((sum, c) => sum + c.done, 0) ?? 0)
    }
    const freeBytes = await (this.deps.freeBytes ?? defaultFreeBytes)(dir)
    return { needBytes, freeBytes, enough: !needBytes || freeBytes === null || freeBytes >= needBytes + SPACE_MARGIN }
  }

  /**
   * The room that running and queued downloads on the drive of `target` will still take, `resumed` ones included. Counted
   * from the space each partial file holds already, not from its progress: Windows reserves a file up to the furthest byte
   * written, so with several connections most of it is taken long before it is downloaded.
   */
  private async waitingBytes(target: string, resumed: Item[]): Promise<number> {
    const drive = parse(target).root.toLowerCase()
    let bytes = 0
    for (const i of this.items) {
      if (i.state !== 'queued' && i.state !== 'downloading' && !resumed.includes(i)) continue
      if (parse(i.target).root.toLowerCase() !== drive) continue
      const st = await fs.stat(`${i.target}.part`).catch(() => null)
      bytes += Math.max(0, i.size - (st ? st.blocks * 512 : 0))
    }
    return bytes
  }

  // ---------- Commands ----------

  /**
   * Queues the files. Refuses the whole request, queueing nothing, when a target is outside the models folder, a
   * different file is already there, or the disk has too little room. A file that is already there with the right size
   * is listed as done and not fetched again; a file that is already queued comes back as it is. A paused or failed
   * download of another version of the file is dropped for the new one.
   */
  enqueue(files: EnqueueFile[]): Promise<DiscoverDownload[]> {
    // One request at a time, so two calls for the same target cannot both find it missing and queue it twice.
    const run = this.enqueuing.then(() => this.enqueueNow(files))
    this.enqueuing = run.then(() => undefined, () => undefined)
    return run
  }

  private async enqueueNow(files: EnqueueFile[]): Promise<DiscoverDownload[]> {
    const root = this.deps.modelsDir()
    const planned: { f: EnqueueFile; target: string; existing: Item | null; stale: Item | null; onDisk: boolean }[] = []
    for (const f of files) {
      if (!Number.isSafeInteger(f.size) || f.size < 0) throw new Error('The file size is not known.')
      const target = await resolveTarget(root, f.target)
      const listed = this.items.find((i) => pathKey(i.target) === pathKey(target) && i.state !== 'done' && i.state !== 'cancelled') ?? null
      const stale = listed && isStopped(listed) && !sameContent(listed, f) ? listed : null
      const existing = stale ? null : listed
      let onDisk = false
      if (!existing) {
        const st = await fs.stat(target).catch(() => null)
        if (st && f.replace) {
          if (!st.isFile()) throw new Error(`"${f.target.split('/').pop()}" in the models folder is not a file.`)
        } else if (st) {
          if (!st.isFile() || st.size !== f.size) throw new Error(`A different file named "${f.target.split('/').pop()}" is already in the models folder. Move or delete it first.`)
          onDisk = true
        }
      }
      if (!planned.some((q) => pathKey(q.target) === pathKey(target))) planned.push({ f, target, existing, stale, onDisk })
    }
    const fresh = planned.filter((p) => !p.existing && !p.onDisk)
    if (fresh.length) {
      // What is still to be fetched: a leftover partial file of the same target counts as part of it only for a paused entry, which `existing` covers.
      const need = fresh.reduce((sum, p) => sum + p.f.size, 0)
      const waiting = await this.waitingBytes(fresh[0].target, planned.flatMap((p) => p.existing ?? []))
      const free = await (this.deps.freeBytes ?? defaultFreeBytes)(dirname(fresh[0].target))
      if (free !== null && free < need + waiting + SPACE_MARGIN) {
        throw new Error(`Not enough free space for this download: ${gb(need)} needed${waiting ? ` besides ${gb(waiting)} for the other downloads in the list` : ''}, ${gb(Math.max(0, free))} free in the models folder's drive.`)
      }
    }
    const out: DiscoverDownload[] = []
    for (const p of planned) {
      if (p.existing) {
        // Asking again for a paused or failed download continues it.
        if (isStopped(p.existing)) {
          // The same bytes, maybe under a newer revision: fetch the rest from the one asked for.
          p.existing.repo = p.f.repo
          p.existing.revision = p.f.revision
          p.existing.path = p.f.path
          p.existing.sha256 ??= p.f.sha256
          p.existing.replace ||= !!p.f.replace
          this.resume(p.existing.id)
        }
        out.push(this.view(p.existing))
        continue
      }
      if (p.stale) {
        // Resumed by hand while the checks above ran.
        if (!isStopped(p.stale) && p.stale.state !== 'cancelled') {
          out.push(this.view(p.stale))
          continue
        }
        await this.drop(p.stale)
        this.items = this.items.filter((i) => i !== p.stale)
      }
      const name = p.f.path.slice(p.f.path.lastIndexOf('/') + 1)
      const item: Item = {
        id: randomUUID(),
        repo: p.f.repo,
        revision: p.f.revision,
        path: p.f.path,
        name,
        role: p.f.role,
        group: p.f.group,
        target: p.target,
        size: p.f.size,
        sha256: p.f.sha256,
        replace: !!p.f.replace,
        state: p.onDisk ? 'done' : 'queued',
        error: null,
        note: p.onDisk ? 'Already in the models folder.' : null,
        verified: p.onDisk ? false : null,
        chunks: [],
        verifiedBytes: 0,
        createdAt: this.now()
      }
      this.items.push(item)
      out.push(this.view(item))
      if (p.onDisk) this.deps.onDone?.(this.view(item))
    }
    this.save(true)
    this.touch(true)
    this.pump()
    return out
  }

  pause(id: string): void {
    const item = this.find(id)
    if (item.state === 'queued') {
      item.state = 'paused'
    } else if (item.state === 'downloading' || item.state === 'verifying') {
      const rt = this.rts.get(id)
      if (!rt) return
      rt.stop = 'pause'
      rt.ctl.abort()
      return
    } else return
    this.save(true)
    this.touch(true)
  }

  resume(id: string): void {
    const item = this.find(id)
    if (item.state !== 'paused' && item.state !== 'failed') return
    item.state = 'queued'
    item.error = null
    this.save(true)
    this.touch(true)
    this.pump()
  }

  /** Stops the download and moves what was saved to the Recycle Bin. */
  async cancel(id: string): Promise<void> {
    const item = this.find(id)
    if (item.state === 'done' || item.state === 'cancelled') return
    const rt = this.rts.get(id)
    if (rt && this.current?.id === id) {
      rt.stop = 'cancel'
      rt.ctl.abort()
      await this.current.promise
      return
    }
    // Marked before the Recycle Bin is asked, so the queue cannot start it meanwhile.
    item.state = 'cancelled'
    item.chunks = []
    this.save(true)
    this.touch(true)
    // In line with new requests: one for the same file must not start on the partial file that is being moved.
    const run = this.enqueuing.then(async () => {
      // A request that was already under way may have listed the file anew: the partial file is that download's now.
      if (this.items.some((i) => i !== item && pathKey(i.target) === pathKey(item.target) && i.state !== 'done' && i.state !== 'cancelled')) return
      await this.discardPart(item)
    })
    this.enqueuing = run
    await run
    this.touch(true)
  }

  /** Forgets a stopped download with what it saved. */
  private async drop(item: Item): Promise<void> {
    item.state = 'cancelled'
    item.chunks = []
    await this.discardPart(item)
  }

  /** Removes finished and cancelled entries from the list. */
  clear(): void {
    this.items = this.items.filter((i) => i.state !== 'done' && i.state !== 'cancelled')
    this.save(true)
    this.touch(true)
  }

  /** Pauses what runs (the partial file stays) and saves the queue. Call it when the app quits. */
  async dispose(): Promise<void> {
    this.disposed = true
    for (const rt of this.rts.values()) {
      rt.stop = 'pause'
      rt.ctl.abort()
    }
    await this.current?.promise.catch(() => undefined)
    for (const i of this.items) if (i.state === 'queued') i.state = 'paused'
    this.save(true)
    await this.flush()
  }

  private find(id: string): Item {
    const item = this.items.find((i) => i.id === id)
    if (!item) throw new Error('That download is not in the list.')
    return item
  }

  private async discardPart(item: Item): Promise<void> {
    const part = `${item.target}.part`
    if (!(await fs.stat(part).then(() => true, () => false))) return
    try {
      await this.deps.trash(part)
    } catch (err) {
      item.note = `The partial file could not be moved to the Recycle Bin: ${(err as Error).message}`
    }
  }

  // ---------- Queue ----------

  private pump(): void {
    if (this.current || this.disposed) return
    const next = this.items.find((i) => i.state === 'queued')
    if (!next) return
    const promise = this.run(next).finally(() => {
      this.current = null
      this.pump()
    })
    this.current = { id: next.id, promise }
  }

  private async run(item: Item): Promise<void> {
    const rt: Runtime = { ctl: new AbortController(), stop: null, speed: new Speed(), connections: 1, restart: false, fail: null, useToken: false, fh: null }
    this.rts.set(item.id, rt)
    item.state = 'downloading'
    item.error = null
    this.save(true)
    this.touch(true)
    try {
      const finished = await this.transfer(item, rt)
      if (finished) {
        item.state = 'done'
        item.chunks = item.chunks.map((c) => ({ ...c, done: c.end - c.start }))
      } else if (rt.stop === 'cancel') {
        await this.discardPart(item)
        item.state = 'cancelled'
        item.chunks = []
      } else item.state = 'paused'
    } catch (err) {
      item.state = 'failed'
      item.error = friendly(err)
    } finally {
      this.rts.delete(item.id)
    }
    this.save(true)
    this.touch(true)
    if (item.state === 'done') {
      const file: FinishedFile = { repo: item.repo, revision: item.revision, path: item.path, target: item.target, size: item.size, sha256: item.verified ? item.sha256 : null }
      this.deps.onDone?.(this.view(item), file)
    }
  }

  /** Downloads, checks and renames. True = the file is in place; false = stopped by pause or cancel. Throws on failure. */
  private async transfer(item: Item, rt: Runtime): Promise<boolean> {
    const root = this.deps.modelsDir()
    await assertInsideModels(root, item.target)
    // An update downloads beside the old file, whatever its size: the old one is replaced only after the check.
    const st = item.replace ? null : await fs.stat(item.target).catch(() => null)
    if (st) {
      if (st.isFile() && st.size === item.size) {
        item.note = 'Already in the models folder.'
        item.verified = false
        return true
      }
      throw new Error('A different file with this name is already in the models folder. Move or delete it first.')
    }
    await fs.mkdir(dirname(item.target), { recursive: true })
    const part = `${item.target}.part`
    // The partial file must be a plain file inside the models folder: not a link, junction or folder.
    await assertInsideModels(root, part)
    const partStat = await fs.lstat(part).catch(() => null)
    if (partStat && !partStat.isFile()) throw new Error('A file or folder that is not a plain file is in the way of the partial download. Remove it and try again.')
    const partSize = partStat ? partStat.size : -1

    // What to continue from: the saved progress when the partial file still holds it; the size of a partial file of a
    // one-connection download; else a fresh start.
    const planned = planChunks(item.size, this.connections, this.minChunk)
    const sane = item.chunks.length > 0 && item.chunks.every((c) => c.done <= c.end - c.start && (c.done === 0 || partSize >= c.start + c.done))
    let reuse = sane
    // Only with a hash to check the result against; without one a leftover file is not trusted.
    if (!item.chunks.length && item.sha256 && partSize > 0 && partSize <= item.size && planned.length === 1) {
      item.chunks = [{ start: 0, end: item.size, done: partSize }]
      reuse = true
    } else if (!sane) item.chunks = planned

    const need = item.chunks.reduce((sum, c) => sum + (c.end - c.start - c.done), 0)
    const free = await (this.deps.freeBytes ?? defaultFreeBytes)(dirname(item.target))
    if (free !== null && free < need + SPACE_MARGIN) {
      throw new Error(`Not enough free space: ${gb(need)} still to download, ${gb(Math.max(0, free))} free in the models folder's drive.`)
    }

    const complete = (): boolean => item.chunks.every((c) => c.done >= c.end - c.start)
    if (!complete() || partSize < 0) {
      const fh = await fs.open(part, reuse && partSize >= 0 ? 'r+' : 'w')
      rt.fh = fh
      try {
        for (;;) {
          rt.restart = false
          rt.fail = null
          rt.ctl = new AbortController()
          // A stop that came between two rounds still stops.
          if (rt.stop) rt.ctl.abort()
          const todo = item.chunks.filter((c) => c.done < c.end - c.start)
          rt.connections = Math.max(1, todo.length)
          await Promise.all(todo.map((c) => this.worker(item, rt, c, fh)))
          if (rt.stop) return false
          if (rt.restart) {
            item.chunks = [{ start: 0, end: item.size, done: 0 }]
            await fh.truncate(0)
            continue
          }
          if (rt.fail) throw rt.fail
          break
        }
      } finally {
        // Flushed before it closes, so the progress saved after this still never runs ahead of the disk.
        const synced = await fh.datasync().then(() => (this.finalSynced.add(fh), true), () => false)
        rt.fh = null
        await fh.close().catch(() => undefined)
        if (!synced) {
          // Nothing saved may claim bytes that are not on disk: forget the progress and fail.
          item.chunks = []
          throw new Error('The partial file could not be flushed to the disk. The download will start again from the beginning.')
        }
      }
    }
    if (rt.stop) return false

    item.state = 'verifying'
    item.verifiedBytes = 0
    this.touch(true)
    const onDisk = await fs.stat(part).then((s) => s.size, () => -1)
    let bad: string | null = null
    if (onDisk !== item.size) bad = `The downloaded file has ${onDisk} bytes, not the expected ${item.size}.`
    else if (item.sha256) {
      const got = await this.hashFile(part, item, rt)
      if (got === null) return false
      if (got !== item.sha256) bad = 'The downloaded file does not match its checksum.'
    }
    if (bad) {
      item.chunks = []
      let where = 'It was moved to the Recycle Bin'
      try {
        await this.deps.trash(part)
      } catch {
        await fs.rm(part, { force: true })
        where = 'The Recycle Bin refused it, so it was deleted'
      }
      throw new Error(`${bad} ${where} and not added to your models. Try the download again.`)
    }
    // An update: the old file goes to the Recycle Bin only now that the new one is checked. Windows refuses while a
    // model server has the file open; the checked download is kept, so Resume finishes it after the model is unloaded.
    if (item.replace && (await fs.stat(item.target).then(() => true, () => false))) {
      try {
        await this.deps.trash(item.target)
      } catch (err) {
        throw new Error(`The new version is downloaded and checked, but the old file could not be moved to the Recycle Bin (${(err as Error).message}). Unload the model if it is loaded, then resume.`)
      }
    }
    // Never replace a file that appeared meanwhile: a hard link fails when the target exists, and the partial file is
    // removed only after it. Where links are not supported, check and rename instead.
    const appeared = 'A file with this name appeared in the models folder while downloading. The download is kept as a .part file next to it.'
    let linked = false
    try {
      await fs.link(part, item.target)
      linked = true
    } catch (err) {
      const code = (err as NodeJS.ErrnoException).code
      if (code === 'EEXIST') throw new Error(appeared)
      if (code !== 'EPERM' && code !== 'ENOTSUP' && code !== 'EXDEV' && code !== 'ENOSYS' && code !== 'EOPNOTSUPP' && code !== 'EISDIR') throw err
      // EISDIR is Node's code for Windows' ERROR_INVALID_FUNCTION, which exFAT and FAT32 answer to a hard link.
      // No hard links here: claim the name with an exclusive empty file, then rename over our own placeholder.
      try {
        await (await fs.open(item.target, 'wx')).close()
      } catch (e2) {
        if ((e2 as NodeJS.ErrnoException).code === 'EEXIST') throw new Error(appeared)
        throw e2
      }
      try {
        await fs.rename(part, item.target)
      } catch (e3) {
        if ((await fs.stat(item.target).then((s) => s.size, () => -1)) === 0) await fs.rm(item.target, { force: true }).catch(() => undefined)
        throw e3
      }
    }
    if (linked) {
      // The verified file is in place; a leftover partial name must not turn that into a failure.
      try {
        await fs.unlink(part)
      } catch {
        try {
          await this.deps.trash(part)
        } catch {
          item.note = `The finished file is in place, but the leftover partial file could not be removed: ${part}`
        }
      }
    }
    item.verified = !!item.sha256
    return true
  }

  private async hashFile(path: string, item: Item, rt: Runtime): Promise<string | null> {
    const hash = createHash('sha256')
    const stream = createReadStream(path, { highWaterMark: 8 * MiB })
    try {
      for await (const chunk of stream) {
        if (rt.ctl.signal.aborted) return null
        hash.update(chunk as Buffer)
        item.verifiedBytes += (chunk as Buffer).length
        this.touch(false)
      }
    } finally {
      stream.destroy()
    }
    return rt.ctl.signal.aborted ? null : hash.digest('hex')
  }

  /** One connection's work: its range, retried after a break. Leaves its failure in `rt`. */
  private async worker(item: Item, rt: Runtime, chunk: Chunk, fh: fs.FileHandle): Promise<void> {
    const sleep = this.deps.sleep ?? defaultSleep
    const signal = rt.ctl.signal
    let failures = 0
    while (!signal.aborted && chunk.done < chunk.end - chunk.start) {
      const before = chunk.done
      try {
        await this.fetchChunk(item, rt, chunk, fh, signal)
      } catch (err) {
        if (signal.aborted) return
        if (err instanceof RestartSingle) {
          rt.restart = true
          rt.ctl.abort()
          return
        }
        if (chunk.done > before) failures = 0
        if (err instanceof Fatal || (err instanceof HubError && err.refused) || failures >= this.delays.length) {
          rt.fail ??= err instanceof Error ? err : new Error(String(err))
          rt.ctl.abort()
          return
        }
        await sleep(this.delays[failures++], signal)
      }
    }
  }

  private async fetchChunk(item: Item, rt: Runtime, chunk: Chunk, fh: fs.FileHandle, signal: AbortSignal): Promise<void> {
    const from = chunk.start + chunk.done
    const single = item.chunks.length === 1
    const { res, withToken } = await hubGet(
      { fetch: this.deps.fetch, token: this.deps.token },
      resolveUrl(item.repo, item.revision, item.path),
      { headers: { Range: `bytes=${from}-${chunk.end - 1}` }, signal },
      rt.useToken
    )
    rt.useToken ||= withToken
    const drop = (): Promise<void> => (res.body?.cancel().catch(() => undefined) ?? Promise.resolve())
    if (res.status === 401 || res.status === 403) {
      await drop()
      throw new Fatal(refusedMessage(withToken))
    }
    if (res.status === 404) {
      await drop()
      throw new Fatal('Hugging Face has no such file. It may have been removed or renamed.')
    }
    if (res.status === 429 || res.status >= 500) {
      await drop()
      throw new Error(statusMessage(res.status))
    }
    if (res.status === 200) {
      // The server ignored the range and sends the whole file: fine for one connection from the start.
      if (!(single && from === 0)) {
        await drop()
        throw new RestartSingle()
      }
    } else if (res.status === 206) {
      const m = /^bytes (\d+)-(\d+)\/(\d+|\*)$/.exec(res.headers.get('content-range') ?? '')
      if (!m || Number(m[1]) !== from) {
        await drop()
        throw new Fatal('Hugging Face sent a different part of the file than the one asked for.')
      }
      if (m[3] !== '*' && Number(m[3]) !== item.size) {
        await drop()
        throw new Fatal('The file on Hugging Face does not have the size that was listed. Search again.')
      }
    } else {
      await drop()
      throw new Fatal(statusMessage(res.status))
    }
    if (!res.body) throw new Error('Hugging Face sent no data.')
    const reader = res.body.getReader()
    const onAbort = (): void => void reader.cancel().catch(() => undefined)
    signal.addEventListener('abort', onAbort, { once: true })
    try {
      let pos = chunk.start + chunk.done
      while (!signal.aborted) {
        const { done, value } = await reader.read()
        if (done || !value) break
        const take = Math.min(value.length, chunk.end - pos)
        if (take <= 0) break
        let off = 0
        while (off < take) {
          const { bytesWritten } = await fh.write(value, off, take - off, pos + off)
          off += bytesWritten
        }
        // Counted after the write, so the saved progress never runs ahead of the file.
        chunk.done += take
        pos += take
        rt.speed.add(this.now(), take)
        this.touch(false)
        this.save(false)
        if (pos >= chunk.end) break
      }
    } finally {
      signal.removeEventListener('abort', onAbort)
      await reader.cancel().catch(() => undefined)
    }
    if (!signal.aborted && chunk.done < chunk.end - chunk.start) throw new Error('The connection closed before all the data came.')
  }
}

// ---------- Saved state ----------

const STATES: readonly DiscoverDownloadState[] = ['queued', 'downloading', 'paused', 'verifying', 'failed']

/** An item from the saved file; null when it does not look like one. Waiting and running ones come back paused. */
export function cleanItem(raw: unknown): Item | null {
  const r = (raw ?? {}) as Record<string, unknown>
  const str = (v: unknown): string | null => (typeof v === 'string' && v ? v : null)
  const id = str(r.id)
  const repo = str(r.repo)
  const revision = str(r.revision)
  const path = str(r.path)
  const target = str(r.target)
  const group = str(r.group) ?? ''
  const size = typeof r.size === 'number' && Number.isSafeInteger(r.size) && r.size >= 0 ? r.size : null
  const state = STATES.includes(r.state as DiscoverDownloadState) ? (r.state as DiscoverDownloadState) : null
  if (!id || !repo || !revision || !path || !target || size === null || !state || !isAbsolute(target)) return null
  const role = r.role === 'mmproj' || r.role === 'draft' ? r.role : 'model'
  const sha = typeof r.sha256 === 'string' && /^[0-9a-f]{64}$/.test(r.sha256) ? r.sha256 : null
  // The ranges must cut the file into consecutive parts, each with a believable amount done.
  let chunks: Chunk[] = []
  if (Array.isArray(r.chunks)) {
    let at = 0
    let ok = r.chunks.length > 0
    for (const c of r.chunks as Record<string, unknown>[]) {
      if (!(typeof c?.start === 'number' && typeof c.end === 'number' && typeof c.done === 'number') || c.start !== at || c.end < c.start || c.done < 0 || c.done > c.end - c.start) {
        ok = false
        break
      }
      chunks.push({ start: c.start, end: c.end, done: c.done })
      at = c.end
    }
    if (!ok || at !== size) chunks = []
  }
  return {
    id,
    repo,
    revision,
    path,
    name: str(r.name) ?? path.slice(path.lastIndexOf('/') + 1),
    role,
    group,
    target,
    size,
    sha256: sha,
    replace: r.replace === true,
    state: state === 'failed' ? 'failed' : 'paused',
    error: state === 'failed' ? (str(r.error) ?? 'The download failed.') : null,
    note: null,
    verified: null,
    chunks,
    verifiedBytes: 0,
    createdAt: typeof r.createdAt === 'number' ? r.createdAt : 0
  }
}

