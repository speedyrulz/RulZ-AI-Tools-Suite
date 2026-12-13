// What the phone may call and what it is sent (contract: src/shared/phone.ts). No Electron imports here, so tests can
// run it: src/main/index.ts passes the window's own handlers, the library, the scheduler and the picture helpers.
//
// Rules: only PHONE_INVOKE channels are answered. The non-phone ones run the window's handler of the same name (same
// argument checks) and their answers are mapped so nothing with a path leaves this computer. The phone.* ones check
// every argument here and find files only by library id, never by a path from the phone.
import { randomUUID } from 'node:crypto'
import { hostname } from 'node:os'
import { join } from 'node:path'
import { mkdir, open, readdir, readFile, rm, stat, writeFile, type FileHandle } from 'node:fs/promises'
import { existsSync } from 'node:fs'
import {
  PHONE_CHUNK_BYTES,
  PHONE_INVOKE,
  PHONE_JOBS_EVENT_MS,
  PHONE_PAGE_MAX,
  PHONE_PREVIEW_PX,
  PHONE_RECENT_JOBS,
  PHONE_UPLOAD_MAX_BYTES,
  PHONE_UPLOADS_MAX,
  type PhoneChunk,
  type PhoneItem,
  type PhoneItemPage,
  type PhoneJob,
  type PhoneQuery,
  type PhoneServer,
  type PhoneSettings
} from '@shared/phone'
import type { InputInfo, Job, LibraryItem, LibraryQuery, ServerConfig, ServerStatus, StudioSettings } from '@shared/types'
import type { InputStore, Library, Scheduler } from '../contracts'
import type { Handler } from '../ipc'
import { id, int, isRecord, text } from '../validate'
import type { PhoneHost } from './server'

/** Size of the library's own thumbnails (library/index.ts THUMB_PX); used for a video's frame too. */
const THUMB_PX = 384
/** Preview files kept in <userData>/phone-previews (oldest by mtime go first). */
export const PHONE_PREVIEWS_KEEP = 300
/** An upload nobody added to for this long is dropped. */
export const PHONE_UPLOAD_IDLE_MS = 2 * 60_000
/** Longest base64 text for one upload piece: PHONE_CHUNK_BYTES encoded, plus a little slack. */
const MAX_CHUNK_TEXT = Math.ceil(PHONE_CHUNK_BYTES / 3) * 4 + 4

const FINISHED = new Set<Job['state']>(['done', 'failed', 'cancelled'])

export interface PhoneHostDeps {
  /** The window's handlers (createHandlers in src/main/ipc.ts), by channel name. */
  handlers: Record<string, Handler>
  library: Pick<Library, 'get' | 'query' | 'filePath' | 'thumbnailPath'>
  scheduler: Pick<Scheduler, 'list'>
  servers: { list(): ServerConfig[] }
  settings: { get(): StudioSettings }
  inputs: Pick<InputStore, 'add'>
  /** src/main/thumbnails.ts: fits `src` into size x size and writes a JPEG to `dest`. */
  makeThumbnail: (src: string, dest: string, size: number) => Promise<void>
  /** A video's frame as JPEG bytes (Windows' own thumbnail), or null. Without it a video has no picture. */
  videoThumb?: (file: string, size: number) => Promise<Uint8Array | null>
  /** <userData>: phone-previews/ and phone-uploads/ go here. */
  dataDir: string
  version: string
  name?: string
  /** Whether any phone is connected now (events are not built when none is). */
  hasClients?: () => boolean
  now?: () => number
  jobsEventMs?: number
  uploadIdleMs?: number
  previewsKeep?: number
}

export interface StudioPhoneHost extends PhoneHost {
  /** Call after the window got its jobs event (scheduler onJobs): phones get it throttled and slim. */
  jobsChanged(jobs: Job[]): void
  serversChanged(status: ServerStatus[]): void
  libraryAdded(items: LibraryItem[]): void
  /** Uploads in progress (tests). */
  uploadCount(): number
  dispose(): Promise<void>
}

// ---------------------------------------------------------------------------------------------
// Mapping: field by field, so a new field on Job or LibraryItem never reaches the phone by accident
// ---------------------------------------------------------------------------------------------
export function phoneJob(j: Job): PhoneJob {
  const out: PhoneJob = {
    id: j.id,
    batchId: j.batchId,
    index: j.index,
    state: j.state,
    recipeId: j.settings.recipeId,
    prompt: String(j.settings.values.prompt ?? '').slice(0, 200),
    createdAt: j.createdAt,
    resultIds: [...j.resultIds],
    decoding: !!j.sampling?.doneAt && !FINISHED.has(j.state),
    test: !!j.testId
  }
  const seed = j.settings.values.seed
  if (typeof seed === 'number') out.seed = seed
  if (j.serverId) out.serverId = j.serverId
  if (j.waitReason) out.waitReason = scrubPaths(j.waitReason)
  if (j.startedAt !== undefined) out.startedAt = j.startedAt
  if (j.finishedAt !== undefined) out.finishedAt = j.finishedAt
  if (j.progress) out.progress = { value: j.progress.value, max: j.progress.max }
  if (j.error) out.error = scrubPaths(j.error)
  return out
}

/** Unfinished jobs plus the newest PHONE_RECENT_JOBS finished ones, newest first. */
export function phoneJobs(jobs: Job[]): PhoneJob[] {
  const open = jobs.filter((j) => !FINISHED.has(j.state))
  const done = jobs
    .filter((j) => FINISHED.has(j.state))
    .sort((a, b) => (b.finishedAt ?? b.createdAt) - (a.finishedAt ?? a.createdAt))
    .slice(0, PHONE_RECENT_JOBS)
  return [...open, ...done].sort((a, b) => b.createdAt - a.createdAt || a.index - b.index).map(phoneJob)
}

const MIME: Record<string, string> = {
  png: 'image/png',
  jpg: 'image/jpeg',
  jpeg: 'image/jpeg',
  webp: 'image/webp',
  gif: 'image/gif',
  mp4: 'video/mp4',
  webm: 'video/webm'
}
export function mimeOf(file: string): string {
  return MIME[/\.([A-Za-z0-9]+)$/.exec(file)?.[1]?.toLowerCase() ?? ''] ?? 'application/octet-stream'
}

export function phoneItem(item: LibraryItem, bytes: number): PhoneItem {
  const out: PhoneItem = {
    id: item.id,
    kind: item.kind,
    width: item.width,
    height: item.height,
    createdAt: item.createdAt,
    jobId: item.jobId,
    batchId: item.batchId,
    family: item.family,
    recipeLabel: item.recipeLabel,
    settings: structuredClone(item.settings),
    sentPrompt: item.sentPrompt,
    serverId: item.server.id,
    serverName: item.server.name,
    rating: item.rating,
    tags: [...item.tags],
    bytes,
    mime: mimeOf(item.file)
  }
  if (item.server.gpuName) out.gpuName = item.server.gpuName
  if (item.sourceItemId) out.sourceItemId = item.sourceItemId
  if (typeof item.timings.execS === 'number') out.execS = item.timings.execS
  if (item.video) out.video = { fps: item.video.fps, frames: item.video.frames, durationS: item.video.durationS }
  return out
}

/** Takes Windows paths (C:\..., \\server\...) out of a message meant for the phone. */
export function scrubPaths(s: string): string {
  return s.replace(/\b[A-Za-z]:[\\/][^\s'"<>|]*/g, '(a file on the computer)').replace(/\\\\[^\s'"<>|]+/g, '(a file on the computer)')
}

/** One plain sentence for the phone: a file-system error (whose text names the path) becomes a general one. */
export function phoneError(e: unknown): Error {
  const err = e as NodeJS.ErrnoException | undefined
  if (err && typeof err === 'object' && (typeof err.code === 'string' || typeof err.syscall === 'string' || typeof err.path === 'string')) {
    return new Error('A file could not be read or written on the computer.')
  }
  return new Error(scrubPaths(e instanceof Error ? e.message : String(e)))
}

/** A PhoneQuery from the phone, checked, as the library's own query. */
function parsePhoneQuery(raw: unknown): LibraryQuery {
  const v = (raw === undefined || raw === null ? {} : raw) as PhoneQuery
  if (!isRecord(v)) throw new Error('The gallery query is not valid.')
  const q: LibraryQuery = { limit: PHONE_PAGE_MAX }
  if (v.text !== undefined && v.text !== '') q.text = text(v.text, 'The search text', 300, true)
  if (v.kind !== undefined) {
    if (v.kind !== 'image' && v.kind !== 'video') throw new Error('The kind must be image or video.')
    q.kind = v.kind
  }
  if (v.minRating !== undefined) q.minRating = int(v.minRating, 'The lowest rating', 0, 5)
  if (v.sort !== undefined) {
    if (v.sort !== 'newest' && v.sort !== 'oldest' && v.sort !== 'rating') throw new Error('The order must be newest, oldest or rating.')
    q.sort = v.sort
  }
  if (v.offset !== undefined) q.offset = int(v.offset, 'The offset', 0, 1e9)
  if (v.limit !== undefined) q.limit = int(v.limit, 'The page size', 1, PHONE_PAGE_MAX)
  return q
}

function uploadIdOf(v: unknown): string {
  const s = text(v, 'The upload id', 60)
  if (!/^[0-9a-f-]{36}$/.test(s)) throw new Error('The upload id is not valid.')
  return s
}

const BASE64 = /^[A-Za-z0-9+/]*={0,2}$/

interface Upload {
  id: string
  owner: string
  size: number
  received: number
  path: string
  handle: FileHandle | null
  timer: NodeJS.Timeout | null
  /** Pieces and the finish run one after another (the server does not wait for one request before the next). */
  chain: Promise<unknown>
  gone: boolean
}

export function createStudioPhoneHost(d: PhoneHostDeps): StudioPhoneHost {
  const now = d.now ?? Date.now
  const jobsEventMs = d.jobsEventMs ?? PHONE_JOBS_EVENT_MS
  const idleMs = d.uploadIdleMs ?? PHONE_UPLOAD_IDLE_MS
  const keep = d.previewsKeep ?? PHONE_PREVIEWS_KEEP
  const previewsDir = join(d.dataDir, 'phone-previews')
  const uploadsDir = join(d.dataDir, 'phone-uploads')
  const hasClients = d.hasClients ?? (() => true)

  const listeners = new Set<(channel: string, payload: unknown) => void>()
  const emit = (channel: string, payload: unknown): void => {
    for (const l of listeners) {
      try {
        l(channel, payload)
      } catch {
        /* one listener failing does not stop the others */
      }
    }
  }
  const wanted = (): boolean => listeners.size > 0 && hasClients()

  // Owners whose connection ended (ids are never reused): a request still running for one lets go of what it took.
  const closed = new Set<string>()
  const uploads = new Map<string, Upload>()
  // Left-over pieces of uploads from an earlier run.
  const ready = rm(uploadsDir, { recursive: true, force: true })
    .catch(() => undefined)
    .then(() => mkdir(uploadsDir, { recursive: true }))
    .catch(() => undefined)

  const needItem = (itemId: string): LibraryItem => {
    const item = d.library.get(itemId)
    if (!item) throw new Error('That picture is not in the library.')
    return item
  }
  const sizeOf = async (item: LibraryItem): Promise<number> => {
    const p = d.library.filePath(item.id)
    if (!p) return 0
    try {
      return (await stat(p)).size
    } catch {
      return 0
    }
  }
  const mapItem = async (item: LibraryItem): Promise<PhoneItem> => phoneItem(item, await sizeOf(item))

  // ---- pictures --------------------------------------------------------------------------------------------------------
  const inFlight = new Map<string, Promise<string | null>>()
  const once = (key: string, make: () => Promise<string | null>): Promise<string | null> => {
    let p = inFlight.get(key)
    if (!p) {
      p = make().finally(() => inFlight.delete(key))
      inFlight.set(key, p)
    }
    return p
  }
  let pruning = false
  const prune = async (): Promise<void> => {
    if (pruning) return
    pruning = true
    try {
      const names = (await readdir(previewsDir)).filter((n) => n.endsWith('.jpg'))
      if (names.length <= keep) return
      const withTimes = await Promise.all(
        names.map(async (n) => {
          try {
            return { n, t: (await stat(join(previewsDir, n))).mtimeMs }
          } catch {
            return { n, t: 0 }
          }
        })
      )
      withTimes.sort((a, b) => a.t - b.t)
      for (const { n } of withTimes.slice(0, withTimes.length - keep)) await rm(join(previewsDir, n), { force: true })
    } catch {
      /* the folder is gone or busy: next time */
    } finally {
      pruning = false
    }
  }
  /** A video's frame, kept in phone-previews as <id>.video.jpg. */
  const videoFrame = (item: LibraryItem): Promise<string | null> =>
    once(`v:${item.id}`, async () => {
      const dest = join(previewsDir, `${item.id}.video.jpg`)
      if (existsSync(dest)) return dest
      const file = d.library.filePath(item.id)
      if (!file || !d.videoThumb) return null
      try {
        const jpeg = await d.videoThumb(file, THUMB_PX)
        if (!jpeg) return null
        await mkdir(previewsDir, { recursive: true })
        await writeFile(dest, jpeg)
        void prune()
        return dest
      } catch {
        return null
      }
    })
  const base64Of = async (p: string | null): Promise<string | null> => {
    if (!p) return null
    try {
      return (await readFile(p)).toString('base64')
    } catch {
      return null
    }
  }
  const thumb = async (itemId: string): Promise<string | null> => {
    const item = d.library.get(itemId)
    if (!item) return null
    return base64Of(item.kind === 'video' ? await videoFrame(item) : await d.library.thumbnailPath(itemId))
  }
  const preview = async (itemId: string): Promise<string | null> => {
    const item = d.library.get(itemId)
    if (!item) return null
    if (item.kind === 'video') return base64Of(await videoFrame(item))
    const path = await once(`p:${itemId}`, async () => {
      const dest = join(previewsDir, `${itemId}.jpg`)
      if (existsSync(dest)) return dest
      const file = d.library.filePath(itemId)
      if (!file) return null
      try {
        await mkdir(previewsDir, { recursive: true })
        await d.makeThumbnail(file, dest, PHONE_PREVIEW_PX)
        void prune()
        return existsSync(dest) ? dest : null
      } catch {
        return null
      }
    })
    return base64Of(path)
  }
  const chunk = async (itemId: string, offset: unknown): Promise<PhoneChunk> => {
    const item = needItem(itemId)
    if (typeof offset !== 'number' || !Number.isSafeInteger(offset) || offset < 0) throw new Error('The offset must be a whole number of 0 or more.')
    const path = d.library.filePath(item.id)
    if (!path) throw new Error('That picture is not in the library.')
    const mime = mimeOf(item.file)
    let fh: FileHandle | null = null
    try {
      fh = await open(path, 'r')
      const total = (await fh.stat()).size
      if (total === 0 && offset === 0) return { data: '', offset: 0, total: 0, mime }
      if (offset >= total) throw new Error('The offset is past the end of the file.')
      const len = Math.min(PHONE_CHUNK_BYTES, total - offset)
      const buf = Buffer.alloc(len)
      let read = 0
      while (read < len) {
        const r = await fh.read(buf, read, len - read, offset + read)
        if (r.bytesRead === 0) break
        read += r.bytesRead
      }
      return { data: buf.subarray(0, read).toString('base64'), offset, total, mime }
    } finally {
      await fh?.close().catch(() => undefined)
    }
  }

  // ---- uploads ---------------------------------------------------------------------------------------------------------
  const drop = async (u: Upload): Promise<void> => {
    if (u.gone) return
    u.gone = true
    uploads.delete(u.id)
    if (u.timer) clearTimeout(u.timer)
    u.timer = null
    const h = u.handle
    u.handle = null
    await h?.close().catch(() => undefined)
    await rm(u.path, { force: true }).catch(() => undefined)
  }
  const touch = (u: Upload): void => {
    if (u.timer) clearTimeout(u.timer)
    u.timer = setTimeout(() => void drop(u), idleMs)
    u.timer.unref?.()
  }
  const mine = (owner: string, v: unknown): Upload => {
    const u = uploads.get(uploadIdOf(v))
    if (!u || u.owner !== owner || u.gone) throw new Error('That upload is not in progress.')
    return u
  }
  const inOrder = <T>(u: Upload, fn: () => Promise<T>): Promise<T> => {
    const run = u.chain.then(fn, fn)
    u.chain = run.catch(() => undefined)
    return run
  }
  const uploadStart = async (owner: string, size: unknown): Promise<{ uploadId: string }> => {
    const n = int(size, 'The picture size', 1, PHONE_UPLOAD_MAX_BYTES)
    if (uploads.size >= PHONE_UPLOADS_MAX) throw new Error('Too many pictures are being sent right now. Try again in a moment.')
    for (const u of uploads.values()) if (u.owner === owner) throw new Error('This phone is already sending a picture.')
    const uploadId = randomUUID()
    // Held at once (before any await), so two starts side by side both count.
    const u: Upload = { id: uploadId, owner, size: n, received: 0, path: join(uploadsDir, `${uploadId}.part`), handle: null, timer: null, chain: Promise.resolve(), gone: false }
    uploads.set(uploadId, u)
    touch(u)
    try {
      await ready
      await mkdir(uploadsDir, { recursive: true })
      const h = await open(u.path, 'w')
      if (u.gone) {
        await h.close().catch(() => undefined)
        await rm(u.path, { force: true }).catch(() => undefined)
        throw new Error('The upload was stopped.')
      }
      u.handle = h
    } catch (e) {
      await drop(u)
      throw e
    }
    return { uploadId }
  }
  const uploadChunk = (owner: string, uploadId: unknown, offset: unknown, data: unknown): Promise<{ received: number }> => {
    const u = mine(owner, uploadId)
    if (typeof offset !== 'number' || !Number.isSafeInteger(offset) || offset < 0) throw new Error('The offset must be a whole number of 0 or more.')
    if (typeof data !== 'string' || data.length === 0) throw new Error('The piece must be base64 text.')
    if (data.length > MAX_CHUNK_TEXT) throw new Error(`A piece may hold at most ${PHONE_CHUNK_BYTES} bytes.`)
    if (data.length % 4 !== 0 || !BASE64.test(data)) throw new Error('The piece is not valid base64.')
    return inOrder(u, async () => {
      if (u.gone || !u.handle) throw new Error('That upload is not in progress.')
      if (offset !== u.received) throw new Error(`The piece must start at byte ${u.received}.`)
      const buf = Buffer.from(data, 'base64')
      if (buf.length > PHONE_CHUNK_BYTES) throw new Error(`A piece may hold at most ${PHONE_CHUNK_BYTES} bytes.`)
      if (u.received + buf.length > u.size) throw new Error('The picture is longer than its size said.')
      let written = 0
      while (written < buf.length) {
        const r = await u.handle.write(buf, written, buf.length - written, u.received + written)
        written += r.bytesWritten
      }
      u.received += buf.length
      touch(u)
      return { received: u.received }
    })
  }
  const uploadFinish = (owner: string, uploadId: unknown): Promise<InputInfo> => {
    const u = mine(owner, uploadId)
    return inOrder(u, async () => {
      if (u.gone || !u.handle) throw new Error('That upload is not in progress.')
      if (u.received !== u.size) throw new Error(`Only ${u.received} of ${u.size} bytes have arrived.`)
      let bytes: Buffer
      try {
        await u.handle.close()
        u.handle = null
        bytes = await readFile(u.path)
      } finally {
        await drop(u)
      }
      return d.inputs.add(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength), 'image')
    })
  }
  const release = async (owner: string): Promise<void> => {
    await Promise.all([...uploads.values()].filter((u) => u.owner === owner).map((u) => drop(u)))
  }

  // ---- the channels ----------------------------------------------------------------------------------------------------
  type PhoneHandler = (owner: string, args: unknown[]) => unknown
  const own: Record<string, PhoneHandler> = {
    'phone.settings': (): PhoneSettings => ({ defaultGpu: d.settings.get().defaultGpu }),
    'phone.servers': (): PhoneServer[] => d.servers.list().map((s) => ({ id: s.id, name: s.name, enabled: s.enabled })),
    'phone.jobs': (): PhoneJob[] => phoneJobs(d.scheduler.list()),
    'phone.query': async (_o, [q]): Promise<PhoneItemPage> => {
      const page = d.library.query(parsePhoneQuery(q))
      return { items: await Promise.all(page.items.map(mapItem)), total: page.total }
    },
    'phone.item': async (_o, [itemId]) => {
      const item = d.library.get(id(itemId, 'The picture id'))
      return item ? mapItem(item) : null
    },
    'phone.thumb': (_o, [itemId]) => thumb(id(itemId, 'The picture id')),
    'phone.preview': (_o, [itemId]) => preview(id(itemId, 'The picture id')),
    'phone.chunk': (_o, [itemId, offset]) => chunk(id(itemId, 'The picture id'), offset),
    'phone.uploadStart': (owner, [size]) => uploadStart(owner, size),
    'phone.uploadChunk': (owner, [uploadId, offset, data]) => uploadChunk(owner, uploadId, offset, data),
    'phone.uploadFinish': (owner, [uploadId]) => uploadFinish(owner, uploadId),
    'phone.uploadCancel': async (owner, [uploadId]) => {
      await drop(mine(owner, uploadId))
    }
  }

  const invokeOne = async (owner: string, channel: string, args: unknown[]): Promise<unknown> => {
    if (!PHONE_INVOKE.has(channel)) throw new Error('The phone may not do that.')
    if (channel.startsWith('phone.')) {
      const fn = own[channel]
      if (!fn) throw new Error('The phone may not do that.')
      return fn(owner, args)
    }
    const fn = d.handlers[channel]
    if (!fn) throw new Error('The phone may not do that.')
    const value = await fn(...args)
    if (channel === 'library.setRating') return mapItem(value as LibraryItem)
    return value
  }

  // ---- events ----------------------------------------------------------------------------------------------------------
  let latestJobs: Job[] | null = null
  let jobsTimer: NodeJS.Timeout | null = null
  let lastJobsSent = -Infinity
  const flushJobs = (): void => {
    jobsTimer = null
    const jobs = latestJobs
    latestJobs = null
    if (!jobs || !wanted()) return
    lastJobsSent = now()
    emit('jobs', phoneJobs(jobs))
  }

  let disposed = false
  return {
    version: d.version,
    name: d.name ?? hostname(),
    async invoke(owner, channel, args) {
      if (closed.has(owner)) throw new Error('This phone is disconnected.')
      try {
        return await invokeOne(owner, channel, Array.isArray(args) ? args : [])
      } catch (e) {
        throw phoneError(e)
      } finally {
        // The socket closed while this request ran: let go of what it just took.
        if (closed.has(owner)) await release(owner)
      }
    },
    subscribe(listener) {
      listeners.add(listener)
      return () => {
        listeners.delete(listener)
      }
    },
    async release(owner) {
      closed.add(owner)
      await release(owner)
    },
    jobsChanged(jobs) {
      if (disposed || !wanted()) return
      latestJobs = jobs
      if (jobsTimer) return
      const wait = lastJobsSent + jobsEventMs - now()
      if (wait <= 0) flushJobs()
      else {
        jobsTimer = setTimeout(flushJobs, wait)
        jobsTimer.unref?.()
      }
    },
    serversChanged(status) {
      if (disposed || !wanted()) return
      emit('servers', status)
    },
    libraryAdded(items) {
      if (disposed || !wanted() || !items.length) return
      void Promise.all(items.map(mapItem)).then(
        (mapped) => !disposed && emit('libraryAdded', mapped),
        () => undefined
      )
    },
    uploadCount: () => uploads.size,
    async dispose() {
      disposed = true
      if (jobsTimer) clearTimeout(jobsTimer)
      jobsTimer = null
      await Promise.all([...uploads.values()].map((u) => drop(u)))
    }
  }
}
