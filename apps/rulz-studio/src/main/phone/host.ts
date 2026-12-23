// What the phone may call and what it is sent (contract: src/shared/phone.ts). No Electron imports here, so tests can
// run it: src/main/index.ts passes the window's own handlers, the library, the scheduler and the picture helpers.
//
// Rules: only PHONE_INVOKE channels are answered. The non-phone ones run the window's handler of the same name (same
// argument checks) and their answers are mapped so nothing with a path leaves this computer. The phone.* ones check
// every argument here and find files only by library id, never by a path from the phone.
import { createHash, randomUUID } from 'node:crypto'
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
import type { InputInfo, Job, JobSettings, LibraryItem, LibraryQuery, ServerConfig, ServerStatus, StudioSettings } from '@shared/types'
import { WORKFLOW_RECIPE_ID } from '@shared/workflows'
import type { InputStore, Library, Scheduler } from '../contracts'
import type { Handler } from '../ipc'
import { isRentalServerId } from '../rental/contract'
import { id, int, isRecord, text } from '../validate'
import type { PhoneHost } from './server'

/** Size of the library's own thumbnails (library/index.ts THUMB_PX); used for a video's frame too. */
const THUMB_PX = 384
/** Preview files kept in <userData>/phone-previews (oldest by mtime go first). */
export const PHONE_PREVIEWS_KEEP = 300
/** An upload nobody added to for this long is dropped. */
export const PHONE_UPLOAD_IDLE_MS = 2 * 60_000
/** Pictures (previews, thumbnails, video frames) made or read for phones at once, over all phones; the rest wait. */
export const PHONE_PICTURE_JOBS = 2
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
  /** Tests: awaited just before an upload piece is written and before a finished upload is read (to hold them). */
  uploadHooks?: { beforeWrite?: () => Promise<void>; beforeRead?: () => Promise<void> }
}

export interface StudioPhoneHost extends PhoneHost {
  /** Call after the window got its jobs event (scheduler onJobs): phones get it throttled and slim. */
  jobsChanged(jobs: Job[]): void
  serversChanged(status: ServerStatus[]): void
  libraryAdded(items: LibraryItem[]): void
  /** Uploads in progress (tests). */
  uploadCount(): number
  /** Disconnected owners still remembered (tests: the set must not grow forever). */
  closedCount(): number
  dispose(): Promise<void>
}

// ---------------------------------------------------------------------------------------------
// Mapping: field by field, so a new field on Job or LibraryItem never reaches the phone by accident
// ---------------------------------------------------------------------------------------------
/** How server ids and texts look to the phone: a hand-added server's id ('manual:<url>') carries its LAN address, so
 *  the phone gets an opaque one, and server addresses in messages become the server's name. */
export interface PhoneServerView {
  serverId(id: string): string
  text(s: string): string
}
const PLAIN_VIEW: PhoneServerView = { serverId: (id) => id, text: (s) => scrubPaths(scrubAddresses(s)) }

/** A rented card costs money by the hour, so it is the computer's alone: the phone neither sees nor uses it. What ran on
 *  it is an ordinary job or picture there, with this as its server: no label, no price, no card to choose. */
export const PHONE_RENTAL = 'Rental'
const NO_RENTAL = 'A rented card can only be used on the computer.'
/** A rental by its real id, or by what the phone got in its place. Loose on purpose: nothing else looks like this. */
const namesRental = (v: unknown): boolean => typeof v === 'string' && /^\s*rental\s*(?::|$)/i.test(v)
const scrubRentals = (s: string): string => s.replace(/rental:[A-Za-z0-9._-]+/gi, PHONE_RENTAL)

const SOME_SERVER = 'a server'
/** Addresses of machines on this network (a server removed from the list since): http(s) URLs whose host is an IP
 *  address, localhost, a Tailscale (.ts.net) name or a single-label name, and bare <IPv4>:<port>, become "a server".
 *  Public names (huggingface.co) stay. */
export function scrubAddresses(s: string): string {
  return s
    .replace(/\b(?:https?|wss?):\/\/(\[[0-9A-Fa-f:.]+\]|[^\s/:'"<>?#]+)(:\d{1,5})?/gi, (m, host: string) => {
      const h = host.toLowerCase()
      const local =
        h.startsWith('[') || /^\d{1,3}(\.\d{1,3}){3}$/.test(h) || h === 'localhost' || h.endsWith('.ts.net') || h.endsWith('.localhost') || !h.includes('.')
      return local ? SOME_SERVER : m
    })
    .replace(/(^|[^\w.:/-])\d{1,3}(?:\.\d{1,3}){3}:\d{1,5}\b/g, (_m, pre: string) => pre + SOME_SERVER)
}

/** 'manual:<url>' -> 'manual:<first 12 hex of sha256(url)>'; a rental -> 'Rental'; every other id as it is. */
export function opaqueServerId(id: string): string {
  if (isRentalServerId(id)) return PHONE_RENTAL
  return id.startsWith('manual:') ? `manual:${createHash('sha256').update(id.slice('manual:'.length)).digest('hex').slice(0, 12)}` : id
}

export function serverView(servers: ServerConfig[]): PhoneServerView {
  // longest first, so 'http://h:1' inside 'http://h:10' never wins
  const swaps = servers
    .flatMap((c) => {
      const name = c.source === 'rental' ? PHONE_RENTAL : c.name
      const out: [string, string][] = [[c.url, name]]
      if (c.id !== c.url) out.push([c.id, name])
      const bare = c.url.replace(/^https?:\/\//i, '')
      if (bare && bare !== c.url) out.push([bare, name])
      return out
    })
    .filter(([from]) => from.length > 0)
    .sort((a, b) => b[0].length - a[0].length)
  return {
    serverId: opaqueServerId,
    text: (s) => {
      let out = s
      for (const [from, to] of swaps) out = out.split(from).join(to)
      return scrubPaths(scrubAddresses(scrubRentals(out)))
    }
  }
}

/** What a workflow picture or job was made with stays on this computer: the phone gets the id that says so, and no
 *  value, model or LoRA. Looked for both ways, so a damaged settings file does not open a gap. The one exception is
 *  phone.chunk, "save the original": that is the file as it is, with whatever ComfyUI wrote into it. */
const isWorkflow = (s: JobSettings): boolean => s.recipeId === WORKFLOW_RECIPE_ID || s.workflow !== undefined
const bareWorkflow = (s: JobSettings): JobSettings => ({
  recipeId: WORKFLOW_RECIPE_ID,
  recipeVersion: s.recipeVersion,
  variantId: WORKFLOW_RECIPE_ID,
  values: {},
  models: {},
  loras: []
})

export function phoneJob(j: Job, view: PhoneServerView = PLAIN_VIEW): PhoneJob {
  const hidden = isWorkflow(j.settings)
  const rented = isRentalServerId(j.pinnedServerId) || isRentalServerId(j.serverId)
  const out: PhoneJob = {
    id: j.id,
    batchId: j.batchId,
    index: j.index,
    state: j.state,
    recipeId: hidden ? WORKFLOW_RECIPE_ID : j.settings.recipeId,
    prompt: hidden ? '' : String(j.settings.values.prompt ?? '').slice(0, 200),
    createdAt: j.createdAt,
    resultIds: [...j.resultIds],
    decoding: !!j.sampling?.doneAt && !FINISHED.has(j.state),
    test: !!j.testId
  }
  const seed = j.settings.values.seed
  if (typeof seed === 'number' && !hidden) out.seed = seed
  if (rented) out.serverId = PHONE_RENTAL
  else if (j.serverId) out.serverId = view.serverId(j.serverId)
  // a wait reason can quote the server too (a fetch that failed), so a workflow's says only where to look
  // (a rental's reasons can name its label, its card or its price)
  if (j.waitReason) out.waitReason = hidden || rented ? 'Waiting. The reason is in the queue on the computer.' : view.text(j.waitReason)
  if (j.startedAt !== undefined) out.startedAt = j.startedAt
  if (j.finishedAt !== undefined) out.finishedAt = j.finishedAt
  if (j.progress) out.progress = { value: j.progress.value, max: j.progress.max }
  // the server's own error can quote a value (a model file it does not have, say)
  if (j.error) {
    out.error = hidden
      ? 'The workflow failed. The reason is in the queue on the computer.'
      : rented
        ? 'This failed on the rented card. The reason is in the queue on the computer.'
        : view.text(j.error)
  }
  return out
}

/** Unfinished jobs plus the newest PHONE_RECENT_JOBS finished ones, and every other job of their batches (so the phone
 *  always sees whole batches and counts them right), newest first. */
export function phoneJobs(jobs: Job[], view: PhoneServerView = PLAIN_VIEW): PhoneJob[] {
  const open = jobs.filter((j) => !FINISHED.has(j.state))
  const done = jobs
    .filter((j) => FINISHED.has(j.state))
    .sort((a, b) => (b.finishedAt ?? b.createdAt) - (a.finishedAt ?? a.createdAt))
    .slice(0, PHONE_RECENT_JOBS)
  const batches = new Set([...open, ...done].map((j) => j.batchId))
  return jobs
    .filter((j) => batches.has(j.batchId))
    .sort((a, b) => b.createdAt - a.createdAt || a.index - b.index)
    .map((j) => phoneJob(j, view))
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
  const hidden = isWorkflow(item.settings)
  const rented = isRentalServerId(item.server.id)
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
    settings: hidden ? bareWorkflow(item.settings) : structuredClone(item.settings),
    sentPrompt: hidden ? '' : item.sentPrompt,
    serverId: opaqueServerId(item.server.id),
    serverName: rented ? PHONE_RENTAL : item.server.name,
    rating: item.rating,
    tags: [...item.tags],
    bytes,
    mime: mimeOf(item.file)
  }
  if (item.server.gpuName && !rented) out.gpuName = item.server.gpuName
  if (item.sourceItemId) out.sourceItemId = item.sourceItemId
  if (typeof item.timings.execS === 'number') out.execS = item.timings.execS
  if (item.video) out.video = { fps: item.video.fps, frames: item.video.frames, durationS: item.video.durationS }
  return out
}

/** Takes Windows paths (C:\..., \\server\...) out of a message meant for the phone. */
const FILE = '(a file on the computer)'
/** Takes paths on this computer out of a message meant for the phone: Windows paths (spaces included, to the end of
 *  the line or the next quote), \\?\ and UNC paths, file: URLs, and the POSIX paths of WSL and Linux servers. Taking
 *  out too much is fine; leaving a path in is not. */
export function scrubPaths(s: string): string {
  return s
    .replace(/file:\/\/[^\r\n'"<>]*/gi, FILE)
    .replace(/\\\\[^\r\n'"<>|]+/g, FILE)
    .replace(/(^|[^A-Za-z0-9])[A-Za-z]:[\\/][^\r\n'"<>|]*/g, (_m, pre: string) => pre + FILE)
    .replace(/(^|[^A-Za-z0-9.:/~-])\/(home|mnt|root|Users|tmp|opt|usr|var|workspace)(\/[^\r\n'"<>|]*|(?=[\s'"]|$))/g, (_m, pre: string) => pre + FILE)
    // any other absolute path of two or more parts, where a path can start (not inside a URL, not "1/2")
    .replace(/(^|[\s'"(=:])\/[^/\s'"<>|:]+\/[^\r\n'"<>|]*/g, (_m, pre: string) => pre + FILE)
}

/** What names servers one by one (statuses, checks), without the rented card. */
function withoutRental<T>(list: T[], idOf: (x: T) => unknown): T[] {
  return list.filter((x) => !isRentalServerId(idOf(x)))
}

/** A ServerStatus for the phone: an opaque id for a hand-added server, its error without paths or addresses. */
function scrubStatus(s: ServerStatus, view: PhoneServerView = PLAIN_VIEW): ServerStatus {
  const out = { ...s, id: view.serverId(s.id) }
  if (s.error) out.error = view.text(s.error)
  return out
}

/** recipes.check answers: opaque server ids, bad values and messages without paths or addresses. */
function scrubChecks(v: unknown, view: PhoneServerView = PLAIN_VIEW): unknown {
  if (!Array.isArray(v)) return v
  return withoutRental(v, (c) => (isRecord(c) ? c.serverId : undefined)).map((c) => {
    if (!isRecord(c)) return c
    const out: Record<string, unknown> = { ...c }
    if (typeof out.serverId === 'string') out.serverId = view.serverId(out.serverId)
    for (const k of ['error', 'message']) if (typeof out[k] === 'string') out[k] = view.text(out[k] as string)
    if (Array.isArray(out.badValues)) {
      out.badValues = out.badValues.map((b) => {
        if (!isRecord(b)) return b
        const bv: Record<string, unknown> = { ...b }
        for (const k of ['value', 'reason', 'error', 'message']) if (typeof bv[k] === 'string') bv[k] = view.text(bv[k] as string)
        return bv
      })
    }
    return out
  })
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
  /** uploadFinish is storing it: the slot stays taken until the input store has answered. */
  finishing: boolean
  /** The input store has the picture: too late to cancel. */
  storing: boolean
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
  /** Requests running now, per owner. */
  const running = new Map<string, number>()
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

  // ---- one queue for picture work over all phones -----------------------------------------------------------------------
  // Making previews and video frames takes the main process's time and memory: at most PHONE_PICTURE_JOBS run at once,
  // the rest wait their turn, and the waiting requests of a phone that has gone are dropped without running.
  interface PictureTask {
    owner: string
    run: () => Promise<string | null>
    resolve: (v: string | null) => void
    reject: (e: unknown) => void
  }
  const pictureQueue: PictureTask[] = []
  let picturesRunning = 0
  const nextPicture = (): void => {
    while (picturesRunning < PHONE_PICTURE_JOBS && pictureQueue.length) {
      const t = pictureQueue.shift()!
      if (closed.has(t.owner)) {
        t.reject(new Error('This phone is disconnected.'))
        continue
      }
      picturesRunning++
      t.run()
        .then(t.resolve, t.reject)
        .finally(() => {
          picturesRunning--
          nextPicture()
        })
    }
  }
  const pictureSlot = (owner: string, run: () => Promise<string | null>): Promise<string | null> =>
    new Promise((resolve, reject) => {
      pictureQueue.push({ owner, run, resolve, reject })
      nextPicture()
    })
  /** A phone has gone: its waiting picture requests are answered (to nobody) without running. */
  function dropQueuedPictures(owner: string): void {
    for (let i = pictureQueue.length - 1; i >= 0; i--) {
      if (pictureQueue[i].owner !== owner) continue
      const [t] = pictureQueue.splice(i, 1)
      t.reject(new Error('This phone is disconnected.'))
    }
  }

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
  /** Closes the temp file and deletes it; a delete refused while something still had it open is tried once more. */
  const cleanup = async (u: Upload): Promise<void> => {
    const h = u.handle
    u.handle = null
    await h?.close().catch(() => undefined)
    try {
      await rm(u.path, { force: true })
    } catch {
      await new Promise((r) => setTimeout(r, 100))
      await rm(u.path, { force: true }).catch(() => undefined)
    }
  }
  /** Ends an upload (cancel, disconnect, idle, dispose). The file is closed and deleted on the upload's own chain, after
   *  any piece being written or the finish being read, never under them. */
  const drop = (u: Upload): Promise<void> => {
    if (!u.gone) {
      u.gone = true
      if (!u.finishing) uploads.delete(u.id) // a finishing upload frees its slot when the store has answered
      if (u.timer) clearTimeout(u.timer)
      u.timer = null
    }
    // A finishing upload deletes its own file and checks `gone` after reading it (so nothing is stored); waiting for its
    // chain here would wait for the input store too.
    if (u.finishing) return Promise.resolve()
    return inOrder(u, () => cleanup(u))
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
  function inOrder<T>(u: Upload, fn: () => Promise<T>): Promise<T> {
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
    const u: Upload = { id: uploadId, owner, size: n, received: 0, path: join(uploadsDir, `${uploadId}.part`), handle: null, timer: null, chain: Promise.resolve(), gone: false, finishing: false, storing: false }
    uploads.set(uploadId, u)
    // Opening runs on the upload's chain too, so a drop meanwhile waits for it and then deletes the file.
    await inOrder(u, async () => {
      await ready
      await mkdir(uploadsDir, { recursive: true })
      const h = await open(u.path, 'w')
      u.handle = h
      if (u.gone) throw new Error('The upload was stopped.')
      touch(u) // the idle clock starts once the file is open (a slow disk must not drop the upload while opening)
    }).catch(async (e) => {
      await drop(u)
      throw e
    })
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
      await d.uploadHooks?.beforeWrite?.()
      let written = 0
      while (written < buf.length) {
        const r = await u.handle.write(buf, written, buf.length - written, u.received + written)
        written += r.bytesWritten
      }
      u.received += buf.length
      if (!u.gone) touch(u)
      return { received: u.received }
    })
  }
  const uploadFinish = (owner: string, uploadId: unknown): Promise<InputInfo> => {
    const u = mine(owner, uploadId)
    return inOrder(u, async () => {
      if (u.gone || !u.handle) throw new Error('That upload is not in progress.')
      if (u.received !== u.size) throw new Error(`Only ${u.received} of ${u.size} bytes have arrived.`)
      u.finishing = true
      if (u.timer) clearTimeout(u.timer)
      u.timer = null
      try {
        let bytes: Buffer
        try {
          await u.handle.close()
          u.handle = null
          await d.uploadHooks?.beforeRead?.()
          bytes = await readFile(u.path)
        } finally {
          await cleanup(u) // the temp file goes now (already on the chain); the slot stays until the store has answered
        }
        // cancelled (or the phone left) while the file was read: nothing is stored
        if (u.gone) throw new Error('The upload was cancelled.')
        u.storing = true
        return await d.inputs.add(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength), 'image')
      } finally {
        u.gone = true
        uploads.delete(u.id)
      }
    })
  }
  const release = async (owner: string): Promise<void> => {
    dropQueuedPictures(owner)
    await Promise.all([...uploads.values()].filter((u) => u.owner === owner).map((u) => drop(u)))
  }

  // ---- the channels ----------------------------------------------------------------------------------------------------
  const view = (): PhoneServerView => serverView(d.servers.list())
  /** A server id from the phone: its opaque 'manual:<hash>' back to the real id; any other as it is. Every channel that
   *  takes a server id goes through here, so a rental is refused here, however it is written. */
  const realServerId = (v: unknown): unknown => {
    if (namesRental(v)) throw new Error(NO_RENTAL)
    if (typeof v !== 'string' || !/^manual:[0-9a-f]{12}$/.test(v)) return v
    const c = d.servers.list().find((s) => opaqueServerId(s.id) === v)
    if (!c) throw new Error('That server is not in the list.')
    return c.id
  }
  /** An extension goes on from a clip stored on this computer: the phone neither sees that recipe nor queues it (the
   *  window's own list says which recipes extend a clip). */
  const NO_EXTEND = 'A clip can only be extended on the computer.'
  const extendIds = (): Set<string> => {
    try {
      const list = d.handlers['recipes.list']?.()
      return new Set(Array.isArray(list) ? list.filter((r) => isRecord(r) && r.task === 'extend-video' && typeof r.id === 'string').map((r) => (r as { id: string }).id) : [])
    } catch {
      return new Set()
    }
  }
  /** Settings the phone may not queue: those of an extension, or any that carry a clip. */
  const refuseExtend = (settings: unknown): void => {
    if (!isRecord(settings)) return
    if (typeof settings.recipeId === 'string' && extendIds().has(settings.recipeId)) throw new Error(NO_EXTEND)
    if (isRecord(settings.values) && settings.values.clip !== undefined && settings.values.clip !== '') throw new Error(NO_EXTEND)
  }
  /** The arguments of a window handler, with the phone's server ids made real. */
  const realArgs = (channel: string, args: unknown[]): unknown[] => {
    const a = [...args]
    if (channel === 'queue.submit' && isRecord(a[0])) {
      refuseExtend(a[0].settings)
      a[0] = { ...a[0], gpu: realServerId(a[0].gpu) }
    }
    if (channel === 'recipes.check' && typeof a[0] === 'string' && extendIds().has(a[0])) throw new Error(NO_EXTEND)
    if (channel === 'models.list' && a[1] !== undefined) a[1] = realServerId(a[1])
    if (channel === 'models.loras' && a[0] !== undefined) a[0] = realServerId(a[0])
    return a
  }

  type PhoneHandler = (owner: string, args: unknown[]) => unknown
  const own: Record<string, PhoneHandler> = {
    'phone.settings': (): PhoneSettings => {
      const { defaultGpu } = d.settings.get()
      return { defaultGpu: isRentalServerId(defaultGpu) ? 'both' : opaqueServerId(defaultGpu) }
    },
    'phone.servers': (): PhoneServer[] => withoutRental(d.servers.list(), (s) => s.id).map((s) => ({ id: opaqueServerId(s.id), name: s.name, enabled: s.enabled })),
    'phone.jobs': (): PhoneJob[] => phoneJobs(d.scheduler.list(), view()),
    'phone.query': async (_o, [q]): Promise<PhoneItemPage> => {
      const page = d.library.query(parsePhoneQuery(q), { hideWorkflowText: true })
      return { items: await Promise.all(page.items.map(mapItem)), total: page.total }
    },
    'phone.item': async (_o, [itemId]) => {
      const item = d.library.get(id(itemId, 'The picture id'))
      return item ? mapItem(item) : null
    },
    'phone.thumb': (owner, [itemId]) => {
      const pid = id(itemId, 'The picture id')
      return pictureSlot(owner, () => thumb(pid))
    },
    'phone.preview': (owner, [itemId]) => {
      const pid = id(itemId, 'The picture id')
      return pictureSlot(owner, () => preview(pid))
    },
    'phone.chunk': (_o, [itemId, offset]) => chunk(id(itemId, 'The picture id'), offset),
    'phone.uploadStart': (owner, [size]) => uploadStart(owner, size),
    'phone.uploadChunk': (owner, [uploadId, offset, data]) => uploadChunk(owner, uploadId, offset, data),
    'phone.uploadFinish': (owner, [uploadId]) => uploadFinish(owner, uploadId),
    'phone.uploadCancel': async (owner, [uploadId]) => {
      const u = mine(owner, uploadId)
      // the input store already has it: saying "cancelled" would be wrong (a disconnect just lets it finish)
      if (u.storing) throw new Error('The picture is already being stored.')
      await drop(u)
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
    const value = await fn(...realArgs(channel, args))
    if (channel === 'library.setRating') return mapItem(value as LibraryItem)
    if (channel === 'servers.status') {
      const v = view()
      return Array.isArray(value) ? withoutRental(value as ServerStatus[], (s) => s.id).map((s) => scrubStatus(s, v)) : value
    }
    if (channel === 'recipes.check') return scrubChecks(value, view())
    if (channel === 'recipes.list') return Array.isArray(value) ? value.filter((r) => !(isRecord(r) && r.task === 'extend-video')) : value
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
    emit('jobs', phoneJobs(jobs, view()))
  }

  let disposed = false
  return {
    version: d.version,
    name: d.name ?? hostname(),
    async invoke(owner, channel, args) {
      if (closed.has(owner)) throw new Error('This phone is disconnected.')
      running.set(owner, (running.get(owner) ?? 0) + 1)
      try {
        return await invokeOne(owner, channel, Array.isArray(args) ? args : [])
      } catch (e) {
        const err = phoneError(e)
        throw new Error(view().text(err.message))
      } finally {
        // The socket closed while this request ran: let go of what it just took.
        if (closed.has(owner)) await release(owner)
        running.set(owner, (running.get(owner) ?? 1) - 1)
        if (!running.get(owner)) {
          running.delete(owner)
          closed.delete(owner) // nothing of it runs any more and its uploads are gone: forget it
        }
      }
    },
    subscribe(listener) {
      listeners.add(listener)
      return () => {
        listeners.delete(listener)
      }
    },
    async release(owner) {
      // Remembered only while a request of it still runs (the server sends nothing from a closed socket anyway).
      if (running.has(owner)) closed.add(owner)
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
      const v = view()
      emit('servers', withoutRental(status, (s) => s.id).map((st) => scrubStatus(st, v)))
    },
    libraryAdded(items) {
      if (disposed || !wanted() || !items.length) return
      void Promise.all(items.map(mapItem)).then(
        (mapped) => !disposed && emit('libraryAdded', mapped),
        () => undefined
      )
    },
    uploadCount: () => uploads.size,
    closedCount: () => closed.size,
    async dispose() {
      disposed = true
      if (jobsTimer) clearTimeout(jobsTimer)
      jobsTimer = null
      await Promise.all([...uploads.values()].map((u) => drop(u)))
    }
  }
}
