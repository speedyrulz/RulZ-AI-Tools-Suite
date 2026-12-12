// What a dataset page must not lose when the page goes (phase 5): the caption savers, the upload queue and the Check / Look
// jobs live here, one set per dataset for the life of the tab. A page that opens again shows them as they are.
import { ApiError, getJson, putRaw, sendJson } from './api'
import {
  CaptionSaver, JOB_POLL_MS, dsPath, errText, jobDone, newUid, uploadFile, UploadCancelled, plural,
  type CaptionBody, type CaptionInfo, type Job, type Picture, type PicturesAnswer, type SaverEnv, type UploadSource
} from './datasetModel'

// ---------------------------------------------------------------- captions

export const saverEnv = (id: string, name: string): SaverEnv => ({
  put: (body: CaptionBody) => sendJson('PUT', dsPath(id, `/caption/${name.split('/').map(encodeURIComponent).join('/')}`), body),
  setTimer: (fn, ms) => setTimeout(fn, ms),
  clearTimer: (h) => clearTimeout(h as ReturnType<typeof setTimeout>)
})

/** The savers of one dataset, by picture name: one per caption, kept while the tab lives. */
export class SaverRegistry {
  private map = new Map<string, CaptionSaver>()
  constructor(private id: string, private make: (id: string, name: string) => SaverEnv = saverEnv) {}

  /** The saver of a picture (made from what the page read when there is none). It never changes a saver that exists. */
  get(p: { name: string; caption: CaptionInfo }): CaptionSaver {
    let s = this.map.get(p.name)
    if (!s) {
      s = new CaptionSaver(this.make(this.id, p.name), p.caption)
      this.map.set(p.name, s)
    }
    return s
  }

  /**
   * A pictures answer arrived (asked at tick `askedAt`): a saver that is saved and has nothing waiting takes what the file
   * said, unless it saved after the question was asked (then the answer is older than the saver).
   */
  sync(pictures: Picture[], askedAt: number): void {
    for (const p of pictures) {
      const s = this.map.get(p.name)
      if (!s || s.unsaved || s.blocking || s.savedAt >= askedAt) continue
      if (s.getSnapshot().text !== p.caption.text) s.reset(p.caption)
    }
  }

  /** Take what a fresh read says for one picture, over whatever the box holds (the person chose Reload). */
  resetOne(p: Picture): void {
    const s = this.map.get(p.name)
    if (s) s.reset(p.caption)
    else this.get(p)
  }

  flushAll(): void {
    this.map.forEach((s) => s.flush())
  }

  /** Wait until no save is out. */
  async settle(): Promise<void> {
    this.flushAll()
    await Promise.all([...this.map.values()].map((s) => s.idle()))
  }

  /** The pictures whose captions need the person (refused or failed saves). */
  blockers(): string[] {
    return [...this.map].filter(([, s]) => s.blocking).map(([n]) => n)
  }

  /** The files were changed by the server (bulk apply, undo): the boxes read again. A box with text of its own is kept. */
  forget(): void {
    this.flushAll()
    for (const [n, s] of [...this.map]) if (!s.unsaved && !s.blocking) this.map.delete(n)
  }

  get unsaved(): number {
    let n = 0
    this.map.forEach((s) => { if (s.unsaved) n++ })
    return n
  }
}

// ---------------------------------------------------------------- jobs

/** One job that is followed: polled every second while it runs, kept when the page goes. */
export class JobStore {
  job: Job | null = null
  private id: string | null = null
  private timer: ReturnType<typeof setTimeout> | null = null
  private listeners = new Set<() => void>()
  private finishers = new Set<(j: Job) => void>()
  private run = 0

  subscribe = (l: () => void): (() => void) => {
    this.listeners.add(l)
    return () => this.listeners.delete(l)
  }

  getSnapshot = (): Job | null => this.job

  /** Called once each time a followed job ends. */
  onFinish(fn: (j: Job) => void): () => void {
    this.finishers.add(fn)
    return () => this.finishers.delete(fn)
  }

  private emit(): void {
    this.listeners.forEach((l) => l())
  }

  track(id: string): void {
    this.stop()
    this.id = id
    this.job = null
    this.emit()
    const mine = ++this.run
    const poll = async () => {
      let next: Job | null = null
      try {
        const r = await getJson<{ job?: Job } & Partial<Job>>(`/api/v1/datasets/jobs/${encodeURIComponent(id)}`)
        next = (r.job ?? r) as Job
      } catch (e) {
        if (e instanceof ApiError && e.status === 404) next = { id, dataset_id: '', kind: 'copy', state: 'failed', progress: 0, text: '', error: 'This job is gone.' }
      }
      if (mine !== this.run) return
      if (next) {
        this.job = next
        this.emit()
        if (jobDone(next)) {
          this.finishers.forEach((f) => f(next as Job))
          return
        }
      }
      this.timer = setTimeout(() => { void poll() }, JOB_POLL_MS)
    }
    void poll()
  }

  private stop(): void {
    this.run++
    if (this.timer != null) clearTimeout(this.timer)
    this.timer = null
  }

  async cancel(): Promise<string | null> {
    if (!this.id) return null
    try {
      await sendJson('POST', `/api/v1/datasets/jobs/${encodeURIComponent(this.id)}/cancel`)
      return null
    } catch (e) {
      return errText(e)
    }
  }

  clear(): void {
    this.stop()
    this.id = null
    this.job = null
    this.emit()
  }

  get running(): boolean {
    return this.job?.state === 'running'
  }
}

// ---------------------------------------------------------------- uploads

export interface UploadItem {
  key: number
  name: string
  size: number
  sent: number
  state: 'waiting' | 'sending' | 'done' | 'failed' | 'cancelled'
  replaced: boolean
  error: string | null
  /** Where a failed piece starts: Resume continues there. */
  resumeAt: number
  /** The file's own id for the server: the same across retries and Resume; a restart changes it. */
  uid: string
  file: UploadSource
}

/** Has a file of this name and size arrived whole? (The pictures list: the lost answer of a last piece.) */
async function thereAlready(id: string, name: string, size: number): Promise<boolean> {
  for (let offset = 0, page = 0; page < 100; page++) {
    const r = await getJson<PicturesAnswer>(dsPath(id, `/pictures?offset=${offset}&limit=96`)).catch(() => null)
    if (!r) return false
    const hit = r.pictures.find((p) => p.name === name)
    if (hit) return hit.bytes === size
    offset += r.pictures.length
    if (r.pictures.length === 0 || offset >= r.total) return false
  }
  return false
}

export interface UploadHttp {
  put(id: string, name: string, offset: number, total: number, piece: Blob, uid: string, signal: AbortSignal): Promise<{ replaced?: boolean } | null>
  there(id: string, name: string, size: number): Promise<boolean>
}

export const uploadHttp: UploadHttp = {
  put: (id, name, offset, total, piece, uid, signal) =>
    putRaw<{ replaced?: boolean } | null>(dsPath(id, `/upload?name=${encodeURIComponent(name)}&offset=${offset}&total=${total}&uid=${uid}`), piece, signal),
  there: thereAlready
}

/** The files of one dataset go one after another, in pieces of 8 MiB, whether or not its page is open. */
export class UploadStore {
  items: UploadItem[] = []
  private listeners = new Set<() => void>()
  private running = false
  private key = 0
  private abort = new Map<number, AbortController>()
  private stopped = new Set<number>()
  private onDone: () => void = () => undefined
  private snap: { items: UploadItem[]; busy: boolean } | null = null
  sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms))

  constructor(private id: string, private http: UploadHttp = uploadHttp) {}

  subscribe = (l: () => void): (() => void) => {
    this.listeners.add(l)
    return () => this.listeners.delete(l)
  }

  getSnapshot = (): { items: UploadItem[]; busy: boolean } => {
    this.snap ??= { items: this.items, busy: this.busy }
    return this.snap
  }

  /** Called after each file arrives (the page that is open reads its list again). */
  setOnDone(fn: () => void): void {
    this.onDone = fn
  }

  get busy(): boolean {
    return this.items.some((i) => i.state === 'sending' || i.state === 'waiting')
  }

  private emit(): void {
    this.snap = null
    this.listeners.forEach((l) => l())
  }

  private patch(k: number, p: Partial<UploadItem>): void {
    this.items = this.items.map((i) => (i.key === k ? { ...i, ...p } : i))
    this.emit()
  }

  add(files: UploadSource[]): void {
    const fresh = files.map((f): UploadItem => ({ key: ++this.key, name: f.name, size: f.size, sent: 0, state: 'waiting', replaced: false, error: null, resumeAt: 0, uid: newUid(), file: f }))
    this.items = [...this.items, ...fresh]
    this.emit()
    void this.pump()
  }

  resume(k: number): void {
    this.stopped.delete(k)
    this.patch(k, { state: 'waiting', error: null })
    void this.pump()
  }

  /** Stop one file: a waiting one never starts, a sending one is cut off. */
  cancel(k: number): void {
    const it = this.items.find((i) => i.key === k)
    if (!it || (it.state !== 'waiting' && it.state !== 'sending' && it.state !== 'failed')) return
    this.stopped.add(k)
    this.abort.get(k)?.abort()
    if (it.state !== 'sending') this.patch(k, { state: 'cancelled', error: null })
  }

  cancelAll(): void {
    for (const i of this.items) this.cancel(i.key)
  }

  clear(): void {
    this.items = this.items.filter((i) => i.state === 'sending' || i.state === 'waiting')
    this.emit()
  }

  private async pump(): Promise<void> {
    if (this.running) return
    this.running = true
    try {
      for (;;) {
        const next = this.items.find((i) => i.state === 'waiting')
        if (!next) break
        if (this.stopped.has(next.key)) { this.patch(next.key, { state: 'cancelled' }); continue }
        const ac = new AbortController()
        this.abort.set(next.key, ac)
        this.patch(next.key, { state: 'sending', error: null })
        try {
          const r = await uploadFile(next.file, {
            put: (name, offset, total, piece, uid) => this.http.put(this.id, name, offset, total, piece, uid, ac.signal),
            sleep: this.sleep,
            onProgress: (sent) => this.patch(next.key, { sent }),
            cancelled: () => this.stopped.has(next.key),
            uidChanged: (uid) => this.patch(next.key, { uid }),
            alreadyThere: (name, size) => this.http.there(this.id, name, size)
          }, next.resumeAt, this.items.find((i) => i.key === next.key)?.uid)
          this.patch(next.key, { state: 'done', sent: next.size, replaced: r.replaced })
          this.onDone()
        } catch (e) {
          if (e instanceof UploadCancelled || this.stopped.has(next.key)) this.patch(next.key, { state: 'cancelled', error: null })
          else {
            const at = (e as { offset?: number }).offset ?? 0
            this.patch(next.key, { state: 'failed', error: errText(e, 'The upload failed'), resumeAt: at, sent: at })
          }
        } finally {
          this.abort.delete(next.key)
        }
      }
    } finally {
      this.running = false
    }
  }
}

// ---------------------------------------------------------------- one set per dataset

export interface DatasetStores {
  savers: SaverRegistry
  uploads: UploadStore
  check: JobStore
  look: JobStore
}

const all = new Map<string, DatasetStores>()

export function storesFor(id: string): DatasetStores {
  let s = all.get(id)
  if (!s) {
    s = { savers: new SaverRegistry(id), uploads: new UploadStore(id), check: new JobStore(), look: new JobStore() }
    all.set(id, s)
  }
  return s
}

/** Forget everything kept (tests). */
export function forgetDatasetStores(): void {
  all.clear()
}

/** Is something of this dataset still going or unsaved? The words to ask with, or null. */
export function leaveWarning(id: string): string | null {
  const s = all.get(id)
  if (!s) return null
  const parts: string[] = []
  if (s.savers.unsaved > 0) parts.push(`${plural(s.savers.unsaved, 'caption')} ${s.savers.unsaved === 1 ? 'is' : 'are'} not saved`)
  if (s.uploads.busy) parts.push('uploads are still running and will be stopped')
  return parts.length ? `${parts.join(', and ')}. Leave anyway?` : null
}

/** Ask before leaving a dataset page that has unsaved captions or running uploads; a yes stops the uploads. */
export function confirmLeave(id: string, ask: (text: string) => boolean = (t) => window.confirm(t)): boolean {
  const w = leaveWarning(id)
  if (!w) return true
  if (!ask(w)) return false
  all.get(id)?.uploads.cancelAll()
  return true
}

/** Any dataset with unsaved captions or running uploads (the browser's own leave prompt). */
export function anythingUnsaved(): boolean {
  for (const id of all.keys()) if (leaveWarning(id)) return true
  return false
}
