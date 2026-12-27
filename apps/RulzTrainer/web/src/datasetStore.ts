// What a dataset page must not lose when the page goes (phase 5): the caption savers, the upload queue and the Check / Look
// jobs live here, one set per dataset for the life of the tab. A page that opens again shows them as they are.
import { ApiError, getJson, putRaw, sendJson } from './api'
import {
  CaptionSaver, JOB_POLL_MS, dsPath, errText, jobDone, moveErrors, newUid, tick, uploadFile, UploadCancelled, plural,
  type AsideAnswer, type BackAnswer, type CaptionBody, type CaptionInfo, type Job, type Picture, type PicturesAnswer, type Plan, type SaverEnv,
  type UploadSource
} from './datasetModel'
import { dismiss, toast, toastShown } from './toast'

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

  /** The saver a picture has, if any. */
  peek(name: string): CaptionSaver | undefined {
    return this.map.get(name)
  }

  /** The picture left the dataset: its box is forgotten (a later picture of this name starts from its own file). */
  drop(name: string): void {
    this.map.delete(name)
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

/** While files go, the page hears of it at most this often: with thousands in the list every redraw is slow. */
export const UPLOAD_DRAW_MS = 200
/** While files go, the page reads its lists again at most this often (and once more when the queue is through). */
export const UPLOAD_READ_MS = 2000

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
  /** Runs while a change waits to be shown (`unshown`), or an arrival to be told (`untold`). */
  private showTimer: ReturnType<typeof setTimeout> | null = null
  private unshown = false
  private tellTimer: ReturnType<typeof setTimeout> | null = null
  private untold = false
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

  /** Called when files arrived (the page that is open reads its list again): at once, then at most every UPLOAD_READ_MS, and at the end. */
  setOnDone(fn: () => void): void {
    this.onDone = fn
  }

  get busy(): boolean {
    return this.items.some((i) => i.state === 'sending' || i.state === 'waiting')
  }

  /** Tell the listeners now (what the person did, and the end of the queue). */
  private emit(): void {
    if (this.showTimer != null) clearTimeout(this.showTimer)
    this.showTimer = null
    this.unshown = false
    this.snap = null
    this.listeners.forEach((l) => l())
  }

  /** Tell the listeners of the queue's own progress: at once, then at most every UPLOAD_DRAW_MS. */
  private progress(): void {
    this.snap = null
    if (this.showTimer != null) {
      this.unshown = true
      return
    }
    this.emit()
    this.showTimer = setTimeout(() => {
      this.showTimer = null
      if (this.unshown) this.progress()
    }, UPLOAD_DRAW_MS)
  }

  private arrived(): void {
    if (this.tellTimer != null) {
      this.untold = true
      return
    }
    this.untold = false
    this.onDone()
    this.tellTimer = setTimeout(() => {
      this.tellTimer = null
      if (this.untold) this.arrived()
    }, UPLOAD_READ_MS)
  }

  private patch(k: number, p: Partial<UploadItem>): void {
    this.items = this.items.map((i) => (i.key === k ? { ...i, ...p } : i))
    this.progress()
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
    this.emit()
    void this.pump()
  }

  /** Stop one file: a waiting one never starts, a sending one is cut off. */
  cancel(k: number): void {
    const it = this.items.find((i) => i.key === k)
    if (!it || (it.state !== 'waiting' && it.state !== 'sending' && it.state !== 'failed')) return
    this.stopped.add(k)
    this.abort.get(k)?.abort()
    if (it.state !== 'sending') {
      this.patch(k, { state: 'cancelled', error: null })
      this.emit()
    }
  }

  /** As cancel() for every file, in one pass: thousands may wait. */
  cancelAll(): void {
    this.items = this.items.map((i) => {
      if (i.state !== 'waiting' && i.state !== 'sending' && i.state !== 'failed') return i
      this.stopped.add(i.key)
      return i.state === 'sending' ? i : { ...i, state: 'cancelled', error: null }
    })
    this.abort.forEach((a) => a.abort())
    this.emit()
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
          this.arrived()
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
      this.emit()
      if (this.tellTimer != null) clearTimeout(this.tellTimer)
      this.tellTimer = null
      if (this.untold) {
        this.untold = false
        this.onDone()
      }
    }
  }
}

// ---------------------------------------------------------------- set aside

/** The card a move is about: a picture of the dataset, or a set aside one (two name spaces). */
export const asideKey = (name: string, moved: boolean): string => `${moved ? 'back' : 'out'}:${name}`

/** Is `name` the numbered form (a_2.png) of `asked` (a.png)? */
function numberedFrom(name: string, asked: string): boolean {
  const dot = asked.lastIndexOf('.')
  const stem = asked.slice(0, dot)
  const ext = asked.slice(dot)
  return name.startsWith(`${stem}_`) && name.endsWith(ext) && /^\d+$/.test(name.slice(stem.length + 1, name.length - ext.length))
}

export interface AsideState {
  /** Cards whose move is queued or running: their buttons wait and their caption box is read-only. */
  busy: ReadonlySet<string>
  /** Cards that moved, with the tick they did: a list read before that does not show them again. */
  gone: ReadonlyMap<string, number>
}

/**
 * Set aside and Restore of single pictures. The server refuses a second move while one runs, so the clicks wait here and are
 * sent one after another, whether or not the page is open. A caption being typed is saved before its picture moves. The
 * pictures set aside while the message is up are undone by its one Undo.
 */
export class AsideStore {
  private state: AsideState = { busy: new Set(), gone: new Map() }
  private listeners = new Set<() => void>()
  private chain: Promise<void> = Promise.resolve()
  private batch: { toast: number; names: string[]; places: string[]; refs: boolean } | null = null
  private onDone: (refs: boolean) => void = () => undefined
  private onLeft: (name: string) => void = () => undefined

  constructor(private id: string, private savers: SaverRegistry, private settings: () => Promise<unknown> = () => Promise.resolve()) {}

  subscribe = (l: () => void): (() => void) => {
    this.listeners.add(l)
    return () => this.listeners.delete(l)
  }

  getSnapshot = (): AsideState => this.state

  /** Called after each move (the page that is open reads its lists again; `refs`: Face / Body ticks were taken out).
   *  `left`: called with the name of each picture that was set aside. */
  setOnDone(fn: (refs: boolean) => void, left: (name: string) => void = () => undefined): void {
    this.onDone = fn
    this.onLeft = left
  }

  /** Resolves when nothing is queued (tests). */
  idle(): Promise<void> {
    return this.chain
  }

  private emit(busy: Set<string>, gone: Map<string, number>): void {
    this.state = { busy, gone }
    this.listeners.forEach((l) => l())
  }

  private queue(keys: string[], work: () => Promise<boolean>): void {
    this.emit(new Set([...this.state.busy, ...keys]), new Map(this.state.gone))
    this.chain = this.chain.then(async () => {
      let refs = false
      try {
        // a reference tick still on its way to the settings must be there before the move takes it out
        await this.settings()
        refs = await work()
      } catch (e) {
        toast(errText(e), 'error')
      }
      const busy = new Set(this.state.busy)
      keys.forEach((k) => busy.delete(k))
      this.emit(busy, new Map(this.state.gone))
      this.onDone(refs)
    })
  }

  private moved(keys: string[]): void {
    const gone = new Map(this.state.gone)
    const at = tick()
    keys.forEach((k) => gone.set(k, at))
    this.emit(new Set(this.state.busy), gone)
  }

  setAside(name: string, hadRef: boolean): void {
    const key = asideKey(name, false)
    if (this.state.busy.has(key)) return
    this.queue([key], async () => {
      const saver = this.savers.peek(name)
      if (saver) {
        saver.flush()
        await saver.idle()
        if (saver.unsaved || saver.blocking) {
          toast(`${name} was not set aside: its caption is not saved.`, 'error')
          return false
        }
      }
      const path = dsPath(this.id, '/pictures/move-out')
      const plan = await sendJson<Plan>('POST', path, { names: [name], apply: false })
      const r = await sendJson<AsideAnswer>('POST', path, { names: [name], apply: true, token: plan.token })
      if (!(r.moved ?? []).includes(name)) {
        toast(`${name} was not set aside. ${moveErrors(r.errors)}`, 'error')
        return false
      }
      this.savers.drop(name)
      this.moved([key])
      this.onLeft(name)
      this.say(name, r.places?.[name] ?? name, hadRef)
      const bad = moveErrors(r.errors)
      if (bad) toast(bad, 'error')
      return hadRef
    })
  }

  private say(name: string, place: string, hadRef: boolean): void {
    const last = this.batch && toastShown(this.batch.toast) ? this.batch : null
    if (last) dismiss(last.toast)
    const b = { toast: 0, names: [...(last?.names ?? []), name], places: [...(last?.places ?? []), place], refs: hadRef || !!last?.refs }
    const what = b.names.length === 1 ? `Set aside ${name}. It no longer trains.` : `Set aside ${plural(b.names.length, 'picture')}. They no longer train.`
    const ticks = b.refs ? ' The Face ref and Body ref ticks were removed; Undo does not tick them again.' : ''
    b.toast = toast(`${what}${ticks}`, 'ok', { label: 'Undo', run: () => this.undo(b.places, b.names) })
    this.batch = b
  }

  private undo(places: string[], names: string[]): void {
    this.batch = null
    this.back(places, names)
  }

  /** Bring one set aside picture back (`name`: inside excluded_by_look). */
  restore(name: string): void {
    if (this.state.busy.has(asideKey(name, true))) return
    this.back([name], [name])
  }

  private back(places: string[], names: string[]): void {
    const keys = places.map((p) => asideKey(p, true))
    this.queue(keys, async () => {
      const r = await sendJson<BackAnswer>('POST', dsPath(this.id, '/pictures/move-back'), { names: places })
      const came = r.moved ?? []
      const bad = moveErrors(r.errors)
      if (came.length) {
        const gone = new Map(this.state.gone)
        came.forEach((n) => gone.delete(asideKey(n, false)))
        this.emit(new Set(this.state.busy), gone)
        this.moved(keys)
        const numbered = came.some((n) => names.some((asked) => numberedFrom(n, asked))) ? ' A name was taken meanwhile, so it got a numbered one.' : ''
        const what = came.length === 1 ? came[0] : plural(came.length, 'picture')
        toast(`Brought back ${what}.${numbered} Tick Face ref and Body ref again if you had them.`, 'info')
      }
      // brought back another way since (its card, Move all back): the rest still came
      const gone = r.gone?.length ?? 0
      if (gone) toast(`${plural(gone, 'picture')} ${gone === 1 ? 'was' : 'were'} not set aside any more.`, 'info')
      if (bad || !came.length) toast(`Not brought back. ${bad}`, 'error')
      return false
    })
  }
}

// ---------------------------------------------------------------- one set per dataset

export interface DatasetStores {
  savers: SaverRegistry
  uploads: UploadStore
  check: JobStore
  look: JobStore
  aside: AsideStore
  /** Painted areas that were not saved when their editor went with the page, by picture name (MaskEditor). */
  masks: Map<string, MaskDraft>
}

export interface MaskDraft { bits: Uint8Array; width: number; height: number; stamp: string; photo: string }

const all = new Map<string, DatasetStores>()

export function storesFor(id: string, settings?: () => Promise<unknown>): DatasetStores {
  let s = all.get(id)
  if (!s) {
    const savers = new SaverRegistry(id)
    s = { savers, uploads: new UploadStore(id), check: new JobStore(), look: new JobStore(), aside: new AsideStore(id, savers, settings), masks: new Map() }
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
  if (s.masks.size > 0) parts.push(`the painted areas of ${plural(s.masks.size, 'picture')} are not saved`)
  if (s.uploads.busy) parts.push('uploads are still running and will be stopped')
  return parts.length ? `${parts.join(', and ')}. Leave anyway?` : null
}

/** Ask before leaving a dataset page that has unsaved captions or running uploads; a yes stops the uploads. */
export function confirmLeave(id: string, ask: (text: string) => boolean = (t) => window.confirm(t)): boolean {
  const w = leaveWarning(id)
  if (!w) return true
  if (!ask(w)) return false
  all.get(id)?.uploads.cancelAll()
  all.get(id)?.masks.clear()
  return true
}
