// The job queue. One loop runs the waiting entries one after another, only while the queue is "running". A job is started
// through the same service method as its page's start button, so history, notifications and the page's own job list keep
// working. The loop never starts by itself: not when a job is added, not when the app opens.
//
// How an entry goes (see runEntry):
//   1. The loop claims it with no await between choosing and marking it `checking`, so move and remove (which refuse an
//      entry that is checking or running) can never race the loop.
//   2. Wait while anything heavy that the user started directly still runs (host.busyWhat).
//   3. Check where it goes (server, ComfyUI and models folders), that the file it names did not change (stamp), free memory on the app's
//      own idle server, then the adapter's precheck (inspect problems, memory, disk).
//   4. One synchronous step: still alive? still nothing busy? then call the adapter's start in the same tick. A busy refusal
//      (BusyError) is never the job's failure: wait again.
//   5. Watch the job: its events (recorded by job id from before start answered) and find(jobId).
import { randomUUID } from 'node:crypto'
import {
  QUEUE_INTERRUPTED_TEXT,
  QUEUE_MAX_ENTRIES,
  QUEUE_RESTART_REASON,
  QUEUE_VERSION,
  emptyQueueState,
  isQueueKind,
  queueEntryEnded,
  queueEntryIsBusy,
  type QueueAddRequest,
  type QueueEntry,
  type QueueKind,
  type QueueState,
  type QueueStatus,
  type QueuePlace,
  type QueueTarget
} from '@shared/queue'
import { GRID_START_CANCELLED } from '@shared/grid'
import { QUANT_QUEUE_NO_RENTAL } from '@shared/quant'
import { samePath } from '../win/paths'
import { BusyError, MaybeStartedError, TargetError } from './busy'
import type { QueueLoad } from './store'
import { isObj, validatePlace, validateTarget } from './validate'

/** Put on a waiting job of an old (WSL days) queue file that now runs with the Windows folders. */
export const QUEUE_MOVED_NOTE = 'Moved to Windows; it will run with the Windows ComfyUI folder.'

/** What the queue needs to know of a job, whatever its service. */
export interface JobView {
  id: string
  status: string
  error: string | null
  /** Sweeps: cells that ended in error (a sweep with some failed cells is still `done`). */
  failedCells?: number
}

export interface PrecheckResult {
  /** Blocking sentences, memory excluded. */
  problems: string[]
  /** Memory is tight: it needs more than the share the page accepts. Waited for after the app freed memory. */
  memory: { message: string; hard: boolean } | null
}

export interface QueueAdapter {
  readonly kind: QueueKind
  /** Server jobs remember which server they go to. */
  readonly needsTarget: boolean
  /** Whether a job with this target works on files on this PC (the ComfyUI and models folders). */
  usesLocalFiles(target: QueueTarget | null): boolean
  /** The sentence for a stamp that no longer matches. */
  readonly changedText: string
  /** Shape only. Builds a new recipe from the known fields (throws a plain message). */
  validate(recipe: unknown): unknown
  title(recipe: unknown): string
  /** What the recipe only refers to, when that can change (null when nothing). Throws when it cannot be read. */
  stamp(recipe: unknown): Promise<string | null>
  precheck(recipe: unknown): Promise<PrecheckResult>
  /** Starts the job; must not await anything before the service's own start is called. */
  start(recipe: unknown): Promise<JobView>
  /** Cancels a start that has not answered yet, when the service can (a sweep on two cards waits for its second server, which
   *  can take minutes). False when it cannot; the job is then cancelled once it has its id. */
  cancelStart?(): boolean
  find(jobId: string): JobView | null | Promise<JobView | null>
  cancel(jobId: string): Promise<void>
  /** A job of this service changed (any job, not only the queue's). Returns the unsubscribe. */
  onJob(listener: (job: JobView) => void): () => void
}

export type TargetNow = { ok: true; target: QueueTarget } | { ok: false; reason: string }

export interface QueueHost {
  /** What heavy thing the user started directly is still going ("a merge"), or null. */
  busyWhat(): string | null
  target(): Promise<TargetNow>
  /** Where server jobs would go by the settings of this moment (nothing is asked), for the last look before a start. */
  place(): QueueTarget | null
  /** The ComfyUI and models folders of the settings of this moment (the method keeps its old name for this release). */
  wsl(): QueuePlace
  /** POST /free on the app's own server when it runs and is idle; never on any other server. Never throws. */
  freeOwnServer(): Promise<void>
}

export interface QueueStoreLike {
  load(): Promise<QueueLoad>
  save(body: { stopOnFailure: boolean; entries: unknown[] }): Promise<void>
  whenIdle(): Promise<void>
}

export interface QueueDeps {
  store: QueueStoreLike
  adapters: Record<QueueKind, QueueAdapter>
  host: QueueHost
  onState: (state: QueueState) => void
  /** How often the loop looks again while it waits (a job event wakes it at once). */
  pollMs?: number
  /** How long a tight memory is waited for after it was freed. */
  memoryWaitMs?: number
  now?: () => number
  newId?: () => string
}

type AbortWhy = 'dispose' | 'cancel' | 'pause'
class Abort extends Error {
  constructor(readonly why: AbortWhy) {
    super(why)
  }
}

const TERMINAL = new Set(['done', 'error', 'cancelled'])
const STATUSES: readonly QueueStatus[] = ['waiting', 'checking', 'running', 'done', 'error', 'cancelled', 'interrupted']
const EVENTS_KEPT = 500
const CLOSING = 'The app is closing.'

const message = (e: unknown): string => (e instanceof Error ? e.message : String(e))
const str = (v: unknown, max: number): string | null => (typeof v === 'string' && v.length <= max ? v : null)
const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null)

const sameTarget = (a: QueueTarget, b: QueueTarget): boolean => a.mode === b.mode && (a.mode === 'own' || (b.mode === 'url' && a.url === b.url))
/** Same folder: equal text, or the same Windows path (case, slashes and a trailing separator do not matter). */
const sameFolder = (a: string, b: string): boolean => a === b || (a.trim() !== '' && b.trim() !== '' && samePath(a, b))
const samePlaceOf = (a: QueuePlace, b: QueuePlace): boolean => sameFolder(a.comfyDir, b.comfyDir) && sameFolder(a.modelsDir, b.modelsDir)

export class QueueService {
  private entries: QueueEntry[] = []
  private rev = 0
  private running = false
  private pausing = false
  private pauseReason: string | null = null
  private stopOnFailure = true
  private waiting: string | null = null
  private notice: string | null = null
  private saveError: string | null = null
  private locked: string | null = null
  /** The newest write handed to the store: the loop looks at its outcome before it claims the next entry. */
  private lastSave: Promise<boolean> = Promise.resolve(true)

  private disposed = false
  private driving = false
  private current: QueueEntry | null = null
  /** The entry whose adapter.start has been called and has not answered yet. */
  private startingEntry: QueueEntry | null = null
  private cancelFlag: string | null = null
  private readonly events = new Map<string, JobView>()
  private readonly wakers = new Set<() => void>()
  private readonly unsubs: Array<() => void> = []
  private readonly pollMs: number
  private readonly memoryWaitMs: number
  private readonly now: () => number
  private readonly newId: () => string

  constructor(private readonly d: QueueDeps) {
    this.pollMs = d.pollMs ?? 1000
    this.memoryWaitMs = d.memoryWaitMs ?? 60_000
    this.now = d.now ?? Date.now
    this.newId = d.newId ?? randomUUID
    for (const kind of Object.keys(d.adapters) as QueueKind[]) {
      this.unsubs.push(d.adapters[kind].onJob((job) => this.onJob(kind, job)))
    }
  }

  /** The folders of the settings of this moment; only the two folders are taken, whatever else the host's answer holds. */
  private hostPlace(): QueuePlace {
    const p = this.d.host.wsl()
    return { comfyDir: p.comfyDir, modelsDir: p.modelsDir }
  }

  // ---------------------------------------------------------------- state

  get(): QueueState {
    return this.snapshot()
  }

  /** Whether the loop is going: it runs a job or waits for one of the app's own to end. False once paused or stopped. */
  isRunning(): boolean {
    return this.running
  }

  private snapshot(): QueueState {
    return {
      ...emptyQueueState(),
      rev: this.rev,
      running: this.running,
      pausing: this.pausing,
      pauseReason: this.pauseReason,
      stopOnFailure: this.stopOnFailure,
      entries: structuredClone(this.entries),
      waiting: this.waiting,
      notice: this.notice,
      saveError: this.saveError,
      locked: this.locked
    }
  }

  private emit(): void {
    this.rev++
    if (!this.disposed) this.d.onState(this.snapshot())
  }

  private setWaiting(text: string | null): void {
    if (this.waiting === text) return
    this.waiting = text
    this.emit()
  }

  /** Writes the queue file. Resolves true when it was written. A failure is kept for the screen and blocks the next start. */
  private save(): Promise<boolean> {
    const p = this.d.store.save({ stopOnFailure: this.stopOnFailure, entries: this.entries }).then(
      () => {
        if (this.saveError !== null) {
          this.saveError = null
          this.emit()
        }
        return true
      },
      (e: unknown) => {
        const text = `The queue could not be saved: ${message(e)}`
        if (this.saveError !== text) {
          this.saveError = text
          this.emit()
        }
        return false
      }
    )
    this.lastSave = p
    return p
  }

  private mustChange(): void {
    if (this.disposed) throw new Error(CLOSING)
    if (this.locked) throw new Error(this.locked)
  }

  // ---------------------------------------------------------------- load

  /** Reads queue.json. Entries that were checking or running become interrupted; the queue is never running after a load. */
  async load(): Promise<void> {
    const r = await this.d.store.load()
    this.notice = r.notice
    this.locked = r.locked
    if (r.file) {
      this.stopOnFailure = r.file.stopOnFailure
      const used = new Set<string>()
      let changed = false
      // A file of version 1 (the WSL days) is read once and saved again as version 2.
      const legacy = r.file.version < QUEUE_VERSION
      if (legacy) changed = true
      this.entries = r.file.entries.map((raw) => {
        const parsed = this.parseEntry(raw, used, legacy)
        if (parsed.changed) changed = true
        return parsed.entry
      })
      if (this.entries.some((e) => e.status === 'waiting')) this.pauseReason = QUEUE_RESTART_REASON
      if (changed) await this.save()
    }
    this.emit()
  }

  private parseEntry(raw: unknown, used: Set<string>, legacy = false): { entry: QueueEntry; changed: boolean } {
    const o = isObj(raw) ? raw : {}
    let id = str(o.id, 100)
    if (!id || used.has(id)) id = this.newId()
    used.add(id)
    let status: QueueStatus = STATUSES.includes(o.status as QueueStatus) ? (o.status as QueueStatus) : 'error'
    let error = str(o.error, 5000)
    let changed = false
    if (status === 'checking' || status === 'running') {
      status = 'interrupted'
      error = QUEUE_INTERRUPTED_TEXT
      changed = true
    }
    const base = {
      id,
      title: str(o.title, 300) ?? 'Unknown job',
      addedAt: num(o.addedAt) ?? 0,
      target: null as QueueTarget | null,
      wsl: null as QueuePlace | null,
      stamp: str(o.stamp, 200),
      status,
      jobId: str(o.jobId, 200),
      error,
      note: str(o.note, 2000),
      startedAt: num(o.startedAt),
      finishedAt: num(o.finishedAt) ?? (status === 'interrupted' ? this.now() : null)
    }
    // An entry that could not be read before was saved as 'invalid' with the kind it had: Try again needs that kind.
    const savedKind = o.kind === 'invalid' ? o.rawKind : o.kind
    const rawKind = isQueueKind(savedKind) ? savedKind : null
    try {
      if (!rawKind) throw new Error('The kind of job is not known.')
      base.target = validateTarget(o.target)
      const ad = this.d.adapters[rawKind]
      const recipe = ad.validate(o.recipe)
      if (legacy) {
        // Version 1 saved the WSL settings (a distro and Linux folders); they mean nothing now. A waiting job gets the
        // folders of this moment (and a note); a job that ended keeps no folders. Quantize jobs run on this PC like the rest.
        if (status === 'waiting' && ad.usesLocalFiles(base.target)) {
          base.wsl = this.hostPlace()
          base.note = [base.note, QUEUE_MOVED_NOTE].filter(Boolean).join(' ')
        }
      } else {
        base.wsl = validatePlace(o.wsl)
      }
      // A waiting job without the server or the folders it was added for would skip that check: it is not run.
      if (status === 'waiting' && ((ad.needsTarget && !base.target) || (ad.usesLocalFiles(base.target) && !base.wsl))) throw new Error('where it runs is missing.')
      return { entry: { ...base, kind: rawKind, recipe } as QueueEntry, changed }
    } catch (e) {
      // A Quantize job that asked for a vast.ai rental: it fails with that plain text, not as an unreadable entry.
      if (message(e) === QUANT_QUEUE_NO_RENTAL) {
        const failed = { ...base, status: queueEntryEnded(status) ? status : ('error' as QueueStatus), error: queueEntryEnded(status) ? error : QUANT_QUEUE_NO_RENTAL }
        return { entry: { ...failed, kind: 'invalid', rawKind, recipe: o.recipe, finishedAt: failed.finishedAt ?? this.now() } as QueueEntry, changed: true }
      }
      // Kept for the user to see, never run. Whatever it was, it is an error now.
      return { entry: { ...base, status: 'error', error: `This entry could not be read: ${message(e)}`, kind: 'invalid', rawKind, recipe: o.recipe } as QueueEntry, changed: true }
    }
  }

  // ---------------------------------------------------------------- changes from the screen

  async add(req: QueueAddRequest): Promise<QueueState> {
    this.mustChange()
    if (!isObj(req) || !isQueueKind(req.kind)) throw new Error('That kind of job cannot be queued.')
    if (this.entries.length >= QUEUE_MAX_ENTRIES) throw new Error(`The queue is full (${QUEUE_MAX_ENTRIES} jobs). Remove or clear some jobs first.`)
    const ad = this.d.adapters[req.kind]
    const recipe = ad.validate(req.recipe)
    let target: QueueTarget | null = null
    if (ad.needsTarget) {
      const t = await this.d.host.target()
      if (!t.ok) throw new Error(t.reason)
      target = t.target
    }
    const wsl = ad.usesLocalFiles(target) ? this.hostPlace() : null
    const stamp = await ad.stamp(recipe)
    // The checks above wait for the disk or the network: look again at what may have changed meanwhile.
    this.mustChange()
    if (this.entries.length >= QUEUE_MAX_ENTRIES) throw new Error(`The queue is full (${QUEUE_MAX_ENTRIES} jobs). Remove or clear some jobs first.`)
    const entry = {
      id: this.newId(),
      kind: req.kind,
      recipe,
      title: ad.title(recipe),
      addedAt: this.now(),
      target,
      wsl,
      stamp,
      status: 'waiting',
      jobId: null,
      error: null,
      note: null,
      startedAt: null,
      finishedAt: null
    } as QueueEntry
    this.entries.push(entry)
    void this.save()
    this.emit()
    return this.snapshot()
  }

  start(): QueueState {
    this.mustChange()
    if (this.running) {
      // "Pause after this job" was pressed and is taken back.
      if (this.pausing) {
        this.pausing = false
        this.emit()
      }
      return this.snapshot()
    }
    this.running = true
    this.pausing = false
    this.pauseReason = null
    this.emit()
    this.kick()
    return this.snapshot()
  }

  pause(): QueueState {
    this.mustChange()
    if (this.running && !this.pausing) {
      this.pausing = true
      this.emit()
      this.wake()
    }
    return this.snapshot()
  }

  async cancelCurrent(): Promise<QueueState> {
    if (this.disposed) throw new Error(CLOSING)
    const cur = this.current
    if (cur) {
      if (cur.jobId && cur.status === 'running') await this.d.adapters[cur.kind as QueueKind].cancel(cur.jobId)
      else {
        this.cancelFlag = cur.id
        if (this.startingEntry === cur) this.d.adapters[cur.kind as QueueKind].cancelStart?.()
        this.wake()
      }
    }
    return this.snapshot()
  }

  remove(id: string): QueueState {
    this.mustChange()
    const i = this.entries.findIndex((e) => e.id === id)
    if (i < 0) throw new Error('That job is not in the queue any more.')
    if (queueEntryIsBusy(this.entries[i].status)) throw new Error('A job that is being checked or is running cannot be removed. Cancel it instead.')
    this.entries.splice(i, 1)
    void this.save()
    this.emit()
    return this.snapshot()
  }

  move(id: string, dir: -1 | 1): QueueState {
    this.mustChange()
    const i = this.entries.findIndex((e) => e.id === id)
    if (i < 0) throw new Error('That job is not in the queue any more.')
    if (this.entries[i].status !== 'waiting') throw new Error('Only a waiting job can be moved.')
    const step = dir < 0 ? -1 : 1
    let j = i + step
    while (j >= 0 && j < this.entries.length && this.entries[j].status !== 'waiting') j += step
    if (j < 0 || j >= this.entries.length) return this.snapshot()
    ;[this.entries[i], this.entries[j]] = [this.entries[j], this.entries[i]]
    void this.save()
    this.emit()
    return this.snapshot()
  }

  /** Makes an ended entry wait again, at the end of the list, read again and with a new stamp, target and folders. */
  async retry(id: string): Promise<QueueState> {
    this.mustChange()
    const found = this.entries.find((e) => e.id === id)
    if (!found) throw new Error('That job is not in the queue any more.')
    if (!queueEntryEnded(found.status)) throw new Error('Only a job that has ended can be tried again.')
    const kind = found.kind === 'invalid' ? found.rawKind : found.kind
    if (!kind) throw new Error('The kind of this job is not known, so it cannot be run. Remove it.')
    const ad = this.d.adapters[kind]
    const recipe = ad.validate(found.recipe)
    let target: QueueTarget | null = null
    if (ad.needsTarget) {
      const t = await this.d.host.target()
      if (!t.ok) throw new Error(t.reason)
      target = t.target
    }
    const wsl = ad.usesLocalFiles(target) ? this.hostPlace() : null
    const stamp = await ad.stamp(recipe)
    this.mustChange()
    const i = this.entries.findIndex((e) => e.id === id)
    if (i < 0 || !queueEntryEnded(this.entries[i].status)) throw new Error('That job changed meanwhile. Look at the list and try again.')
    const [old] = this.entries.splice(i, 1)
    this.entries.push({
      ...old,
      kind,
      recipe,
      target,
      wsl,
      stamp,
      status: 'waiting',
      jobId: null,
      error: null,
      note: null,
      startedAt: null,
      finishedAt: null
    } as QueueEntry)
    void this.save()
    this.emit()
    return this.snapshot()
  }

  clearFinished(): QueueState {
    this.mustChange()
    const kept = this.entries.filter((e) => !queueEntryEnded(e.status))
    if (kept.length !== this.entries.length) {
      this.entries = kept
      void this.save()
      this.emit()
    }
    return this.snapshot()
  }

  setStopOnFailure(value: boolean): QueueState {
    this.mustChange()
    this.stopOnFailure = value === true
    void this.save()
    this.emit()
    return this.snapshot()
  }

  // ---------------------------------------------------------------- the loop

  private kick(): void {
    if (this.driving) return
    this.driving = true
    void this.drive()
  }

  private async drive(): Promise<void> {
    try {
      for (;;) {
        if (this.disposed || !this.running) return
        // A save that failed earlier (also the one made when the last job ended) must work before the next job starts.
        await this.lastSave
        if (this.disposed || !this.running) return
        if (this.saveError !== null) {
          const ok = await this.save()
          if (this.disposed || !this.running) return
          if (!ok) {
            this.stop(`${this.saveError} The next job was not started. Fix that, then press Start queue.`)
            return
          }
        }
        // Choosing and claiming the entry happen in one synchronous step.
        const entry = this.entries.find((e) => e.status === 'waiting')
        if (!entry) {
          this.running = false
          this.pausing = false
          this.pauseReason = null
          this.waiting = null
          void this.save()
          this.emit()
          return
        }
        entry.status = 'checking'
        entry.error = null
        entry.note = null
        entry.jobId = null
        entry.startedAt = this.now()
        entry.finishedAt = null
        this.current = entry
        this.emit()
        // The file must say that this job is being worked on before it starts; otherwise a crash could show it as still waiting.
        if (!(await this.save())) {
          if (this.disposed) return
          this.hold(entry, `${this.saveError} The next job was not started. Fix that, then press Start queue.`)
          return
        }
        if (this.disposed) return
        const next = await this.runEntry(entry)
        this.current = null
        if (next === 'stop') return
      }
    } finally {
      this.driving = false
      this.current = null
      if (!this.disposed && this.waiting !== null) {
        this.waiting = null
        this.emit()
      }
    }
  }

  private stop(reason: string | null): void {
    this.running = false
    this.pausing = false
    this.pauseReason = reason
    this.waiting = null
    this.emit()
  }

  private checkpoint(entry: QueueEntry, started: boolean): void {
    if (this.disposed) throw new Abort('dispose')
    if (this.cancelFlag === entry.id) throw new Abort('cancel')
    if (!started && this.pausing) throw new Abort('pause')
  }

  private async runEntry(entry: QueueEntry): Promise<'next' | 'stop'> {
    try {
      return await this.prepareAndRun(entry)
    } catch (e) {
      if (e instanceof Abort) {
        if (e.why === 'dispose') return 'stop'
        if (e.why === 'cancel') {
          this.cancelFlag = null
          return this.end(entry, 'cancelled', null, null)
        }
        this.hold(entry, null)
        return 'stop'
      }
      if (this.disposed) return 'stop'
      // The server may be running it already: never back to waiting. A cancel pressed meanwhile did not reach it, so say so.
      if (e instanceof MaybeStartedError) return this.end(entry, 'error', e.message, this.cancelFlag === entry.id ? e.message : null)
      // The server went away between the target check and a check or the start of the job: a problem of the place, not of the
      // job. A request that failed on the way says nothing about that, so the server is asked again; when it still answers,
      // the job itself failed.
      const place = e instanceof TargetError ? e.message : entry.target ? await this.targetProblem(entry).catch(() => null) : null
      if (this.disposed) return 'stop'
      if (place !== null) {
        this.hold(entry, place)
        return 'stop'
      }
      return this.end(entry, 'error', message(e), null)
    }
  }

  private async prepareAndRun(entry: QueueEntry): Promise<'next' | 'stop'> {
    if (entry.kind === 'invalid') return this.end(entry, 'error', 'This entry could not be read, so it is not run.', null)
    const ad = this.d.adapters[entry.kind]
    for (;;) {
      await this.waitIdle(entry)
      const problem = await this.targetProblem(entry)
      this.checkpoint(entry, false)
      if (problem) {
        this.hold(entry, problem)
        return 'stop'
      }
      const stamp = await ad.stamp(entry.recipe)
      this.checkpoint(entry, false)
      if (stamp !== entry.stamp) return this.end(entry, 'error', ad.changedText, null)
      // Memory first: free what the app's own idle server holds, then look.
      await this.d.host.freeOwnServer().catch(() => undefined)
      this.checkpoint(entry, false)
      const pre = await this.precheck(entry, ad)
      if (pre.fail !== null) return this.end(entry, 'error', pre.fail, null)
      if (pre.note) entry.note = pre.note
      // The synchronous step: nothing is awaited between the last look and the call that starts the job.
      this.checkpoint(entry, false)
      if (this.d.host.busyWhat() !== null) continue
      // The checks can take a minute: the server or the folder settings may have been changed meanwhile. Check from the start.
      if (!this.samePlace(entry)) continue
      this.startingEntry = entry
      let job: JobView
      try {
        job = await ad.start(entry.recipe)
      } catch (e) {
        this.startingEntry = null
        if (this.disposed) throw new Abort('dispose')
        // Cancelled here or on the sweep page.
        if (message(e) === GRID_START_CANCELLED) throw new Abort('cancel')
        if (e instanceof BusyError) {
          // The service says it is busy although nothing we know of is (it clears its flag after its last event): look again
          // after a pause, never in a tight loop.
          this.setWaiting('Waiting for the previous job to finish.')
          await this.tick()
          continue
        }
        throw e
      }
      this.startingEntry = null
      if (this.disposed) throw new Abort('dispose')
      entry.jobId = job.id
      entry.status = 'running'
      this.setWaiting(null)
      void this.save()
      this.emit()
      // A cancel pressed while start() had not answered yet: the job has its id now, so the service's own cancel can reach it.
      if (this.cancelFlag === entry.id) {
        this.cancelFlag = null
        await ad.cancel(job.id).catch((e: unknown) => {
          // Nobody waits for this answer any more: say on the entry that the job goes on.
          const text = `The cancel pressed while this job was starting did not work: ${message(e)}`
          entry.note = entry.note ? `${entry.note} ${text}` : text
          if (this.disposed) return
          void this.save()
          this.emit()
        })
      }
      return this.watch(entry, ad)
    }
  }

  private async waitIdle(entry: QueueEntry): Promise<void> {
    for (;;) {
      this.checkpoint(entry, false)
      const what = this.d.host.busyWhat()
      if (what === null) {
        this.setWaiting(null)
        return
      }
      this.setWaiting(`Waiting for ${what} to finish.`)
      await this.tick()
    }
  }

  /** Whether the settings of this moment still lead to where the entry was added for. Synchronous. */
  private samePlace(entry: QueueEntry): boolean {
    if (entry.target) {
      const now = this.d.host.place()
      if (!now || !sameTarget(entry.target, now)) return false
    }
    return !entry.wsl || samePlaceOf(entry.wsl, this.hostPlace())
  }

  private async targetProblem(entry: QueueEntry): Promise<string | null> {
    if (entry.target) {
      const now = await this.d.host.target()
      if (!now.ok) return now.reason
      if (!sameTarget(entry.target, now.target)) return 'The ComfyUI server is not the one this job was added for. Switch back on the Server page or remove the job.'
    }
    if (entry.wsl) {
      if (!samePlaceOf(entry.wsl, this.hostPlace())) {
        return 'The ComfyUI folder or models folder is not the one this job was added with. Change it back or remove the job.'
      }
    }
    return null
  }

  /** The adapter's checks, with the wait for memory. fail is a sentence when the job cannot run; note is kept on the entry. */
  private async precheck(entry: QueueEntry, ad: QueueAdapter): Promise<{ fail: string | null; note: string | null }> {
    let pre = await ad.precheck(entry.recipe)
    this.checkpoint(entry, false)
    if (pre.problems.length) return { fail: pre.problems.join(' '), note: null }
    if (pre.memory) {
      const deadline = this.now() + this.memoryWaitMs
      while (pre.memory && this.now() < deadline) {
        this.setWaiting('Waiting for memory to free up.')
        await this.tick()
        this.checkpoint(entry, false)
        pre = await ad.precheck(entry.recipe)
        this.checkpoint(entry, false)
        if (pre.problems.length) return { fail: pre.problems.join(' '), note: null }
      }
      this.setWaiting(null)
      if (pre.memory) return pre.memory.hard ? { fail: pre.memory.message, note: null } : { fail: null, note: pre.memory.message }
    }
    return { fail: null, note: null }
  }

  /** Waits for the end of the entry's job: by its events or by find(jobId), whichever shows it first. */
  private async watch(entry: QueueEntry, ad: QueueAdapter): Promise<'next' | 'stop'> {
    const jobId = entry.jobId as string
    const key = `${ad.kind}:${jobId}`
    for (;;) {
      if (this.disposed) throw new Abort('dispose')
      const seen = this.events.get(key)
      let live: JobView | null = null
      try {
        live = await ad.find(jobId)
      } catch {
        live = null
      }
      // The look above can end after the quit: a late result must not overwrite the interrupted entry.
      if (this.disposed) throw new Abort('dispose')
      const view = live && TERMINAL.has(live.status) ? live : seen && TERMINAL.has(seen.status) ? seen : null
      if (view) return this.finishJob(entry, view)
      await this.tick()
    }
  }

  private finishJob(entry: QueueEntry, view: JobView): 'next' | 'stop' {
    if (view.status === 'done') {
      const n = view.failedCells ?? 0
      return this.end(entry, 'done', null, n > 0 ? `${n} ${n === 1 ? 'cell' : 'cells'} failed.` : null)
    }
    if (view.status === 'cancelled') return this.end(entry, 'cancelled', null, view.error)
    return this.end(entry, 'error', view.error ?? 'The job failed.', null)
  }

  /** Whether a cancel is waiting for this entry. It is used up here, so it never reaches a later try of the same entry. */
  private takeCancel(entry: QueueEntry): boolean {
    if (this.cancelFlag !== entry.id) return false
    this.cancelFlag = null
    return true
  }

  /** An entry's end. Decides whether the loop goes on. */
  private end(entry: QueueEntry, status: 'done' | 'error' | 'cancelled', error: string | null, note: string | null): 'next' | 'stop' {
    // A cancel pressed while the job was being checked or started, and the job never got going: it is cancelled, not failed.
    if (this.takeCancel(entry) && status === 'error') {
      status = 'cancelled'
      error = null
    }
    entry.status = status
    entry.error = error
    if (note) entry.note = entry.note ? `${entry.note} ${note}` : note
    entry.finishedAt = this.now()
    this.setWaiting(null)
    let result: 'next' | 'stop' = 'next'
    if (status === 'error' && this.stopOnFailure) {
      const more = this.entries.some((e) => e.status === 'waiting')
      this.stop(`"${entry.title}" failed, so the queue stopped.${more ? ' Press Start queue to go on with the next job.' : ''}`)
      result = 'stop'
    } else if (this.pausing) {
      this.stop(null)
      result = 'stop'
    }
    void this.save()
    this.emit()
    return result
  }

  /** The entry goes back to waiting and the queue stops: a problem of the place, not of the job. */
  private hold(entry: QueueEntry, reason: string | null): void {
    if (this.takeCancel(entry)) {
      entry.status = 'cancelled'
      entry.finishedAt = this.now()
    } else {
      entry.status = 'waiting'
      entry.startedAt = null
    }
    entry.jobId = null
    this.stop(reason)
    void this.save()
    this.emit()
  }

  // ---------------------------------------------------------------- events and timing

  private onJob(kind: QueueKind, job: JobView): void {
    if (this.disposed) return
    const key = `${kind}:${job.id}`
    this.events.delete(key)
    this.events.set(key, { id: job.id, status: job.status, error: job.error, failedCells: job.failedCells })
    while (this.events.size > EVENTS_KEPT) {
      const oldest = this.events.keys().next().value
      if (oldest === undefined) break
      this.events.delete(oldest)
    }
    this.wake()
  }

  private tick(): Promise<void> {
    return new Promise<void>((resolve) => {
      const done = (): void => {
        clearTimeout(timer)
        this.wakers.delete(done)
        resolve()
      }
      const timer = setTimeout(done, this.pollMs)
      this.wakers.add(done)
    })
  }

  private wake(): void {
    for (const w of [...this.wakers]) w()
  }

  // ---------------------------------------------------------------- quit

  /**
   * Called first when the app quits. No job starts after this, also when a check is in flight; the entry whose job the quit
   * stops is saved as interrupted, and a late event of a service that is being shut down changes nothing. Resolves when the
   * queue file has been written.
   */
  dispose(): Promise<void> {
    if (this.disposed) return this.d.store.whenIdle()
    this.disposed = true
    for (const u of this.unsubs.splice(0)) u()
    const cur = this.current
    if (cur) {
      if (cur.status === 'running' || this.startingEntry === cur) {
        cur.status = 'interrupted'
        cur.error = QUEUE_INTERRUPTED_TEXT
        cur.finishedAt = this.now()
      } else if (cur.status === 'checking') {
        cur.status = 'waiting'
        cur.startedAt = null
        cur.jobId = null
      }
    }
    this.running = false
    this.pausing = false
    this.waiting = null
    this.pauseReason = this.entries.some((e) => e.status === 'waiting') ? QUEUE_RESTART_REASON : null
    void this.save()
    this.wake()
    return this.d.store.whenIdle()
  }
}
