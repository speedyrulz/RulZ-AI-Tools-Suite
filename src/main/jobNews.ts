// The launcher's side of job notes (docs/job-notes-contract.md): looks in the notes folder every 5 seconds, keeps the news
// list in a file, deletes each note once its news is saved, and says what to notify. The apps only write the notes.
//
// The rules this file keeps:
// - Everything outside (the folder, the news file, the clock, timers, the window, notifications, the settings) is given
//   to the constructor; nothing defaults to a real path. A null folder means this run reads and writes nothing.
// - The news file is saved (atomically) before a note is deleted. When saving fails the note stays and nothing is shown.
//   When deleting fails nothing happens again for that note: its key was saved, so it is dropped as a repeat.
// - A note is read only as a regular file, within the size limit, and at most 200 files are looked at in one look.
// - Keys seen (app and key, or the file name) are remembered for 7 days, also after Clear.
// - A muted app (or the whole setting off) gets its notes deleted unseen; the key is remembered.
// - A fresh job on vast.ai also leaves a pending check for a rental that is still billed (also for a muted app: that
//   warning follows the money setting). It is saved in the same save as the job's item, so a crash loses neither.
// - Notes that cannot be read, and ".tmp" leftovers, are deleted when their file time is a day old. Other files in the
//   folder are never touched.
// - Nothing here throws to the caller, and no text of a note but what the parser keeps (a title, counts) is shown.
import { lstat, mkdir, readdir, readFile, unlink, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import {
  CHECK_FRESH_MS,
  CHECK_KEEP_MS,
  FRESH_MS,
  isJobApp,
  jobAppOn,
  KEEP_MS,
  LIST_MAX,
  LOOK_EVERY_MS,
  LOOK_MAX_FILES,
  NOTE_MAX_BYTES,
  NOTE_NAME,
  noteId,
  noticeFor,
  parseJobNote,
  STALE_MS,
  TMP_NAME,
  cleanTitle,
  type JobNewsItem,
  type JobNewsState,
  type JobNote,
  type JobNoticeSettings,
  type Notice
} from '@shared/jobNews'
import { checkedAfterJob } from '@shared/rentals'
import { renameRetrying } from './archive'
import { readLocked } from './store'
import type { Timers } from './vastApi'

export interface JobNewsDeps {
  /** The notes folder (created here); null: this run reads and writes nothing. */
  folder: string | null
  /** The news list's file (its folder must exist). */
  newsFile: string
  /** Epoch ms. */
  now(): number
  timers: Timers
  emit(state: JobNewsState): void
  notify(notice: Notice): void
  settings(): JobNoticeSettings
  log?(message: string): void
  /** Deletes a note's file (tests make it fail); default: fs unlink. */
  remove?(path: string): Promise<void>
}

/** A job on vast.ai after which the rentals are still to be looked at (stillBilled.ts). One per app. */
export interface BilledCheck {
  app: string
  /** When the job ended (epoch ms). */
  endedAt: number
  /** When the first look was made; null = not yet. */
  firstAt: number | null
  /** The instances that were quiet at that look. */
  quiet: number[]
}

interface Pending {
  name: string
  path: string
  note: JobNote
}

const KEY = /^[0-9a-f]{32}$/
const ID_MAX = 200
const QUIET_MAX = 200

const count = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) && v >= 0 && v < 1e9 ? Math.floor(v) : null)

/** One item of a saved news file, checked field by field; null when it is not one. */
function cleanItem(raw: unknown): JobNewsItem | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const o = raw as Record<string, unknown>
  if (typeof o.id !== 'string' || !o.id || o.id.length > ID_MAX || !isJobApp(o.app)) return null
  if (typeof o.at !== 'number' || !Number.isFinite(o.at) || o.at <= 0) return null
  // An entry of a kind this launcher does not know must not be shown as a finished job.
  if (o.kind !== undefined && o.kind !== 'billed') return null
  const price = typeof o.dollarsPerHour === 'number' && Number.isFinite(o.dollarsPerHour) && o.dollarsPerHour >= 0 ? o.dollarsPerHour : null
  return {
    ...(o.kind === 'billed' ? { kind: 'billed' as const, dollarsPerHour: price } : {}),
    id: o.id,
    app: o.app,
    key: typeof o.key === 'string' && KEY.test(o.key) ? o.key : null,
    result: o.result === 'done' || o.result === 'failed' ? o.result : 'ended',
    title: typeof o.title === 'string' ? cleanTitle(o.title) : '',
    where: o.where === 'vast' ? 'vast' : 'pc',
    at: Math.floor(o.at),
    seconds: count(o.seconds),
    done: count(o.done),
    failed: count(o.failed),
    read: o.read === true
  }
}

/** One saved check, checked field by field; null when it is not one or has expired. */
function cleanCheck(raw: unknown, now: number): BilledCheck | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const o = raw as Record<string, unknown>
  if (typeof o.app !== 'string' || !checkedAfterJob(o.app)) return null
  if (typeof o.endedAt !== 'number' || !Number.isFinite(o.endedAt) || o.endedAt <= 0) return null
  // (a time far ahead of the clock would never expire)
  if (Math.abs(now - o.endedAt) > CHECK_KEEP_MS) return null
  const firstAt = typeof o.firstAt === 'number' && Number.isFinite(o.firstAt) && o.firstAt > 0 ? o.firstAt : null
  const quiet = Array.isArray(o.quiet) ? o.quiet.filter((id): id is number => Number.isSafeInteger(id) && (id as number) > 0) : []
  return { app: o.app, endedAt: o.endedAt, firstAt, quiet: firstAt === null ? [] : quiet.slice(0, QUIET_MAX) }
}

export class JobNews {
  private pending: BilledCheck[] = []
  private items: JobNewsItem[] = []
  /** Id -> when it was first seen. */
  private seen = new Map<string, number>()
  private seq = 0
  private started = false
  /** The news file was read, or there is none that can be. Nothing is saved before that: it would replace the saved list. */
  private loaded = false
  private disposed = false
  private looking = false
  private timer: unknown = null
  /** Every change of the list and of the file runs here, one after another. */
  private chain: Promise<unknown> = Promise.resolve()

  constructor(private readonly deps: JobNewsDeps) {}

  /** Makes the folder, loads the news file and starts looking. Once; never rejects. A null folder starts nothing. */
  async start(): Promise<void> {
    if (this.started || this.disposed || !this.deps.folder) return
    this.started = true
    try {
      await mkdir(this.deps.folder, { recursive: true })
    } catch (e) {
      this.warn(`The job notes folder could not be made: ${(e as NodeJS.ErrnoException).code ?? 'error'}`)
    }
    await this.enqueue(() => this.load())
    this.tick()
  }

  /** Stops the timer; nothing is looked at, saved or told any more. */
  dispose(): void {
    this.disposed = true
    if (this.timer !== null) this.deps.timers.clear(this.timer)
    this.timer = null
  }

  state(): JobNewsState {
    return { seq: this.seq, items: this.items, unread: this.items.filter((i) => !i.read).length, active: !!this.deps.folder }
  }

  /** The checks still to be done, without the expired ones. */
  checks(): BilledCheck[] {
    return this.unexpired(this.pending).map((c) => ({ ...c, quiet: [...c.quiet] }))
  }

  /** Saves what the first look found. False when a newer job replaced the check, or it could not be saved. */
  updateCheck(app: string, endedAt: number, seen: { firstAt: number; quiet: number[] }): Promise<boolean> {
    return this.enqueue(async () => {
      if (this.disposed || !this.has(app, endedAt)) return false
      const pending = this.pending.map((c) => (c.app === app ? { ...c, firstAt: seen.firstAt, quiet: [...seen.quiet] } : c))
      if (!(await this.trySave(this.items, this.seen, pending))) return false
      this.pending = pending
      return true
    })
  }

  /**
   * Ends a check, with the item for the list when there is one, in one save. False, and nothing changes, when a newer
   * job replaced the check or the save failed: the caller then tells nothing, so nothing can be told twice.
   */
  finishCheck(app: string, endedAt: number, item: JobNewsItem | null): Promise<boolean> {
    return this.enqueue(async () => {
      if (this.disposed || !this.has(app, endedAt)) return false
      const pending = this.pending.filter((c) => c.app !== app)
      const seen = new Map(this.seen)
      let items = this.items
      if (item) {
        seen.set(item.id, this.deps.now())
        items = this.prune([...items.filter((i) => i.id !== item.id), item], seen, this.deps.now()).items
      }
      if (!(await this.trySave(items, seen, pending))) return false
      this.pending = pending
      this.seen = seen
      if (item) {
        this.items = items
        this.seq++
        this.emitState()
      }
      return true
    })
  }

  /** Another vast.ai key: what was found on the old account is not shown any more. */
  dropBilled(): Promise<JobNewsState> {
    return this.change(() => {
      if (!this.items.some((i) => i.kind === 'billed')) return false
      this.items = this.items.filter((i) => i.kind !== 'billed')
      return true
    })
  }

  /** The window opened the list. */
  markAllRead(): Promise<JobNewsState> {
    return this.change(() => {
      if (!this.items.some((i) => !i.read)) return false
      this.items = this.items.map((i) => ({ ...i, read: true }))
      return true
    })
  }

  /** Empties the list. The keys stay remembered, so the notes that were shown do not come back. */
  clear(): Promise<JobNewsState> {
    return this.change(() => {
      if (!this.items.length) return false
      this.items = []
      return true
    })
  }

  /** One look at the folder now (the timer calls this too). A look that is under way is not joined: this returns at once. */
  async look(): Promise<void> {
    if (this.disposed || !this.deps.folder || this.looking) return
    this.looking = true
    try {
      const reads = await this.readFolder(this.deps.folder)
      if (!this.disposed) await this.enqueue(() => this.commit(reads))
    } catch (e) {
      this.warn(`A look at the job notes failed: ${(e as NodeJS.ErrnoException).code ?? 'error'}`)
    } finally {
      this.looking = false
    }
  }

  // ---------- the timer ----------

  private tick(): void {
    void this.look().finally(() => {
      if (this.disposed) return
      this.timer = this.deps.timers.set(() => this.tick(), LOOK_EVERY_MS)
    })
  }

  // ---------- reading the folder ----------

  /** The notes that can be read now. Deletes the stale leftovers it meets. */
  private async readFolder(folder: string): Promise<Pending[]> {
    let names: string[]
    try {
      names = await readdir(folder)
    } catch {
      return []
    }
    const candidates = names.filter((n) => NOTE_NAME.test(n) || TMP_NAME.test(n)).sort().slice(0, LOOK_MAX_FILES)
    const found: Pending[] = []
    for (const name of candidates) {
      if (this.disposed) break
      const path = join(folder, name)
      try {
        const st = await lstat(path)
        // Only regular files: a link or a folder is left alone.
        if (!st.isFile()) continue
        const old = this.deps.now() - st.mtimeMs > STALE_MS
        if (TMP_NAME.test(name) || st.size > NOTE_MAX_BYTES) {
          if (old) await unlink(path).catch(() => undefined)
          continue
        }
        const note = parseJobNote(name, await readFile(path, 'utf8'))
        if (note) found.push({ name, path, note })
        else if (old) await unlink(path).catch(() => undefined)
      } catch {
        // Gone, locked or unreadable: the next look tries again.
      }
    }
    return found
  }

  // ---------- changing the list ----------

  private enqueue<T>(task: () => Promise<T>): Promise<T> {
    const next = this.chain.catch(() => undefined).then(task)
    this.chain = next
    return next
  }

  private change(apply: () => boolean): Promise<JobNewsState> {
    return this.enqueue(async () => {
      if (this.disposed || !apply()) return this.state()
      this.seq++
      this.emitState()
      // The list in memory is what the window shows; a save that fails is tried again with the next change.
      await this.save(this.items, this.seen, this.pending).catch((e: unknown) => this.warn(`The news file was not saved: ${codeOf(e)}`))
      return this.state()
    })
  }

  /** The notes of one look: add what is new, save, then delete the files. */
  private async commit(reads: Pending[]): Promise<void> {
    if (this.disposed) return
    // The news file was held by another program so far: the notes stay in the folder until it can be read.
    if (!this.loaded) await this.load()
    if (!this.loaded || this.disposed) return
    const now = this.deps.now()
    const settings = this.deps.settings()
    const items = [...this.items]
    const seen = new Map(this.seen)
    let pending = this.unexpired(this.pending)
    // Keys older than 7 days are forgotten first: a note that comes now with such a key is a new job.
    const forgot = this.forget(seen, now)
    const added: JobNewsItem[] = []
    const fresh: JobNewsItem[] = []
    let dirty = forgot
    for (const { name, note } of reads) {
      const id = noteId(note, name)
      if (seen.has(id)) continue
      seen.set(id, now)
      dirty = true
      // A time in the future counts as now.
      const at = Math.min(note.at, now)
      // (before the mute: a rental that is still billed is told about for a muted app too)
      const newer = !pending.some((c) => c.app === note.app && c.endedAt >= at)
      if (note.where === 'vast' && now - at <= CHECK_FRESH_MS && checkedAfterJob(note.app) && newer) {
        pending = [...pending.filter((c) => c.app !== note.app), { app: note.app, endedAt: at, firstAt: null, quiet: [] }]
      }
      if (!jobAppOn(settings, note.app)) continue
      if (now - at > KEEP_MS) continue
      const item: JobNewsItem = { ...note, at, id, read: false }
      items.push(item)
      added.push(item)
      if (now - at <= FRESH_MS) fresh.push(item)
    }
    const pruned = this.prune(items, seen, now)
    if (pruned.changed) dirty = true
    if (dirty) {
      try {
        await this.save(pruned.items, seen, pending)
      } catch (e) {
        // Not saved: the notes stay in the folder, and nothing is shown or announced.
        this.warn(`The news file was not saved: ${codeOf(e)}`)
        return
      }
      this.items = pruned.items
      this.seen = seen
      this.pending = pending
      this.seq++
      this.emitState()
    }
    // The news is safe in the file: the notes can go. A delete that fails is a repeat at the next look, and is dropped.
    const remove = this.deps.remove ?? unlink
    for (const { path } of reads) await remove(path).catch(() => undefined)
    const notice = noticeFor(fresh)
    if (notice) {
      try {
        this.deps.notify(notice)
      } catch {
        // A notification that cannot be shown is not a failure of the list.
      }
    }
  }

  private unexpired(checks: BilledCheck[]): BilledCheck[] {
    const now = this.deps.now()
    return checks.filter((c) => now - c.endedAt <= CHECK_KEEP_MS)
  }

  private has(app: string, endedAt: number): boolean {
    return this.pending.some((c) => c.app === app && c.endedAt === endedAt)
  }

  private async trySave(items: JobNewsItem[], seen: Map<string, number>, checks: BilledCheck[]): Promise<boolean> {
    try {
      await this.save(items, seen, checks)
      return true
    } catch (e) {
      this.warn(`The news file was not saved: ${codeOf(e)}`)
      return false
    }
  }

  /** Takes the keys seen more than 7 days ago out of `seen`; true when there were any. */
  private forget(seen: Map<string, number>, now: number): boolean {
    let changed = false
    for (const [id, t] of seen) {
      if (now - t > KEEP_MS) {
        seen.delete(id)
        changed = true
      }
    }
    return changed
  }

  /** Items of the last 7 days, newest first, at most 50; keys of the last 7 days. */
  private prune(items: JobNewsItem[], seen: Map<string, number>, now: number): { items: JobNewsItem[]; changed: boolean } {
    let changed = this.forget(seen, now)
    const kept = items.filter((i) => now - i.at <= KEEP_MS).sort((a, b) => b.at - a.at).slice(0, LIST_MAX)
    if (kept.length !== items.length || kept.some((it, n) => it !== items[n])) changed = true
    return { items: kept, changed }
  }

  private emitState(): void {
    if (this.disposed) return
    try {
      this.deps.emit(this.state())
    } catch {
      // A window that is going away.
    }
  }

  // ---------- the news file ----------

  private async load(): Promise<void> {
    let text = ''
    try {
      text = await readLocked(this.deps.newsFile)
    } catch (e) {
      if (codeOf(e) !== 'ENOENT') {
        // Held by another program (an antivirus or sync tool): the next look tries again.
        this.warn(`The news file can't be read yet: ${codeOf(e)}`)
        return
      }
    }
    this.loaded = true
    let data: unknown
    try {
      data = JSON.parse(text)
    } catch {
      // Missing or damaged: the list starts again (the next save replaces the file).
      data = null
    }
    const o = data && typeof data === 'object' && !Array.isArray(data) ? (data as Record<string, unknown>) : {}
    const now = this.deps.now()
    const ids = new Set<string>()
    const items: JobNewsItem[] = []
    for (const raw of Array.isArray(o.items) ? o.items : []) {
      const item = cleanItem(raw)
      if (item && !ids.has(item.id)) {
        ids.add(item.id)
        items.push(item)
      }
    }
    const seen = new Map<string, number>()
    for (const raw of Array.isArray(o.seen) ? o.seen : []) {
      const r = raw as Record<string, unknown> | null
      if (r && typeof r.id === 'string' && r.id.length <= ID_MAX && typeof r.at === 'number' && Number.isFinite(r.at)) seen.set(r.id, r.at)
    }
    // What is listed was seen too.
    for (const item of items) if (!seen.has(item.id)) seen.set(item.id, item.at)
    const pending: BilledCheck[] = []
    for (const raw of Array.isArray(o.checks) ? o.checks : []) {
      const check = cleanCheck(raw, now)
      if (check && !pending.some((c) => c.app === check.app)) pending.push(check)
    }
    this.pending = pending
    this.items = this.prune(items, seen, now).items
    this.seen = seen
    this.seq++
    this.emitState()
  }

  private async save(items: JobNewsItem[], seen: Map<string, number>, checks: BilledCheck[]): Promise<void> {
    const file = this.deps.newsFile
    const tmp = `${file}.tmp`
    const text = JSON.stringify({
      version: 1,
      items,
      seen: [...seen].map(([id, at]) => ({ id, at })),
      checks: this.unexpired(checks)
    })
    try {
      await writeFile(tmp, text, 'utf8')
      await renameRetrying(tmp, file)
    } catch (e) {
      await unlink(tmp).catch(() => undefined)
      throw e
    }
  }

  private warn(message: string): void {
    try {
      this.deps.log?.(message)
    } catch {
      // Logging must not matter.
    }
  }
}

/** Only the error's code, never its text: that holds paths. */
function codeOf(e: unknown): string {
  return (e as NodeJS.ErrnoException)?.code ?? 'error'
}

/**
 * Where this run looks for notes. The installed launcher on its normal profile ('real') uses the contract's folder: the
 * override RULZ_EVENTS_DIR when set (blank: none), else `<appData>\RulZ AI Tools Suite\events`. Any other run uses its
 * own folder in its data folder, never the real one (a dev run's data folder can be the real profile, hence the other
 * name). A run that must write nothing ('off') has none.
 */
export function jobNotesFolder(o: {
  mode: 'real' | 'preview' | 'off'
  env: Readonly<Record<string, string | undefined>>
  appData: string
  userData: string
}): string | null {
  if (o.mode === 'off') return null
  if (o.mode === 'preview') return join(o.userData, 'job-notes-demo')
  const own = o.env.RULZ_EVENTS_DIR
  if (own !== undefined) return own.trim() ? own : null
  return join(o.appData, 'RulZ AI Tools Suite', 'events')
}

/** The news list's file, beside settings.json; another name in a run that is not the installed launcher's. */
export function jobNewsFile(mode: 'real' | 'preview' | 'off', userData: string): string {
  return join(userData, mode === 'real' ? 'job-news.json' : 'job-news-demo.json')
}
