// The Rentals page's main-process side: the list of the vast.ai account's instances (read while the page is open, or in
// the background for the idle and money warnings) with the account's credit, and Destroy for one instance after a
// question. Contract: src/shared/rentals.ts.
//
// The rules this file keeps:
// - Nothing is destroyed without a confirm id of prepareDestroy, each good for one try of two minutes; one DELETE is
//   sent per try and it is never repeated. "Destroyed" needs proof (a complete list without the instance); an answer
//   that could not be read proves nothing.
// - Another key may be another account: from the moment one is saved or cleared, nothing that was read with the old one
//   is shown or told any more, also when its answer is still on the way (`epoch`).
// - The API key is read anew for each use and never kept: only a salted hash of it stays in memory, to notice another
//   key. No state, answer, error or notification holds it, or any text from a vast.ai answer but the RentalView fields.
// - The one note kept on disk says that the low-credit warning was given, and when: no key, no hash, no amount.
// - Everything outside (vast.ai, the key, files, clock, timers, window) is given to the constructor; nothing defaults.

import { createHmac, randomBytes } from 'node:crypto'
import {
  creditLeft,
  IDLE_MS,
  IDLE_UTIL,
  LOW_CREDIT_ADVICE,
  LOW_CREDIT_CLEAR_HOURS,
  lowCreditLine,
  rentalApp,
  somethingBilled,
  type DestroyAsk,
  type DestroyResult,
  type RentalsAnswer,
  type RentalsProblem,
  type RentalsState,
  type RentalView
} from '@shared/rentals'
import { VAST_TEXT, VastApiError, type DestroyReply, type RentalsApi, type Timers, type VastInstance } from './vastApi'
import { MachineListError } from './vastMachines'

/** From the end of one read to the next. */
export const POLL_MS = 5 * 60_000
/** Two readings further apart than this (a sleep, no connection) say nothing about the time between them. */
export const SAMPLE_GAP_MS = 12 * 60_000
export const CONFIRM_MS = 2 * 60_000
/** After the DELETE: the first look at the list, the wait between looks, and when to give up. */
export const FIRST_LOOK_MS = 3_000
export const LOOK_EVERY_MS = 5_000
export const PROOF_MS = 60_000
/** A saved "warned" note older than this counts as none. */
export const NOTE_KEEP_MS = 7 * 24 * 3_600_000

export interface MachineMarks {
  ignored: number[]
  favorites: number[]
  error: string | null
}

export interface IdleNote {
  title: string
  body: string
}

export interface RentalsDeps {
  api: RentalsApi
  /** The vast.ai API key as it is now; null = none. */
  readKey(): Promise<string | null>
  /** The shared machine lists (vastMachines.ts, its path bound). */
  readMachines(): Promise<MachineMarks>
  /** Marks a machine in the shared list; throws a MachineListError with a text for the user. */
  setIgnored(change: { machineId: number; gpu: string; ignored: boolean }): Promise<void>
  /** This run may write nothing (the folder may be the owner's real profile): ignoring is off. */
  ignoreOff: boolean
  /** Epoch ms. */
  now(): number
  timers: Timers
  emit(state: RentalsState): void
  notify(note: IdleNote): void
  /** May read in the background and show notifications at all: only the installed launcher on its own profile. */
  background: boolean
  trayOn(): boolean
  /** The "Warn about idle rentals" setting. */
  warnIdle(): boolean
  /** The "Warn about money on vast.ai" setting. */
  warnMoney(): boolean
  /** The text of the note about the low-credit warning (rentalNotes.ts); null = there is none. */
  readNote(): Promise<string | null>
  /** Saves that note, or removes it (null). */
  writeNote(text: string | null): Promise<void>
  /** Everything read with the key so far was dropped: others that kept something of it drop it too. */
  keyDropped?(): void
}

interface Confirm {
  confirmId: string
  id: number
  machineId: number
  /** For the window. */
  label: string
  /** Of the label exactly as vast.ai sent it: what is compared. */
  labelHash: string
  startedAt: number | null
  keyHash: string
  preparedAt: number
  expiresAt: number
}

/** What one look at the list says about an instance. */
type Look = 'gone' | 'there' | 'unknown'

/** A run of readings under the idle limit. */
interface Spell {
  since: number
  last: number
  warned: boolean
}

const NO_KEY = 'There is no vast.ai API key on this PC.'
const KEY_UNREADABLE = 'The vast.ai API key could not be read.'
const NOT_SENT = 'Nothing was sent: the instance was not destroyed.'
const STILL_THERE = 'The instance was not destroyed and is still billed.'
const CLOSING = 'The launcher is closing.'
const KEY_CHANGED = 'The vast.ai API key was changed meanwhile. Ask again.'
const NOT_CONFIRMED =
  'vast.ai answered that it has no such instance, but its list could not be read to confirm that. Nothing was sent. Check vast.ai: if the instance is still there, it is billed.'
const IGNORE_OFF = 'Ignoring machines is off in this run of the launcher.'
const UNCLEAR =
  "The destroy request was sent, but vast.ai's list has not shown the instance gone. Check vast.ai: while it is there, it is billed."

const refused = (message: string): DestroyResult => ({ outcome: 'refused', message })

/** The fixed sentence for a failed read; an error of any other kind is never quoted. */
const textOf = (e: unknown): string => (e instanceof VastApiError ? VAST_TEXT[e.kind] : VAST_TEXT.network)

/** Whether the saved note says that the warning was given, lately enough to count. */
function toldIn(text: string | null, now: number): boolean {
  try {
    const o = JSON.parse(text ?? '') as { version?: unknown; lowCredit?: unknown; at?: unknown } | null
    return o?.version === 1 && o.lowCredit === true && typeof o.at === 'number' && o.at <= now && now - o.at <= NOTE_KEEP_MS
  } catch {
    return false
  }
}

const validId = (id: unknown): id is number => typeof id === 'number' && Number.isSafeInteger(id) && id > 0

const gpuText = (i: { numGpus: number; gpuName: string }): string => `${i.numGpus > 1 ? `${i.numGpus}x ` : ''}${i.gpuName || 'GPU'}`

const isIdle = (i: VastInstance): boolean => i.status === 'running' && i.gpuUtil !== null && i.gpuUtil < IDLE_UTIL

/** The one notification for all instances that passed the idle limit at this reading. */
export function idleNote(list: VastInstance[]): IdleNote {
  const SHOWN = 4
  const minutes = Math.round(IDLE_MS / 60_000)
  const lines = list.slice(0, SHOWN).map((i) => {
    const price = i.dollarsPerHour === null ? 'price not reported' : `$${i.dollarsPerHour.toFixed(2)} per hour`
    return `${gpuText(i)}, ${i.label || `instance ${i.id}`}, ${price}`
  })
  if (list.length > SHOWN) lines.push(`and ${list.length - SHOWN} more`)
  const one = list.length === 1
  return {
    title: one ? 'A vast.ai rental may be idle' : `${list.length} vast.ai rentals may be idle`,
    body: `${lines.join('\n')}\nGPU under ${IDLE_UTIL}% for ${minutes} minutes: ${one ? 'it' : 'they'} may be idle, or downloading or uploading.`
  }
}

export class Rentals {
  private current: RentalsState = {
    seq: 0,
    rentals: null,
    at: null,
    loading: false,
    problem: null,
    message: null,
    credit: null,
    creditAt: null,
    listError: null,
    destroying: [],
    lastDestroy: null
  }
  private readonly salt = randomBytes(32)
  /** The key the list and the idle history belong to; null = there is none; undefined = not read yet. */
  private keyHash: string | null | undefined = undefined
  /** Goes up with every change of the key: what was asked before it is not used any more. */
  private epoch = 0
  /** The key vast.ai refused: the background asks nothing until there is another one. */
  private authHash: string | null = null
  /** The key that may list instances but not read the account: the background does not ask for its credit. */
  private creditRefused: string | null = null
  /** Credit reads are numbered as they begin, as list reads are. */
  private creditNo = 0
  private creditApplied = 0
  /** The low-credit warning was given and not cleared since; undefined = the saved note was not looked at yet. */
  private lowTold: boolean | undefined = undefined
  /** The least credit seen since that warning (in this run): more than that later means some was added. */
  private lowest: number | null = null
  /** Changes of the note run one after another. */
  private noteWrites: Promise<void> = Promise.resolve()

  private reading: Promise<void> | null = null
  /** The number of the read in `reading`. */
  private readingNo = 0
  private endedAt: number | null = null
  /** Reads are numbered as they begin; a list is shown only when no later read has been. */
  private readNo = 0
  private appliedNo = 0
  private marks: MachineMarks = { ignored: [], favorites: [], error: null }
  private marksNo = 0
  private marksApplied = 0

  private timer: unknown = null
  private pageOpen = false
  private visible = false
  private disposed = false
  /** The launcher is certain to quit: no new Destroy. */
  private closing = false

  private readonly spells = new Map<number, Spell>()
  /** The open Destroy question of each instance. */
  private readonly confirms = new Map<number, Confirm>()
  private prepareNo = 0
  private readonly lastPrepare = new Map<number, number>()
  /** The instances a Destroy is under way for, each with the number of that Destroy. */
  private readonly destroying = new Map<number, number>()
  private destroyNo = 0

  constructor(private readonly deps: RentalsDeps) {}

  state(): RentalsState {
    return this.current
  }

  /** Reads the list now, or joins the read under way. Never throws. */
  async refresh(): Promise<RentalsState> {
    this.creditRefused = null
    await this.read()
    return this.current
  }

  /** The page was opened (reads now) or left; also called for a window that was closed, reloaded or crashed. */
  watch(open: boolean): RentalsState {
    this.pageOpen = open
    if (open) this.creditRefused = null
    if (this.watching) void this.read()
    else this.schedule()
    return this.current
  }

  /** Whether the window can be seen: an open page in a hidden window is not watched until it shows again. */
  setVisible(visible: boolean): void {
    if (visible === this.visible) return
    this.visible = visible
    this.schedule()
  }

  /** The tray or one of the warnings was turned on or off. */
  settingsChanged(): void {
    this.schedule()
  }

  /** The key was saved or cleared in Settings: everything of the old one goes at once, and an open page reads again. */
  keyChanged(): void {
    // The read under way (if any) is left to end by itself: the epoch keeps its answer out, and nothing waits for it.
    this.reading = null
    this.forget()
    this.set({ loading: false })
    if (this.watching) void this.read()
    else this.schedule()
  }

  /** The number of the newest Destroy under way; 0 = none. For the question before a quit. */
  destroyRunning(): number {
    return Math.max(0, ...this.destroying.values())
  }

  /** A quit is certain now: no new question or Destroy from here on (one under way goes on). There is no way back. */
  close(): void {
    this.closing = true
  }

  /** Nothing is read, sent or told any more. */
  dispose(): void {
    this.disposed = true
    this.stopTimer()
  }

  // ---------- reading ----------

  private get watching(): boolean {
    return this.pageOpen && this.visible
  }

  private backgroundOn(): boolean {
    return this.deps.background && this.deps.trayOn() && (this.deps.warnIdle() || this.deps.warnMoney())
  }

  private set(patch: Partial<Omit<RentalsState, 'seq'>>): void {
    this.current = { ...this.current, ...patch, seq: this.current.seq + 1 }
    if (this.disposed) return
    try {
      this.deps.emit(this.current)
    } catch {
      // A window that is going away.
    }
  }

  private hash(key: string): string {
    return createHmac('sha256', this.salt).update(key).digest('hex')
  }

  /** null = there is none; undefined = it could not be read. */
  private async key(): Promise<string | null | undefined> {
    try {
      return (await this.deps.readKey()) || null
    } catch {
      return undefined
    }
  }

  /** Drops everything that belongs to the key so far: it may be another account's now. */
  private forget(): void {
    this.epoch++
    this.keyHash = undefined
    this.authHash = null
    this.appliedNo = 0
    this.spells.clear()
    this.confirms.clear()
    this.creditRefused = null
    this.lowTold = false
    this.lowest = null
    void this.saveNote(null)
    this.deps.keyDropped?.()
    this.set({ rentals: null, at: null, credit: null, creditAt: null, problem: null, message: null, lastDestroy: null })
  }

  private hashOf(key: string | null): string | null {
    return key === null ? null : this.hash(key)
  }

  /**
   * The key as it was just read, outside a read of the list: when it is not the one that everything here belongs to,
   * all of that goes, as after a change in Settings. True = it was another one. (Check the epoch first: a key that was
   * asked for before a change must not count as a change back.)
   */
  private seen(key: string | null): boolean {
    const hash = this.hashOf(key)
    if (hash === this.keyHash) return false
    const changed = this.keyHash !== undefined
    if (changed) this.keyChanged()
    this.keyHash = hash
    return changed
  }

  /**
   * After an answer of vast.ai: is the key still the one it was asked with? 'unread' = it cannot be told. Whatever is
   * not 'same' must not be used.
   */
  private async keyStill(hash: string, epoch: number): Promise<'same' | 'changed' | 'unread'> {
    const key = await this.key()
    if (epoch !== this.epoch) return 'changed'
    if (key === undefined) return 'unread'
    this.seen(key)
    return this.hashOf(key) === hash ? 'same' : 'changed'
  }

  private stopTimer(): void {
    if (this.timer !== null) this.deps.timers.clear(this.timer)
    this.timer = null
  }

  /** Sets the next read by itself, if there is to be one. (While a read runs, its end does this.) */
  private schedule(): void {
    this.stopTimer()
    if (this.disposed || this.reading || (!this.watching && !this.backgroundOn())) return
    const since = this.endedAt === null ? (this.watching ? POLL_MS : 0) : this.deps.now() - this.endedAt
    const wait = Math.min(POLL_MS, Math.max(0, POLL_MS - since))
    this.timer = this.deps.timers.set(() => {
      this.timer = null
      void this.tick()
    }, wait)
  }

  private async tick(): Promise<void> {
    if (!this.watching && this.authHash !== null) {
      const key = await this.key()
      if (typeof key === 'string' && this.hash(key) === this.authHash && !this.watching) {
        this.endedAt = this.deps.now()
        this.schedule()
        return
      }
    }
    // (looked at again: a setting may have changed, or the window may be gone)
    if (this.watching || this.backgroundOn()) await this.read()
  }

  private read(): Promise<void> {
    if (this.disposed) return Promise.resolve()
    if (this.reading) return this.reading
    const mine: Promise<void> = this.readNow()
      .catch(() => {
        if (this.reading === mine) this.set({ loading: false, problem: 'unreachable', message: VAST_TEXT.network })
      })
      .finally(() => {
        // (the key changed meanwhile: a newer read, or none, has taken its place)
        if (this.reading !== mine) return
        this.reading = null
        this.endedAt = this.deps.now()
        this.schedule()
      })
    this.reading = mine
    return mine
  }

  /** A read that begins after this call: one under way may have asked before what just happened. */
  private async readAgain(): Promise<void> {
    if (this.reading) await this.reading
    await this.read()
  }

  private async readNow(): Promise<void> {
    const no = ++this.readNo
    this.readingNo = no
    let epoch = this.epoch
    this.stopTimer()
    this.set({ loading: true })
    const key = await this.key()
    if (epoch !== this.epoch) return
    if (key === undefined) return this.fail(no, 'unreachable', KEY_UNREADABLE)
    const hash = this.hashOf(key)
    if (hash !== this.keyHash) {
      // Changed by another program than Settings (the key files are shared).
      if (this.keyHash !== undefined) this.forget()
      this.keyHash = hash
      epoch = this.epoch
    }
    if (key === null) return this.fail(no, 'no-key', NO_KEY)
    let list: VastInstance[]
    try {
      list = await this.deps.api.list(key)
    } catch (e) {
      if (epoch !== this.epoch) return
      const auth = e instanceof VastApiError && e.kind === 'auth'
      if (auth) this.authHash = hash
      return this.fail(no, auth ? 'auth' : 'unreachable', textOf(e))
    }
    const at = this.deps.now()
    await this.readMarks()
    // Is it still the key this was asked with? (another program, or a save in Settings that has not been told yet)
    const now = await this.key()
    if (epoch !== this.epoch) return
    if (now !== undefined && this.hashOf(now) !== hash) return this.keyChanged()
    this.apply(no, list, at, { loading: false })
    // Not awaited: the list is on screen, and a slow or failed credit read must not hold it up.
    void this.readCredit(key, this.hash(key), epoch).catch(() => undefined)
  }

  // ---------- the check after a job (stillBilled.ts) ----------

  /** Whether a read that nobody asked for may be made now: with the tray on, or for an open page that can be seen. */
  mayReadNow(): boolean {
    return !this.disposed && this.deps.background && (this.deps.trayOn() || this.watching)
  }

  /** Changes with every change of the key: what was found before must not be told after. */
  keyMark(): number {
    return this.epoch
  }

  /**
   * The list from a read that begins after this call; null when it failed, the key changed or there is none. A key that
   * vast.ai refused is not asked again from here. Never throws.
   */
  async freshList(): Promise<RentalView[] | null> {
    const epoch = this.epoch
    if (this.authHash !== null) {
      const key = await this.key()
      if (typeof key !== 'string' || this.hash(key) === this.authHash) return null
    }
    const after = this.readNo
    await this.readAgain()
    if (this.disposed || epoch !== this.epoch || this.current.problem !== null || this.appliedNo <= after) return null
    return this.current.rentals
  }

  isDestroying(id: number): boolean {
    return this.destroying.has(id)
  }

  /** Whether the idle warning named this instance in its present spell. */
  idleNamed(id: number): boolean {
    return this.spells.get(id)?.warned === true
  }

  /** These are told about elsewhere: the idle warning leaves them out for this spell. The result takes that back. */
  claimIdle(ids: number[]): () => void {
    const claimed = ids.flatMap((id) => {
      const spell = this.spells.get(id)
      return spell && !spell.warned ? [spell] : []
    })
    for (const spell of claimed) spell.warned = true
    return () => {
      for (const spell of claimed) spell.warned = false
    }
  }

  // ---------- credit ----------

  private async readCredit(key: string, hash: string, epoch: number): Promise<void> {
    if (epoch !== this.epoch || this.disposed) return
    const no = ++this.creditNo
    let credit: number | null = null
    if (this.watching || this.creditRefused !== hash) {
      try {
        credit = await this.deps.api.credit(key)
        if (epoch === this.epoch) this.creditRefused = null
      } catch (e) {
        // A refusal here alone says nothing about the list: no problem is shown and the list is still read.
        if (epoch === this.epoch && e instanceof VastApiError && e.kind === 'auth') this.creditRefused = hash
      }
    }
    if (epoch !== this.epoch) return
    const still = await this.keyStill(hash, epoch)
    if (epoch !== this.epoch || still === 'changed') return
    if (still === 'unread') credit = null
    // A later read is shown already, or the list went meanwhile.
    if (no < this.creditApplied || this.current.rentals === null) return
    this.creditApplied = no
    this.set({ credit, creditAt: credit === null ? null : this.deps.now() })
    await this.warnCredit(epoch)
  }

  private mayWarnMoney(): boolean {
    return !this.disposed && this.deps.background && this.deps.trayOn() && this.deps.warnMoney()
  }

  /** One notification when the credit runs low, and none again until there was enough or nothing was billed. */
  private async warnCredit(epoch: number): Promise<void> {
    const { credit, rentals, problem } = this.current
    if (credit === null || rentals === null || problem !== null) return
    const left = creditLeft(credit, rentals)
    // With a price not reported the hours are only an upper bound: they show that there is enough only after credit was
    // added. Otherwise one instance without a price would keep the next warning away for good.
    const added = this.lowest !== null && credit > this.lowest
    const enough = left.hours !== null && left.hours >= LOW_CREDIT_CLEAR_HOURS && (left.unknownPrices === 0 || added)
    if (this.lowTold !== false) this.lowest = Math.min(this.lowest ?? credit, credit)
    if (enough || !somethingBilled(rentals)) {
      if (this.lowTold !== false) {
        this.lowTold = false
        this.lowest = null
        await this.saveNote(null)
      }
      return
    }
    if (!left.low || !this.mayWarnMoney()) return
    if (this.lowTold === undefined) {
      const text = await this.deps.readNote().catch(() => null)
      if (epoch !== this.epoch) return
      // (another read may have settled it meanwhile)
      this.lowTold ??= toldIn(text, this.deps.now())
    }
    if (this.lowTold) return
    this.lowTold = true
    this.lowest = credit
    // Saved before it is shown, so a restart does not repeat it. When that fails, this run still remembers.
    await this.saveNote(JSON.stringify({ version: 1, lowCredit: true, at: this.deps.now() }))
    if (epoch !== this.epoch || !this.mayWarnMoney()) return
    try {
      this.deps.notify({ title: 'vast.ai credit is running low', body: `${lowCreditLine(left)}.\n${LOW_CREDIT_ADVICE}` })
    } catch {
      // Windows shows none: the page still says it.
    }
  }

  private saveNote(text: string | null): Promise<void> {
    this.noteWrites = this.noteWrites.then(() => this.deps.writeNote(text)).catch(() => undefined)
    return this.noteWrites
  }

  private fail(no: number, problem: RentalsProblem, message: string): void {
    // A later look at the list succeeded meanwhile: this failure is old news.
    if (no < this.appliedNo) return this.set({ loading: false })
    this.appliedNo = no
    if (problem === 'unreachable') return this.set({ loading: false, problem, message })
    this.spells.clear()
    this.set({ loading: false, problem, message, rentals: null, at: null, credit: null, creditAt: null })
  }

  /** Shows a complete list read for the current key, unless a later one is shown already. */
  private apply(no: number, list: VastInstance[], at: number, done: { loading?: false } = {}): void {
    if (no < this.appliedNo) return this.set(done)
    this.appliedNo = no
    this.authHash = null
    this.sample(list, at)
    this.set({
      rentals: list.map((i) => this.view(i, at)),
      at,
      problem: null,
      message: null,
      listError: this.marks.error,
      ...done
    })
    this.warn(list)
  }

  private view(i: VastInstance, at: number): RentalView {
    const hours = i.startedAt === null ? null : Math.max(0, at - i.startedAt) / 3_600_000
    const spell = isIdle(i) ? this.spells.get(i.id) : undefined
    return {
      id: i.id,
      machineId: i.machineId,
      label: i.label,
      app: rentalApp(i.label),
      status: i.status,
      billing: i.billing,
      gpuName: i.gpuName,
      numGpus: i.numGpus,
      dollarsPerHour: i.dollarsPerHour,
      storagePerHour: i.storagePerHour,
      startedAt: i.startedAt,
      costUpTo: hours === null || i.dollarsPerHour === null ? null : i.dollarsPerHour * hours,
      gpuUtil: i.gpuUtil,
      idleSince: spell && spell.last - spell.since >= IDLE_MS ? spell.since : null,
      mark: this.markOf(i.machineId)
    }
  }

  // ---------- the machine lists ----------

  private markOf(machineId: number): RentalView['mark'] {
    if (machineId <= 0) return null
    if (this.marks.ignored.includes(machineId)) return 'ignored'
    return this.marks.favorites.includes(machineId) ? 'favorite' : null
  }

  private async readMarks(): Promise<void> {
    const no = ++this.marksNo
    let marks: MachineMarks
    try {
      marks = await this.deps.readMachines()
    } catch {
      marks = { ignored: [], favorites: [], error: 'The vast.ai machine list could not be read.' }
    }
    if (no < this.marksApplied) return
    this.marksApplied = no
    this.marks = marks
  }

  /** Never throws. */
  async setIgnored(id: unknown, ignored: unknown): Promise<RentalsAnswer<RentalsState>> {
    const rental = this.current.rentals?.find((r) => r.id === id)
    if (!rental || typeof ignored !== 'boolean') return { ok: false, message: 'That instance is not in the list any more. Refresh it.' }
    if (rental.machineId <= 0) return { ok: false, message: 'vast.ai did not say which machine this is.' }
    if (this.deps.ignoreOff) return { ok: false, message: IGNORE_OFF }
    try {
      await this.deps.setIgnored({ machineId: rental.machineId, gpu: gpuText(rental), ignored })
    } catch (e) {
      // (any other error can quote a path)
      return { ok: false, message: e instanceof MachineListError ? e.message : 'The vast.ai machine list could not be changed.' }
    }
    await this.readMarks()
    this.set({
      rentals: this.current.rentals?.map((r) => ({ ...r, mark: this.markOf(r.machineId) })) ?? null,
      listError: this.marks.error
    })
    return { ok: true, value: this.current }
  }

  // ---------- idle ----------

  /** Adds one reading to each instance's spell under the idle limit. */
  private sample(list: VastInstance[], at: number): void {
    const idle = new Set(list.filter(isIdle).map((i) => i.id))
    for (const id of [...this.spells.keys()]) if (!idle.has(id)) this.spells.delete(id)
    for (const id of idle) {
      const spell = this.spells.get(id)
      if (spell && at >= spell.last && at - spell.last <= SAMPLE_GAP_MS) spell.last = at
      else this.spells.set(id, { since: at, last: at, warned: false })
    }
  }

  /** One notification for the instances that are idle long enough and were not told about in this spell. */
  private warn(list: VastInstance[]): void {
    // (the background may be reading for the money warnings alone)
    if (this.disposed || !this.backgroundOn() || !this.deps.warnIdle()) return
    const due = list.filter((i) => {
      const spell = this.spells.get(i.id)
      // (one that is being destroyed is told about only if it stays)
      return !!spell && !this.destroying.has(i.id) && !spell.warned && spell.last - spell.since >= IDLE_MS
    })
    if (!due.length) return
    for (const i of due) this.spells.get(i.id)!.warned = true
    try {
      this.deps.notify(idleNote(due))
    } catch {
      // Windows shows none: the page still says it.
    }
  }

  // ---------- destroy ----------

  /** Reads the instance as it is now and opens the question for it. Never throws. */
  async prepareDestroy(id: unknown): Promise<RentalsAnswer<DestroyAsk>> {
    const say = (message: string): { ok: false; message: string } => ({ ok: false, message })
    if (!validId(id)) return say('That is not an instance.')
    const busy = say('This instance is being destroyed already.')
    if (this.closing) return say(CLOSING)
    if (this.destroying.has(id)) return busy
    const no = ++this.prepareNo
    this.lastPrepare.set(id, no)
    this.confirms.delete(id)
    const epoch = this.epoch
    const key = await this.key()
    if (epoch !== this.epoch) return say(KEY_CHANGED)
    if (key === undefined) return say(KEY_UNREADABLE)
    const changed = this.seen(key)
    if (key === null) return say(NO_KEY)
    // (the row that was clicked is of another account)
    if (changed) return say(KEY_CHANGED)
    const keyHash = this.hash(key)
    let inst: VastInstance | null
    let gone: Look | 'over' = 'unknown'
    try {
      inst = await this.deps.api.show(key, id)
      if (!inst) gone = await this.lookOnce({ id, keyHash })
    } catch (e) {
      return say(epoch === this.epoch ? textOf(e) : KEY_CHANGED)
    }
    const still = await this.keyStill(keyHash, epoch)
    // Nothing is awaited from here to the end.
    if (still !== 'same') return say(still === 'changed' ? KEY_CHANGED : KEY_UNREADABLE)
    if (this.closing) return say(CLOSING)
    if (this.destroying.has(id)) return busy
    if (this.lastPrepare.get(id) !== no) return say('This was asked again meanwhile.')
    if (!inst) {
      if (gone === 'gone') return say('vast.ai no longer has this instance.')
      if (gone === 'there') return say("vast.ai's answers about this instance do not agree. Check vast.ai.")
      void this.readAgain()
      return say('vast.ai answered that it has no such instance, but its list could not confirm that. Check vast.ai.')
    }
    const at = this.deps.now()
    const confirm: Confirm = {
      confirmId: randomBytes(16).toString('hex'),
      id,
      machineId: inst.machineId,
      label: inst.label,
      labelHash: inst.labelHash,
      startedAt: inst.startedAt,
      keyHash,
      preparedAt: at,
      expiresAt: at + CONFIRM_MS
    }
    this.confirms.set(id, confirm)
    return { ok: true, value: { confirmId: confirm.confirmId, expiresAt: confirm.expiresAt, rental: this.view(inst, at) } }
  }

  /** (A clock set back counts as expired too.) */
  private expired(c: Confirm): boolean {
    const at = this.deps.now()
    return at < c.preparedAt || at >= c.expiresAt
  }

  /** Destroys the instance of a confirm id, if it is still the one the question showed. Never throws. */
  async destroy(confirmId: unknown): Promise<DestroyResult> {
    // Used up before anything is awaited: a second call with the same id finds nothing.
    const c = [...this.confirms.values()].find((x) => x.confirmId === confirmId)
    if (!c) return refused(`This question was answered or asked again, or the vast.ai API key was changed. ${NOT_SENT}`)
    this.confirms.delete(c.id)
    if (this.closing) return refused(`${CLOSING} ${NOT_SENT}`)
    if (this.expired(c)) return refused(`The question was open too long. ${NOT_SENT}`)
    if (this.destroying.has(c.id)) return refused('This instance is being destroyed already.')
    // (the confirm is of this epoch: every change of the key drops them all)
    const epoch = this.epoch
    this.destroying.set(c.id, ++this.destroyNo)
    this.set({ destroying: [...this.destroying.keys()] })
    const progress = { sent: false }
    let result: DestroyResult
    try {
      result = await this.run(c, progress)
    } catch {
      result = progress.sent ? { outcome: 'unclear', message: UNCLEAR } : refused(`Something went wrong. ${NOT_SENT}`)
    }
    // (also notices a key that another program changed)
    await this.keyStill(c.keyHash, epoch).catch(() => undefined)
    // Nothing is awaited from here on. A newer read may have come in since the list that was the proof.
    if (result.outcome === 'destroyed' && epoch === this.epoch && this.current.rentals?.some((r) => r.id === c.id)) {
      result = { outcome: 'unclear', message: progress.sent ? UNCLEAR : NOT_CONFIRMED }
    }
    this.destroying.delete(c.id)
    this.set({
      destroying: [...this.destroying.keys()],
      // With another key meanwhile, only the caller is told: the page is about another account by now.
      ...(epoch === this.epoch ? { lastDestroy: { id: c.id, label: c.label, result, at: this.timeOr(c.preparedAt) } } : {})
    })
    void this.readAgain()
    return result
  }

  private timeOr(fallback: number): number {
    try {
      return this.deps.now()
    } catch {
      return fallback
    }
  }

  private async run(c: Confirm, progress: { sent: boolean }): Promise<DestroyResult> {
    const key = await this.key()
    if (typeof key !== 'string' || this.hash(key) !== c.keyHash) {
      return refused(`The vast.ai API key is not the one the question was asked with. ${NOT_SENT}`)
    }
    let inst: VastInstance | null
    try {
      inst = await this.deps.api.show(key, c.id)
    } catch (e) {
      return refused(`${textOf(e)} ${NOT_SENT}`)
    }
    if (!inst) {
      // Only a complete list without it proves that.
      const seen = await this.lookOnce(c)
      if (seen === 'there') return refused(`vast.ai gave two different answers about this instance. ${NOT_SENT} Check vast.ai.`)
      if (seen !== 'gone') return { outcome: 'unclear', message: NOT_CONFIRMED }
      return { outcome: 'destroyed', message: 'vast.ai no longer has this instance: it was already gone.' }
    }
    if (inst.machineId !== c.machineId || inst.labelHash !== c.labelHash || inst.startedAt !== c.startedAt) {
      return refused(`The instance changed since the question. ${NOT_SENT} Look at it again first.`)
    }
    // Reading the instance can take a while: is it still the key the question was asked with?
    const again = await this.key()
    // Nothing is awaited from here to the DELETE.
    if (typeof again !== 'string' || this.hash(again) !== c.keyHash) {
      return refused(`The vast.ai API key was changed since the question. ${NOT_SENT}`)
    }
    if (this.expired(c)) return refused(`The question was open too long. ${NOT_SENT}`)
    if (this.disposed) return refused(NOT_SENT)

    progress.sent = true
    const reply = await this.deps.api.destroy(again, c.id).catch((): DestroyReply => ({ kind: 'unknown' }))
    if (reply.kind === 'refused') return refused(`${VAST_TEXT[reply.reason]} ${STILL_THERE}`)
    return (await this.provenGone(c))
      ? { outcome: 'destroyed', message: "The instance is gone: vast.ai's list no longer has it." }
      : { outcome: 'unclear', message: UNCLEAR }
  }

  /** Resolves after `ms`, for a race; `end` takes its timer away. */
  private limit(ms: number): { over: Promise<'over'>; end: () => void } {
    const { timers } = this.deps
    let timer: unknown
    const over = new Promise<'over'>((resolve) => {
      timer = timers.set(() => resolve('over'), ms)
    })
    return { over, end: () => timers.clear(timer) }
  }

  /** One look, for a minute at most. */
  private lookOnce(c: { id: number; keyHash: string }): Promise<Look | 'over'> {
    const { over, end } = this.limit(PROOF_MS)
    return Promise.race([this.look(c), over]).finally(end)
  }

  /** Looks at the list until it no longer has the instance, for a minute at most. */
  private async provenGone(c: Confirm): Promise<boolean> {
    const { timers } = this.deps
    const { over, end } = this.limit(PROOF_MS)
    try {
      for (let wait = FIRST_LOOK_MS; ; wait = LOOK_EVERY_MS) {
        let pause: unknown
        const waited = new Promise<'look'>((resolve) => {
          pause = timers.set(() => resolve('look'), wait)
        })
        const next = await Promise.race([waited, over])
        timers.clear(pause)
        if (next === 'over' || this.disposed) return false
        const seen = await Promise.race([this.look(c), over])
        if (seen === 'gone') return true
        if (seen === 'over') return false
      }
    } finally {
      end()
    }
  }

  /**
   * One complete list with the same key: whether it has the instance. 'unknown' for anything else (another key, no
   * answer, a list that could not be read whole, or one that a newer read has replaced), which proves nothing. Never
   * throws.
   */
  private async look(c: { id: number; keyHash: string }): Promise<Look> {
    const no = ++this.readNo
    const epoch = this.epoch
    const key = await this.key()
    if (epoch !== this.epoch || key === undefined) return 'unknown'
    this.seen(key)
    if (key === null || this.hash(key) !== c.keyHash) return 'unknown'
    let list: VastInstance[]
    try {
      list = await this.deps.api.list(key)
    } catch {
      return 'unknown'
    }
    const at = this.deps.now()
    if ((await this.keyStill(c.keyHash, epoch)) !== 'same') return 'unknown'
    // Shown at once (a reading for the idle history too), and no read that began earlier can bring the instance back.
    this.apply(no, list, at)
    // A read that began later knows better: its answer is waited for (every caller has a limit).
    if (this.reading && this.readingNo > no) await this.reading
    if (epoch !== this.epoch || no < this.appliedNo) return 'unknown'
    return list.some((i) => i.id === c.id) ? 'there' : 'gone'
  }
}
