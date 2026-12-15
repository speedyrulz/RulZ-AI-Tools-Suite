// The Rentals page's main-process side: the list of the vast.ai account's instances (read while the page is open, or in
// the background for the idle warning), and Destroy for one instance after a question. Contract: src/shared/rentals.ts.
//
// The rules this file keeps:
// - Nothing is destroyed without a confirm id of prepareDestroy, each good for one try of two minutes; one DELETE is
//   sent per try and it is never repeated. "Destroyed" needs proof (a complete list without the instance); an answer
//   that could not be read proves nothing.
// - The API key is read anew for each use and never kept: only a salted hash of it stays in memory, to notice another
//   key. No state, answer, error or notification holds it, or any text from a vast.ai answer but the RentalView fields.
// - Everything outside (vast.ai, the key, files, clock, timers, window) is given to the constructor; nothing defaults.

import { createHmac, randomBytes } from 'node:crypto'
import {
  IDLE_MS,
  IDLE_UTIL,
  rentalApp,
  type DestroyAsk,
  type DestroyResult,
  type RentalsAnswer,
  type RentalsProblem,
  type RentalsState,
  type RentalView
} from '@shared/rentals'
import { VAST_TEXT, VastApiError, type DestroyReply, type RentalsApi, type Timers, type VastInstance } from './vastApi'

/** From the end of one read to the next. */
export const POLL_MS = 5 * 60_000
/** Two readings further apart than this (a sleep, no connection) say nothing about the time between them. */
export const SAMPLE_GAP_MS = 12 * 60_000
export const CONFIRM_MS = 2 * 60_000
/** After the DELETE: the first look at the list, the wait between looks, and when to give up. */
export const FIRST_LOOK_MS = 3_000
export const LOOK_EVERY_MS = 5_000
export const PROOF_MS = 60_000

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
  /** Marks a machine in the shared list; throws an Error with a text for the user. */
  setIgnored(change: { machineId: number; gpu: string; ignored: boolean }): Promise<void>
  /** Epoch ms. */
  now(): number
  timers: Timers
  emit(state: RentalsState): void
  notify(note: IdleNote): void
  /** May read in the background at all: only the installed launcher on its own profile. */
  background: boolean
  trayOn(): boolean
  /** The "Warn about idle rentals" setting. */
  warnIdle(): boolean
}

interface Confirm {
  confirmId: string
  id: number
  machineId: number
  label: string
  startedAt: number | null
  keyHash: string
  preparedAt: number
  expiresAt: number
}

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
const UNCLEAR =
  "The destroy request was sent, but vast.ai's list has not shown the instance gone. Check vast.ai: while it is there, it is billed."

const refused = (message: string): DestroyResult => ({ outcome: 'refused', message })

/** The fixed sentence for a failed read; an error of any other kind is never quoted. */
const textOf = (e: unknown): string => (e instanceof VastApiError ? VAST_TEXT[e.kind] : VAST_TEXT.network)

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
    listError: null
  }
  private readonly salt = randomBytes(32)
  /** The key the list and the idle history belong to; null = none read. */
  private keyHash: string | null = null
  /** The key vast.ai refused: the background asks nothing until there is another one. */
  private authHash: string | null = null

  private reading: Promise<void> | null = null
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

  private readonly spells = new Map<number, Spell>()
  /** The open Destroy question of each instance. */
  private readonly confirms = new Map<number, Confirm>()
  private prepareNo = 0
  private readonly lastPrepare = new Map<number, number>()
  private readonly destroying = new Set<number>()

  constructor(private readonly deps: RentalsDeps) {}

  state(): RentalsState {
    return this.current
  }

  /** Reads the list now, or joins the read under way. Never throws. */
  async refresh(): Promise<RentalsState> {
    await this.read()
    return this.current
  }

  /** The page was opened (reads now) or left; also called for a window that was closed, reloaded or crashed. */
  watch(open: boolean): RentalsState {
    this.pageOpen = open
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

  /** The tray or the idle warning was turned on or off. */
  settingsChanged(): void {
    this.schedule()
  }

  /** The saved key was changed in Settings: a page that shows the old one's answer reads again. */
  keyChanged(): void {
    if (this.watching) void this.readAgain()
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
    return this.deps.background && this.deps.trayOn() && this.deps.warnIdle()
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
    this.reading ??= this.readNow()
      .catch(() => this.set({ loading: false, problem: 'unreachable', message: VAST_TEXT.network }))
      .finally(() => {
        this.reading = null
        this.endedAt = this.deps.now()
        this.schedule()
      })
    return this.reading
  }

  /** A read that begins after this call: one under way may have asked before what just happened. */
  private async readAgain(): Promise<void> {
    if (this.reading) await this.reading
    await this.read()
  }

  private async readNow(): Promise<void> {
    const no = ++this.readNo
    this.stopTimer()
    this.set({ loading: true })
    const key = await this.key()
    if (key === undefined) return this.fail(no, 'unreachable', KEY_UNREADABLE)
    const hash = key === null ? null : this.hash(key)
    if (hash !== this.keyHash) {
      // Another key may be another account's: nothing of the old one stays.
      this.keyHash = hash
      this.authHash = null
      this.appliedNo = 0
      this.spells.clear()
      this.set({ rentals: null, at: null, problem: null, message: null })
    }
    if (key === null) return this.fail(no, 'no-key', NO_KEY)
    let list: VastInstance[]
    try {
      list = await this.deps.api.list(key)
    } catch (e) {
      const auth = e instanceof VastApiError && e.kind === 'auth'
      if (auth) this.authHash = hash
      return this.fail(no, auth ? 'auth' : 'unreachable', textOf(e))
    }
    const at = this.deps.now()
    await this.readMarks()
    this.apply(no, list, at, { loading: false })
  }

  private fail(no: number, problem: RentalsProblem, message: string): void {
    // A later look at the list succeeded meanwhile: this failure is old news.
    if (no < this.appliedNo) return this.set({ loading: false })
    this.appliedNo = no
    if (problem === 'unreachable') return this.set({ loading: false, problem, message })
    this.spells.clear()
    this.set({ loading: false, problem, message, rentals: null, at: null })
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
      dollarsPerHour: i.dollarsPerHour ?? 0,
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
    try {
      await this.deps.setIgnored({ machineId: rental.machineId, gpu: gpuText(rental), ignored })
    } catch (e) {
      return { ok: false, message: (e instanceof Error && e.message) || 'The vast.ai machine list could not be changed.' }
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
    if (this.disposed || !this.deps.trayOn() || !this.deps.warnIdle()) return
    const due = list.filter((i) => {
      const spell = this.spells.get(i.id)
      return !!spell && !spell.warned && spell.last - spell.since >= IDLE_MS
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
    if (!validId(id)) return { ok: false, message: 'That is not an instance.' }
    const busy = { ok: false as const, message: 'This instance is being destroyed already.' }
    if (this.destroying.has(id)) return busy
    const no = ++this.prepareNo
    this.lastPrepare.set(id, no)
    this.confirms.delete(id)
    const key = await this.key()
    if (typeof key !== 'string') return { ok: false, message: key === null ? NO_KEY : KEY_UNREADABLE }
    let inst: VastInstance | null
    try {
      inst = await this.deps.api.show(key, id)
    } catch (e) {
      return { ok: false, message: textOf(e) }
    }
    if (!inst) {
      void this.readAgain()
      return { ok: false, message: 'vast.ai no longer has this instance.' }
    }
    if (this.destroying.has(id)) return busy
    if (this.lastPrepare.get(id) !== no) return { ok: false, message: 'This was asked again meanwhile.' }
    const at = this.deps.now()
    const confirm: Confirm = {
      confirmId: randomBytes(16).toString('hex'),
      id,
      machineId: inst.machineId,
      label: inst.label,
      startedAt: inst.startedAt,
      keyHash: this.hash(key),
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
    if (!c) return refused(`This question was answered or asked again. ${NOT_SENT}`)
    this.confirms.delete(c.id)
    if (this.expired(c)) return refused(`The question was open too long. ${NOT_SENT}`)
    if (this.destroying.has(c.id)) return refused('This instance is being destroyed already.')
    this.destroying.add(c.id)
    const progress = { sent: false }
    let result: DestroyResult
    try {
      result = await this.run(c, progress)
    } catch {
      result = progress.sent ? { outcome: 'unclear', message: UNCLEAR } : refused(`Something went wrong. ${NOT_SENT}`)
    } finally {
      this.destroying.delete(c.id)
    }
    void this.readAgain()
    return result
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
      // Asked of the list too: it must not say the opposite.
      if ((await this.look(c)) === 'there') {
        return refused(`vast.ai gave two different answers about this instance. ${NOT_SENT} Check vast.ai.`)
      }
      return { outcome: 'destroyed', message: 'vast.ai no longer has this instance: it was already gone.' }
    }
    if (inst.machineId !== c.machineId || inst.label !== c.label || inst.startedAt !== c.startedAt) {
      return refused(`The instance changed since the question. ${NOT_SENT} Look at it again first.`)
    }
    if (this.expired(c)) return refused(`The question was open too long. ${NOT_SENT}`)
    if (this.disposed) return refused(NOT_SENT)

    progress.sent = true
    const reply = await this.deps.api.destroy(key, c.id).catch((): DestroyReply => ({ kind: 'unknown' }))
    if (reply.kind === 'refused') return refused(`${VAST_TEXT[reply.reason]} ${STILL_THERE}`)
    return (await this.provenGone(c))
      ? { outcome: 'destroyed', message: "The instance is gone: vast.ai's list no longer has it." }
      : { outcome: 'unclear', message: UNCLEAR }
  }

  /** Looks at the list until it no longer has the instance, for a minute at most. */
  private async provenGone(c: Confirm): Promise<boolean> {
    const { timers } = this.deps
    let limit: unknown
    const over = new Promise<'over'>((resolve) => {
      limit = timers.set(() => resolve('over'), PROOF_MS)
    })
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
      timers.clear(limit)
    }
  }

  /**
   * One complete list with the same key: whether it has the instance. 'unknown' for anything else (another key, no
   * answer, a list that could not be read whole), which proves nothing. Never throws.
   */
  private async look(c: Confirm): Promise<'gone' | 'there' | 'unknown'> {
    const no = ++this.readNo
    const key = await this.key()
    if (typeof key !== 'string' || this.hash(key) !== c.keyHash) return 'unknown'
    let list: VastInstance[]
    try {
      list = await this.deps.api.list(key)
    } catch {
      return 'unknown'
    }
    if (list.some((i) => i.id === c.id)) return 'there'
    // Shown at once, and no read that began earlier can bring the instance back.
    if (this.keyHash === c.keyHash) this.apply(no, list, this.deps.now())
    return 'gone'
  }
}
