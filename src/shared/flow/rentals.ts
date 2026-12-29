// The rented machines of a workflow: which file counts for each of them, what they cost, and what is still to be ended
// (docs/job-contract.md, "Rentals"; docs/workflow-runner.md, "Rented machines"). Pure: the runner and the launcher read
// the same files and come to the same answer.
import { obj, rentalOk, startKey, type Rental } from './contract'

/** The machine's own timer runs this much longer than the approved hours, so that the files can be fetched. */
export const RESERVE_HOURS = 0.5
export const HOUR_MS = 3_600_000

/** Dollars to a millionth: sums of prices do not come out a hair above the limit they fit exactly. */
export const dollars = (v: number): number => Math.round(v * 1e6) / 1e6
/** As shown to the user. */
export const usd = (v: number): string => `$${v.toFixed(2)}`

/** The most one rental may cost: its price for the hours and the reserve, and all of its traffic. */
export const worstOf = (r: { pricePerHour: number; hours: number; mostTraffic: number }): number =>
  dollars(r.pricePerHour * (r.hours + RESERVE_HOURS) + r.mostTraffic)

// ---------- which file counts ----------

/** The app that rented a machine, by the start of its label. Only the app that rented one knows how to end it. */
const LABELS: [string, string][] = [['rulz-cap-', 'training-captioner'], ['rulz-trainer-', 'rulz-trainer']]
/** The app that a label names, for a machine whose step is not known; null for a label of neither. */
export const appOfLabel = (label: string): string | null => LABELS.find(([start]) => label.startsWith(start))?.[1] ?? null

/** Nothing of it is left to end. A stopped machine costs its disk only. */
export const settled = (r: Pick<Rental, 'state'>): boolean => r.state === 'stopped' || r.state === 'deleted' || r.state === 'none'
/** There is no such machine, or not any more. That is final. */
export const gone = (r: Pick<Rental, 'state'>): boolean => r.state === 'deleted' || r.state === 'none'
export const exists = (r: Pick<Rental, 'instance'>): boolean => r.instance !== null

/** The rentals of one `job.json` that could be read, or of the record the runner keeps. */
export interface RentalFile {
  /** When it was written last, in ms. */
  at: number
  /** The `--out` folder inside the run folder, such as "steps/7-train" or "ends/1"; null for the runner's own record. */
  out: string | null
  /** The step that wrote it; null for a rental-end. */
  step: string | null
  rentals: Rental[]
}

/**
 * Which file counts, for each start key: `deleted` or `none` in any file is final, else the file that was written last. Two
 * written at the same time: the one by which there is still something to end.
 */
export function whichCounts(files: RentalFile[]): Map<string, { rental: Rental; at: number }> {
  const found = new Map<string, { rental: Rental; at: number }>()
  for (const f of files) {
    for (const rental of f.rentals) {
      const was = found.get(rental.key)
      const later =
        !was || (gone(rental) !== gone(was.rental) ? gone(rental) : f.at !== was.at ? f.at > was.at : settled(was.rental) && !settled(rental))
      if (later) found.set(rental.key, { rental, at: f.at })
    }
  }
  return found
}

/** Only the fields of the contract: a `job.json` may hold more, which is copied nowhere. */
export function plainRental(r: Rental): Rental {
  const { key, label, state, instance, gpu, pricePerHour, diskPerDay, mostTraffic, startedAt, timerEndsAt, held } = r
  return { key, label, state, instance, gpu, pricePerHour, diskPerDay, mostTraffic, startedAt, timerEndsAt, ...(held ? { held } : {}) }
}

// ---------- the runner's record of a rental ----------

/** What the runner keeps of a rental in `state.json` (`rentals`), and writes to `spend.jsonl` at every change. */
export interface RentalNote {
  /** As the file that counts has it. */
  rental: Rental
  /** When that file was written. */
  at: number
  /** The step that rented it; null when that is not known. */
  step: string | null
  /** The result folders of the steps that used it, inside the run folder. */
  outs: string[]
  /** The approved hours; null when they are not known. */
  hours: number | null
  /** The highest price per hour that was ever told of it, by the app or by vast.ai. */
  price: number
  /** When the runner first knew that it is stopped or gone; null while it is neither. */
  settledAt: number | null
  /** The most that was ever counted as spent for it, and the latest time it was counted. Neither ever goes down. */
  last?: { at: number; spent: number }
  /** vast.ai does not list it any more, and it was not this workflow that deleted it. */
  vanished?: true
  /** The files that are not on this PC, as the last rental-end named them (at most MISSING_MAX), and how many there are. */
  missing?: string[]
  missingCount?: number
}

export const MISSING_MAX = 100
const OUTS_MAX = 20

const isTime = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v) && v >= 0
const isMoney = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v) && v >= 0
const orNull = (v: unknown, ok: (x: unknown) => boolean): boolean => v === null || ok(v)
const flag = (v: unknown): boolean => v === undefined || v === true
const lastOk = (v: unknown): boolean => v === undefined || (obj(v) && isTime(v.at) && isMoney(v.spent))

export function noteOk(v: unknown): v is RentalNote {
  return (
    obj(v) && obj(v.rental) && rentalOk(v.rental) && isTime(v.at) && orNull(v.step, (x) => typeof x === 'string') &&
    Array.isArray(v.outs) && v.outs.length <= OUTS_MAX && v.outs.every((o) => typeof o === 'string' && /^steps\/[a-z0-9-]+$/.test(o)) &&
    orNull(v.hours, isMoney) && isMoney(v.price) && orNull(v.settledAt, isTime) && lastOk(v.last) && flag(v.vanished) &&
    (v.missing === undefined || (Array.isArray(v.missing) && v.missing.length <= MISSING_MAX && v.missing.every((m) => typeof m === 'string'))) &&
    (v.missingCount === undefined || isTime(v.missingCount))
  )
}

/** What the record needs to know of the workflow. */
export interface Renter {
  /** The step that rented the machine a step used: the training, for its test. */
  of(step: string): string
  /** The approved hours of a step that rents. */
  hours(step: string): number | null
}

/** Adds what the files say to the record. Nothing that was ever noted is lost, whatever becomes of its file. */
export function foldNotes(old: RentalNote[], files: RentalFile[], w: Renter, now: number): RentalNote[] {
  const counts = whichCounts([...files, ...old.map((n) => ({ at: n.at, out: null, step: n.step, rentals: [n.rental] }))])
  // (in the order they were first noted)
  const keys = [...new Set([...old.map((n) => n.rental.key), ...counts.keys()])]
  return keys.map((key) => {
    const { rental, at } = counts.get(key)!
    const was = old.find((n) => n.rental.key === key)
    const mine = files.flatMap((f) => f.rentals.filter((r) => r.key === key).map((r) => ({ f, r })))
    const from = mine.find((m) => m.f.step !== null)?.f.step
    const step = was?.step ?? (from ? w.of(from) : null)
    const outs = [...new Set([...(was?.outs ?? []), ...mine.flatMap((m) => (m.f.step !== null && m.f.out !== null ? [m.f.out] : []))])]
    const starts = [rental, was?.rental, ...mine.map((m) => m.r)].flatMap((r) => (r?.startedAt ? [r.startedAt] : []))
    const over = settled(rental)
    const note: RentalNote = {
      rental: starts.length && rental.startedAt !== null ? { ...rental, startedAt: Math.min(...starts) } : rental,
      at, step, outs: outs.length > OUTS_MAX ? [outs[0], ...outs.slice(1 - OUTS_MAX)] : outs,
      hours: was?.hours ?? (step === null ? null : w.hours(step)),
      price: Math.max(was?.price ?? 0, ...mine.map((m) => m.r.pricePerHour), rental.pricePerHour),
      settledAt: over ? (was && settled(was.rental) && was.settledAt !== null ? was.settledAt : now) : null
    }
    if (was?.vanished) note.vanished = true
    if (was?.missing && !gone(rental)) Object.assign(note, { missing: was.missing, missingCount: was.missingCount ?? was.missing.length })
    if (was?.last) note.last = was.last
    return counted(note, now)
  })
}

/** The note with what was spent by now, so that no later clock and no later file can make it less. */
export function counted(n: RentalNote, now: number): RentalNote {
  const cost = exists(n.rental) ? costOf(n, now) : null
  if (!cost) return n
  const at = Math.max(n.last?.at ?? 0, settled(n.rental) ? (n.settledAt ?? now) : now)
  return { ...n, last: { at, spent: Math.max(n.last?.spent ?? 0, cost.spent) } }
}

/** Written behind a line that a runner did not get to finish, by the next one: that line is no damage. */
export const CUT = '\n{"cut":true}\n'

/** Every line of `spend.jsonl` can be read, besides one that was cut off when the PC went off. */
export function spendWhole(text: string): boolean {
  const lines = text.split('\n')
  const read = lines.map((line): 'note' | 'cut' | 'empty' | 'bad' => {
    if (!line.trim()) return 'empty'
    try {
      const x = JSON.parse(line) as unknown
      return obj(x) && x.cut === true ? 'cut' : obj(x) && noteOk(x.note) ? 'note' : 'bad'
    } catch {
      return 'bad'
    }
  })
  return read.every((r, i) => r !== 'bad' || i === lines.length - 1 || read[i + 1] === 'cut')
}

/** The record in `spend.jsonl`: of each rental the last line that can be read. */
export function notesOfSpend(text: string): RentalNote[] {
  const last = new Map<string, RentalNote>()
  for (const line of text.split('\n')) {
    try {
      const x = JSON.parse(line) as unknown
      if (obj(x) && noteOk(x.note)) last.set(x.note.rental.key, x.note)
    } catch {
      // A line that was cut off.
    }
  }
  return [...last.values()]
}

/**
 * Two notes of one rental: the newer one counts, and no cost of the other is lost. Of two equally new ones `a`, the state's:
 * only that has the files that are missing.
 */
function joinTwo(a: RentalNote, b: RentalNote): RentalNote {
  const [ga, gb] = [gone(a.rental), gone(b.rental)]
  const [n, o] = (ga !== gb ? ga : a.at >= b.at) ? [a, b] : [b, a]
  const most = (x: number | null, y: number | null): number | null => (x === null ? y : y === null ? x : Math.max(x, y))
  const outs = [...new Set([...n.outs, ...o.outs])]
  const last = n.last && o.last ? { at: Math.max(n.last.at, o.last.at), spent: Math.max(n.last.spent, o.last.spent) } : (n.last ?? o.last)
  return {
    ...n, step: n.step ?? o.step, outs: outs.slice(0, OUTS_MAX), hours: most(n.hours, o.hours), price: Math.max(n.price, o.price),
    settledAt: settled(n.rental) ? most(n.settledAt, o.settledAt) : null,
    ...(last ? { last } : {})
  }
}

/** The record as the state and as `spend.jsonl` have it. The state may be the older one: it is saved after the other. */
export function joinNotes(saved: RentalNote[], spend: RentalNote[]): RentalNote[] {
  const other = (n: RentalNote, list: RentalNote[]): RentalNote | undefined => list.find((x) => x.rental.key === n.rental.key)
  return [
    ...saved.map((n) => {
      const s = other(n, spend)
      return s ? joinTwo(n, s) : n
    }),
    ...spend.filter((n) => !other(n, saved))
  ]
}

export const openNote = (n: RentalNote): boolean => !settled(n.rental)

// ---------- what they cost ----------

export interface Cost {
  /** In dollars, at most: the traffic counts in full, and the time until the runner knew that it had ended. */
  spent: number
  /** What it may still cost until its own timer ends it. */
  committed: number
}

/** The clock of a PC is set right by a little now and then. More than this, and its times contradict each other. */
const CLOCK_MS = 5 * 60_000

/**
 * What a rental has cost and may still cost. Null when that cannot be said: unknown is never 0. The price per hour has the
 * disk in it; what the disk of a stopped machine costs has no end, so it is not counted here but shown per day. Never less
 * than was counted before; and when the clock was set back, so that nobody knows how long it ran, the most it can cost.
 */
export function costOf(n: RentalNote, now: number): Cost | null {
  const r = n.rental
  const before = n.last?.spent ?? 0
  if (r.state === 'none') return { spent: before, committed: 0 }
  if (r.startedAt === null) return null
  const timer = r.timerEndsAt === null || r.timerEndsAt <= r.startedAt ? null : (r.timerEndsAt - r.startedAt) / HOUR_MS
  if (n.hours === null && timer === null) return null
  const most = dollars(n.price * Math.max(n.hours === null ? 0 : n.hours + RESERVE_HOURS, timer ?? 0) + r.mostTraffic)
  // (not known whether it was rented: all of it may still come)
  if (r.state === 'asked' || r.state === 'unclear') return { spent: before, committed: Math.max(0, dollars(most - before)) }
  const end = settled(r) ? (n.settledAt ?? now) : now
  const setBack = end < Math.max(r.startedAt, n.last?.at ?? 0) - CLOCK_MS
  const ran = Math.max(0, end - r.startedAt) / HOUR_MS
  const spent = Math.max(before, setBack ? most : Math.min(most, dollars(n.price * ran + r.mostTraffic)))
  return { spent, committed: settled(r) ? 0 : Math.max(0, dollars(most - spent)) }
}

export interface Totals extends Cost {
  /** False: of one of them it is not known what it costs, so the sums are too low. */
  known: boolean
}

/** All rentals of a workflow together, the stopped and deleted ones too. */
export function totalsOf(notes: RentalNote[], now: number): Totals {
  const costs = notes.map((n) => costOf(n, now))
  const sum = (of: (c: Cost) => number): number => dollars(costs.reduce((a, c) => a + (c ? of(c) : 0), 0))
  return { spent: sum((c) => c.spent), committed: sum((c) => c.committed), known: costs.every((c) => c !== null) }
}

/** What it costs per day as it is now; null when that is not known. */
export function perDay(r: Rental, price = r.pricePerHour): number | null {
  if (gone(r)) return 0
  return r.state === 'stopped' ? r.diskPerDay : dollars(price * 24)
}

// ---------- in words ----------

/** A machine as the user finds it at vast.ai. */
export const machineText = (r: Rental): string => `${r.gpu} (${r.instance === null ? `label ${r.label}` : `instance ${r.instance}`})`

export function perDayText(r: Rental, price?: number): string {
  const v = perDay(r, price)
  return v === null ? 'and the price of its disk is not known' : `and costs ${usd(v)} per day`
}

/** What happened to a rental, as a line of the run page. `stopping`: the workflow is, so nothing comes that a machine is held for. */
export function changeText(n: RentalNote, stopping = false): string {
  const r = n.rental
  switch (r.state) {
    case 'asked':
      return `A ${r.gpu} for ${usd(n.price)} per hour is being rented on vast.ai (label ${r.label}).`
    case 'unclear':
      return `vast.ai did not answer whether the machine was rented (label ${r.label}).`
    case 'none':
      return `There is no rented machine with the label ${r.label}.`
    case 'starting':
      return `Rented: ${machineText(r)} for ${usd(n.price)} per hour. It is starting.`
    case 'running':
      return r.held ? `The ${machineText(r)} ${stopping ? 'is handed over, so that it can be ended' : 'is kept for the next step'}.` : `The ${machineText(r)} runs.`
    case 'stopped':
      return `The ${machineText(r)} is stopped, ${perDayText(r)}.`
    case 'deleted':
      return n.vanished ? `vast.ai does not list the ${machineText(r)} any more. This workflow did not delete it.` : `The ${machineText(r)} is deleted.`
  }
}

// ---------- the last look ----------

/** A machine of this workflow that vast.ai still lists. */
export interface LeftMachine {
  key: string
  instance: number
  label: string
  gpu: string
  /** As vast.ai says it, such as "running" or "exited". */
  status: string
  /** It costs its full price. Null: vast.ai says something of it that does not tell, so the look is not sure. */
  billing: boolean | null
  /** In dollars; null when it is not known. */
  perDay: number | null
}

/** An entry of `unread` in a sentence: a result folder, or a whole folder of the run. */
export const unreadName = (o: string): string => (o.includes('/') ? o : `something in the folder ${o}`)

/** Why a look failed when vast.ai gave no answer: the one reason that may be over in a minute. */
export const NO_ANSWER = 'vast.ai could not be reached.'

/** What vast.ai's own list said about the machines of this workflow. */
export interface LastLook {
  /** When it was asked. */
  at: number
  /** The answer was whole, and says something about every one of them. Only then does an empty `left` mean that none is left. */
  sure: boolean
  left: LeftMachine[]
  /** Why it is not sure. */
  why: string | null
}

const leftOk = (v: unknown): boolean =>
  obj(v) && startKey(v.key) && Number.isInteger(v.instance) && typeof v.label === 'string' && typeof v.gpu === 'string' &&
  typeof v.status === 'string' && (v.billing === null || typeof v.billing === 'boolean') && orNull(v.perDay, isMoney)

export const lookOk = (v: unknown): v is LastLook =>
  obj(v) && isTime(v.at) && typeof v.sure === 'boolean' && Array.isArray(v.left) && v.left.every(leftOk) && orNull(v.why, (x) => typeof x === 'string')

// ---------- the runner's own rental-end ----------

export type EndHow = 'stop' | 'delete' | 'delete-anyway' | 'dismiss'
export const END_HOW: readonly EndHow[] = ['stop', 'delete', 'delete-anyway', 'dismiss']

/** The keys of a list of notes in an object of the state that may be damaged. */
export const keysOk = (v: unknown): boolean => Array.isArray(v) && v.length > 0 && v.length <= 20 && v.every(startKey)
