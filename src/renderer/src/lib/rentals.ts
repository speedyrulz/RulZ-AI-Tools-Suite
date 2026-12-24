// Pure logic of the Rentals page: sorting, totals, durations and texts. No window, no clock of its own (`now` is always
// passed in), nothing here talks to the main process, so tests/rentalsUi.test.ts can run it all.
import { findApp } from '@shared/catalog'
import {
  creditLeft,
  duration,
  IDLE_MS,
  IDLE_UTIL,
  LOW_CREDIT_HOURS,
  somethingBilled,
  timeLeft,
  type DestroyAsk,
  type DestroyOutcome,
  type RentalApp,
  type RentalsState,
  type RentalView
} from '@shared/rentals'

export { duration }

/** What the account line says: the list is the account of the vast.ai key in Settings, not necessarily every account. */
export const ACCOUNT_LINE =
  'Instances on the account of the vast.ai key in Settings, Keys. Apps with their own key may use another account.'

/** Dollars for a total or a cost: two decimals. */
export function dollars(n: number): string {
  return `$${(Number.isFinite(n) ? n : 0).toFixed(2)}`
}

/** A price per hour of one instance: three decimals under a dollar (a disk costs a cent or two), else two. */
export function rate(n: number): string {
  const v = Number.isFinite(n) ? n : 0
  return `$${v.toFixed(v < 1 ? 3 : 2)}`
}

/** What an instance costs per hour now: the full price while it bills, else its disk's. Never $0 for a missing price. */
export function priceText(r: Pick<RentalView, 'billing' | 'dollarsPerHour' | 'storagePerHour'>): string {
  if (r.billing) return r.dollarsPerHour === null ? 'not reported' : `${rate(r.dollarsPerHour)} per hour`
  return r.storagePerHour === null ? 'disk price not reported' : `${rate(r.storagePerHour)} per hour (disk)`
}

/** How long it has been running: "2 h 10 min", or null when vast.ai did not say when it started. */
export function runningFor(startedAt: number | null, now: number): string | null {
  return startedAt === null ? null : duration(now - startedAt)
}

/** "2x RTX 4090", "RTX 4090", or "GPU not reported". */
export function gpuLabel(r: Pick<RentalView, 'gpuName' | 'numGpus'>): string {
  const name = r.gpuName.trim()
  if (!name) return 'GPU not reported'
  return r.numGpus > 1 ? `${r.numGpus}x ${name}` : name
}

/** "RulZ AI Trainer" (the catalog's name) for a label's app. */
export function appName(app: RentalApp): string {
  return findApp(app)?.name ?? app
}

/** "Labelled by RulZ AI Trainer" or "Not labelled by a RulZ app". */
export function labelText(r: Pick<RentalView, 'app'>): string {
  return r.app ? `Labelled by ${appName(r.app)}` : 'Not labelled by a RulZ app'
}

export type Tone = 'ok' | 'warn' | 'neutral'

/** A status as a word and a tone (the page adds the icon): colour never says it alone. */
export function statusInfo(status: string): { word: string; tone: Tone } {
  switch (status.toLowerCase()) {
    case 'running':
      return { word: 'Running', tone: 'ok' }
    case 'loading':
    case 'created':
      return { word: 'Starting', tone: 'warn' }
    case 'stopping':
      return { word: 'Stopping', tone: 'warn' }
    case 'exited':
      return { word: 'Stopped', tone: 'neutral' }
    case 'offline':
      return { word: 'Machine offline', tone: 'warn' }
    case 'unknown':
    case '':
      return { word: 'Status unknown', tone: 'warn' }
    default: {
      const w = status.trim().slice(0, 24)
      return { word: w.charAt(0).toUpperCase() + w.slice(1), tone: 'neutral' }
    }
  }
}

/** The cost so far: "up to about $1.23", or null when it is not known. */
export function costText(r: Pick<RentalView, 'costUpTo'>): string | null {
  return r.costUpTo === null || !Number.isFinite(r.costUpTo) ? null : `up to about ${dollars(r.costUpTo)}`
}

/** The tooltip on the cost: why it is an upper bound and what is not in it. */
export const COST_TOOLTIP =
  'The price per hour times the time since it was created. Time spent stopped bills only the disk, so the real cost can be lower. Data traffic is billed extra and is not included.'

/** What a stopped instance still costs. */
export function stoppedText(r: Pick<RentalView, 'storagePerHour'>): string {
  return r.storagePerHour === null
    ? 'Not running. Its disk still bills; vast.ai did not say how much.'
    : `Not running. Its disk still bills: ${rate(r.storagePerHour)} per hour.`
}

/** GPU use: "42%" or "not reported". */
export function utilText(r: Pick<RentalView, 'gpuUtil'>): string {
  return r.gpuUtil === null || !Number.isFinite(r.gpuUtil) ? 'not reported' : `${Math.round(r.gpuUtil)}%`
}

/**
 * The warning on an instance that has been under the idle limit for the whole idle time, up to the time of the list
 * (nothing is known about the time since); null = none. An old list (`stale`) warns about nothing.
 */
export function idleText(r: Pick<RentalView, 'idleSince'>, list: { at: number | null; stale: boolean }): string | null {
  if (r.idleSince === null || list.at === null || list.stale) return null
  return `GPU under ${IDLE_UTIL}% for ${duration(list.at - r.idleSince)}. It may be idle, or downloading or uploading.`
}

export interface Totals {
  /** What the billing instances cost per hour (those that reported it). */
  runningPerHour: number
  /** How many of the billing ones did not report a price. */
  runningUnknown: number
  /** What the disks of the others cost per hour (those that reported it). */
  disksPerHour: number
  /** How many of the others did not report a disk price. */
  disksUnknown: number
  count: number
  billing: number
}

export function totals(list: readonly RentalView[]): Totals {
  const t: Totals = { runningPerHour: 0, runningUnknown: 0, disksPerHour: 0, disksUnknown: 0, count: list.length, billing: 0 }
  for (const r of list) {
    if (r.billing) {
      t.billing++
      if (r.dollarsPerHour === null) t.runningUnknown++
      else t.runningPerHour += r.dollarsPerHour
    } else if (r.storagePerHour === null) t.disksUnknown++
    else t.disksPerHour += r.storagePerHour
  }
  return t
}

/** The header of the page; without a list (null) there is nothing to add up, so no price either. */
export function headerText(t: Totals | null): { running: string; disks: string | null } {
  if (!t) return { running: 'No list of instances yet', disks: null }
  const stopped = t.count - t.billing
  let disks: string | null = null
  if (stopped > 0) {
    const part = t.disksUnknown < stopped ? `${dollars(t.disksPerHour)} per hour` : 'price not reported'
    disks = `Disks of stopped instances: ${part}${t.disksUnknown > 0 && t.disksUnknown < stopped ? ' (some not reported)' : ''}`
  }
  const unknown = t.runningUnknown ? `${t.runningUnknown} ${t.runningUnknown === 1 ? 'price' : 'prices'} not reported` : ''
  const sum = `${dollars(t.runningPerHour)} per hour`
  // (with no price known at all there is no sum: $0.00 would read as free)
  const running = !unknown ? sum : t.runningUnknown === t.billing ? unknown : `${sum} (${unknown})`
  return { running: `Running: ${running}`, disks }
}

/** The credit and how long it lasts at what is billed now. */
export function creditText(credit: number | null, rentals: readonly RentalView[]): string {
  if (credit === null) return 'Credit not known'
  const base = `Credit: ${credit < 0 ? '-' : ''}${dollars(Math.abs(credit))}`
  if (!somethingBilled(rentals)) return base
  const { perHour, unknownPrices, hours } = creditLeft(credit, rentals)
  const unknown = unknownPrices ? ` (${unknownPrices} ${unknownPrices === 1 ? 'price' : 'prices'} not reported)` : ''
  if (hours === null) return unknown ? `${base} · time left not known${unknown}` : base
  // (three decimals for a few cents: two could read as free)
  const at = unknown || ` at ${perHour < 0.1 ? rate(perHour) : dollars(perHour)} per hour`
  return hours === 0 ? `${base} · no time left${at}` : `${base} · ${timeLeft(hours, unknownPrices)} left${at}`
}

export function countText(n: number): string {
  return `${n} ${n === 1 ? 'instance' : 'instances'}`
}

/** Billing instances first, then the dearest (unknown prices last), then the oldest id: the order does not jump around. */
export function sortRentals(list: readonly RentalView[]): RentalView[] {
  const price = (r: RentalView): number => r.dollarsPerHour ?? -1
  return [...list].sort((a, b) => Number(b.billing) - Number(a.billing) || price(b) - price(a) || a.id - b.id)
}

/** The time of the list: "14:05 (2 min ago)", or "not read yet". */
export function listTimeText(at: number | null, now: number, clock: (ms: number) => string): string {
  if (at === null) return 'not read yet'
  const age = now - at
  return age < 60_000 ? `${clock(at)} (just now)` : `${clock(at)} (${duration(age)} ago)`
}

/** The newer of the state on screen and one that arrived: an older one that comes late is dropped. */
export function acceptState(shown: RentalsState | null, incoming: RentalsState): RentalsState {
  return shown === null || incoming.seq > shown.seq ? incoming : shown
}

export type PageKind = 'loading' | 'no-key' | 'auth' | 'unreachable' | 'none' | 'list'

export interface PageMode {
  kind: PageKind
  /** The list is drawn (also with an unreachable problem, where it is the old one). */
  showList: boolean
  /** The list (also an empty one) is the last complete one, not a fresh read. */
  stale: boolean
  /** That list has no instances: the page says so. */
  none: boolean
}

/** What the page shows for a state. Only 'unreachable' keeps an old list; a refused key or none shows no instance. */
export function pageMode(state: RentalsState | null): PageMode {
  const nothing = { showList: false, stale: false, none: false }
  if (!state) return { kind: 'loading', ...nothing }
  if (state.problem === 'no-key' || state.problem === 'auth') return { kind: state.problem, ...nothing }
  const none = state.rentals?.length === 0
  const showList = !!state.rentals && !none
  if (state.problem === 'unreachable') return { kind: 'unreachable', showList, stale: state.rentals !== null, none }
  if (!state.rentals) return { kind: 'loading', ...nothing }
  return { kind: none ? 'none' : 'list', showList, stale: false, none }
}

/** Whether a Destroy is under way for an instance, whichever window or dialog began it. */
export function isDestroying(state: Pick<RentalsState, 'destroying'> | null, id: number): boolean {
  return !!state?.destroying.includes(id)
}

/** Tells one outcome from another, to remember which one was dismissed. */
export const outcomeKey = (o: Pick<DestroyOutcome, 'id' | 'at'>): string => `${o.id}:${o.at}`

/**
 * The outcome of the last Destroy as the page's notice, or null: there is none, it was dismissed, or the dialog that
 * sent it is open and shows it itself (`inDialog`: the instance of that dialog).
 */
export function destroyNotice(
  state: Pick<RentalsState, 'lastDestroy'> | null,
  dismissed: string | null,
  inDialog: number | null
): DestroyOutcome | null {
  const last = state?.lastDestroy ?? null
  return last && outcomeKey(last) !== dismissed && last.id !== inDialog ? last : null
}

/** The text of the Destroy question for an instance. */
export function destroyTexts(r: Pick<RentalView, 'app'>): { lead: string[]; strong: string | null; needsTick: boolean } {
  const lead = [
    'Destroying an instance deletes everything on it. Results that were not downloaded are lost. It cannot be undone.',
    'An app that is using it will see its job fail.'
  ]
  const strong =
    r.app === null
      ? 'This instance was not labelled by a RulZ app. It may be one you rented yourself on vast.ai, or for something else, and may hold work that exists nowhere else.'
      : null
  return { lead, strong, needsTick: r.app === null }
}

export const TICK_LABEL = 'I know what this instance is'

/** A confirm that has run out can no longer be used: the question has to be asked again. */
export function askExpired(ask: Pick<DestroyAsk, 'expiresAt'>, now: number): boolean {
  return now >= ask.expiresAt
}

/** Whether the Destroy button works: a live confirm, the tick where one is needed, and nothing under way. */
export function canDestroy(opts: { ask: DestroyAsk | null; now: number; ticked: boolean; busy: boolean }): boolean {
  const { ask, now, ticked, busy } = opts
  if (!ask || busy || askExpired(ask, now)) return false
  return destroyTexts(ask.rental).needsTick ? ticked : true
}

export type DestroyShown = { outcome: 'destroyed' | 'refused' | 'unclear'; message: string }

/** The outcome as a word and a tone; "Not destroyed" says the instance is still there and still billed. */
export function outcomeInfo(outcome: DestroyShown['outcome']): { word: string; tone: 'ok' | 'warn' | 'danger' } {
  if (outcome === 'destroyed') return { word: 'Destroyed', tone: 'ok' }
  if (outcome === 'refused') return { word: 'Not destroyed', tone: 'danger' }
  return { word: 'Unclear', tone: 'warn' }
}

/** What the window shows when the destroy call itself failed or answered with something unreadable. */
export const DESTROY_LOST: DestroyShown = {
  outcome: 'unclear',
  message: 'The answer did not arrive. The instance may or may not be gone: check vast.ai.'
}

/** The idle-warning switch in Settings: on unless it was turned off. */
export function idleWarningOn(setting: boolean | undefined): boolean {
  return setting !== false
}

export function idleWarningHint(): string {
  return `Checks vast.ai every 5 minutes while the launcher runs and warns when a rented GPU was under ${IDLE_UTIL}% for ${IDLE_MS / 60_000} minutes. It never destroys anything.`
}

export function moneyWarningHint(): string {
  return `A notification when the credit lasts less than ${LOW_CREDIT_HOURS} hours, and when a rental is still billed after its job ended. Only reads your account; nothing is stopped or destroyed.`
}
