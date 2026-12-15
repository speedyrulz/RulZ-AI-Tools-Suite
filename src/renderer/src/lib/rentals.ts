// Pure logic of the Rentals page: sorting, totals, durations and texts. No window, no clock of its own (`now` is always
// passed in), nothing here talks to the main process, so tests/rentalsUi.test.ts can run it all.
import { findApp } from '@shared/catalog'
import { IDLE_MS, IDLE_UTIL, type DestroyAsk, type RentalApp, type RentalsState, type RentalView } from '@shared/rentals'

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

/** "5 min", "2 h 10 min", "3 d 4 h". Never negative. */
export function duration(ms: number): string {
  const total = Math.max(0, Math.floor(ms / 60_000))
  if (total < 1) return 'less than a minute'
  if (total < 60) return `${total} min`
  const hours = Math.floor(total / 60)
  if (hours < 24) {
    const m = total % 60
    return m ? `${hours} h ${m} min` : `${hours} h`
  }
  const days = Math.floor(hours / 24)
  const h = hours % 24
  return h ? `${days} d ${h} h` : `${days} d`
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

/** The warning on an instance that has been under the idle limit for the whole idle time. */
export function idleText(idleSince: number, now: number): string {
  return `GPU under ${IDLE_UTIL}% for ${duration(now - idleSince)}. It may be idle, or downloading or uploading.`
}

export interface Totals {
  /** What the billing instances cost per hour. */
  runningPerHour: number
  /** What the disks of the others cost per hour (those that reported it). */
  disksPerHour: number
  /** How many of the others did not report a disk price. */
  disksUnknown: number
  count: number
  billing: number
}

export function totals(list: readonly RentalView[]): Totals {
  const t: Totals = { runningPerHour: 0, disksPerHour: 0, disksUnknown: 0, count: list.length, billing: 0 }
  for (const r of list) {
    if (r.billing) {
      t.runningPerHour += r.dollarsPerHour
      t.billing++
    } else if (r.storagePerHour === null) t.disksUnknown++
    else t.disksPerHour += r.storagePerHour
  }
  return t
}

export function headerText(t: Totals): { running: string; disks: string | null } {
  const stopped = t.count - t.billing
  let disks: string | null = null
  if (stopped > 0) {
    const part = t.disksUnknown < stopped ? `${dollars(t.disksPerHour)} per hour` : 'price not reported'
    disks = `Disks of stopped instances: ${part}${t.disksUnknown > 0 && t.disksUnknown < stopped ? ' (some not reported)' : ''}`
  }
  return { running: `Running: ${dollars(t.runningPerHour)} per hour`, disks }
}

export function countText(n: number): string {
  return `${n} ${n === 1 ? 'instance' : 'instances'}`
}

/** Billing instances first, then the dearest, then the oldest id: the order does not jump around on a refresh. */
export function sortRentals(list: readonly RentalView[]): RentalView[] {
  return [...list].sort(
    (a, b) => Number(b.billing) - Number(a.billing) || b.dollarsPerHour - a.dollarsPerHour || a.id - b.id
  )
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
  /** The list shown is the last complete one, not a fresh read. */
  stale: boolean
}

/** What the page shows for a state. Only 'unreachable' keeps an old list; a refused key or none shows no instance. */
export function pageMode(state: RentalsState | null): PageMode {
  if (!state) return { kind: 'loading', showList: false, stale: false }
  if (state.problem === 'no-key') return { kind: 'no-key', showList: false, stale: false }
  if (state.problem === 'auth') return { kind: 'auth', showList: false, stale: false }
  if (state.problem === 'unreachable') {
    const has = !!state.rentals && state.rentals.length > 0
    return { kind: 'unreachable', showList: has, stale: has }
  }
  if (!state.rentals) return { kind: 'loading', showList: false, stale: false }
  if (state.rentals.length === 0) return { kind: 'none', showList: false, stale: false }
  return { kind: 'list', showList: true, stale: false }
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
