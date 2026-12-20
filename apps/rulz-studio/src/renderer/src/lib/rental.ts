import {
  RENTAL_MIN_CUDA,
  RENTAL_MIN_RAM_MB,
  RENTAL_MIN_VRAM_MIB,
  type RentalChoice,
  type RentalChoiceInfo,
  type RentalOffer,
  type RentalView
} from '@shared/rental'

// Pure parts of the Rental page: words, money and the sums. No store and no DOM, so tests can reach them.

/** Server ids of a rental start with this (the same text as src/main/rental/contract.ts; main's folder is not imported here). */
export const RENTAL_SERVER_PREFIX = 'rental:'
export const isRentalId = (id: unknown): id is string => typeof id === 'string' && id.startsWith(RENTAL_SERVER_PREFIX)

/** What every offer must have: the page says it, it cannot change it. */
export const ALWAYS_REQUIRED = `Every offer has ${Math.ceil(RENTAL_MIN_VRAM_MIB / 1024)} GB of video memory or more, ${RENTAL_MIN_RAM_MB / 1000} GB of memory and CUDA ${RENTAL_MIN_CUDA} or newer.`

export const LIMITS_HINT = "It stops itself after this time or about this cost, whichever comes first. The cost is an estimate: vast.ai's invoice counts."

export const VAST_INSTANCES_URL = 'https://cloud.vast.ai/instances/'

// ---------------------------------------------------------------------------------------------
// Words and numbers
// ---------------------------------------------------------------------------------------------
/** Electron wraps a main-process error as "Error invoking remote method '...': Error: <sentence>": keep the sentence. */
export function cleanError(e: unknown): string {
  const raw = e instanceof Error ? e.message : typeof e === 'string' ? e : 'Something went wrong'
  return raw.replace(/^Error invoking remote method '[^']*':\s*(?:Error:\s*)?/, '').trim() || 'Something went wrong'
}

/** The question main asks before it stops or destroys with jobs open or results missing ("... it anyway ..."). */
export function isForceQuestion(message: string): boolean {
  return /\banyway\b/i.test(message)
}

/** $1.43 */
export function dollars(n: number): string {
  return `$${(Number.isFinite(n) ? Math.max(0, n) : 0).toFixed(2)}`
}

/**
 * A price per hour that is never shown lower than it is (a price the user did not see is never sent): two decimals, more
 * only when the price has them, rounded up at the fourth.
 */
export function perHour(n: number): string {
  if (!Number.isFinite(n)) return '$0.00'
  const up = Math.ceil(Math.max(0, n) * 10_000 - 1e-6) / 10_000
  const text = up.toFixed(4).replace(/0{1,2}$/, '')
  return `$${text}`
}

/** 12.3 GB: vast.ai counts a GB as 1000 MB. */
export function gbText(bytes: number): string {
  const gb = Math.max(0, bytes) / 1e9
  return `${gb >= 100 ? Math.round(gb) : Number(gb.toFixed(1))} GB`
}

/** 3 h 12 min, 12 min 05 s, 45 s */
export function duration(ms: number): string {
  const total = Math.max(0, Math.floor(ms / 1000))
  const h = Math.floor(total / 3600)
  const m = Math.floor((total % 3600) / 60)
  const s = total % 60
  if (h > 0) return `${h} h ${m} min`
  if (m > 0) return `${m} min ${String(s).padStart(2, '0')} s`
  return `${s} s`
}

/** "about 7 minutes" */
export function minutesText(minutes: number): string {
  if (!Number.isFinite(minutes)) return 'a long time'
  const m = Math.max(1, Math.round(minutes))
  if (m >= 90) return `about ${Number((m / 60).toFixed(1))} hours`
  return `about ${m} ${m === 1 ? 'minute' : 'minutes'}`
}

export function hoursText(hours: number): string {
  if (!Number.isFinite(hours)) return 'a long time'
  if (hours < 1) return minutesText(hours * 60)
  return `about ${Number(hours.toFixed(1))} ${hours === 1 ? 'hour' : 'hours'}`
}

/** The local clock time of an epoch ms, for "stops at 14:32". */
export function clockTime(ms: number): string {
  return new Date(ms).toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' })
}

export const percentText = (fraction: number): string => `${(Math.max(0, Math.min(1, fraction)) * 100).toFixed(1)}%`

// ---------------------------------------------------------------------------------------------
// The models to rent
// ---------------------------------------------------------------------------------------------
export const choiceKey = (c: RentalChoice): string => `${c.recipeId}|${c.variantId}`

export interface PickTotals {
  /** Bytes to download, a file that two choices share counted once. */
  bytes: number
  files: number
  /** At least one picked file is gated: it needs the Hugging Face token. */
  gated: boolean
}

export function pickTotals(infos: RentalChoiceInfo[], picked: RentalChoice[]): PickTotals {
  const want = new Set(picked.map(choiceKey))
  const seen = new Map<string, number>()
  let gated = false
  for (const info of infos) {
    if (!want.has(choiceKey(info))) continue
    for (const f of info.files) {
      seen.set(f.key, Math.max(seen.get(f.key) ?? 0, f.bytes))
      if (f.gated) gated = true
    }
  }
  let bytes = 0
  for (const b of seen.values()) bytes += b
  return { bytes, files: seen.size, gated }
}

/** Why a choice cannot be ticked right now, or null. */
export function choiceBlock(info: RentalChoiceInfo, hfTokenSet: boolean): string | null {
  if (info.unavailable) return info.unavailable
  if (info.files.some((f) => f.gated) && !hfTokenSet) return 'It needs a Hugging Face token, because one of its files is gated. Add the token above.'
  return null
}

/** "name: why" for every picked choice that has a block; the search is refused until there is none. */
export function pickProblem(infos: RentalChoiceInfo[], picked: RentalChoice[], hfTokenSet: boolean): string | null {
  if (picked.length === 0) return 'Choose at least one model.'
  const byKey = new Map(infos.map((i) => [choiceKey(i), i]))
  for (const c of picked) {
    const info = byKey.get(choiceKey(c))
    if (!info) return 'One of the chosen models is not known any more. Choose again.'
    const block = choiceBlock(info, hfTokenSet)
    if (block) return `${info.label}: ${block}`
  }
  return null
}

export function choiceLabels(infos: RentalChoiceInfo[], picked: RentalChoice[]): string[] {
  const byKey = new Map(infos.map((i) => [choiceKey(i), i.label]))
  return picked.map((c) => byKey.get(choiceKey(c)) ?? c.recipeId)
}

// ---------------------------------------------------------------------------------------------
// Offers
// ---------------------------------------------------------------------------------------------
/** Favorites first, the order main gave kept inside each group. */
export function orderOffers(offers: RentalOffer[]): RentalOffer[] {
  return [...offers.filter((o) => o.favorite), ...offers.filter((o) => !o.favorite)]
}

export function feeText(perGb: number | null): string {
  if (perGb === null || perGb <= 0) return '-'
  // Rounded up, so a fee is never shown as none.
  return `$${Math.ceil(perGb * 10_000 - 1e-6) / 10_000}/GB`
}

// ---------------------------------------------------------------------------------------------
// The rental's state in words
// ---------------------------------------------------------------------------------------------
export type Tone = 'ok' | 'warn' | 'danger' | 'idle'

/** The phase for a badge: a word, a tone for the icon, and whether something is going on. */
export function phaseView(r: RentalView): { label: string; tone: Tone; busy: boolean } {
  if (r.gone) return { label: 'Gone from vast.ai', tone: 'idle', busy: false }
  switch (r.phase) {
    case 'renting':
      return { label: 'Renting', tone: 'warn', busy: true }
    case 'settling':
      return { label: 'Looking for it', tone: 'warn', busy: true }
    case 'unresolved':
      return { label: 'Not found yet', tone: 'danger', busy: false }
    case 'starting':
      return { label: 'Starting', tone: 'warn', busy: true }
    case 'installing':
      return { label: 'Setting up', tone: 'warn', busy: true }
    case 'downloading':
      return { label: 'Downloading models', tone: 'warn', busy: true }
    case 'ready':
      return r.connected ? { label: 'Ready', tone: 'ok', busy: false } : { label: 'Connection lost', tone: 'warn', busy: true }
    case 'ending':
      return { label: r.endAction === 'destroy' ? 'Being destroyed' : 'Stopping', tone: 'warn', busy: true }
    case 'stopped':
      return { label: 'Stopped, disk only', tone: 'warn', busy: false }
  }
}

/** The short state in the window header. */
export function headerState(r: RentalView): { label: string; tone: Tone; busy: boolean } {
  if (r.ask && (r.phase === 'ready' || r.phase === 'starting' || r.phase === 'installing' || r.phase === 'downloading')) {
    return { label: 'needs an answer', tone: 'warn', busy: false }
  }
  // such as a limit that could not stop it: that must be seen on every page
  if (r.error) return { label: 'needs a look', tone: 'danger', busy: false }
  const p = phaseView(r)
  switch (r.phase) {
    case 'renting':
    case 'settling':
    case 'starting':
    case 'installing':
    case 'downloading':
      return { label: 'setting up', tone: p.tone, busy: true }
    case 'ready':
      return { label: r.connected ? 'ready' : 'connection lost', tone: p.tone, busy: !r.connected }
    case 'ending':
      return { label: r.endAction === 'destroy' ? 'being destroyed' : 'stopping', tone: p.tone, busy: true }
    case 'stopped':
      return { label: 'stopped, disk only', tone: 'warn', busy: false }
    case 'unresolved':
      return { label: 'needs a look', tone: 'danger', busy: false }
  }
}

/** Stopped, and vast.ai did not say what its disk costs: never shown as $0.00. */
export const diskPriceUnknown = (r: RentalView): boolean => r.phase === 'stopped' && !r.gone && r.storageDollarsPerHour === null

/** "Rental $0.27/h, $1.43 so far" */
export function headerText(r: RentalView): string {
  return `Rental ${diskPriceUnknown(r) ? 'price unknown' : `${perHour(r.dollarsPerHour)}/h`}, ${dollars(r.spentDollars)} so far`
}

/** Shown in the header and on the page only while there is a rental that vast.ai still has. */
export function hasLiveRental(r: RentalView | null | undefined): r is RentalView {
  return !!r && !r.gone
}

/** The step's fraction 0..1, or null when it has no bytes. */
export function stepFraction(step: RentalView['step']): number | null {
  if (!step || step.bytesDone === null || step.bytesTotal === null || step.bytesTotal <= 0) return null
  return Math.min(1, Math.max(0, step.bytesDone / step.bytesTotal))
}

/** Phases in which the rental runs or is on its way up (the same as the manager's `live`). */
export const LIVE_PHASES: RentalView['phase'][] = ['starting', 'installing', 'downloading', 'ready']

/**
 * Whether a rental card that was chosen can still be used or come back: the same rule as the main process's
 * `unavailable()`. A rental that is gone, stopped or being ended cannot; one that is only starting, being set up or
 * reconnecting can, and a job waits for it.
 */
export function rentalAlive(rental: RentalView | null | undefined, serverId: string): boolean {
  if (!rental || rental.gone) return false
  if (serverId !== RENTAL_SERVER_PREFIX + rental.label) return false
  return rental.phase !== 'stopped' && rental.phase !== 'ending'
}

/** What a waiting job on the rental is called in the queue. */
export function rentalName(rental: RentalView | null | undefined, serverId: string): string {
  return rental && serverId === RENTAL_SERVER_PREFIX + rental.label ? `Rental ${rental.gpuName}`.trim() : 'Rental'
}
