// What a rental costs and when its limits end it: pure arithmetic, no clock and no network. Everything here is an
// estimate from the prices vast.ai lists; its invoice counts. When something is not known, the higher cost is taken.
import type { RentalEstimate, RentalLimits, RentalOffer } from '@shared/rental'
import { diskGbFor, INSTALL_GB } from './manifest'

export const HOUR = 3_600_000
export const MINUTE = 60_000
const GB = 1e9

/**
 * Only float noise: any real rise above the price the user said yes to refuses the rent. The same value as LLM Suite's
 * PRICE_RISE_REFUSE.
 */
export const PRICE_RISE_REFUSE = 1.000001
/** A contract that costs more than this over the agreed price is reported after the rent. */
export const PRICE_RISE_REPORT = 1.02

/** Measured (gate E1): about a minute to boot, about three to install, the install beside the downloads. */
const BOOT_MINUTES = 1
const INSTALL_MINUTES = 3
/** Of the speed an offer lists, this much arrives; and more than this many bytes per second never did. */
const SPEED_SHARE = 0.6
const MAX_BYTES_PER_SECOND = 350e6
/** Room on the disk for LoRAs that are sent later. */
export const LORA_ROOM_BYTES = 10e9
/** Bytes the install downloads (PyTorch and the packages). */
export const INSTALL_BYTES = INSTALL_GB * GB

export interface RentalPrices {
  /** While it runs, its disk included. */
  dollarsPerHour: number
  /** While it is stopped; null = vast.ai does not say. */
  storageDollarsPerHour: number | null
  /** A GB the rental receives / sends; null = vast.ai does not say. */
  downloadPerGb: number | null
  uploadPerGb: number | null
}

/** What it is billed as: by the hour, only for its disk, or not at all (it no longer exists). */
export type Billing = 'running' | 'stopped' | 'none'

export function hourlyRate(p: Pick<RentalPrices, 'dollarsPerHour' | 'storageDollarsPerHour'>, billing: Billing): number {
  if (billing === 'running') return Math.max(0, p.dollarsPerHour)
  return billing === 'stopped' ? Math.max(0, p.storageDollarsPerHour ?? 0) : 0
}

export const timeDollars = (rate: number, ms: number): number => (Math.max(0, rate) * Math.max(0, ms)) / HOUR

export const feeDollars = (bytes: number, perGb: number | null): number => (Math.max(0, bytes) / GB) * Math.max(0, perGb ?? 0)

/** Longer than this between two answers of vast.ai, and a stop can have happened anywhere in between. */
const GAP_MS = 3 * MINUTE

/**
 * What the time between two definite answers of vast.ai cost. In between, Studio may have been closed or vast.ai not
 * reachable. Running at the first and stopped at the second: after a long gap it ran until the time it stops itself at
 * the latest (`stopsAt`), and only its disk was billed after that.
 */
export function betweenAnswers(p: RentalPrices, before: Billing, after: Billing, fromMs: number, toMs: number, stopsAt: number | null): number {
  const span = Math.max(0, toMs - fromMs)
  const run = hourlyRate(p, 'running')
  if (before === 'running' && after !== 'running' && span > GAP_MS && stopsAt !== null) {
    const ran = Math.min(span, Math.max(0, stopsAt - fromMs))
    return timeDollars(run, ran) + timeDollars(hourlyRate(p, 'stopped'), span - ran)
  }
  // Stopped before and running now: it was started somewhere in between, so the higher price is taken.
  return timeDollars(before === 'running' || after === 'running' ? run : hourlyRate(p, before), span)
}

export interface StopInput {
  now: number
  limits: RentalLimits
  /** When these limits were set: their hours count from here. */
  since: number
  /** Dollars spent since then. */
  spentSince: number
  dollarsPerHour: number
  /** What is still to be downloaded costs this much. */
  feesToCome: number
}

/** Epoch ms at which the limits end it: the hours, or the moment the dollars are used up, whichever is first. */
export function stopTime(i: StopInput): number {
  const byHours = i.since + i.limits.hours * HOUR
  const left = i.limits.dollars - Math.max(0, i.spentSince) - Math.max(0, i.feesToCome)
  if (left <= 0) return Math.min(byHours, i.now)
  return i.dollarsPerHour > 0 ? Math.min(byHours, i.now + (left / i.dollarsPerHour) * HOUR) : byHours
}

/** Minutes until the models are there and ComfyUI can start; `inetDownMbps` is what the offer lists (megabits). */
export function setupMinutes(downloadBytes: number, inetDownMbps: number): number {
  const speed = Math.min((Math.max(0, inetDownMbps) * 1e6) / 8 * SPEED_SHARE, MAX_BYTES_PER_SECOND)
  const down = downloadBytes <= 0 ? 0 : speed > 0 ? downloadBytes / speed / 60 : Number.POSITIVE_INFINITY
  return BOOT_MINUTES + Math.max(INSTALL_MINUTES, down)
}

/** Disk to rent for these files, GB, with room for LoRAs. */
export const rentalDiskGb = (files: readonly { size: number }[]): number => diskGbFor(files, LORA_ROOM_BYTES)

export function estimateRental(offer: RentalOffer, files: readonly { size: number }[], limits: RentalLimits): RentalEstimate {
  const downloadBytes = files.reduce((n, f) => n + f.size, 0)
  const fees = feeDollars(downloadBytes + INSTALL_BYTES, offer.downloadPerGb)
  const setup = setupMinutes(downloadBytes, offer.inetDownMbps)
  const stop = stopTime({ now: 0, since: 0, spentSince: 0, limits, dollarsPerHour: offer.dollarsPerHour, feesToCome: fees })
  return {
    diskGb: rentalDiskGb(files),
    downloadBytes,
    downloadDollars: offer.downloadPerGb === null ? null : fees,
    setupMinutes: setup,
    firstHourDollars: offer.dollarsPerHour * (1 + setup / 60) + fees,
    stopsAfterHours: Math.max(0, stop / HOUR)
  }
}
