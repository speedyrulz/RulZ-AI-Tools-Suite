import { clsx, type ClassValue } from 'clsx'
import { twMerge } from 'tailwind-merge'

/** The percent of a job that is still running: rounded down and at most 99, so 100 is only shown when it is done. */
export function runningPercent(fraction: number): number {
  // The small addition keeps 0.29 * 100 = 28.999999999999996 at 29.
  return Math.min(99, Math.max(0, Math.floor(fraction * 100 + 1e-9)))
}

export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs))
}

/** MiB to a short "x.y GiB" / "n MiB" text. */
export function formatMiB(mib: number): string {
  return mib >= 1024 ? `${(mib / 1024).toFixed(1)} GiB` : `${Math.round(mib)} MiB`
}

export function formatGiB(gib: number | null): string {
  return gib === null ? 'unknown' : `${gib.toFixed(1)} GiB`
}
