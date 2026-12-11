import { clsx, type ClassValue } from 'clsx'
import { twMerge } from 'tailwind-merge'

export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs))
}

export function clamp(n: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, n))
}

export function formatGiB(gib: number | undefined): string {
  if (gib === undefined) return '-'
  return `${gib.toFixed(1)} GiB`
}

export function formatMiB(mib: number | undefined): string {
  if (mib === undefined) return '-'
  return mib >= 1024 ? `${(mib / 1024).toFixed(1)} GiB` : `${Math.round(mib)} MiB`
}

export function formatDateTime(ms: number | undefined): string {
  if (!ms) return '-'
  return new Date(ms).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'medium' })
}

export function formatSeconds(s: number | undefined): string {
  if (s === undefined || !Number.isFinite(s)) return '-'
  if (s < 60) return `${s.toFixed(1)} s`
  const m = Math.floor(s / 60)
  return `${m} min ${Math.round(s - m * 60)} s`
}

/** 'krea2/x.safetensors' -> { dir: 'krea2/', name: 'x.safetensors' } (either slash). */
export function splitFile(file: string): { dir: string; name: string } {
  const i = Math.max(file.lastIndexOf('/'), file.lastIndexOf('\\'))
  return i < 0 ? { dir: '', name: file } : { dir: file.slice(0, i + 1), name: file.slice(i + 1) }
}

/** Seconds between two ms stamps, or undefined when one is missing. */
export function secondsBetween(a: number | undefined, b: number | undefined): number | undefined {
  return a === undefined || b === undefined ? undefined : Math.max(0, (b - a) / 1000)
}
