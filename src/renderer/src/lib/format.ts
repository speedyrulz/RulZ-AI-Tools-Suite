import { clsx, type ClassValue } from 'clsx'
import { twMerge } from 'tailwind-merge'
import { formatSize } from '@shared/maintenance'

export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs))
}

export function formatBytes(bytes: number | null | undefined, digits = 1): string {
  return formatSize(bytes, digits)
}

export function formatDate(iso: string | null | undefined): string {
  if (!iso) return '—'
  const d = new Date(iso)
  const days = Math.floor((Date.now() - d.getTime()) / 86_400_000)
  if (days <= 0) return 'today'
  if (days === 1) return 'yesterday'
  if (days < 30) return `${days} days ago`
  return d.toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' })
}

/** "v1.1.0" for release tags, the short SHA for commits. */
export function formatVersion(version: string | null | undefined): string {
  if (!version) return 'unknown version'
  return /^[0-9a-f]{40}$/i.test(version) ? version.slice(0, 7) : version
}
