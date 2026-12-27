// The files this app keeps in Google Drive (docs/drive-to-rentals-contract.md, sections 5, 9 and 14): the shapes of
// GET /drive/library and of its jobs, and the few words the page makes of them. No answer holds an id of Google.

export const LIBRARY = '/api/v1/drive/library'
export const DRIVE_LORAS = '/api/v1/drive/loras'
export const DRIVE_JOBS = '/api/v1/drive/jobs'

export interface DriveUsedBy { kind: string; name: string; text: string }

export interface DriveItem {
  uid: string
  name: string
  kind: 'lora' | 'dataset' | 'cache'
  size: number
  at: number | null
  /** The job it came from, '' when none. */
  from: string
  state: 'uploading' | 'ready'
  /** Why Google no longer has it so (the last check's answer). */
  problem: string | null
  used_by: DriveUsedBy[]
  removable: boolean
  reason: string | null
  dataset: string | null
  /** What the setting resume_from takes; null for everything that cannot be continued from. */
  value: string | null
  pair: boolean
}

export interface LentCopy { name: string; since: number | null; until: number; here: boolean }

export interface DriveJob {
  id: string
  kind: 'upload' | 'download'
  state: 'running' | 'done' | 'failed' | 'cancelled'
  progress: number
  text: string
  name: string
  uid: string | null
  result?: { uid?: string; name?: string; path?: string; already?: boolean }
  error?: string
}

export interface LibraryAnswer {
  state: 'off' | 'waiting' | 'ready' | 'again'
  connected: boolean
  local: boolean
  line: string
  problem: string | null
  items: DriveItem[]
  checked_at: number | null
  /** null: Google could not say (lent_error). */
  lent: LentCopy[] | null
  lent_error: string | null
  jobs: DriveJob[]
  message?: string
  added?: number
}

/** The answer as the library's; null for anything that is not one (a server without the route). */
export function libraryOf(data: unknown): LibraryAnswer | null {
  const d = data as LibraryAnswer | null
  return d && typeof d === 'object' && Array.isArray(d.items) ? d : null
}

/** The server's one predicate (drivelib.parse_lora), mirrored: "drive-lora:<uid>/<file name>". */
const VALUE = /^drive-lora:([0-9a-f]{16})\/([^/\\\x00-\x1f\x7f]+)$/

export function parseDriveLora(value: unknown): { uid: string; name: string } | null {
  const found = typeof value === 'string' ? VALUE.exec(value.trim()) : null
  return found && found[2] !== '.' && found[2] !== '..' ? { uid: found[1], name: found[2] } : null
}

/** A LoRA of Google Drive as the page names it, else null. */
export function driveLoraText(value: unknown): string | null {
  const found = parseDriveLora(value)
  return found ? `${found.name} in Google Drive` : null
}

export const KIND_WORDS: Record<DriveItem['kind'], string> = { lora: 'LoRA', dataset: 'Dataset zip', cache: 'Saved cache' }

/** What deleting a file of this kind loses. */
export const REMOVE_LOSES: Record<DriveItem['kind'], string> = {
  lora: 'If this PC has no copy of the LoRA, it is gone.',
  dataset: 'If you have no other copy of these pictures, they are gone.',
  cache: 'The next rental works the cache out again.'
}

/** A text of the server as a sentence of its own ("it is in the trash" starts small there). */
export const capital = (text: string): string => text.charAt(0).toUpperCase() + text.slice(1)

/** The list cannot be used and its reason says that a rebuild mends it (a list of a newer app is not rebuilt). */
export const offerRebuild = (problem: string | null | undefined): boolean => !!problem && /rebuild/i.test(problem)
