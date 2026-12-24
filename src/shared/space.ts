// Whether the drives that an install or update writes to have room for it. Pure: the free space is read by main (reach.ts).
// The answer is only ever a message. Nothing is refused because of it.
import { driveOf, formatSize, FREE_DANGER, FREE_WARN, GB } from './maintenance'
import type { CatalogApp } from './types'

export interface SpaceNeed {
  appId: string
  name: string
  kind: CatalogApp['install']['kind']
  update: boolean
  /** The folder the app goes into, or is in. */
  dir: string
  downloadSize: number | null
}

export interface SpaceWarning {
  /** "D:", or "" for a place without a drive letter (a network share). */
  drive: string
  level: 'warn' | 'danger' | 'unknown'
  text: string
  appIds: string[]
}

/** What a download of unknown size is taken to be. */
const UNKNOWN_SIZE = 0.3 * GB
/** Kept free on top of what a release needs, once per drive. */
const MARGIN = 0.5 * GB

interface Hit {
  need: SpaceNeed
  level: SpaceWarning['level']
  /** Only the downloads need this drive, not the app's own folder. */
  downloadsOnly: boolean
}

const RANK: Record<SpaceWarning['level'], number> = { danger: 0, warn: 1, unknown: 2 }

/** What one app's install or update would find on each drive it writes to; a drive with room is left out. */
function hitsOf(need: SpaceNeed, downloads: string, free: ReadonlyMap<string, number | null>): [string, Hit][] {
  const own = driveOf(need.dir) ?? ''
  const size = need.downloadSize !== null && need.downloadSize > 0 ? need.downloadSize : UNKNOWN_SIZE
  // The bytes a release needs on each drive: the two add up when it is one drive.
  const bytes = new Map<string, number>([[own, 3 * size]])
  bytes.set(downloads, (bytes.get(downloads) ?? 0) + size)
  const out: [string, Hit][] = []
  for (const [drive, needed] of bytes) {
    const downloadsOnly = drive !== own
    const left = free.get(drive) ?? null
    let level: SpaceWarning['level'] | null = null
    if (left === null) {
      // Not knowing is worth a line when someone chooses a folder, not at every update.
      if (!need.update) level = 'unknown'
    } else if (need.kind !== 'source') {
      if (left < size || left < MARGIN) level = 'danger'
      else if (left < needed + MARGIN) level = 'warn'
    } else if (downloadsOnly) {
      // Setup unpacks its packages where the downloads go.
      if (left < FREE_DANGER) level = 'warn'
    } else if (left < FREE_DANGER) level = 'danger'
    // Not at every update: an installed app has most of what it needs already.
    else if (left < FREE_WARN && !need.update) level = 'warn'
    if (level) out.push([drive, { need, level, downloadsOnly }])
  }
  return out
}

/** Rounded down, so that a drive never reads as having more than it has. */
function freeText(bytes: number): string {
  let unit = 1
  while (bytes / unit >= 1024) unit *= 1024
  const step = unit >= 1024 ** 2 ? unit / 10 : unit
  return formatSize(Math.floor(bytes / step) * step)
}

function textOf(drive: string, level: SpaceWarning['level'], hits: Hit[], left: number | null): string {
  if (level === 'unknown' || left === null) return drive ? `Free space on ${drive} is not known.` : 'Free space not known.'
  const names = new Map(hits.map((h) => [h.need.appId, h.need.name]))
  const subject = names.size === 1 ? hits[0].need.name : `${names.size} apps`
  const verb = hits.every((h) => h.need.update) ? 'Updating' : 'Installing'
  const outcome = level === 'danger' ? 'will probably run out of space.' : 'may run out of space.'
  const start = `${drive} has ${freeText(left)} free.`
  return hits.every((h) => h.downloadsOnly)
    ? `${start} Downloads go there first, so ${verb.toLowerCase()} ${subject} ${outcome}`
    : `${start} ${verb} ${subject} ${outcome}`
}

/**
 * The warnings for these installs or updates, one per drive at most, the worst first. Several needs are not added up:
 * they run one after the other, an update replaces files, and each download is deleted after use, so a drive is short
 * when the largest single one does not fit. `free` is keyed by drive ("D:"); a drive without an entry is not known.
 */
export function spaceWarnings(needs: readonly SpaceNeed[], downloadsDir: string, free: ReadonlyMap<string, number | null>): SpaceWarning[] {
  const downloads = driveOf(downloadsDir) ?? ''
  const drives = new Map<string, Hit[]>()
  for (const need of needs) {
    for (const [drive, hit] of hitsOf(need, downloads, free)) drives.set(drive, [...(drives.get(drive) ?? []), hit])
  }
  return [...drives]
    .map(([drive, hits]): SpaceWarning => {
      const level = hits.reduce<SpaceWarning['level']>((worst, h) => (RANK[h.level] < RANK[worst] ? h.level : worst), 'unknown')
      // Only what the level is true of is named or counted.
      return { drive, level, text: textOf(drive, level, hits.filter((h) => h.level === level), free.get(drive) ?? null), appIds: [...new Set(hits.map((h) => h.need.appId))] }
    })
    .sort((a, b) => RANK[a.level] - RANK[b.level] || a.drive.localeCompare(b.drive))
}
