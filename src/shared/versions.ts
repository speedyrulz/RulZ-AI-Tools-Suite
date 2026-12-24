import type { AppView, InstalledInfo, VersionOffer } from './types'

// "Other versions" and "Hold": which releases an app's page offers to install, how a release's source tag is named,
// and the rule that keeps a held app out of the update lists. Pure, for tests.

/** At most this many releases are listed on the page, newest first. */
export const VERSIONS_LISTED = 10

/** A dotted version, "v4.110.0" or "1.2": a commit ("9abc123…") is not one even when it starts with a digit. */
export function isVersion(text: string): boolean {
  const v = text.trim()
  return /^v?\d+(\.\d+)+$/.test(v) && !/^[0-9a-f]{7,40}$/i.test(v)
}

/**
 * The tag prefix of an app's source tags: its release prefix with the final "v" turned into "src-v"
 * ("rulz-trainer-v" -> "rulz-trainer-src-v"). null for a prefix that doesn't end in "v". The workflow
 * .github/workflows/app-branches.yml makes these tags and has the same rule; a test keeps the two in step.
 *
 * A source install follows the app's branch (app/<id>), where the release tags (on main's merge commits) are not, so
 * each release gets a tag on the commit of that branch that holds the same files. These are the tags a rollback checks out.
 */
export function sourceTagPrefix(tagPrefix: string): string | null {
  return tagPrefix.length > 1 && tagPrefix.endsWith('v') ? `${tagPrefix.slice(0, -1)}src-v` : null
}

/** The source tag of a release ("rulz-trainer-v4.110.0" -> "rulz-trainer-src-v4.110.0"); null when `releaseTag` isn't a release of the prefix. */
export function sourceTagFor(tagPrefix: string, releaseTag: string): string | null {
  const prefix = sourceTagPrefix(tagPrefix)
  if (!prefix || !releaseTag.startsWith(tagPrefix)) return null
  const version = releaseTag.slice(tagPrefix.length)
  return /^\d/.test(version) ? `${prefix}${version}` : null
}

/** What is known about the installed version, for marking it in the list. */
export interface InstalledRelease {
  /** The release that is installed exactly ("v4.110.0"); null when it isn't a release as such. */
  version: string | null
  /** The release it was built from, plus commits ("v4.110.0 + 3 commits" -> "v4.110.0"). */
  base: string | null
  /** The commit a source install is at. */
  sha: string | null
}

/**
 * Release apps keep the release tag as their version. Source installs keep the commit, and the label says which
 * release it is: "v4.110.0" exactly at the release, "v4.110.0 + 3 commits" after it, "app/x @ abc1234" when there
 * is no release.
 */
export function installedRelease(source: boolean, info: Pick<InstalledInfo, 'version' | 'versionLabel'> | null): InstalledRelease {
  if (!info?.version) return { version: null, base: null, sha: null }
  if (!source) {
    const version = isVersion(info.version) ? info.version : null
    return { version, base: version, sha: null }
  }
  const sha = /^[0-9a-f]{7,40}$/i.test(info.version) ? info.version : null
  const label = info.versionLabel?.trim() ?? ''
  return {
    version: isVersion(label) ? label : null,
    base: /^v?\d+(\.\d+)+/.exec(label)?.[0] ?? null,
    sha
  }
}

/**
 * Whether a release tag can be a row of the list at all: it starts with the app's prefix and what follows is a dotted
 * version. chooseVersions and the release lookup (github.ts appReleases) both use this, so they count the same releases.
 */
export function listedTag(prefix: string, tag: string): boolean {
  return tag.startsWith(prefix) && isVersion(`v${tag.slice(prefix.length)}`)
}

export interface ReleaseInfo {
  tag: string
  date: string | null
  /** The stored notes (trimNotes). */
  notes?: string
}

/**
 * The rows of "Other versions": the app's releases newest first, at most `limit`. A source app lists only the
 * releases that have a source tag (`sourceTags`: tag name -> commit), since the others can't be installed. The
 * installed one is marked. `newest` is the newest release of the app, before that filter.
 */
export function chooseVersions(o: {
  releases: readonly ReleaseInfo[]
  /** The app's tag prefix ("rulz-trainer-v"). */
  prefix: string
  installed: InstalledRelease
  /** Source apps: the source tags that exist, with the commit each names. null for the other apps. */
  sourceTags: ReadonlyMap<string, string> | null
  compare: (a: string, b: string) => number
  /** First line of a release's notes, plain text (firstNoteLine). */
  line: (notes: string | undefined) => string
  limit?: number
}): VersionOffer[] {
  const version = (tag: string): string => `v${tag.slice(o.prefix.length)}`
  const seen = new Set<string>()
  const sorted = o.releases
    .filter((r) => {
      if (seen.has(r.tag) || !listedTag(o.prefix, r.tag)) return false
      seen.add(r.tag)
      return true
    })
    .sort((a, b) => o.compare(version(b.tag), version(a.tag)))
  const newest = sorted[0]?.tag ?? null
  const offered = o.sourceTags
    ? sorted.filter((r) => {
        const tag = sourceTagFor(o.prefix, r.tag)
        return !!tag && o.sourceTags!.has(tag)
      })
    : sorted
  return offered.slice(0, o.limit ?? VERSIONS_LISTED).map((r): VersionOffer => {
    const v = version(r.tag)
    const srcSha = o.sourceTags?.get(sourceTagFor(o.prefix, r.tag) ?? '') ?? null
    const sameCommit = !!o.installed.sha && !!srcSha && srcSha.toLowerCase().startsWith(o.installed.sha.toLowerCase())
    const exact = !!o.installed.version && o.compare(v, o.installed.version) === 0
    const installed = exact || sameCommit
    return {
      tag: r.tag,
      version: v,
      date: r.date,
      line: o.line(r.notes),
      installed,
      newest: r.tag === newest,
      direction: installed ? 'same' : direction(v, o.installed, o.compare)
    }
  })
}

function direction(v: string, installed: InstalledRelease, compare: (a: string, b: string) => number): VersionOffer['direction'] {
  const ref = installed.version ?? installed.base
  if (!ref) return 'unknown'
  const c = compare(v, ref)
  if (c < 0) return 'older'
  if (c > 0) return 'newer'
  // Not the installed release itself but the one it was built from, plus commits: that release is the older state.
  return installed.version ? 'same' : 'older'
}

/** A version of a backup's held app: what the launcher noted of it. */
export interface HeldAsk {
  appId: string
  version: string | null
  label?: string
}

/** What of a held version can still be installed. 'older': the release itself is gone, the nearest older one is offered. */
export type HeldMatch =
  | {
      found: 'exact' | 'older'
      tag: string
      /** "v4.110.0" */
      version: string
      /** Source apps: the commit the release's source tag names. */
      sha: string | null
      /** Installing the newest version gives this release by itself, so there is only the hold to set. */
      onlyHold: boolean
      /** The saved version was this release plus commits, which are not in it. */
      commitsAfter: boolean
    }
  | { found: 'none' }
  /** The list could not be read, or was not read far enough back to say that there is none. */
  | { found: 'unknown' }

export type HeldVersion = HeldMatch & { appId: string }

/** The release tag a saved version would have: from its release, or for a commit from the source tag that names it. */
export function heldTag(source: boolean, saved: Pick<HeldAsk, 'version' | 'label'>, prefix: string, sourceTags: ReadonlyMap<string, string> | null): string | null {
  const at = installedRelease(source, { version: saved.version, versionLabel: saved.label })
  const wanted = at.version ?? at.base
  if (wanted) return `${prefix}${wanted.replace(/^v/, '')}`
  const from = sourceTagPrefix(prefix)
  if (!at.sha || !from) return null
  const named = [...(sourceTags ?? [])].find(([tag, commit]) => tag.startsWith(from) && commit.toLowerCase().startsWith(at.sha!.toLowerCase()))
  return named ? `${prefix}${named[0].slice(from.length)}` : null
}

/**
 * Finds a saved version among an app's releases. `offers` is every release that can be installed, newest first, from
 * chooseVersions with the saved version as the installed one, so a commit that a source tag names is found too.
 */
export function findHeld(o: {
  source: boolean
  saved: Pick<HeldAsk, 'version' | 'label'>
  offers: readonly VersionOffer[]
  sourceTags: ReadonlyMap<string, string> | null
  prefix: string
  /** Older releases may exist that are not in `offers`. */
  truncated: boolean
  /** The newest version as the last check saw it, or null. A source app's newest is its branch, which can be past the release. */
  latest: { version: string; label: string } | null
  compare: (a: string, b: string) => number
}): HeldMatch {
  const saved = installedRelease(o.source, { version: o.saved.version, versionLabel: o.saved.label })
  const wanted = saved.version ?? saved.base
  // The marked row first: it is the saved commit itself, also where the label names an earlier release.
  const exact = o.offers.find((r) => r.installed) ?? (wanted ? o.offers.find((r) => o.compare(r.version, wanted) === 0) : undefined)
  const offer = exact ?? (wanted ? o.offers.find((r) => o.compare(r.version, wanted) < 0) : undefined)
  if (!offer) return { found: o.truncated ? 'unknown' : 'none' }
  const sha = o.sourceTags?.get(sourceTagFor(o.prefix, offer.tag) ?? '') ?? null
  return {
    found: exact ? 'exact' : 'older',
    tag: offer.tag,
    version: offer.version,
    sha,
    onlyHold: offer.newest && (!o.source || (!!o.latest && (o.latest.version === sha || o.latest.label === offer.version))),
    commitsAfter: !!exact && !offer.installed && saved.version === null && saved.base !== null
  }
}

/**
 * Whether installing a release turns Hold on: any release but the newest does (updates would only offer to undo the
 * choice). The newest one leaves the flag as it was, so an app the user already held stays held.
 */
export function heldAfterInstall(wasHeld: boolean | undefined, chosenIsNewest: boolean): boolean {
  return !chosenIsNewest || wasHeld === true
}

/**
 * The files an archive rollback must delete: those in the installed version's archive that the chosen version's
 * archive does not have (added after it). Only files of the installed archive are ever listed, so nothing the app or
 * the user made in the folder is touched. Paths are compared without regard to case or "/" against "\\": the file system
 * is case-insensitive, so "Config.py" in one archive and "config.py" in the other are one file, which the overlay writes
 * and which must not be deleted afterwards.
 */
export function filesOnlyInInstalled(installed: readonly string[], chosen: readonly string[]): string[] {
  const key = (f: string): string => f.replace(/\\/g, '/').toLowerCase()
  const keep = new Set(chosen.map(key))
  return installed.filter((f) => !keep.has(key(f)))
}

/** The paragraphs of the question before "Install this version". */
export function versionConfirm(appName: string, offer: Pick<VersionOffer, 'version' | 'direction' | 'newest'>, installedLabel: string | null): string[] {
  const lines: string[] = []
  const now = installedLabel ? ` (${installedLabel})` : ''
  if (offer.direction === 'older') lines.push(`This is an older version than the one installed${now}.`)
  else if (offer.direction === 'newer') lines.push(`This is a newer version than the one installed${now}.`)
  // The note a newer version can't need: only an older one may find settings it doesn't know. An unknown one might be older.
  if (offer.direction !== 'newer') lines.push('Settings saved by a newer version may not load in an older one.')
  if (!offer.newest) {
    lines.push(`${appName} will be held at ${offer.version} so updates are not offered until you release the hold.`)
  }
  return lines
}

/**
 * Whether the Updates list, the tray count, Update all and the tiles treat the app as having an update: a newer
 * version exists and the app is installed and not held. The launcher's own check (AppManager) leaves
 * `updateAvailable` false for a held app already; this keeps every list right even for a view that says otherwise.
 */
export function updateOffered(view: Pick<AppView, 'updateAvailable' | 'held' | 'installed'>): boolean {
  return view.updateAvailable && !view.held && !!view.installed
}

/** What Update all updates: an update is offered (see updateOffered) and the app's setup has finished. */
export function updatable(view: Pick<AppView, 'updateAvailable' | 'held' | 'installed'>): boolean {
  return updateOffered(view) && !view.installed!.needsSetup
}
