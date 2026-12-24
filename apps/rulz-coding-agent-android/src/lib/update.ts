import { computerAtLeast, parseVersion } from './version'

// Is there a newer RulZ Agent release on GitHub? Pure, with the fetch handed in, so tests can run it. All the suite's
// apps publish releases in the same repository, so "latest release" means nothing here: this app's tags are asked for.

const REPO = 'speedyrulz/RulZ-AI-Tools-Suite'
const TAG_PREFIX = 'coding-agent-android-v'
const APK = /^RulZ-Agent-.*\.apk$/
const DAY_MS = 24 * 60 * 60_000
const TIMEOUT_MS = 10_000
/** Releases asked about at most, newest first. */
const TRIES = 3

/** The version of a release tag of this app, only when it is digits and dots: it goes into an address. */
export function versionOfTag(tag: string): string | null {
  const version = tag.startsWith(TAG_PREFIX) ? tag.slice(TAG_PREFIX.length) : ''
  return /^\d+(\.\d+)*$/.test(version) ? version : null
}

export function isNewer(version: string, than: string): boolean {
  return !!parseVersion(version) && !!parseVersion(than) && !computerAtLeast(than, version)
}

/** The page of a version's release. */
export const releasePage = (version: string): string => `https://github.com/${REPO}/releases/tag/${TAG_PREFIX}${version}`

/** Once a day; a last check in the future (the clock was moved back) doesn't count. */
export const checkDue = (lastCheck: number | null, now: number): boolean => lastCheck === null || lastCheck > now || now - lastCheck >= DAY_MS

/** A plain GET from api.github.com that says nothing about the phone. Null when there is no such thing (404). */
async function get(path: string, fetchFn: typeof fetch): Promise<unknown> {
  const abort = new AbortController()
  const timer = setTimeout(() => abort.abort(), TIMEOUT_MS)
  try {
    const res = await fetchFn(`https://api.github.com/repos/${REPO}/${path}`, { credentials: 'omit', referrerPolicy: 'no-referrer', signal: abort.signal })
    if (res.status === 404) return null
    if (!res.ok) throw new Error(`GitHub answered ${res.status}`)
    return await res.json()
  } finally {
    clearTimeout(timer)
  }
}

/**
 * The newest version above `current` that is a full release with an APK, or null. Throws when GitHub can't be asked or
 * answers oddly. `wanted` is asked before each request: the owner may switch the check off meanwhile.
 */
export async function findUpdate(current: string, fetchFn: typeof fetch, wanted: () => boolean = () => true): Promise<string | null> {
  if (!wanted()) return null
  const refs = await get(`git/matching-refs/tags/${TAG_PREFIX}`, fetchFn)
  if (!Array.isArray(refs)) throw new Error('GitHub’s list of tags can’t be read')
  const newer = refs
    .flatMap((r: { ref?: unknown }) => versionOfTag(String(r?.ref ?? '').replace(/^refs\/tags\//, '')) ?? [])
    .filter((v) => isNewer(v, current))
    .sort((a, b) => (isNewer(a, b) ? -1 : isNewer(b, a) ? 1 : 0))
  for (const version of newer.slice(0, TRIES)) {
    if (!wanted()) return null
    const release = (await get(`releases/tags/${TAG_PREFIX}${version}`, fetchFn)) as { draft?: unknown; prerelease?: unknown; assets?: unknown } | null
    if (!release || release.draft || release.prerelease || !Array.isArray(release.assets)) continue
    if (release.assets.some((a: { name?: unknown; state?: unknown }) => typeof a?.name === 'string' && APK.test(a.name) && a.state === 'uploaded')) return version
  }
  return null
}
