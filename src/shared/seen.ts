// Which apps are "New": new to the catalog and not yet looked at or installed by the user.

/**
 * The list of apps the user has seen, cleaned. A usable list is an array of strings with at least one entry (the
 * duplicates are dropped). Anything else (missing, not an array, a non-string entry, an empty list) is replaced by
 * every app in the catalog, so the first start after an update and a fresh install mark nothing as new.
 * `seeded` says the catalog's list was used.
 */
export function cleanSeenApps(value: unknown, catalogIds: readonly string[]): { list: string[]; seeded: boolean } {
  if (Array.isArray(value) && value.length > 0 && value.every((v) => typeof v === 'string')) {
    return { list: [...new Set(value as string[])], seeded: false }
  }
  return { list: [...new Set(catalogIds)], seeded: true }
}

/** An app is New when it is not installed and its id is not in the list of seen apps. */
export function isNewApp(installed: boolean, id: string, seen: readonly string[] | undefined): boolean {
  // No list yet (it is seeded as soon as the settings load): nothing is new rather than everything.
  if (!seen) return false
  return !installed && !seen.includes(id)
}

/** The list with `ids` added: nothing is removed and nothing is added twice. The same array when nothing is added. */
export function withSeen(seen: readonly string[], ids: readonly string[]): readonly string[] {
  const add = [...new Set(ids)].filter((id) => !seen.includes(id))
  return add.length ? [...seen, ...add] : seen
}
