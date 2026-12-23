// Sorting as Explorer does it: folders first, names in natural order (2 before 10), ties broken by name.
import type { Entry, SortKey } from '@shared/types'
import { typeName } from './format'

const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' })

export function compareNames(a: string, b: string): number {
  return collator.compare(a, b) || (a < b ? -1 : a > b ? 1 : 0)
}

function compareNullable(a: number | null, b: number | null): number {
  if (a === b) return 0
  if (a === null) return 1
  if (b === null) return -1
  return a - b
}

export function sortEntries(entries: readonly Entry[], key: SortKey, descending: boolean): Entry[] {
  const dir = descending ? -1 : 1
  const types = key === 'type' ? new Map<Entry, string>(entries.map((e) => [e, typeName(e)])) : null
  return entries.slice().sort((a, b) => {
    // Folders stay on top in both directions.
    if (a.isFolder !== b.isFolder) return a.isFolder ? -1 : 1
    let c = 0
    if (key === 'modified') c = compareNullable(a.modified, b.modified)
    else if (key === 'size') c = a.isFolder ? 0 : compareNullable(a.size, b.size)
    else if (key === 'type') c = compareNames(types?.get(a) ?? '', types?.get(b) ?? '')
    else return dir * compareNames(a.name, b.name)
    if (c !== 0) return dir * c
    return compareNames(a.name, b.name)
  })
}

export function filterHidden(entries: readonly Entry[], showHidden: boolean): readonly Entry[] {
  return showHidden ? entries : entries.filter((e) => !e.hidden)
}
