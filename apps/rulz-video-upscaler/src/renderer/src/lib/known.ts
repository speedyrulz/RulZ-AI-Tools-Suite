// The remembered people and things as the window lists them.
import type { Known } from '@shared/types'

const plain = (name: string): string => name.trim().toLowerCase()

export const sameName = (known: readonly Known[], name: string): Known[] => known.filter((k) => plain(k.name) === plain(name))

/** What an entry is called: of several with one name, each but the first gets a number. */
export function labelOf(known: readonly Known[], entry: Known): string {
  const at = sameName(known, entry.name).findIndex((k) => k.id === entry.id)
  return at > 0 ? `${entry.name} (${at + 1})` : entry.name
}

/** A name to start with. "Box 1" says nothing in another video. */
export const nameToRemember = (name: string): string => (/^\s*box \d+\s*$/i.test(name) ? '' : name.trim())
