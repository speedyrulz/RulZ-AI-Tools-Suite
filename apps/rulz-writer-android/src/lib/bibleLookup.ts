import type { BibleEntry, NovelProjectState, NovelScene, StateFact } from '@shared/novel'
import { parseEntry } from '@shared/frontMatter'
import { matchEntries } from '@shared/novelTriggers'
import { factsForScene } from './stateOps'

// The story bible as seen from one scene: who and what is in it, found the way the computer finds it. Read-only.

export interface LookupRow {
  entry: BibleEntry
  /** Why it is listed, in words ('' for an entry that is not in the scene). */
  why: string
}

export interface Lookup {
  scene: LookupRow[]
  kept: LookupRow[]
  always: LookupRow[]
  /** Only with a filter: entries that match it but are not in this scene. */
  other: LookupRow[]
}

export type Match = ReturnType<typeof matchEntries>[number]

/**
 * The entries in the scene. `text` is the whole scene; its beats are looked at too. Links between entries ("via:") are left
 * out. The slow part of a lookup, so it is kept apart from the filter.
 */
export function matchScene(entries: BibleEntry[], scene: NovelScene, text: string): Match[] {
  return matchEntries(entries, `${scene.beats}\n${text}`, scene).filter((m) => !m.reason.startsWith('via:'))
}

/** The matches by group, narrowed to a name. */
export function groupMatches(entries: BibleEntry[], matches: Match[], filter: string): Lookup {
  const out: Lookup = { scene: [], kept: [], always: [], other: [] }
  const wanted = filter.trim().toLocaleLowerCase()
  const fits = (e: BibleEntry): boolean => !wanted || [e.name, ...e.aliases].some((n) => n.toLocaleLowerCase().includes(wanted))
  const listed = new Set<string>()
  for (const { entry, reason } of matches) {
    listed.add(entry.id)
    if (!fits(entry)) continue
    if (reason === 'always') out.always.push({ entry, why: 'Always' })
    else if (reason === 'sticky') out.kept.push({ entry, why: 'Kept' })
    else out.scene.push({ entry, why: reason === 'pov' ? 'Point of view' : reason === 'present' ? 'Present' : 'Named' })
  }
  if (wanted) out.other = entries.filter((e) => !listed.has(e.id) && fits(e)).map((entry) => ({ entry, why: '' }))
  return out
}

/** Both steps at once. */
export const lookUp = (entries: BibleEntry[], scene: NovelScene, text: string, filter: string): Lookup => groupMatches(entries, matchScene(entries, scene, text), filter)

/** `texts`: the unsent file text of entries, by id. It wins over what the computer (or the copy) has. */
export function withUnsentEntries(entries: BibleEntry[], texts: Record<string, string>): { entries: BibleEntry[]; unsent: Set<string> } {
  const unsent = new Set<string>()
  const next = entries.map((e) => {
    if (!Object.hasOwn(texts, e.id)) return e
    unsent.add(e.id)
    return parseEntry(e.id, texts[e.id])
  })
  return { entries: next, unsent }
}

/** The tracked facts about one entry that hold after this scene. */
export function factsFor(state: NovelProjectState, sceneId: string, entryId: string): StateFact[] {
  return factsForScene(state, sceneId).after.filter((f) => f.entity === entryId)
}
