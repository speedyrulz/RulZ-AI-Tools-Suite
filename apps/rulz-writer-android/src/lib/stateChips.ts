import type { Adventure, AdventureNode, AdventureState } from '@shared/adventure'
import { emptyState } from '@shared/adventure'

// What a passage changed, as short chips. Worked out from the stored states, so a hand edit of either passage shows too.

export interface Chip {
  key: string
  kind: 'add' | 'remove' | 'change'
  /** What the chip shows: "+ lantern", "Health 10 → 8". */
  text: string
  /** The same for a screen reader, without signs. */
  spoken: string
}

/** Chips shown under one passage before "and N more". */
export const MAX_CHIPS = 6

/** Names are matched without regard to case, as the computer matches them. */
const same = (s: string): string => s.trim().toLowerCase()

function listChips(prefix: string, before: string[], after: string[], got: string, lost: string): Chip[] {
  const had = new Set(before.map(same))
  const has = new Set(after.map(same))
  return [
    ...after.filter((x) => !had.has(same(x))).map((x): Chip => ({ key: `${prefix}+${x}`, kind: 'add', text: `+ ${x}`, spoken: `${got} ${x}` })),
    ...before.filter((x) => !has.has(same(x))).map((x): Chip => ({ key: `${prefix}-${x}`, kind: 'remove', text: `− ${x}`, spoken: `${lost} ${x}` }))
  ]
}

/** Stats first (they are the shortest), then items, then facts. */
export function chipsFor(before: AdventureState, after: AdventureState): Chip[] {
  const old = new Map(Object.entries(before.stats).map(([name, value]) => [same(name), value]))
  const now = new Set(Object.keys(after.stats).map(same))
  const stats: Chip[] = []
  for (const [name, value] of Object.entries(after.stats)) {
    const was = old.get(same(name))
    if (was === undefined) stats.push({ key: `s+${name}`, kind: 'add', text: `${name} ${value}`, spoken: `${name} ${value}, new` })
    else if (String(was) !== String(value)) stats.push({ key: `s=${name}`, kind: 'change', text: `${name} ${was} → ${value}`, spoken: `${name} from ${was} to ${value}` })
  }
  for (const name of Object.keys(before.stats)) {
    if (!now.has(same(name))) stats.push({ key: `s-${name}`, kind: 'remove', text: `− ${name}`, spoken: `${name} removed` })
  }
  return [...stats, ...listChips('i', before.inventory, after.inventory, 'Got', 'Lost'), ...listChips('f', before.flags, after.flags, 'Now true:', 'No longer true:')]
}

/** The chips of a passage against the passage before it; the first one against an empty state (what you start with). */
export function stateChips(adventure: Adventure, node: AdventureNode): Chip[] {
  const before = node.parentId === null ? emptyState() : adventure.nodes[node.parentId]?.state
  return before ? chipsFor(before, node.state) : []
}

export function limitChips(chips: Chip[], max = MAX_CHIPS): { shown: Chip[], more: number } {
  return { shown: chips.slice(0, max), more: Math.max(0, chips.length - max) }
}
