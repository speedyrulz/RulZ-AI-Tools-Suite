// The blocks of the Blocks setting (`lora_blocks`) as boxes: the classic page's rules, written the same way
// (rulztrainer/lora.py parse_blocks and format_blocks, rulztrainer/app/rules.py blocks_from_text, text_from_blocks and
// set_blocks), so the text a tick writes is the text the classic page writes ("6-13", "0-5,8", "none", "all").

/** A part of the text that is not a whole number. */
const WHOLE = /^[+-]?\d+$/

/**
 * The blocks a text names, for a model of `n` blocks: null for every block (empty, "all" or "*"), else the sorted list;
 * 'bad' for a text the trainer would refuse (the boxes then stay as they were, as on the classic page).
 * "10-31,40", "even", "odd" and "none" are read as the trainer reads them; ";" works as ",".
 */
export function parseBlocks(spec: string, n: number): number[] | null | 'bad' {
  const s = (spec ?? '').trim().toLowerCase()
  if (s === '' || s === 'all' || s === '*') return null
  const out = new Set<number>()
  for (const raw of s.replace(/;/g, ',').split(',')) {
    const part = raw.trim()
    if (!part) continue
    if (part === 'even') for (let i = 0; i < n; i += 2) out.add(i)
    else if (part === 'odd') for (let i = 1; i < n; i += 2) out.add(i)
    else if (part === 'none') continue
    else if (part.includes('-')) {
      const at = part.indexOf('-')
      const a = part.slice(0, at).trim()
      const b = part.slice(at + 1).trim()
      if (!WHOLE.test(a) || !WHOLE.test(b)) return 'bad'
      let lo = Number(a)
      let hi = Number(b)
      if (lo > hi) [lo, hi] = [hi, lo]
      for (let i = Math.max(0, lo); i <= Math.min(n - 1, hi); i++) out.add(i)
    } else {
      if (!WHOLE.test(part)) return 'bad'
      const i = Number(part)
      if (i >= 0 && i < n) out.add(i)
    }
  }
  return [...out].sort((x, y) => x - y)
}

/** The compact text of blocks: "0-5,8,10-12"; "none" for no block. */
export function formatBlocks(blocks: Iterable<number>): string {
  const bl = [...new Set(blocks)].sort((x, y) => x - y)
  if (!bl.length) return 'none'
  const parts: string[] = []
  let start = bl[0]
  let prev = bl[0]
  for (const b of [...bl.slice(1), null]) {
    if (b !== null && b === prev + 1) {
      prev = b
      continue
    }
    parts.push(prev > start ? `${start}-${prev}` : String(start))
    if (b !== null) {
      start = b
      prev = b
    }
  }
  return parts.join(',')
}

/** The boxes that are ticked for a text: every block for an empty one; null for a text that cannot be read (keep the boxes). */
export function selectionOf(text: string, n: number): Set<number> | null {
  const bl = parseBlocks(text, n)
  if (bl === 'bad') return null
  return new Set(bl === null ? Array.from({ length: n }, (_, i) => i) : bl)
}

/** The text a set of ticked boxes writes: empty when every block is ticked, else the compact text. */
export function textOfSelection(sel: Iterable<number>, n: number): string {
  const on = [...new Set(sel)].filter((i) => i >= 0 && i < n)
  return on.length === n ? '' : formatBlocks(on)
}

export interface BlockPreset {
  id: string
  label: string
  pick: (n: number) => Set<number>
}

const range = (from: number, to: number, step = 1): Set<number> => {
  const s = new Set<number>()
  for (let i = from; i < to; i += step) s.add(i)
  return s
}

/** The classic page's preset buttons, in its order (Invert is separate: it needs the boxes as they are). */
export const PRESETS: BlockPreset[] = [
  { id: 'all', label: 'All', pick: (n) => range(0, n) },
  { id: 'none', label: 'None', pick: () => new Set() },
  { id: 'first', label: 'First half', pick: (n) => range(0, Math.floor(n / 2)) },
  { id: 'second', label: 'Second half', pick: (n) => range(Math.floor(n / 2), n) },
  { id: 'middle', label: 'Middle', pick: (n) => range(Math.floor(n / 4), n - Math.floor(n / 4)) },
  { id: 'even', label: 'Even', pick: (n) => range(0, n, 2) },
  { id: 'odd', label: 'Odd', pick: (n) => range(1, n, 2) }
]

/** The boxes that are not ticked now (the Invert button). */
export function inverted(sel: Set<number>, n: number): Set<number> {
  const out = new Set<number>()
  for (let i = 0; i < n; i++) if (!sel.has(i)) out.add(i)
  return out
}

/**
 * The text a preset or Invert writes (the classic set_blocks): the ticked blocks' text, but "all" when every block is
 * ticked (on MiniMax H3 an empty field trains blocks 20-49 on photos alone, so the preset says it).
 */
export function textOfPreset(sel: Set<number>, n: number): string {
  const text = textOfSelection(sel, n)
  return text === '' ? 'all' : text
}

/** One box ticked or unticked: the text to write. `current` is the boxes as they are shown. */
export function toggled(current: Set<number>, i: number, on: boolean, n: number): string {
  const next = new Set(current)
  if (on) next.add(i)
  else next.delete(i)
  return textOfSelection(next, n)
}

/** A short line under the boxes: how many are ticked. */
export function countText(sel: Set<number>, n: number): string {
  const k = [...sel].filter((i) => i < n).length
  if (k === n) return `All ${n} blocks`
  if (k === 0) return 'No block'
  return `${k} of ${n} blocks`
}
