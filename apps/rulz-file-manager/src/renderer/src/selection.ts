// Selecting rows and tiles as Explorer does: click, Ctrl, Shift, the arrow keys in a list and in a grid, Home/End,
// Page Up/Down and typing the first letters of a name. Pure: the list gives the paths in the order shown.

export interface Selection {
  selected: ReadonlySet<string>
  /** Where a Shift range starts. */
  anchor: string | null
  /** The item the keyboard is on. */
  focus: string | null
}

export const emptySelection: Selection = { selected: new Set(), anchor: null, focus: null }

export interface Mods {
  ctrl: boolean
  shift: boolean
}

export function only(key: string): Selection {
  return { selected: new Set([key]), anchor: key, focus: key }
}

export function selectMany(keys: readonly string[]): Selection {
  const last = keys[keys.length - 1] ?? null
  return { selected: new Set(keys), anchor: keys[0] ?? null, focus: last }
}

function range(keys: readonly string[], a: number, b: number): string[] {
  const lo = Math.max(0, Math.min(a, b))
  const hi = Math.min(keys.length - 1, Math.max(a, b))
  return keys.slice(lo, hi + 1)
}

/** A mouse click on the item `key`. */
export function click(sel: Selection, keys: readonly string[], key: string, mods: Mods): Selection {
  const at = keys.indexOf(key)
  if (at < 0) return sel
  if (mods.shift) {
    const from = sel.anchor !== null ? keys.indexOf(sel.anchor) : -1
    const base = from < 0 ? at : from
    const picked = range(keys, base, at)
    const selected = mods.ctrl ? new Set([...sel.selected, ...picked]) : new Set(picked)
    return { selected, anchor: keys[base] ?? key, focus: key }
  }
  if (mods.ctrl) {
    const selected = new Set(sel.selected)
    if (selected.has(key)) selected.delete(key)
    else selected.add(key)
    return { selected, anchor: key, focus: key }
  }
  return only(key)
}

export function selectAll(keys: readonly string[]): Selection {
  return { selected: new Set(keys), anchor: keys[0] ?? null, focus: sel0(keys) }
}

function sel0(keys: readonly string[]): string | null {
  return keys[keys.length - 1] ?? null
}

/** Ctrl+Space: toggles the item the keyboard is on. */
export function toggleFocus(sel: Selection): Selection {
  if (sel.focus === null) return sel
  const selected = new Set(sel.selected)
  if (selected.has(sel.focus)) selected.delete(sel.focus)
  else selected.add(sel.focus)
  return { selected, anchor: sel.focus, focus: sel.focus }
}

export type NavKey = 'ArrowUp' | 'ArrowDown' | 'ArrowLeft' | 'ArrowRight' | 'Home' | 'End' | 'PageUp' | 'PageDown'

export const NAV_KEYS: readonly string[] = ['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Home', 'End', 'PageUp', 'PageDown']

export interface NavOptions extends Mods {
  /** Items in a row: 1 in a list. */
  cols: number
  /** Items that fit on one page (rows times cols). */
  page: number
}

/** Where a navigation key takes the keyboard: an index, or -1 for "stay". */
export function targetIndex(at: number, count: number, key: NavKey, cols: number, page: number): number {
  if (count === 0) return -1
  if (at < 0) return key === 'End' || key === 'PageDown' ? count - 1 : 0
  const last = count - 1
  switch (key) {
    case 'Home':
      return 0
    case 'End':
      return last
    case 'ArrowUp':
      return at - cols >= 0 ? at - cols : at
    case 'ArrowDown': {
      if (at + cols <= last) return at + cols
      // a shorter last row: go to its last item when the keyboard is not already on that row
      return Math.floor(at / cols) < Math.floor(last / cols) ? last : at
    }
    case 'ArrowLeft':
      return cols > 1 ? Math.max(0, at - 1) : at
    case 'ArrowRight':
      return cols > 1 ? Math.min(last, at + 1) : at
    case 'PageUp':
      return Math.max(0, at - Math.max(cols, page))
    case 'PageDown':
      return Math.min(last, at + Math.max(cols, page))
  }
}

/** A navigation key. Shift extends from the anchor, Ctrl alone moves the keyboard only, a plain key selects the one. */
export function navigate(sel: Selection, keys: readonly string[], key: NavKey, o: NavOptions): Selection {
  const at = sel.focus !== null ? keys.indexOf(sel.focus) : -1
  const to = targetIndex(at, keys.length, key, Math.max(1, o.cols), Math.max(1, o.page))
  if (to < 0) return sel
  const target = keys[to] as string
  if (o.shift) {
    const from = sel.anchor !== null ? keys.indexOf(sel.anchor) : -1
    const base = from < 0 ? (at < 0 ? to : at) : from
    const picked = range(keys, base, to)
    const selected = o.ctrl ? new Set([...sel.selected, ...picked]) : new Set(picked)
    return { selected, anchor: keys[base] ?? target, focus: target }
  }
  if (o.ctrl) return { selected: sel.selected, anchor: sel.anchor, focus: target }
  return only(target)
}

/** After the list changed: forget what is gone, keep the rest. `present` knows every path in the list. */
export function reconcile(sel: Selection, present: { has(key: string): boolean }): Selection {
  let changed = false
  const selected = new Set<string>()
  for (const k of sel.selected) {
    if (present.has(k)) selected.add(k)
    else changed = true
  }
  const anchor = sel.anchor !== null && present.has(sel.anchor) ? sel.anchor : null
  const focus = sel.focus !== null && present.has(sel.focus) ? sel.focus : null
  if (!changed && anchor === sel.anchor && focus === sel.focus) return sel
  return { selected, anchor, focus: focus ?? (selected.size > 0 ? [...selected][0] ?? null : null) }
}

export interface TypeAhead {
  text: string
  at: number
}

export const TYPE_AHEAD_MS = 1000

/** A typed character: the index of the name to go to (or -1) and the new buffer. */
export function typeAhead(state: TypeAhead, ch: string, now: number, names: readonly string[], focusIndex: number): { index: number; state: TypeAhead } {
  const fresh = now - state.at > TYPE_AHEAD_MS
  const lower = ch.toLowerCase()
  const text = fresh ? lower : state.text + lower
  const next: TypeAhead = { text, at: now }
  const n = names.length
  if (n === 0) return { index: -1, state: next }
  const repeated = text.length > 1 && [...text].every((c) => c === text[0])
  const needle = repeated ? (text[0] as string) : text
  // one letter (or the same letter again) goes on to the next match; a longer word is searched from the current item
  const start = needle.length === 1 ? focusIndex + 1 : Math.max(0, focusIndex)
  for (let i = 0; i < n; i++) {
    const idx = (start + i + n) % n
    if ((names[idx] as string).toLowerCase().startsWith(needle)) return { index: idx, state: next }
  }
  return { index: -1, state: next }
}
