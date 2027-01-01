// Which key does what on a page, and when a key belongs to the control that has the focus instead.
export interface TargetLike {
  tagName?: string
  isContentEditable?: boolean
  getAttribute?(name: string): string | null
  closest?(selector: string): unknown
}

const NOT_TEXT = new Set(['checkbox', 'radio', 'button', 'submit', 'reset', 'range', 'file', 'image', 'color'])

export function isTextField(t: TargetLike | null): boolean {
  if (!t) return false
  const tag = (t.tagName ?? '').toUpperCase()
  if (tag === 'INPUT') return !NOT_TEXT.has((t.getAttribute?.('type') ?? 'text').toLowerCase())
  return tag === 'TEXTAREA' || tag === 'SELECT' || t.isContentEditable === true
}

const ARROWS = new Set(['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End', 'PageUp', 'PageDown'])

/** What a key may still do while the keyboard is in the helper. Nothing there moves a box, plays the video or starts a render. */
export const fromHelper = (c: Command): boolean => c.do === 'helper' || c.do === 'save' || c.do === 'undo' || c.do === 'redo'

/** True when the key belongs to what has the focus. `byMouse`: the focus came from a click, so Space does not press the button
 *  again but plays, as people expect after they clicked somewhere. */
export function belongsToTarget(t: TargetLike | null, key: string, byMouse: boolean): boolean {
  if (!t) return false
  if (isTextField(t)) return true
  const tag = (t.tagName ?? '').toUpperCase()
  const role = t.getAttribute?.('role') ?? ''
  if (tag === 'INPUT' && t.getAttribute?.('type') === 'range') return ARROWS.has(key) && t.getAttribute?.('data-frames') === null
  if (ARROWS.has(key)) return role === 'radio' || role === 'slider'
  const press = tag === 'BUTTON' || tag === 'A' || role === 'button' || role === 'checkbox' || role === 'radio' || role === 'switch'
  if (key === 'Enter') return press
  if (key === ' ') return press && !byMouse && t.getAttribute?.('data-box') === null
  return false
}

export interface KeyLike {
  key: string
  ctrlKey: boolean
  shiftKey: boolean
  altKey: boolean
  metaKey: boolean
}

export type Command =
  | { do: 'open' | 'start' | 'undo' | 'redo' | 'play' | 'deselect' | 'removeBox' | 'addBox' | 'placeBox' | 'cut' | 'save' | 'helper' }
  | { do: 'step'; frames: number }
  | { do: 'nudge'; dx: number; dy: number; far: boolean }

const DIRECTIONS: Record<string, [number, number]> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }

/** The command of a key on the Upscale page, or null. `adding`: "Add box" is on. */
export function upscaleCommand(e: KeyLike, boxChosen: boolean, adding = false): Command | null {
  if (e.altKey || e.metaKey) return null
  const key = e.key.length === 1 ? e.key.toLowerCase() : e.key
  if (e.ctrlKey) {
    if (key === 'Enter') return { do: 'start' }
    if (key === 'z') return { do: e.shiftKey ? 'redo' : 'undo' }
    if (key === 'y') return { do: 'redo' }
    if (key === 'o') return { do: 'open' }
    if (key === 's' && !e.shiftKey) return { do: 'save' }
    if (key === 'k' && !e.shiftKey) return { do: 'helper' }
    return null
  }
  const direction = DIRECTIONS[key]
  if (direction) {
    if (boxChosen) return { do: 'nudge', dx: direction[0], dy: direction[1], far: e.shiftKey }
    return direction[0] === 0 ? null : { do: 'step', frames: direction[0] * (e.shiftKey ? 10 : 1) }
  }
  if (key === ' ') return { do: 'play' }
  if (key === 'Escape') return { do: 'deselect' }
  if (key === 'Delete') return { do: 'removeBox' }
  if (e.shiftKey) return null
  if (key === 'Enter' && adding) return { do: 'placeBox' }
  if (key === 'o') return { do: 'open' }
  if (key === 'b') return { do: 'addBox' }
  if (key === 'c') return { do: 'cut' }
  return null
}
