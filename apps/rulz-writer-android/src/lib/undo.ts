// Undo and redo history for one open file: pure functions, so they can be tested. The history lives in memory only.
// Each step is a whole text, kept as what differs from the step after it. The steps are limited by number and by size
// (of the whole texts: they can differ completely): a scene is a few thousand words, but a file can be up to 4 MB, and a
// hundred of those would take all the memory a phone gives the app.

import { ownText } from './ownText'

/** The most steps kept; the oldest is dropped past this. */
export const HISTORY_MAX = 100
/** The most characters all steps together keep; the oldest are dropped past this, never the last one. */
export const HISTORY_CHARS = 10_000_000
/** Typing within this long of the last keystroke joins the same undo step. */
export const GROUP_MS = 1000

/** An older text, told by the next newer one: that one's first `head` and last `tail` characters with `middle` between. */
interface Older {
  head: number
  tail: number
  middle: string
  /** The length of the whole text. */
  chars: number
}

/**
 * Texts, the newest whole and each older one as what differs from the one after it. Steps are a sentence apart, and a
 * hundred copies of a long scene are many megabytes.
 */
interface Texts {
  top: string | null
  /** Oldest first. */
  older: readonly Older[]
}
const NO_TEXTS: Texts = { top: null, older: [] }

function differs(text: string, newer: string): Older {
  const most = Math.min(text.length, newer.length)
  let head = 0
  while (head < most && text.charCodeAt(head) === newer.charCodeAt(head)) head++
  let tail = 0
  while (tail < most - head && text.charCodeAt(text.length - 1 - tail) === newer.charCodeAt(newer.length - 1 - tail)) tail++
  return { head, tail, middle: ownText(text.slice(head, text.length - tail)), chars: text.length }
}
const rebuild = (o: Older, newer: string): string => newer.slice(0, o.head) + o.middle + newer.slice(newer.length - o.tail)

const add = ({ top, older }: Texts, text: string): Texts => ({ top: text, older: top === null ? older : [...older, differs(top, text)] })
/** Without the newest text. */
function drop({ top, older }: Texts): Texts {
  if (top === null || older.length === 0) return NO_TEXTS
  return { top: rebuild(older[older.length - 1], top), older: older.slice(0, -1) }
}
function all(t: Texts): string[] {
  const out: string[] = []
  for (; t.top !== null; t = drop(t)) out.unshift(t.top)
  return out
}

export class History {
  constructor(
    readonly back: Texts,
    readonly forward: Texts,
    /** When the last typing edit happened; null when the next edit must start a new step. */
    readonly typedAt: number | null
  ) {}

  /** Texts to go back to, oldest first (the last is what undo restores). Made when asked for. */
  get past(): string[] {
    return all(this.back)
  }

  /** Texts to go forward to (the last is what redo restores). Made when asked for. */
  get future(): string[] {
    return all(this.forward)
  }
}

export const emptyHistory = new History(NO_TEXTS, NO_TEXTS, null)

export const canUndo = (h: History): boolean => h.back.top !== null
export const canRedo = (h: History): boolean => h.forward.top !== null

/** Adds a text to go back to, and drops the oldest past the limits. */
function push(back: Texts, text: string): Texts {
  const { top, older } = add(back, text)
  let from = Math.max(0, older.length + 1 - HISTORY_MAX)
  let chars = text.length
  for (let i = older.length - 1; i >= from; i--) {
    chars += older[i].chars
    if (chars > HISTORY_CHARS) from = i + 1
  }
  return { top, older: from ? older.slice(from) : older }
}

/** Typing: `before` became `after` at time `now`. Joins the open step unless there was a pause. Clears redo. */
export function recordTyping(h: History, before: string, after: string, now: number): History {
  if (before === after) return h
  const joined = h.typedAt !== null && now - h.typedAt < GROUP_MS && canUndo(h)
  return new History(joined ? h.back : push(h.back, before), NO_TEXTS, now)
}

/** A whole-text change that is its own step (accepting AI text, restoring an old version). Clears redo. */
export function recordStep(h: History, before: string, after: string): History {
  if (before === after) return new History(h.back, h.forward, null)
  return new History(push(h.back, before), NO_TEXTS, null)
}

/** Steps back from `current`; null when there is nothing to undo. */
export function undoStep(h: History, current: string): { history: History; text: string } | null {
  const text = h.back.top
  if (text === null) return null
  return { history: new History(drop(h.back), add(h.forward, current), null), text }
}

/** Steps forward from `current`; null when there is nothing to redo. */
export function redoStep(h: History, current: string): { history: History; text: string } | null {
  const text = h.forward.top
  if (text === null) return null
  return { history: new History(push(h.back, current), drop(h.forward), null), text }
}
