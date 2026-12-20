// Undo and redo history for one open file: pure functions, so they can be tested. The history lives in memory only.
// Each step holds a whole text (scenes are a few thousand words, and at most HISTORY_MAX steps are kept).

/** The most steps kept; the oldest is dropped past this. */
export const HISTORY_MAX = 100
/** Typing within this long of the last keystroke joins the same undo step. */
export const GROUP_MS = 1000

export interface History {
  /** Texts to go back to, oldest first (the last is what undo restores). */
  past: string[]
  /** Texts to go forward to (the last is what redo restores). */
  future: string[]
  /** When the last typing edit happened; null when the next edit must start a new step. */
  typedAt: number | null
}

export const emptyHistory: History = { past: [], future: [], typedAt: null }

export const canUndo = (h: History): boolean => h.past.length > 0
export const canRedo = (h: History): boolean => h.future.length > 0

function push(past: string[], text: string): string[] {
  const next = [...past, text]
  return next.length > HISTORY_MAX ? next.slice(next.length - HISTORY_MAX) : next
}

/** Typing: `before` became `after` at time `now`. Joins the open step unless there was a pause. Clears redo. */
export function recordTyping(h: History, before: string, after: string, now: number): History {
  if (before === after) return h
  const joined = h.typedAt !== null && now - h.typedAt < GROUP_MS && h.past.length > 0
  return { past: joined ? h.past : push(h.past, before), future: [], typedAt: now }
}

/** A whole-text change that is its own step (accepting AI text, restoring an old version). Clears redo. */
export function recordStep(h: History, before: string, after: string): History {
  if (before === after) return { ...h, typedAt: null }
  return { past: push(h.past, before), future: [], typedAt: null }
}

/** Steps back from `current`; null when there is nothing to undo. */
export function undoStep(h: History, current: string): { history: History; text: string } | null {
  if (h.past.length === 0) return null
  const text = h.past[h.past.length - 1]
  return { history: { past: h.past.slice(0, -1), future: [...h.future, current], typedAt: null }, text }
}

/** Steps forward from `current`; null when there is nothing to redo. */
export function redoStep(h: History, current: string): { history: History; text: string } | null {
  if (h.future.length === 0) return null
  const text = h.future[h.future.length - 1]
  return { history: { past: push(h.past, current), future: h.future.slice(0, -1), typedAt: null }, text }
}
