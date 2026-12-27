// Back and forward. Every entry remembers what the folder looked like when it was left, so Back can put it back.

import { samePath } from './breadcrumbs'

export interface HistoryEntry {
  path: string
  scrollTop: number
  selected: string[]
  focus: string | null
}

export interface History {
  entries: HistoryEntry[]
  index: number
}

export const MAX_HISTORY = 100

export function startHistory(path: string): History {
  return { entries: [{ path, scrollTop: 0, selected: [], focus: null }], index: 0 }
}

export function currentEntry(h: History): HistoryEntry {
  return h.entries[h.index] as HistoryEntry
}

export function canBack(h: History): boolean {
  return h.index > 0
}

export function canForward(h: History): boolean {
  return h.index < h.entries.length - 1
}

/** Remembers the state of the current folder before it is left. */
export function remember(h: History, patch: Partial<Omit<HistoryEntry, 'path'>>): History {
  const entries = h.entries.slice()
  entries[h.index] = { ...currentEntry(h), ...patch }
  return { entries, index: h.index }
}

/** Goes to a new folder: what lay ahead is dropped. The same folder again changes nothing. */
export function push(h: History, path: string): History {
  if (samePath(currentEntry(h).path, path)) return h
  let entries = h.entries.slice(0, h.index + 1)
  entries.push({ path, scrollTop: 0, selected: [], focus: null })
  if (entries.length > MAX_HISTORY) entries = entries.slice(entries.length - MAX_HISTORY)
  return { entries, index: entries.length - 1 }
}

export function back(h: History): History {
  return canBack(h) ? { entries: h.entries, index: h.index - 1 } : h
}

export function forward(h: History): History {
  return canForward(h) ? { entries: h.entries, index: h.index + 1 } : h
}

/** Straight to an entry, past those that could not be opened. */
export function goTo(h: History, index: number): History {
  return { entries: h.entries, index: Math.min(Math.max(index, 0), h.entries.length - 1) }
}

/** A folder has another path now: it and what is inside it can still be reached with Back and Forward. */
export function moved(h: History, from: string, to: string): History {
  const old = from.toLowerCase()
  const now = (path: string): string => (path.toLowerCase() === old || path.toLowerCase().startsWith(`${old}\\`) ? to + path.slice(from.length) : path)
  return {
    entries: h.entries.map((e) => ({ ...e, path: now(e.path), selected: e.selected.map(now), focus: e.focus === null ? null : now(e.focus) })),
    index: h.index
  }
}

/** Replaces the path of the current entry (the folder answered with its canonical name). */
export function rename(h: History, path: string): History {
  if (currentEntry(h).path === path) return h
  const entries = h.entries.slice()
  entries[h.index] = { ...currentEntry(h), path }
  return { entries, index: h.index }
}
