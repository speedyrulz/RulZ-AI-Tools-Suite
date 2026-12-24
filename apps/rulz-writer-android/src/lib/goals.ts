// Daily word goal and streak: pure functions, so they can be tested. Counting happens on the phone only.

/** The goals the owner can pick (0 = off). */
export const GOAL_CHOICES = [0, 250, 500, 1000] as const

/** Days of history kept (three years). The streak can't be longer than this. */
export const KEEP_DAYS = 1100

export interface DayEntry {
  /** Words counted that day. */
  words: number
  /** The goal that applied that day (0: none). Changing the goal later does not rewrite earlier days. */
  goal: number
}

export interface GoalData {
  /** Daily goal in words; 0 is off. */
  goal: number
  /** Per local calendar day, keyed "YYYY-MM-DD". */
  days: Record<string, DayEntry>
}

export const EMPTY_GOALS: GoalData = { goal: 0, days: {} }

const pad = (n: number): string => String(n).padStart(2, '0')

/** The local calendar day of a moment, as "YYYY-MM-DD". */
export function dayKey(at: number | Date): string {
  const d = typeof at === 'number' ? new Date(at) : at
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`
}

/** The day before a day key (calendar arithmetic in local time, so it is right across daylight saving changes). */
export function previousDay(key: string): string {
  const [y, m, d] = key.split('-').map(Number)
  return dayKey(new Date(y, m - 1, d - 1))
}

/** Words added by one saved scene: only growth counts; deleting words never takes any away. */
export function wordsAdded(before: number, after: number): number {
  return Math.max(0, after - before)
}

/** Keeps the last KEEP_DAYS days up to and including today; drops older and future-looking junk keys. */
export function trimDays(days: Record<string, DayEntry>, today: string): Record<string, DayEntry> {
  const keep = new Set<string>()
  let k = today
  for (let i = 0; i < KEEP_DAYS; i++) {
    keep.add(k)
    k = previousDay(k)
  }
  const out: Record<string, DayEntry> = {}
  for (const [key, e] of Object.entries(days)) if (keep.has(key)) out[key] = e
  return out
}

/** Adds counted words to today. Today's entry takes the current goal. Returns the same object when nothing changed. */
export function addWords(data: GoalData, words: number, now: number): GoalData {
  if (!Number.isFinite(words) || words <= 0) return data
  const today = dayKey(now)
  const was = data.days[today]
  const days = trimDays({ ...data.days, [today]: { words: (was?.words ?? 0) + Math.floor(words), goal: data.goal } }, today)
  return { ...data, days }
}

/** Sets the goal. Today takes it (so today's streak follows the goal on screen); earlier days keep theirs. */
export function setGoal(data: GoalData, goal: number, now: number): GoalData {
  const g = (GOAL_CHOICES as readonly number[]).includes(goal) ? goal : 0
  const today = dayKey(now)
  const was = data.days[today]
  const days = was ? { ...data.days, [today]: { ...was, goal: g } } : data.days
  return { goal: g, days: trimDays(days, today) }
}

/** Words counted today. */
export function wordsToday(data: GoalData, now: number): number {
  return data.days[dayKey(now)]?.words ?? 0
}

export function goalMet(e: DayEntry | undefined, fallbackGoal = 0): boolean {
  if (!e) return false
  const goal = e.goal > 0 ? e.goal : fallbackGoal
  return goal > 0 && e.words >= goal
}

/**
 * Consecutive days on which the goal was met, ending today, or yesterday while today's goal is not met yet.
 * Each day is judged with the goal that applied on it; today with the current goal.
 */
export function streak(data: GoalData, now: number): number {
  const today = dayKey(now)
  let key = today
  const t = data.days[today]
  if (!(t && data.goal > 0 && t.words >= data.goal)) key = previousDay(today)
  let n = 0
  for (let i = 0; i < KEEP_DAYS; i++) {
    const e = data.days[key]
    if (!goalMet(e)) break
    n++
    key = previousDay(key)
  }
  return n
}

/** Tidies what was read from Preferences: anything unusable is dropped. */
export function sanitizeGoals(raw: unknown, now: number): GoalData {
  if (!raw || typeof raw !== 'object') return EMPTY_GOALS
  const r = raw as { goal?: unknown; days?: unknown }
  const goal = typeof r.goal === 'number' && (GOAL_CHOICES as readonly number[]).includes(r.goal) ? r.goal : 0
  const days: Record<string, DayEntry> = {}
  if (r.days && typeof r.days === 'object') {
    for (const [k, v] of Object.entries(r.days as Record<string, unknown>)) {
      if (!/^\d{4}-\d{2}-\d{2}$/.test(k) || !v || typeof v !== 'object') continue
      const e = v as { words?: unknown; goal?: unknown }
      if (typeof e.words !== 'number' || !Number.isFinite(e.words) || e.words < 0) continue
      days[k] = { words: Math.floor(e.words), goal: typeof e.goal === 'number' && e.goal >= 0 ? e.goal : 0 }
    }
  }
  return { goal, days: trimDays(days, dayKey(now)) }
}

export interface SaveWatch {
  folder: string
  path: string
  /** The text being saved. */
  text: string
  /** The saved text before this save started. */
  before: string
  /** A replacement (accept, restore) was being saved: not typed words. */
  applying: boolean
}

/** What the buffer looked like, as far as counting goes. */
export interface WatchedBuffer {
  folder: string
  path: string
  savedText: string
  saving: string | null
}

/**
 * Compares the scene buffer before and after a state change. Returns the watch to keep (a save started or still in
 * flight), and the save that was answered ok, if any (to count).
 */
export function watchSave(
  prev: WatchedBuffer | null,
  prevApplying: boolean,
  next: WatchedBuffer | null,
  nextApplying: boolean,
  watch: SaveWatch | null
): { watch: SaveWatch | null; done: SaveWatch | null } {
  // A save started: remember what it was and whether a replacement was being saved.
  if (next && next.saving !== null && (!prev || prev.saving === null || prev.folder !== next.folder || prev.path !== next.path)) {
    return { watch: { folder: next.folder, path: next.path, text: next.saving, before: next.savedText, applying: nextApplying || prevApplying }, done: null }
  }
  if (!watch) return { watch: null, done: null }
  // Still saving the same file: keep an applying flag that was set at any point of the save.
  if (next && next.saving !== null && next.folder === watch.folder && next.path === watch.path) {
    return { watch: nextApplying && !watch.applying ? { ...watch, applying: true } : watch, done: null }
  }
  // The save ended. Counted only when the computer holds a new text of the owner's: the same file, nothing in flight, and
  // the saved text moved. That is the sent text, or the one of an earlier save whose answer was lost (the newer text is
  // sent again on top of it, and counted from there). A refused, lost or conflicting save leaves the saved text as it was.
  // (That earlier text is typed words also while a replacement is being saved: one that got no answer is taken back out.)
  const ended = !!next && next.saving === null && next.folder === watch.folder && next.path === watch.path && !!prev && prev.saving !== null
  if (!ended || (next.savedText !== watch.text && next.savedText === watch.before)) return { watch: null, done: null }
  return { watch: null, done: next.savedText === watch.text ? watch : { ...watch, text: next.savedText, applying: false } }
}
