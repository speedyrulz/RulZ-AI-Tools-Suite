// When each app was last started by the launcher, and how often. Pure: the main process keeps the file (main/usage.ts),
// the home page and the later jump list and tray menu use the same "most recent first" rule.

export interface UsageEntry {
  last: number
  count: number
}
/** By app id. */
export type Usage = Record<string, UsageEntry>

/** Sets an own entry even for a key such as `__proto__`, which a plain assignment would turn into a prototype change. */
function put(usage: Usage, id: string, entry: UsageEntry): void {
  Object.defineProperty(usage, id, { value: entry, enumerable: true, writable: true, configurable: true })
}

function own(usage: Usage, id: string): UsageEntry | undefined {
  return Object.prototype.hasOwnProperty.call(usage, id) ? usage[id] : undefined
}

/** What a usage.json holds, made safe. Never throws. */
export function cleanUsage(value: unknown, now: number): Usage {
  const result: Usage = {}
  if (!value || typeof value !== 'object' || Array.isArray(value)) return result
  for (const [id, raw] of Object.entries(value as Record<string, unknown>)) {
    if (!id || !raw || typeof raw !== 'object' || Array.isArray(raw)) continue
    const { last, count } = raw as Record<string, unknown>
    if (typeof last !== 'number' || !Number.isFinite(last) || last <= 0) continue
    if (typeof count !== 'number' || !Number.isFinite(count) || count < 1) continue
    // A time in the future (a hand-edited file, a clock that was wrong) must not pin an app to the top for ever.
    put(result, id, { last: Math.min(last, now), count: Math.floor(count) })
  }
  return result
}

/** A new record with one more start of `id` at `now` (the input is not changed). */
export function recordUse(usage: Usage, id: string, now: number): Usage {
  const result: Usage = {}
  for (const [key, entry] of Object.entries(usage)) put(result, key, { ...entry })
  const before = own(usage, id)
  put(result, id, { last: before ? Math.max(before.last, now) : now, count: (before?.count ?? 0) + 1 })
  return result
}

/** The file's record joined with the starts made while it could not be read: last = the later one, counts added. */
export function mergeUsage(file: Usage, memory: Usage): Usage {
  const result: Usage = {}
  for (const [key, entry] of Object.entries(file)) put(result, key, { ...entry })
  for (const [key, entry] of Object.entries(memory)) {
    const there = own(result, key)
    put(result, key, there ? { last: Math.max(there.last, entry.last), count: there.count + entry.count } : { ...entry })
  }
  return result
}

/** The ids that have a time, most recent first; equal times keep the order they came in. */
export function recentIds(entries: Iterable<readonly [id: string, last: number | null | undefined]>): string[] {
  const list: { id: string; last: number; i: number }[] = []
  let i = 0
  for (const [id, last] of entries) {
    if (typeof last === 'number' && Number.isFinite(last)) list.push({ id, last, i })
    i++
  }
  return list.sort((a, b) => b.last - a.last || a.i - b.i).map((x) => x.id)
}

/**
 * The recent order the home page holds still (see App.tsx): `held` is kept (the same array, so nothing redraws) when
 * the views' own order is the same, otherwise the new order is returned.
 */
export function holdRecent(held: readonly string[], views: readonly { app: { id: string }; lastUsed: number | null }[]): string[] {
  const next = recentIds(views.map((v) => [v.app.id, v.lastUsed] as const))
  return next.length === held.length && next.every((id, i) => id === held[i]) ? (held as string[]) : next
}
