/**
 * `now` with every part that is the same as in `old` taken from `old`, and `old` itself when nothing differs. For data as
 * JSON has it. A message from the computer makes all of a state anew; what is the same object as before is not drawn,
 * hashed or written again.
 */
export function keepSame<T>(old: T, now: T): T {
  if (old === now) return old
  if (!old || !now || typeof old !== 'object' || typeof now !== 'object' || Array.isArray(old) !== Array.isArray(now)) return now
  const before = old as Record<string, unknown>
  let after = now as Record<string, unknown>
  const keys = Object.keys(after)
  let same = keys.length === Object.keys(before).length
  for (const key of keys) {
    if (!Object.hasOwn(before, key)) {
      same = false
      continue
    }
    const part = keepSame(before[key], after[key])
    if (part !== before[key]) same = false
    if (part === after[key]) continue
    // (Copied before the first change: `now` stays as it is.)
    if (after === now) after = (Array.isArray(now) ? [...now] : { ...now }) as Record<string, unknown>
    after[key] = part
  }
  return same ? old : (after as T)
}
