/**
 * Whether an answer from `at` (epoch ms) may still be used. Never one from the future: the PC's clock was put back since,
 * and the answer would otherwise stay "new" until the clock has caught up, which can be days or years.
 */
export function isFresh(at: number, ttlMs: number, now = Date.now()): boolean {
  const age = now - at
  return age >= 0 && age < ttlMs
}
