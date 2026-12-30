// RULZ_BACKGROUND: set by an AI coding agent's shell so a test run of the app does not pop up in front of the user's work.
// No electron import: tests can load this file.

/** True when RULZ_BACKGROUND is 1, true, yes or on (any case, spaces ignored). Unset or anything else: false. */
export function isBackgroundMode(env: Record<string, string | undefined> = process.env): boolean {
  return ['1', 'true', 'yes', 'on'].includes((env.RULZ_BACKGROUND ?? '').trim().toLowerCase())
}

/**
 * The data a copy of the app hands to the single-instance lock: whether it was started in background mode. The RUNNING
 * copy decides from this (the sender's wish), never from its own environment.
 */
export function backgroundLockData(env: Record<string, string | undefined> = process.env): { rulzBackground: boolean } {
  return { rulzBackground: isBackgroundMode(env) }
}

/** True when the data of a `second-instance` event says its sender was started in background mode. */
export function sentInBackground(data: unknown): boolean {
  return !!data && typeof data === 'object' && !Array.isArray(data) && (data as Record<string, unknown>).rulzBackground === true
}
