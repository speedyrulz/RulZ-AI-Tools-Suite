// RULZ_BACKGROUND: set by an AI coding agent's shell so a test run of the app does not pop up in front of the user's work.
// No electron import: tests can load this file.

/** True when RULZ_BACKGROUND is 1, true, yes or on (any case, spaces ignored). Unset or anything else: false. */
export function isBackgroundMode(env: Record<string, string | undefined> = process.env): boolean {
  return ['1', 'true', 'yes', 'on'].includes((env.RULZ_BACKGROUND ?? '').trim().toLowerCase())
}
