// RULZ_BACKGROUND: set by an AI coding agent's shell so a test run of the app does not pop up in front of the user's work.
// No electron import: tests can load this file.

/** True when RULZ_BACKGROUND is 1, true, yes or on (any case, spaces ignored). Unset or anything else: false. */
export function isBackgroundMode(env: Record<string, string | undefined> = process.env): boolean {
  return ['1', 'true', 'yes', 'on'].includes((env.RULZ_BACKGROUND ?? '').trim().toLowerCase())
}

/**
 * The data a copy of the app hands to the single-instance lock: whether it was started in background mode, or minimized by
 * the command line. The RUNNING copy decides from this (the sender's wish), never from its own environment.
 */
export function backgroundLockData(env: Record<string, string | undefined> = process.env, argv: readonly string[] = process.argv): { rulzBackground: boolean; minimized: boolean } {
  return { rulzBackground: isBackgroundMode(env), minimized: isMinimized(argv) }
}

/** The command line starts the app with this: on the taskbar, not in front of the person's work. */
export const MINIMIZED = '--minimized'
export const isMinimized = (argv: readonly string[]): boolean => argv.includes(MINIMIZED)

const says = (data: unknown, what: 'rulzBackground' | 'minimized'): boolean => !!data && typeof data === 'object' && !Array.isArray(data) && (data as Record<string, unknown>)[what] === true

/** True when the data of a `second-instance` event says its sender was started in background mode. */
export const sentInBackground = (data: unknown): boolean => says(data, 'rulzBackground')
/** The same for a sender that was to start minimized. */
export const sentMinimized = (data: unknown): boolean => says(data, 'minimized')
