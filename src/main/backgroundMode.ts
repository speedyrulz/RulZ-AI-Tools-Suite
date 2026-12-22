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

/** The part of a BrowserWindow that showAtStart uses (tests give their own). */
export interface StartWindow {
  show(): void
  focus(): void
  minimize(): void
  maximize(): void
  once(event: 'restore', listener: () => void): unknown
}

/**
 * Shows the main window once it is ready. In background mode it only goes on the taskbar, minimized and without focus.
 * A window saved as maximized is maximized when the user first brings it back: maximize() now would show it and take
 * the focus, and a window restored to its normal size would then save itself as not maximized.
 */
export function showAtStart(win: StartWindow, o: { background: boolean; maximized: boolean }): void {
  if (o.background) {
    if (o.maximized) win.once('restore', () => win.maximize())
    win.minimize()
    return
  }
  if (o.maximized) win.maximize()
  win.show()
  // The user types to search right after start.
  win.focus()
}

/** True when the data of a `second-instance` event says its sender was started in background mode. */
export function sentInBackground(data: unknown): boolean {
  return !!data && typeof data === 'object' && !Array.isArray(data) && (data as Record<string, unknown>).rulzBackground === true
}
