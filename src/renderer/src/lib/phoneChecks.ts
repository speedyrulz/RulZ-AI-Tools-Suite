// When the launcher looks up the newest Android releases on GitHub. Each lookup costs 2 to 3 of the 60 unauthenticated
// requests an hour (an answer of 304 counts too), so it only happens when a person could want fresh figures. The timing
// lives here, with everything it depends on passed in, so it can be tested without a window.

export const RECHECK_MS = 30 * 60_000
/** The main process keeps GitHub's answer for a minute, so asking again sooner changes nothing. */
export const MIN_GAP_MS = 60_000

export interface PhoneCheckDeps {
  /** The lookup itself. */
  lookup: () => void
  now: () => number
  /** Calls `fn` every `ms` until the page ends. */
  every: (fn: () => void, ms: number) => void
  /** Whether the page is hidden: the window sits in the tray. (Windows does not tell the page about a minimized or covered window.) */
  hidden: () => boolean
  /** `fn` runs each time the page becomes visible again. */
  onVisible: (fn: () => void) => void
  /** `fn` runs each time a refresh of the app list ends (Check for updates). */
  onRefreshed: (fn: () => void) => void
}

/**
 * Starts the rules: look up on first use; every 30 minutes, but not while hidden (the window can sit in the tray for
 * weeks); when the page becomes visible and the last lookup is 30 minutes old or older; and after a refresh of the app
 * list. A new apps array alone (a start, a stop, install progress) does not count. Never twice within a minute.
 */
export function startPhoneChecks(d: PhoneCheckDeps): void {
  let last = -Infinity
  const look = (): void => {
    if (d.now() - last < MIN_GAP_MS) return
    last = d.now()
    d.lookup()
  }
  look()
  d.every(() => {
    if (!d.hidden()) look()
  }, RECHECK_MS)
  d.onVisible(() => {
    if (d.now() - last >= RECHECK_MS) look()
  })
  d.onRefreshed(look)
}
