// The quit of the app: the first quit is held until the clean-up has ended. A quit asked for in the meantime (closing the
// window after menu Exit) does not cut the clean-up off by itself: the user is asked first, so the app can always be left.

export interface QuitDeps {
  /** app.quit(): runs the before-quit handler again. */
  quit: () => void
  /** Asks whether to leave before the clean-up has ended. The signal ends the question when the clean-up is done. */
  askQuitNow: (signal: AbortSignal) => Promise<boolean>
}

/** The body of before-quit. `cleanUp` runs once; its failure never holds the quit. */
export function quitGuard(deps: QuitDeps): (event: { preventDefault(): void }, cleanUp: () => Promise<unknown>) => void {
  let state: 'open' | 'cleaning' | 'leave' = 'open'
  let asking = false
  const ended = new AbortController()

  const leave = (): void => {
    if (state === 'leave') return
    state = 'leave'
    ended.abort()
    deps.quit()
  }
  const ask = async (): Promise<void> => {
    asking = true
    // A question that cannot be shown must not lock the user in.
    const now = await deps.askQuitNow(ended.signal).catch(() => true)
    asking = false
    if (now) leave()
  }

  return (event, cleanUp) => {
    if (state === 'leave') return
    event.preventDefault()
    if (state === 'cleaning') {
      if (!asking) void ask()
      return
    }
    state = 'cleaning'
    void (async () => cleanUp())().catch(() => undefined).then(leave)
  }
}
