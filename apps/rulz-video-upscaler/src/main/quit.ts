// The quit of the app: the first quit is held until the clean-up has ended, or until its time is up, so that the app can
// always be left.

/** The body of before-quit. `cleanUp` runs once; neither its failure nor a hang holds the quit for longer than `limitMs`. */
export function quitGuard(quit: () => void, limitMs = 40_000): (event: { preventDefault(): void }, cleanUp: () => Promise<unknown>) => void {
  let state: 'open' | 'cleaning' | 'leave' = 'open'
  const leave = (): void => {
    if (state === 'leave') return
    state = 'leave'
    quit()
  }
  return (event, cleanUp) => {
    if (state === 'leave') return
    event.preventDefault()
    if (state === 'cleaning') return
    state = 'cleaning'
    const limit = setTimeout(leave, limitMs)
    void (async () => cleanUp())()
      .catch(() => undefined)
      .then(() => {
        clearTimeout(limit)
        leave()
      })
  }
}
