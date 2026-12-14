// Runs an async handler for a stream of values one at a time, always for the newest value: while one run is going, only
// the latest value that arrives is kept (older ones are dropped, they are superseded), and it runs when the current one
// ends. So a slow run can never apply an older value after a newer one.

export function latestOnly<T>(
  handler: (value: T) => Promise<void>,
  onError: (e: unknown) => void = () => undefined,
  /** When a value replaces one that was waiting: the value to keep (default: the newer one). */
  merge: (older: T, newer: T) => T = (_older, newer) => newer
): (value: T) => void {
  let running = false
  let hasPending = false
  let pending: T | undefined
  return (value) => {
    pending = hasPending ? merge(pending as T, value) : value
    hasPending = true
    if (running) return
    running = true
    void (async () => {
      try {
        while (hasPending) {
          const next = pending as T
          pending = undefined
          hasPending = false
          try {
            await handler(next)
          } catch (e) {
            onError(e)
          }
        }
      } finally {
        running = false
      }
    })()
  }
}
