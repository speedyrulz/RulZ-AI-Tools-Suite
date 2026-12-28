/**
 * For output that comes one line at a time, at times hundreds in a burst: the lines are kept for up to `ms` and handed over
 * together, so a window draws them once and not once per line.
 */
export function lineBatch<T>(apply: (lines: T[]) => void, ms = 100): { push: (line: T) => void; clear: () => void } {
  let waiting: T[] = []
  let timer: ReturnType<typeof setTimeout> | undefined
  const take = (): T[] => {
    const lines = waiting
    clearTimeout(timer)
    timer = undefined
    waiting = []
    return lines
  }
  return {
    push: (line) => {
      waiting.push(line)
      timer ??= setTimeout(() => apply(take()), ms)
    },
    /** Drops the lines still waiting: the log was emptied, or nobody shows it any more. */
    clear: () => void take()
  }
}

/** Whether a log that was read again is still the one shown. */
export const sameLines = (a: readonly string[], b: readonly string[]): boolean => a.length === b.length && a.every((l, i) => l === b[i])
