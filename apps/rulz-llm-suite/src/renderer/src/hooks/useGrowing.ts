import { startTransition, useEffect, useState } from 'react'

/**
 * How many rows of a list of `count` to render: `first` at once, then `step` more at a time in the background until all
 * are there. A long list shows at once this way, and a click in between is handled first.
 */
export function useGrowing(count: number, first: number, step: number): number {
  const [shown, setShown] = useState(first)
  useEffect(() => {
    if (shown < count) startTransition(() => setShown(shown + step))
    // All there: from now on without a limit, or a new row at the top would take the last one out for a moment.
    else if (shown !== Infinity) setShown(Infinity)
  }, [shown, count, step])
  return Math.min(shown, count)
}
