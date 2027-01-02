import { useCallback, useState, type CSSProperties, type RefCallback } from 'react'

/** How far below the visible part rows are made ahead, so scrolling and the Tab key find them there. */
const AHEAD = '800px'
/** scrollMargin is for lists that scroll in a box of their own. TypeScript's list of options does not have it yet. */
const NEAR: IntersectionObserverInit & { scrollMargin: string } = { rootMargin: AHEAD, scrollMargin: AHEAD }

/**
 * How many rows of a long list to render: `first`, then `step` more each time the end of them comes near the visible part.
 * Put an element with `rest` after the rows while `shown` is below `count`: it takes the room of the rows that are not there
 * (about `rowPx` each), so the scroll bar has its full length and the End key and a drag of the bar still reach the last row.
 */
export function useGrowOnScroll(
  count: number,
  first: number,
  step: number,
  rowPx: number
): { shown: number; rest: { ref: RefCallback<HTMLElement>; style: CSSProperties; 'aria-hidden': true }; showAtLeast: (rows: number) => void } {
  const [limit, setLimit] = useState(first)
  const showAtLeast = useCallback((rows: number) => setLimit((n) => Math.max(n, rows)), [])

  // A new row at the top of a list that is all there must not take the last row out, which may have the focus. Only for a few
  // new rows: a search that is cleared brings back thousands.
  const [before, setBefore] = useState(count)
  if (count !== before) {
    setBefore(count)
    if (before <= limit && count > limit && count - before < step) setLimit(count)
  }

  const ref = useCallback(
    (el: HTMLElement | null) => {
      if (!el) return
      const near = new IntersectionObserver((seen) => seen.some((s) => s.isIntersecting) && setLimit(limit + step), NEAR)
      near.observe(el)
      return () => near.disconnect()
    },
    // Watched anew after each step: the end may still be near.
    [limit, step]
  )

  const shown = Math.min(limit, count)
  // Without the anchor rule the browser would keep this element in place while rows are added above it, and scroll on to the end.
  return { shown, rest: { ref, style: { height: (count - shown) * rowPx, overflowAnchor: 'none' }, 'aria-hidden': true }, showAtLeast }
}
