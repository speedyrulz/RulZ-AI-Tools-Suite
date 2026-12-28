import { useEffect, useLayoutEffect, useRef, useState, type RefObject } from 'react'
import { nextStep, olderFrom, openFrom, shownFrom } from '../lib/messageWindow'

const toBottom = (el: HTMLElement): void => {
  el.scrollTop = el.scrollHeight
}

/**
 * From which item on a long list with its newest item at the end is rendered: the newest ones at once, then the older ones
 * in short steps (lib/messageWindow.ts). It starts afresh only when the component is mounted again, so give that a `key`.
 */
export function useGrowBack(
  count: number,
  scroller: RefObject<HTMLElement | null>,
  /** True while the view follows the end. */
  pinned: RefObject<boolean>,
  /** Goes to the end of the view. */
  toEnd: (el: HTMLElement) => void = toBottom
): number {
  const [from, setFrom] = useState(() => openFrom(count))
  const start = shownFrom(from, count)
  const last = useRef<{ start: number; height: number } | null>(null)

  const step = useRef(2)
  const began = useRef(0)

  // One short step at a time, so a click or a streamed token in between is handled first. Not a transition: every token
  // would throw away the one being rendered, and after 5 s React would do all the rest in one go.
  useEffect(() => {
    if (began.current) step.current = nextStep(step.current, performance.now() - began.current)
    if (start === 0) return
    const t = setTimeout(() => {
      began.current = performance.now()
      setFrom(olderFrom(start, step.current))
      // The first step waits until the newest items are on the screen.
    }, began.current ? 0 : 100)
    return () => clearTimeout(t)
  }, [start])

  // Older items were added above. The browser keeps what is on screen in place, except at the very top. Every render
  // until the whole list is there: a reply may be growing at the other end meanwhile.
  useLayoutEffect(() => {
    const el = scroller.current
    const before = last.current
    if (!el || before?.start === 0) return
    if (before && before.start !== start) {
      if (pinned.current) toEnd(el)
      else if (el.scrollTop === 0) el.scrollTop = el.scrollHeight - before.height
    }
    last.current = { start, height: el.scrollHeight }
  })

  return start
}
