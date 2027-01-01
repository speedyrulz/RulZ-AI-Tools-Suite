import { useCallback, useRef, type RefObject } from 'react'

/** For a button that can go away by itself. Give it the function as its ref: `had` is then true when the button had the focus
 *  as it went, so that the focus can be put on what took its place. */
export function useHadFocus(): { ref: (button: HTMLButtonElement | null) => void; had: RefObject<boolean> } {
  const had = useRef(false)
  const at = useRef<HTMLButtonElement | null>(null)
  // React calls it with null before it takes the button out of the page
  const ref = useCallback((button: HTMLButtonElement | null) => {
    if (button) at.current = button
    else had.current = document.activeElement === at.current
  }, [])
  return { ref, had }
}
