import { useRef, type MouseEvent, type PointerEvent } from 'react'

/**
 * Handlers for a press that is held for `ms` (without the finger moving or scrolling): calls `onLong` once, and the tap that
 * ends the press is not also counted as a click. The phone's own long-press menu (contextmenu) counts as a long press too.
 */
export function useLongPress(onLong: () => void, ms = 500) {
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const origin = useRef<{ x: number; y: number } | null>(null)
  const fired = useRef(false)
  const cancel = (): void => {
    if (timer.current) clearTimeout(timer.current)
    timer.current = null
  }
  return {
    onPointerDown: (e: PointerEvent) => {
      fired.current = false
      origin.current = { x: e.clientX, y: e.clientY }
      cancel()
      timer.current = setTimeout(() => {
        timer.current = null
        fired.current = true
        onLong()
      }, ms)
    },
    onPointerMove: (e: PointerEvent) => {
      const o = origin.current
      if (o && Math.hypot(e.clientX - o.x, e.clientY - o.y) > 10) cancel()
    },
    onPointerUp: cancel,
    onPointerCancel: cancel,
    onPointerLeave: cancel,
    onContextMenu: (e: MouseEvent) => {
      e.preventDefault()
      cancel()
      if (!fired.current) {
        fired.current = true
        onLong()
      }
    },
    /** Swallows the click that follows a long press. */
    onClickCapture: (e: MouseEvent) => {
      if (fired.current) {
        e.preventDefault()
        e.stopPropagation()
        fired.current = false
      }
    }
  }
}
