import { scaleOf } from './zoom'

/** The mouse events the chart code reads a position from. */
const EVENTS = [
  'click', 'dblclick', 'contextmenu', 'wheel', 'mousewheel',
  'mousedown', 'mousemove', 'mouseup', 'mouseout',
  'pointerdown', 'pointermove', 'pointerup', 'pointerout',
]

/**
 * Where the mouse is inside an element, in the element's own pixels: the distance on the screen from its edge, divided
 * by how many screen pixels one of its own takes, less its border.
 */
export function ownPoint(client: number, edge: number, scale: number, border = 0): number {
  return (client - edge) / (scale > 0 ? scale : 1) - border
}

/**
 * Under a page size the browser gives a mouse event's offsetX and offsetY in screen pixels, and the chart code reads
 * them as the chart's own, which are bigger: the line under the mouse and the tooltip land to the left of it and above
 * it, further the smaller the page. This puts the right numbers on the event before the chart code sees it. At 100%
 * the event is left alone. Returns the function that takes the listeners away again.
 */
export function fixChartPointer(host: HTMLElement): () => void {
  const fix = (e: Event) => {
    const m = e as MouseEvent
    const t = e.target
    if (!(t instanceof HTMLElement) || !host.contains(t) || typeof m.clientX !== 'number') return
    const scale = scaleOf(host)
    if (Math.abs(scale - 1) < 0.001) return
    const r = t.getBoundingClientRect()
    try {
      Object.defineProperty(m, 'offsetX', { configurable: true, value: ownPoint(m.clientX, r.left, scale, t.clientLeft) })
      Object.defineProperty(m, 'offsetY', { configurable: true, value: ownPoint(m.clientY, r.top, scale, t.clientTop) })
    } catch {
      // an event that cannot be written to keeps the browser's numbers
    }
  }
  const opt = { capture: true, passive: true }
  for (const name of EVENTS) host.addEventListener(name, fix, opt)
  return () => {
    for (const name of EVENTS) host.removeEventListener(name, fix, opt)
  }
}
