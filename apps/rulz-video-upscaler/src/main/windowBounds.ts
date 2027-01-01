// Where a window opens. No electron import: the screens are passed in.
export interface Rect {
  x: number
  y: number
  width: number
  height: number
}

export interface Bounds {
  x?: number
  y?: number
  width: number
  height: number
  maximized: boolean
}

export const MIN_WIDTH = 1100
export const MIN_HEIGHT = 720
export const DEFAULT_BOUNDS: Bounds = { width: 1440, height: 900, maximized: false }

const isNumber = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)

/** Shows a new window. One that starts on the taskbar becomes as large as it was when the person brings it up; otherwise closing it would
 *  save that it is not maximized any more. */
export function showFirst(w: { show(): void; minimize(): void; maximize(): void; once(event: 'restore', run: () => void): unknown }, maximized: boolean, minimized: boolean): void {
  if (minimized) {
    if (maximized) w.once('restore', () => w.maximize())
    w.minimize()
  } else if (maximized) w.maximize()
  else w.show()
}

/** What was saved, checked: a window that would be on no screen opens in the middle instead. */
export function restoreBounds(saved: unknown, screens: readonly Rect[]): Bounds {
  if (!saved || typeof saved !== 'object') return { ...DEFAULT_BOUNDS }
  const { x, y, width, height, maximized } = saved as Record<string, unknown>
  if (!isNumber(width) || !isNumber(height)) return { ...DEFAULT_BOUNDS }
  const size = { width: Math.max(MIN_WIDTH, Math.round(width)), height: Math.max(MIN_HEIGHT, Math.round(height)), maximized: maximized === true }
  if (!isNumber(x) || !isNumber(y)) return size
  // enough of the title bar must be reachable
  const visible = screens.some((s) => x < s.x + s.width - 50 && x + size.width > s.x + 50 && y >= s.y - 10 && y < s.y + s.height - 50)
  return visible ? { x: Math.round(x), y: Math.round(y), ...size } : size
}
