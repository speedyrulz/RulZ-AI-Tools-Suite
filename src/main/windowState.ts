import type { WindowState } from '@shared/types'

// No runtime import of electron here: the screens and the window come in as arguments, so tests can load this file.

export const DEFAULT_WIDTH = 1400
export const DEFAULT_HEIGHT = 900
export const MIN_WIDTH = 1000
export const MIN_HEIGHT = 640
/** The strip along the top of the window (the custom title bar) that the user grabs to move it. */
export const TITLE_STRIP_HEIGHT = 48
/** The smallest part of that strip that must be on a screen for the saved place to count as reachable. */
export const MIN_VISIBLE_WIDTH = 120
export const MIN_VISIBLE_HEIGHT = 24

const MAX_COORD = 1_000_000
const MAX_SIZE = 100_000

export interface Rect {
  x: number
  y: number
  width: number
  height: number
}

export interface StartBounds {
  x?: number
  y?: number
  width: number
  height: number
  maximized: boolean
}

function isFiniteNumber(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v)
}

/** A clean window state, or undefined when the value is not one (a hand-edited settings.json may hold anything). */
export function cleanWindowState(value: unknown): WindowState | undefined {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined
  const v = value as Record<string, unknown>
  if (!isFiniteNumber(v.x) || !isFiniteNumber(v.y) || !isFiniteNumber(v.width) || !isFiniteNumber(v.height)) return undefined
  const x = Math.round(v.x)
  const y = Math.round(v.y)
  const width = Math.round(v.width)
  const height = Math.round(v.height)
  if (Math.abs(x) > MAX_COORD || Math.abs(y) > MAX_COORD) return undefined
  if (width < 1 || width > MAX_SIZE || height < 1 || height > MAX_SIZE) return undefined
  return {
    x,
    y,
    width: Math.max(width, MIN_WIDTH),
    height: Math.max(height, MIN_HEIGHT),
    maximized: v.maximized === true
  }
}

function stripOnScreen(s: WindowState, workAreas: Rect[]): boolean {
  return workAreas.some((a) => {
    const w = Math.min(s.x + s.width, a.x + a.width) - Math.max(s.x, a.x)
    const h = Math.min(s.y + TITLE_STRIP_HEIGHT, a.y + a.height) - Math.max(s.y, a.y)
    return w >= MIN_VISIBLE_WIDTH && h >= MIN_VISIBLE_HEIGHT
  })
}

/** Where the window opens: the saved place while its title strip is still on a screen, else the default, centred. */
export function startBounds(saved: unknown, workAreas: Rect[]): StartBounds {
  const fallback: StartBounds = { width: DEFAULT_WIDTH, height: DEFAULT_HEIGHT, maximized: false }
  const s = cleanWindowState(saved)
  if (!s || !Array.isArray(workAreas) || workAreas.length === 0) return fallback
  if (!stripOnScreen(s, workAreas)) return fallback
  return { x: s.x, y: s.y, width: s.width, height: s.height, maximized: s.maximized }
}

/** The few BrowserWindow methods the tracker uses. */
export interface TrackedWindow {
  on(event: 'resize' | 'move' | 'maximize' | 'unmaximize', listener: () => void): unknown
  on(event: 'close', listener: (e: { defaultPrevented: boolean }) => void): unknown
  getNormalBounds(): { x: number; y: number; width: number; height: number }
  isMaximized(): boolean
  isMinimized(): boolean
  isFullScreen(): boolean
  isDestroyed(): boolean
}

function same(a: WindowState | undefined, b: WindowState): boolean {
  return !!a && a.x === b.x && a.y === b.y && a.width === b.width && a.height === b.height && a.maximized === b.maximized
}

/**
 * Saves the window's size, place and maximized state a short while after each change, and at once when it closes.
 * Never prevents the close, and a failed save is swallowed.
 */
export function trackWindowState(
  win: TrackedWindow,
  save: (state: WindowState) => Promise<unknown>,
  delayMs = 500
): { flush(): Promise<void> } {
  let timer: ReturnType<typeof setTimeout> | null = null
  let lastCaptured: WindowState | undefined
  let lastSaved: WindowState | undefined
  let pending: Promise<void> = Promise.resolve()

  const doSave = (state: WindowState): void => {
    if (same(lastSaved, state)) return
    lastSaved = state
    let p: Promise<unknown>
    try {
      p = Promise.resolve(save(state))
    } catch (e) {
      p = Promise.reject(e)
    }
    const done = p.then(
      () => undefined,
      () => undefined
    )
    pending = pending.then(() => done)
  }

  /** The window's state now, or undefined while it is destroyed, minimized (Windows says -32000) or full screen. */
  const capture = (): WindowState | undefined => {
    try {
      if (win.isDestroyed() || win.isMinimized() || win.isFullScreen()) return undefined
      const b = win.getNormalBounds()
      const s = cleanWindowState({ x: b.x, y: b.y, width: b.width, height: b.height, maximized: win.isMaximized() })
      if (s) lastCaptured = s
      return s
    } catch {
      return undefined
    }
  }

  const clear = (): boolean => {
    if (!timer) return false
    clearTimeout(timer)
    timer = null
    return true
  }

  const schedule = (): void => {
    clear()
    timer = setTimeout(() => {
      timer = null
      const s = capture()
      if (s) doSave(s)
    }, delayMs)
  }

  for (const ev of ['resize', 'move', 'maximize', 'unmaximize'] as const) win.on(ev, schedule)

  win.on('close', (e) => {
    // Another listener (the quit confirmation) kept the window open: it is not closing.
    if (e.defaultPrevented) return
    clear()
    const s = capture() ?? (win.isDestroyed() ? undefined : lastCaptured)
    if (s) doSave(s)
  })

  return {
    async flush(): Promise<void> {
      if (clear()) {
        const s = capture()
        if (s) doSave(s)
      }
      await pending
    }
  }
}
