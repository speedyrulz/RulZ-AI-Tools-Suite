// The page size: the new UI drawn smaller than the browser's own zoom gives it, for a large monitor. Kept per browser
// (`rulz.zoom`, a percentage) and set on the page's root with the browser's `zoom`, which acts like the browser zoom:
// the layout still fills the window. The window's own width does not change with it, so the narrow-window layouts
// (the phone's bar, the folded rail) come at the same window width as before. Until a size is chosen the page is
// drawn at ZOOM_DEFAULT (90% since 4.142.0; it was 100%), and the key is kept only for another size. The range is the
// RulZ Design Guide's, 75 to 110 (since 4.150.0; it was 50 to 100): a smaller size kept from before reads as 75.
export const ZOOM_KEY = 'rulz.zoom'
export const ZOOM_MIN = 75
export const ZOOM_MAX = 110
/** The size the page is drawn at without a zoom style. */
export const ZOOM_NONE = 100
export const ZOOM_STEP = 5
export const ZOOM_DEFAULT = 90

interface Store { getItem(k: string): string | null; setItem(k: string, v: string): void; removeItem?(k: string): void }

const store = (given?: Store | null): Store | null => given ?? (typeof localStorage === 'undefined' ? null : localStorage)

/** A percentage inside the range, on a step; the default for anything that is no number. */
export function cleanZoom(v: unknown): number {
  const n = typeof v === 'number' ? v : typeof v === 'string' && v.trim() !== '' ? Number(v) : NaN
  if (!Number.isFinite(n)) return ZOOM_DEFAULT
  return Math.max(ZOOM_MIN, Math.min(ZOOM_MAX, Math.round(n / ZOOM_STEP) * ZOOM_STEP))
}

export function readZoom(given?: Store | null): number {
  try {
    return cleanZoom(store(given)?.getItem(ZOOM_KEY))
  } catch {
    return ZOOM_DEFAULT
  }
}

export function writeZoom(percent: number, given?: Store | null): void {
  try {
    const s = store(given)
    const p = cleanZoom(percent)
    if (p === ZOOM_DEFAULT && s?.removeItem) s.removeItem(ZOOM_KEY)
    else s?.setItem(ZOOM_KEY, String(p))
  } catch {
    /* storage can be blocked; the size still applies for this page */
  }
}

/**
 * The focus ring's width at a page size ('' at 100 and above, where the sheets' own 2 px stands: at 105 and 110 it
 * draws over 2 screen pixels). A browser draws an outline in whole screen pixels and rounds down, so the 2 px ring was
 * one pixel thick at every size under 100: the width grows as the page shrinks (a hair over 2 px on the screen, so the
 * rounding lands on 2).
 */
export function ringWidth(percent: number): string {
  const p = cleanZoom(percent)
  return p >= ZOOM_NONE ? '' : `${(205 / p).toFixed(3)}px`
}

/** Draw the page at this size (100 takes the style away again). index.html does the same before the first paint. */
export function applyZoom(percent: number): void {
  const p = cleanZoom(percent)
  const style = document.documentElement.style as CSSStyleDeclaration & { zoom?: string }
  style.zoom = p === ZOOM_NONE ? '' : String(p / 100)
  const ring = ringWidth(p)
  if (ring) style.setProperty('--rz-ring', ring)
  else style.removeProperty('--rz-ring')
  // the pages that measure the window re-measure (the Train page's summary, a list's fold)
  if (typeof window !== 'undefined') window.dispatchEvent(new Event('resize'))
}

/**
 * How many screen pixels one of the element's own pixels takes now (1 without a page size). getBoundingClientRect
 * answers in screen pixels and a style value is in the element's own, so a measured distance written back into a style
 * is divided by this.
 */
export function scaleOf(el: HTMLElement): number {
  const own = el.offsetWidth
  const seen = el.getBoundingClientRect().width
  return own > 0 && seen > 0 ? seen / own : 1
}
