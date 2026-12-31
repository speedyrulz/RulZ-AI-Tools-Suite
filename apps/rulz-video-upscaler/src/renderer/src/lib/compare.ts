// The view of a comparison: one zoom and one place for both sides. The place is kept as shares of the picture, so it stays the
// same spot when the window or the layout changes.
import type { Spot } from '@shared/types'

export interface View {
  /** null: the whole picture fits. A number: pixels of the screen for one pixel of the result. */
  scale: number | null
  /** What is in the middle of the pane, as shares of the picture. */
  x: number
  y: number
}

export interface Pane {
  w: number
  h: number
}

export const WHOLE: View = { scale: null, x: 0.5, y: 0.5 }
const MAX_SCALE = 8

export const fitScale = (pane: Pane, media: Pane): number => (media.w > 0 && media.h > 0 ? Math.min(pane.w / media.w, pane.h / media.h) : 1)

/** Screen pixels for one pixel of the result. It can be smaller than what fits: a small result at 100 % on a large screen. */
export const scaleOf = (view: View, pane: Pane, media: Pane): number => {
  const fit = fitScale(pane, media)
  return view.scale === null ? fit : Math.min(view.scale, Math.max(MAX_SCALE, fit))
}

const middle = (at: number, shown: number, pane: number): number => {
  if (shown <= pane) return 0.5
  const edge = pane / 2 / shown
  return Math.min(Math.max(at, edge), 1 - edge)
}

/** The view with its place inside the picture. Back to null when it is what fits. */
export function tidy(view: View, pane: Pane, media: Pane): View {
  const scale = scaleOf(view, pane, media)
  if (view.scale === null || Math.abs(scale / fitScale(pane, media) - 1) < 0.0001) return WHOLE
  return { scale, x: middle(view.x, media.w * scale, pane.w), y: middle(view.y, media.h * scale, pane.h) }
}

/** Where the picture is drawn inside its pane. */
export function placeOf(view: View, pane: Pane, media: Pane): { left: number; top: number; width: number; height: number } {
  const v = tidy(view, pane, media)
  const scale = scaleOf(v, pane, media)
  const width = media.w * scale
  const height = media.h * scale
  return { left: pane.w / 2 - v.x * width, top: pane.h / 2 - v.y * height, width, height }
}

/** Zooms so that the point under the pointer stays where it is, and not further out than what fits. (px, py): the pointer inside
 *  the pane. */
export function zoomAt(view: View, pane: Pane, media: Pane, px: number, py: number, factor: number): View {
  const now = placeOf(view, pane, media)
  const x = (px - now.left) / now.width
  const y = (py - now.top) / now.height
  const old = scaleOf(view, pane, media)
  const scale = Math.max(Math.min(fitScale(pane, media), old), Math.min(old * factor, Math.max(MAX_SCALE, old)))
  const w = media.w * scale
  const h = media.h * scale
  return tidy({ scale, x: x - (px - pane.w / 2) / w, y: y - (py - pane.h / 2) / h }, pane, media)
}

export const zoomTo = (view: View, pane: Pane, media: Pane, scale: number): View => tidy({ ...view, scale }, pane, media)

/** Moves the picture with the pointer. */
export function panBy(view: View, pane: Pane, media: Pane, dx: number, dy: number): View {
  const scale = scaleOf(view, pane, media)
  return tidy({ ...view, x: view.x - dx / (media.w * scale), y: view.y - dy / (media.h * scale) }, pane, media)
}

/** Where a box is at a share of the time: on the line between its points, held before the first and after the last. */
export function spotAt(spot: Spot, time: number): [number, number] {
  const points = spot.points
  const first = points[0]
  const last = points[points.length - 1]
  if (!first || !last) return [0.5, 0.5]
  if (time <= first[0]) return [first[1], first[2]]
  if (time >= last[0]) return [last[1], last[2]]
  const later = points.findIndex((p) => p[0] >= time)
  const a = points[later - 1] ?? first
  const b = points[later] ?? last
  const share = b[0] > a[0] ? (time - a[0]) / (b[0] - a[0]) : 0
  return [a[1] + (b[1] - a[1]) * share, a[2] + (b[2] - a[2]) * share]
}

/** The time to look at a box: now, or the start of its own shot when it is not in the picture now. */
export function spotTime(spot: Spot, time: number): number {
  const first = spot.points[0]?.[0] ?? 0
  const last = spot.points[spot.points.length - 1]?.[0] ?? 1
  return last > first && (time < first || time > last) ? first : time
}

/** Close enough that the box fills about 60 % of the pane's width. */
export function viewOfSpot(spot: Spot, time: number, pane: Pane, media: Pane): View {
  const [x, y] = spotAt(spot, time)
  const width = Math.max(spot.width, 0.02) * media.w
  return tidy({ scale: Math.min((0.6 * pane.w) / width, (0.9 * pane.h) / ((width * 9) / 16), MAX_SCALE), x, y }, pane, media)
}

export const clampWipe = (share: number): number => Math.min(Math.max(share, 0), 1)
