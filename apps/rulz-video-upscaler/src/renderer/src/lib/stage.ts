// Between the screen and the source: where the picture sits on the stage, and which pixel of the source is under the pointer.
import { areaBox, type Rect } from '@shared/geometry'

/** The largest rectangle with the source's shape inside the view, in the middle. */
export function fitRect(viewW: number, viewH: number, srcW: number, srcH: number): Rect {
  if (viewW <= 0 || viewH <= 0 || srcW <= 0 || srcH <= 0) return { x: 0, y: 0, w: 0, h: 0 }
  const scale = Math.min(viewW / srcW, viewH / srcH)
  const w = srcW * scale
  const h = srcH * scale
  return { x: (viewW - w) / 2, y: (viewH - h) / 2, w, h }
}

export interface Size {
  width: number
  height: number
}

/** The pixel of the source under a point of the screen. `pic`: where the picture is on the screen. Kept inside the picture. */
export function toSource(pic: { left: number; top: number; width: number; height: number }, clientX: number, clientY: number, src: Size): [number, number] {
  const share = (at: number, from: number, length: number): number => (length > 0 ? Math.min(Math.max((at - from) / length, 0), 1) : 0)
  return [share(clientX, pic.left, pic.width) * src.width, share(clientY, pic.top, pic.height) * src.height]
}

/** A rectangle of the source as CSS shares of the picture, so it is right at any size of the window. */
export function percentRect(rect: Rect, src: Size): { left: string; top: string; width: string; height: string } {
  const pct = (value: number, of: number): string => `${((value / of) * 100).toFixed(4)}%`
  return { left: pct(rect.x, src.width), top: pct(rect.y, src.height), width: pct(rect.w, src.width), height: pct(rect.h, src.height) }
}

export const MIN_BOX = 0.05

/** The widest a box can get: in a very wide picture its height ends it before its width does. */
export function maxBox(src: Size): number {
  return Math.min(1, Math.max(MIN_BOX, Math.ceil(((src.height * 16) / 9 / src.width) * 100) / 100))
}

export const clampBox = (size: number, src: Size): number => Math.min(Math.max(Math.round(size * 1000) / 1000, MIN_BOX), maxBox(src))

/** The size a box gets when one of its corners is pulled to this point. It grows and shrinks around its middle, so a box that
 *  follows something stays where it was placed on every frame. */
export function sizeFromCorner(middle: [number, number], at: [number, number], src: Size): number {
  const half = Math.max(Math.abs(at[0] - middle[0]), (Math.abs(at[1] - middle[1]) * 16) / 9)
  return clampBox((2 * half) / src.width, src)
}

/** The middle of the box as it is drawn: areaBox pushes a box that would stick out back into the picture. */
export function shownMiddle(src: Size, centre: [number, number], size: number): [number, number] {
  const r = areaBox(src.width, src.height, centre[0], centre[1], size)
  return [r.x + r.w / 2, r.y + r.h / 2]
}

/** A centre that keeps the whole box inside the picture, in whole pixels. */
export function clampCentre(src: Size, centre: [number, number], size: number): [number, number] {
  const [x, y] = shownMiddle(src, centre, size)
  return [Math.round(x), Math.round(y)]
}

/** How far one press of an arrow key moves a box, in pixels of the source. */
export const nudgeStep = (src: Size, far: boolean): number => Math.max(1, Math.round(src.width / 480)) * (far ? 10 : 1)
