import { describe, expect, it } from 'vitest'
import { clampWipe, panBy, placeOf, scaleOf, spotAt, spotTime, viewOfSpot, WHOLE, zoomAt, zoomTo, type View } from '@renderer/lib/compare'

const pane = { w: 960, h: 544 }
const media = { w: 1920, h: 1088 }
/** The share of the picture under a point of the pane. */
const under = (v: View, x: number, y: number): [number, number] => {
  const p = placeOf(v, pane, media)
  return [(x - p.left) / p.width, (y - p.top) / p.height]
}

describe('zoom and place', () => {
  it('shows the whole picture in the middle', () => {
    expect(placeOf(WHOLE, pane, media)).toEqual({ left: 0, top: 0, width: 960, height: 544 })
    expect(placeOf(WHOLE, { w: 1200, h: 544 }, media)).toEqual({ left: 120, top: 0, width: 960, height: 544 })
  })
  it('keeps the point under the pointer when the wheel turns', () => {
    let v = zoomAt(WHOLE, pane, media, 700, 200, 1.25)
    v = zoomAt(v, pane, media, 700, 200, 1.25)
    const [x, y] = under(v, 700, 200)
    expect(x).toBeCloseTo(700 / 960, 6)
    expect(y).toBeCloseTo(200 / 544, 6)
  })
  it('goes back to the whole picture and not further', () => {
    const v = zoomAt(zoomAt(WHOLE, pane, media, 700, 200, 1.25), pane, media, 100, 100, 0.2)
    expect(v).toEqual(WHOLE)
    expect(zoomAt(WHOLE, pane, media, 100, 100, 0.8)).toEqual(WHOLE)
  })
  it('never shows more than the edge of the picture', () => {
    const v = panBy(zoomTo(WHOLE, pane, media, 1), pane, media, 9999, 9999)
    expect(placeOf(v, pane, media)).toEqual({ left: 0, top: 0, width: 1920, height: 1088 })
    const other = placeOf(panBy(v, pane, media, -99999, -99999), pane, media)
    expect(other.left).toBeCloseTo(-960, 6)
    expect(other.top).toBeCloseTo(-544, 6)
  })
  it('moves with the pointer, pixel for pixel', () => {
    const v = zoomTo(WHOLE, pane, media, 2)
    const a = placeOf(v, pane, media)
    const b = placeOf(panBy(v, pane, media, 30, -20), pane, media)
    expect(b.left - a.left).toBeCloseTo(30, 6)
    expect(b.top - a.top).toBeCloseTo(-20, 6)
  })
  it('shows a small result at its real size on a large screen', () => {
    const small = { w: 480, h: 272 }
    const v = zoomTo(WHOLE, pane, small, 1)
    expect(placeOf(v, pane, small)).toEqual({ left: 240, top: 136, width: 480, height: 272 })
    // Zooming out from there stays, zooming in goes on from there.
    expect(scaleOf(zoomAt(v, pane, small, 480, 272, 0.8), pane, small)).toBe(1)
    expect(scaleOf(zoomAt(v, pane, small, 480, 272, 1.25), pane, small)).toBe(1.25)
  })
  it('has an end', () => {
    let v: View = WHOLE
    for (let i = 0; i < 40; i++) v = zoomAt(v, pane, media, 480, 272, 1.25)
    expect(scaleOf(v, pane, media)).toBe(8)
  })
  it('keeps the wipe line in the picture', () => {
    expect([clampWipe(-1), clampWipe(0.4), clampWipe(2)]).toEqual([0, 0.4, 1])
  })
})

describe('jumping to a box', () => {
  const spot = { name: 'Boat', width: 0.25, points: [[0.2, 0.2, 0.5], [0.4, 0.6, 0.5]] as [number, number, number][] }
  it('follows its points', () => {
    expect(spotAt(spot, 0)).toEqual([0.2, 0.5])
    expect(spotAt(spot, 0.3)[0]).toBeCloseTo(0.4, 6)
    expect(spotAt(spot, 1)).toEqual([0.6, 0.5])
    expect(spotAt({ ...spot, points: [] }, 0.5)).toEqual([0.5, 0.5])
  })
  it('goes to the time of the box when it is not in the picture now', () => {
    expect(spotTime(spot, 0.3)).toBe(0.3)
    expect(spotTime(spot, 0.9)).toBe(0.2)
    expect(spotTime({ ...spot, points: [[0, 0.5, 0.5]] }, 0.9)).toBe(0.9)
  })
  it('fills most of the pane with it', () => {
    const v = viewOfSpot(spot, 0.3, pane, media)
    expect(0.25 * media.w * scaleOf(v, pane, media)).toBeCloseTo(0.6 * pane.w, 6)
    expect(under(v, pane.w / 2, pane.h / 2)[0]).toBeCloseTo(0.4, 6)
  })
})
