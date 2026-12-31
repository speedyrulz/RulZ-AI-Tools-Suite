import { areaBox } from '@shared/geometry'
import { describe, expect, it } from 'vitest'
import { clampBox, clampCentre, fitRect, maxBox, MIN_BOX, nudgeStep, percentRect, shownMiddle, sizeFromCorner, toSource } from '@renderer/lib/stage'

const HD = { width: 1280, height: 720 }

describe('where the picture is on the stage', () => {
  it('has bars at the sides or above and below', () => {
    expect(fitRect(1000, 1000, 1280, 720)).toEqual({ x: 0, y: 218.75, w: 1000, h: 562.5 })
    expect(fitRect(1000, 500, 100, 100)).toEqual({ x: 250, y: 0, w: 500, h: 500 })
    expect(fitRect(0, 500, 100, 100)).toEqual({ x: 0, y: 0, w: 0, h: 0 })
  })
  it('finds the pixel of the source under the pointer at any size', () => {
    for (const scale of [0.31, 1, 2.75]) {
      const pic = { left: 40, top: 90, width: 1280 * scale, height: 720 * scale }
      const [x, y] = toSource(pic, 40 + 320 * scale, 90 + 540 * scale, HD)
      expect(x).toBeCloseTo(320, 6)
      expect(y).toBeCloseTo(540, 6)
    }
  })
  it('stays inside the picture when the pointer is on a bar', () => {
    const pic = { left: 100, top: 100, width: 640, height: 360 }
    expect(toSource(pic, 0, 0, HD)).toEqual([0, 0])
    expect(toSource(pic, 5000, 5000, HD)).toEqual([1280, 720])
    expect(toSource({ left: 0, top: 0, width: 0, height: 0 }, 5, 5, HD)).toEqual([0, 0])
  })
  it('tells a rectangle in shares', () => {
    expect(percentRect({ x: 320, y: 180, w: 640, h: 360 }, HD)).toEqual({ left: '25.0000%', top: '25.0000%', width: '50.0000%', height: '50.0000%' })
  })
})

describe('the size of a box', () => {
  it('ends where the height of a wide picture ends it', () => {
    expect(maxBox(HD)).toBe(1)
    const wide = { width: 2400, height: 600 }
    expect(maxBox(wide)).toBe(0.45)
    expect(areaBox(2400, 600, 1200, 300, maxBox(wide)).h).toBe(600)
  })
  it('stays between the smallest and the largest', () => {
    expect(clampBox(0, HD)).toBe(MIN_BOX)
    expect(clampBox(3, HD)).toBe(1)
    expect(clampBox(0.12345, HD)).toBe(0.123)
  })
  it('follows the corner around the middle of the box', () => {
    // A box of 0.25 is 320 x 180 pixels here, so its corner is 160 and 90 from the middle.
    expect(sizeFromCorner([640, 360], [800, 450], HD)).toBe(0.25)
    expect(sizeFromCorner([640, 360], [480, 270], HD)).toBe(0.25)
    expect(sizeFromCorner([640, 360], [640, 360], HD)).toBe(MIN_BOX)
    expect(sizeFromCorner([640, 360], [640, 540], HD)).toBe(0.5)
  })
})

describe('the middle of a box', () => {
  it('is where the box is really drawn', () => {
    expect(shownMiddle(HD, [0, 0], 0.25)).toEqual([160, 90])
    expect(clampCentre(HD, [1279, 719], 0.25)).toEqual([1120, 630])
    expect(clampCentre(HD, [600.4, 300.6], 0.25)).toEqual([600, 301])
  })
  it('moves in steps that suit the size of the picture', () => {
    expect(nudgeStep(HD, false)).toBe(3)
    expect(nudgeStep(HD, true)).toBe(30)
    expect(nudgeStep({ width: 200, height: 100 }, false)).toBe(1)
  })
})
