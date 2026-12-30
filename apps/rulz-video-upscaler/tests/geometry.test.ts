import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { areaBox, centreAt, cleanCuts, HDR_LONGEST, madeSize, renderSize } from '@shared/geometry'
import type { SizeId } from '@shared/types'

// The same answers check the engine (engine/tests/test_geometry.py): the window has to show what a render will do.
interface Known {
  areaBox: { w: number; h: number; cx: number; cy: number; size: number; box: [number, number, number, number] }[]
  renderSize: { w: number; h: number; size: SizeId; made: [number, number] }[]
  madeSize: { w: number; h: number; size: SizeId; made: [number, number] }[]
  cleanCuts: { cuts: number[]; frames: number; kept: number[] }[]
  centreAt: { keys: Record<string, [number, number]>; moves: boolean; frame: number; shot: [number, number]; centre: [number, number] }[]
}
const known = JSON.parse(readFileSync(join(__dirname, 'fixtures', 'geometry.json'), 'utf8')) as Known

describe('the arithmetic the window shares with the engine', () => {
  it.each(known.areaBox)('box of $size at $cx, $cy in $w x $h', ({ w, h, cx, cy, size, box }) => {
    const made = areaBox(w, h, cx, cy, size)
    expect([made.x, made.y, made.w, made.h]).toEqual(box)
  })

  it.each(known.renderSize)('$w x $h asked for at $size', ({ w, h, size, made }) => {
    expect(renderSize(w, h, size)).toEqual({ width: made[0], height: made[1] })
  })

  it.each(known.madeSize)('$w x $h finished at $size', ({ w, h, size, made }) => {
    expect(madeSize(w, h, size)).toEqual({ width: made[0], height: made[1] })
  })

  it.each(known.cleanCuts)('cuts $cuts of $frames frames', ({ cuts, frames, kept }) => {
    expect(cleanCuts(cuts, frames)).toEqual(kept)
  })

  it.each(known.centreAt)('box on frame $frame of keys $keys', ({ keys, moves, frame, shot, centre }) => {
    const [x, y] = centreAt({ keys, moves }, frame, { start: shot[0], end: shot[1] })
    expect(x).toBeCloseTo(centre[0], 9)
    expect(y).toBeCloseTo(centre[1], 9)
  })

  it('knows the longest video for HDR', () => {
    expect(readFileSync(join(__dirname, '..', 'engine', 'upscaler', 'job.py'), 'utf8')).toContain(`\nHDR_LONGEST = ${HDR_LONGEST} `)
  })
})
