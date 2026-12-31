import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { areaBox, centreAt, cleanCuts, frameIn, HDR_LONGEST, madeSize, renderSize, retime, shotOfBox, shotsOf, taomateSize } from '@shared/geometry'
import { MAX_TAOMATE_PHOTOS, NO_TAOMATE, type Box, type SizeId } from '@shared/types'

// The same answers check the engine (engine/tests/test_geometry.py): the window has to show what a render will do.
interface Known {
  areaBox: { w: number; h: number; cx: number; cy: number; size: number; box: [number, number, number, number] }[]
  renderSize: { w: number; h: number; size: SizeId; made: [number, number] }[]
  madeSize: { w: number; h: number; size: SizeId; made: [number, number] }[]
  taomateSize: { w: number; h: number; size: SizeId; scale: number; made: [number, number] }[]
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

describe('the size TaoMate makes', () => {
  it.each(known.taomateSize)('$w x $h at $size', ({ w, h, size, scale, made }) => {
    expect(taomateSize(w, h, size)).toEqual({ width: made[0], height: made[1], scale })
  })
  it('takes as many photos as the engine', () => {
    expect(readFileSync(join(__dirname, '..', 'engine', 'upscaler', 'refine', 'taomate.py'), 'utf8')).toContain(`\nMAX_PHOTOS = ${MAX_TAOMATE_PHOTOS}\n`)
  })
})

describe('frames by another clock', () => {
  const box = (keys: Box['keys']): Box => ({ id: 'b1', name: '', text: '', photo: null, size: 0.2, trust: 1, moves: true, keys })
  const told = { frames: 150, fps: 15, start: 0 }
  const counted = { frames: 300, fps: 30, start: 0 }

  it('show the same picture', () => {
    expect(frameIn(told, counted, 60)).toBe(121) // 60.5 / 15 s, in the middle of that picture
    expect(frameIn(counted, told, 121)).toBe(60)
    expect(frameIn({ ...told, start: 1 }, counted, 60)).toBe(151)
    expect(frameIn(told, told, 60)).toBe(60)
  })
  it('stay inside the video, and the first one stays the first one', () => {
    expect(frameIn(told, counted, 0)).toBe(0)
    expect(frameIn(told, { ...counted, frames: 100 }, 149)).toBe(99)
    expect(frameIn(counted, { ...counted, start: 5 }, 30)).toBe(0)
    expect(frameIn(told, { ...told, frames: 100 }, 149)).toBe(99)
  })
  it('move the cuts, the shots that are left out and the places of the boxes', () => {
    const moved = retime({ stamp: 'a', cuts: [0, 40, 90], skipped: [40], boxes: [box({ '0': [1, 2], '20': [3, 4] }), box({ '89': [5, 6] })] }, told, counted)
    expect(moved).toMatchObject({ stamp: 'a', cuts: [0, 80, 180], skipped: [80] })
    expect(moved.boxes.map((b) => b.keys)).toEqual([{ '0': [1, 2], '41': [3, 4] }, { '179': [5, 6] }])
  })
  it('move the shot of a photo', () => {
    const photos = [40, null].map((shot, i) => ({ id: `t${i}`, photo: { id: 'a', name: 'a', url: '' }, text: '', shot }))
    expect(retime({ cuts: [0, 40, 90], skipped: [], boxes: [], taomate: { ...NO_TAOMATE, photos } }, told, counted).taomate.photos.map((p) => p.shot)).toEqual([80, null])
  })
  it('change nothing when the clock is the same, and wait for cuts that are not found yet', () => {
    const project = { cuts: [0, 40], skipped: [], boxes: [] }
    expect(retime(project, told, { ...told })).toBe(project)
    expect(retime({ cuts: null, skipped: [], boxes: [box({ '10': [1, 1] })] }, told, counted)).toMatchObject({ cuts: null, boxes: [{ keys: { '21': [1, 1] } }] })
  })
  it('never move a box into another shot', () => {
    const cuts = [0, 40, 75, 120]
    for (const to of [{ frames: 300, fps: 30, start: 0 }, { frames: 100, fps: 10, start: 0 }, { frames: 120, fps: 11.988, start: 0.04 }, { frames: 251, fps: 25, start: 0.02 }]) {
      const old = shotsOf(cuts, told.frames)
      for (let frame = 0; frame < told.frames; frame++) {
        const moved = retime({ cuts, skipped: [], boxes: [box({ [frame]: [1, 1] })] }, told, to)
        expect(moved.cuts).toHaveLength(4)
        expect(shotOfBox(moved.boxes[0]!, shotsOf(moved.cuts!, to.frames)), `frame ${frame} at ${to.fps}`).toBe(shotOfBox({ keys: { [frame]: [1, 1] } }, old))
      }
    }
  })
})
