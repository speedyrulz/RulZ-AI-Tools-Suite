import { describe, expect, it } from 'vitest'
import { cutAt, includedShots, joinWithBefore, pictureFrame, shotAt, shotList, toggleShot } from '@renderer/lib/shots'
import { NO_TAOMATE, type TaomatePhoto } from '@shared/types'
import { info, project } from './make'

const p = project()

describe('shots', () => {
  it('are the parts between the cuts', () => {
    expect(shotList(p, info())).toEqual([{ start: 0, end: 60 }, { start: 60, end: 108 }, { start: 108, end: 144 }])
    expect(shotList(project({ cuts: null }), info())).toEqual([{ start: 0, end: 144 }])
    expect(pictureFrame({ start: 60, end: 108 })).toBe(84)
  })
  it('finds the shot of a frame, also at its edges', () => {
    const shots = shotList(p, info())
    expect([0, 59, 60, 107, 108, 143, 999, -1].map((f) => shotAt(shots, f))).toEqual([0, 0, 1, 1, 2, 2, 2, 0])
  })
  it('leaves the unticked ones out', () => {
    const out = toggleShot(p, 60)
    expect(out.skipped).toEqual([60])
    expect(includedShots(out, info())).toHaveLength(2)
    expect(toggleShot(out, 60).skipped).toEqual([])
    expect(p.skipped).toEqual([])
  })
})

describe('cutting and joining', () => {
  it('makes a new shot start on the frame', () => {
    const edit = cutAt(p, 144, 30)
    expect(edit.ok && edit.project.cuts).toEqual([0, 30, 60, 108])
  })
  it('refuses a cut that leaves too short a shot, and says why', () => {
    expect(cutAt(p, 144, 16)).toMatchObject({ ok: false, message: expect.stringContaining('at least 17 frames') })
    expect(cutAt(p, 144, 17).ok).toBe(true)
    expect(cutAt(p, 144, 43).ok).toBe(true)
    expect(cutAt(p, 144, 44).ok).toBe(false)
    expect(cutAt(p, 144, 60)).toMatchObject({ ok: false, message: expect.stringContaining('already') })
  })
  it('keeps a shot left out when it is cut in two', () => {
    const edit = cutAt(project({ skipped: [0] }), 144, 30)
    expect(edit.ok && edit.project.skipped).toEqual([0, 30])
  })
  it('joins a shot with the one before', () => {
    const edit = joinWithBefore(project({ skipped: [60] }), 1)
    expect(edit.ok && edit.project).toMatchObject({ cuts: [0, 108], skipped: [] })
    expect(joinWithBefore(p, 0).ok).toBe(false)
  })
  it('keep a photo with the shot it was for', () => {
    const photo = (id: string, shot: number | null): TaomatePhoto => ({ id, photo: { id: 'a', name: 'a', url: '' }, text: '', shot })
    const edit = joinWithBefore(project({ taomate: { ...NO_TAOMATE, photos: [photo('t1', 60), photo('t2', 108), photo('t3', null)] } }), 1)
    expect(edit.ok && edit.project.taomate.photos.map((x) => x.shot)).toEqual([0, 108, null])
  })
  it('does not leave out the only shot that is left', () => {
    const edit = joinWithBefore(project({ cuts: [0, 60], skipped: [0] }), 1)
    expect(edit.ok && edit.project).toMatchObject({ cuts: [0], skipped: [] })
  })
})
