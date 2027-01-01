import { centreAt } from '@shared/geometry'
import { describe, expect, it } from 'vitest'
import { addBox, boxesIn, copyBox, dropKey, followed, followText, freeName, keysIn, MANY_KEYS, patchBox, placeBox, removeBox, setMoves } from '@renderer/lib/boxes'
import { shotList } from '@renderer/lib/shots'
import { box, info, project } from './make'

const shots = shotList(project(), info())
const moving = box({ moves: true, keys: { '0': [300, 360], '30': [600, 360], '59': [900, 360] } })

describe('a new box', () => {
  it('starts on the frame that is shown, inside the picture', () => {
    const made = addBox(project(), info(), 70, [5, 5])
    const b = made.project.boxes[0]!
    expect(b.keys).toEqual({ '70': [128, 72] })
    expect(b).toMatchObject({ id: made.id, name: 'Box 1', size: 0.2, trust: 1, moves: false, photo: null })
    expect(boxesIn(made.project, shots, 1)).toEqual([b])
  })
  it('gets a name and an id nobody has', () => {
    expect(freeName([box({ name: 'box 1' }), box({ name: ' Box 2 ' })])).toBe('Box 3')
    const made = addBox(project({ boxes: [box({ id: 'b2' })] }), info(), 0, [640, 360])
    expect(made.id).toBe('b3')
  })
})

describe('moving a box', () => {
  it('has one place when it does not follow, whatever the frame', () => {
    const p = placeBox(project({ boxes: [box()] }), info(), 'b1', 40, [400, 300])
    expect(p.boxes[0]!.keys).toEqual({ '0': [400, 300] })
  })
  it('gets a key on the frame when it follows', () => {
    const p = placeBox(project({ boxes: [box({ moves: true })] }), info(), 'b1', 40, [400, 300])
    expect(p.boxes[0]!.keys).toEqual({ '0': [640, 360], '40': [400, 300] })
  })
  it('leaves the old project alone', () => {
    const old = project({ boxes: [box()] })
    placeBox(old, info(), 'b1', 0, [1, 1])
    patchBox(old, 'b1', { name: 'x' })
    removeBox(old, 'b1')
    expect(old).toEqual(project({ boxes: [box()] }))
  })
})

describe('a box that follows', () => {
  it('keeps the place it has now when following is turned off', () => {
    const p = setMoves(project({ boxes: [moving] }), 'b1', false, 15, shots[0]!)
    expect(p.boxes[0]).toMatchObject({ moves: false, keys: { '0': [450, 360] } })
  })
  it('loses single keys, but never the last one', () => {
    const p = dropKey(project({ boxes: [moving] }), 'b1', 30)
    expect(Object.keys(p.boxes[0]!.keys)).toEqual(['0', '59'])
    expect(dropKey(project({ boxes: [box()] }), 'b1', 0).boxes[0]!.keys).toEqual({ '0': [640, 360] })
  })
})

describe('a box with many places', () => {
  const many = (count: number): ReturnType<typeof box> => box({ moves: true, keys: Object.fromEntries(Array.from({ length: count }, (_, i) => [String(i * 2), [300 + i * 10, 360]])) })
  it('takes the places close by along when it is dragged, and does not jump', () => {
    const before = many(MANY_KEYS + 1)
    const after = placeBox(project({ boxes: [before] }), info(), 'b1', 20, [400, 440]).boxes[0]!
    expect(after.keys['20']).toEqual([400, 440])
    expect(after.keys['0']).toEqual(before.keys['0'])
    expect(after.keys['40']).toEqual(before.keys['40'])
    for (let f = 1; f < 59; f++) expect(Math.abs(centreAt(after, f, shots[0]!)[1] - centreAt(after, f - 1, shots[0]!)[1])).toBeLessThan(8)
  })
  it('follows a slow drag without drifting', () => {
    let p = project({ boxes: [many(MANY_KEYS + 1)] })
    for (let i = 1; i <= 80; i++) p = placeBox(p, info(), 'b1', 20, [400, 360 + i])
    for (let i = 79; i >= 0; i--) p = placeBox(p, info(), 'b1', 20, [400, 360 + i])
    for (const [f, [x, y]] of Object.entries(p.boxes[0]!.keys)) expect(Math.hypot(x - (300 + Number(f) * 5), y - 360)).toBeLessThan(1)
  })
  it('goes by the places in the shot, as the panel does, and leaves the others alone', () => {
    const before = many(MANY_KEYS + 10)
    const cut = { start: 0, end: 20 }
    expect(placeBox(project({ boxes: [before] }), info(), 'b1', 9, [400, 440], cut).boxes[0]!.keys).toEqual({ ...before.keys, '9': [400, 440] })
    const far = placeBox(project({ boxes: [before] }), info(), 'b1', 44, [400, 440], { start: 0, end: 46 }).boxes[0]!
    expect([far.keys['42'], far.keys['46']]).toEqual([expect.not.objectContaining(before.keys['42']!), before.keys['46']])
  })
  it('leaves places that were set by hand where they are', () => {
    const before = many(MANY_KEYS)
    const after = placeBox(project({ boxes: [before] }), info(), 'b1', 21, [400, 440]).boxes[0]!
    expect(after.keys).toEqual({ ...before.keys, '21': [400, 440] })
  })
})

describe('a box that was laid on a face', () => {
  const answer = { keys: { '10': [400, 300], '40': [1279, 300] } as Record<string, [number, number]>, size: 0.25, from: 10, to: 40, tooLarge: false, ends: [null, null] as [null, null] }
  it('keeps the places outside of what was followed', () => {
    const b = followed(project({ boxes: [moving] }), info(), 'b1', answer).boxes[0]!
    expect(b).toMatchObject({ moves: true, size: 0.25 })
    expect(b.keys).toEqual({ '0': [300, 360], '10': [400, 300], '40': [1120, 300], '59': [900, 360] })
  })
  it('forgets the one place of a box that stood still', () => {
    expect(Object.keys(followed(project({ boxes: [box()] }), info(), 'b1', answer).boxes[0]!.keys)).toEqual(['10', '40'])
  })
  it('says where and why it ended', () => {
    expect(followText(answer, 0.25)).toBe('The face is followed through the whole shot.')
    expect(followText(answer, 0.2)).toBe('The face is followed through the whole shot. The box was made larger so that the whole face fits.')
    expect(followText({ ...answer, tooLarge: true }, 0.2)).toMatch(/shot\. The box is as large as it can be, and the face is still larger\.$/)
    expect(followText({ ...answer, ends: [null, 'gone'] }, 0.25)).toBe('The face is followed up to frame 41. After that it is out of sight. Where you see it well again, put the box on it and press Follow the face once more.')
    expect(followText({ ...answer, ends: ['near', null] }, 0.25)).toMatch(/^The face is followed from frame 11 on\. Before that somebody else comes too close\./)
    expect(followText({ ...answer, ends: ['near', 'gone'] }, 0.2)).toMatch(/^The face is followed from frame 11 to 41\. Outside of that it is out of sight or somebody else comes too close\. .* larger/)
  })
})

describe('copying a box to another shot', () => {
  it('moves its keys along and leaves out what is past the end', () => {
    const made = copyBox(project({ boxes: [moving] }), 'b1', shots[0]!, shots[1]!)!
    const copy = made.project.boxes[1]!
    expect(copy.keys).toEqual({ '60': [300, 360], '90': [600, 360] })
    expect(copy).toMatchObject({ id: 'b2', name: 'Boat', moves: true })
    expect(boxesIn(made.project, shots, 1)).toEqual([copy])
  })
  it('works towards an earlier shot too', () => {
    const late = box({ moves: true, keys: { '110': [300, 200], '140': [500, 200] } })
    const copy = copyBox(project({ boxes: [late] }), 'b1', shots[2]!, shots[0]!)!.project.boxes[1]!
    expect(copy.keys).toEqual({ '2': [300, 200], '32': [500, 200] })
    expect(centreAt(copy, 17, shots[0]!)).toEqual([400, 200])
  })
  it('always has a place in the new shot', () => {
    const late = box({ keys: { '50': [300, 200] } })
    const copy = copyBox(project({ boxes: [late] }), 'b1', shots[0]!, shots[2]!)!.project.boxes[1]!
    expect(copy.keys).toEqual({ '108': [300, 200] })
    expect(copyBox(project(), 'nobody', shots[0]!, shots[1]!)).toBeNull()
  })
  it('counts only the keys inside the shot of the box', () => {
    expect(keysIn(box({ keys: { '0': [1, 1], '59': [1, 1], '60': [1, 1] } }), shots[0]!)).toEqual([0, 59])
  })
})
