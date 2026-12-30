import { centreAt } from '@shared/geometry'
import { describe, expect, it } from 'vitest'
import { addBox, boxesIn, copyBox, dropKey, freeName, keysIn, patchBox, placeBox, removeBox, setMoves } from '@renderer/lib/boxes'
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
