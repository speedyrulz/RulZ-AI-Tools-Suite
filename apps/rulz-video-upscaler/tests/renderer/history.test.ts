import { describe, expect, it } from 'vitest'
import { History, snapshotOf } from '@renderer/lib/history'
import { project } from './make'

const at = (n: number) => snapshotOf(project({ skipped: [n] }))

describe('undo and redo', () => {
  it('goes back and forward again', () => {
    const h = new History()
    h.push(at(0), null, 0)
    h.push(at(1), null, 1)
    expect(h.undo(at(2))).toEqual(at(1))
    expect(h.undo(at(1))).toEqual(at(0))
    expect(h.undo(at(0))).toBeNull()
    expect(h.redo(at(0))).toEqual(at(1))
    expect(h.redo(at(1))).toEqual(at(2))
    expect(h.canRedo).toBe(false)
  })
  it('gives every step a number that it keeps, and the next one the next number', () => {
    const h = new History()
    expect(h.newest).toBeNull()
    h.push(at(0), null, 0)
    const first = h.newest!
    h.push(at(1), 'command-1', 1)
    h.push(at(2), 'command-1', 2)
    expect(h.newest).toBe(first + 1)
    h.undo(at(3))
    expect(h.newest).toBe(first)
    h.redo(at(1))
    expect(h.newest).toBe(first + 1)
    h.undo(at(3))
    h.push(at(1), null, 3)
    expect(h.newest).toBe(first + 2)
  })
  it('forgets what was undone after a new change', () => {
    const h = new History()
    h.push(at(0), null, 0)
    h.undo(at(1))
    expect(h.canRedo).toBe(true)
    h.push(at(0), null, 5)
    expect(h.canRedo).toBe(false)
  })
  it('takes typing as one step, and a pause as the end of it', () => {
    const h = new History()
    h.push(at(0), 'name:b1', 0)
    h.push(at(1), 'name:b1', 900)
    h.push(at(2), 'name:b1', 1800)
    h.push(at(3), 'name:b1', 5000)
    expect(h.undo(at(4))).toEqual(at(3))
    expect(h.undo(at(3))).toEqual(at(0))
    expect(h.canUndo).toBe(false)
  })
  it('takes a drag as one step however long it lasts', () => {
    const h = new History()
    h.push(at(0), 'drag:1', 0)
    h.push(at(1), 'drag:1', 60_000)
    h.push(at(2), 'drag:2', 60_001)
    expect(h.undo(at(3))).toEqual(at(2))
    expect(h.undo(at(2))).toEqual(at(0))
  })
  it('does not add to a step that was undone', () => {
    const h = new History()
    h.push(at(0), 'drag:1', 0)
    h.undo(at(1))
    h.push(at(0), 'drag:1', 1)
    expect(h.canUndo).toBe(true)
  })
  it('changes every step, also those that were taken back', () => {
    const h = new History()
    h.push(at(0), null, 0)
    h.push(at(1), null, 1)
    h.undo(at(2))
    h.map((step) => ({ ...step, skipped: [7] }))
    expect(h.redo(at(1))).toEqual({ ...at(2), skipped: [7] })
    h.undo(at(2))
    expect(h.undo(at(1))).toEqual({ ...at(0), skipped: [7] })
  })
  it('keeps the last hundred', () => {
    const h = new History()
    for (let i = 0; i < 150; i++) h.push(at(i), null, i)
    let steps = 0
    while (h.undo(at(0))) steps++
    expect(steps).toBe(100)
  })
})
