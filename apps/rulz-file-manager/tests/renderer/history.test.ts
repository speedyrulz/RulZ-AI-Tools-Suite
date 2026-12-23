import { describe, expect, it } from 'vitest'
import * as H from '@renderer/history'

describe('history', () => {
  it('goes back and forward, and a new folder drops what lay ahead', () => {
    let h = H.startHistory('C:\\a')
    h = H.push(h, 'C:\\b')
    h = H.push(h, 'C:\\c')
    expect(H.currentEntry(h).path).toBe('C:\\c')
    h = H.back(h)
    h = H.back(h)
    expect(H.currentEntry(h).path).toBe('C:\\a')
    expect(H.canBack(h)).toBe(false)
    expect(H.canForward(h)).toBe(true)
    h = H.forward(h)
    expect(H.currentEntry(h).path).toBe('C:\\b')
    h = H.push(h, 'C:\\d')
    expect(H.canForward(h)).toBe(false)
    expect(h.entries.map((e) => e.path)).toEqual(['C:\\a', 'C:\\b', 'C:\\d'])
  })
  it('the same folder again changes nothing (case does not matter)', () => {
    const h = H.startHistory('C:\\a')
    expect(H.push(h, 'c:\\A')).toBe(h)
  })
  it('remembers scroll and selection of the folder that was left', () => {
    let h = H.startHistory('C:\\a')
    h = H.remember(h, { scrollTop: 480, selected: ['C:\\a\\x'], focus: 'C:\\a\\x' })
    h = H.push(h, 'C:\\b')
    h = H.back(h)
    expect(H.currentEntry(h)).toMatchObject({ path: 'C:\\a', scrollTop: 480, selected: ['C:\\a\\x'] })
  })
  it('is bounded', () => {
    let h = H.startHistory('C:\\0')
    for (let i = 1; i < H.MAX_HISTORY + 50; i++) h = H.push(h, `C:\\${i}`)
    expect(h.entries.length).toBe(H.MAX_HISTORY)
    expect(H.currentEntry(h).path).toBe(`C:\\${H.MAX_HISTORY + 49}`)
  })
})
