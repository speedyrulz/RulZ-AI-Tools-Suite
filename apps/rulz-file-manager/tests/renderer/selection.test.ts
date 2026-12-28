import { describe, expect, it } from 'vitest'
import * as S from '@renderer/selection'

const keys = ['a', 'b', 'c', 'd', 'e', 'f', 'g']
const none = { ctrl: false, shift: false }

describe('click', () => {
  it('a plain click selects one', () => {
    const s = S.click(S.only('a'), keys, 'c', none)
    expect([...s.selected]).toEqual(['c'])
    expect(s.anchor).toBe('c')
  })
  it('Ctrl toggles', () => {
    let s = S.click(S.emptySelection, keys, 'a', none)
    s = S.click(s, keys, 'c', { ctrl: true, shift: false })
    expect([...s.selected].sort()).toEqual(['a', 'c'])
    s = S.click(s, keys, 'a', { ctrl: true, shift: false })
    expect([...s.selected]).toEqual(['c'])
  })
  it('Shift takes the range from the anchor, in either direction', () => {
    let s = S.click(S.emptySelection, keys, 'b', none)
    s = S.click(s, keys, 'e', { ctrl: false, shift: true })
    expect([...s.selected]).toEqual(['b', 'c', 'd', 'e'])
    s = S.click(s, keys, 'a', { ctrl: false, shift: true })
    expect([...s.selected]).toEqual(['a', 'b'])
    expect(s.anchor).toBe('b')
  })
  it('Ctrl+Shift adds the range to what is selected', () => {
    let s = S.click(S.emptySelection, keys, 'a', none)
    s = S.click(s, keys, 'e', { ctrl: true, shift: false })
    s = S.click(s, keys, 'g', { ctrl: true, shift: true })
    expect([...s.selected].sort()).toEqual(['a', 'e', 'f', 'g'])
  })
})

describe('keys in a list', () => {
  const list = { cols: 1, page: 3, ctrl: false, shift: false }
  it('arrows move and select', () => {
    let s = S.only('c')
    s = S.navigate(s, keys, 'ArrowDown', list)
    expect(s.focus).toBe('d')
    expect([...s.selected]).toEqual(['d'])
    s = S.navigate(s, keys, 'ArrowUp', list)
    expect(s.focus).toBe('c')
  })
  it('stops at the ends', () => {
    expect(S.navigate(S.only('a'), keys, 'ArrowUp', list).focus).toBe('a')
    expect(S.navigate(S.only('g'), keys, 'ArrowDown', list).focus).toBe('g')
  })
  it('Left and Right do nothing in a list', () => {
    expect(S.navigate(S.only('c'), keys, 'ArrowRight', list).focus).toBe('c')
  })
  it('with nothing selected, Down goes to the first and Up too', () => {
    expect(S.navigate(S.emptySelection, keys, 'ArrowDown', list).focus).toBe('a')
    expect(S.navigate(S.emptySelection, keys, 'End', list).focus).toBe('g')
  })
  it('Home, End, Page Up and Page Down', () => {
    expect(S.navigate(S.only('d'), keys, 'Home', list).focus).toBe('a')
    expect(S.navigate(S.only('d'), keys, 'End', list).focus).toBe('g')
    expect(S.navigate(S.only('b'), keys, 'PageDown', list).focus).toBe('e')
    expect(S.navigate(S.only('b'), keys, 'PageUp', list).focus).toBe('a')
  })
  it('Shift+Down extends from the anchor, Shift+Up shrinks it again', () => {
    let s = S.only('b')
    s = S.navigate(s, keys, 'ArrowDown', { ...list, shift: true })
    s = S.navigate(s, keys, 'ArrowDown', { ...list, shift: true })
    expect([...s.selected]).toEqual(['b', 'c', 'd'])
    s = S.navigate(s, keys, 'ArrowUp', { ...list, shift: true })
    expect([...s.selected]).toEqual(['b', 'c'])
    expect(s.anchor).toBe('b')
  })
  it('Ctrl+arrow moves the keyboard only, Ctrl+Space toggles', () => {
    let s = S.only('a')
    s = S.navigate(s, keys, 'ArrowDown', { ...list, ctrl: true })
    expect([...s.selected]).toEqual(['a'])
    expect(s.focus).toBe('b')
    s = S.toggleFocus(s)
    expect([...s.selected].sort()).toEqual(['a', 'b'])
  })
})

describe('keys in a grid', () => {
  const grid = { cols: 3, page: 6, ctrl: false, shift: false }
  it('Left and Right move by one, Up and Down by a row', () => {
    expect(S.navigate(S.only('e'), keys, 'ArrowRight', grid).focus).toBe('f')
    expect(S.navigate(S.only('e'), keys, 'ArrowLeft', grid).focus).toBe('d')
    expect(S.navigate(S.only('e'), keys, 'ArrowUp', grid).focus).toBe('b')
    expect(S.navigate(S.only('b'), keys, 'ArrowDown', grid).focus).toBe('e')
  })
  it('Down from a row above a short last row goes to the last item', () => {
    // rows: [a b c] [d e f] [g]; from f (col 2) there is no tile below, but a row is: go to g
    expect(S.navigate(S.only('f'), keys, 'ArrowDown', grid).focus).toBe('g')
    // already on the last row: stay
    expect(S.navigate(S.only('g'), keys, 'ArrowDown', grid).focus).toBe('g')
  })
  it('Up from the first row stays', () => {
    expect(S.navigate(S.only('b'), keys, 'ArrowUp', grid).focus).toBe('b')
  })
  it('Shift+Right extends the range', () => {
    let s = S.only('a')
    s = S.navigate(s, keys, 'ArrowRight', { ...grid, shift: true })
    s = S.navigate(s, keys, 'ArrowDown', { ...grid, shift: true })
    expect([...s.selected]).toEqual(['a', 'b', 'c', 'd', 'e'])
  })
})

describe('reconcile and select all', () => {
  it('drops what is gone and keeps the rest (the same object when nothing changed)', () => {
    const s = S.selectMany(['a', 'c'])
    expect(S.reconcile(s, new Set(keys))).toBe(s)
    const r = S.reconcile(s, new Set(['a', 'b']))
    expect([...r.selected]).toEqual(['a'])
    expect(r.focus).toBe('a')
  })
  it('selects all', () => {
    expect(S.selectAll(keys).selected.size).toBe(7)
  })
})

describe('type-ahead', () => {
  const names = ['Alpha', 'Apple', 'Banana', 'Berry', 'Cherry']
  it('goes to the next name that starts with the letter', () => {
    const r = S.typeAhead({ text: '', at: 0 }, 'b', 10_000, names, 0)
    expect(r.index).toBe(2)
  })
  it('the same letter again cycles', () => {
    let r = S.typeAhead({ text: '', at: 0 }, 'a', 10_000, names, -1)
    expect(r.index).toBe(0)
    r = S.typeAhead(r.state, 'a', 10_200, names, r.index)
    expect(r.index).toBe(1)
    r = S.typeAhead(r.state, 'a', 10_300, names, r.index)
    expect(r.index).toBe(0)
  })
  it('more letters narrow it down; a pause starts again', () => {
    let r = S.typeAhead({ text: '', at: 0 }, 'b', 10_000, names, 0)
    r = S.typeAhead(r.state, 'e', 10_300, names, r.index)
    expect(r.index).toBe(3)
    r = S.typeAhead(r.state, 'c', 12_000, names, r.index)
    expect(r.index).toBe(4)
  })
  it('finds nothing: -1', () => {
    expect(S.typeAhead({ text: '', at: 0 }, 'z', 10_000, names, 0).index).toBe(-1)
  })
})
