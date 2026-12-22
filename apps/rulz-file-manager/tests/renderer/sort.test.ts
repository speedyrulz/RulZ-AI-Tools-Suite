import { describe, expect, it } from 'vitest'
import type { Entry } from '@shared/types'
import { filterHidden, sortEntries } from '@renderer/sort'

function e(name: string, o: Partial<Entry> = {}): Entry {
  return { name, path: `C:\\x\\${name}`, isFolder: false, isLink: false, hidden: false, size: 0, modified: 0, ...o }
}
const names = (list: Entry[]): string[] => list.map((x) => x.name)

describe('sortEntries', () => {
  it('puts folders first and numbers in natural order', () => {
    const list = [e('file10.txt'), e('Zeta', { isFolder: true, size: null }), e('file2.txt'), e('Alpha', { isFolder: true, size: null }), e('file1.txt')]
    expect(names(sortEntries(list, 'name', false))).toEqual(['Alpha', 'Zeta', 'file1.txt', 'file2.txt', 'file10.txt'])
  })
  it('keeps folders on top when the direction is reversed', () => {
    const list = [e('b'), e('A', { isFolder: true, size: null }), e('c'), e('B', { isFolder: true, size: null })]
    expect(names(sortEntries(list, 'name', true))).toEqual(['B', 'A', 'c', 'b'])
  })
  it('sorts by size with the name as tie-break', () => {
    const list = [e('b', { size: 5 }), e('a', { size: 5 }), e('c', { size: 1 })]
    expect(names(sortEntries(list, 'size', false))).toEqual(['c', 'a', 'b'])
    expect(names(sortEntries(list, 'size', true))).toEqual(['a', 'b', 'c'])
  })
  it('sorts by date, unknown dates last', () => {
    const list = [e('x', { modified: null }), e('b', { modified: 20 }), e('a', { modified: 10 })]
    expect(names(sortEntries(list, 'modified', false))).toEqual(['a', 'b', 'x'])
  })
  it('sorts by type name, then by name', () => {
    const list = [e('b.png'), e('a.txt'), e('c.png'), e('d')]
    expect(names(sortEntries(list, 'type', false))).toEqual(['d', 'b.png', 'c.png', 'a.txt'])
  })
  it('does not change the list it is given', () => {
    const list = [e('b'), e('a')]
    sortEntries(list, 'name', false)
    expect(names(list)).toEqual(['b', 'a'])
  })
  it('hides hidden entries unless asked', () => {
    const list = [e('a'), e('b', { hidden: true })]
    expect(names([...filterHidden(list, false)])).toEqual(['a'])
    expect(filterHidden(list, true)).toBe(list)
  })
})
