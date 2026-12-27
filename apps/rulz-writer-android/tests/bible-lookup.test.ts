import { describe, expect, it } from 'vitest'
import type { BibleEntry, NovelProjectState, NovelScene, StateFact } from '../src/shared/novel'
import { factsFor, lookUp, withUnsentEntries } from '../src/lib/bibleLookup'

const entry = (id: string, name: string, more: Partial<BibleEntry> = {}): BibleEntry => ({ id, name, kind: 'character', aliases: [], triggers: [], priority: 50, always: false, body: '', problems: [], ...more })
const scene = (more: Partial<NovelScene> = {}): NovelScene => ({ id: 's1', title: 'One', file: 'a.md', beats: '', summary: '', summaryOf: '', status: 'draft', pov: null, present: [], sticky: [], targetWords: null, ...more })
const ids = (rows: { entry: BibleEntry }[]): string[] => rows.map((r) => r.entry.id)

describe('who is in this scene', () => {
  const bible = [entry('mara', 'Mara Venn', { aliases: ['the Salt Witch'] }), entry('oskar', 'Oskar', { triggers: ['lantern'] }), entry('jose', 'José Ångström'), entry('ann', 'Ann')]

  it('finds a name, an alias, a trigger word and a name in the beats', () => {
    expect(ids(lookUp(bible, scene(), 'mara venn came.', '').scene)).toEqual(['mara'])
    expect(ids(lookUp(bible, scene(), 'Then the Salt Witch spoke.', '').scene)).toEqual(['mara'])
    expect(ids(lookUp(bible, scene(), 'A lantern swung.', '').scene)).toEqual(['oskar'])
    expect(ids(lookUp(bible, scene({ beats: 'Ann arrives' }), '', '').scene)).toEqual(['ann'])
  })

  it('finds a name across a line break, not inside a longer word, and non-English names', () => {
    expect(ids(lookUp(bible, scene(), 'the Salt\nWitch', '').scene)).toEqual(['mara'])
    expect(ids(lookUp(bible, scene(), 'Annabel and Joséphine', '').scene)).toEqual([])
    expect(ids(lookUp(bible, scene(), 'Sie rief: „josé ångström!“', '').scene)).toEqual(['jose'])
  })

  it('finds names in Japanese, Chinese and Korean text, which has no space after them', () => {
    const asian = [entry('ta', '田中'), entry('li', '李明'), entry('min', '민수'), entry('an', 'アン')]
    expect(ids(lookUp(asian, scene(), '彼女と田中さんは待っていた。李明走进了房间。 민수는 문을 열었다. アンドロイド', '').scene).sort()).toEqual(['li', 'min', 'ta'])
  })

  it('looks at the whole scene, not only its end', () => {
    expect(ids(lookUp(bible, scene(), `Ann. ${'word '.repeat(5000)}`, '').scene)).toEqual(['ann'])
  })

  it('groups point of view, present and named; kept; always', () => {
    const all = [...bible, entry('sea', 'The sea', { always: true, kind: 'lore' })]
    const g = lookUp(all, scene({ pov: 'oskar', present: ['jose', 'gone-id'], sticky: ['ann', 'also-gone'] }), 'Mara Venn', '')
    expect(ids(g.scene).sort()).toEqual(['jose', 'mara', 'oskar'])
    expect(g.scene.find((r) => r.entry.id === 'oskar')?.why).toBe('Point of view')
    expect(ids(g.kept)).toEqual(['ann'])
    expect(ids(g.always)).toEqual(['sea'])
    expect(g.other).toEqual([])
  })

  it('leaves out links between entries', () => {
    const linked = [entry('a', 'Alf', { body: 'Friend of Bea.' }), entry('b', 'Bea')]
    const g = lookUp(linked, scene(), 'Alf', '')
    expect(ids(g.scene)).toEqual(['a'])
    expect(ids(g.kept)).toEqual([])
  })

  it('filters by name and alias, and finds the rest under other', () => {
    const g = lookUp(bible, scene(), 'Ann', 'salt')
    expect(ids(g.scene)).toEqual([])
    expect(ids(g.other)).toEqual(['mara'])
    expect(ids(lookUp(bible, scene(), 'Ann', ' AN').scene)).toEqual(['ann'])
  })
})

describe('unsent text of an entry', () => {
  it('wins over the copy, also for matching, and only for that entry', () => {
    const bible = [entry('mara', 'Mara', { body: 'Old.' }), entry('oskar', 'Oskar')]
    const { entries, unsent } = withUnsentEntries(bible, { mara: '---\nname: Mara\naliases: [Wren]\n---\nNew.' })
    expect(entries[0].body).toBe('New.')
    expect(entries[1]).toBe(bible[1])
    expect([...unsent]).toEqual(['mara'])
    expect(ids(lookUp(entries, scene(), 'Wren sang.', '').scene)).toEqual(['mara'])
  })
})

describe('facts true at this scene', () => {
  const fact = (id: string, entity: string, from: string, until: string | null = null): StateFact => ({ id, entity, kind: 'other', value: id, about: null, from, until })
  const state = {
    bible: [entry('mara', 'Mara'), entry('oskar', 'Oskar')],
    outline: { chapters: [{ id: 'c', title: 'C', act: '', scenes: [scene({ id: 's1' }), scene({ id: 's2' }), scene({ id: 's3' })] }] },
    state: { facts: [fact('early', 'mara', 's1'), fact('ended', 'mara', 's1', 's2'), fact('later', 'mara', 's3'), fact('other', 'oskar', 's1')], invalid: [], problem: null, canReset: false }
  } as unknown as NovelProjectState

  it('gives only what holds after this scene, for this entry', () => {
    expect(factsFor(state, 's2', 'mara').map((f) => f.value)).toEqual(['early'])
  })
})
