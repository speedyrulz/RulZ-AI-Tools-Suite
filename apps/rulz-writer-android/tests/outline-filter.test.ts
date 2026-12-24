import { describe, expect, it } from 'vitest'
import type { NovelOutline, NovelScene } from '../src/shared/novel'
import { filterOutline } from '../src/lib/outlineFilter'

// Finding a scene in a long outline (docs/PLAN-ten-features.md, F10).

const scene = (id: string, title: string, extra: Partial<NovelScene> = {}): NovelScene => ({
  id, title, file: `${id}.md`, beats: '', summary: '', summaryOf: '', status: 'idea', pov: null, present: [], sticky: [], targetWords: null, ...extra
})

const outline: NovelOutline = {
  format: 1,
  chapters: [
    { id: 'c1', title: 'Arrival', act: '', summary: '', summaryOf: '', scenes: [scene('s1', 'Ferry', { status: 'draft' }), scene('s2', 'Lighthouse', { beats: 'Mara finds the LOGBOOK.' })] },
    { id: 'c2', title: 'Storm', act: '', summary: '', summaryOf: '', scenes: [scene('s3', 'Wreck', { summary: 'The boat breaks on Älva rocks.' })] },
    { id: 'c3', title: 'After', act: '', summary: '', summaryOf: '', scenes: [scene('s4', 'The keeper’s door', { status: 'draft' })] }
  ]
}

const ids = (r: ReturnType<typeof filterOutline>): string[] => r.chapters.flatMap((c) => c.scenes.map((s) => s.id))

describe('filtering the outline', () => {
  it('shows everything when nothing is asked for', () => {
    const r = filterOutline(outline, '  ', '')
    expect(r).toMatchObject({ filtering: false, shown: 4, total: 4 })
    expect(r.chapters.map((c) => c.number)).toEqual([1, 2, 3])
  })

  it('looks in titles, beats and summaries, ignoring case, accents and the kind of apostrophe', () => {
    expect(ids(filterOutline(outline, 'ferry', ''))).toEqual(['s1'])
    expect(ids(filterOutline(outline, 'logbook', ''))).toEqual(['s2'])
    expect(ids(filterOutline(outline, 'alva', ''))).toEqual(['s3'])
    expect(ids(filterOutline(outline, "keeper's", ''))).toEqual(['s4'])
  })

  it('shows every scene of a chapter whose title matches', () => {
    expect(ids(filterOutline(outline, 'arriv', ''))).toEqual(['s1', 's2'])
  })

  it('keeps the original chapter numbers and counts', () => {
    const r = filterOutline(outline, 'keeper', '')
    expect(r).toMatchObject({ filtering: true, shown: 1, total: 4 })
    expect(r.chapters.map((c) => [c.number, c.chapter.id])).toEqual([[3, 'c3']])
  })

  it('filters by status, also together with text', () => {
    expect(ids(filterOutline(outline, '', 'draft'))).toEqual(['s1', 's4'])
    expect(ids(filterOutline(outline, 'door', 'draft'))).toEqual(['s4'])
    expect(filterOutline(outline, 'wreck', 'draft')).toMatchObject({ shown: 0, chapters: [] })
  })

  it('sees a changed scene again, not what it held before', () => {
    const changed: NovelOutline = { ...outline, chapters: [{ ...outline.chapters[0], scenes: [scene('s1', 'Harbour')] }] }
    expect(ids(filterOutline(changed, 'ferry', ''))).toEqual([])
    expect(ids(filterOutline(changed, 'harbour', ''))).toEqual(['s1'])
  })
})
