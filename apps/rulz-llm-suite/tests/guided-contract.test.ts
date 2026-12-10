import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
  DEFAULT_GUIDED_SETUP,
  GUIDED_FORMAT,
  GUIDED_PHONE_UPDATE_MESSAGE,
  guidedChecklist,
  isGuidedRefusal,
  parseGuidedStory,
  PHONE_GUIDED_CHANNELS,
  serializeGuidedStory,
  type GuidedDocRef,
  type GuidedStory
} from '@shared/guided'
import type { BibleEntry, BibleKind, NovelProjectState } from '@shared/novel'
import { defaultProject } from '@shared/novelPrompts'

function entry(id: string, kind: BibleKind, body = 'text'): BibleEntry {
  return { id, name: id, kind, aliases: [], triggers: [], priority: 50, always: false, body, problems: [] }
}

function state(bible: BibleEntry[], style = ''): Pick<NovelProjectState, 'bible' | 'style' | 'outline' | 'words' | 'project'> {
  return {
    bible,
    style: { path: 'style.md', text: style, hash: '', meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null },
    outline: { format: 1, chapters: [] },
    words: {},
    project: defaultProject('Lantern')
  }
}

const STORY: GuidedStory = {
  format: 1,
  rev: 3,
  createdAt: '2026-12-11T10:00:00.000Z',
  setup: { planning: 'chapters', length: 'novel', continuityModelId: null, chapters: null, scenesPerChapter: null, wordsPerScene: null }
}

describe('guided.json', () => {
  it('round trips the example of the design', () => {
    const text = serializeGuidedStory(STORY)
    expect(text).toBe(
      '{\n  "format": 1,\n  "rev": 3,\n  "createdAt": "2026-12-11T10:00:00.000Z",\n  "setup": {\n    "planning": "chapters",\n    "length": "novel",\n    "continuityModelId": null,\n    "chapters": null,\n    "scenesPerChapter": null,\n    "wordsPerScene": null\n  }\n}\n'
    )
    expect(parseGuidedStory(text)).toEqual({ story: STORY })
  })

  it('keeps unknown keys at the top and inside setup', () => {
    const text = JSON.stringify({ ...STORY, chapters: [1, 2], setup: { ...STORY.setup, future: 'x' } })
    const r = parseGuidedStory(text)
    expect('story' in r && r.story.chapters).toEqual([1, 2])
    if (!('story' in r)) throw new Error('expected a story')
    const again = JSON.parse(serializeGuidedStory(r.story)) as Record<string, unknown>
    expect(again.chapters).toEqual([1, 2])
    expect((again.setup as Record<string, unknown>).future).toBe('x')
    expect(Object.keys(again).slice(0, 4)).toEqual(['format', 'rev', 'createdAt', 'setup'])
  })

  it('defaults and validates the setup fields', () => {
    const r = parseGuidedStory(JSON.stringify({ format: 1, rev: 0, setup: { planning: 'weird', length: 5, continuityModelId: '' } }))
    expect(r).toEqual({ story: { format: 1, rev: 0, createdAt: '', setup: DEFAULT_GUIDED_SETUP } })
    const none = parseGuidedStory(JSON.stringify({ format: 1, rev: 2 }))
    expect('story' in none && none.story.setup).toEqual(DEFAULT_GUIDED_SETUP)
    const ok = parseGuidedStory(JSON.stringify({ format: 1, rev: 2, setup: { planning: 'full', length: 'short', continuityModelId: 'm-1' } }))
    expect('story' in ok && ok.story.setup).toEqual({ planning: 'full', length: 'short', continuityModelId: 'm-1', chapters: null, scenesPerChapter: null, wordsPerScene: null })
  })

  it('serializes a story with a bad setup with the defaults filled in', () => {
    const bad = { ...STORY, setup: { planning: 'x', length: 'y' } } as unknown as GuidedStory
    expect(JSON.parse(serializeGuidedStory(bad)).setup).toEqual(DEFAULT_GUIDED_SETUP)
  })

  it('reports a damaged file instead of resetting it', () => {
    for (const text of ['', '{ not json', '[]', '"x"', 'null', '{}', '{"format":"1","rev":0}', '{"format":1}', '{"format":1,"rev":-1}', '{"format":1,"rev":1.5}']) {
      const r = parseGuidedStory(text)
      expect(r).toHaveProperty('damaged')
      expect((r as { damaged: string }).damaged.length).toBeGreaterThan(5)
    }
    expect(parseGuidedStory(JSON.stringify({ format: GUIDED_FORMAT + 1, rev: 0 }))).toHaveProperty('damaged')
  })

  it('reads a file with a BOM', () => {
    expect(parseGuidedStory('\uFEFF' + serializeGuidedStory(STORY))).toEqual({ story: STORY })
  })
})

describe('channels and messages', () => {
  it('lists every invoke channel for the phone', () => {
    expect([...PHONE_GUIDED_CHANNELS].sort()).toEqual(
      [
        'guided:abort',
        'guided:assist',
        'guided:dismiss',
        'guided:get',
        'guided:jobs',
        'guided:saveDoc',
        'guided:setSetup',
        'guided:start',
        'guided:planJob',
        'guided:planJobs',
        'guided:applyProposal',
        'guided:dropProposal',
        'guided:clearCheck'
      ].sort()
    )
  })

  it('recognises the refusals of an older computer', () => {
    expect(isGuidedRefusal('That is not available from the phone.')).toBe(true)
    expect(isGuidedRefusal('That is not available yet.')).toBe(true)
    expect(isGuidedRefusal('Error: that is NOT available from the phone. (guided:get)')).toBe(true)
    expect(isGuidedRefusal('That is not available from here.')).toBe(false)
    expect(isGuidedRefusal('Something else')).toBe(false)
    expect(GUIDED_PHONE_UPDATE_MESSAGE).toBe('Update RulZ LLM Suite on the computer to use guided writing from the phone.')
  })

  it('shares only phone-safe imports (guided.ts and guidedTemplates.ts)', () => {
    const allowed = new Set(['./novel', './adventure', './novelText', './novelOutline', './novelState', './guided', './guidedPlan'])
    for (const file of ['guided.ts', 'guidedTemplates.ts']) {
      const src = readFileSync(resolve(__dirname, '../src/shared', file), 'utf8')
      const specs = [...src.matchAll(/^\s*(?:import|export)\b[^'"\n]*?from\s+['"]([^'"]+)['"]/gm)].map((m) => m[1])
      for (const s of specs) expect(allowed.has(s), `${file} imports ${s}`).toBe(true)
      expect(src).not.toMatch(/node:/)
      expect(src).not.toMatch(/\.\/(types|frontMatter|cloud)'/)
    }
  })
})

describe('guidedChecklist', () => {
  const find = (c: ReturnType<typeof guidedChecklist>, id: string) => {
    const item = c.items.find((i) => i.id === id)
    if (!item) throw new Error(`no item ${id}`)
    return item
  }

  it('lists the items in order', () => {
    const c = guidedChecklist(state([]), [], STORY)
    expect(c.items.map((i) => i.id)).toEqual(['overview', 'style', 'characters', 'places', 'world', 'groups', 'items', 'chapterGuide', 'write'])
    // S2: the chapter guide is missing until a first chapter exists; Write is missing until Ready to write is.
    expect(c.items.map((i) => i.status)).toEqual(['missing', 'missing', 'missing', 'missing', 'optional', 'optional', 'optional', 'missing', 'missing'])
    expect(c.otherEntries).toEqual([])
    expect(find(c, 'chapterGuide').template).toBeNull()
  })

  it('marks the overview done when story-overview has text, found by id', () => {
    const c = guidedChecklist(state([entry('story-overview', 'lore', '## Premise\nx')]), [], STORY)
    expect(find(c, 'overview')).toMatchObject({ status: 'done', count: 1, entryIds: ['story-overview'] })
    const empty = guidedChecklist(state([entry('story-overview', 'lore', '  \n')]), [], STORY)
    expect(find(empty, 'overview')).toMatchObject({ status: 'missing', count: 0, entryIds: ['story-overview'] })
    // The overview never shows up as another entry.
    expect(c.otherEntries).toEqual([])
    expect(find(c, 'world').entryIds).toEqual([])
  })

  it('marks the style done when style.md has text', () => {
    expect(find(guidedChecklist(state([], 'Plain prose.'), [], STORY), 'style').status).toBe('done')
    expect(find(guidedChecklist(state([], ' \n\n'), [], STORY), 'style').status).toBe('missing')
  })

  it('sorts entries by the template key; character and place fall back to the kind', () => {
    const bible = [
      entry('mara', 'character'),
      entry('joss', 'character'),
      entry('harbour', 'place'),
      entry('salt-law', 'lore'),
      entry('wardens', 'other'),
      entry('ring', 'other'),
      entry('note', 'lore'),
      entry('odd', 'other')
    ]
    const docs: GuidedDocRef[] = [
      { entryId: 'joss', template: 'character' },
      { entryId: 'salt-law', template: 'world' },
      { entryId: 'wardens', template: 'group' },
      { entryId: 'ring', template: 'item' }
    ]
    const c = guidedChecklist(state(bible), docs, STORY)
    expect(find(c, 'characters')).toMatchObject({ status: 'done', count: 2, entryIds: ['mara', 'joss'] })
    expect(find(c, 'places')).toMatchObject({ status: 'done', entryIds: ['harbour'] })
    expect(find(c, 'world')).toMatchObject({ status: 'done', entryIds: ['salt-law'] })
    expect(find(c, 'groups')).toMatchObject({ status: 'done', entryIds: ['wardens'] })
    expect(find(c, 'items')).toMatchObject({ status: 'done', entryIds: ['ring'] })
    expect(c.otherEntries).toEqual(['note', 'odd'])
  })

  it('goes by the key, not the kind, when the entry has one', () => {
    const bible = [entry('mara', 'character'), entry('harbour', 'place'), entry('thing', 'lore')]
    const docs: GuidedDocRef[] = [
      { entryId: 'mara', template: 'group' },
      { entryId: 'harbour', template: 'world' },
      { entryId: 'thing', template: 'character' }
    ]
    const c = guidedChecklist(state(bible), docs, STORY)
    expect(find(c, 'characters').entryIds).toEqual(['thing'])
    expect(find(c, 'groups').entryIds).toEqual(['mara'])
    expect(find(c, 'world').entryIds).toEqual(['harbour'])
    expect(find(c, 'places').status).toBe('missing')
  })

  it('puts lore and other entries with a key that is not a bible wizard under other entries', () => {
    const c = guidedChecklist(state([entry('x', 'lore'), entry('y', 'other')]), [{ entryId: 'x', template: 'style' }, { entryId: 'y', template: 'overview' }], STORY)
    expect(c.otherEntries).toEqual(['x', 'y'])
  })

  it('works without a story', () => {
    expect(guidedChecklist(state([]), [], null).items).toHaveLength(9)
  })
})
