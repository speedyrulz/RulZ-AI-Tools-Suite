import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
  checkSetupPatch,
  cleanSetup,
  DEFAULT_GUIDED_SETUP,
  guidedAutoQuestions,
  guidedDraftMethod,
  GUIDED_FORMAT,
  GUIDED_PHONE_UPDATE_MESSAGE,
  GUIDED_SCENE_CHANNELS,
  GUIDED_SCENE_FOLDER_FIRST,
  GUIDED_SCENE_FOLDER_IN_REQUEST,
  guidedChecklist,
  isGuidedRefusal,
  parseGuidedStory,
  PHONE_GUIDED_CHANNELS,
  serializeGuidedStory,
  type GuidedDocRef,
  type GuidedStory
} from '@shared/guided'
// S4 (section 12).
import {
  guidedBookAuthor,
  guidedBookLanguage,
  guidedQuestionsPerRound,
  guidedSkipQuestions,
  type GuidedBookResult,
  type GuidedBookTextResult
} from '@shared/guided'
import type { BibleEntry, BibleKind, NovelOutline, NovelProjectState } from '@shared/novel'
import { defaultProject, systemText } from '@shared/novelPrompts'
import { buildRequest, type RunContext } from '@shared/novelRun'
import { PHONE_EVENTS, PHONE_INVOKE } from '@shared/phone'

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
        'guided:clearCheck',
        // 0.58.0 (13)
        'guided:setChapterScenes',
        // 0.59.0 (14)
        'guided:saveActGuide',
        // S3 (11.3)
        'guided:scenes',
        'guided:scene',
        'guided:versionText',
        'guided:sceneJob',
        'guided:sceneJobs',
        'guided:writeScene',
        'guided:savePlan',
        'guided:saveVersion',
        'guided:selectVersion',
        'guided:decideChange',
        'guided:importFile',
        'guided:backToPlan',
        'guided:approve',
        'guided:stopContinuity',
        'guided:undoItem',
        'guided:editItem',
        'guided:replyText',
        // S4 (12.3)
        'guided:reopen',
        'guided:cancelReopen',
        'guided:updateContinuity',
        'guided:supersededRecord',
        'guided:book',
        'guided:exportBook',
        'guided:bookText'
      ].sort()
    )
    expect(new Set(PHONE_GUIDED_CHANNELS).size).toBe(PHONE_GUIDED_CHANNELS.length)
    for (const c of PHONE_GUIDED_CHANNELS) expect(PHONE_INVOKE.has(c), c).toBe(true)
  })

  it('S3: sorts the scene channels into the folder-first and folder-in-request sets', () => {
    // S4 (12.3): supersededRecord and book are folder-first; the other new channels carry the folder in the request.
    expect([...GUIDED_SCENE_FOLDER_FIRST].sort()).toEqual(
      ['guided:replyText', 'guided:scene', 'guided:sceneJobs', 'guided:scenes', 'guided:versionText', 'guided:supersededRecord', 'guided:book'].sort()
    )
    expect([...GUIDED_SCENE_FOLDER_IN_REQUEST].sort()).toEqual(
      [
        'guided:reopen',
        'guided:cancelReopen',
        'guided:updateContinuity',
        'guided:exportBook',
        'guided:bookText',
        'guided:sceneJob',
        'guided:writeScene',
        'guided:savePlan',
        'guided:saveVersion',
        'guided:selectVersion',
        'guided:decideChange',
        'guided:importFile',
        'guided:backToPlan',
        'guided:approve',
        'guided:stopContinuity',
        'guided:undoItem',
        'guided:editItem'
      ].sort()
    )
    // Together they are every scene channel, once.
    expect([...GUIDED_SCENE_FOLDER_FIRST, ...GUIDED_SCENE_FOLDER_IN_REQUEST].sort()).toEqual([...GUIDED_SCENE_CHANNELS].sort())
  })

  it('S3: sends the two scene events to phones', () => {
    for (const e of ['guided:sceneJob', 'guided:sceneChanged']) expect(PHONE_EVENTS.has(e), e).toBe(true)
    for (const e of ['guided:job', 'guided:changed', 'guided:planJob', 'guided:planChanged', 'novel:changed', 'writing:job']) expect(PHONE_EVENTS.has(e), e).toBe(true)
  })

  it('recognises the refusals of an older computer', () => {
    expect(isGuidedRefusal('That is not available from the phone.')).toBe(true)
    expect(isGuidedRefusal('That is not available yet.')).toBe(true)
    expect(isGuidedRefusal('Error: that is NOT available from the phone. (guided:get)')).toBe(true)
    expect(isGuidedRefusal('That is not available from here.')).toBe(false)
    expect(isGuidedRefusal('Something else')).toBe(false)
    expect(GUIDED_PHONE_UPDATE_MESSAGE).toBe('Update RulZ LLM Suite on the computer to use guided writing from the phone.')
  })

  it('shares only phone-safe imports (guided.ts, guidedTemplates.ts and guidedScene.ts)', () => {
    const allowed = new Set(['./novel', './adventure', './novelText', './novelOutline', './novelState', './guided', './guidedPlan', './guidedScene'])
    for (const file of ['guided.ts', 'guidedTemplates.ts', 'guidedScene.ts']) {
      const src = readFileSync(resolve(__dirname, '../src/shared', file), 'utf8')
      const specs = [...src.matchAll(/^\s*(?:import|export)\b[^'"\n]*?from\s+['"]([^'"]+)['"]/gm)].map((m) => m[1])
      for (const s of specs) expect(allowed.has(s), `${file} imports ${s}`).toBe(true)
      expect(src).not.toMatch(/node:/)
      expect(src).not.toMatch(/\.\/(types|frontMatter|cloud)'/)
    }
  })
})

describe('S3: setup keys autoQuestions and draftMethod', () => {
  it('leaves a file without them byte for byte as it was', () => {
    const r = parseGuidedStory(serializeGuidedStory(STORY))
    if (!('story' in r)) throw new Error('expected a story')
    expect('autoQuestions' in r.story.setup).toBe(false)
    expect('draftMethod' in r.story.setup).toBe(false)
    expect(guidedAutoQuestions(r.story.setup)).toBe(true)
    expect(guidedDraftMethod(r.story.setup)).toBe('beats')
  })

  it('keeps good values and reads wrong ones as null', () => {
    const good = parseGuidedStory(JSON.stringify({ ...STORY, setup: { ...STORY.setup, autoQuestions: false, draftMethod: 'whole' } }))
    if (!('story' in good)) throw new Error('expected a story')
    expect(good.story.setup).toMatchObject({ autoQuestions: false, draftMethod: 'whole' })
    expect(guidedAutoQuestions(good.story.setup)).toBe(false)
    expect(guidedDraftMethod(good.story.setup)).toBe('whole')
    const again = JSON.parse(serializeGuidedStory(good.story)).setup
    expect(again).toMatchObject({ autoQuestions: false, draftMethod: 'whole' })
    const bad = parseGuidedStory(JSON.stringify({ ...STORY, setup: { ...STORY.setup, autoQuestions: 'yes', draftMethod: 'fast' } }))
    if (!('story' in bad)) throw new Error('expected a story')
    expect(bad.story.setup).toMatchObject({ autoQuestions: null, draftMethod: null })
    expect(guidedAutoQuestions(bad.story.setup)).toBe(true)
    expect(guidedDraftMethod(bad.story.setup)).toBe('beats')
    expect(cleanSetup({ autoQuestions: null, draftMethod: null })).toMatchObject({ autoQuestions: null, draftMethod: null })
  })

  it('checkSetupPatch accepts the new keys and refuses wrong values and unknown keys', () => {
    expect(checkSetupPatch({ autoQuestions: false, draftMethod: 'whole' })).toEqual({ autoQuestions: false, draftMethod: 'whole' })
    expect(checkSetupPatch({ autoQuestions: null, draftMethod: null })).toEqual({ autoQuestions: null, draftMethod: null })
    expect(checkSetupPatch({ autoQuestions: true, draftMethod: 'beats', length: 'short', chapters: 4 })).toEqual({ autoQuestions: true, draftMethod: 'beats', length: 'short', chapters: 4 })
    expect(() => checkSetupPatch({ autoQuestions: 'on' })).toThrow('Automatic questions')
    expect(() => checkSetupPatch({ draftMethod: 'fast' })).toThrow('draft method')
    expect(() => checkSetupPatch({ chapters: 0 })).toThrow('Chapters must be')
    expect(() => checkSetupPatch({ fancy: 1 })).toThrow('"fancy" is not a guided story setting.')
    expect(() => checkSetupPatch(null)).toThrow('missing')
    expect(checkSetupPatch({ planning: 'full', continuityModelId: '  ' })).toEqual({ planning: 'full', continuityModelId: null })
  })
})

describe('S3: RunContext.guided (novelRun.ts)', () => {
  const outline: NovelOutline = {
    format: 1,
    chapters: [
      {
        id: 'c1',
        title: 'One',
        act: '',
        summary: '',
        summaryOf: '',
        scenes: [
          { id: 's1', title: 'Ferry', file: 's1.md', beats: 'Mara crosses.', summary: 'Mara crosses.', summaryOf: '', status: 'draft', pov: 'mara', present: [], sticky: [], targetWords: null },
          { id: 's2', title: 'Dock', file: 's2.md', beats: 'They land.', summary: '', summaryOf: '', status: 'beats', pov: 'mara', present: [], sticky: [], targetWords: 1200 }
        ]
      }
    ]
  }
  const ctx = (over: Partial<RunContext> = {}): RunContext => ({
    action: 'draftScene',
    project: defaultProject('Test'),
    style: 'Plain.',
    outline,
    bible: [entry('mara', 'character', 'Mara keeps the light.')],
    sceneId: 's2',
    sceneHashes: {},
    text: '',
    cursor: 0,
    selection: null,
    note: '',
    previousText: 'The ferry bumped the dock.',
    contextLength: 8192,
    templateOverhead: 20,
    ...over
  })
  const count = async (t: string): Promise<number> => Math.ceil(t.length / 4)

  it('builds the same request when guided is not set (absent or undefined)', async () => {
    const a = await buildRequest(ctx(), count)
    const b = await buildRequest(ctx({ guided: undefined }), count)
    expect(JSON.stringify(b)).toBe(JSON.stringify(a))
    // Unset, the system text is still the action's own (the renderer-novel tests pin the rest of the request).
    expect(a.input.system.text).toBe(systemText('draftScene', 'Plain.', defaultProject('Test').povTense))
    for (const action of ['continue', 'summarizeScene', 'updateState'] as const) {
      const x = await buildRequest(ctx({ action }), count)
      const y = await buildRequest(ctx({ action, guided: undefined }), count)
      expect(JSON.stringify(y)).toBe(JSON.stringify(x))
    }
  })

  it('uses the guided task and the system text of the named action, and counts the task before fitting', async () => {
    const plain = await buildRequest(ctx(), count)
    const task = 'Ask the author up to 5 questions about this scene.'
    const g = await buildRequest(ctx({ guided: { task, system: 'summarizeScene' } }), count)
    expect(g.input.task.text).toBe(task)
    expect(g.input.task.tokens).toBe(await count(task))
    expect(g.input.task.text).not.toBe(plain.input.task.text)
    const sys = await buildRequest(ctx({ action: 'summarizeScene' }), count)
    expect(g.input.system.text).toBe(sys.input.system.text)
    // The rest of the request (scene card, previous text) is the draftScene request's.
    expect(g.input.scene.text).toBe(plain.input.scene.text)
    expect(g.input.action).toBe('draftScene')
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
    // 0.59.0 (14): Canon rules after World and rules, Act guide before Chapter guide.
    expect(c.items.map((i) => i.id)).toEqual(['overview', 'style', 'characters', 'places', 'world', 'canonRules', 'groups', 'items', 'actGuide', 'chapterGuide', 'write'])
    // S2: the chapter guide is missing until a first chapter exists; Write is missing until Ready to write is.
    expect(c.items.map((i) => i.status)).toEqual(['missing', 'missing', 'missing', 'missing', 'optional', 'optional', 'optional', 'optional', 'optional', 'missing', 'missing'])
    // Without the computer's actsCanon (a phone on an older computer) the two are left out.
    expect(guidedChecklist(state([]), [], STORY, null, false).items.map((i) => i.id)).toEqual([
      'overview',
      'style',
      'characters',
      'places',
      'world',
      'groups',
      'items',
      'chapterGuide',
      'write'
    ])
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
    expect(guidedChecklist(state([]), [], null).items).toHaveLength(11)
  })
})

describe('S4 story settings and book types (12.1, 12.3)', () => {
  it('reads the four new keys with their defaults', () => {
    expect(guidedSkipQuestions({})).toBe(false)
    expect(guidedSkipQuestions({ skipQuestions: true })).toBe(true)
    expect(guidedQuestionsPerRound({})).toBe(5)
    expect(guidedQuestionsPerRound({ questionsPerRound: 8 })).toBe(8)
    expect(guidedQuestionsPerRound({ questionsPerRound: 9 })).toBe(5)
    expect(guidedBookAuthor({})).toBeNull()
    expect(guidedBookAuthor({ bookAuthor: '  A. Writer ' })).toBe('A. Writer')
    expect(guidedBookLanguage({})).toBe('en')
    expect(guidedBookLanguage({ bookLanguage: 'pt-BR' })).toBe('pt-BR')
    expect(guidedBookLanguage({ bookLanguage: 'not a tag' })).toBe('en')
  })

  it('cleanSetup keeps missing keys missing and reads wrong values as null', () => {
    expect(cleanSetup(STORY.setup)).toEqual(STORY.setup)
    expect(serializeGuidedStory(STORY)).not.toContain('skipQuestions')
    const c = cleanSetup({ ...STORY.setup, skipQuestions: 'yes', questionsPerRound: 0, bookAuthor: 'a\nb', bookLanguage: 'english' })
    expect(c).toMatchObject({ skipQuestions: null, questionsPerRound: null, bookAuthor: null, bookLanguage: null })
    const ok = cleanSetup({ ...STORY.setup, skipQuestions: true, questionsPerRound: 1, bookAuthor: ' Me ', bookLanguage: 'de' })
    expect(ok).toMatchObject({ skipQuestions: true, questionsPerRound: 1, bookAuthor: 'Me', bookLanguage: 'de' })
  })

  it('checkSetupPatch takes the new keys and refuses wrong values with a sentence', () => {
    expect(checkSetupPatch({ skipQuestions: true, questionsPerRound: 8, bookAuthor: ' Me ', bookLanguage: 'zh-Hant-TW' })).toEqual({
      skipQuestions: true,
      questionsPerRound: 8,
      bookAuthor: 'Me',
      bookLanguage: 'zh-Hant-TW'
    })
    expect(checkSetupPatch({ bookAuthor: '   ' })).toEqual({ bookAuthor: null })
    expect(checkSetupPatch({ questionsPerRound: null, bookLanguage: null })).toEqual({ questionsPerRound: null, bookLanguage: null })
    expect(() => checkSetupPatch({ questionsPerRound: 9 })).toThrow('Questions per round must be a whole number from 1 to 8.')
    expect(() => checkSetupPatch({ questionsPerRound: 2.5 })).toThrow('Questions per round must be a whole number from 1 to 8.')
    expect(() => checkSetupPatch({ bookAuthor: 'x'.repeat(201) })).toThrow('The author name must be 1 to 200 characters on one line.')
    expect(() => checkSetupPatch({ bookAuthor: 'a\nb' })).toThrow('The author name must be 1 to 200 characters on one line.')
    expect(() => checkSetupPatch({ bookLanguage: 'e' })).toThrow('The language must be a language tag such as en, de or pt-BR.')
    expect(() => checkSetupPatch({ skipQuestions: 'on' })).toThrow()
  })

  it('an older computer refusing a new key counts as a refusal', () => {
    expect(isGuidedRefusal('"bookLanguage" is not a guided story setting.')).toBe(true)
  })

  it('every book result carries saved (structural)', () => {
    const results: GuidedBookResult[] = [
      { ok: true, files: ['Book.epub'], warnings: [], saved: null },
      { ok: false, reason: 'error', error: 'x', saved: STORY }
    ]
    const text: GuidedBookTextResult = { ok: false, reason: 'tooLong', message: 'm', chars: 9, saved: null }
    expect(results.map((r) => r.saved)).toEqual([null, STORY])
    expect(text.saved).toBeNull()
    // @ts-expect-error saved is required on every variant
    const missing: GuidedBookResult = { ok: true, files: [], warnings: [] }
    expect(missing.ok).toBe(true)
  })
})
