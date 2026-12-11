// The planning prompts, schemas and reply readers (src/shared/guidedPlanPrompts.ts, docs/guided-writing-design.md 10.3):
// budgets, refusals, the Story check reader and its Open targets, the chapter guide and earlier scene lists.
import { describe, expect, it } from 'vitest'
import type { GuidedScenesProposal } from '../src/shared/guided'
import {
  chapterGuideText,
  chaptersBudget,
  earlierListParts,
  looksLikeRefusal,
  OUTLINE_CHAPTERS_SCHEMA,
  parseStoryCheck,
  planChaptersPrompt,
  planScenesPrompt,
  REDO_CHAPTER_SCHEMA,
  redoChapterPrompt,
  resolveCheckTarget,
  scenesBudget,
  STORY_CHECK_SCHEMA,
  storyCheckPrompt,
  storySoFarPart
} from '../src/shared/guidedPlanPrompts'
import type { BibleEntry, BibleKind, NovelChapter, NovelOutline, NovelScene } from '../src/shared/novel'

function entry(id: string, kind: BibleKind, name = id, aliases: string[] = []): BibleEntry {
  return { id, name, kind, aliases, triggers: [], priority: 50, always: false, body: 'text', problems: [] }
}

function scene(id: string, over: Partial<NovelScene> = {}): NovelScene {
  return { id, title: id, file: `${id}.md`, beats: '', summary: '', summaryOf: '', pov: null, present: [], sticky: [], status: 'idea', targetWords: null, ...over } as NovelScene
}

function chapter(id: string, scenes: NovelScene[], over: Partial<NovelChapter> = {}): NovelChapter {
  return { id, title: id, act: '', summary: '', summaryOf: '', scenes, ...over } as NovelChapter
}

const OUTLINE: NovelOutline = {
  format: 1,
  chapters: [
    chapter('c1', [scene('s1', { title: 'Boarding', beats: 'Mara boards the ferry.' }), scene('s2', { title: 'Fog', beats: 'Fog rolls in.' })], { title: 'The ferry', act: 'Act I', summary: 'She crosses.' }),
    chapter('c2', [scene('s3', { title: 'Storm', beats: 'It breaks.' })], { title: 'The storm', summary: 'It breaks.' }),
    chapter('c3', [scene('s4')], { title: 'Landfall', summary: 'They land.' })
  ]
} as NovelOutline

describe('budgets and schemas', () => {
  it('clamps the reply budgets as the design says', () => {
    expect(chaptersBudget(1)).toBe(1024)
    expect(chaptersBudget(20)).toBe(256 + 2200)
    expect(chaptersBudget(40)).toBe(256 + 4400)
    expect(chaptersBudget(100)).toBe(256 + 11_000)
    expect(chaptersBudget(150)).toBe(11_264)
    expect(scenesBudget(2)).toBe(1024)
    expect(scenesBudget(8)).toBe(256 + 1760)
    expect(scenesBudget(12)).toBe(2896)
    expect(REDO_CHAPTER_SCHEMA.properties.chapters).toMatchObject({ maxItems: 1, minItems: 1 })
    expect(OUTLINE_CHAPTERS_SCHEMA.properties.chapters).not.toHaveProperty('maxItems')
    expect(STORY_CHECK_SCHEMA.properties.findings.maxItems).toBe(10)
  })

  it('tells a refusal from other text', () => {
    expect(looksLikeRefusal("I'm sorry, but I can't help plan this story.")).toBe(true)
    expect(looksLikeRefusal('I cannot write that.')).toBe(true)
    expect(looksLikeRefusal('I can’t do that.')).toBe(true)
    expect(looksLikeRefusal('{"chapters": []} I cannot')).toBe(false)
    expect(looksLikeRefusal('Here are the chapters: one, two.')).toBe(false)
  })
})

describe('parseStoryCheck', () => {
  it('drops empty and repeated findings, reads an unknown kind as a gap, keeps at most 10', () => {
    const findings = [
      { kind: 'gap', text: 'The ring is never used.', where: 'ring' },
      { kind: 'contradiction', text: '  ', where: 'x' },
      { kind: 'weird', text: 'Joss has no part.', where: 'Joss' },
      { kind: 'gap', text: 'the ring  is never used.', where: 'chapter 2' },
      ...Array.from({ length: 12 }, (_, i) => ({ kind: 'gap', text: `Gap ${i}`, where: '' }))
    ]
    const r = parseStoryCheck('```json\n' + JSON.stringify({ findings }) + '\n```')
    expect(r.ok).toBe(true)
    if (!r.ok) return
    expect(r.value).toHaveLength(10)
    expect(r.value[0]).toEqual({ kind: 'gap', text: 'The ring is never used.', where: 'ring' })
    expect(r.value[1]).toEqual({ kind: 'gap', text: 'Joss has no part.', where: 'Joss' })
    expect(parseStoryCheck(JSON.stringify({ findings: [] }))).toEqual({ ok: true, value: [] })
    expect(parseStoryCheck('no json').ok).toBe(false)
    expect(parseStoryCheck('{"other": 1}').ok).toBe(false)
  })
})

describe('resolveCheckTarget', () => {
  const bible = [entry('story-overview', 'lore', 'Story overview'), entry('mara', 'character', 'Mara Venn', ['Mara']), entry('ring', 'other', 'The ring'), entry('note', 'lore')]
  const ctx = { bible, outline: OUTLINE, docs: [{ entryId: 'ring', template: 'item' as const }] }

  it('opens the overview, the style, entries, chapters and scenes', () => {
    expect(resolveCheckTarget('Story overview', ctx)).toEqual({ kind: 'wizard', template: 'overview', entryId: 'story-overview', fieldId: null })
    expect(resolveCheckTarget('overview.', ctx)).toMatchObject({ template: 'overview' })
    expect(resolveCheckTarget('Writing style', ctx)).toEqual({ kind: 'wizard', template: 'style', entryId: null, fieldId: null })
    expect(resolveCheckTarget('mara', ctx)).toEqual({ kind: 'wizard', template: 'character', entryId: 'mara', fieldId: null })
    expect(resolveCheckTarget('The ring', ctx)).toEqual({ kind: 'wizard', template: 'item', entryId: 'ring', fieldId: null })
    expect(resolveCheckTarget('Chapter 2', ctx)).toEqual({ kind: 'chapter', chapterId: 'c2', action: null })
    expect(resolveCheckTarget('chapter 1, scene 2', ctx)).toEqual({ kind: 'scene', chapterId: 'c1', sceneId: 's2' })
    expect(resolveCheckTarget('the storm', ctx)).toEqual({ kind: 'chapter', chapterId: 'c2', action: null })
  })

  it('gives no target for anything else', () => {
    for (const w of ['', 'chapter 9', 'chapter 1, scene 9', 'somewhere', 'note']) expect(resolveCheckTarget(w, ctx)).toBeNull()
  })
})

describe('text blocks', () => {
  it('the chapter guide leaves out blank placeholders, numbers by outline place and marks a chapter', () => {
    const o = { format: 1, chapters: [chapter('c0', [scene('b')], { title: 'Chapter 1' }), ...OUTLINE.chapters] } as NovelOutline
    const text = chapterGuideText(o, {}, { mark: { chapterId: 'c2', text: '(this one)' } })
    expect(text).not.toContain('Chapter 1: Chapter 1')
    expect(text).toContain('Chapter 2: The ferry (Act I)\nShe crosses.')
    expect(text).toContain('Chapter 3: The storm (this one)')
    const beats = chapterGuideText(OUTLINE, {}, { beats: true })
    expect(beats).toContain('  Scene 1: Boarding: Mara boards the ferry.')
  })

  it('earlier scene lists: a pending list first, the previous chapter in full, older ones as titles', () => {
    const pending = { id: 'g-aaaaaaaaaaaa', chapterId: 'c2', scenes: [{ title: 'Squall', beats: 'Waves.' }] } as unknown as GuidedScenesProposal
    const r = earlierListParts(OUTLINE, 2, [pending])
    expect(r.usedPending).toEqual(['g-aaaaaaaaaaaa'])
    expect(r.parts.map((p) => p.id)).toEqual(['list:c1', 'list:c2'])
    expect(r.parts[0].levels).toEqual(['### Chapter 1: The ferry - scene list\n- Boarding\n- Fog'])
    expect(r.parts[1].levels[0]).toBe('### Chapter 2: The storm - scene list (waiting for approval)\n- Squall: Waves.')
    expect(r.parts[1].levels[1]).toBe('### Chapter 2: The storm - scene list (waiting for approval)\n- Squall')
    expect(r.parts.every((p) => !p.protect)).toBe(true)
  })

  it('the story so far shortens to the last three items', () => {
    expect(storySoFarPart([])).toBeNull()
    const items = Array.from({ length: 5 }, (_, i) => ({ label: `Chapter ${i + 1}`, content: `Recap ${i + 1}` }))
    const p = storySoFarPart(items)
    expect(p?.levels).toHaveLength(2)
    expect(p?.levels[1]).not.toContain('Recap 2')
    expect(p?.levels[1]).toContain('Recap 5')
  })
})

describe('prompts', () => {
  const common = { style: 'Plain prose.', povTense: 'Close third, past', context: '## Story overview\nA ferry.', note: 'More storms.' }

  it('Plan chapters: the whole story when there are none, else keep them; the ending; the S0 task text and schema', () => {
    const none = planChaptersPrompt({ ...common, existing: [], endingValue: 'How it ends: I know the ending.\nShe stays.', count: 3 })
    expect(none.system).toContain('Plain prose.')
    expect(none.system).toContain('Close third, past')
    expect(none.user).toContain('Plan the whole story from beginning to end.')
    expect(none.user).toContain('The story ends like this: She stays.')
    expect(none.user).toContain('Outline 3 chapters for the novel')
    expect(none.user).toContain("The author's note: More storms.")
    expect(none.schema).toBe(OUTLINE_CHAPTERS_SCHEMA)
    expect(none.maxTokens).toBe(chaptersBudget(3))
    const some = planChaptersPrompt({ ...common, existing: [OUTLINE.chapters[0]], endingValue: 'How it ends: let the AI suggest one.', count: 2 })
    expect(some.user).toContain('Keep them; the new chapters come after them')
    expect(some.user).toContain('Chapter 1: The ferry (Act I)')
    expect(some.user).toContain('choose an ending')
    expect(planChaptersPrompt({ ...common, existing: [], endingValue: 'How it ends: decide later.', count: 2 }).user).not.toContain('ends like this')
  })

  it('Redo, Plan scenes and Story check carry their parts', () => {
    const redo = redoChapterPrompt({ ...common, guide: 'GUIDE', chapterNumber: 2, sceneList: '- Storm: It breaks.' })
    expect(redo.user).toContain('Write chapter 2 again')
    expect(redo.user).toContain('## Scenes of chapter 2\n- Storm: It breaks.')
    expect(redo.schema).toBe(REDO_CHAPTER_SCHEMA)
    const sc = planScenesPrompt({ ...common, guide: 'GUIDE', chapterNumber: 3, chapterTitle: 'Landfall', entryIds: 'Bible entries (use their ids for pov and present):\n- Mara', count: 2 })
    expect(sc.user).toContain('Plan only chapter 3: Landfall. Later chapters are listed so you do not use their events.')
    expect(sc.user).toContain('Outline 2 scenes for this chapter.')
    expect(sc.user).toContain('Bible entries (use their ids')
    expect(sc.maxTokens).toBe(scenesBudget(2))
    const check = storyCheckPrompt({ style: '', povTense: '', context: 'CTX', guide: 'GUIDE' })
    expect(check.user).toContain('gaps and contradictions')
    expect(check.schema).toBe(STORY_CHECK_SCHEMA)
    expect(check.maxTokens).toBe(2048)
  })
})
