import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
// guidedPlan first: this file enters the guided.ts <-> guidedPlan.ts cycle from the guidedPlan side.
import {
  chapterKey,
  chapterPlanState,
  emptyPlan,
  guidedReplaceRefusal,
  hasPendingScenes,
  isApplied,
  isProposalId,
  lengthDefaults,
  newProposalId,
  parsePlanFile,
  planApplyOps,
  prunePlan,
  readiness,
  removeProposals,
  REPLACE_BASIS_FIELDS,
  replaceBasisExpect,
  replaceBasisOf,
  replaceUnfinished,
  serializePlanFile,
  storySize
} from '@shared/guidedPlan'
import {
  cleanSetup,
  DEFAULT_GUIDED_SETUP,
  GUIDED_SIZE_LIMITS,
  guidedChecklist,
  guidedSizeProblem,
  parseGuidedStory,
  PHONE_GUIDED_CHANNELS,
  serializeGuidedStory,
  type GuidedApplyRequest,
  type GuidedChaptersProposal,
  type GuidedDocRef,
  type GuidedPlanFile,
  type GuidedRedoProposal,
  type GuidedScenesProposal,
  type GuidedStory
} from '@shared/guided'
import { applyOutlineOps, checkOutlineExpect, isBlankChapter, isOutlineConflict, OutlineConflictError } from '@shared/novelOutline'
import type { BibleEntry, BibleKind, NovelChapter, NovelOutline, NovelProjectState, NovelScene } from '@shared/novel'
import { PHONE_EVENTS, PHONE_INVOKE } from '@shared/phone'

// ---------------------------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------------------------

function scene(id: string, over: Partial<NovelScene> = {}): NovelScene {
  return { id, title: 'Scene 1', file: `${id}.md`, beats: '', summary: '', summaryOf: '', status: 'idea', pov: null, present: [], sticky: [], targetWords: null, ...over }
}

function chapter(id: string, scenes: NovelScene[], over: Partial<NovelChapter> = {}): NovelChapter {
  return { id, title: 'Chapter 1', act: '', summary: '', summaryOf: '', scenes, ...over }
}

/** What novel:createProject makes: "Chapter 1" with a blank "Scene 1". */
function placeholderOutline(): NovelOutline {
  return { format: 1, chapters: [chapter('c-blank', [scene('s-blank')])] }
}

function entry(id: string, kind: BibleKind, body = 'text'): BibleEntry {
  return { id, name: id, kind, aliases: [], triggers: [], priority: 50, always: false, body, problems: [] }
}

type State = Pick<NovelProjectState, 'bible' | 'style' | 'outline' | 'words' | 'project'>

function state(over: Partial<{ bible: BibleEntry[]; style: string; outline: NovelOutline; words: Record<string, number>; povTense: string }> = {}): State {
  return {
    bible: over.bible ?? [],
    style: { path: 'style.md', text: over.style ?? '', hash: '', meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null },
    outline: over.outline ?? placeholderOutline(),
    words: over.words ?? {},
    project: { povTense: over.povTense ?? '' } as NovelProjectState['project']
  }
}

function story(planning: 'chapters' | 'full' = 'chapters'): GuidedStory {
  return { format: 1, rev: 1, createdAt: '', setup: { ...DEFAULT_GUIDED_SETUP, planning } }
}

/** A project where every Ready to write item holds (with planning 'full' too). */
function readyState(): State {
  return state({
    bible: [entry('story-overview', 'lore', 'Intro.\n\n## Premise\nMara must cross.'), entry('mara', 'character')],
    style: 'Plain prose.',
    povTense: 'Close third, past tense',
    outline: {
      format: 1,
      chapters: [chapter('c1', [scene('s1', { beats: 'Mara boards.' }), scene('s2', { beats: 'The storm.' })], { title: 'The ferry', summary: 'She crosses.' })]
    }
  })
}

const base = { jobId: 'j-1', at: '2026-12-10T10:00:00.000Z', modelId: 'm-1', note: '', warnings: [] as string[] }

function chaptersProposal(): GuidedChaptersProposal {
  return {
    ...base,
    id: 'g-aaaaaaaaaaaa',
    kind: 'chapters',
    basisChapterIds: ['c-blank'],
    chapters: [
      { key: 'c-new001', sceneKey: 's-new001', title: 'The ferry', act: 'Act I', summary: 'Mara crosses.' },
      { key: 'c-new002', sceneKey: 's-new002', title: 'The storm', act: 'Act I', summary: 'It breaks.' },
      { key: 'c-new003', sceneKey: 's-new003', title: 'Landfall', act: 'Act II', summary: 'Ashore.' }
    ]
  }
}

function plannedOutline(): NovelOutline {
  return {
    format: 1,
    chapters: [
      chapter('c1', [scene('s1', { title: 'Old plan', beats: 'Old beats.' }), scene('s2')], { title: 'The ferry', summary: 'She crosses.' }),
      chapter('c2', [scene('s3', { beats: 'Something.' })], { title: 'The storm', summary: 'It breaks.' })
    ]
  }
}

function scenesProposal(over: Partial<GuidedScenesProposal> = {}): GuidedScenesProposal {
  const o = plannedOutline()
  return {
    ...base,
    id: 'g-bbbbbbbbbbbb',
    kind: 'scenes',
    chapterId: 'c1',
    basis: { sceneIds: ['s1', 's2'], chapterKey: chapterKey(o.chapters[0]) },
    replace: ['s1'],
    scenes: [
      { key: 's-k00001', title: 'Boarding', beats: 'Mara boards.', pov: 'mara', present: ['mara', 'joss'], missingPov: null, missingPresent: [], targetWords: 3750 },
      { key: 's-k00002', title: 'Squall', beats: 'The squall hits.', pov: null, present: [], missingPov: null, missingPresent: ['Oskar'], targetWords: 3750 }
    ],
    usedPending: [],
    staleBasis: null,
    ...over
  }
}

function redoProposal(): GuidedRedoProposal {
  return {
    ...base,
    id: 'g-cccccccccccc',
    kind: 'redo',
    chapterId: 'c2',
    basis: { title: 'The storm', act: '', summary: 'It breaks.' },
    chapter: { title: 'The squall', act: 'Act I', summary: 'It breaks harder.' }
  }
}

// ---------------------------------------------------------------------------------------------
// Story size
// ---------------------------------------------------------------------------------------------

describe('story size', () => {
  it('gives the defaults of each length', () => {
    // 0.58.0 (13): each preset's scene range is exact.
    expect(lengthDefaults('short')).toEqual({ chapters: 3, scenesPerChapter: 2, wordsPerScene: 1800, sceneRange: { min: 2, max: 2 } })
    expect(lengthDefaults('novella')).toEqual({ chapters: 8, scenesPerChapter: 3, wordsPerScene: 2250, sceneRange: { min: 3, max: 3 } })
    expect(lengthDefaults('novel')).toEqual({ chapters: 20, scenesPerChapter: 2, wordsPerScene: 3750, sceneRange: { min: 2, max: 2 } })
  })

  it('takes each number from the setup, or the default for null, missing or bad values', () => {
    expect(storySize({ ...DEFAULT_GUIDED_SETUP, length: 'short' })).toEqual(lengthDefaults('short'))
    expect(storySize({ length: 'novella' })).toEqual(lengthDefaults('novella'))
    expect(storySize({ length: 'novel', chapters: 6, scenesPerChapter: null, wordsPerScene: 900 })).toEqual({
      chapters: 6,
      scenesPerChapter: 2,
      wordsPerScene: 900,
      sceneRange: { min: 2, max: 2 }
    })
    expect(storySize({ length: 'short', chapters: 101, scenesPerChapter: 2.5, wordsPerScene: 299 })).toEqual(lengthDefaults('short'))
  })

  it('reads an S1 setup without the keys as null, and wrong values as null', () => {
    expect(cleanSetup({ planning: 'full', length: 'short', continuityModelId: null })).toEqual({
      planning: 'full',
      length: 'short',
      continuityModelId: null,
      chapters: null,
      scenesPerChapter: null,
      wordsPerScene: null
    })
    for (const bad of [0, 101, 2.5, '8', true, -1, Number.NaN]) {
      expect(cleanSetup({ chapters: bad }).chapters).toBeNull()
    }
    expect(cleanSetup({ scenesPerChapter: 13 }).scenesPerChapter).toBeNull()
    expect(cleanSetup({ wordsPerScene: 10_001 }).wordsPerScene).toBeNull()
    expect(cleanSetup({ chapters: 40, scenesPerChapter: 1, wordsPerScene: 300 })).toMatchObject({ chapters: 40, scenesPerChapter: 1, wordsPerScene: 300 })
    expect(DEFAULT_GUIDED_SETUP).toMatchObject({ chapters: null, scenesPerChapter: null, wordsPerScene: null })
  })

  it('keeps unknown setup keys and round trips the numbers through guided.json', () => {
    const text = JSON.stringify({ format: 1, rev: 2, createdAt: 'x', setup: { planning: 'full', length: 'novel', chapters: 12, future: 'y' } })
    const r = parseGuidedStory(text)
    if (!('story' in r)) throw new Error('expected a story')
    expect(r.story.setup).toMatchObject({ chapters: 12, scenesPerChapter: null, wordsPerScene: null, future: 'y' })
    const again = JSON.parse(serializeGuidedStory(r.story)) as { setup: Record<string, unknown> }
    expect(again.setup).toMatchObject({ chapters: 12, scenesPerChapter: null, future: 'y' })
  })

  it('names the limits for a value that cannot be saved', () => {
    expect(GUIDED_SIZE_LIMITS).toEqual({ chapters: [1, 100], scenesPerChapter: [1, 12], wordsPerScene: [300, 10_000] })
    expect(guidedSizeProblem('chapters', null)).toBeNull()
    expect(guidedSizeProblem('chapters', 100)).toBeNull()
    expect(guidedSizeProblem('chapters', 0)).toBe('Chapters must be a whole number from 1 to 100.')
    expect(guidedSizeProblem('chapters', 101)).toBe('Chapters must be a whole number from 1 to 100.')
    expect(guidedSizeProblem('scenesPerChapter', 2.5)).toBe('Scenes per chapter must be a whole number from 1 to 12.')
    expect(guidedSizeProblem('wordsPerScene', 'lots')).toBe('Words per scene must be a whole number from 300 to 10,000.')
  })
})

// ---------------------------------------------------------------------------------------------
// Chapter state
// ---------------------------------------------------------------------------------------------

describe('chapterPlanState', () => {
  it('goes by the first matching row', () => {
    expect(chapterPlanState(placeholderOutline().chapters[0], {})).toBe('blank')
    const planned = chapter('c', [scene('a', { beats: 'x' }), scene('b', { beats: 'y' })], { title: 'Ferry' })
    expect(chapterPlanState(planned, {})).toBe('planned')
    expect(chapterPlanState(planned, { 'manuscript/b.md': 12 })).toBe('written')
    // A written scene wins over everything, even in an otherwise blank chapter.
    expect(chapterPlanState(placeholderOutline().chapters[0], { 'manuscript/s-blank.md': 3 })).toBe('written')
    // A scene without beats, or a blank one next to planned ones.
    expect(chapterPlanState(chapter('c', [scene('a', { beats: 'x' }), scene('b')], { title: 'Ferry' }), {})).toBe('unplanned')
    expect(chapterPlanState(chapter('c', [scene('a')], { summary: 'A synopsis.' }), {})).toBe('unplanned')
  })

  it('makes a deterministic chapter key from title, act and synopsis', () => {
    const c = chapter('c', [], { title: 'A', act: 'B', summary: 'C' })
    expect(chapterKey(c)).toBe('["A","B","C"]')
    expect(chapterKey({ ...c, summary: 'D' })).not.toBe(chapterKey(c))
    expect(chapterKey(chapter('other', [scene('x')], { title: 'A', act: 'B', summary: 'C' }))).toBe(chapterKey(c))
  })

  it('flags a waiting scene list without changing the state', () => {
    const plan: GuidedPlanFile = { ...emptyPlan(), scenes: [scenesProposal()] }
    expect(hasPendingScenes(plan, 'c1')).toBe(true)
    expect(hasPendingScenes(plan, 'c2')).toBe(false)
    expect(hasPendingScenes(null, 'c1')).toBe(false)
  })
})

// ---------------------------------------------------------------------------------------------
// plan.json
// ---------------------------------------------------------------------------------------------

describe('plan.json', () => {
  it('makes and checks proposal ids', () => {
    const id = newProposalId()
    expect(isProposalId(id)).toBe(true)
    expect(newProposalId()).not.toBe(id)
    expect(isProposalId('g-short')).toBe(false)
    expect(isProposalId('../etc')).toBe(false)
  })

  it('round trips, known keys first, LF with a trailing newline, unknown keys kept', () => {
    const plan: GuidedPlanFile = { ...emptyPlan(), rev: 4, chapters: chaptersProposal(), scenes: [scenesProposal()], future: { a: 1 }, synopses: { c1: 'Was.' } }
    const text = serializePlanFile(plan)
    expect(text.endsWith('}\n')).toBe(true)
    expect(text).not.toMatch(/\r/)
    expect(Object.keys(JSON.parse(text) as object)).toEqual(['format', 'rev', 'chapters', 'redo', 'scenes', 'check', 'future', 'synopses'])
    expect(parsePlanFile(text)).toEqual({ plan })
    expect(parsePlanFile(String.fromCharCode(0xfeff) + text)).toEqual({ plan })
  })

  it('reports a damaged or newer file and never defaults it', () => {
    expect(parsePlanFile('{ nope')).toEqual({ damaged: 'The plan file is not valid JSON.' })
    expect(parsePlanFile('[]')).toEqual({ damaged: 'The plan file is not a JSON object.' })
    expect(parsePlanFile('{"rev":0}')).toEqual({ damaged: 'The plan file has no valid "format".' })
    expect(parsePlanFile('{"format":2,"rev":0}')).toEqual({ damaged: 'The plan file was made by a newer version of RulZ LLM Suite.' })
    expect(parsePlanFile('{"format":1,"rev":-1}')).toEqual({ damaged: 'The plan file has no valid "rev".' })
  })

  it('reads missing lists as empty and leaves out entries that are not proposals', () => {
    const r = parsePlanFile(JSON.stringify({ format: 1, rev: 0, redo: [{ kind: 'scenes' }, 5], scenes: 'x', chapters: { kind: 'redo' }, check: [] }))
    expect(r).toEqual({ plan: { format: 1, rev: 0, chapters: null, redo: [], scenes: [], check: null } })
    const s = scenesProposal() as unknown as Record<string, unknown>
    delete s.usedPending
    delete s.staleBasis
    const r2 = parsePlanFile(JSON.stringify({ format: 1, rev: 0, scenes: [s] }))
    if (!('plan' in r2)) throw new Error('expected a plan')
    expect(r2.plan.scenes[0]).toMatchObject({ usedPending: [], staleBasis: null })
  })
})

// ---------------------------------------------------------------------------------------------
// Applied, removed, pruned
// ---------------------------------------------------------------------------------------------

describe('isApplied, removeProposals and prunePlan', () => {
  it('counts a chapters or scenes proposal as applied when any key is in the outline', () => {
    const o = placeholderOutline()
    expect(isApplied(chaptersProposal(), o)).toBe(false)
    o.chapters.push(chapter('c-new002', [scene('s-new002')]))
    expect(isApplied(chaptersProposal(), o)).toBe(true)
    const req: GuidedApplyRequest = { folder: 'f', proposalId: 'g-aaaaaaaaaaaa', kind: 'chapters', chapters: [chaptersProposal().chapters[0]] }
    expect(isApplied(chaptersProposal(), o, req)).toBe(false)
    const p = plannedOutline()
    expect(isApplied(scenesProposal(), p)).toBe(false)
    p.chapters[0].scenes.push(scene('s-k00002'))
    expect(isApplied(scenesProposal(), p)).toBe(true)
  })

  it('counts a redo as applied when the three fields equal its text', () => {
    const o = plannedOutline()
    expect(isApplied(redoProposal(), o)).toBe(false)
    Object.assign(o.chapters[1], { title: 'The squall', act: 'Act I', summary: 'It breaks harder.' })
    expect(isApplied(redoProposal(), o)).toBe(true)
    const edited: GuidedApplyRequest = { folder: 'f', proposalId: 'g-cccccccccccc', kind: 'redo', chapter: { title: 'Mine', act: '', summary: '' } }
    expect(isApplied(redoProposal(), o, edited)).toBe(false)
  })

  it('prunes applied and orphaned proposals, and keeps the rest (same object when nothing changes)', () => {
    const later = scenesProposal({ id: 'g-dddddddddddd', chapterId: 'c2', usedPending: ['g-bbbbbbbbbbbb'], scenes: [] })
    const plan: GuidedPlanFile = { ...emptyPlan(), chapters: chaptersProposal(), redo: [redoProposal()], scenes: [scenesProposal(), later] }
    const o = plannedOutline()
    expect(prunePlan(plan, o)).toBe(plan)

    // Applied, but the scene it replaces is still in the outline (a crash before the trash step): kept, so Accept can
    // finish it.
    o.chapters[0].scenes.push(scene('s-k00001'))
    expect(replaceUnfinished(scenesProposal(), o)).toBe(true)
    expect(prunePlan(plan, o)).toBe(plan)
    // Applied and finished: removed, and the later list's usedPending loses it with no staleBasis.
    o.chapters[0].scenes.shift()
    expect(replaceUnfinished(scenesProposal(), o)).toBe(false)
    const a = prunePlan(plan, o)
    expect(a.scenes.map((p) => p.id)).toEqual(['g-dddddddddddd'])
    expect(a.scenes[0]).toMatchObject({ usedPending: [], staleBasis: null })
    expect(a.redo).toHaveLength(1)
    expect(a.chapters).not.toBeNull()

    // Orphaned: the chapter is gone. The redo for it goes too, and the list planned on it gets staleBasis.
    const gone: NovelOutline = { format: 1, chapters: [plannedOutline().chapters[1]] }
    const b = prunePlan(plan, gone)
    expect(b.scenes.map((p) => p.id)).toEqual(['g-dddddddddddd'])
    expect(b.scenes[0].usedPending).toEqual([])
    expect(b.scenes[0].staleBasis).toBe('A scene list it was planned on was not kept.')
    expect(b.redo).toHaveLength(1) // c2 still exists
    const noC2: NovelOutline = { format: 1, chapters: [plannedOutline().chapters[0]] }
    expect(prunePlan(plan, noC2).redo).toEqual([])
  })

  it('removes on Reject with staleBasis, and on Accept without', () => {
    const later = scenesProposal({ id: 'g-dddddddddddd', chapterId: 'c2', usedPending: ['g-bbbbbbbbbbbb'] })
    const plan: GuidedPlanFile = { ...emptyPlan(), rev: 7, scenes: [scenesProposal(), later] }
    const rejected = removeProposals(plan, [{ id: 'g-bbbbbbbbbbbb', how: 'rejected' }], plannedOutline())
    expect(rejected.rev).toBe(7)
    expect(rejected.scenes[0]).toMatchObject({ id: 'g-dddddddddddd', usedPending: [], staleBasis: "Chapter 1's scene list it was planned on was not kept." })
    const accepted = removeProposals(plan, [{ id: 'g-bbbbbbbbbbbb', how: 'accepted' }], plannedOutline())
    expect(accepted.scenes[0]).toMatchObject({ usedPending: [], staleBasis: null })
    expect(plan.scenes).toHaveLength(2) // the input is untouched
  })
})

// ---------------------------------------------------------------------------------------------
// planApplyOps
// ---------------------------------------------------------------------------------------------

describe('planApplyOps', () => {
  it('chapters: adds the kept cards under their keys, in order, then removes blank chapters', () => {
    const o = placeholderOutline()
    const p = chaptersProposal()
    const req: GuidedApplyRequest = { folder: 'f', proposalId: p.id, kind: 'chapters', chapters: [p.chapters[2], { ...p.chapters[0], title: 'Edited' }] }
    const r = planApplyOps({ outline: o, words: {}, proposal: p, request: req, wordsPerScene: 3750 })
    expect(r.expect).toEqual([])
    expect(r.replace).toEqual([])
    expect(r.ops).toEqual([
      { op: 'addChapter', chapterId: 'c-new003', sceneId: 's-new003', title: 'Landfall', index: null },
      { op: 'setChapter', chapterId: 'c-new003', field: 'act', value: 'Act II' },
      { op: 'setChapter', chapterId: 'c-new003', field: 'summary', value: 'Ashore.' },
      { op: 'addChapter', chapterId: 'c-new001', sceneId: 's-new001', title: 'Edited', index: null },
      { op: 'setChapter', chapterId: 'c-new001', field: 'act', value: 'Act I' },
      { op: 'setChapter', chapterId: 'c-new001', field: 'summary', value: 'Mara crosses.' },
      { op: 'removeBlankChapter', chapterId: 'c-blank' }
    ])
    const applied = applyOutlineOps(o, r.ops, [])
    expect(applied.outline.chapters.map((c) => c.id)).toEqual(['c-new003', 'c-new001'])
    expect(applied.removedFiles).toEqual(['s-blank.md'])
    expect(isApplied(p, applied.outline, req)).toBe(true)
  })

  it('chapters: a chapter that is not blank stays; bad requests are refused', () => {
    const o = placeholderOutline()
    o.chapters[0].title = 'The ferry'
    const p = chaptersProposal()
    const ok: GuidedApplyRequest = { folder: 'f', proposalId: p.id, kind: 'chapters', chapters: p.chapters }
    expect(planApplyOps({ outline: o, words: {}, proposal: p, request: ok, wordsPerScene: 1 }).ops.some((op) => op.op === 'removeBlankChapter')).toBe(false)
    const run = (req: GuidedApplyRequest) => () => planApplyOps({ outline: o, words: {}, proposal: p, request: req, wordsPerScene: 1 })
    expect(run({ ...ok, chapters: [] })).toThrow(/at least one chapter/)
    expect(run({ ...ok, chapters: [{ ...p.chapters[0], key: 'c-other' }] })).toThrow(/not part of this plan/)
    expect(run({ ...ok, chapters: [p.chapters[0], p.chapters[0]] })).toThrow(/listed twice/)
    expect(run({ ...ok, chapters: [{ ...p.chapters[0], summary: 'x'.repeat(4001) }] })).toThrow(/longer than 4,000/)
    expect(run({ ...ok, proposalId: 'g-zzzzzzzzzzzz' })).toThrow(/does not match/)
  })

  it('redo: touches one chapter only and expects the three fields of its basis', () => {
    const o = plannedOutline()
    const p = redoProposal()
    const req: GuidedApplyRequest = { folder: 'f', proposalId: p.id, kind: 'redo', chapter: { title: 'Mine', act: 'Act I', summary: 'Edited.' } }
    const r = planApplyOps({ outline: o, words: {}, proposal: p, request: req, wordsPerScene: 1 })
    expect(r.ops).toEqual([
      { op: 'setChapter', chapterId: 'c2', field: 'title', value: 'Mine' },
      { op: 'setChapter', chapterId: 'c2', field: 'act', value: 'Act I' },
      { op: 'setChapter', chapterId: 'c2', field: 'summary', value: 'Edited.' }
    ])
    expect(r.expect).toEqual([
      { chapter: 'c2', field: 'title', value: 'The storm' },
      { chapter: 'c2', field: 'act', value: '' },
      { chapter: 'c2', field: 'summary', value: 'It breaks.' }
    ])
    expect(() => checkOutlineExpect(o, r.expect)).not.toThrow()
    const after = applyOutlineOps(o, r.ops, []).outline
    expect(after.chapters[0]).toEqual(o.chapters[0])
    expect(after.chapters[1].scenes).toEqual(o.chapters[1].scenes)
    // An Editor change since the plan is a conflict.
    o.chapters[1].summary = 'Changed in the Editor.'
    expect(() => checkOutlineExpect(o, r.expect)).toThrow(OutlineConflictError)
  })

  it('scenes: adds under the keys with the setup size, removes blank scenes, expects the basis', () => {
    const o = plannedOutline()
    const p = scenesProposal()
    const req: GuidedApplyRequest = { folder: 'f', proposalId: p.id, kind: 'scenes', scenes: [p.scenes[1], { ...p.scenes[0], pov: null }] }
    const r = planApplyOps({ outline: o, words: {}, proposal: p, request: req, wordsPerScene: 2000 })
    expect(r.replace).toEqual(['s1'])
    // No replaceBasis (an older file): every outline field of the replaced scene as it is now.
    expect(r.expect).toEqual([
      { chapterScenes: 'c1', sceneIds: ['s1', 's2'] },
      { scene: 's1', field: 'title', value: 'Old plan' },
      { scene: 's1', field: 'beats', value: 'Old beats.' },
      { scene: 's1', field: 'summary', value: '' },
      { scene: 's1', field: 'summaryOf', value: '' },
      { scene: 's1', field: 'status', value: 'idea' },
      { scene: 's1', field: 'pov', value: null },
      { scene: 's1', field: 'present', value: [] },
      { scene: 's1', field: 'sticky', value: [] },
      { scene: 's1', field: 'targetWords', value: null }
    ])
    expect(r.ops.slice(0, 5)).toEqual([
      { op: 'addScene', chapterId: 'c1', sceneId: 's-k00002', title: 'Squall', index: null, beats: 'The squall hits.' },
      { op: 'setScene', sceneId: 's-k00002', field: 'pov', value: null },
      { op: 'setScene', sceneId: 's-k00002', field: 'present', value: [] },
      { op: 'setScene', sceneId: 's-k00002', field: 'targetWords', value: 2000 },
      { op: 'setScene', sceneId: 's-k00002', field: 'status', value: 'beats' }
    ])
    expect(r.ops.at(-1)).toEqual({ op: 'removeBlankScene', sceneId: 's2' })
    checkOutlineExpect(o, r.expect)
    const applied = applyOutlineOps(o, r.ops, [])
    expect(applied.outline.chapters[0].scenes.map((s) => s.id)).toEqual(['s1', 's-k00002', 's-k00001'])
    expect(applied.outline.chapters[0].scenes[2]).toMatchObject({ pov: null, present: ['mara', 'joss'], targetWords: 2000, status: 'beats' })
    expect(applied.removedFiles).toEqual(['s2.md'])
    expect(applied.outline.chapters[1]).toEqual(o.chapters[1])
  })

  it('scenes: a structural change since the plan is a conflict; force bases it on the chapter as it is now', () => {
    const o = plannedOutline()
    o.chapters[0].scenes.push(scene('s9', { title: 'Typed later', beats: 'Mine.' }))
    const p = scenesProposal()
    const req: GuidedApplyRequest = { folder: 'f', proposalId: p.id, kind: 'scenes', scenes: p.scenes }
    const plain = planApplyOps({ outline: o, words: {}, proposal: p, request: req, wordsPerScene: 1 })
    expect(() => checkOutlineExpect(o, plain.expect)).toThrow(OutlineConflictError)
    const forced = planApplyOps({ outline: o, words: {}, proposal: p, request: { ...req, force: true }, wordsPerScene: 1 })
    expect(forced.replace).toEqual(['s1', 's9'])
    expect(forced.expect[0]).toEqual({ chapterScenes: 'c1', sceneIds: ['s1', 's2', 's9'] })
    expect(() => checkOutlineExpect(o, forced.expect)).not.toThrow()
    // A retry after the outline write landed: the scenes this Accept added are never replaced.
    const landed = applyOutlineOps(o, forced.ops, []).outline
    const retry = planApplyOps({ outline: landed, words: {}, proposal: p, request: { ...req, force: true }, wordsPerScene: 1 })
    expect(retry.replace).toEqual(['s1', 's9'])
    expect(isApplied(p, landed, req)).toBe(true)
  })

  it('scenes: an edit of a replaced scene between planning and Accept is a conflict (replaceBasis)', () => {
    const o = plannedOutline()
    o.chapters[0].scenes[0].beats = 'Edited after the plan.'
    const p = scenesProposal({ replaceBasis: [{ id: 's1', title: 'Old plan', beats: 'Old beats.' }] })
    const req: GuidedApplyRequest = { folder: 'f', proposalId: p.id, kind: 'scenes', scenes: p.scenes }
    const r = planApplyOps({ outline: o, words: {}, proposal: p, request: req, wordsPerScene: 1 })
    expect(r.expect).toContainEqual({ scene: 's1', field: 'beats', value: 'Old beats.' })
    expect(() => checkOutlineExpect(o, r.expect)).toThrow(OutlineConflictError)
    // Replace anyway bases the list on the chapter as it is now.
    const forced = planApplyOps({ outline: o, words: {}, proposal: p, request: { ...req, force: true }, wordsPerScene: 1 })
    expect(() => checkOutlineExpect(o, forced.expect)).not.toThrow()
    // A file written before replaceBasis existed: the values at Accept time.
    const old = planApplyOps({ outline: o, words: {}, proposal: scenesProposal(), request: req, wordsPerScene: 1 })
    expect(() => checkOutlineExpect(o, old.expect)).not.toThrow()
    // parsePlanFile keeps the valid entries.
    const plan = { ...emptyPlan(), rev: 1, scenes: [{ ...p, replaceBasis: [...p.replaceBasis!, { id: 7 }] }] }
    const parsed = parsePlanFile(JSON.stringify(plan))
    expect('plan' in parsed && parsed.plan.scenes[0].replaceBasis).toEqual([{ id: 's1', title: 'Old plan', beats: 'Old beats.' }])
  })

  it('scenes: replaceBasis holds every outline field but the file, and an edit of any of them is a conflict', () => {
    const planned = plannedOutline()
    Object.assign(planned.chapters[0].scenes[0], { pov: 'mara', present: ['mara'], sticky: ['ring'], summary: 'Recap.', targetWords: 900 })
    const basis = replaceBasisOf(planned.chapters[0].scenes[0])
    expect(Object.keys(basis).sort()).toEqual([...REPLACE_BASIS_FIELDS, 'id'].sort())
    expect(basis).not.toHaveProperty('file')
    const p = scenesProposal({ replaceBasis: [basis] })
    const req: GuidedApplyRequest = { folder: 'f', proposalId: p.id, kind: 'scenes', scenes: p.scenes }
    const edits: [string, unknown][] = [['pov', null], ['present', ['mara', 'joss']], ['sticky', []], ['summary', 'Other.'], ['status', 'beats'], ['targetWords', 1200]]
    for (const [field, value] of edits) {
      const o = plannedOutline()
      Object.assign(o.chapters[0].scenes[0], { pov: 'mara', present: ['mara'], sticky: ['ring'], summary: 'Recap.', targetWords: 900 }, { [field]: value })
      const r = planApplyOps({ outline: o, words: {}, proposal: p, request: req, wordsPerScene: 1 })
      expect(() => checkOutlineExpect(o, r.expect), field).toThrow(OutlineConflictError)
    }
    // Unchanged: no conflict; the basis is a copy, so a later edit of the planned outline does not move it.
    planned.chapters[0].scenes[0].present.push('joss')
    const same = plannedOutline()
    Object.assign(same.chapters[0].scenes[0], { pov: 'mara', present: ['mara'], sticky: ['ring'], summary: 'Recap.', targetWords: 900 })
    expect(() => checkOutlineExpect(same, planApplyOps({ outline: same, words: {}, proposal: p, request: req, wordsPerScene: 1 }).expect)).not.toThrow()
    expect(replaceBasisExpect(basis)).toContainEqual({ scene: 's1', field: 'present', value: ['mara'] })
    // An entry with only title and beats compares only those.
    expect(replaceBasisExpect({ id: 's1', title: 'T', beats: 'B' })).toEqual([
      { scene: 's1', field: 'title', value: 'T' },
      { scene: 's1', field: 'beats', value: 'B' }
    ])
  })

  it('scenes: refuses a chapter with written scenes, a gone chapter and foreign keys', () => {
    const o = plannedOutline()
    const p = scenesProposal()
    const req: GuidedApplyRequest = { folder: 'f', proposalId: p.id, kind: 'scenes', scenes: p.scenes, force: true }
    expect(() => planApplyOps({ outline: o, words: { 'manuscript/s1.md': 40 }, proposal: p, request: req, wordsPerScene: 1 })).toThrow(/already has written scenes/)
    const gone: NovelOutline = { format: 1, chapters: [o.chapters[1]] }
    expect(() => planApplyOps({ outline: gone, words: {}, proposal: p, request: req, wordsPerScene: 1 })).toThrow(OutlineConflictError)
    expect(() => planApplyOps({ outline: o, words: {}, proposal: p, request: { ...req, scenes: [{ ...p.scenes[0], key: 's-zz' }] }, wordsPerScene: 1 })).toThrow(/not part of this plan/)
    expect(() => planApplyOps({ outline: o, words: {}, proposal: p, request: { ...req, scenes: [] }, wordsPerScene: 1 })).toThrow(/at least one scene/)
  })

  it('reports conflicts in a form callers over IPC can recognise', () => {
    const e = new OutlineConflictError('The scenes changed.')
    expect(isOutlineConflict(`Error invoking remote method 'novel:outlinePatch': Error: ${e.message}`)).toBe(true)
    expect(isOutlineConflict('Something else')).toBe(false)
  })
})

// ---------------------------------------------------------------------------------------------
// S3: guided work protects a scene (11.1, "drafted" and "started")
// ---------------------------------------------------------------------------------------------

describe('S3: drafted and started', () => {
  it('chapterPlanState: a scene with a version locks its chapter; answers only do not', () => {
    const planned = chapter('c', [scene('a', { beats: 'x' }), scene('b', { beats: 'y' })], { title: 'Ferry' })
    expect(chapterPlanState(planned, {})).toBe('planned')
    expect(chapterPlanState(planned, {}, new Set(['b']))).toBe('written')
    expect(chapterPlanState(planned, {}, new Set())).toBe('planned')
    // A blank placeholder with a version (drafted) is written too.
    expect(chapterPlanState(placeholderOutline().chapters[0], {}, new Set(['s-blank']))).toBe('written')
    // "started" (answers only) is not passed to chapterPlanState: the placeholder stays blank.
    expect(chapterPlanState(placeholderOutline().chapters[0], {})).toBe('blank')
  })

  it('isBlankChapter: a scene with guided work is not blank', () => {
    const c = placeholderOutline().chapters[0]
    expect(isBlankChapter(c, {})).toBe(true)
    expect(isBlankChapter(c, {}, new Set(['s-blank']))).toBe(false)
    expect(isBlankChapter(c, {}, new Set(['other']))).toBe(true)
  })

  it('planApplyOps scenes: a blank-looking placeholder with answers gets no removeBlankScene op (it is kept)', () => {
    const o = plannedOutline() // c1: s1 (replaced), s2 (blank)
    const p = scenesProposal()
    const req: GuidedApplyRequest = { folder: 'f', proposalId: p.id, kind: 'scenes', scenes: p.scenes }
    const plain = planApplyOps({ outline: o, words: {}, proposal: p, request: req, wordsPerScene: 1 })
    expect(plain.ops).toContainEqual({ op: 'removeBlankScene', sceneId: 's2' })
    const kept = planApplyOps({ outline: o, words: {}, proposal: p, request: req, wordsPerScene: 1 }, new Set(['s2']))
    expect(kept.ops.some((op) => op.op === 'removeBlankScene')).toBe(false)
    expect(kept.replace).toEqual(['s1'])
    // The Accept adds the new scenes after it.
    const applied = applyOutlineOps(o, kept.ops, []).outline
    expect(applied.chapters[0].scenes.map((s) => s.id)).toEqual(['s1', 's2', 's-k00001', 's-k00002'])
  })

  it('planApplyOps scenes: a replace or force set holding a started scene is refused with the 11.1 sentence', () => {
    const o = plannedOutline()
    const p = scenesProposal()
    const req: GuidedApplyRequest = { folder: 'f', proposalId: p.id, kind: 'scenes', scenes: p.scenes }
    const sentence = 'Scene 1 has answered guided questions, so it is not replaced. Delete it in the chapter guide first, or reject the list.'
    expect(guidedReplaceRefusal(0)).toBe(sentence)
    // s1 is in the proposal's replace set.
    expect(() => planApplyOps({ outline: o, words: {}, proposal: p, request: req, wordsPerScene: 1 }, new Set(['s1']))).toThrow(sentence)
    // Force: every unwritten non-blank scene that is not the request's own; a started s9 is refused.
    o.chapters[0].scenes.push(scene('s9', { title: 'Answered', beats: '' }))
    const forced = { ...req, force: true }
    expect(() => planApplyOps({ outline: o, words: {}, proposal: p, request: forced, wordsPerScene: 1 }, new Set(['s9']))).toThrow(
      'Scene 3 has answered guided questions'
    )
    // Without the started set (an S2 caller), the old behaviour holds.
    expect(planApplyOps({ outline: o, words: {}, proposal: p, request: forced, wordsPerScene: 1 }).replace).toEqual(['s1'])
  })

  it('planApplyOps chapters: a placeholder chapter with guided work is not removed', () => {
    const o = placeholderOutline()
    const p = chaptersProposal()
    const req: GuidedApplyRequest = { folder: 'f', proposalId: p.id, kind: 'chapters', chapters: p.chapters }
    expect(planApplyOps({ outline: o, words: {}, proposal: p, request: req, wordsPerScene: 1 }).ops).toContainEqual({ op: 'removeBlankChapter', chapterId: 'c-blank' })
    const kept = planApplyOps({ outline: o, words: {}, proposal: p, request: req, wordsPerScene: 1 }, new Set(['s-blank']))
    expect(kept.ops.some((op) => op.op === 'removeBlankChapter')).toBe(false)
  })
})

// ---------------------------------------------------------------------------------------------
// Ready to write and the checklist
// ---------------------------------------------------------------------------------------------

describe('readiness', () => {
  const byId = (r: ReturnType<typeof readiness>) => Object.fromEntries(r.items.map((i) => [i.id, i]))

  it('is ready when every item holds, and starts at the first scene of the first chapter', () => {
    const r = readiness({ state: readyState(), docs: [], story: story('full'), plan: null })
    expect(r.items.map((i) => i.id)).toEqual(['premise', 'style', 'character', 'povTense', 'chapter', 'firstScenes'])
    expect(r.items.every((i) => i.done && i.why === null)).toBe(true)
    expect(r.ready).toBe(true)
    expect(r.start).toEqual({ chapterId: 'c1', sceneId: 's1' })
    expect(r.pendingProposals).toBe(0)
  })

  it('leaves out the first chapter scenes item with Chapters up front', () => {
    const s = readyState()
    s.outline.chapters[0].scenes = [scene('s1')]
    const chaptersUpFront = readiness({ state: s, docs: [], story: story('chapters'), plan: null })
    expect(chaptersUpFront.items.map((i) => i.id)).not.toContain('firstScenes')
    expect(chaptersUpFront.ready).toBe(true)
    const full = readiness({ state: s, docs: [], story: story('full'), plan: null })
    expect(byId(full).firstScenes).toMatchObject({
      done: false,
      why: 'Chapter 1 has no planned scenes yet.',
      fix: { kind: 'chapter', chapterId: 'c1', action: 'planScenes' }
    })
    expect(full.ready).toBe(false)
  })

  it('says why each item is not done and where Fix it goes', () => {
    const empty = readiness({ state: state({ outline: { format: 1, chapters: [] } }), docs: [], story: story('full'), plan: null })
    const i = byId(empty)
    expect(i.premise).toMatchObject({ done: false, why: 'The story overview has not been written yet.', fix: { kind: 'wizard', template: 'overview', entryId: null, fieldId: 'premise' } })
    expect(i.style).toMatchObject({ done: false, why: 'The writing style is empty.', fix: { kind: 'wizard', template: 'style', entryId: null, fieldId: null } })
    expect(i.character).toMatchObject({ done: false, why: 'There are no characters yet.', fix: { kind: 'list', template: 'character' } })
    expect(i.povTense).toMatchObject({ done: false, why: 'The point of view and tense are not set.', fix: { kind: 'wizard', template: 'style', fieldId: 'pov' } })
    expect(i.chapter).toMatchObject({ done: false, why: 'There are no chapters yet.', fix: { kind: 'chapter', chapterId: null, action: 'planChapters' } })
    expect(i.firstScenes).toMatchObject({ done: false, why: 'There are no chapters yet.', fix: { kind: 'chapter', chapterId: null, action: 'planScenes' } })
    expect(empty.start).toBeNull()

    // An overview with text but no premise; a character listed by kind; POV only in style.md does not count.
    const partial = readiness({
      state: state({ bible: [entry('story-overview', 'lore', 'Just an intro.\n\n## Genre\nMystery'), entry('mara', 'character')], style: '## Point of view and tense\nFirst person' }),
      docs: [],
      story: story(),
      plan: null
    })
    expect(byId(partial).premise).toMatchObject({ done: false, why: 'The story overview has no premise yet.', fix: { entryId: 'story-overview' } })
    expect(byId(partial).character.done).toBe(true)
    expect(byId(partial).povTense.done).toBe(false)
  })

  it('treats a blank first chapter as not ready, and only placeholders as no chapters', () => {
    const s = readyState()
    expect(byId(readiness({ state: { ...s, outline: placeholderOutline() }, docs: [], story: story(), plan: null })).chapter).toMatchObject({
      done: false,
      why: 'There are no chapters yet.',
      fix: { kind: 'chapter', chapterId: null, action: 'planChapters' }
    })
    const blankFirst: NovelOutline = { format: 1, chapters: [placeholderOutline().chapters[0], ...s.outline.chapters] }
    const r = readiness({ state: { ...s, outline: blankFirst }, docs: [], story: story(), plan: null })
    expect(byId(r).chapter).toMatchObject({ done: false, why: 'Chapter 1 is empty: plan it or remove it.', fix: { kind: 'chapter', chapterId: 'c-blank', action: null } })
    expect(r.ready).toBe(false)
  })

  it('counts pending proposals without blocking', () => {
    const plan: GuidedPlanFile = { ...emptyPlan(), chapters: chaptersProposal(), scenes: [scenesProposal()], redo: [redoProposal()] }
    const r = readiness({ state: readyState(), docs: [], story: story(), plan })
    expect(r.pendingProposals).toBe(3)
    expect(r.ready).toBe(true)
  })
})

describe('guidedChecklist (S2 statuses)', () => {
  const status = (c: ReturnType<typeof guidedChecklist>, id: string) => c.items.find((i) => i.id === id)
  const docs: GuidedDocRef[] = []

  it('Chapter guide is missing on the placeholder and Write is missing until ready', () => {
    const c = guidedChecklist(state(), docs, story())
    expect(status(c, 'chapterGuide')).toMatchObject({ status: 'missing', count: 0 })
    expect(status(c, 'write')).toMatchObject({ status: 'missing' })
  })

  it('Write turns ready, and Chapter guide is done, when readiness holds', () => {
    const c = guidedChecklist(readyState(), docs, story('full'))
    expect(status(c, 'chapterGuide')).toMatchObject({ status: 'done', count: 1 })
    expect(status(c, 'write')).toMatchObject({ status: 'ready' })
    expect(status(guidedChecklist(readyState(), docs, null), 'write')).toMatchObject({ status: 'missing' })
  })

  it('with Everything up front, every non-blank chapter must be planned or written', () => {
    const s = readyState()
    s.outline.chapters.push(chapter('c2', [scene('s3')], { title: 'Later', summary: 'Not planned yet.' }))
    expect(status(guidedChecklist(s, docs, story('chapters')), 'chapterGuide')).toMatchObject({ status: 'done', count: 2 })
    expect(status(guidedChecklist(s, docs, story('full')), 'chapterGuide')).toMatchObject({ status: 'missing', count: 2 })
    expect(status(guidedChecklist(s, docs, story('full'), emptyPlan()), 'write')).toMatchObject({ status: 'ready' })
    s.outline.chapters[1].scenes = [scene('s3', { beats: 'Planned now.' })]
    expect(status(guidedChecklist(s, docs, story('full')), 'chapterGuide')?.status).toBe('done')
    s.outline.chapters[1].scenes = [scene('s3')]
    expect(status(guidedChecklist({ ...s, words: { 'manuscript/s3.md': 5 } }, docs, story('full')), 'chapterGuide')?.status).toBe('done')
  })
})

// ---------------------------------------------------------------------------------------------
// Channels and the phone-safe import rule
// ---------------------------------------------------------------------------------------------

describe('S2 channels', () => {
  it('lets the phone call the new channels and hear the new events', () => {
    for (const ch of ['guided:planJob', 'guided:planJobs', 'guided:applyProposal', 'guided:dropProposal', 'guided:clearCheck'] as const) {
      expect(PHONE_GUIDED_CHANNELS).toContain(ch)
      expect(PHONE_INVOKE.has(ch)).toBe(true)
    }
    expect(PHONE_EVENTS.has('guided:planJob')).toBe(true)
    expect(PHONE_EVENTS.has('guided:planChanged')).toBe(true)
  })

  it('guidedPlan.ts imports only files the phone syncs', () => {
    const allowed = new Set(['./novel', './novelOutline', './guided', './guidedTemplates'])
    const src = readFileSync(resolve(__dirname, '../src/shared/guidedPlan.ts'), 'utf8')
    const specs = [...src.matchAll(/^\s*(?:import|export)\b[^'"]*?from\s+['"]([^'"]+)['"]/gm)].map((m) => m[1])
    expect(specs.length).toBeGreaterThan(0)
    for (const s of specs) expect(allowed.has(s), `guidedPlan.ts imports ${s}`).toBe(true)
    expect(src).not.toMatch(/node:/)
  })
})
