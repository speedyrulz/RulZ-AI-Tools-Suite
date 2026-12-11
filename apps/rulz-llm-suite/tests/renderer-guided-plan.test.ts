/// <reference lib="dom" />
// Guided writing S2, desktop: the chapter guide's rules (lib/guidedPlanView.ts), the story-size fields (lib/guidedForm.ts) and the
// stores (stores/guided.ts, stores/guidedPlan.ts) with a fake window API. No component is rendered.
// Design: docs/guided-writing-design.md, section 10.
import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  DEFAULT_GUIDED_SETUP,
  GUIDED_CHAPTER_GONE_MESSAGE,
  GUIDED_SCENE_RANGE_MESSAGE,
  applySetupPatch,
  type GuidedApplyRequest,
  type GuidedApplyResult,
  type GuidedChaptersProposal,
  type GuidedDocRef,
  type GuidedPlanFile,
  type GuidedPlanJob,
  type GuidedPlanJobRequest,
  type GuidedRedoProposal,
  type GuidedSaveDocRequest,
  type GuidedScenesProposal,
  type GuidedSetChapterScenesRequest,
  type GuidedSetup,
  type GuidedStory
} from '../src/shared/guided'
import { emptyPlan, readiness, sceneRangeFromFields, storySize } from '../src/shared/guidedPlan'
import type { NovelChapter, NovelProjectState, NovelScene } from '../src/shared/novel'

const invokeMock = vi.fn(async (_channel: string, ..._args: unknown[]) => undefined as unknown)
const listeners: Record<string, (payload: never) => void> = {}
const toastMock = vi.hoisted(() => ({ error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() }))
const busy = vi.hoisted(() => ({ reason: null as string | null }))
const novelFake = vi.hoisted(() => ({
  reloadState: vi.fn(async () => undefined),
  createProject: vi.fn(async (_title: string) => undefined),
  selectScene: vi.fn(async (_id: string) => undefined),
  flushAll: vi.fn(async () => ({ ok: true, failed: [] as string[] }))
}))

vi.mock('sonner', () => ({ toast: toastMock }))
vi.mock('../src/renderer/src/lib/aiBusy', () => ({ aiBusyReason: () => busy.reason, aiBusy: () => busy.reason !== null }))
vi.mock('../src/renderer/src/lib/api', () => ({
  invoke: (channel: string, ...args: unknown[]) => invokeMock(channel, ...args),
  on: (channel: string, fn: (payload: never) => void) => {
    listeners[channel] = fn
    return () => undefined
  },
  errorMessage: (e: unknown) => (e instanceof Error ? e.message : String(e))
}))
vi.mock('../src/renderer/src/stores/novel', async () => {
  const { create } = await import('zustand')
  const useNovel = create(() => ({
    folder: 'C:/books/ferry' as string | null,
    state: null as unknown,
    reloadState: novelFake.reloadState,
    createProject: novelFake.createProject,
    selectScene: novelFake.selectScene
  }))
  return { useNovel, flushAll: novelFake.flushAll }
})

import { DraftCore } from '../src/renderer/src/lib/draftCore'
import { useNovel } from '../src/renderer/src/stores/novel'
import { useGuided } from '../src/renderer/src/stores/guided'
import { editedCardLabels, useGuidedPlan } from '../src/renderer/src/stores/guidedPlan'
import {
  afterSave,
  buildSaveRequest,
  cloneForm,
  formFromFile,
  isDirty,
  longSceneNote,
  type GuidedForm,
  refusedValue,
  sceneHints,
  sceneTextOf,
  sceneTextOfRange,
  scenesAreOwn,
  scenesProblem,
  scenesValue,
  shownSize,
  sizeProblem,
  useSceneDefault,
  useSizeDefault,
  withLength,
  withSceneText,
  withSizeText,
  withFieldText,
  itemCaption,
  CHECK_STATUS_WORD
} from '../src/renderer/src/lib/guidedForm'
import {
  applyOutcome,
  applyProblem,
  applyRequest,
  chapterRows,
  canStartWriting,
  chapterScenesLine,
  countFromText,
  dialogPrefill,
  dialogProblem,
  dialogRequest,
  editChapterCard,
  editedLabels,
  editSceneCard,
  isEdited,
  missingNames,
  moveCard,
  pendingText,
  planAllScenesText,
  planJobLabel,
  remainingToPlan,
  removeCard,
  removeText,
  retryRequestOf,
  routeOf,
  scenesCardNotes,
  setScenePov,
  togglePresent,
  tryAgainRequest,
  type ProposalEdit
} from '../src/renderer/src/lib/guidedPlanView'

const FOLDER = 'C:/books/ferry'

// ---------------------------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------------------------

const scene = (id: string, title: string, extra: Partial<NovelScene> = {}): NovelScene => ({
  id,
  title,
  file: `${id}.md`,
  beats: '',
  summary: '',
  summaryOf: '',
  status: 'idea',
  pov: null,
  present: [],
  sticky: [],
  targetWords: null,
  ...extra
})
const chapter = (id: string, title: string, scenes: NovelScene[], extra: Partial<NovelChapter> = {}): NovelChapter => ({ id, title, act: '', summary: '', summaryOf: '', scenes, ...extra })

/** The placeholder novel:createProject makes. */
const blankChapter = (): NovelChapter => chapter('c0', 'Chapter 1', [scene('s0', 'Scene 1')])
const plannedChapter = (id: string, title: string): NovelChapter => chapter(id, title, [scene(`${id}-s1`, 'Opening', { beats: 'Mara reaches the dock.' })], { summary: `${title} synopsis.` })

const STORY: GuidedStory = { format: 1, rev: 3, createdAt: '2026-12-11T10:00:00.000Z', setup: { ...DEFAULT_GUIDED_SETUP, planning: 'full' } }
const DOCS: GuidedDocRef[] = [
  { entryId: 'story-overview', template: 'overview' },
  { entryId: 'mara', template: 'character' }
]

function novelState(over: Record<string, unknown> = {}): NovelProjectState {
  return {
    folder: FOLDER,
    project: { title: 'Ferry', povTense: 'Close third, past tense' },
    bible: [
      { id: 'story-overview', name: 'Story overview', kind: 'lore', aliases: [], triggers: [], priority: 100, always: true, body: 'A ferry crossing.\n\n## Premise\nMara must cross.', problems: [] },
      { id: 'mara', name: 'Mara', kind: 'character', aliases: [], triggers: [], priority: 50, always: false, body: 'A ferry pilot.', problems: [] }
    ],
    style: { text: 'Plain.', hash: 'h' },
    outline: { format: 1, chapters: [plannedChapter('c1', 'Crossing'), chapter('c2', 'Landfall', [scene('c2-s1', 'Arrival')], { summary: 'They land.' })] },
    words: {},
    blocked: null,
    ...over
  } as unknown as NovelProjectState
}

const base = { jobId: 'j1', at: '2026-12-11T10:00:00.000Z', modelId: 'm', note: '', warnings: [] as string[] }
const chaptersProposal = (): GuidedChaptersProposal => ({
  ...base,
  id: 'g-aaaaaaaaaaaa',
  kind: 'chapters',
  chapters: [
    { key: 'c-a', sceneKey: 's-a', title: 'One', act: 'Act I', summary: 'First.' },
    { key: 'c-b', sceneKey: 's-b', title: 'Two', act: 'Act I', summary: 'Second.' },
    { key: 'c-c', sceneKey: 's-c', title: 'Three', act: 'Act II', summary: 'Third.' }
  ],
  basisChapterIds: []
})
const scenesProposal = (extra: Partial<GuidedScenesProposal> = {}): GuidedScenesProposal => ({
  ...base,
  id: 'g-bbbbbbbbbbbb',
  kind: 'scenes',
  chapterId: 'c2',
  basis: { sceneIds: ['c2-s1'], chapterKey: JSON.stringify(['Landfall', '', 'They land.']) },
  replace: [],
  scenes: [
    { key: 's-1', title: 'Shore', beats: 'They wade ashore.', pov: 'mara', present: ['mara'], missingPov: null, missingPresent: ['Oskar'], targetWords: null },
    { key: 's-2', title: 'Inn', beats: 'They find a bed.', pov: null, present: [], missingPov: 'Hedda', missingPresent: [], targetWords: null }
  ],
  usedPending: [],
  staleBasis: null,
  ...extra
})
const redoProposal = (): GuidedRedoProposal => ({
  ...base,
  id: 'g-cccccccccccc',
  kind: 'redo',
  chapterId: 'c2',
  basis: { title: 'Landfall', act: '', summary: 'They land.' },
  chapter: { title: 'The far bank', act: 'Act II', summary: 'They land and are met.' }
})

function planWith(over: Partial<GuidedPlanFile> = {}): GuidedPlanFile {
  return { ...emptyPlan(), ...over }
}

// ---------------------------------------------------------------------------------------------
// The rules in lib/
// ---------------------------------------------------------------------------------------------

describe('card edits build the Accept request', () => {
  it('moves, removes and edits chapter cards, and sends them in the edited order without the removed ones', () => {
    const p = chaptersProposal()
    let items = p.chapters
    items = moveCard(items, 2, -1) // Three before Two
    items = removeCard(items, 0) // One is dropped
    items = editChapterCard(items, 'c-c', { title: 'Three, again' })
    const edit: ProposalEdit = { kind: 'chapters', items }
    expect(isEdited(p, edit)).toBe(true)
    const req = applyRequest(FOLDER, p, edit)
    expect(req).toMatchObject({ folder: FOLDER, proposalId: p.id, kind: 'chapters' })
    expect((req as { chapters: { key: string; title: string }[] }).chapters.map((c) => [c.key, c.title])).toEqual([
      ['c-c', 'Three, again'],
      ['c-b', 'Two']
    ])
  })

  it('sends the proposal as written when nothing was edited, and does not count that as an edit', () => {
    const p = chaptersProposal()
    expect(isEdited(p, undefined)).toBe(false)
    expect(applyRequest(FOLDER, p, undefined)).toMatchObject({ kind: 'chapters', chapters: p.chapters })
  })

  it('edits scene cards: title, beats, point of view (clears the missing name) and who is present', () => {
    const p = scenesProposal()
    let items = editSceneCard(p.scenes, 's-1', { title: 'The shore', beats: 'Wading.' })
    items = setScenePov(items, 's-2', 'mara')
    items = togglePresent(items, 's-2', 'mara')
    items = togglePresent(items, 's-1', 'mara') // taken out again
    expect(items[0]).toMatchObject({ title: 'The shore', beats: 'Wading.', present: [] })
    expect(items[1]).toMatchObject({ pov: 'mara', missingPov: null, present: ['mara'] })
    const req = applyRequest(FOLDER, p, { kind: 'scenes', items })
    expect(req).toMatchObject({ kind: 'scenes', proposalId: p.id })
    expect('force' in req).toBe(false)
  })

  it('Replace anyway sends force, and only for scene lists', () => {
    const p = scenesProposal()
    expect(applyRequest(FOLDER, p, undefined, { force: true })).toMatchObject({ kind: 'scenes', force: true })
    expect('force' in applyRequest(FOLDER, chaptersProposal(), undefined, { force: true })).toBe(false)
  })

  it('a redo sends the three fields of its chapter only', () => {
    const p = redoProposal()
    const req = applyRequest(FOLDER, p, { kind: 'redo', chapter: { title: ' Far bank ', act: 'Act II', summary: 'Met.' } })
    expect(req).toEqual({ folder: FOLDER, proposalId: p.id, kind: 'redo', chapter: { title: 'Far bank', act: 'Act II', summary: 'Met.' } })
  })

  it('does not move past the ends', () => {
    expect(moveCard([1, 2, 3], 0, -1)).toEqual([1, 2, 3])
    expect(moveCard([1, 2, 3], 2, 1)).toEqual([1, 2, 3])
  })

  it('refuses to accept an empty list or an untitled card before asking the PC', () => {
    const p = chaptersProposal()
    expect(applyProblem(p, { kind: 'chapters', items: [] })).toMatch(/at least one chapter/)
    expect(applyProblem(p, { kind: 'chapters', items: editChapterCard(p.chapters, 'c-a', { title: '  ' }) })).toMatch(/needs a title/)
    expect(applyProblem(p, undefined)).toBeNull()
    expect(applyProblem(scenesProposal(), { kind: 'scenes', items: [] })).toMatch(/at least one scene/)
    expect(applyProblem(redoProposal(), { kind: 'redo', chapter: { title: '', act: '', summary: '' } })).toMatch(/needs a title/)
  })

  it('lists the names a scene card says are not in the story bible, each once', () => {
    expect(missingNames({ missingPov: 'Hedda', missingPresent: ['Oskar', 'hedda'] })).toEqual(['Hedda', 'Oskar'])
    expect(missingNames({ missingPov: null, missingPresent: [] })).toEqual([])
  })
})

describe('what an Accept answer means', () => {
  it('ok drops the card and carries the warnings', () => {
    expect(applyOutcome({ ok: true, warnings: ['"Oskar" is not in the story bible and was left out.'] })).toEqual({
      done: true,
      reload: true,
      note: null,
      warnings: ['"Oskar" is not in the story bible and was left out.']
    })
  })

  it('a conflict keeps the card and offers Replace anyway only when canForce', () => {
    const a = applyOutcome({ ok: false, reason: 'conflict', message: 'The chapter changed.', canForce: true })
    expect(a).toMatchObject({ done: false, reload: true, note: { tone: 'warn', text: 'The chapter changed.', canForce: true } })
    const b = applyOutcome({ ok: false, reason: 'conflict', message: 'The chapter changed.', canForce: false })
    expect(b.note?.canForce).toBe(false)
    expect(b.done).toBe(false)
  })

  it('gone drops the card and says so; an error keeps it', () => {
    expect(applyOutcome({ ok: false, reason: 'gone' })).toMatchObject({ done: true, reload: true, note: { tone: 'info' } })
    expect(applyOutcome({ ok: false, reason: 'error', error: 'Disk full.' })).toMatchObject({ done: false, reload: false, note: { tone: 'danger', text: 'Disk full.', canForce: false } })
  })
})

describe('scene list card notes', () => {
  it('says what it replaces, a changed chapter and a stale basis', () => {
    const c = chapter('c2', 'Landfall, renamed', [scene('c2-s1', 'Arrival')], { summary: 'They land.' })
    const notes = scenesCardNotes(scenesProposal({ replace: ['a', 'b', 'c'], staleBasis: "Chapter 1's scene list it was planned on was not kept." }), c)
    expect(notes).toEqual(['Replaces 3 planned scenes (they go to the project trash).', 'The chapter changed after this list was made.', "Chapter 1's scene list it was planned on was not kept."])
    expect(scenesCardNotes(scenesProposal({ replace: ['a'] }), chapter('c2', 'Landfall', [scene('x', 'x')], { summary: 'They land.' }))).toEqual(['Replaces 1 planned scene (it goes to the project trash).'])
    expect(scenesCardNotes(scenesProposal(), chapter('c2', 'Landfall', [scene('x', 'x')], { summary: 'They land.' }))).toEqual([])
  })
})

describe('chapter rows', () => {
  const outline = { format: 1, chapters: [plannedChapter('c1', 'Crossing'), chapter('c2', 'Landfall', [scene('c2-s1', 'Arrival')], { summary: 'They land.' }), blankChapter()] }

  it('shows each chapter state, its waiting scene list and its waiting redo', () => {
    const plan = planWith({ scenes: [scenesProposal()], redo: [redoProposal()] })
    const rows = chapterRows(outline, {}, plan)
    expect(rows.map((r) => r.state)).toEqual(['planned', 'unplanned', 'blank'])
    expect(rows[1].pending?.id).toBe('g-bbbbbbbbbbbb')
    expect(rows[1].redo?.id).toBe('g-cccccccccccc')
    expect(rows[0].pending).toBeNull()
  })

  it('a waiting list never changes the state of a planned chapter', () => {
    const plan = planWith({ scenes: [scenesProposal({ chapterId: 'c1' })] })
    expect(chapterRows(outline, {}, plan)[0].state).toBe('planned')
  })

  it('a chapter with written scenes cannot be redone or replanned in guided mode', () => {
    const rows = chapterRows(outline, { 'manuscript/c1-s1.md': 420 }, null)
    expect(rows[0]).toMatchObject({ state: 'written', words: 420, canRedo: false, canPlanScenes: false })
    expect(rows[0].lockedReason).toBe('Chapter 1 already has written scenes; plan the rest in the Editor.')
    expect(rows[1]).toMatchObject({ canRedo: true, canPlanScenes: true, lockedReason: null })
  })

  it('Plan all remaining plans only unplanned chapters with no list waiting', () => {
    expect(remainingToPlan(outline, {}, null).map((c) => c.id)).toEqual(['c2'])
    expect(remainingToPlan(outline, {}, planWith({ scenes: [scenesProposal()] }))).toEqual([])
  })

  it('names the written words in the remove confirmation', () => {
    expect(removeText('scene', 'Arrival', 0)).toEqual(['"Arrival" moves to the project trash. You can bring it back from Trash in the project menu.'])
    expect(removeText('chapter', 'Crossing', 1200)).toContain('It has 1,200 written words.')
    expect(removeText('chapter', 'Crossing', 1200)).toContain('Its scenes go with it.')
  })
})

describe('Fix it and Open routing', () => {
  const noState = (over: Record<string, unknown> = {}): NovelProjectState => novelState({ bible: [], style: { text: '', hash: '' }, project: { title: 'x', povTense: '' }, outline: { format: 1, chapters: [] }, ...over })

  it('sends each Ready to write item to the screen that fixes it', () => {
    const r = readiness({ state: noState(), docs: [], story: STORY, plan: null })
    const route = (id: string) => routeOf(r.items.find((i) => i.id === id)!.fix)
    expect(route('premise')).toEqual({ pane: 'wizard', template: 'overview', entryId: null, fieldId: 'premise' })
    expect(route('style')).toEqual({ pane: 'wizard', template: 'style', entryId: null, fieldId: null })
    expect(route('character')).toEqual({ pane: 'list', template: 'character' })
    expect(route('povTense')).toEqual({ pane: 'wizard', template: 'style', entryId: null, fieldId: 'pov' })
    // No chapters at all: the Plan chapters dialog opens.
    expect(route('chapter')).toEqual({ pane: 'chapters', chapterId: null, sceneId: null, dialog: { kind: 'chapters', chapterId: null } })
    // Everything up front: Plan scenes for chapter 1 once it exists but has no scene list.
    const withChapter = readiness({ state: noState({ outline: { format: 1, chapters: [chapter('c1', 'Crossing', [scene('c1-s1', 'Arrival')], { summary: 'x' })] } }), docs: [], story: STORY, plan: null })
    const first = withChapter.items.find((i) => i.id === 'firstScenes')!
    expect(routeOf(first.fix)).toEqual({ pane: 'chapters', chapterId: 'c1', sceneId: null, dialog: { kind: 'scenes', chapterId: 'c1' } })
  })

  it('opens the overview entry, a chapter, a scene and a bible entry from a Story check finding', () => {
    expect(routeOf({ kind: 'wizard', template: 'character', entryId: 'mara', fieldId: null })).toEqual({ pane: 'wizard', template: 'character', entryId: 'mara', fieldId: null })
    expect(routeOf({ kind: 'chapter', chapterId: 'c1', action: null })).toEqual({ pane: 'chapters', chapterId: 'c1', sceneId: null, dialog: null })
    expect(routeOf({ kind: 'scene', chapterId: 'c1', sceneId: 's1' })).toEqual({ pane: 'chapters', chapterId: 'c1', sceneId: 's1', dialog: null })
  })

  it('Start writing is enabled only when ready and there is a first scene', () => {
    const notReady = readiness({ state: noState(), docs: [], story: STORY, plan: null })
    expect(canStartWriting(notReady)).toBe(false)
    const state = novelState({ outline: { format: 1, chapters: [plannedChapter('c1', 'Crossing')] } })
    const ready = readiness({ state, docs: DOCS, story: STORY, plan: null })
    expect(ready.ready).toBe(true)
    expect(canStartWriting(ready)).toBe(true)
    expect(canStartWriting({ ...ready, start: null })).toBe(false)
  })

  it('words the waiting plans for every kind', () => {
    expect(pendingText(0)).toBeNull()
    expect(pendingText(1)).toBe('1 plan waits for your answer.')
    expect(pendingText(3)).toBe('3 plans wait for your answer.')
  })
})

describe('the Plan dialogs', () => {
  const outline = { format: 1, chapters: [] as NovelChapter[] }
  const setup = (over: Partial<GuidedSetup>): GuidedSetup => ({ ...DEFAULT_GUIDED_SETUP, ...over })

  it('are prefilled from the story size: the length defaults, or the numbers the author set', () => {
    const d = { kind: 'chapters', chapterId: null } as const
    expect(dialogPrefill(d, setup({ length: 'short' }), outline, {})).toEqual({ count: 3 })
    expect(dialogPrefill(d, setup({ length: 'novella' }), outline, {})).toEqual({ count: 8 })
    expect(dialogPrefill(d, setup({ length: 'novel' }), outline, {})).toEqual({ count: 20 })
    expect(dialogPrefill(d, setup({ length: 'novel', chapters: 12 }), outline, {})).toEqual({ count: 12 })
    const scenes = { kind: 'scenes', chapterId: 'c1' } as const
    expect(dialogPrefill(scenes, setup({ length: 'novella' }), outline, {})).toEqual({ count: 3, range: { min: 3, max: 3 } })
    expect(dialogPrefill(scenes, setup({ length: 'novella', scenesPerChapter: 5 }), outline, {})).toEqual({ count: 5, range: { min: 5, max: 5 } })
    expect(dialogPrefill({ kind: 'all', chapterId: null }, setup({ length: 'short' }), outline, {})).toEqual({ count: 2, range: { min: 2, max: 2 } })
  })

  it('Plan scenes starts from the chapter range: its own, else the story range', () => {
    const scenes = { kind: 'scenes', chapterId: 'c1' } as const
    const story = setup({ length: 'novella', scenesPerChapter: 3, sceneRange: { min: 3, max: 6 } })
    expect(dialogPrefill(scenes, story, outline, {})).toEqual({ count: 3, range: { min: 3, max: 6 } })
    const plan = { chapterScenes: { c1: { min: 2, max: 4 } } }
    expect(dialogPrefill(scenes, story, outline, {}, plan)).toEqual({ count: 2, range: { min: 2, max: 4 } })
    // another chapter has no entry: the story's range; Plan all remaining always shows the story's
    expect(dialogPrefill({ kind: 'scenes', chapterId: 'c2' }, story, outline, {}, plan)).toEqual({ count: 3, range: { min: 3, max: 6 } })
    expect(dialogPrefill({ kind: 'all', chapterId: null }, story, outline, {}, plan)).toEqual({ count: 3, range: { min: 3, max: 6 } })
    // the dialog shows an exact count in From alone
    expect(sceneTextOfRange({ min: 2, max: 4 })).toEqual({ from: '2', to: '4' })
    expect(sceneTextOfRange({ min: 4, max: 4 })).toEqual({ from: '4', to: '' })
    expect(sceneTextOfRange(null)).toEqual({ from: '', to: '' })
  })

  it('Plan chapters asks for the chapters still missing when some exist (at least one)', () => {
    const have = { format: 1, chapters: [plannedChapter('c1', 'A'), plannedChapter('c2', 'B'), blankChapter()] }
    expect(dialogPrefill({ kind: 'chapters', chapterId: null }, setup({ length: 'short' }), have, {})).toEqual({ count: 1 })
    expect(dialogPrefill({ kind: 'chapters', chapterId: null }, setup({ length: 'novella' }), have, {})).toEqual({ count: 6 })
  })

  it('build the planning request from the number and the note; redo needs a note', () => {
    expect(dialogRequest(FOLDER, { kind: 'chapters', chapterId: null }, 6, ' darker ')).toEqual({ kind: 'planChapters', folder: FOLDER, count: 6, note: 'darker' })
    expect(dialogRequest(FOLDER, { kind: 'all', chapterId: null }, 2, 'x')).toEqual({ kind: 'planAll', folder: FOLDER, note: 'x' })
    expect(dialogRequest(FOLDER, { kind: 'redo', chapterId: 'c2' }, 1, 'sharper')).toEqual({ kind: 'redoChapter', folder: FOLDER, chapterId: 'c2', note: 'sharper' })
    expect(dialogRequest(FOLDER, { kind: 'scenes', chapterId: null }, { min: 2, max: 4 }, '')).toBeNull()
    expect(dialogProblem({ kind: 'redo', chapterId: 'c2' }, null, '  ')).toMatch(/what to change/i)
    expect(dialogProblem({ kind: 'redo', chapterId: 'c2' }, null, 'sharper')).toBeNull()
    expect(dialogProblem({ kind: 'chapters', chapterId: null }, 101, '')).toMatch(/1 to 100/)
    expect(dialogProblem({ kind: 'chapters', chapterId: null }, null, '')).toMatch(/1 to 100/)
  })

  it('Plan scenes sends the range for this run, never a count; empty fields send neither', () => {
    const d = { kind: 'scenes', chapterId: 'c2' } as const
    expect(dialogRequest(FOLDER, d, { min: 3, max: 6 }, ' note ')).toEqual({ kind: 'planScenes', folder: FOLDER, chapterId: 'c2', range: { min: 3, max: 6 }, note: 'note' })
    expect(dialogRequest(FOLDER, d, { min: 4, max: 4 }, '')).toEqual({ kind: 'planScenes', folder: FOLDER, chapterId: 'c2', range: { min: 4, max: 4 }, note: '' })
    expect(dialogRequest(FOLDER, d, 4, '')).toEqual({ kind: 'planScenes', folder: FOLDER, chapterId: 'c2', range: { min: 4, max: 4 }, note: '' })
    const none = dialogRequest(FOLDER, d, null, '')
    expect(none).toEqual({ kind: 'planScenes', folder: FOLDER, chapterId: 'c2', note: '' })
    expect(none).not.toHaveProperty('count')
    expect(none).not.toHaveProperty('range')
    expect(dialogRequest(FOLDER, d, { min: 3, max: 6 }, '')).not.toHaveProperty('count')
  })

  it('shows the sentence for a number out of range, in both dialogs, so Plan stays off', () => {
    const chapters = { kind: 'chapters', chapterId: null } as const
    const scenes = { kind: 'scenes', chapterId: 'c2' } as const
    // the text of the Plan chapters field: a typed 101 or 0 or "abc" is not clamped, it is refused with the limits
    expect(countFromText('101')).toBe(101)
    expect(countFromText(' 8 ')).toBe(8)
    expect(countFromText('')).toBeNull()
    expect(countFromText('2.5')).toBeNull()
    expect(countFromText('abc')).toBeNull()
    expect(dialogProblem(chapters, countFromText('101'), '')).toBe('The number must be a whole number from 1 to 100.')
    expect(dialogProblem(chapters, countFromText('0'), '')).toBe('The number must be a whole number from 1 to 100.')
    expect(dialogProblem(chapters, countFromText('abc'), '')).toBe('The number must be a whole number from 1 to 100.')
    expect(dialogProblem(chapters, countFromText('100'), '')).toBeNull()
    expect(dialogProblem(chapters, countFromText('100'), 'x'.repeat(2001))).toMatch(/longer than 2,000/)
    // Plan scenes: the From / To pair, with the pair's sentence
    for (const [from, to] of [['13', ''], ['0', '3'], ['5', '3'], ['2', '13'], ['a', ''], ['', 'x'], ['2.5', '']] as const) {
      expect(dialogProblem(scenes, { from, to }, '')).toBe(GUIDED_SCENE_RANGE_MESSAGE)
    }
    expect(dialogProblem(scenes, { from: '2', to: '12' }, '')).toBeNull()
    expect(dialogProblem(scenes, { from: '12', to: '' }, '')).toBeNull()
    expect(dialogProblem(scenes, { from: '', to: '' }, '')).toBeNull()
    expect(dialogProblem(scenes, { from: '3', to: '6' }, 'x'.repeat(2001))).toMatch(/longer than 2,000/)
  })

  it('Try again repeats the job with the same note', () => {
    expect(tryAgainRequest(FOLDER, { ...chaptersProposal(), note: 'grim' })).toEqual({ kind: 'planChapters', folder: FOLDER, count: 3, note: 'grim' })
    expect(tryAgainRequest(FOLDER, { ...redoProposal(), note: 'warmer' })).toEqual({ kind: 'redoChapter', folder: FOLDER, chapterId: 'c2', note: 'warmer' })
  })

  it('Try again on a scene list repeats the range it was asked with, or the count of an older list', () => {
    const withRange = tryAgainRequest(FOLDER, scenesProposal({ note: 'short', range: { min: 3, max: 6 } }))
    expect(withRange).toEqual({ kind: 'planScenes', folder: FOLDER, chapterId: 'c2', range: { min: 3, max: 6 }, note: 'short' })
    expect(withRange).not.toHaveProperty('count')
    const older = tryAgainRequest(FOLDER, scenesProposal({ note: 'short' }))
    expect(older).toEqual({ kind: 'planScenes', folder: FOLDER, chapterId: 'c2', count: 2, note: 'short' })
    expect(older).not.toHaveProperty('range')
  })

  it('Plan all remaining says each chapter uses its own range or the story\'s', () => {
    expect(planAllScenesText(setup({ length: 'novella', scenesPerChapter: 3, sceneRange: { min: 3, max: 6 } }))).toBe("Each chapter uses its own scene range, or the story's (3-6 scenes) when it has none.")
    expect(planAllScenesText(setup({ length: 'novella' }))).toBe("Each chapter uses its own scene range, or the story's (3 scenes) when it has none.")
    expect(planAllScenesText(null)).toBe("Each chapter uses its own scene range, or the story's when it has none.")
  })

  it('the chapter row shows its scenes setting, marked when it is the story default', () => {
    const story = setup({ length: 'novella', scenesPerChapter: 3, sceneRange: { min: 3, max: 6 } })
    const plan = { chapterScenes: { c1: { min: 2, max: 4 }, c3: { min: 5, max: 5 } } }
    expect(chapterScenesLine(plan, story, 'c1')).toEqual({ text: 'Scenes 2-4', own: true })
    expect(chapterScenesLine(plan, story, 'c3')).toEqual({ text: 'Scenes 5', own: true })
    expect(chapterScenesLine(plan, story, 'c2')).toEqual({ text: 'Scenes 3-6 (story default)', own: false })
    // no plan (missing or damaged): the own range may be in the unreadable file, so no line at all
    expect(chapterScenesLine(null, setup({ length: 'short' }), 'c2')).toBeNull()
    expect(chapterScenesLine(undefined, story, 'c1')).toBeNull()
    expect(chapterScenesLine({}, setup({ length: 'short' }), 'c2')).toEqual({ text: 'Scenes 2 (story default)', own: false })
    expect(chapterScenesLine(plan, null, 'c1')).toBeNull()
    // a wrong entry reads as none
    expect(chapterScenesLine({ chapterScenes: { c1: { min: 9, max: 2 } } }, story, 'c1')).toEqual({ text: 'Scenes 3-6 (story default)', own: false })
  })
})

describe('job labels and the leave guard', () => {
  const job = (over: Partial<GuidedPlanJob>): GuidedPlanJob => ({ id: 'j', folder: FOLDER, kind: 'planAll', chapterId: null, status: 'writing', text: '', progress: null, proposalIds: [], failed: [], error: null, warnings: [], startedAt: 1, endedAt: null, ...over })
  const outline = novelState().outline

  it('shows Plan all remaining as Chapter 3 of 8', () => {
    expect(planJobLabel(job({ progress: { done: 2, of: 8, chapterId: 'c3' } }), outline)).toBe('Planning scenes: chapter 3 of 8.')
    expect(planJobLabel(job({ kind: 'planScenes', chapterId: 'c2', status: 'waiting' }), outline)).toBe('Planning the scenes of chapter 2. Waiting for the model.')
    expect(planJobLabel(job({ kind: 'storyCheck' }), outline)).toBe('Checking the story.')
  })

  it('lists the cards with edits that were not accepted', () => {
    const plan = planWith({ chapters: chaptersProposal(), scenes: [scenesProposal()], redo: [redoProposal()] })
    const edits: Record<string, ProposalEdit> = {
      'g-aaaaaaaaaaaa': { kind: 'chapters', items: removeCard(chaptersProposal().chapters, 0) },
      'g-bbbbbbbbbbbb': { kind: 'scenes', items: scenesProposal().scenes }, // same as written: not an edit
      'g-cccccccccccc': { kind: 'redo', chapter: { title: 'Changed', act: '', summary: '' } }
    }
    expect(editedLabels(plan, edits, outline)).toEqual(['Planned chapters', 'New text for Chapter 2'])
    expect(editedLabels(null, edits, outline)).toEqual([])
  })
})

// ---------------------------------------------------------------------------------------------
// Story size fields in the Story overview form (10.3)
// ---------------------------------------------------------------------------------------------

describe('story size in the overview form', () => {
  const overviewForm = (setup: GuidedSetup = DEFAULT_GUIDED_SETUP) =>
    formFromFile({ template: 'overview', id: 'story-overview', fileText: '---\nname: Story overview\nkind: lore\n---\n\n## Premise\nMara crosses.\n', project: { title: 'Ferry', povTense: 'Close third' }, setup }).form

  it('an S1 story shows the length defaults', () => {
    const s1 = { planning: 'chapters', length: 'novella', continuityModelId: null } as unknown as GuidedSetup
    const f = overviewForm(s1)
    expect([shownSize(f, 'chapters'), shownSize(f, 'wordsPerScene')]).toEqual(['8', '2250'])
    // scenes per chapter: both fields empty, the placeholders show the length's default
    expect(f.scenes).toEqual({ from: '', to: '' })
    expect(sceneHints('novella')).toEqual({ from: '3', to: '3' })
    expect(scenesAreOwn(f)).toBe(false)
    expect(isDirty('overview', f, cloneForm(f))).toBe(false)
  })

  it('shows the author numbers when set', () => {
    const f = overviewForm({ ...DEFAULT_GUIDED_SETUP, length: 'short', chapters: 5, wordsPerScene: 900 })
    expect([shownSize(f, 'chapters'), shownSize(f, 'wordsPerScene')]).toEqual(['5', '900'])
    expect(f.scenes).toEqual({ from: '', to: '' })
  })

  it('picking a length fills the numbers with its defaults and saves them as null', () => {
    const saved = overviewForm({ ...DEFAULT_GUIDED_SETUP, length: 'novel', chapters: 12, scenesPerChapter: 4, wordsPerScene: 900 })
    const picked = withLength(cloneForm(saved), 'short')
    expect([shownSize(picked, 'chapters'), shownSize(picked, 'wordsPerScene')]).toEqual(['3', '1800'])
    expect(picked.scenes).toEqual({ from: '', to: '' })
    const req = buildSaveRequest({ folder: FOLDER, template: 'overview', target: { kind: 'entry', id: 'story-overview' }, form: picked, saved, baseHash: 'h', rev: 3 })
    expect(req.setupPatch).toEqual({ length: 'short', chapters: null, sceneRange: null, wordsPerScene: null })
    expect(req.setupPatch).not.toHaveProperty('scenesPerChapter')
    expect(req.rev).toBe(3)
  })

  describe('scenes per chapter: From and To', () => {
    const send = (form: GuidedForm, saved: GuidedForm) =>
      buildSaveRequest({ folder: FOLDER, template: 'overview', target: { kind: 'entry', id: 'story-overview' }, form, saved, baseHash: 'h', rev: 3 })

    it('reads a stored range into both fields and an exact count into From', () => {
      expect(overviewForm({ ...DEFAULT_GUIDED_SETUP, scenesPerChapter: 3, sceneRange: { min: 3, max: 6 } }).scenes).toEqual({ from: '3', to: '6' })
      expect(overviewForm({ ...DEFAULT_GUIDED_SETUP, scenesPerChapter: 4 }).scenes).toEqual({ from: '4', to: '' })
      // wrong values read as absent, like the engine does
      expect(overviewForm({ ...DEFAULT_GUIDED_SETUP, scenesPerChapter: 40 }).scenes).toEqual({ from: '', to: '' })
      expect(sceneTextOf({ scenesPerChapter: 3, sceneRange: { min: 9, max: 2 } })).toEqual({ from: '3', to: '' })
    })

    it('a range is saved as sceneRange alone, never together with scenesPerChapter', () => {
      const saved = overviewForm()
      const edited = withSceneText(withSceneText(cloneForm(saved), 'from', '3'), 'to', '6')
      expect(isDirty('overview', edited, saved)).toBe(true)
      expect(send(edited, saved).setupPatch).toEqual({ sceneRange: { min: 3, max: 6 } })
      expect(send(edited, saved).rev).toBe(3)
    })

    it('one number is an exact count, saved as the range n to n', () => {
      const saved = overviewForm()
      const from = withSceneText(cloneForm(saved), 'from', '4')
      expect(scenesValue(from)).toEqual({ min: 4, max: 4 })
      expect(send(from, saved).setupPatch).toEqual({ sceneRange: { min: 4, max: 4 } })
      const to = withSceneText(cloneForm(saved), 'to', '5')
      expect(send(to, saved).setupPatch).toEqual({ sceneRange: { min: 5, max: 5 } })
    })

    it('both empty is the length default, saved as null', () => {
      const saved = overviewForm({ ...DEFAULT_GUIDED_SETUP, scenesPerChapter: 3, sceneRange: { min: 3, max: 6 } })
      const back = useSceneDefault(cloneForm(saved))
      expect(scenesAreOwn(back)).toBe(false)
      expect(send(back, saved).setupPatch).toEqual({ sceneRange: null })
    })

    it('is sent only when it changed (typing the same exact count in To is no change)', () => {
      const saved = overviewForm({ ...DEFAULT_GUIDED_SETUP, scenesPerChapter: 4 })
      const same = withSceneText(cloneForm(saved), 'to', '4')
      expect(isDirty('overview', same, saved)).toBe(false)
      expect(send(same, saved).setupPatch).toBeUndefined()
      const other = withFieldText(cloneForm(saved), 'premise', 'Mara crosses the river.')
      expect(send(other, saved).setupPatch).toBeUndefined()
      const chaptersOnly = withSizeText(cloneForm(saved), 'chapters', '9')
      expect(send(chaptersOnly, saved).setupPatch).toEqual({ chapters: 9 })
    })

    it('refuses a pair out of range before Save with the pair sentence, never clamping', () => {
      const saved = overviewForm()
      for (const [from, to] of [['13', ''], ['0', ''], ['5', '3'], ['2', '13'], ['a', '3'], ['2.5', ''], ['', 'x']] as const) {
        const f = withSceneText(withSceneText(cloneForm(saved), 'from', from), 'to', to)
        expect(scenesProblem(f)).toBe(GUIDED_SCENE_RANGE_MESSAGE)
        expect(refusedValue('overview', f, saved)).toBe(GUIDED_SCENE_RANGE_MESSAGE)
      }
      expect(scenesProblem(withSceneText(cloneForm(saved), 'from', '12'))).toBeNull()
      expect(refusedValue('overview', withSceneText(withSceneText(cloneForm(saved), 'from', '2'), 'to', '12'), saved)).toBeNull()
      // a pair left as it was is not judged
      const wrongSaved = withSceneText(cloneForm(saved), 'from', '99')
      expect(refusedValue('overview', wrongSaved, wrongSaved)).toBeNull()
    })

    it('a save that failed after the file keeps the scenes unsaved so Save sends them again', () => {
      const saved = overviewForm()
      const sent = withSceneText(withSceneText(cloneForm(saved), 'from', '2'), 'to', '4')
      const after = afterSave('overview', sent, saved, ['setup'])
      expect(after.scenes).toEqual({ from: '', to: '' })
      expect(isDirty('overview', sent, after)).toBe(true)
      expect(afterSave('overview', sent, saved, []).scenes).toEqual({ from: '2', to: '4' })
    })

    it('an exact range shown as text reads back to the same range', () => {
      for (const r of [{ min: 2, max: 2 }, { min: 3, max: 6 }, { min: 1, max: 12 }]) {
        expect(scenesValue({ scenes: sceneTextOfRange(r) })).toEqual(r)
      }
    })
  })

  it('an edited number is saved as that number, alone', () => {
    const saved = overviewForm()
    const edited = withSizeText(cloneForm(saved), 'chapters', '12')
    expect(isDirty('overview', edited, saved)).toBe(true)
    const req = buildSaveRequest({ folder: FOLDER, template: 'overview', target: { kind: 'entry', id: 'story-overview' }, form: edited, saved, baseHash: 'h', rev: 3 })
    expect(req.setupPatch).toEqual({ chapters: 12 })
  })

  it('an edited number is kept when other fields are saved', () => {
    const saved = overviewForm({ ...DEFAULT_GUIDED_SETUP, chapters: 12 })
    const edited = withFieldText(cloneForm(saved), 'premise', 'Mara crosses the river.')
    const req = buildSaveRequest({ folder: FOLDER, template: 'overview', target: { kind: 'entry', id: 'story-overview' }, form: edited, saved, baseHash: 'h', rev: 3 })
    expect(req.setupPatch).toBeUndefined()
    expect(req.rev).toBeUndefined()
    expect(shownSize(edited, 'chapters')).toBe('12')
  })

  it('Use default goes back to null', () => {
    const saved = overviewForm({ ...DEFAULT_GUIDED_SETUP, length: 'novella', wordsPerScene: 900 })
    const back = useSizeDefault(cloneForm(saved), 'wordsPerScene')
    expect(shownSize(back, 'wordsPerScene')).toBe('2250')
    const req = buildSaveRequest({ folder: FOLDER, template: 'overview', target: { kind: 'entry', id: 'story-overview' }, form: back, saved, baseHash: 'h', rev: 4 })
    expect(req.setupPatch).toEqual({ wordsPerScene: null })
  })

  it('refuses a number outside the limits before Save and names the limits', () => {
    const saved = overviewForm()
    for (const [key, text, sentence] of [
      ['chapters', '0', 'Chapters must be a whole number from 1 to 100.'],
      ['chapters', '101', 'Chapters must be a whole number from 1 to 100.'],
      ['wordsPerScene', 'lots', 'Words per scene must be a whole number from 300 to 10,000.'],
      ['wordsPerScene', '299', 'Words per scene must be a whole number from 300 to 10,000.'],
      ['wordsPerScene', '', 'Words per scene must be a whole number from 300 to 10,000.']
    ] as const) {
      const f = withSizeText(cloneForm(saved), key, text)
      expect(sizeProblem(f, key)).toBe(sentence)
      expect(refusedValue('overview', f, saved)).toBe(sentence)
    }
    expect(refusedValue('overview', withSizeText(cloneForm(saved), 'wordsPerScene', '10,000'), saved)).toBeNull()
    expect(sizeProblem(withSizeText(cloneForm(saved), 'wordsPerScene', '10000'), 'wordsPerScene')).toBeNull()
  })

  it('a save that failed after the file keeps the sizes unsaved so Save sends them again', () => {
    const saved = overviewForm()
    const sent = withSizeText(cloneForm(saved), 'chapters', '9')
    const after = afterSave('overview', sent, saved, ['setup'])
    expect(after.size.chapters).toBeNull()
    expect(isDirty('overview', sent, after)).toBe(true)
  })

  it('warns quietly about long scenes above 6,000 words', () => {
    const f = overviewForm()
    expect(longSceneNote(f)).toBeNull()
    expect(longSceneNote(withSizeText(cloneForm(f), 'wordsPerScene', '6000'))).toBeNull()
    expect(longSceneNote(withSizeText(cloneForm(f), 'wordsPerScene', '6001'))).toBe('Long scenes need a model with a large context for continuity.')
  })

  it('words the checklist items of the chapter guide and Write', () => {
    expect(CHECK_STATUS_WORD.ready).toBe('Ready')
    expect(itemCaption({ id: 'chapterGuide', label: 'Chapter guide', template: null, status: 'missing', count: 0, entryIds: [] })).toBe('No chapters yet')
    expect(itemCaption({ id: 'chapterGuide', label: 'Chapter guide', template: null, status: 'done', count: 5, entryIds: [] })).toBe('5 chapters')
    expect(itemCaption({ id: 'write', label: 'Write', template: null, status: 'ready', count: 0, entryIds: [] })).toBe('Ready to start writing')
  })
})

// ---------------------------------------------------------------------------------------------
// The stores
// ---------------------------------------------------------------------------------------------

let story: GuidedStory | null
let plan: GuidedPlanFile | null
let planDamaged: string | null
let applyAnswers: (GuidedApplyResult | Error)[]
let applied: GuidedApplyRequest[]
let planJobRequests: GuidedPlanJobRequest[]
let saved: GuidedSaveDocRequest[]
let chapterScenesRequests: GuidedSetChapterScenesRequest[]
let chapterScenesRefusal: string | null

function route(channel: string, args: unknown[]): unknown {
  switch (channel) {
    case 'guided:get':
      return { story, damaged: null, docs: DOCS, plan, planDamaged }
    case 'guided:jobs':
    case 'guided:planJobs':
      return []
    case 'guided:applyProposal': {
      applied.push(args[0] as GuidedApplyRequest)
      const next = applyAnswers.shift()
      if (!next) return { ok: true, warnings: [] }
      if (next instanceof Error) throw next
      return next
    }
    case 'guided:planJob': {
      const req = args[0] as GuidedPlanJobRequest
      planJobRequests.push(req)
      return job('pj1', 'queued', req.kind)
    }
    case 'guided:setChapterScenes': {
      const req = args[0] as GuidedSetChapterScenesRequest
      chapterScenesRequests.push(req)
      if (chapterScenesRefusal) throw new Error(chapterScenesRefusal)
      const rest = { ...(plan?.chapterScenes ?? {}) }
      if (req.range) rest[req.chapterId] = req.range
      else delete rest[req.chapterId]
      plan = { ...(plan as GuidedPlanFile), chapterScenes: rest }
      return { plan }
    }
    case 'guided:saveDoc': {
      saved.push(args[0] as GuidedSaveDocRequest)
      const patch = (args[0] as GuidedSaveDocRequest).setupPatch
      // The PC keeps scenesPerChapter and sceneRange in step (applySetupPatch is the engine's own rule).
      if (patch && story) story = { ...story, rev: 4, setup: applySetupPatch(story.setup, patch) }
      return { ok: true, hash: 'h-after', entryId: 'story-overview', rev: 4 }
    }
    case 'novel:readFile': {
      const path = args[1] as string
      return { path, text: '---\nname: Story overview\nkind: lore\n---\n\n## Premise\nMara crosses.\n', hash: 'h1', meta: {}, readOnly: false, journal: null }
    }
    default:
      return undefined
  }
}

function job(id: string, status: GuidedPlanJob['status'], kind: GuidedPlanJob['kind'], extra: Partial<GuidedPlanJob> = {}): GuidedPlanJob {
  return { id, folder: FOLDER, kind, chapterId: null, status, text: '', progress: null, proposalIds: [], failed: [], error: null, warnings: [], startedAt: 1, endedAt: null, ...extra }
}

const flush = async (): Promise<void> => {
  for (let i = 0; i < 8; i++) await Promise.resolve()
  await new Promise((r) => setTimeout(r, 0))
}

beforeAll(() => {
  ;(globalThis as unknown as { window: unknown }).window = { rulz: { invoke: invokeMock, on: () => () => undefined }, addEventListener: () => undefined }
})

beforeEach(async () => {
  vi.clearAllMocks()
  busy.reason = null
  story = { ...STORY, setup: { ...STORY.setup } }
  plan = planWith({ chapters: chaptersProposal(), scenes: [scenesProposal()], redo: [redoProposal()] })
  planDamaged = null
  applyAnswers = []
  applied = []
  planJobRequests = []
  saved = []
  chapterScenesRequests = []
  chapterScenesRefusal = null
  invokeMock.mockImplementation(async (channel: string, ...args: unknown[]) => route(channel, args))
  useNovel.setState({ folder: FOLDER, state: novelState() })
  await useGuided.getState().init()
  useGuided.getState().enter(FOLDER)
  useGuidedPlan.getState().reset()
  await flush()
})

describe('plan state in the guided store', () => {
  it('reads the plan from guided:get and follows guided:planChanged and guided:planJob', async () => {
    expect(useGuided.getState().plan?.chapters?.id).toBe('g-aaaaaaaaaaaa')
    const next = planWith({ scenes: [scenesProposal()] })
    listeners['guided:planChanged']({ folder: FOLDER, plan: next, damaged: null } as never)
    expect(useGuided.getState().plan).toBe(next)
    listeners['guided:planChanged']({ folder: 'C:/other', plan: null, damaged: 'x' } as never)
    expect(useGuided.getState().plan).toBe(next)
    listeners['guided:planJob'](job('pj1', 'writing', 'planChapters') as never)
    expect(useGuided.getState().planJobs.pj1.status).toBe('writing')
  })

  it('keeps a damaged plan file reported and shows no plan; an S1 computer without a plan reads as none', async () => {
    plan = null
    planDamaged = 'The plan file is not valid JSON.'
    await useGuided.getState().refresh()
    expect(useGuided.getState().plan).toBeNull()
    expect(useGuided.getState().planDamaged).toBe('The plan file is not valid JSON.')
    invokeMock.mockImplementation(async (channel: string) => (channel === 'guided:get' ? { story, damaged: null, docs: DOCS } : undefined))
    await useGuided.getState().refresh()
    expect(useGuided.getState().plan).toBeNull()
    expect(useGuided.getState().planDamaged).toBeNull()
  })

  it('the checklist counts a waiting list as no change, and Write turns Ready when everything is done', () => {
    // (the pure rules are in shared tests; here the store feeds them)
    const st = useNovel.getState().state as NovelProjectState
    expect(useGuided.getState().plan?.scenes).toHaveLength(1)
    expect(readiness({ state: st, docs: DOCS, story: story!, plan: useGuided.getState().plan }).pendingProposals).toBe(3)
  })
})

describe('Accept, Reject and Try again', () => {
  const find = () => useGuided.getState().plan!

  it('Add these chapters sends the edited cards in order and clears the edits when it went through', async () => {
    const p = find().chapters!
    const plans = useGuidedPlan.getState()
    plans.moveCard(p, 2, -1)
    plans.removeCard(p, 0)
    plans.editChapter(p, 'c-c', { title: 'Three, again' })
    expect(editedCardLabels()).toEqual(['Planned chapters'])
    const ok = await plans.apply(p)
    expect(ok).toBe(true)
    const req = applied[0] as Extract<GuidedApplyRequest, { kind: 'chapters' }>
    expect(req.chapters.map((c) => [c.key, c.title])).toEqual([
      ['c-c', 'Three, again'],
      ['c-b', 'Two']
    ])
    expect(useGuidedPlan.getState().edits).toEqual({})
    expect(novelFake.reloadState).toHaveBeenCalled()
  })

  it('a conflict keeps the card and its edits, and Replace anyway sends force only when canForce', async () => {
    const p = find().scenes[0]
    const plans = useGuidedPlan.getState()
    plans.editScene(p, 's-1', { title: 'The shore' })
    applyAnswers = [{ ok: false, reason: 'conflict', message: 'The chapter changed.', canForce: true }]
    expect(await plans.apply(p)).toBe(false)
    expect(useGuidedPlan.getState().notes[p.id]).toMatchObject({ tone: 'warn', text: 'The chapter changed.', canForce: true })
    expect(useGuidedPlan.getState().edits[p.id]).toBeDefined()
    expect(applied[0]).not.toHaveProperty('force')
    expect(await useGuidedPlan.getState().apply(p, { force: true })).toBe(true)
    expect(applied[1]).toMatchObject({ kind: 'scenes', force: true })
    expect((applied[1] as Extract<GuidedApplyRequest, { kind: 'scenes' }>).scenes[0].title).toBe('The shore')
    expect(useGuidedPlan.getState().notes[p.id]).toBeUndefined()
  })

  it('a conflict without canForce offers no Replace anyway', async () => {
    const p = find().scenes[0]
    applyAnswers = [{ ok: false, reason: 'conflict', message: 'Chapter 2 has written scenes.', canForce: false }]
    await useGuidedPlan.getState().apply(p)
    expect(useGuidedPlan.getState().notes[p.id].canForce).toBe(false)
  })

  it('an answer of gone drops the edits and says it was dealt with elsewhere', async () => {
    const p = find().redo[0]
    useGuidedPlan.getState().setRedoText(p, { title: 'Mine' })
    applyAnswers = [{ ok: false, reason: 'gone' }]
    await useGuidedPlan.getState().apply(p)
    expect(useGuidedPlan.getState().edits[p.id]).toBeUndefined()
    expect(toastMock.message).toHaveBeenCalledWith('This plan was already accepted or rejected on another screen.')
  })

  it('a lost reply keeps the card with an error and can be tried again', async () => {
    const p = find().chapters!
    applyAnswers = [new Error('The connection was lost.')]
    expect(await useGuidedPlan.getState().apply(p)).toBe(false)
    expect(useGuidedPlan.getState().notes[p.id]).toMatchObject({ tone: 'danger', text: 'The connection was lost.' })
    expect(useGuidedPlan.getState().applying[p.id]).toBeUndefined()
    expect(await useGuidedPlan.getState().apply(p)).toBe(true)
  })

  it('does not ask the PC to accept an empty list', async () => {
    const p = find().chapters!
    for (let i = 0; i < 3; i++) useGuidedPlan.getState().removeCard(p, 0)
    expect(await useGuidedPlan.getState().apply(p)).toBe(false)
    expect(applied).toHaveLength(0)
    expect(useGuidedPlan.getState().notes[p.id].text).toMatch(/at least one chapter/)
  })

  it('shows warnings of an accepted plan', async () => {
    applyAnswers = [{ ok: true, warnings: ['"Oskar" is not in the story bible and was left out.'] }]
    await useGuidedPlan.getState().apply(find().scenes[0])
    expect(toastMock.warning).toHaveBeenCalledWith('"Oskar" is not in the story bible and was left out.')
  })

  it('Reject drops the proposal on the PC and forgets its edits', async () => {
    const p = find().scenes[0]
    useGuidedPlan.getState().removeCard(p, 0)
    await useGuidedPlan.getState().reject(p)
    expect(invokeMock).toHaveBeenCalledWith('guided:dropProposal', FOLDER, p.id)
    expect(useGuidedPlan.getState().edits[p.id]).toBeUndefined()
  })

  it('Try again starts the same job with the same note; the old edits go when its result replaces the card', async () => {
    const p = { ...find().scenes[0], note: 'shorter' }
    expect(await useGuidedPlan.getState().tryAgain(p)).toBeUndefined()
    expect(planJobRequests[0]).toEqual({ kind: 'planScenes', folder: FOLDER, chapterId: 'c2', count: 2, note: 'shorter' })
  })

  it('Try again on a list that recorded its range sends that range', async () => {
    const p = { ...find().scenes[0], note: 'shorter', range: { min: 2, max: 4 } }
    await useGuidedPlan.getState().tryAgain(p)
    expect(planJobRequests[0]).toEqual({ kind: 'planScenes', folder: FOLDER, chapterId: 'c2', range: { min: 2, max: 4 }, note: 'shorter' })
  })

  it('edits of a proposal that is gone from the plan are dropped', async () => {
    const p = find().scenes[0]
    useGuidedPlan.getState().removeCard(p, 0)
    expect(useGuidedPlan.getState().edits[p.id]).toBeDefined()
    listeners['guided:planChanged']({ folder: FOLDER, plan: planWith({ chapters: find().chapters }), damaged: null } as never)
    expect(useGuidedPlan.getState().edits[p.id]).toBeUndefined()
  })
})

describe('a chapter\'s own scene range', () => {
  it('saves through guided:setChapterScenes and the plan follows', async () => {
    expect(await useGuidedPlan.getState().setChapterScenes('c1', { min: 2, max: 4 })).toBeNull()
    expect(chapterScenesRequests).toEqual([{ folder: FOLDER, chapterId: 'c1', range: { min: 2, max: 4 } }])
    expect(useGuided.getState().plan?.chapterScenes).toEqual({ c1: { min: 2, max: 4 } })
    const setup = useGuided.getState().story!.setup
    expect(chapterScenesLine(useGuided.getState().plan, setup, 'c1')).toEqual({ text: 'Scenes 2-4', own: true })
    // the Plan scenes dialog now starts from it
    const outline = { format: 1, chapters: [] as NovelChapter[] }
    expect(dialogPrefill({ kind: 'scenes', chapterId: 'c1' }, setup, outline, {}, useGuided.getState().plan)).toEqual({ count: 2, range: { min: 2, max: 4 } })
  })

  it('Use the story\'s default sends null and removes the entry', async () => {
    await useGuidedPlan.getState().setChapterScenes('c1', { min: 2, max: 4 })
    expect(await useGuidedPlan.getState().setChapterScenes('c1', null)).toBeNull()
    expect(chapterScenesRequests[1]).toEqual({ folder: FOLDER, chapterId: 'c1', range: null })
    expect(useGuided.getState().plan?.chapterScenes).toEqual({})
    expect(chapterScenesLine(useGuided.getState().plan, useGuided.getState().story!.setup, 'c1')?.own).toBe(false)
  })

  it('an answer older than the plan on screen is ignored', async () => {
    const current = { ...(useGuided.getState().plan as GuidedPlanFile), rev: 7, chapterScenes: { c1: { min: 5, max: 6 } } }
    useGuided.setState({ plan: current })
    invokeMock.mockImplementationOnce(async () => ({ plan: { ...current, rev: 6, chapterScenes: { c1: { min: 1, max: 2 } } } }))
    expect(await useGuidedPlan.getState().setChapterScenes('c1', { min: 1, max: 2 })).toBeNull()
    expect(useGuided.getState().plan).toBe(current)
    // an equal or newer answer is installed; so is any answer when there is no plan yet
    const newer = { ...current, rev: 8 }
    invokeMock.mockImplementationOnce(async () => ({ plan: newer }))
    await useGuidedPlan.getState().setChapterScenes('c1', null)
    expect(useGuided.getState().plan).toBe(newer)
    useGuided.setState({ plan: null })
    invokeMock.mockImplementationOnce(async () => ({ plan: current }))
    await useGuidedPlan.getState().setChapterScenes('c1', null)
    expect(useGuided.getState().plan).toBe(current)
  })

  it('returns the refusal sentence and leaves the plan alone', async () => {
    const before = useGuided.getState().plan
    chapterScenesRefusal = GUIDED_CHAPTER_GONE_MESSAGE
    expect(await useGuidedPlan.getState().setChapterScenes('c9', { min: 1, max: 2 })).toBe(GUIDED_CHAPTER_GONE_MESSAGE)
    expect(useGuided.getState().plan).toBe(before)
    chapterScenesRefusal = GUIDED_SCENE_RANGE_MESSAGE
    expect(await useGuidedPlan.getState().setChapterScenes('c1', { min: 5, max: 3 })).toBe(GUIDED_SCENE_RANGE_MESSAGE)
  })

  it('the chapter menu form reads From and To the way the dialogs do', () => {
    expect(sceneRangeFromFields('2', '4')).toEqual({ range: { min: 2, max: 4 } })
    expect(sceneRangeFromFields('', '')).toEqual({ range: null })
    expect(sceneRangeFromFields('5', '')).toEqual({ range: { min: 5, max: 5 } })
    expect(sceneRangeFromFields('5', '2')).toEqual({ problem: GUIDED_SCENE_RANGE_MESSAGE })
  })

  it('written chapters cannot take a range, like the other plan actions', () => {
    const rows = chapterRows(novelState({ words: { 'manuscript/c1-s1.md': 120 } }).outline, { 'manuscript/c1-s1.md': 120 }, plan)
    expect(rows[0].canPlanScenes).toBe(false)
    expect(rows[1].canPlanScenes).toBe(true)
  })
})

describe('planning jobs', () => {
  it('Plan scenes starts from the dialog with the range and note, then closes it', async () => {
    const plans = useGuidedPlan.getState()
    plans.openDialog({ kind: 'scenes', chapterId: 'c2' })
    expect(await useGuidedPlan.getState().planFromDialog({ min: 3, max: 5 }, 'one is a chase')).toBe(true)
    expect(planJobRequests[0]).toEqual({ kind: 'planScenes', folder: FOLDER, chapterId: 'c2', range: { min: 3, max: 5 }, note: 'one is a chase' })
    expect(planJobRequests[0]).not.toHaveProperty('count')
    expect(useGuidedPlan.getState().dialog).toBeNull()
    expect(useGuided.getState().planJobs.pj1).toBeDefined()
  })

  it('Plan scenes with both fields empty sends neither range nor count', async () => {
    useGuidedPlan.getState().openDialog({ kind: 'scenes', chapterId: 'c2' })
    expect(await useGuidedPlan.getState().planFromDialog(null, '')).toBe(true)
    expect(planJobRequests[0]).toEqual({ kind: 'planScenes', folder: FOLDER, chapterId: 'c2', note: '' })
  })

  it('Plan chapters sends the count, and Plan all remaining sends no number', async () => {
    useGuidedPlan.getState().openDialog({ kind: 'chapters', chapterId: null })
    expect(await useGuidedPlan.getState().planFromDialog(12, '')).toBe(true)
    expect(planJobRequests[0]).toEqual({ kind: 'planChapters', folder: FOLDER, count: 12, note: '' })
    useGuidedPlan.getState().openDialog({ kind: 'all', chapterId: null })
    expect(await useGuidedPlan.getState().planFromDialog(null, '')).toBe(true)
    expect(planJobRequests[1]).toEqual({ kind: 'planAll', folder: FOLDER, note: '' })
  })

  it('is refused with the reason while something else uses the model', async () => {
    busy.reason = 'A chat reply is running.'
    expect(await useGuidedPlan.getState().startJob({ kind: 'storyCheck', folder: FOLDER })).toBe(false)
    expect(planJobRequests).toHaveLength(0)
    expect(toastMock.message).toHaveBeenCalledWith('A chat reply is running. Try again when it has finished.')
  })

  it('is refused while plan.json is damaged', async () => {
    useGuided.setState({ planDamaged: 'The plan file is not valid JSON.' })
    expect(await useGuidedPlan.getState().startJob({ kind: 'planAll', folder: FOLDER, note: '' })).toBe(false)
    expect(planJobRequests).toHaveLength(0)
  })

  it('Retry repeats the request of a job that ended with an error, and forgets the old job', async () => {
    await useGuidedPlan.getState().startJob({ kind: 'planChapters', folder: FOLDER, count: 5, note: 'x' })
    const failed = job('pj1', 'error', 'planChapters', { error: 'The model declined to plan this.', text: "I can't help" })
    listeners['guided:planJob'](failed as never)
    await useGuidedPlan.getState().retryJob(failed)
    expect(planJobRequests).toHaveLength(2)
    expect(planJobRequests[1]).toEqual(planJobRequests[0])
    expect(invokeMock).toHaveBeenCalledWith('guided:dismiss', 'pj1')
  })

  it('Stop sends guided:abort for a running planning job', () => {
    listeners['guided:planJob'](job('pj9', 'writing', 'planAll', { progress: { done: 1, of: 4, chapterId: 'c2' } }) as never)
    useGuided.getState().abort()
    expect(invokeMock).toHaveBeenCalledWith('guided:abort', 'pj9')
  })

  it('Check my story and Clear use the story check channels', async () => {
    await useGuidedPlan.getState().checkStory()
    expect(planJobRequests[0]).toEqual({ kind: 'storyCheck', folder: FOLDER })
    await useGuidedPlan.getState().clearCheck()
    expect(invokeMock).toHaveBeenCalledWith('guided:clearCheck', FOLDER)
  })
})

describe('Open and Fix it', () => {
  it('opens a wizard and asks for the field to be focused once it is shown', () => {
    useGuidedPlan.getState().openTarget({ kind: 'wizard', template: 'style', entryId: null, fieldId: 'pov' })
    const g = useGuided.getState()
    expect(g.pane).toEqual({ kind: 'wizard', key: 'style' })
    expect(g.focusField).toEqual({ key: 'style', fieldId: 'pov' })
  })

  it('opens a list, and a chapter with its Plan dialog', () => {
    useGuidedPlan.getState().openTarget({ kind: 'list', template: 'character' })
    expect(useGuided.getState().pane).toEqual({ kind: 'list', template: 'character' })
    useGuidedPlan.getState().openTarget({ kind: 'chapter', chapterId: 'c2', action: 'planScenes' })
    expect(useGuided.getState().pane).toEqual({ kind: 'chapters' })
    expect(useGuidedPlan.getState().dialog).toEqual({ kind: 'scenes', chapterId: 'c2' })
    expect(useGuidedPlan.getState().focus?.chapterId).toBe('c2')
    useGuidedPlan.getState().closeDialog()
    useGuidedPlan.getState().openTarget({ kind: 'chapter', chapterId: null, action: 'planChapters' })
    expect(useGuidedPlan.getState().dialog).toEqual({ kind: 'chapters', chapterId: null })
  })

  it('a bible entry target without an entry id opens its list', () => {
    useGuidedPlan.getState().openTarget({ kind: 'wizard', template: 'character', entryId: null, fieldId: null })
    expect(useGuided.getState().pane).toEqual({ kind: 'list', template: 'character' })
  })

  it('Open in the Editor leaves the guided view for the first scene', async () => {
    await useGuided.getState().openInEditor('c1-s1')
    expect(useGuided.getState().mode).toBe('editor')
    expect(novelFake.selectScene).toHaveBeenCalledWith('c1-s1')
  })

  it('Start writing opens the Write pane', () => {
    useGuided.getState().openReady()
    expect(useGuided.getState().pane).toEqual({ kind: 'ready' })
    useGuided.getState().openWrite()
    expect(useGuided.getState().pane).toEqual({ kind: 'write' })
  })
})

describe('story size through the store', () => {
  it('saves the author numbers with the rev, and the story setup follows', async () => {
    useGuided.getState().openWizard('overview')
    await flush()
    const key = 'overview'
    useGuided.getState().setSize(key, 'chapters', '12')
    useGuided.getState().setSize(key, 'wordsPerScene', '2000')
    expect(await useGuided.getState().save(key)).toBe(true)
    expect(saved[0].setupPatch).toEqual({ chapters: 12, wordsPerScene: 2000 })
    expect(saved[0].rev).toBe(3)
    const setup = useGuided.getState().story!.setup
    expect(setup).toMatchObject({ chapters: 12, scenesPerChapter: null, wordsPerScene: 2000 })
    expect(storySize(setup)).toEqual({ chapters: 12, scenesPerChapter: 2, wordsPerScene: 2000, sceneRange: { min: 2, max: 2 } })
  })

  it('saves a scene range as sceneRange alone, and the story setup keeps both keys in step', async () => {
    useGuided.getState().openWizard('overview')
    await flush()
    useGuided.getState().setScenes('overview', 'from', '3')
    useGuided.getState().setScenes('overview', 'to', '6')
    expect(await useGuided.getState().save('overview')).toBe(true)
    expect(saved[0].setupPatch).toEqual({ sceneRange: { min: 3, max: 6 } })
    expect(saved[0].setupPatch).not.toHaveProperty('scenesPerChapter')
    const setup = useGuided.getState().story!.setup
    expect(setup).toMatchObject({ scenesPerChapter: 3, sceneRange: { min: 3, max: 6 } })
    expect(storySize(setup).sceneRange).toEqual({ min: 3, max: 6 })
    // the form now shows what was saved, so it is not dirty
    const d = useGuided.getState().drafts.overview
    expect(isDirty('overview', d.form, d.saved)).toBe(false)
  })

  it('an exact count is saved as the range n to n and kept as scenesPerChapter', async () => {
    useGuided.getState().openWizard('overview')
    await flush()
    useGuided.getState().setScenes('overview', 'from', '5')
    expect(await useGuided.getState().save('overview')).toBe(true)
    expect(saved[0].setupPatch).toEqual({ sceneRange: { min: 5, max: 5 } })
    const setup = useGuided.getState().story!.setup
    expect(setup.scenesPerChapter).toBe(5)
    expect(setup.sceneRange).toBeUndefined()
    useGuided.getState().resetScenes('overview')
    expect(useGuided.getState().drafts.overview.form.scenes).toEqual({ from: '', to: '' })
  })

  it('refuses a scene pair out of range without calling the PC, with the pair sentence', async () => {
    useGuided.getState().openWizard('overview')
    await flush()
    useGuided.getState().setScenes('overview', 'from', '13')
    expect(await useGuided.getState().save('overview')).toBe(false)
    expect(saved).toHaveLength(0)
    expect(useGuided.getState().drafts.overview.message?.text).toBe(GUIDED_SCENE_RANGE_MESSAGE)
    // typing again clears the sentence
    useGuided.getState().setScenes('overview', 'from', '3')
    expect(useGuided.getState().drafts.overview.message).toBeNull()
  })

  it('refuses a number out of range without calling the PC', async () => {
    useGuided.getState().openWizard('overview')
    await flush()
    useGuided.getState().setSize('overview', 'chapters', '101')
    expect(await useGuided.getState().save('overview')).toBe(false)
    expect(saved).toHaveLength(0)
    expect(useGuided.getState().drafts.overview.message?.text).toBe('Chapters must be a whole number from 1 to 100.')
  })

  it('picking a length through the store fills the numbers and Use default clears one', async () => {
    useGuided.getState().openWizard('overview')
    await flush()
    useGuided.getState().setSize('overview', 'chapters', '12')
    useGuided.getState().setLength('overview', 'short')
    const f = useGuided.getState().drafts.overview.form
    expect(f.length).toBe('short')
    expect(f.size).toEqual({ chapters: null, wordsPerScene: null })
    expect(f.scenes).toEqual({ from: '', to: '' })
    useGuided.getState().setSize('overview', 'chapters', '7')
    useGuided.getState().resetSize('overview', 'chapters')
    expect(useGuided.getState().drafts.overview.form.size.chapters).toBeNull()
  })
})

describe('an Editor field keeps the typed text through a conflict', () => {
  it('the reload arrives before the conflict answer, and Use mine still has what was typed', async () => {
    let core!: DraftCore
    // The store reloads the project (new outside value) before it answers 'conflict'.
    const commit = vi.fn(async (_v: string, _began: string) => {
      core.setValue('Theirs')
      return 'conflict'
    })
    core = new DraftCore('Original', commit, () => undefined)
    core.type('My beats')
    await core.flush()
    expect(commit).toHaveBeenCalledWith('My beats', 'Original')
    expect(core.conflict).toBe(true)
    expect(core.draft).toBe('My beats')
    expect(core.dirty).toBe(true)
    // Use mine sends again, based on the value shown now.
    commit.mockImplementationOnce(async () => 'ok')
    core.keepMine()
    await Promise.resolve()
    await Promise.resolve()
    expect(commit).toHaveBeenLastCalledWith('My beats', 'Theirs')
    expect(core.conflict).toBe(false)
  })

  it('Discard mine shows the outside value, and text typed during the commit is kept', async () => {
    let core!: DraftCore
    const commit = vi.fn(async () => {
      core.setValue('Theirs')
      core.type('My beats, and more')
      return 'conflict'
    })
    core = new DraftCore('Original', commit, () => undefined)
    core.type('My beats')
    await core.flush()
    expect(core.draft).toBe('My beats, and more')
    core.discardMine()
    expect(core.draft).toBe('Theirs')
    expect(core.dirty).toBe(false)
  })

  it('a normal commit follows the reloaded value afterwards', async () => {
    let core!: DraftCore
    core = new DraftCore('A', async () => (core.setValue('B'), 'ok'), () => undefined)
    core.type('B')
    await core.flush()
    expect(core.draft).toBe('B')
    expect(core.dirty).toBe(false)
  })
})

describe('draft commits that overlap or fail', () => {
  it('text typed during a commit is sent right after it, based on the value the project shows then', async () => {
    let core!: DraftCore
    const sent: [string, string][] = []
    let first = true
    core = new DraftCore('A', async (v, began) => {
      sent.push([v, began])
      if (first) {
        first = false
        core.setValue('AB')
        core.type('ABC')
        void core.flush() // blur or unmount while the commit runs
      }
      return 'ok'
    }, () => undefined)
    core.type('AB')
    await core.flush()
    expect(sent).toEqual([
      ['AB', 'A'],
      ['ABC', 'AB']
    ])
    expect(core.dirty).toBe(false)
  })

  it('an error keeps the typed text, unsent, and the next flush tries again', async () => {
    let core!: DraftCore
    const results: unknown[] = ['error', 'ok']
    const commit = vi.fn(async () => results.shift())
    core = new DraftCore('A', commit, () => undefined)
    core.type('Mine')
    await core.flush()
    expect(core.draft).toBe('Mine')
    expect(core.dirty).toBe(true)
    expect(core.failed).toBe(true)
    expect(core.conflict).toBe(false)
    await core.flush()
    expect(commit).toHaveBeenCalledTimes(2)
    expect(core.failed).toBe(false)
  })

  it('a thrown commit counts as an error, not as success', async () => {
    const core = new DraftCore('A', async () => { throw new Error('x') }, () => undefined)
    core.type('Mine')
    await core.flush()
    expect(core.draft).toBe('Mine')
    expect(core.dirty).toBe(true)
  })
})

describe('Retry and note length', () => {
  const j = (kind: GuidedPlanJob['kind'], chapterId: string | null = null): GuidedPlanJob => job('x1', 'error', kind, { chapterId })

  it('rebuilds the request of a job this window did not start, when it can', async () => {
    expect(retryRequestOf(j('storyCheck'), undefined)).toEqual({ kind: 'storyCheck', folder: FOLDER })
    expect(retryRequestOf(j('planAll'), undefined)).toEqual({ kind: 'planAll', folder: FOLDER, note: '' })
    // A job carries no note or count, so these cannot be rebuilt: no Retry.
    expect(retryRequestOf(j('planChapters'), undefined)).toBeNull()
    expect(retryRequestOf(j('planScenes', 'c2'), undefined)).toBeNull()
    expect(retryRequestOf(j('redoChapter', 'c2'), undefined)).toBeNull()
    const known = { kind: 'planScenes', folder: FOLDER, chapterId: 'c2', count: 4, note: 'x' } as const
    expect(retryRequestOf(j('planScenes', 'c2'), known)).toBe(known)
    // The store repeats the rebuilt request, and does nothing (keeps the job) when there is none.
    listeners['guided:planJob'](j('storyCheck') as never)
    await useGuidedPlan.getState().retryJob(j('storyCheck'))
    expect(planJobRequests[0]).toEqual({ kind: 'storyCheck', folder: FOLDER })
    planJobRequests.length = 0
    await useGuidedPlan.getState().retryJob(j('planScenes', 'c2'))
    expect(planJobRequests).toHaveLength(0)
  })

  it('checks the note length for every dialog, redo and all included', () => {
    const long = 'x'.repeat(2001)
    for (const d of [{ kind: 'redo', chapterId: 'c2' }, { kind: 'all', chapterId: null }, { kind: 'chapters', chapterId: null }, { kind: 'scenes', chapterId: 'c2' }] as const) {
      expect(dialogProblem(d, 3, long)).toMatch(/longer than 2,000 characters/)
      expect(dialogProblem(d, 3, 'x'.repeat(2000))).toBeNull()
    }
  })
})
