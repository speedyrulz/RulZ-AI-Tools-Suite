/// <reference lib="dom" />
// Guided writing S2, desktop: the chapter guide's rules (lib/guidedPlanView.ts), the story-size fields (lib/guidedForm.ts) and the
// stores (stores/guided.ts, stores/guidedPlan.ts) with a fake window API. No component is rendered.
// Design: docs/guided-writing-design.md, section 10.
import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  DEFAULT_GUIDED_SETUP,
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
  type GuidedSetup,
  type GuidedStory
} from '../src/shared/guided'
import { emptyPlan, readiness, storySize } from '../src/shared/guidedPlan'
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
  refusedValue,
  shownSize,
  sizeProblem,
  useSizeDefault,
  withLength,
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
    expect(dialogPrefill(scenes, setup({ length: 'novella' }), outline, {})).toEqual({ count: 3 })
    expect(dialogPrefill(scenes, setup({ length: 'novella', scenesPerChapter: 5 }), outline, {})).toEqual({ count: 5 })
    expect(dialogPrefill({ kind: 'all', chapterId: null }, setup({ length: 'short' }), outline, {})).toEqual({ count: 2 })
  })

  it('Plan chapters asks for the chapters still missing when some exist (at least one)', () => {
    const have = { format: 1, chapters: [plannedChapter('c1', 'A'), plannedChapter('c2', 'B'), blankChapter()] }
    expect(dialogPrefill({ kind: 'chapters', chapterId: null }, setup({ length: 'short' }), have, {})).toEqual({ count: 1 })
    expect(dialogPrefill({ kind: 'chapters', chapterId: null }, setup({ length: 'novella' }), have, {})).toEqual({ count: 6 })
  })

  it('build the planning request from the number and the note; redo needs a note', () => {
    expect(dialogRequest(FOLDER, { kind: 'chapters', chapterId: null }, 6, ' darker ')).toEqual({ kind: 'planChapters', folder: FOLDER, count: 6, note: 'darker' })
    expect(dialogRequest(FOLDER, { kind: 'scenes', chapterId: 'c2' }, 4, '')).toEqual({ kind: 'planScenes', folder: FOLDER, chapterId: 'c2', count: 4, note: '' })
    expect(dialogRequest(FOLDER, { kind: 'all', chapterId: null }, 2, 'x')).toEqual({ kind: 'planAll', folder: FOLDER, note: 'x' })
    expect(dialogRequest(FOLDER, { kind: 'redo', chapterId: 'c2' }, 1, 'sharper')).toEqual({ kind: 'redoChapter', folder: FOLDER, chapterId: 'c2', note: 'sharper' })
    expect(dialogRequest(FOLDER, { kind: 'scenes', chapterId: null }, 4, '')).toBeNull()
    expect(dialogProblem({ kind: 'redo', chapterId: 'c2' }, null, '  ')).toMatch(/what to change/i)
    expect(dialogProblem({ kind: 'redo', chapterId: 'c2' }, null, 'sharper')).toBeNull()
    expect(dialogProblem({ kind: 'chapters', chapterId: null }, 101, '')).toMatch(/1 to 100/)
    expect(dialogProblem({ kind: 'scenes', chapterId: 'c2' }, 13, '')).toMatch(/1 to 12/)
    expect(dialogProblem({ kind: 'scenes', chapterId: 'c2' }, 12, '')).toBeNull()
  })

  it('Try again repeats the job with the same note', () => {
    expect(tryAgainRequest(FOLDER, { ...chaptersProposal(), note: 'grim' })).toEqual({ kind: 'planChapters', folder: FOLDER, count: 3, note: 'grim' })
    expect(tryAgainRequest(FOLDER, scenesProposal({ note: 'short' }))).toEqual({ kind: 'planScenes', folder: FOLDER, chapterId: 'c2', count: 2, note: 'short' })
    expect(tryAgainRequest(FOLDER, { ...redoProposal(), note: 'warmer' })).toEqual({ kind: 'redoChapter', folder: FOLDER, chapterId: 'c2', note: 'warmer' })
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
    expect([shownSize(f, 'chapters'), shownSize(f, 'scenesPerChapter'), shownSize(f, 'wordsPerScene')]).toEqual(['8', '3', '2250'])
    expect(isDirty('overview', f, cloneForm(f))).toBe(false)
  })

  it('shows the author numbers when set', () => {
    const f = overviewForm({ ...DEFAULT_GUIDED_SETUP, length: 'short', chapters: 5, wordsPerScene: 900 })
    expect([shownSize(f, 'chapters'), shownSize(f, 'scenesPerChapter'), shownSize(f, 'wordsPerScene')]).toEqual(['5', '2', '900'])
  })

  it('picking a length fills the three numbers with its defaults and saves them as null', () => {
    const saved = overviewForm({ ...DEFAULT_GUIDED_SETUP, length: 'novel', chapters: 12, scenesPerChapter: 4, wordsPerScene: 900 })
    const picked = withLength(cloneForm(saved), 'short')
    expect([shownSize(picked, 'chapters'), shownSize(picked, 'scenesPerChapter'), shownSize(picked, 'wordsPerScene')]).toEqual(['3', '2', '1800'])
    const req = buildSaveRequest({ folder: FOLDER, template: 'overview', target: { kind: 'entry', id: 'story-overview' }, form: picked, saved, baseHash: 'h', rev: 3 })
    expect(req.setupPatch).toEqual({ length: 'short', chapters: null, scenesPerChapter: null, wordsPerScene: null })
    expect(req.rev).toBe(3)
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
    const saved = overviewForm({ ...DEFAULT_GUIDED_SETUP, length: 'novella', scenesPerChapter: 5 })
    const back = useSizeDefault(cloneForm(saved), 'scenesPerChapter')
    expect(shownSize(back, 'scenesPerChapter')).toBe('3')
    const req = buildSaveRequest({ folder: FOLDER, template: 'overview', target: { kind: 'entry', id: 'story-overview' }, form: back, saved, baseHash: 'h', rev: 4 })
    expect(req.setupPatch).toEqual({ scenesPerChapter: null })
  })

  it('refuses a number outside the limits before Save and names the limits', () => {
    const saved = overviewForm()
    for (const [key, text, sentence] of [
      ['chapters', '0', 'Chapters must be a whole number from 1 to 100.'],
      ['chapters', '101', 'Chapters must be a whole number from 1 to 100.'],
      ['scenesPerChapter', '2.5', 'Scenes per chapter must be a whole number from 1 to 12.'],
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
    case 'guided:saveDoc': {
      saved.push(args[0] as GuidedSaveDocRequest)
      const patch = (args[0] as GuidedSaveDocRequest).setupPatch
      if (patch && story) story = { ...story, rev: 4, setup: { ...story.setup, ...patch } }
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

  it('edits of a proposal that is gone from the plan are dropped', async () => {
    const p = find().scenes[0]
    useGuidedPlan.getState().removeCard(p, 0)
    expect(useGuidedPlan.getState().edits[p.id]).toBeDefined()
    listeners['guided:planChanged']({ folder: FOLDER, plan: planWith({ chapters: find().chapters }), damaged: null } as never)
    expect(useGuidedPlan.getState().edits[p.id]).toBeUndefined()
  })
})

describe('planning jobs', () => {
  it('Plan scenes starts from the dialog with the number and note, then closes it', async () => {
    const plans = useGuidedPlan.getState()
    plans.openDialog({ kind: 'scenes', chapterId: 'c2' })
    expect(await useGuidedPlan.getState().planFromDialog(4, 'one is a chase')).toBe(true)
    expect(planJobRequests[0]).toEqual({ kind: 'planScenes', folder: FOLDER, chapterId: 'c2', count: 4, note: 'one is a chase' })
    expect(useGuidedPlan.getState().dialog).toBeNull()
    expect(useGuided.getState().planJobs.pj1).toBeDefined()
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
    expect(storySize(setup)).toEqual({ chapters: 12, scenesPerChapter: 2, wordsPerScene: 2000 })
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
    expect(f.size).toEqual({ chapters: null, scenesPerChapter: null, wordsPerScene: null })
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
