/// <reference lib="dom" />
// Guided writing 0.59.0, desktop: the Act guide and Canon rules screens' rules (lib/guidedActsView.ts) and stores
// (stores/guidedActs.ts) with a fake window API. No component is rendered; the screens are thin over these.
// Design: docs/guided-writing-design.md, section 14.
import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  DEFAULT_GUIDED_SETUP,
  GUIDED_ACT_CONFLICT_MESSAGE,
  GUIDED_ACT_ORDER_WARNING,
  GUIDED_ACT_OVERFULL_MESSAGE,
  GUIDED_ACT_RENAME_SWAP_MESSAGE,
  GUIDED_ACT_UNMATCHED_MESSAGE,
  GUIDED_CANON_INVALID_MESSAGE,
  GUIDED_CANON_TOO_LARGE_MESSAGE,
  GUIDED_OTHER_CHAPTERS_LABEL,
  GUIDED_STALE_CHECK_MESSAGE,
  GUIDED_STALE_MESSAGE,
  guidedActSumMessage,
  guidedChecklist,
  type GuidedActGuide,
  type GuidedActProposal,
  type GuidedActsApplyRequest,
  type GuidedApplyResult,
  type GuidedDocRef,
  type GuidedPlanFile,
  type GuidedPlanJob,
  type GuidedPlanJobRequest,
  type GuidedSaveActGuideRequest,
  type GuidedSaveActGuideResult,
  type GuidedSetup,
  type GuidedStory
} from '../src/shared/guided'
import { actsCanonHash, emptyPlan, storySize } from '../src/shared/guidedPlan'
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

import { itemCaption } from '../src/renderer/src/lib/guidedForm'
import {
  ACT_TEXT,
  CANON_CHANGED_ELSEWHERE,
  CANON_HINT,
  CANON_PLACEHOLDER,
  GUIDE_CHANGED_ELSEWHERE,
  MODEL_SPLITS_TEXT,
  actChoices,
  actHeadings,
  actsApplyRequest,
  addAct,
  canonPatch,
  canonView,
  editAct,
  editorCheck,
  editorMatchesGuide,
  editorOfGuide,
  editorOfProposal,
  guideOfEditor,
  guideSaveProblem,
  guideView,
  itemIsActive,
  KEEP_LABEL,
  actPickLabel,
  rebaseGuideDraft,
  startedSceneIds,
  matchRequestGuide,
  moveAct,
  planActsInfo,
  planFixOf,
  redoNoteProblem,
  removeAct,
  setSplit,
  staleCheckMessage,
  suggestionView,
  unsavedActsCanonLabels,
  useSumText
} from '../src/renderer/src/lib/guidedActsView'
import { planJobLabel, retryRequestOf } from '../src/renderer/src/lib/guidedPlanView'
import { useNovel } from '../src/renderer/src/stores/novel'
import { useGuided } from '../src/renderer/src/stores/guided'
import { unsavedActsCanon, useGuidedActs } from '../src/renderer/src/stores/guidedActs'
import { useGuidedPlan } from '../src/renderer/src/stores/guidedPlan'

const FOLDER = 'C:/books/ferry'

// ---------------------------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------------------------

const scene = (id: string, extra: Partial<NovelScene> = {}): NovelScene => ({ id, title: id, file: `${id}.md`, beats: 'Something happens.', summary: '', summaryOf: '', status: 'idea', pov: null, present: [], sticky: [], targetWords: null, ...extra })
const chapter = (id: string, title: string, act: string, extra: Partial<NovelChapter> = {}): NovelChapter => ({ id, title, act, summary: `${title} synopsis.`, summaryOf: '', scenes: [scene(`${id}-s1`)], ...extra })
const blank = (id: string): NovelChapter => ({ id, title: 'Chapter 1', act: '', summary: '', summaryOf: '', scenes: [scene(`${id}-s1`, { title: 'Scene 1', beats: '' })] })

const A1 = 'a-aaaaaaaaaa'
const A2 = 'a-bbbbbbbbbb'
const A3 = 'a-cccccccccc'
const guide3 = (split: 'model' | 'author' = 'model'): GuidedActGuide => ({
  split,
  list: [
    { id: A1, name: 'Setup', summary: 'Mara is introduced.', chapters: split === 'author' ? 2 : null },
    { id: A2, name: 'Crossing', summary: 'The river.', chapters: split === 'author' ? 2 : null },
    { id: A3, name: 'Landfall', summary: 'The far bank.', chapters: split === 'author' ? 1 : null }
  ]
})

const STORY: GuidedStory = { format: 1, rev: 3, createdAt: '2026-12-11T10:00:00.000Z', setup: { ...DEFAULT_GUIDED_SETUP, planning: 'chapters', chapters: 5 } }
const DOCS: GuidedDocRef[] = [{ entryId: 'story-overview', template: 'overview' }]

function novelState(chapters: NovelChapter[]): NovelProjectState {
  return {
    folder: FOLDER,
    project: { title: 'Ferry', povTense: '' },
    bible: [],
    style: { text: '', hash: 'h' },
    outline: { format: 1, chapters },
    words: {},
    blocked: null
  } as unknown as NovelProjectState
}
const CHAPTERS = [chapter('c1', 'Dock', 'Setup'), chapter('c2', 'Ferry', 'setup'), chapter('c3', 'River', 'Crossing'), chapter('c4', 'Bank', 'Act 9')]

const proposal = (over: Partial<GuidedActProposal> = {}): GuidedActProposal => ({
  kind: 'acts',
  id: 'g-aaaaaaaaaaaa',
  jobId: 'j1',
  at: '2026-12-11T10:00:00.000Z',
  modelId: 'm',
  note: '',
  warnings: ['The act "Landfall" has no description yet.'],
  basis: { acts: null },
  acts: [
    { id: A1, name: 'Setup', summary: 'Mara is introduced.' },
    { id: A2, name: 'Crossing', summary: 'The river.' },
    { id: A3, name: 'Landfall', summary: 'The far bank.' }
  ],
  ...over
})

function planWith(over: Partial<GuidedPlanFile> = {}): GuidedPlanFile {
  return { ...emptyPlan(), ...over }
}

const flush = async (): Promise<void> => {
  for (let i = 0; i < 8; i++) await Promise.resolve()
  await new Promise((r) => setTimeout(r, 0))
}

// ---------------------------------------------------------------------------------------------
// Canon rules
// ---------------------------------------------------------------------------------------------

describe('Canon rules text', () => {
  it('shows the saved rules one per line, and the hint and placeholder words', () => {
    const v = canonView(null, { canonRules: ['Magic always costs blood.', 'No one can lie in the temple.'] })
    expect(v.text).toBe('Magic always costs blood.\nNo one can lie in the temple.')
    expect(v.dirty).toBe(false)
    expect(v.problem).toBeNull()
    expect(CANON_HINT).toBe('One rule per line. Guided planning and writing will be asked to follow every rule.')
    expect(CANON_PLACEHOLDER).toBe('Magic always costs blood.')
  })

  it('trims lines and drops empty ones; Save is offered only when the rules changed', () => {
    const saved = { canonRules: ['A.', 'B.'] }
    expect(canonView({ text: 'A.\nB.\n', base: ['A.', 'B.'] }, saved).dirty).toBe(false)
    expect(canonView({ text: '  A.  \n\n\nB.', base: ['A.', 'B.'] }, saved).dirty).toBe(false)
    const v = canonView({ text: 'A.\n\nC.  ', base: ['A.', 'B.'] }, saved)
    expect(v.dirty).toBe(true)
    expect(v.rules).toEqual(['A.', 'C.'])
  })

  it('names the limit under the field while the text is over it', () => {
    const tooMany = Array.from({ length: 51 }, (_, i) => `Rule ${i}`).join('\n')
    expect(canonView({ text: tooMany, base: [] }, {}).problem).toBe(GUIDED_CANON_INVALID_MESSAGE)
    expect(canonView({ text: 'x'.repeat(501), base: [] }, {}).problem).toBe(GUIDED_CANON_INVALID_MESSAGE)
    const total = Array.from({ length: 21 }, () => 'y'.repeat(500)).join('\n')
    expect(canonView({ text: total, base: [] }, {}).problem).toBe(GUIDED_CANON_INVALID_MESSAGE)
    expect(canonView({ text: 'x'.repeat(500), base: [] }, {}).problem).toBeNull()
  })

  it('sends the rules, or null when none are left', () => {
    expect(canonPatch(['A.'])).toEqual({ canonRules: ['A.'] })
    expect(canonPatch([])).toEqual({ canonRules: null })
  })

  it('notices a change on another screen only while typed text differs from the saved rules', () => {
    const typed = { text: 'Mine.', base: ['Old.'] }
    expect(canonView(typed, { canonRules: ['Old.'] }).changedElsewhere).toBe(false)
    expect(canonView(typed, { canonRules: ['Theirs.'] }).changedElsewhere).toBe(true)
    expect(canonView({ text: 'Theirs.', base: ['Old.'] }, { canonRules: ['Theirs.'] }).changedElsewhere).toBe(false)
    expect(CANON_CHANGED_ELSEWHERE).toContain('Use these')
  })

  it('reads a stored value that breaks the limits as no rules', () => {
    expect(canonView(null, { canonRules: [''] }).text).toBe('')
    expect(canonView(null, { canonRules: 'nope' as unknown as string[] }).rules).toEqual([])
  })
})

describe('the checklist items', () => {
  const setup = { ...DEFAULT_GUIDED_SETUP }
  const items = (rules: string[] | undefined, plan: GuidedPlanFile | null, acts = true) =>
    guidedChecklist(novelState([]), DOCS, { ...STORY, setup: { ...setup, ...(rules ? { canonRules: rules } : {}) } }, plan, acts).items

  it('lists Canon rules after World and rules and the Act guide before the Chapter guide, both optional', () => {
    const ids = items(undefined, planWith()).map((i) => i.id)
    expect(ids.indexOf('canonRules')).toBeGreaterThan(ids.indexOf('world'))
    expect(ids.indexOf('actGuide')).toBe(ids.indexOf('chapterGuide') - 1)
    expect(items(undefined, planWith()).find((i) => i.id === 'canonRules')).toMatchObject({ status: 'optional', template: null })
  })

  it('words the captions "{n} rules" and "{n} acts", singular for one', () => {
    const rules = (n: number) => itemCaption({ id: 'canonRules', label: 'Canon rules', template: null, status: 'done', count: n, entryIds: [] })
    const acts = (n: number) => itemCaption({ id: 'actGuide', label: 'Act guide', template: null, status: 'done', count: n, entryIds: [] })
    expect([rules(0), rules(1), rules(3)]).toEqual(['None yet', '1 rule', '3 rules'])
    expect([acts(0), acts(1), acts(3)]).toEqual(['None yet', '1 act', '3 acts'])
    const done = items(['A.', 'B.'], planWith({ actGuide: guide3() }))
    expect(done.find((i) => i.id === 'canonRules')).toMatchObject({ status: 'done', count: 2 })
    expect(done.find((i) => i.id === 'actGuide')).toMatchObject({ status: 'done', count: 3 })
  })

  it('opens their own panes and is not "current" just because no list or wizard is open', () => {
    const canon = { id: 'canonRules', template: null }
    const acts = { id: 'actGuide', template: null }
    // The bug: both were current whenever no list or wizard was open (null === null).
    expect(itemIsActive(canon, null, null)).toBe(false)
    expect(itemIsActive(acts, null, null)).toBe(false)
    expect(itemIsActive(canon, 'canon', null)).toBe(true)
    expect(itemIsActive(acts, 'canon', null)).toBe(false)
    expect(itemIsActive(acts, 'acts', null)).toBe(true)
    expect(itemIsActive({ id: 'chapterGuide', template: null }, 'acts', null)).toBe(false)
    expect(itemIsActive({ id: 'world', template: 'world' }, 'list', 'world')).toBe(true)
    expect(itemIsActive({ id: 'world', template: 'world' }, 'list', 'place')).toBe(false)
  })

  it('leaves both out for a computer that cannot do them', () => {
    const ids = items(undefined, planWith(), false).map((i) => i.id)
    expect(ids).not.toContain('canonRules')
    expect(ids).not.toContain('actGuide')
  })
})

// ---------------------------------------------------------------------------------------------
// The act editor
// ---------------------------------------------------------------------------------------------

describe('the act editor', () => {
  it('starts a suggestion from the proposal, with the split of the accepted guide or the model deciding', () => {
    const e = editorOfProposal(proposal(), null)
    expect(e.split).toBe('model')
    expect(e.rows.map((r) => [r.id, r.name, r.chapters])).toEqual([[A1, 'Setup', ''], [A2, 'Crossing', ''], [A3, 'Landfall', '']])
    expect(editorOfProposal(proposal(), guide3('author')).split).toBe('author')
  })

  it('an act that exists keeps the same row key every time the editor is read (typing must not remount or miss the row)', () => {
    expect(editorOfGuide(guide3()).rows.map((r) => r.key)).toEqual(editorOfGuide(guide3()).rows.map((r) => r.key))
    expect(editorOfProposal(proposal(), null).rows.map((r) => r.key)).toEqual(editorOfProposal(proposal(), null).rows.map((r) => r.key))
    const added = addAct(editorOfGuide(guide3())).rows[3].key
    expect(addAct(editorOfGuide(guide3())).rows[3].key).not.toBe(added)
  })

  it('adds an act with id "", removes, moves, and edits one without touching the others', () => {
    let e = editorOfProposal(proposal(), null)
    e = addAct(e)
    expect(e.rows).toHaveLength(4)
    expect(e.rows[3]).toMatchObject({ id: '', name: '', summary: '' })
    e = editAct(e, e.rows[3].key, { name: 'Epilogue', summary: 'After.' })
    e = moveAct(e, e.rows[3].key, -1)
    expect(e.rows.map((r) => r.name)).toEqual(['Setup', 'Crossing', 'Epilogue', 'Landfall'])
    e = moveAct(e, e.rows[0].key, -1) // the first cannot go up
    expect(e.rows[0].name).toBe('Setup')
    e = removeAct(e, e.rows[1].key)
    expect(e.rows.map((r) => r.name)).toEqual(['Setup', 'Epilogue', 'Landfall'])
  })

  it('does not add a 21st act', () => {
    let e = editorOfProposal(proposal(), null)
    for (let i = 0; i < 30; i++) e = addAct(e)
    expect(e.rows).toHaveLength(20)
  })

  it('builds the guide to send: trimmed, ids kept, "" for added acts, counts only in author mode', () => {
    let e = editorOfProposal(proposal(), null)
    e = addAct(e)
    e = editAct(e, e.rows[0].key, { name: '  Setup  ', chapters: '4' })
    e = editAct(e, e.rows[3].key, { name: 'Epilogue', summary: 'After.' })
    expect(guideOfEditor(e)).toEqual({
      split: 'model',
      list: [
        { id: A1, name: 'Setup', summary: 'Mara is introduced.', chapters: null },
        { id: A2, name: 'Crossing', summary: 'The river.', chapters: null },
        { id: A3, name: 'Landfall', summary: 'The far bank.', chapters: null },
        { id: '', name: 'Epilogue', summary: 'After.', chapters: null }
      ]
    })
    const author = setSplit(e, 'author', 5)
    expect(guideOfEditor(author).list.map((a) => a.chapters)).toEqual(expect.arrayContaining([expect.any(Number)]))
    expect(actsApplyRequest(FOLDER, 'g-aaaaaaaaaaaa', author)).toMatchObject({ folder: FOLDER, proposalId: 'g-aaaaaaaaaaaa', kind: 'acts', guide: { split: 'author' } })
    const req: GuidedActsApplyRequest = actsApplyRequest(FOLDER, 'g-aaaaaaaaaaaa', e)
    expect(req.guide.list[3].id).toBe('')
  })

  it('switching to "Set the counts myself" starts from an even spread of the story chapters, once', () => {
    const e = editorOfProposal(proposal(), null)
    const author = setSplit(e, 'author', 8)
    expect(author.rows.map((r) => r.chapters)).toEqual(['3', '3', '2'])
    expect(setSplit(author, 'model', 8).rows.map((r) => r.chapters)).toEqual(['3', '3', '2']) // the numbers stay if the author switches back and forth
    const typed = editAct(setSplit(e, 'author', 8), e.rows[0].key, { chapters: '9' })
    expect(setSplit(setSplit(typed, 'model', 8), 'author', 8).rows[0].chapters).toBe('9')
    // More acts than chapters: at least 1 each, and the sum message says it does not add up.
    expect(setSplit(e, 'author', 2).rows.map((r) => r.chapters)).toEqual(['1', '1', '1'])
  })

  it('shows actGuideProblem\'s sentences and keeps Accept off while one shows', () => {
    const e = editorOfProposal(proposal(), null)
    expect(editorCheck(e, 5).problem).toBeNull()
    expect(editorCheck(editAct(e, e.rows[0].key, { name: '   ' }), 5).problem).toBe('Every act needs a name of 1 to 120 characters on one line.')
    expect(editorCheck(editAct(e, e.rows[1].key, { name: 'setup' }), 5).problem).toBe('Two acts have the same name: setup.')
    expect(editorCheck(editAct(e, e.rows[0].key, { summary: '' }), 5).problem).toBe('Say what happens in every act, in 1 to 4,000 characters.')
    expect(editorCheck(editAct(e, e.rows[0].key, { name: 'a\nb' }), 5).problem).toBe('Every act needs a name of 1 to 120 characters on one line.')
    const noActs = { split: 'model' as const, rows: [] }
    expect(editorCheck(noActs, 5).problem).toBe('An act guide has 1 to 20 acts.')
  })

  it('in author mode checks each count and shows the running sum and the sum sentence when it does not add up', () => {
    const e = setSplit(editorOfProposal(proposal(), null), 'author', 5)
    expect(editorCheck(e, 5)).toMatchObject({ problem: null, sum: 5, sumMessage: null })
    const off = editAct(e, e.rows[0].key, { chapters: '4' })
    expect(editorCheck(off, 5)).toMatchObject({ problem: null, sum: 7, sumMessage: guidedActSumMessage(5) })
    expect(guidedActSumMessage(5)).toBe("Act counts must add up to the story's chapter count of 5.")
    const bad = editAct(e, e.rows[0].key, { chapters: 'x' })
    expect(editorCheck(bad, 5).problem).toBe("Each act's chapters must be a whole number from 1 to 100.")
    expect(editorCheck(editAct(e, e.rows[0].key, { chapters: '101' }), 5).problem).toBe("Each act's chapters must be a whole number from 1 to 100.")
    expect(editorCheck(editAct(e, e.rows[0].key, { chapters: '0' }), 5).problem).not.toBeNull()
    // The model mode has no counts and no sum.
    expect(editorCheck(editorOfProposal(proposal(), null), 5)).toMatchObject({ sum: null, sumMessage: null })
  })

  it('refuses a rename to the old name of another renamed act before it is sent', () => {
    const basis = guide3()
    let e = editorOfGuide(basis)
    e = editAct(e, e.rows[0].key, { name: 'Crossing' })
    e = editAct(e, e.rows[1].key, { name: 'Setup again' })
    expect(guideSaveProblem(basis, e)).toBe(GUIDED_ACT_RENAME_SWAP_MESSAGE)
    let ok = editorOfGuide(basis)
    ok = editAct(ok, ok.rows[0].key, { name: 'Beginning' })
    expect(guideSaveProblem(basis, ok)).toBeNull()
  })

  it('compares an editor with a guide and says what the pane shows', () => {
    const g = guide3('author')
    const e = editorOfGuide(g)
    expect(editorMatchesGuide(e, g)).toBe(true)
    expect(editorMatchesGuide(editAct(e, e.rows[0].key, { chapters: '3' }), g)).toBe(false)
    expect(editorMatchesGuide(editAct(e, e.rows[0].key, { name: ' Setup ' }), g)).toBe(true)
    expect(editorMatchesGuide(addAct(e), g)).toBe(false)
    const plan = planWith({ actGuide: g })
    expect(guideView(planWith(), null)).toBeNull()
    expect(guideView(plan, null)).toMatchObject({ dirty: false, changedElsewhere: false })
    const changed = { basis: g, editor: editAct(e, e.rows[0].key, { name: 'Prologue' }) }
    expect(guideView(plan, changed)).toMatchObject({ dirty: true, changedElsewhere: false })
    const other = planWith({ actGuide: { ...g, list: g.list.map((a, i) => (i === 1 ? { ...a, name: 'River' } : a)) } })
    expect(guideView(other, changed)).toMatchObject({ dirty: true, changedElsewhere: true })
    expect(GUIDE_CHANGED_ELSEWHERE).toContain('another screen')
  })

  it('No act clears a label that names no act; keeping it or an unchanged pick saves nothing', () => {
    const g = guide3()
    const stray = actChoices(g, 'Mystery')
    expect(actPickLabel(KEEP_LABEL, stray)).toBeNull()
    expect(actPickLabel('', stray)).toBe('')
    expect(actPickLabel('Crossing', stray)).toBe('Crossing')
    const matched = actChoices(g, 'setup')
    expect(actPickLabel('Setup', matched)).toBeNull()
    expect(actPickLabel('', matched)).toBe('')
    const none = actChoices(g, '')
    expect(actPickLabel('', none)).toBeNull()
    expect(actPickLabel('Landfall', none)).toBe('Landfall')
  })

  it('counts a scene with guided work as started, so a blank-looking chapter counts as the engine counts it', () => {
    const list = { scenes: { a: { started: true }, b: { started: false, damaged: null }, c: { started: false, damaged: 'index.json is unreadable' } } }
    expect([...startedSceneIds(list)].sort()).toEqual(['a', 'c'])
    expect(startedSceneIds(null).size).toBe(0)
    const placeholder = blank('c0')
    const o = novelState([chapter('c1', 'Dock', 'Setup'), { ...placeholder, act: '' }]).outline
    expect(actHeadings(guide3('author'), o, {}).headings[0].count).toBe('1 of 2 chapters')
    // The placeholder's scene has guided work: it is a chapter now, under Other chapters but counted nowhere as blank.
    const started = new Set(['c0-s1'])
    expect(actHeadings(guide3('author'), o, {}, started).headings.at(-1)?.group.chapterIds).toEqual(['c0'])
    expect(planActsInfo(planWith({ actGuide: guide3('author') }), { ...DEFAULT_GUIDED_SETUP, chapters: 5 }, o, {}, started)).toMatchObject({ check: { ok: false, problem: 'unmatched' } })
    expect(planActsInfo(planWith({ actGuide: guide3('author') }), { ...DEFAULT_GUIDED_SETUP, chapters: 5 }, o, {})).toMatchObject({ check: { ok: true } })
  })

  it('a draft with nothing changed follows the stored guide and never sends its old basis', () => {
    const g = guide3('author')
    const plan = planWith({ actGuide: g })
    const typedBack = { basis: g, editor: editorOfGuide(g) }
    const moved = planWith({ actGuide: { ...g, list: g.list.map((a, i) => (i === 0 ? { ...a, chapters: 3 } : a)) } })
    const v = guideView(moved, typedBack)!
    expect(v.dirty).toBe(false)
    expect(v.changedElsewhere).toBe(false)
    expect(v.basis).toEqual(moved.actGuide)
    expect(v.editor.rows[0].chapters).toBe('3')
    expect(guideView(plan, typedBack)!.basis).toEqual(g)
  })

  describe('Use my edits on the latest guide (per-field merge)', () => {
    const A4 = 'a-dddddddddd'
    const g = guide3('author')
    const act = (id: string, name: string, chapters: number | null, summary = ''): GuidedActGuide['list'][number] => ({ id, name, summary, chapters })
    const typedOf = (fn: (e: ReturnType<typeof editorOfGuide>) => ReturnType<typeof editorOfGuide>): { basis: GuidedActGuide; editor: ReturnType<typeof editorOfGuide> } => ({ basis: g, editor: fn(editorOfGuide(g)) })
    const rowsOf = (r: ReturnType<typeof rebaseGuideDraft>): string[][] => r.editor.rows.map((x) => [x.id, x.name, x.chapters])

    it('a field the author did not touch follows the latest guide (the Match-counts case); a typed field is kept', () => {
      const latest = { ...g, list: [act(A1, 'Setup', 1, g.list[0].summary), act(A2, 'Crossing', 3, g.list[1].summary), act(A3, 'Landfall', 1, g.list[2].summary)] }
      const typed = typedOf((e) => editAct(e, A1, { name: 'Beginning' }))
      const r = rebaseGuideDraft(typed, latest)
      expect(r.basis).toEqual(latest)
      expect(rowsOf(r)).toEqual([[A1, 'Beginning', '1'], [A2, 'Crossing', '3'], [A3, 'Landfall', '1']])
      const kept = rebaseGuideDraft(typedOf((e) => editAct(e, A2, { chapters: '4' })), latest)
      expect(rowsOf(kept)[1]).toEqual([A2, 'Crossing', '4'])
    })

    it('an act removed elsewhere is dropped when untouched, and kept as a new act when the author edited it', () => {
      const latest = { ...g, list: g.list.filter((a) => a.id !== A2) }
      expect(rowsOf(rebaseGuideDraft(typedOf((e) => editAct(e, A1, { name: 'Beginning' })), latest)).map((x) => x[0])).toEqual([A1, A3])
      const r = rebaseGuideDraft(typedOf((e) => editAct(e, A2, { summary: 'Rapids.' })), latest)
      expect(r.editor.rows.map((x) => [x.id, x.name])).toEqual([[A1, 'Setup'], ['', 'Crossing'], [A3, 'Landfall']])
      expect(new Set(r.editor.rows.map((x) => x.key)).size).toBe(3)
      expect(guideView(planWith({ actGuide: latest }), r)).toMatchObject({ dirty: true, changedElsewhere: false })
    })

    it('an act added elsewhere is inserted after the nearest earlier act of the latest guide, or at the start', () => {
      const mid = { ...g, list: [g.list[0], act(A4, 'Storm', 1), g.list[1], g.list[2]] }
      expect(rowsOf(rebaseGuideDraft(typedOf((e) => editAct(e, A1, { name: 'Beginning' })), mid)).map((x) => x[0])).toEqual([A1, A4, A2, A3])
      const first = { ...g, list: [act(A4, 'Prologue', 1), ...g.list] }
      expect(rowsOf(rebaseGuideDraft(typedOf((e) => e), first)).map((x) => x[0])).toEqual([A4, A1, A2, A3])
      // The nearest earlier act of the latest guide that is in the result: A2 was deleted by the author, so A4 follows A1.
      const afterDeleted = { ...g, list: [g.list[0], g.list[1], act(A4, 'Storm', 1), g.list[2]] }
      const r = rebaseGuideDraft(typedOf((e) => removeAct(e, A2)), afterDeleted)
      expect(rowsOf(r).map((x) => x[0])).toEqual([A1, A4, A3])
    })

    it('an act the author deleted stays deleted, even when the latest guide still has it', () => {
      const latest = { ...g, list: g.list.map((a) => (a.id === A2 ? { ...a, chapters: 3 } : a)) }
      const r = rebaseGuideDraft(typedOf((e) => removeAct(e, A2)), latest)
      expect(rowsOf(r).map((x) => x[0])).toEqual([A1, A3])
    })

    it('a typed new act is kept; the split follows the latest unless the author changed it', () => {
      const withNew = typedOf((e) => addAct(e))
      const latestModel = { split: 'model' as const, list: g.list.map((a) => ({ ...a, chapters: null })) }
      const r = rebaseGuideDraft(withNew, latestModel)
      expect(r.editor.split).toBe('model')
      expect(r.editor.rows.at(-1)?.id).toBe('')
      expect(r.editor.rows.slice(0, 3).map((x) => x.chapters)).toEqual(['', '', ''])
      const typedSplit = rebaseGuideDraft({ basis: guide3('model'), editor: setSplit(editorOfGuide(guide3('model')), 'author', 5) }, { ...guide3('model'), list: guide3('model').list.slice(0, 2) })
      expect(typedSplit.editor.split).toBe('author')
    })

    it('a merge that equals the latest guide is not dirty', () => {
      const latest = { ...g, list: g.list.map((a) => (a.id === A1 ? { ...a, chapters: 2, name: 'Setup' } : a)) }
      const r = rebaseGuideDraft(typedOf((e) => e), latest)
      expect(guideView(planWith({ actGuide: latest }), r)).toMatchObject({ dirty: false })
    })
  })
  it('a suggestion is shown as the proposal, or as the typed draft of that proposal only', () => {
    const p = proposal()
    const plan = planWith({ actProposal: p })
    expect(suggestionView(plan, null, null)).toBeNull()
    const v = suggestionView(plan, null, p)!
    expect(v.edited).toBe(false)
    const draft = { proposalId: p.id, editor: editAct(v.editor, v.editor.rows[0].key, { name: 'Prologue' }) }
    expect(suggestionView(plan, draft, p)).toMatchObject({ edited: true })
    expect(suggestionView(plan, { ...draft, proposalId: 'g-zzzzzzzzzzzz' }, p)!.editor.rows[0].name).toBe('Setup')
    // A draft that equals the proposal is not an edit.
    expect(suggestionView(plan, { proposalId: p.id, editor: v.editor }, p)!.edited).toBe(false)
  })

  it('Redo needs a note, and the leave guard names unsaved canon, guide and suggestion edits', () => {
    expect(redoNoteProblem('   ', 2000)).toBe('Say what should change about the acts.')
    expect(redoNoteProblem('Make it darker.', 2000)).toBeNull()
    expect(redoNoteProblem('x'.repeat(2001), 2000)).toContain('longer than 2,000')
    expect(unsavedActsCanonLabels({ canon: null, guide: null, suggestion: null })).toEqual([])
    expect(
      unsavedActsCanonLabels({
        canon: canonView({ text: 'X.', base: [] }, {}),
        guide: { guide: guide3(), editor: editorOfGuide(guide3()), basis: guide3(), dirty: true, changedElsewhere: false },
        suggestion: { proposal: proposal(), editor: editorOfProposal(proposal(), null), edited: true }
      })
    ).toEqual(['Canon rules', 'Act guide', 'Suggested acts'])
  })

  it('words the suggest strings as the engine report gives them', () => {
    expect(ACT_TEXT.emptyGuide).toBe("Optional. Plan the story's major acts before planning chapters.")
    expect([ACT_TEXT.suggest, ACT_TEXT.suggested, ACT_TEXT.none, ACT_TEXT.accept, ACT_TEXT.redo, ACT_TEXT.redoQuestion, ACT_TEXT.discard]).toEqual([
      'Suggest acts',
      'Suggested acts',
      'No act suggestion yet.',
      'Accept',
      'Redo with a note',
      'What should change?',
      'Discard'
    ])
    expect([ACT_TEXT.actName, ACT_TEXT.whatHappens, ACT_TEXT.perAct, ACT_TEXT.chapters, ACT_TEXT.model, ACT_TEXT.author]).toEqual([
      'Act name',
      'What happens',
      'Chapters per act',
      'Chapters',
      'Let the model decide',
      'Set the counts myself'
    ])
    expect(ACT_TEXT.modelHint).toBe("The model divides the story's chapters among the acts.")
    expect(ACT_TEXT.authorHint).toBe("Counts include chapters you already have and must add up to the story's chapter count.")
    expect(ACT_TEXT.remove).toBe('Remove the act guide')
  })
})

// ---------------------------------------------------------------------------------------------
// Chapter guide, Plan chapters, Story check, job title
// ---------------------------------------------------------------------------------------------

describe('the chapter guide with an act guide', () => {
  const outline = novelState(CHAPTERS).outline
  const words = {}

  it('groups chapters under act headings by label, case-folded, with the rest under "Other chapters"', () => {
    const { headings, outOfOrder } = actHeadings(guide3(), outline, words)
    expect(outOfOrder).toBe(false)
    expect(headings.map((h) => [h.title, h.group.chapterIds])).toEqual([
      ['Setup', ['c1', 'c2']],
      ['Crossing', ['c3']],
      ['Landfall', []],
      [GUIDED_OTHER_CHAPTERS_LABEL, ['c4']]
    ])
    expect(headings[0].summary).toBe('Mara is introduced.')
    expect(headings[3].summary).toBeNull()
    expect(GUIDED_OTHER_CHAPTERS_LABEL).toBe('Other chapters')
  })

  it('shows "{have} of {count} chapters" in author mode only', () => {
    expect(actHeadings(guide3(), outline, words).headings.map((h) => h.count)).toEqual([null, null, null, null])
    expect(actHeadings(guide3('author'), outline, words).headings.map((h) => h.count)).toEqual(['2 of 2 chapters', '1 of 2 chapters', '0 of 1 chapters', null])
  })

  it('warns when chapters are out of the guide\'s order, and a placeholder chapter does not count', () => {
    const swapped = novelState([chapter('c1', 'Dock', 'Crossing'), chapter('c2', 'Ferry', 'Setup')]).outline
    const r = actHeadings(guide3(), swapped, words)
    expect(r.outOfOrder).toBe(true)
    expect(GUIDED_ACT_ORDER_WARNING).toBe('Acts are out of order in the chapter guide.')
    const withBlank = novelState([chapter('c1', 'Dock', 'Setup'), blank('c0')]).outline
    expect(actHeadings(guide3('author'), withBlank, words).headings[0].count).toBe('1 of 2 chapters')
  })

  it('offers the guide\'s acts or none in the chapter menu, with the act the label names now', () => {
    const g = guide3()
    expect(actChoices(g, 'setup')).toEqual({ names: ['Setup', 'Crossing', 'Landfall'], current: 'Setup', unmatched: null })
    expect(actChoices(g, 'Act 9')).toMatchObject({ current: '', unmatched: 'Act 9' })
    expect(actChoices(g, '')).toMatchObject({ current: '', unmatched: null })
    expect(ACT_TEXT.actMenu).toBe('Act…')
  })
})

describe('the Plan chapters dialog with an act guide', () => {
  const setup = (chapters: number): GuidedSetup => ({ ...DEFAULT_GUIDED_SETUP, chapters })
  const outline = novelState(CHAPTERS.slice(0, 3)).outline

  it('changes nothing without a guide', () => {
    expect(planActsInfo(planWith(), setup(5), outline, {})).toEqual({ mode: 'none' })
    expect(planActsInfo(planWith({ actGuide: 'broken' }), setup(5), outline, {})).toEqual({ mode: 'none' })
  })

  it('model mode keeps the count field and says the model splits the new chapters', () => {
    const info = planActsInfo(planWith({ actGuide: guide3('model') }), setup(5), outline, {})
    expect(info.mode).toBe('model')
    expect(MODEL_SPLITS_TEXT).toBe('The model splits the new chapters over the acts.')
  })

  it('author mode gives each act\'s remaining count and the total', () => {
    // Counts 2 + 2 + 1 = 5; the story has Dock+Ferry in Setup, River in Crossing.
    const info = planActsInfo(planWith({ actGuide: guide3('author') }), setup(5), outline, {})
    expect(info.mode).toBe('author')
    if (info.mode !== 'author') return
    expect(info.check).toEqual({ ok: true, remaining: [0, 1, 1], total: 2 })
    expect(info.have).toEqual([2, 1, 0])
    expect(info.storyChapters).toBe(5)
  })

  it('author mode refuses with the engine\'s sentence and offers the fix: Use {sum} chapters', () => {
    const info = planActsInfo(planWith({ actGuide: guide3('author') }), setup(8), outline, {})
    if (info.mode !== 'author' || info.check.ok) throw new Error('expected a refusal')
    expect(info.check.problem).toBe('sum')
    expect(info.check.message).toBe(guidedActSumMessage(8))
    expect(planFixOf(info.check)).toEqual({ kind: 'useSum', sum: 5, label: 'Use 5 chapters' })
    expect(useSumText(12)).toBe('Use 12 chapters')
  })

  it('offers no sum fix when the sum is not a valid story size', () => {
    const big = { split: 'author' as const, list: Array.from({ length: 3 }, (_, i) => ({ id: `a-${'abc'[i].repeat(10)}`, name: `Act ${i}`, summary: 's', chapters: 60 })) }
    const info = planActsInfo(planWith({ actGuide: big }), setup(5), novelState([]).outline, {})
    if (info.mode !== 'author' || info.check.ok) throw new Error('expected a refusal')
    expect(info.check.sum).toBe(180)
    expect(planFixOf(info.check)).toBeNull()
  })

  it('offers "Match the counts to the chapters" for an over-full act, and the match raises only that act', () => {
    const tight = { ...guide3('author'), list: guide3('author').list.map((a, i) => (i === 0 ? { ...a, chapters: 1 } : a)) }
    const info = planActsInfo(planWith({ actGuide: tight }), setup(5), outline, {})
    if (info.mode !== 'author' || info.check.ok) throw new Error('expected a refusal')
    expect(info.check.problem).toBe('overfull')
    expect(info.check.message).toBe(GUIDED_ACT_OVERFULL_MESSAGE)
    expect(planFixOf(info.check)).toEqual({ kind: 'match', label: 'Match the counts to the chapters' })
    const matched = matchRequestGuide(tight, outline, {})
    expect(matched.list.map((a) => a.chapters)).toEqual([2, 2, 1])
    expect(matched.list.map((a) => a.id)).toEqual([A1, A2, A3])
  })

  it('an unmatched chapter or a full guide has no button, only the sentence', () => {
    const withOther = novelState(CHAPTERS).outline
    const unmatched = planActsInfo(planWith({ actGuide: guide3('author') }), setup(5), withOther, {})
    if (unmatched.mode !== 'author' || unmatched.check.ok) throw new Error('expected a refusal')
    expect(unmatched.check.message).toBe(GUIDED_ACT_UNMATCHED_MESSAGE)
    expect(planFixOf(unmatched.check)).toBeNull()
    expect(planFixOf({ ok: true, remaining: [1], total: 1 })).toBeNull()
  })
})

describe('Story check, job title and retry', () => {
  const rules = ['Magic always costs blood.']
  it('says the check is stale when the guide or rules changed since it was made', () => {
    const guide = guide3()
    const made = { basis: actsCanonHash(guide, rules) }
    const plan = planWith({ actGuide: guide })
    expect(staleCheckMessage(made, plan, { canonRules: rules })).toBeNull()
    expect(staleCheckMessage(made, plan, { canonRules: ['Other.'] })).toBe(GUIDED_STALE_CHECK_MESSAGE)
    expect(staleCheckMessage(made, planWith(), { canonRules: rules })).toBe(GUIDED_STALE_CHECK_MESSAGE)
    // A check made before 0.59.0 has no basis: stale once there is a guide or a rule.
    expect(staleCheckMessage({}, planWith(), {})).toBeNull()
    expect(staleCheckMessage({}, plan, {})).toBe(GUIDED_STALE_CHECK_MESSAGE)
    expect(staleCheckMessage(null, plan, {})).toBeNull()
    expect(GUIDED_STALE_CHECK_MESSAGE).toBe('The act guide or canon rules changed since this check. Run it again.')
  })

  it('titles the Suggest acts job "Suggesting acts…"', () => {
    const j: GuidedPlanJob = { id: 'pj', folder: FOLDER, kind: 'planActs', chapterId: null, status: 'writing', text: '', progress: null, proposalIds: [], failed: [], error: null, warnings: [], startedAt: 1, endedAt: null }
    expect(planJobLabel(j, null)).toBe('Suggesting acts…')
    expect(planJobLabel({ ...j, status: 'queued' }, null)).toBe('Suggesting acts… Waiting for the model.')
  })

  it('cannot rebuild a Suggest acts retry (the job does not carry its note)', () => {
    const j: GuidedPlanJob = { id: 'pj', folder: FOLDER, kind: 'planActs', chapterId: null, status: 'error', text: '', progress: null, proposalIds: [], failed: [], error: 'x', warnings: [], startedAt: 1, endedAt: null }
    expect(retryRequestOf(j, undefined)).toBeNull()
    const known: GuidedPlanJobRequest = { kind: 'planActs', folder: FOLDER, note: 'Darker.' }
    expect(retryRequestOf(j, known)).toBe(known)
  })

  it('shows the too-large sentence whole (it arrives as a job error)', () => {
    expect(GUIDED_CANON_TOO_LARGE_MESSAGE).toBe('The canon rules and this request do not fit. Shorten the rules or load a model with a longer context.')
  })
})

// ---------------------------------------------------------------------------------------------
// The stores
// ---------------------------------------------------------------------------------------------

let story: GuidedStory
let plan: GuidedPlanFile | null
let setupRequests: { rev: number; patch: Record<string, unknown> }[]
let setupRefusal: string | null
let applyAnswers: (GuidedApplyResult | Error)[]
let applied: unknown[]
let saveAnswers: (GuidedSaveActGuideResult | Error)[]
let saveRequests: GuidedSaveActGuideRequest[]
let planJobRequests: GuidedPlanJobRequest[]
let dropped: string[]

function job(kind: GuidedPlanJob['kind']): GuidedPlanJob {
  return { id: 'pj1', folder: FOLDER, kind, chapterId: null, status: 'queued', text: '', progress: null, proposalIds: [], failed: [], error: null, warnings: [], startedAt: 1, endedAt: null }
}

function route(channel: string, args: unknown[]): unknown {
  switch (channel) {
    case 'guided:get':
      return { story, damaged: null, docs: DOCS, plan, planDamaged: null, actsCanon: true }
    case 'guided:jobs':
    case 'guided:planJobs':
      return []
    case 'guided:setSetup': {
      const rev = args[1] as number
      const patch = args[2] as Record<string, unknown>
      setupRequests.push({ rev, patch })
      if (setupRefusal) throw new Error(setupRefusal)
      if (rev !== story.rev) throw new Error(GUIDED_STALE_MESSAGE)
      const next = { ...story.setup, ...patch } as Record<string, unknown>
      for (const k of Object.keys(next)) if (next[k] === null && k === 'canonRules') delete next[k]
      story = { ...story, rev: story.rev + 1, setup: next as unknown as GuidedSetup }
      return story
    }
    case 'guided:applyProposal': {
      applied.push(args[0])
      const next = applyAnswers.shift()
      if (!next) return { ok: true, warnings: [] }
      if (next instanceof Error) throw next
      return next
    }
    case 'guided:saveActGuide': {
      saveRequests.push(args[0] as GuidedSaveActGuideRequest)
      const next = saveAnswers.shift()
      if (next instanceof Error) throw next
      return next ?? { ok: true, plan: planWith({ rev: (plan?.rev ?? 0) + 1 }), relabeled: 0 }
    }
    case 'guided:dropProposal':
      dropped.push(args[1] as string)
      return undefined
    case 'guided:planJob': {
      const req = args[0] as GuidedPlanJobRequest
      planJobRequests.push(req)
      return job(req.kind)
    }
    default:
      return undefined
  }
}

beforeAll(() => {
  ;(globalThis as unknown as { window: unknown }).window = { rulz: { invoke: invokeMock, on: () => () => undefined }, addEventListener: () => undefined }
})

beforeEach(async () => {
  vi.clearAllMocks()
  busy.reason = null
  story = { ...STORY, setup: { ...STORY.setup } }
  plan = planWith({ actProposal: proposal(), rev: 1 })
  setupRequests = []
  setupRefusal = null
  applyAnswers = []
  applied = []
  saveAnswers = []
  saveRequests = []
  planJobRequests = []
  dropped = []
  invokeMock.mockImplementation(async (channel: string, ...args: unknown[]) => route(channel, args))
  useNovel.setState({ folder: FOLDER, state: novelState(CHAPTERS.slice(0, 3)) })
  await useGuided.getState().init()
  useGuided.getState().enter(FOLDER)
  useGuidedPlan.getState().reset()
  useGuidedActs.getState().reset()
  await flush()
})

describe('Canon rules through the store', () => {
  it('Save sends the typed rules with the story rev, then shows them as saved', async () => {
    const acts = useGuidedActs.getState()
    acts.typeCanon('Magic always costs blood.\n\n  No lying in the temple.  ')
    expect(unsavedActsCanon()).toEqual(['Canon rules'])
    expect(await useGuidedActs.getState().saveCanon()).toBe(true)
    expect(setupRequests).toEqual([{ rev: 3, patch: { canonRules: ['Magic always costs blood.', 'No lying in the temple.'] } }])
    expect(useGuided.getState().story?.setup.canonRules).toEqual(['Magic always costs blood.', 'No lying in the temple.'])
    expect(useGuided.getState().story?.rev).toBe(4)
    expect(useGuidedActs.getState().canon).toBeNull()
    expect(unsavedActsCanon()).toEqual([])
  })

  it('emptying the text removes the rules (null), and nothing is sent when nothing changed', async () => {
    story = { ...story, setup: { ...story.setup, canonRules: ['A.'] } }
    await useGuided.getState().refresh()
    expect(await useGuidedActs.getState().saveCanon()).toBe(false)
    useGuidedActs.getState().typeCanon('A.\n')
    expect(await useGuidedActs.getState().saveCanon()).toBe(false)
    expect(setupRequests).toHaveLength(0)
    useGuidedActs.getState().typeCanon('   \n  ')
    expect(await useGuidedActs.getState().saveCanon()).toBe(true)
    expect(setupRequests[0].patch).toEqual({ canonRules: null })
    expect(useGuided.getState().story?.setup.canonRules).toBeUndefined()
  })

  it('does not send text that is over the limits', async () => {
    useGuidedActs.getState().typeCanon('x'.repeat(501))
    expect(await useGuidedActs.getState().saveCanon()).toBe(false)
    expect(setupRequests).toHaveLength(0)
  })

  it('a stale save keeps the typed text, shows the sentence and reads the story again so Save works next', async () => {
    useGuidedActs.getState().typeCanon('Mine.')
    story = { ...story, rev: 9 } // another screen saved first
    expect(await useGuidedActs.getState().saveCanon()).toBe(false)
    expect(useGuidedActs.getState().canonMessage).toBe(GUIDED_STALE_MESSAGE)
    expect(useGuidedActs.getState().canon?.text).toBe('Mine.')
    await flush()
    expect(useGuided.getState().story?.rev).toBe(9)
    expect(await useGuidedActs.getState().saveCanon()).toBe(true)
    expect(setupRequests[1].rev).toBe(9)
  })

  it('a refusal keeps the typed text; typing again clears the sentence', async () => {
    useGuidedActs.getState().typeCanon('Mine.')
    setupRefusal = GUIDED_CANON_INVALID_MESSAGE
    expect(await useGuidedActs.getState().saveCanon()).toBe(false)
    expect(useGuidedActs.getState().canonMessage).toBe(GUIDED_CANON_INVALID_MESSAGE)
    expect(useGuidedActs.getState().canon?.text).toBe('Mine.')
    useGuidedActs.getState().typeCanon('Mine, shorter.')
    expect(useGuidedActs.getState().canonMessage).toBeNull()
  })

  it('rules changed on another screen are offered while the typed text stays; Use these takes theirs', async () => {
    useGuidedActs.getState().typeCanon('Mine.')
    story = { ...story, rev: 4, setup: { ...story.setup, canonRules: ['Theirs.'] } }
    listeners['guided:changed']({ folder: FOLDER, story } as never)
    await flush()
    const view = canonView(useGuidedActs.getState().canon, useGuided.getState().story?.setup)
    expect(view.text).toBe('Mine.')
    expect(view.changedElsewhere).toBe(true)
    useGuidedActs.getState().useTheirCanon()
    expect(canonView(useGuidedActs.getState().canon, useGuided.getState().story?.setup).text).toBe('Theirs.')
  })
})

describe('Suggest acts through the store', () => {
  it('starts the planActs job with the trimmed note (empty for a first suggestion)', async () => {
    plan = planWith()
    await useGuided.getState().refresh()
    expect(await useGuidedActs.getState().suggest('')).toBe(true)
    expect(await useGuidedActs.getState().suggest('  Make it darker.  ')).toBe(true)
    expect(planJobRequests).toEqual([
      { kind: 'planActs', folder: FOLDER, note: '' },
      { kind: 'planActs', folder: FOLDER, note: 'Make it darker.' }
    ])
    expect(useGuided.getState().planJobs.pj1.kind).toBe('planActs')
  })

  it('does not start while another AI job holds the model', async () => {
    busy.reason = 'The model is busy.'
    expect(await useGuidedActs.getState().suggest('')).toBe(false)
    expect(planJobRequests).toHaveLength(0)
  })

  it('Accept sends the edited acts: ids kept, "" for an added act, the split and the counts', async () => {
    const acts = useGuidedActs.getState()
    const first = suggestionView(plan, acts.proposalDraft, proposal())!.editor.rows[0].key
    acts.editProposalAct(first, { name: 'Prologue' })
    useGuidedActs.getState().addProposalAct()
    const added = suggestionView(plan, useGuidedActs.getState().proposalDraft, proposal())!.editor.rows[3].key
    useGuidedActs.getState().editProposalAct(added, { name: 'Epilogue', summary: 'After.' })
    useGuidedActs.getState().setProposalSplit('author')
    expect(unsavedActsCanon()).toEqual(['Suggested acts'])
    expect(await useGuidedActs.getState().acceptProposal()).toBe(true)
    const req = applied[0] as GuidedActsApplyRequest
    expect(req).toMatchObject({ folder: FOLDER, proposalId: 'g-aaaaaaaaaaaa', kind: 'acts' })
    expect(req.guide.split).toBe('author')
    expect(req.guide.list.map((a) => [a.id, a.name])).toEqual([[A1, 'Prologue'], [A2, 'Crossing'], [A3, 'Landfall'], ['', 'Epilogue']])
    expect(req.guide.list.every((a) => typeof a.chapters === 'number')).toBe(true)
    expect(useGuidedActs.getState().proposalDraft).toBeNull()
    expect(novelFake.reloadState).toHaveBeenCalled()
  })

  it('a conflict shows its sentence and keeps the edits; the card stays', async () => {
    const acts = useGuidedActs.getState()
    acts.editProposalAct(suggestionView(plan, null, proposal())!.editor.rows[0].key, { name: 'Prologue' })
    applyAnswers = [{ ok: false, reason: 'conflict', message: GUIDED_ACT_CONFLICT_MESSAGE, canForce: false }]
    expect(await useGuidedActs.getState().acceptProposal()).toBe(false)
    expect(useGuidedActs.getState().proposalNote).toMatchObject({ tone: 'warn', text: GUIDED_ACT_CONFLICT_MESSAGE, canForce: false })
    expect(useGuidedActs.getState().proposalDraft).not.toBeNull()
  })

  it('an answer of gone drops the edits and says it was dealt with elsewhere', async () => {
    useGuidedActs.getState().addProposalAct()
    applyAnswers = [{ ok: false, reason: 'gone' }]
    await useGuidedActs.getState().acceptProposal()
    expect(useGuidedActs.getState().proposalDraft).toBeNull()
    // Shown on the pane itself: there may be no accepted guide card to carry it.
    expect(useGuidedActs.getState().paneNote?.text).toBe('This plan was already accepted or rejected on another screen.')
    expect(useGuidedActs.getState().guideNote).toBeNull()
  })

  it('a lost reply or a refusal keeps the card and the edits with the sentence', async () => {
    useGuidedActs.getState().addProposalAct()
    applyAnswers = [new Error('The connection was lost.')]
    expect(await useGuidedActs.getState().acceptProposal()).toBe(false)
    expect(useGuidedActs.getState().proposalNote).toMatchObject({ tone: 'danger', text: 'The connection was lost.' })
    expect(useGuidedActs.getState().proposalDraft).not.toBeNull()
    expect(useGuidedActs.getState().busy).toBeNull()
  })

  it('Accept warnings are toasts', async () => {
    applyAnswers = [{ ok: true, warnings: ['Check the counts.'] }]
    await useGuidedActs.getState().acceptProposal()
    expect(toastMock.warning).toHaveBeenCalledWith('Check the counts.')
  })

  it('Discard drops the suggestion and its edits', async () => {
    useGuidedActs.getState().addProposalAct()
    plan = planWith()
    await useGuidedActs.getState().discardProposal()
    expect(dropped).toEqual(['g-aaaaaaaaaaaa'])
    expect(useGuidedActs.getState().proposalDraft).toBeNull()
  })

  it('edits belong to one suggestion: a new one (Redo) replaces the typed edits', async () => {
    useGuidedActs.getState().addProposalAct()
    expect(useGuidedActs.getState().proposalDraft).not.toBeNull()
    listeners['guided:planChanged']({ folder: FOLDER, plan: planWith({ actProposal: proposal({ id: 'g-bbbbbbbbbbbb' }), rev: 2 }), damaged: null } as never)
    expect(useGuidedActs.getState().proposalDraft).toBeNull()
  })
})

describe('the accepted guide through the store', () => {
  beforeEach(async () => {
    plan = planWith({ actGuide: guide3('author'), actProposal: proposal(), rev: 5 })
    await useGuided.getState().refresh()
  })

  it('shows the guide and the suggestion together; a typed change is sent with the basis it was opened from', async () => {
    const g = guide3('author')
    const rows = guideView(useGuided.getState().plan, null)!.editor.rows
    useGuidedActs.getState().editGuideAct(rows[0].key, { name: 'Beginning' })
    useGuidedActs.getState().editGuideAct(rows[1].key, { chapters: '3' })
    expect(unsavedActsCanon()).toEqual(['Act guide'])
    expect(await useGuidedActs.getState().saveGuide()).toBe(true)
    expect(saveRequests).toHaveLength(1)
    expect(saveRequests[0].basis).toEqual(g)
    expect(saveRequests[0].guide?.list.map((a) => [a.id, a.name, a.chapters])).toEqual([[A1, 'Beginning', 2], [A2, 'Crossing', 3], [A3, 'Landfall', 1]])
    expect(useGuidedActs.getState().guideDraft).toBeNull()
  })

  it('Save says how many chapters took a new act name, and reads the outline again', async () => {
    const rows = guideView(useGuided.getState().plan, null)!.editor.rows
    useGuidedActs.getState().editGuideAct(rows[0].key, { name: 'Beginning' })
    saveAnswers = [{ ok: true, plan: planWith({ actGuide: { ...guide3('author'), list: guide3('author').list.map((a, i) => (i === 0 ? { ...a, name: 'Beginning' } : a)) }, rev: 6 }), relabeled: 2 }]
    await useGuidedActs.getState().saveGuide()
    expect(useGuidedActs.getState().guideNote?.text).toBe('2 chapters took the new act names.')
    expect(useGuided.getState().plan?.rev).toBe(6)
    expect(novelFake.reloadState).toHaveBeenCalled()
  })

  it('a conflict keeps the typed changes, shows the sentence, and never sends the old basis again', async () => {
    const rows = guideView(useGuided.getState().plan, null)!.editor.rows
    useGuidedActs.getState().editGuideAct(rows[0].key, { name: 'Beginning' })
    saveAnswers = [{ ok: false, reason: 'conflict', message: GUIDED_ACT_CONFLICT_MESSAGE }]
    plan = planWith({ actGuide: { ...guide3('author'), list: guide3('author').list.map((a, i) => (i === 1 ? { ...a, chapters: 3 } : a)) }, rev: 6 })
    expect(await useGuidedActs.getState().saveGuide()).toBe(false)
    expect(useGuidedActs.getState().guideDraft).not.toBeNull()
    expect(useGuidedActs.getState().guideNote).toMatchObject({ tone: 'warn', text: GUIDED_ACT_CONFLICT_MESSAGE })
    const view = guideView(useGuided.getState().plan, useGuidedActs.getState().guideDraft)!
    expect(view.changedElsewhere).toBe(true)
    // Save again does nothing silently: no second request with the old basis.
    expect(await useGuidedActs.getState().saveGuide()).toBe(false)
    expect(saveRequests).toHaveLength(1)
    // Use my edits on the latest guide: re-based, and the next Save sends the latest guide as basis.
    useGuidedActs.getState().rebaseGuide()
    const latest = useGuided.getState().plan?.actGuide
    expect(await useGuidedActs.getState().saveGuide()).toBe(true)
    expect(saveRequests[1].basis).toEqual(latest)
    expect(saveRequests[1].guide?.list[0].name).toBe('Beginning')
  })

  it('Load the latest guide drops the typed changes after a conflict', async () => {
    const rows = guideView(useGuided.getState().plan, null)!.editor.rows
    useGuidedActs.getState().editGuideAct(rows[0].key, { name: 'Beginning' })
    saveAnswers = [{ ok: false, reason: 'conflict', message: GUIDED_ACT_CONFLICT_MESSAGE }]
    await useGuidedActs.getState().saveGuide()
    useGuidedActs.getState().loadLatestGuide()
    expect(useGuidedActs.getState().guideDraft).toBeNull()
    expect(useGuidedActs.getState().guideNote).toBeNull()
  })

  it('a reverted draft follows a guide that changed elsewhere, and Remove sends the current guide as basis', async () => {
    const rows = guideView(useGuided.getState().plan, null)!.editor.rows
    useGuidedActs.getState().editGuideAct(rows[0].key, { name: 'Beginning' })
    useGuidedActs.getState().editGuideAct(rows[0].key, { name: 'Setup' })
    const moved = { ...guide3('author'), list: guide3('author').list.map((a, i) => (i === 2 ? { ...a, chapters: 4 } : a)) }
    listeners['guided:planChanged']({ folder: FOLDER, plan: planWith({ actGuide: moved, rev: 8 }), damaged: null } as never)
    const view = guideView(useGuided.getState().plan, useGuidedActs.getState().guideDraft)!
    expect(view).toMatchObject({ dirty: false, changedElsewhere: false })
    expect(await useGuidedActs.getState().removeGuide()).toBe(true)
    expect(saveRequests[0].basis).toEqual(moved)
  })

  it('a refusal keeps the typed changes with the sentence', async () => {
    const rows = guideView(useGuided.getState().plan, null)!.editor.rows
    useGuidedActs.getState().editGuideAct(rows[0].key, { name: 'Beginning' })
    saveAnswers = [new Error('A chapter changed meanwhile.')]
    expect(await useGuidedActs.getState().saveGuide()).toBe(false)
    expect(useGuidedActs.getState().guideDraft).not.toBeNull()
    expect(useGuidedActs.getState().guideNote).toMatchObject({ tone: 'danger', text: 'A chapter changed meanwhile.' })
  })

  it('a swap of names is stopped on the screen, before anything is sent', async () => {
    const rows = guideView(useGuided.getState().plan, null)!.editor.rows
    useGuidedActs.getState().editGuideAct(rows[0].key, { name: 'Crossing' })
    useGuidedActs.getState().editGuideAct(rows[1].key, { name: 'Setup again' })
    expect(await useGuidedActs.getState().saveGuide()).toBe(false)
    expect(saveRequests).toHaveLength(0)
    expect(useGuidedActs.getState().guideNote?.text).toBe(GUIDED_ACT_RENAME_SWAP_MESSAGE)
  })

  it('an unchanged guide sends nothing', async () => {
    expect(await useGuidedActs.getState().saveGuide()).toBe(false)
    expect(saveRequests).toHaveLength(0)
  })

  it('Remove the act guide sends guide null with the guide as basis', async () => {
    expect(await useGuidedActs.getState().removeGuide()).toBe(true)
    expect(saveRequests[0]).toEqual({ folder: FOLDER, basis: guide3('author'), guide: null })
  })

  it('the guide changed on another screen while typing: the typed changes stay and are marked stale; Load the latest drops them', async () => {
    const rows = guideView(useGuided.getState().plan, null)!.editor.rows
    useGuidedActs.getState().editGuideAct(rows[0].key, { name: 'Beginning' })
    listeners['guided:planChanged']({ folder: FOLDER, plan: planWith({ actGuide: guide3('model'), rev: 7 }), damaged: null } as never)
    const view = guideView(useGuided.getState().plan, useGuidedActs.getState().guideDraft)!
    expect(view.dirty).toBe(true)
    expect(view.changedElsewhere).toBe(true)
    useGuidedActs.getState().loadLatestGuide()
    expect(guideView(useGuided.getState().plan, useGuidedActs.getState().guideDraft)!.editor.split).toBe('model')
  })

  it('a guide that changed elsewhere with nothing typed is just shown', () => {
    listeners['guided:planChanged']({ folder: FOLDER, plan: planWith({ actGuide: guide3('model'), rev: 7 }), damaged: null } as never)
    expect(guideView(useGuided.getState().plan, useGuidedActs.getState().guideDraft)).toMatchObject({ dirty: false, changedElsewhere: false })
  })
})

describe('the Plan chapters dialog fixes through the store', () => {
  it('"Use {sum} chapters" sets the story\'s chapters on the existing setup path', async () => {
    plan = planWith({ actGuide: guide3('author') })
    await useGuided.getState().refresh()
    expect(await useGuidedActs.getState().useChapterCount(5)).toBeNull()
    expect(setupRequests).toEqual([{ rev: 3, patch: { chapters: 5 } }])
    expect(storySize(useGuided.getState().story!.setup).chapters).toBe(5)
  })

  it('"Use {sum} chapters" returns the refusal sentence and reads the story again', async () => {
    setupRefusal = 'Chapters must be a whole number from 1 to 100.'
    expect(await useGuidedActs.getState().useChapterCount(180)).toBe('Chapters must be a whole number from 1 to 100.')
  })

  it('"Match the counts to the chapters" saves the matched guide with the shown guide as basis', async () => {
    const tight = { ...guide3('author'), list: guide3('author').list.map((a, i) => (i === 0 ? { ...a, chapters: 1 } : a)) }
    plan = planWith({ actGuide: tight, rev: 5 })
    await useGuided.getState().refresh()
    expect(await useGuidedActs.getState().matchCounts()).toBeNull()
    expect(saveRequests[0].basis).toEqual(tight)
    expect(saveRequests[0].guide?.list.map((a) => a.chapters)).toEqual([2, 2, 1])
  })

  it('Match uses the engine\'s started scenes', async () => {
    const tight = { ...guide3('author'), list: guide3('author').list.map((a, i) => (i === 0 ? { ...a, chapters: 1 } : a)) }
    plan = planWith({ actGuide: tight, rev: 5 })
    await useGuided.getState().refresh()
    expect(await useGuidedActs.getState().matchCounts()).toBeNull()
    expect(saveRequests).toHaveLength(1)
  })

  it('a conflict on Match returns the sentence', async () => {
    plan = planWith({ actGuide: guide3('author'), rev: 5 })
    await useGuided.getState().refresh()
    saveAnswers = [{ ok: false, reason: 'conflict', message: GUIDED_ACT_CONFLICT_MESSAGE }]
    expect(await useGuidedActs.getState().matchCounts()).toBe(GUIDED_ACT_CONFLICT_MESSAGE)
  })
})

describe('panes', () => {
  it('opens the Canon rules and Act guide panes', () => {
    useGuided.getState().openCanon()
    expect(useGuided.getState().pane).toEqual({ kind: 'canon' })
    useGuided.getState().openActs()
    expect(useGuided.getState().pane).toEqual({ kind: 'acts' })
  })

  it('a project switch drops everything typed', () => {
    useGuidedActs.getState().typeCanon('x')
    useGuidedActs.getState().addProposalAct()
    useGuided.getState().enter('C:/books/other')
    expect(useGuidedActs.getState().canon).toBeNull()
    expect(useGuidedActs.getState().proposalDraft).toBeNull()
  })
})
