import { beforeEach, describe, expect, it, vi } from 'vitest'
import { GUIDED_PHONE_UPDATE_MESSAGE, type GuidedBookPreview, type GuidedSceneResult, type GuidedStory } from '../src/shared/guided'
import {
  newSceneIndex,
  sceneActions,
  type GuidedCheck,
  type GuidedContinuityItem,
  type GuidedContinuityRecord,
  type GuidedSceneIndex,
  type GuidedSceneList,
  type GuidedSceneSummary,
  type GuidedSceneView,
  type GuidedVersionMeta
} from '../src/shared/guidedScene'
import type { NovelProjectState } from '../src/shared/novel'

// The phone's S4 screens (guided writing design 12): the pure view logic and the store against a pretend computer.

vi.mock('../src/lib/native', () => ({ loadPref: async (_k: string, fallback: unknown) => fallback, savePref: async () => undefined }))
vi.mock('../src/stores/link', () => ({ currentComputer: () => ({ id: 'pc1' }) }))
const toast = vi.hoisted(() => ({ error: vi.fn(), success: vi.fn(), warning: vi.fn(), info: vi.fn() }))
vi.mock('sonner', () => ({ toast }))

type Handler = (...args: unknown[]) => unknown
const handlers: Record<string, Handler> = {}
const calls: { channel: string; args: unknown[] }[] = []
vi.mock('../src/lib/remote', () => ({
  link: {
    invoke: async (channel: string, ...args: unknown[]) => {
      calls.push({ channel, args })
      const h = handlers[channel]
      if (!h) throw new Error(`no handler for ${channel}`)
      return h(...args)
    },
    on: () => () => undefined
  }
}))

const { useGuidedScene, setStoryAccess } = await import('../src/stores/guidedScene')
const { useProject } = await import('../src/stores/project')
const { useGuided } = await import('../src/stores/guided')
const lib = await import('../src/lib/guidedScene')

const FOLDER = 'C:\\Novels\\Ferry'
const AT = '2026-12-11T10:00:00.000Z'
const V1 = 'v-cccccccccc'
const A1 = 'a-aaaaaaaaaa'
const TEXT = 'Mara crossed the river.\n\nOskar poled the ferry across.\n\nThey did not speak.'

const meta = (id = V1, over: Partial<GuidedVersionMeta> = {}): GuidedVersionMeta => ({ id, from: 'draft', parent: null, planId: 'p-bbbbbbbbbb', note: '', modelId: 'm', at: AT, finish: 'done', words: 100, textHash: `th-${id}`, beats: null, ...over })
const approval = { id: A1, versionId: V1, textHash: `th-${V1}`, fileHash: 'fh2', at: AT }
const idx = (over: Partial<GuidedSceneIndex> = {}): GuidedSceneIndex => ({ ...newSceneIndex('s1', 'review', AT), ...over })
const view = (over: Partial<GuidedSceneView> = {}): GuidedSceneView => ({
  folder: FOLDER,
  sceneId: 's1',
  chapterId: 'c1',
  index: null,
  damaged: null,
  rounds: [],
  plan: null,
  change: null,
  continuity: null,
  damagedParts: [],
  staleBasis: [],
  file: { hash: 'fh', words: 0, journal: false },
  job: null,
  ...over
})
const item = (over: Partial<GuidedContinuityItem> = {}): GuidedContinuityItem => ({
  id: 'k-aaaaaaaaaa',
  kind: 'summary',
  label: 'Summary of Scene 1 saved',
  status: 'saved',
  rev: 1,
  reason: null,
  target: { kind: 'scene', sceneId: 's1' },
  before: { summary: '', summaryOf: '' },
  after: { summary: 'Mara crosses.', summaryOf: 'h' },
  savedAt: AT,
  pending: null,
  ...over
})
const record = (items: GuidedContinuityItem[] = [item()], over: Partial<GuidedContinuityRecord> = {}): GuidedContinuityRecord => ({
  format: 1,
  rev: 2,
  approvalId: A1,
  versionId: V1,
  fileHash: 'fh2',
  status: 'saved',
  steps: { summary: 'done', entries: 'notNeeded', state: 'notNeeded', chapter: 'notNeeded' },
  items,
  notes: [],
  failures: [],
  runId: null,
  ...over
})
const check = (over: Partial<GuidedCheck> = {}): GuidedCheck => ({
  id: 'c-aaaaaaaaaa',
  versionId: V1,
  textHash: `th-${V1}`,
  at: AT,
  modelId: 'm',
  findings: [
    { key: 'f-1', type: 'continuity', quote: 'Oskar poled the ferry', problem: 'Oskar is on the other bank.', suggestion: 'Say who poled it.', conflictsWith: 'Scene 1' },
    { key: 'f-2', type: 'voice', quote: 'They did not speak.', problem: 'Tell, not show.', suggestion: '', conflictsWith: '' }
  ] as unknown as GuidedCheck['findings'],
  warnings: [],
  ...over
})
const reviewView = (over: Partial<GuidedSceneView> = {}, ixOver: Partial<GuidedSceneIndex> = {}): GuidedSceneView =>
  view({
    index: idx({ rev: 3, step: 'review', versions: [meta()], activeVersion: V1, plans: [{ id: 'p-bbbbbbbbbb', at: AT, from: 'ai' }], activePlan: 'p-bbbbbbbbbb', ...ixOver }),
    ...over
  })
const approvedView = (fileHash = 'fh2', over: Partial<GuidedSceneView> = {}): GuidedSceneView =>
  view({
    index: idx({ rev: 4, step: 'approved', versions: [meta()], activeVersion: V1, approved: approval }),
    continuity: record(),
    file: { hash: fileHash, words: 100, journal: false },
    ...over
  })
const summary = (over: Partial<GuidedSceneSummary> = {}): GuidedSceneSummary => ({ sceneId: 's1', step: 'review', damaged: null, started: true, words: 0, approved: null, changedSinceApproval: false, continuity: null, rev: 1, continuityRev: 0, ...over })
const list = (scenes: Record<string, GuidedSceneSummary> = {}): GuidedSceneList => ({ scenes, next: null, finished: false })
const ok = (v: GuidedSceneView): GuidedSceneResult => ({ ok: true, view: v, job: null, warnings: [] })
const sentTo = (channel: string): unknown[][] => calls.filter((c) => c.channel === channel).map((c) => c.args)

async function openWith(v: GuidedSceneView): Promise<void> {
  handlers['guided:scenes'] = () => list({ s1: summary({ rev: v.index?.rev ?? 0 }) })
  handlers['guided:sceneJobs'] = () => []
  handlers['guided:scene'] = () => v
  handlers['guided:versionText'] = () => ({ text: TEXT, from: 0, length: TEXT.length, live: false, textHash: 'x' })
  await useGuidedScene.getState().loadList(FOLDER)
  await useGuidedScene.getState().open('s1')
}

const story = (rev: number, setup: Record<string, unknown> = {}): GuidedStory => ({ rev, setup: { ...setup } }) as unknown as GuidedStory
let current: GuidedStory = story(5)
const adopted: GuidedStory[] = []

beforeEach(() => {
  for (const k of Object.keys(handlers)) delete handlers[k]
  calls.length = 0
  adopted.length = 0
  current = story(5)
  toast.error.mockClear()
  toast.warning.mockClear()
  toast.success.mockClear()
  setStoryAccess({
    get: () => current,
    adopt: (s) => {
      adopted.push(s)
      current = s
    }
  })
  useGuidedScene.getState().reset()
  useGuidedScene.setState({ drafts: {}, notSent: [] })
  useProject.setState({
    state: {
      folder: FOLDER,
      outline: { format: 1, chapters: [{ id: 'c1', title: 'One', act: '', summary: '', summaryOf: '', scenes: [{ id: 's1', title: 'Ferry', file: 's1.md', beats: 'b', summary: '', summaryOf: '', status: 'idea', pov: 'mara', present: ['mara'], sticky: [], targetWords: null }] }] },
      words: {},
      bible: []
    } as unknown as NovelProjectState
  })
})

// ---------------------------------------------------------------------------------------------
describe('check before approve', () => {
  it('lists the findings, hides dismissed ones until asked, and reads a 0.54.0 view (no dismissed) as none dismissed', () => {
    const v = reviewView({ dismissed: ['f-2'] }, { check: check() })
    expect(lib.checkFindings(v, false).map((x) => x.finding.key)).toEqual(['f-1'])
    expect(lib.checkFindings(v, true).map((x) => [x.finding.key, x.dismissed])).toEqual([['f-1', false], ['f-2', true]])
    expect(lib.dismissedCount(v)).toBe(1)
    expect(lib.checkFindings(reviewView({}, { check: check() }), false)).toHaveLength(2)
    expect(lib.checkFindings(reviewView(), false)).toEqual([])
  })

  it('knows when the check is for another version or text', () => {
    expect(lib.checkIsCurrent(reviewView({}, { check: check() }))).toBe(true)
    expect(lib.checkIsCurrent(reviewView({}, { check: check({ textHash: 'other' }) }))).toBe(false)
    expect(lib.checkIsCurrent(reviewView({}, { check: check({ versionId: 'v-zzzzzzzzzz' }) }))).toBe(false)
    expect(lib.checkIsCurrent(reviewView())).toBe(false)
  })

  it('finds the paragraphs of a quote and says so when the quote is not in the text', () => {
    expect(lib.findingParagraphs(TEXT, 'Oskar poled the ferry')).toEqual({ first: 1, last: 1 })
    expect(lib.findingParagraphs(TEXT, 'nowhere in the text at all')).toBeNull()
  })

  it('starts a fix note with the suggestion, else the problem', () => {
    expect(lib.fixNote({ suggestion: 'Say who poled it.', problem: 'p' })).toBe('Say who poled it.')
    expect(lib.fixNote({ suggestion: '  ', problem: 'Tell, not show.' })).toBe('Tell, not show.')
  })

  it('Check sends the active version and its text hash; Approve is not held back by findings', async () => {
    await openWith(reviewView({}, { check: check() }))
    handlers['guided:sceneJob'] = () => ok(reviewView())
    expect(await useGuidedScene.getState().check()).toBe(true)
    expect(sentTo('guided:sceneJob')[0][0]).toMatchObject({ folder: FOLDER, sceneId: 's1', kind: 'check', versionId: V1, textHash: `th-${V1}` })
    expect(sceneActions(reviewView({}, { check: check() }), null)).toContain('approve')
  })

  it('Fix sends a part change with the finding key and the selected paragraphs, and only with a selection', async () => {
    await openWith(reviewView({}, { check: check() }))
    handlers['guided:sceneJob'] = () => ok(reviewView())
    useGuidedScene.getState().setDraft('fixNote', 0, 'Say who poled it.', { label: 'Your note for a fix' })
    expect(await useGuidedScene.getState().fixFinding('f-1', 0, 'Say who poled it.')).toBe(false)
    expect(sentTo('guided:sceneJob')).toHaveLength(0)
    useGuidedScene.getState().setSelection({ first: 1, last: 1 })
    expect(await useGuidedScene.getState().fixFinding('f-1', 0, 'Say who poled it.')).toBe(true)
    const req = sentTo('guided:sceneJob')[0][0] as Record<string, unknown>
    expect(req).toMatchObject({ kind: 'change', scope: 'part', versionId: V1, findingKey: 'f-1', note: 'Say who poled it.' })
    expect(req.range).toMatchObject({ from: expect.any(Number), to: expect.any(Number) })
  })

  it('Dismiss goes through the project and reloads the scene', async () => {
    await openWith(reviewView({}, { check: check() }))
    handlers['novel:dismissFinding'] = (_f: unknown, _s: unknown, _k: unknown, _d: unknown) => ({ folder: FOLDER, outline: { format: 1, chapters: [] }, words: {}, bible: [] })
    expect(await useGuidedScene.getState().dismissFinding('f-1', true)).toBe(true)
    expect(sentTo('novel:dismissFinding')[0]).toEqual([FOLDER, 's1', 'f-1', true])
    expect(sentTo('guided:scene').length).toBeGreaterThanOrEqual(2)
  })

  it('a 0.54.0 computer refuses Check: the S4 parts show the update line, the scene loop keeps working', async () => {
    await openWith(reviewView())
    handlers['guided:sceneJob'] = () => {
      throw new Error('That is not available from the phone.')
    }
    expect(await useGuidedScene.getState().check()).toBe(false)
    expect(useGuidedScene.getState().s4).toBe(false)
    expect(useGuidedScene.getState().supported).toBe(true)
  })
})

// ---------------------------------------------------------------------------------------------
describe('reopen and update continuity', () => {
  it('Reopen sends the approval and the file hash the screen showed', async () => {
    await openWith(approvedView())
    handlers['guided:reopen'] = () => ok(reviewView({}, { reopened: { approval, at: AT } }))
    expect(await useGuidedScene.getState().reopen()).toBe(true)
    expect(sentTo('guided:reopen')[0][0]).toMatchObject({ folder: FOLDER, sceneId: 's1', approvalId: A1, fileHash: 'fh2' })
  })

  it('a reopened scene offers Cancel reopen and not Back to the plan, Retry or Stop continuity', async () => {
    const v = reviewView({ continuity: record() }, { reopened: { approval, at: AT } })
    const a = sceneActions(v, null)
    expect(a).toContain('cancelReopen')
    expect(a).not.toContain('backToPlan')
    expect(a).not.toContain('retryContinuity')
    expect(a).not.toContain('stopContinuity')
    expect(lib.stepMark(summary({ step: 'review', reopened: true }))).toEqual({ label: 'Reopened', tone: 'warn' })
    await openWith(v)
    handlers['guided:cancelReopen'] = () => ok(approvedView())
    expect(await useGuidedScene.getState().cancelReopen()).toBe(true)
    expect(sentTo('guided:cancelReopen')[0][0]).toMatchObject({ approvalId: A1 })
  })

  it('Update continuity is offered and sent only for a scene changed since approval', async () => {
    const unchanged = approvedView('fh2')
    expect(sceneActions(unchanged, null)).not.toContain('updateContinuity')
    const changed = approvedView('fh-new')
    expect(sceneActions(changed, null)).toContain('updateContinuity')
    await openWith(changed)
    handlers['guided:updateContinuity'] = () => ok(changed)
    expect(await useGuidedScene.getState().updateContinuity()).toBe(true)
    expect(sentTo('guided:updateContinuity')[0][0]).toMatchObject({ approvalId: A1, fileHash: 'fh-new' })
  })

  it('nothing is sent when the actions refuse it', async () => {
    await openWith(approvedView('fh2'))
    expect(await useGuidedScene.getState().updateContinuity()).toBe(false)
    expect(sentTo('guided:updateContinuity')).toHaveLength(0)
  })
})

// ---------------------------------------------------------------------------------------------
describe('the rerun continuity list', () => {
  const old = item({ id: 'k-old', status: 'replaced', replacedFrom: 'saved', after: { summary: 'Old summary.', summaryOf: 'h' }, carriedFrom: 'a-earlier' })
  const fresh = item({ id: 'k-new', replaces: 'k-old', after: { summary: 'New summary.', summaryOf: 'h2' } })
  const kept = item({ id: 'k-kept', kind: 'stateAdd', label: 'Mara is tired', carriedFrom: 'a-earlier', after: { value: 'tired' } })
  const rec = record([fresh, kept, old])

  it('groups This run, Kept from the earlier approval and Replaced', () => {
    const g = lib.continuityGroups(rec)
    expect(g.run.map((x) => x.item.id)).toEqual(['k-new'])
    expect(g.kept.map((x) => x.item.id)).toEqual(['k-kept'])
    expect(g.replaced.map((x) => x.item.id)).toEqual(['k-old'])
    expect(lib.continuityGroups(record()).kept).toEqual([])
  })

  it('shows what an item replaces, and Edit for a stateEdit', () => {
    expect(lib.replacedBy(rec, fresh)?.id).toBe('k-old')
    expect(lib.itemValueLine(lib.replacedBy(rec, fresh)!)).toBe('Old summary.')
    expect(lib.itemCanEdit({ status: 'saved', kind: 'stateEdit' })).toBe(true)
    expect(lib.itemEdit({ kind: 'stateEdit' }, 'x')).toEqual({ kind: 'fact', value: 'x' })
  })

  it('Undo of the replacing item is sent for that item with the record of the approval', async () => {
    await openWith(approvedView('fh2', { continuity: rec }))
    handlers['guided:undoItem'] = () => ok(approvedView('fh2', { continuity: record([item({ id: 'k-new', status: 'undone', replaces: 'k-old' }), kept, { ...old, status: 'saved' }]) }))
    await useGuidedScene.getState().undoItem('k-new')
    expect(sentTo('guided:undoItem')[0][0]).toMatchObject({ approvalId: A1, itemId: 'k-new', itemRev: 1 })
  })

  it('reads the earlier approvals and reads one superseded record, dropping an answer for another scene', async () => {
    await openWith(approvedView('fh2', { earlier: [{ approvalId: 'a-earlier', at: AT, versionId: V1, hasRecord: true }] }))
    handlers['guided:supersededRecord'] = () => ({ record: { items: [item({ status: 'planned' })], supersededAt: AT }, damaged: null })
    await useGuidedScene.getState().openEarlier('a-earlier')
    expect(sentTo('guided:supersededRecord')[0]).toEqual([FOLDER, 's1', 'a-earlier'])
    expect(Object.keys(useGuidedScene.getState().superseded)).toHaveLength(1)
    expect(lib.earlierStatusLabel('planned')).toMatch(/replaced/i)
    expect(lib.earlierOf(view())).toEqual([])
    expect(lib.writtenBeforeOf(view())).toEqual([])
  })

  it('a late answer after the scene was closed is dropped', async () => {
    await openWith(approvedView('fh2', { earlier: [{ approvalId: 'a-earlier', at: AT, versionId: V1, hasRecord: true }] }))
    let release: (v: unknown) => void = () => undefined
    handlers['guided:supersededRecord'] = () => new Promise((r) => (release = r))
    const p = useGuidedScene.getState().openEarlier('a-earlier')
    useGuidedScene.getState().close()
    release({ record: null, damaged: null })
    await p
    expect(Object.keys(useGuidedScene.getState().superseded)).toHaveLength(0)
  })
})

// ---------------------------------------------------------------------------------------------
describe('story settings', () => {
  it('sends only the keys that changed, and only the S3 keys after an older computer refused the new ones', () => {
    const before = lib.settingsOfStory({ setup: {} } as unknown as GuidedStory)
    expect(before).toEqual({ autoQuestions: true, skipQuestions: false, questionsPerRound: 5, draftMethod: 'beats' })
    const now = { autoQuestions: false, skipQuestions: true, questionsPerRound: 3, draftMethod: 'whole' as const }
    expect(lib.settingsPatch(before, now, true)).toEqual({ autoQuestions: false, skipQuestions: true, questionsPerRound: 3, draftMethod: 'whole' })
    expect(lib.settingsPatch(before, now, false)).toEqual({ autoQuestions: false, draftMethod: 'whole' })
    expect(lib.settingsPatch(before, before, true)).toEqual({})
  })

  it('questions per round must be a whole number from 1 to 8', () => {
    expect([0, 1, 5, 8, 9, 2.5].map(lib.validQuestionsCount)).toEqual([false, true, true, true, false, false])
  })

  it('Start this scene with skipQuestions on makes the plan; with it off it starts the questions', async () => {
    const fresh = view({ index: null })
    await openWith(fresh)
    handlers['guided:sceneJob'] = () => ok(fresh)
    await useGuidedScene.getState().startQuestions(true)
    expect(sentTo('guided:sceneJob')[0][0]).toMatchObject({ kind: 'plan', mode: 'skip' })
    calls.length = 0
    await useGuidedScene.getState().startQuestions(false)
    expect(sentTo('guided:sceneJob')[0][0]).toMatchObject({ kind: 'questions', mode: 'first' })
  })
})

// ---------------------------------------------------------------------------------------------
describe('the book', () => {
  const preview = (over: Partial<GuidedBookPreview> = {}): GuidedBookPreview => ({
    folder: FOLDER,
    title: 'Ferry',
    finished: true,
    chapters: [{ chapterId: 'c1', heading: 'Chapter 1', scenes: [{ sceneId: 's1', label: 'Chapter 1, Scene 1', source: 'approved', approvalId: A1, fileHash: 'fh2', words: 100 }] }],
    words: 100,
    chars: 600,
    problems: [],
    ...over
  })
  const fields = { changed: 'approved' as const, author: ' Jo Writer ', language: 'de' }

  async function openBook(p: GuidedBookPreview = preview()): Promise<void> {
    handlers['guided:scenes'] = () => list({})
    handlers['guided:sceneJobs'] = () => []
    await useGuidedScene.getState().loadList(FOLDER)
    handlers['guided:book'] = () => p
    useGuidedScene.getState().setBookOpen(true)
    await useGuidedScene.getState().loadBook()
  }

  it('reads what the screen showed, and which scenes changed after approval', () => {
    const p = preview({ chapters: [{ chapterId: 'c1', heading: 'Chapter 1', scenes: [{ sceneId: 's1', label: 'Chapter 1, Scene 1', source: 'changed', approvalId: A1, fileHash: 'fh9', words: 1 }] }] })
    expect(lib.bookShown(p)).toEqual({ s1: { approvalId: A1, fileHash: 'fh9' } })
    expect(lib.bookAsk(p).changed).toEqual(['Chapter 1, Scene 1'])
    expect(lib.bookAskLine(lib.bookAsk(p))).toMatch(/changed on the Write tab/)
    expect(lib.bookAskLine(lib.bookAsk(preview()))).toBeNull()
  })

  it('checks the author and language like the settings keys', () => {
    expect(lib.bookFields('  Jo  ', 'de')).toEqual({ author: 'Jo', language: 'de' })
    expect(lib.bookFields('', 'en')).toEqual({ author: null, language: 'en' })
    expect(lib.bookFields('a\nb', 'en')).toHaveProperty('problem')
    expect(lib.bookFields('x'.repeat(201), 'en')).toHaveProperty('problem')
    expect(lib.bookFields('', 'english!')).toHaveProperty('problem')
  })

  it('Save on the computer asks for all four formats into the project and adopts the story the call saved', async () => {
    await openBook()
    handlers['guided:exportBook'] = () => ({ ok: true, files: ['Ferry.md', 'Ferry.docx', 'Ferry.epub', 'Ferry.txt'], warnings: [], saved: story(6, { bookAuthor: 'Jo Writer', bookLanguage: 'de' }) })
    expect(await useGuidedScene.getState().exportBook(fields)).toBe(true)
    expect(sentTo('guided:exportBook')[0][0]).toMatchObject({
      folder: FOLDER,
      changed: 'approved',
      shown: { s1: { approvalId: A1, fileHash: 'fh2' } },
      author: 'Jo Writer',
      language: 'de',
      rev: 5,
      formats: ['markdown', 'docx', 'epub', 'text'],
      to: { kind: 'project' }
    })
    expect(adopted.map((s) => s.rev)).toEqual([6])
    expect(useGuidedScene.getState().bookResult?.files).toHaveLength(4)
  })

  it('Share sends the same author, language and rev with the format, and opens the share sheet for a book under 300,000 characters', async () => {
    await openBook()
    const share = vi.fn(async () => undefined)
    vi.stubGlobal('navigator', { share })
    handlers['guided:bookText'] = () => ({ ok: true, text: 'The book', name: 'Ferry.md', chars: 8, warnings: ['A warning.'], saved: story(6) })
    expect(await useGuidedScene.getState().shareBook({ ...fields, format: 'markdown' })).toBe('shared')
    expect(sentTo('guided:bookText')[0][0]).toMatchObject({ format: 'markdown', author: 'Jo Writer', language: 'de', rev: 5, shown: { s1: { approvalId: A1, fileHash: 'fh2' } } })
    expect(share).toHaveBeenCalledWith({ title: 'Ferry.md', text: 'The book' })
    expect(adopted.map((s) => s.rev)).toEqual([6])
    expect(toast.warning).toHaveBeenCalledWith('A warning.')
    vi.unstubAllGlobals()
  })

  it('a book over 300,000 characters is not shared and says so, whoever noticed it', async () => {
    await openBook()
    const share = vi.fn()
    vi.stubGlobal('navigator', { share })
    handlers['guided:bookText'] = () => ({ ok: false, reason: 'tooLong', message: 'long', chars: 400_000, saved: null })
    expect(await useGuidedScene.getState().shareBook({ ...fields, format: 'text' })).toBeNull()
    expect(toast.error).toHaveBeenCalledWith(lib.bookTooLongMessage(400_000))
    handlers['guided:bookText'] = () => ({ ok: true, text: 'x'.repeat(lib.BOOK_SHARE_LIMIT + 1), name: 'Ferry.txt', chars: lib.BOOK_SHARE_LIMIT + 1, warnings: [], saved: null })
    expect(await useGuidedScene.getState().shareBook({ ...fields, format: 'text' })).toBeNull()
    expect(share).not.toHaveBeenCalled()
    expect(lib.bookTooLongMessage(400_000)).toMatch(/computer/)
    vi.unstubAllGlobals()
  })

  it('a book that changed since the screen (stale) brings the fresh preview in and exports nothing', async () => {
    await openBook()
    const fresh = preview({ words: 120 })
    handlers['guided:exportBook'] = () => ({ ok: false, reason: 'stale', message: 'The book changed. Check it and try again.', preview: fresh, saved: null })
    expect(await useGuidedScene.getState().exportBook(fields)).toBe(false)
    expect(useGuidedScene.getState().book?.words).toBe(120)
    expect(useGuidedScene.getState().bookResult).toBeNull()
    expect(toast.error).toHaveBeenCalledWith('The book changed. Check it and try again.')
  })

  it('a refused author or language leaves the story as it was, and a stale story is taken in', async () => {
    await openBook()
    handlers['guided:exportBook'] = () => ({ ok: false, reason: 'settings', message: 'The language must be a language tag such as en, de or pt-BR.', story: story(7), saved: null })
    expect(await useGuidedScene.getState().exportBook(fields)).toBe(false)
    expect(adopted.map((s) => s.rev)).toEqual([7])
  })

  it('does not send a wrong language, and a 0.54.0 computer shows the update line instead of a book', async () => {
    await openBook()
    expect(await useGuidedScene.getState().exportBook({ ...fields, language: 'english!' })).toBe(false)
    expect(sentTo('guided:exportBook')).toHaveLength(0)
    useGuidedScene.getState().setBookOpen(false)
    handlers['guided:book'] = () => {
      throw new Error('That is not available from the phone.')
    }
    useGuidedScene.getState().setBookOpen(true)
    await useGuidedScene.getState().loadBook()
    expect(useGuidedScene.getState().bookError).toBe(GUIDED_PHONE_UPDATE_MESSAGE)
    expect(useGuidedScene.getState().s4).toBe(false)
  })

  it('keeps the typed author and language in the store across closing the sheet and the scene, until saved or Use saved', async () => {
    await openBook()
    const k = (f: 'bookAuthor' | 'bookLanguage'): string => lib.bookDraftKey(FOLDER, f)
    useGuidedScene.getState().setBookDraft('bookAuthor', 'Jo Typed')
    useGuidedScene.getState().setBookDraft('bookLanguage', 'fr')
    useGuidedScene.getState().setBookOpen(false)
    await openWith(reviewView())
    useGuidedScene.getState().close()
    expect(useGuidedScene.getState().drafts[k('bookAuthor')]?.text).toBe('Jo Typed')
    expect(useGuidedScene.getState().drafts[k('bookLanguage')]?.text).toBe('fr')
    // a scene view settling does not turn them into "Not sent"
    await openWith(reviewView())
    expect(useGuidedScene.getState().notSent).toEqual([])
    expect(useGuidedScene.getState().drafts[k('bookAuthor')]).toBeDefined()
    // Use saved clears them
    useGuidedScene.getState().discardBookDrafts()
    expect(useGuidedScene.getState().drafts[k('bookAuthor')]).toBeUndefined()
  })

  it('clears the typed fields only after the computer saved them, not after a refusal', async () => {
    await openBook()
    useGuidedScene.getState().setBookDraft('bookAuthor', fields.author)
    handlers['guided:exportBook'] = () => ({ ok: false, reason: 'settings', message: 'bad', story: null, saved: null })
    await useGuidedScene.getState().exportBook(fields)
    expect(useGuidedScene.getState().drafts[lib.bookDraftKey(FOLDER, 'bookAuthor')]).toBeDefined()
    handlers['guided:exportBook'] = () => ({ ok: true, files: ['Ferry.md'], warnings: [], saved: story(6) })
    await useGuidedScene.getState().exportBook(fields)
    expect(useGuidedScene.getState().drafts[lib.bookDraftKey(FOLDER, 'bookAuthor')]).toBeUndefined()
  })
  it('a book result that arrives after the dialog was closed is dropped (the saved story is still taken)', async () => {
    await openBook()
    let release: (v: unknown) => void = () => undefined
    handlers['guided:exportBook'] = () => new Promise((r) => (release = r))
    const p = useGuidedScene.getState().exportBook(fields)
    useGuidedScene.getState().setBookOpen(false)
    release({ ok: true, files: ['Ferry.md'], warnings: [], saved: story(6) })
    expect(await p).toBe(false)
    expect(useGuidedScene.getState().bookResult).toBeNull()
    expect(adopted.map((s) => s.rev)).toEqual([6])
  })
})

// ---------------------------------------------------------------------------------------------
describe('what an S4 computer sends to a 0.7.0-shaped phone (12.10)', () => {
  it('shows an unknown status, kind, job kind and step as themselves and does not throw', () => {
    expect(lib.statusLabel('mystery')).toBe('mystery')
    expect(lib.statusLabel('replaced')).toBe('Replaced by the new text')
    expect(lib.sceneJobTitle({ kind: 'future' } as never)).toBe('Working…')
    expect(lib.sceneJobTitle({ kind: 'check' } as never)).toBe('Checking the scene…')
    expect(lib.stepMark(summary({ step: 'future' as never })).label).toBe('future')
    const odd = record([item({ id: 'k-1', status: 'mystery' as never }), item({ id: 'k-2', kind: 'future' as never })])
    expect(() => lib.itemsByStep(odd)).not.toThrow()
    expect(() => lib.continuityGroups(odd)).not.toThrow()
    expect(lib.itemCanUndo({ status: 'mystery' as never })).toBe(false)
  })

  it('opens a scene view with missing S4 fields and an unknown index key', async () => {
    const v = reviewView()
    ;(v.index as unknown as Record<string, unknown>).somethingNew = { a: 1 }
    await openWith(v)
    expect(useGuidedScene.getState().view?.sceneId).toBe('s1')
    expect(lib.checkFindings(useGuidedScene.getState().view, false)).toEqual([])
    expect(lib.earlierOf(useGuidedScene.getState().view)).toEqual([])
  })
})

// ---------------------------------------------------------------------------------------------
describe('saving the settings', () => {
  beforeEach(() => {
    useGuided.setState({ folder: FOLDER, story: story(5), settingsS4: true, settingsSaving: false })
  })

  it('saves with the story rev and takes the saved story', async () => {
    handlers['guided:setSetup'] = () => story(6, { skipQuestions: true })
    expect(await useGuided.getState().saveSettings({ skipQuestions: true })).toBe(true)
    expect(sentTo('guided:setSetup')[0]).toEqual([FOLDER, 5, { skipQuestions: true }])
    expect(useGuided.getState().story?.rev).toBe(6)
  })

  it('a 0.54.0 computer refuses a new key: the update line shows and only the S3 keys are sent from then on', async () => {
    handlers['guided:setSetup'] = () => {
      throw new Error('"skipQuestions" is not a guided story setting.')
    }
    expect(await useGuided.getState().saveSettings({ skipQuestions: true })).toBe(false)
    expect(useGuided.getState().settingsS4).toBe(false)
    expect(toast.error).toHaveBeenCalledWith(GUIDED_PHONE_UPDATE_MESSAGE)
    const before = lib.settingsOfStory({ setup: {} } as unknown as GuidedStory)
    expect(lib.settingsPatch(before, { ...before, skipQuestions: true, draftMethod: 'whole' }, useGuided.getState().settingsS4)).toEqual({ draftMethod: 'whole' })
  })
})
// ---------------------------------------------------------------------------------------------
describe('ordering when the continuity record restarts, and long question rounds', () => {
  it('orders views by the index rev first: a new record at rev 0 under a higher index rev is the newer view', () => {
    const old = approvedView('fh2', { continuity: record([item()], { rev: 7 }) })
    const fresh = view({ index: idx({ rev: 9, step: 'approved', versions: [meta()], activeVersion: V1, approved: approval }), continuity: record([item()], { rev: 0 }) })
    expect(lib.viewNotOlder(old, fresh)).toBe(true)
    expect(lib.viewNotOlder(fresh, old)).toBe(false)
    const row = summary({ rev: 4, continuityRev: 7 })
    expect(lib.newerSummary(row, summary({ rev: 9, continuityRev: 0 }))).toBe(true)
    expect(lib.newerSummary(summary({ rev: 9, continuityRev: 0 }), row)).toBe(false)
  })

  it('takes the fresh view into the open scene and reloads on a change event whose continuity rev restarted', async () => {
    const old = approvedView('fh2', { continuity: record([item()], { rev: 7 }) })
    await openWith(old)
    const fresh = view({ index: idx({ rev: 9, step: 'approved', versions: [meta()], activeVersion: V1, approved: approval }), continuity: record([item()], { rev: 0 }), file: { hash: 'fh2', words: 100, journal: false } })
    handlers['guided:scene'] = () => fresh
    useGuidedScene.getState().changed({ folder: FOLDER, sceneId: 's1', summary: summary({ step: 'approved', rev: 9, continuityRev: 0, approved: { at: AT, fileHash: 'fh2' } }) } as never)
    await vi.waitFor(() => expect(useGuidedScene.getState().view?.index?.rev).toBe(9))
    expect(useGuidedScene.getState().view?.continuity?.rev).toBe(0)
  })

  it('answers every question of a round of 8, not 5', () => {
    const questions = Array.from({ length: 8 }, (_, i) => ({ id: `q${i}`, text: `Question ${i}`, suggestions: [] }))
    const r = { questions } as never
    const answers = lib.buildAnswers(r, (i) => (i >= 5 ? ({ field: 'answer', index: i, ownerId: '', text: `a${i}`, youDecide: false, conflict: false, label: '' } as never) : undefined))
    expect(answers).toHaveLength(8)
    expect(answers[7]).toEqual({ kind: 'text', text: 'a7' })
  })
})
// ---------------------------------------------------------------------------------------------
describe('refusals with warnings, and the newer optional fields', () => {
  it('shows the warnings of a refused result, and the busy refusal about the old continuity record as a normal error', async () => {
    await openWith(approvedView())
    const busy = 'Continuity for this scene could not be finished: the model is not reachable. Try again.'
    handlers['guided:reopen'] = () => ({ ok: false, reason: 'busy', message: busy, warnings: ['Look at this.'] })
    expect(await useGuidedScene.getState().reopen()).toBe(false)
    expect(toast.error).toHaveBeenCalledWith(busy)
    expect(toast.warning).toHaveBeenCalledWith('Look at this.')
    toast.warning.mockClear()
    handlers['guided:reopen'] = () => ({ ok: false, reason: 'error', error: 'Broken.', warnings: ['One', 'One', 'Two'] })
    await useGuidedScene.getState().reopen()
    expect(toast.warning.mock.calls.map((c) => c[0])).toEqual(['One', 'Two'])
    toast.warning.mockClear()
    handlers['guided:reopen'] = () => ({ ok: false, reason: 'stale', message: 'Changed.', view: approvedView(), warnings: ['W'] })
    await useGuidedScene.getState().reopen()
    expect(toast.warning).toHaveBeenCalledWith('W')
  })

  it('a change event without writtenBefore keeps the lines the list gave the row', async () => {
    await openWith(approvedView())
    handlers['guided:scenes'] = () => list({ s1: summary({ rev: 4, step: 'approved', writtenBefore: [{ sceneId: 's0', label: 'Written before Chapter 1, Scene 1 was approved again' }] }) })
    await useGuidedScene.getState().loadList(FOLDER)
    useGuidedScene.getState().changed({ folder: FOLDER, sceneId: 's1', summary: summary({ rev: 5, step: 'approved' }) } as never)
    expect(useGuidedScene.getState().list?.scenes.s1.writtenBefore).toHaveLength(1)
    expect(useGuidedScene.getState().list?.scenes.s1.rev).toBe(5)
  })

  it('a row from an older computer has none of the new fields and reads fine', () => {
    const s = summary()
    expect(s.writtenBefore ?? []).toEqual([])
    expect(lib.stepMark(s).label).toBe('Review')
  })
})
// ---------------------------------------------------------------------------------------------
describe('typed book fields and settings are only cleared for what was sent', () => {
  const fields = { changed: 'approved' as const, author: 'Jo Typed', language: 'de' }
  const bk = (f: 'bookAuthor' | 'bookLanguage'): string => lib.bookDraftKey(FOLDER, f)

  it('keeps text typed after the book request was sent', async () => {
    handlers['guided:scenes'] = () => list({})
    handlers['guided:sceneJobs'] = () => []
    await useGuidedScene.getState().loadList(FOLDER)
    handlers['guided:book'] = () => ({ folder: FOLDER, title: 'Ferry', finished: true, chapters: [], words: 1, chars: 1, problems: [] })
    useGuidedScene.getState().setBookOpen(true)
    await useGuidedScene.getState().loadBook()
    useGuidedScene.getState().setBookDraft('bookAuthor', 'Jo Typed')
    useGuidedScene.getState().setBookDraft('bookLanguage', 'de')
    let release: (v: unknown) => void = () => undefined
    handlers['guided:exportBook'] = () => new Promise((r) => (release = r))
    const p = useGuidedScene.getState().exportBook(fields)
    useGuidedScene.getState().setBookDraft('bookAuthor', 'Jo Typed Later')
    release({ ok: true, files: ['Ferry.md'], warnings: [], saved: story(6, { bookAuthor: 'Jo Typed', bookLanguage: 'de' }) })
    await p
    expect(useGuidedScene.getState().drafts[bk('bookAuthor')]?.text).toBe('Jo Typed Later')
    expect(useGuidedScene.getState().drafts[bk('bookLanguage')]).toBeUndefined()
  })

  it('keeps unsaved settings across closing the sheet, and a save clears only exactly what it sent', () => {
    const s = useGuidedScene.getState()
    useGuidedScene.setState({ folder: FOLDER })
    const a = JSON.stringify({ autoQuestions: true, skipQuestions: true, questionsPerRound: 5, draftMethod: 'beats', count: '3' })
    s.setSettingsDraft(a)
    s.setSettingsOpen(true)
    s.setSettingsOpen(false)
    s.setSettingsOpen(true)
    expect(useGuidedScene.getState().drafts[lib.settingsDraftKey(FOLDER)]?.text).toBe(a)
    expect(lib.draftOfSettings(a)?.count).toBe('3')
    const b = JSON.stringify({ ...JSON.parse(a), count: '4' })
    s.setSettingsDraft(b) // typed while the save of `a` was pending
    expect(s.clearSettingsDraft(a)).toBe(false)
    expect(useGuidedScene.getState().drafts[lib.settingsDraftKey(FOLDER)]?.text).toBe(b)
    expect(s.clearSettingsDraft(b)).toBe(true)
    expect(useGuidedScene.getState().drafts[lib.settingsDraftKey(FOLDER)]).toBeUndefined()
    s.setSettingsDraft(a)
    expect(s.clearSettingsDraft()).toBe(true)
    expect(useGuidedScene.getState().drafts[lib.settingsDraftKey(FOLDER)]).toBeUndefined()
  })
})
describe('a project switch during a save', () => {
  it('clears only the project the request was sent for', () => {
    const OTHER = 'C:\\Novels\\Other'
    const text = JSON.stringify({ autoQuestions: true, skipQuestions: true, questionsPerRound: 5, draftMethod: 'beats', count: '3' })
    useGuidedScene.setState({ folder: FOLDER })
    useGuidedScene.getState().setSettingsDraft(text)
    useGuidedScene.getState().setBookDraft('bookAuthor', 'Jo')
    useGuidedScene.setState({ folder: OTHER })
    useGuidedScene.getState().setSettingsDraft(text) // the next project has an identical draft
    useGuidedScene.getState().setBookDraft('bookAuthor', 'Jo')
    expect(useGuidedScene.getState().clearSettingsDraft(text, FOLDER)).toBe(true)
    useGuidedScene.getState().clearBookDraftsIf({ author: 'Jo', language: 'en' }, FOLDER)
    const d = useGuidedScene.getState().drafts
    expect(d[lib.settingsDraftKey(FOLDER)]).toBeUndefined()
    expect(d[lib.bookDraftKey(FOLDER, 'bookAuthor')]).toBeUndefined()
    expect(d[lib.settingsDraftKey(OTHER)]?.text).toBe(text)
    expect(d[lib.bookDraftKey(OTHER, 'bookAuthor')]?.text).toBe('Jo')
  })
})