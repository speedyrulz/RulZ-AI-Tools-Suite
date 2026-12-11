import { beforeEach, describe, expect, it, vi } from 'vitest'
import { GUIDED_PHONE_UPDATE_MESSAGE, type GuidedSceneResult } from '../src/shared/guided'
import {
  GUIDED_SCENE_STALE_MESSAGE,
  newSceneIndex,
  sceneActions,
  type GuidedContinuityItem,
  type GuidedContinuityRecord,
  type GuidedRound,
  type GuidedSceneIndex,
  type GuidedSceneJob,
  type GuidedSceneList,
  type GuidedScenePlan,
  type GuidedScenePlanFile,
  type GuidedSceneSummary,
  type GuidedSceneView,
  type GuidedVersionMeta
} from '../src/shared/guidedScene'
import type { NovelProjectState } from '../src/shared/novel'
import type { DraftField, SceneDraft } from '../src/lib/guidedScene'

// The phone's scene loop (guided writing S3): the pure view logic, and the store against a pretend computer (each
// channel answers from a table the test sets). The step rules themselves are tested with the shared module.

vi.mock('../src/lib/native', () => ({ loadPref: async (_k: string, fallback: unknown) => fallback, savePref: async () => undefined }))
vi.mock('../src/stores/link', () => ({ currentComputer: () => ({ id: 'pc1' }) }))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), warning: vi.fn(), info: vi.fn() } }))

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

const { useGuidedScene } = await import('../src/stores/guidedScene')
const { useProject } = await import('../src/stores/project')
const lib = await import('../src/lib/guidedScene')

const FOLDER = 'C:\\Novels\\Ferry'
const AT = '2026-12-11T10:00:00.000Z'
const R1 = 'r-aaaaaaaaaa'
const P1 = 'p-bbbbbbbbbb'
const V1 = 'v-cccccccccc'
const V2 = 'v-dddddddddd'

const round = (over: Partial<GuidedRound> = {}): GuidedRound => ({
  id: R1,
  at: AT,
  jobId: 'j1',
  modelId: 'm',
  recap: 'Plan recap',
  questions: [
    { question: 'Who is there?', suggestions: ['Mara', 'Ilse'] },
    { question: 'What mood?', suggestions: [] }
  ],
  answers: null,
  extra: '',
  submittedAt: null,
  basis: [],
  warnings: [],
  ...over
})
const plan = (over: Partial<GuidedScenePlan> = {}): GuidedScenePlan => ({
  beats: ['She boards.', 'The fog comes.', 'She lands.'],
  pov: 'mara',
  present: ['mara'],
  missingPov: null,
  missingPresent: [],
  where: 'The ferry',
  mood: 'Tense',
  mustInclude: [],
  avoid: [],
  targetWords: 1200,
  ending: 'She leaves.',
  ...over
})
const planFile = (id = P1, over: Partial<GuidedScenePlan> = {}): GuidedScenePlanFile => ({ id, at: AT, from: 'ai', jobId: null, modelId: null, roundIds: [R1], note: '', plan: plan(over), basis: [], warnings: [] })
const meta = (id = V1, over: Partial<GuidedVersionMeta> = {}): GuidedVersionMeta => ({ id, from: 'draft', parent: null, planId: P1, note: '', modelId: 'm', at: AT, finish: 'done', words: 100, textHash: `th-${id}`, beats: null, ...over })
const idx = (over: Partial<GuidedSceneIndex> = {}): GuidedSceneIndex => ({ ...newSceneIndex('s1', 'questions', AT), ...over })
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
const qView = (r: GuidedRound = round(), rev = 1): GuidedSceneView =>
  view({ rounds: [r], index: idx({ rev, step: 'questions', rounds: [{ id: r.id, at: AT, submitted: r.submittedAt !== null }] }) })
const planView = (rev = 2, id = P1): GuidedSceneView =>
  view({ rounds: [round({ submittedAt: AT, answers: [{ kind: 'blank' }, { kind: 'blank' }] })], plan: planFile(id), index: idx({ rev, step: 'plan', rounds: [{ id: R1, at: AT, submitted: true }], plans: [{ id, at: AT, from: 'ai' }], activePlan: id }) })
const reviewView = (rev = 3, versions: GuidedVersionMeta[] = [meta()], active = V1): GuidedSceneView =>
  view({ index: idx({ rev, step: 'review', plans: [{ id: P1, at: AT, from: 'ai' }], activePlan: P1, planSaved: { planId: P1, beats: 'b', pov: 'mara', present: ['mara'], targetWords: 1200 }, versions, activeVersion: active }), plan: planFile() })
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
  approvalId: 'a-aaaaaaaaaa',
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
const approvedView = (rev = 4, items?: GuidedContinuityItem[]): GuidedSceneView =>
  view({
    index: idx({ rev, step: 'approved', versions: [meta()], activeVersion: V1, approved: { id: 'a-aaaaaaaaaa', versionId: V1, textHash: `th-${V1}`, fileHash: 'fh2', at: AT } }),
    continuity: record(items),
    file: { hash: 'fh2', words: 100, journal: false }
  })
const summary = (over: Partial<GuidedSceneSummary> = {}): GuidedSceneSummary => ({
  sceneId: 's1',
  step: 'questions',
  damaged: null,
  started: true,
  words: 0,
  approved: null,
  changedSinceApproval: false,
  continuity: null,
  rev: 1,
  continuityRev: 0,
  ...over
})
const list = (scenes: Record<string, GuidedSceneSummary> = {}): GuidedSceneList => ({ scenes, next: null, finished: false })
const job = (over: Partial<GuidedSceneJob> = {}): GuidedSceneJob => ({
  id: 'sj-1',
  folder: FOLDER,
  sceneId: 's1',
  kind: 'draft',
  status: 'writing',
  versionId: V2,
  progress: { beat: 2, of: 5 },
  chars: 0,
  stream: null,
  raw: null,
  error: null,
  warnings: [],
  result: null,
  then: null,
  startedAt: 1,
  endedAt: null,
  ...over
})
const ok = (v: GuidedSceneView, j: GuidedSceneJob | null = null): GuidedSceneResult => ({ ok: true, view: v, job: j, warnings: [] })
const sentTo = (channel: string): unknown[][] => calls.filter((c) => c.channel === channel).map((c) => c.args)

const draftsOf = (): Record<string, SceneDraft> => useGuidedScene.getState().drafts
const key = (field: DraftField, index = 0): string => lib.draftKey(FOLDER, 's1', field, index)

/** Opens scene s1 on a pretend computer that answers guided:scene with `v`. */
async function openWith(v: GuidedSceneView): Promise<void> {
  handlers['guided:scenes'] = () => list({ s1: summary({ rev: v.index?.rev ?? 0 }) })
  handlers['guided:sceneJobs'] = () => []
  handlers['guided:scene'] = () => v
  handlers['guided:versionText'] = () => ({ text: 'A first paragraph.\n\nA second one.\n\nA third.', from: 0, length: 41, live: false, textHash: 'x' })
  await useGuidedScene.getState().loadList(FOLDER)
  await useGuidedScene.getState().open('s1')
}

beforeEach(() => {
  for (const k of Object.keys(handlers)) delete handlers[k]
  calls.length = 0
  useGuidedScene.getState().reset()
  useGuidedScene.setState({ drafts: {}, notSent: [] })
  useProject.setState({ state: { folder: FOLDER, outline: { format: 1, chapters: [{ id: 'c1', title: 'One', act: '', summary: '', summaryOf: '', scenes: [{ id: 's1', title: 'Ferry', file: 's1.md', beats: 'old beats', summary: '', summaryOf: '', status: 'idea', pov: 'mara', present: ['mara'], sticky: [], targetWords: null }] }] }, words: {}, bible: [] } as unknown as NovelProjectState })
})

// ---------------------------------------------------------------------------------------------
describe('marks and the next scene', () => {
  it('names the step of a scene row, with Changed since approval and Damaged', () => {
    expect(lib.stepMark(undefined)).toEqual({ label: 'Not started', tone: 'neutral' })
    expect(lib.stepMark(summary({ step: 'questions' })).label).toBe('Questions')
    expect(lib.stepMark(summary({ step: 'plan' })).label).toBe('Plan')
    expect(lib.stepMark(summary({ step: 'drafting' })).label).toBe('Drafting')
    expect(lib.stepMark(summary({ step: 'review' })).label).toBe('Review')
    expect(lib.stepMark(summary({ step: 'approved', approved: { at: AT, fileHash: 'h' } })).label).toBe('Approved')
    expect(lib.stepMark(summary({ step: 'approved', approved: { at: AT, fileHash: 'h' }, changedSinceApproval: true })).label).toBe('Changed since approval')
    expect(lib.stepMark(summary({ damaged: 'broken' })).label).toBe('Damaged')
  })

  it('keeps a row when the event is older, takes a newer or equal one', () => {
    expect(lib.newerSummary(summary({ rev: 3 }), summary({ rev: 2 }))).toBe(false)
    expect(lib.newerSummary(summary({ rev: 3 }), summary({ rev: 4 }))).toBe(true)
    expect(lib.newerSummary(summary({ rev: 3, continuityRev: 2 }), summary({ rev: 3, continuityRev: 1 }))).toBe(false)
  })

  it('works out the next scene from the outline and the list, and a damaged scene stops it', () => {
    const state = useProject.getState().state!
    expect(lib.nextOf(state, list({}))).toEqual({ chapterId: 'c1', sceneId: 's1' })
    expect(lib.nextOf(state, list({ s1: summary({ step: 'approved', approved: { at: AT, fileHash: 'h' } }) }))).toBeNull()
    expect(lib.nextOf(state, list({ s1: summary({ damaged: 'x' }) }))).toBeNull()
    expect(lib.sceneWhere(state.outline, 's1')).toBe('Chapter 1, Scene 1')
  })
})

// ---------------------------------------------------------------------------------------------
describe('streaming rules (design 11.3)', () => {
  it('appends at the held length, ignores what it has, keeps only the new part, and reports a gap', () => {
    const have = { versionId: V2, text: 'Hello' }
    expect(lib.streamStep(have, { versionId: V2, from: 5, text: ' world' })).toEqual({ kind: 'append', text: 'Hello world' })
    expect(lib.streamStep(have, { versionId: V2, from: 0, text: 'Hello' })).toEqual({ kind: 'ignore' })
    expect(lib.streamStep(have, { versionId: V2, from: 3, text: 'lo there' })).toEqual({ kind: 'append', text: 'Hello there' })
    expect(lib.streamStep(have, { versionId: V2, from: 9, text: 'x' })).toEqual({ kind: 'gap' })
    // Another version starts from nothing.
    expect(lib.streamStep(have, { versionId: V1, from: 0, text: 'New' })).toEqual({ kind: 'append', text: 'New' })
    expect(lib.streamStep(have, { versionId: V1, from: 4, text: 'New' })).toEqual({ kind: 'gap' })
  })

  it('joins a catch-up to what is held, or asks for the whole text again', () => {
    expect(lib.catchUpText('Hello', { text: ' world', from: 5 })).toBe('Hello world')
    expect(lib.catchUpText('Hello world', { text: 'world!', from: 6 })).toBe('Hello world!')
    expect(lib.catchUpText('Hi', { text: 'x', from: 9 })).toBeNull()
  })

  it('a chunk at the held length appends; a gap asks guided:versionText from the held length; an older chunk changes nothing', async () => {
    await openWith(view({ index: idx({ step: 'drafting', rev: 3, plans: [{ id: P1, at: AT, from: 'ai' }], activePlan: P1 }), job: job() }))
    useGuidedScene.setState({ live: { versionId: V2, text: 'Hello' } })
    useGuidedScene.getState().job(job({ stream: { versionId: V2, from: 5, text: ' there' } }))
    expect(useGuidedScene.getState().live?.text).toBe('Hello there')
    calls.length = 0
    handlers['guided:versionText'] = () => ({ text: ' there, friend', from: 5, length: 19, live: true, textHash: null })
    // Events were missed: the chunk starts beyond what is held.
    useGuidedScene.getState().job(job({ stream: { versionId: V2, from: 30, text: 'x' } }))
    await vi.waitFor(() => expect(sentTo('guided:versionText').length).toBeGreaterThan(0))
    expect(sentTo('guided:versionText')[0]).toEqual([FOLDER, 's1', V2, 11])
    useGuidedScene.getState().job(job({ stream: { versionId: V2, from: 2, text: 'll' } }))
    expect(useGuidedScene.getState().live?.text.startsWith('Hello there')).toBe(true)
  })

  it('after a reconnect it reads the list, the scene and the text from the held length', async () => {
    await openWith(view({ index: idx({ step: 'drafting', rev: 3 }), job: job() }))
    useGuidedScene.setState({ live: { versionId: V2, text: 'Held text' } })
    calls.length = 0
    handlers['guided:versionText'] = () => ({ text: ' and more', from: 9, length: 18, live: true, textHash: null })
    await useGuidedScene.getState().catchUp()
    expect(sentTo('guided:scenes')).toHaveLength(1)
    expect(sentTo('guided:scene')).toHaveLength(1)
    expect(sentTo('guided:versionText')[0]).toEqual([FOLDER, 's1', V2, 9])
    expect(useGuidedScene.getState().live?.text).toBe('Held text and more')
  })
})

// ---------------------------------------------------------------------------------------------
describe('an older computer (design 11.8)', () => {
  it('a 0.53.0 computer refuses guided:scenes: the loop shows the update line and nothing else breaks', async () => {
    handlers['guided:scenes'] = () => {
      throw new Error('That is not available from the phone.')
    }
    handlers['guided:sceneJobs'] = () => []
    await useGuidedScene.getState().loadList(FOLDER)
    const s = useGuidedScene.getState()
    expect(s.supported).toBe(false)
    expect(s.listLoaded).toBe(true)
    expect(lib.sceneError(new Error('That is not available from the phone.'))).toBe(GUIDED_PHONE_UPDATE_MESSAGE)
    expect(lib.isSceneRefusal('That is not available yet.')).toBe(true)
  })
})

// ---------------------------------------------------------------------------------------------
describe('late answers and events are dropped', () => {
  it('an event for another project, an older rev or another scene changes nothing; a newer one is applied', async () => {
    await openWith(qView())
    const row = (): GuidedSceneSummary | undefined => useGuidedScene.getState().list?.scenes.s1
    useGuidedScene.getState().changed({ folder: 'C:\\Other', sceneId: 's1', summary: summary({ rev: 9, step: 'plan' }) })
    expect(row()?.rev).toBe(1)
    useGuidedScene.getState().changed({ folder: FOLDER, sceneId: 's1', summary: summary({ rev: 0 }) })
    expect(row()?.rev).toBe(1)
    useGuidedScene.getState().changed({ folder: FOLDER, sceneId: 's2', summary: summary({ sceneId: 's2', rev: 5 }) })
    expect(useGuidedScene.getState().list?.scenes.s2?.rev).toBe(5)
    calls.length = 0
    handlers['guided:scene'] = () => planView(2)
    useGuidedScene.getState().changed({ folder: FOLDER, sceneId: 's1', summary: summary({ rev: 2, step: 'plan' }) })
    expect(row()?.rev).toBe(2)
    await vi.waitFor(() => expect(useGuidedScene.getState().view?.index?.step).toBe('plan'))
    // A job of another scene or project is not followed.
    useGuidedScene.getState().job(job({ id: 'x', sceneId: 's9' }))
    useGuidedScene.getState().job(job({ id: 'y', folder: 'C:\\Other' }))
    expect(Object.keys(useGuidedScene.getState().jobs)).toEqual([])
  })

  it('an older view does not replace a newer one; an equal one does', async () => {
    await openWith(planView(5))
    const s = useGuidedScene.getState()
    handlers['guided:scene'] = () => qView(round(), 2)
    await s.loadView()
    expect(useGuidedScene.getState().view?.index?.rev).toBe(5)
    handlers['guided:scene'] = () => planView(5)
    await s.loadView()
    expect(useGuidedScene.getState().view?.index?.step).toBe('plan')
  })

  it('an answer that arrives after the author left the scene is not applied', async () => {
    await openWith(planView())
    let release: (r: GuidedSceneResult) => void = () => undefined
    handlers['guided:writeScene'] = () => new Promise<GuidedSceneResult>((resolve) => (release = resolve))
    const started = useGuidedScene.getState().writeScene()
    await vi.waitFor(() => expect(sentTo('guided:writeScene')).toHaveLength(1))
    useGuidedScene.getState().close()
    release(ok(reviewView(), job({ kind: 'draft' })))
    expect(await started).toBe(false)
    const s = useGuidedScene.getState()
    expect(s.view).toBeNull()
    expect(s.openId).toBeNull()
    expect(Object.keys(s.jobs)).toEqual([])
    expect(s.busy).toBe(false)
  })
})

// ---------------------------------------------------------------------------------------------
describe('only what the step rules allow is sent, with the ids the screen showed', () => {
  it('Approve is refused locally in the plan step; in review it names the version and its hash', async () => {
    await openWith(planView())
    expect(await useGuidedScene.getState().approve()).toBe(false)
    expect(sentTo('guided:approve')).toHaveLength(0)
    await openWith(reviewView())
    handlers['guided:approve'] = () => ok(approvedView())
    expect(await useGuidedScene.getState().approve()).toBe(true)
    expect(sentTo('guided:approve')[0]).toEqual([{ folder: FOLDER, sceneId: 's1', versionId: V1, textHash: `th-${V1}` }])
  })

  it('Write this scene carries the plan id and the outline fields the screen showed', async () => {
    await openWith(planView())
    handlers['guided:writeScene'] = () => ok(reviewView())
    await useGuidedScene.getState().writeScene()
    expect(sentTo('guided:writeScene')[0]).toEqual([{ folder: FOLDER, sceneId: 's1', planId: P1, shown: { beats: 'old beats', pov: 'mara', present: ['mara'], targetWords: null } }])
  })

  it('answers go with the round id; a tapped suggestion, You decide and a blank are told apart; sent texts leave the boxes', async () => {
    await openWith(qView())
    const s = useGuidedScene.getState()
    s.setDraft('answer', 0, 'Mara', { label: 'q1' })
    s.setDraft('answer', 1, '', { youDecide: true, label: 'q2' })
    s.setDraft('extra', 0, ' keep it short ', { label: 'extra' })
    handlers['guided:sceneJob'] = () => ok(planView())
    expect(await useGuidedScene.getState().submit('plan')).toBe(true)
    expect(sentTo('guided:sceneJob')[0]).toEqual([
      { folder: FOLDER, sceneId: 's1', kind: 'plan', mode: 'answers', submit: { roundId: R1, answers: [{ kind: 'text', text: 'Mara' }, { kind: 'youDecide' }], extra: 'keep it short' } }
    ])
    expect(Object.keys(draftsOf())).toEqual([])
    expect(useGuidedScene.getState().notSent).toEqual([])
  })

  it('text typed while the answers were on their way is kept (shown as Not sent when its round has moved on)', async () => {
    await openWith(qView())
    useGuidedScene.getState().setDraft('answer', 0, 'first', { label: 'Your answer to question 1' })
    let release: (r: GuidedSceneResult) => void = () => undefined
    handlers['guided:sceneJob'] = () => new Promise<GuidedSceneResult>((resolve) => (release = resolve))
    const sent = useGuidedScene.getState().submit('more')
    await vi.waitFor(() => expect(sentTo('guided:sceneJob')).toHaveLength(1))
    useGuidedScene.getState().setDraft('answer', 0, 'first, and more', { label: 'Your answer to question 1' })
    release(ok(planView()))
    expect(await sent).toBe(true)
    const left = useGuidedScene.getState().notSent
    expect(left.map((n) => n.text)).toEqual(['first, and more'])
    expect(Object.keys(draftsOf())).toEqual([])
  })

  it('Retry never resends answers and names the round; Redo with the change is only offered for a stale basis', async () => {
    await openWith(qView(round({ submittedAt: AT, answers: [{ kind: 'blank' }, { kind: 'blank' }] })))
    handlers['guided:sceneJob'] = () => ok(planView())
    await useGuidedScene.getState().retryAsk('plan')
    expect(sentTo('guided:sceneJob')[0]).toEqual([{ folder: FOLDER, sceneId: 's1', kind: 'plan', mode: 'retry', roundId: R1, basePlanId: null }])
    const v = qView()
    expect(sceneActions(v, null)).not.toContain('redo')
    expect(sceneActions({ ...v, staleBasis: [{ item: { kind: 'facts', hash: 'h' }, label: 'The tracked facts were changed', bySceneId: null }] }, null)).toContain('redo')
  })

  it('Change something and Edit name the plan they were typed on', async () => {
    await openWith(planView())
    handlers['guided:sceneJob'] = () => ok(planView(3, 'p-eeeeeeeeee'))
    useGuidedScene.getState().setDraft('planNote', 0, 'make it darker', { label: 'note' })
    await useGuidedScene.getState().changePlan('make it darker')
    expect(sentTo('guided:sceneJob')[0]).toEqual([{ folder: FOLDER, sceneId: 's1', kind: 'plan', mode: 'change', basePlanId: P1, note: 'make it darker' }])
    await openWith(planView())
    handlers['guided:savePlan'] = () => ok(planView(3, 'p-eeeeeeeeee'))
    useGuidedScene.getState().setDraft('planEdit', 0, JSON.stringify(lib.planToForm(plan())), { label: 'edit' })
    await useGuidedScene.getState().savePlan(plan({ where: 'The dock' }))
    expect(sentTo('guided:savePlan')[0]).toEqual([{ folder: FOLDER, sceneId: 's1', basePlanId: P1, plan: plan({ where: 'The dock' }) }])
  })
})

// ---------------------------------------------------------------------------------------------
describe('typed text is never lost (design 11.7)', () => {
  it('a stale answer brings the fresh view in and the typed answers stay; Use my answers sends them as a new round', async () => {
    await openWith(qView())
    const s = useGuidedScene.getState()
    s.setDraft('answer', 0, 'My answer', { label: 'Your answer to question 1' })
    // The other screen answered first.
    const theirs = qView(round({ submittedAt: AT, answers: [{ kind: 'text', text: 'Their answer' }, { kind: 'blank' }] }), 2)
    handlers['guided:sceneJob'] = () => ({ ok: false, reason: 'stale', message: GUIDED_SCENE_STALE_MESSAGE, view: theirs }) as GuidedSceneResult
    expect(await useGuidedScene.getState().submit('plan')).toBe(false)
    const after = useGuidedScene.getState()
    expect(after.view?.index?.rev).toBe(2)
    expect(after.drafts[key('answer', 0)]).toMatchObject({ text: 'My answer', conflict: true })
    expect(sceneActions(after.view!, null)).toContain('useMyAnswers')
    handlers['guided:sceneJob'] = () => ok(planView(3))
    expect(await useGuidedScene.getState().submit('plan', true)).toBe(true)
    expect(sentTo('guided:sceneJob')[1]).toEqual([
      { folder: FOLDER, sceneId: 's1', kind: 'plan', mode: 'answers', submit: { roundId: R1, answers: [{ kind: 'text', text: 'My answer' }, { kind: 'blank' }], extra: '', asNewRound: true } }
    ])
  })

  it('answers the other screen already sent are not kept twice; ones that differ stay, with Copy', async () => {
    const r = round({ submittedAt: AT, answers: [{ kind: 'text', text: 'Same' }, { kind: 'blank' }], extra: 'x' })
    const v = qView(r, 2)
    const drafts = {
      [key('answer', 0)]: { field: 'answer', index: 0, ownerId: R1, text: 'Same', youDecide: false, conflict: false, label: 'a' },
      [key('answer', 1)]: { field: 'answer', index: 1, ownerId: R1, text: 'Different', youDecide: false, conflict: false, label: 'b' }
    } as Record<string, SceneDraft>
    const settled = lib.settleDrafts(drafts, v, lib.draftPrefix(FOLDER, 's1'))
    expect(Object.keys(settled.drafts)).toEqual([key('answer', 1)])
    expect(settled.drafts[key('answer', 1)].conflict).toBe(true)
    expect(settled.notSent).toEqual([])
  })

  it('answers whose round is gone (Redo, another screen moved on) are listed as Not sent', () => {
    const drafts = { [key('answer', 0)]: { field: 'answer', index: 0, ownerId: R1, text: 'Lost?', youDecide: false, conflict: false, label: 'Your answer to question 1' } } as Record<string, SceneDraft>
    const settled = lib.settleDrafts(drafts, planView(), lib.draftPrefix(FOLDER, 's1'))
    expect(settled.drafts).toEqual({})
    expect(settled.notSent.map((n) => [n.label, n.text])).toEqual([['Your answer to question 1', 'Lost?']])
    const redone = lib.settleDrafts(drafts, qView(round({ id: 'r-zzzzzzzzzz' })), lib.draftPrefix(FOLDER, 's1'))
    expect(redone.notSent).toHaveLength(1)
  })

  it('a plan or version box whose owner changed stays with a conflict, and Keep mine moves it onto the fresh ids', async () => {
    await openWith(planView(2, P1))
    const s = useGuidedScene.getState()
    s.setDraft('planNote', 0, 'darker', { label: 'note' })
    handlers['guided:scene'] = () => planView(3, 'p-ffffffffff')
    await s.loadView()
    expect(draftsOf()[key('planNote')]).toMatchObject({ text: 'darker', conflict: true, ownerId: P1 })
    // A conflicting box is not sent until the author chooses.
    expect(await useGuidedScene.getState().changePlan('darker')).toBe(false)
    expect(sentTo('guided:sceneJob')).toHaveLength(0)
    useGuidedScene.getState().keepMine('planNote')
    expect(draftsOf()[key('planNote')]).toMatchObject({ conflict: false, ownerId: 'p-ffffffffff' })
    handlers['guided:sceneJob'] = () => ok(planView(4, 'p-gggggggggg'))
    await useGuidedScene.getState().changePlan('darker')
    expect(sentTo('guided:sceneJob')[0]).toMatchObject([{ mode: 'change', basePlanId: 'p-ffffffffff', note: 'darker' }])
    useGuidedScene.getState().setDraft('planNote', 0, 'again', { label: 'note' })
    handlers['guided:scene'] = () => planView(5, 'p-hhhhhhhhhh')
    await useGuidedScene.getState().loadView()
    useGuidedScene.getState().useTheirs('planNote')
    expect(draftsOf()[key('planNote')]).toBeUndefined()
  })

  it('an edited version that is no longer the active one is flagged, and one whose step has gone is listed as Not sent', () => {
    const edit = { [key('versionEdit')]: { field: 'versionEdit', index: 0, ownerId: V1, text: 'My edit', youDecide: false, conflict: false, label: 'Your edit of the scene text' } } as Record<string, SceneDraft>
    const moved = lib.settleDrafts(edit, reviewView(4, [meta(V1), meta(V2)], V2), lib.draftPrefix(FOLDER, 's1'))
    expect(moved.drafts[key('versionEdit')].conflict).toBe(true)
    const gone = lib.settleDrafts(edit, planView(), lib.draftPrefix(FOLDER, 's1'))
    expect(gone.drafts).toEqual({})
    expect(gone.notSent[0].text).toBe('My edit')
  })

  it('a save of an edited version sends the version it was typed on, and a conflict keeps both', async () => {
    await openWith(reviewView())
    await useGuidedScene.getState().loadText(V1)
    useGuidedScene.getState().setDraft('versionEdit', 0, 'Edited text', { label: 'edit' })
    handlers['guided:saveVersion'] = () => ok(reviewView(4, [meta(V1), meta(V2, { from: 'edit', parent: V1, planId: null })], V2))
    expect(await useGuidedScene.getState().saveVersion('Edited text')).toBe(true)
    expect(sentTo('guided:saveVersion')[0]).toEqual([{ folder: FOLDER, sceneId: 's1', baseVersionId: V1, text: 'Edited text' }])
    expect(draftsOf()[key('versionEdit')]).toBeUndefined()
  })

  it('Approve with a changed file shows both values and offers Use this version only when the computer allows it', async () => {
    await openWith(reviewView())
    await useGuidedScene.getState().loadText(V1)
    handlers['guided:approve'] = () =>
      ({ ok: false, reason: 'conflict', cause: 'file', message: 'The scene file was changed.', view: reviewView(), disk: { hash: 'h9', words: 12, text: 'From the Editor.' }, canForce: true }) as GuidedSceneResult
    expect(await useGuidedScene.getState().approve()).toBe(false)
    const c = useGuidedScene.getState().approveConflict
    expect(c).toMatchObject({ cause: 'file', canForce: true, versionId: V1, disk: { words: 12, text: 'From the Editor.' } })
    expect(useGuidedScene.getState().view?.index?.step).toBe('review')
    handlers['guided:approve'] = () => ok(approvedView())
    await useGuidedScene.getState().approve(true)
    expect(sentTo('guided:approve')[1]).toEqual([{ folder: FOLDER, sceneId: 's1', versionId: V1, textHash: `th-${V1}`, force: true }])
    handlers['guided:approve'] = () =>
      ({ ok: false, reason: 'conflict', cause: 'journal', message: 'Unsaved edits.', view: reviewView(), canForce: false }) as GuidedSceneResult
    await openWith(reviewView())
    await useGuidedScene.getState().approve()
    expect(useGuidedScene.getState().approveConflict).toMatchObject({ cause: 'journal', canForce: false })
  })
})

// ---------------------------------------------------------------------------------------------
describe('the selected part and tracked changes', () => {
  it('taps pick one contiguous range of paragraphs', () => {
    let sel = lib.tapParagraph(null, 2)
    expect(sel).toEqual({ first: 2, last: 2 })
    sel = lib.tapParagraph(sel, 0)
    expect(sel).toEqual({ first: 0, last: 2 })
    expect([0, 1, 2, 3].map((i) => lib.inRange(sel, i))).toEqual([true, true, true, false])
    // A third tap starts again; the same single paragraph tapped twice clears it.
    expect(lib.tapParagraph(sel, 1)).toEqual({ first: 1, last: 1 })
    expect(lib.tapParagraph({ first: 1, last: 1 }, 1)).toBeNull()
  })

  it('turns the range into offsets in the version text (LF and CRLF)', () => {
    const lf = 'One.\n\nTwo.\n\nThree.'
    expect(lib.rangeOffsets(lf, { first: 1, last: 2 })).toEqual({ from: 6, to: lf.length })
    const crlf = 'One.\r\n\r\nTwo.'
    expect(lib.rangeOffsets(crlf, { first: 0, last: 1 })).toEqual({ from: 0, to: crlf.length })
    expect(lib.rangeOffsets(lf, null)).toBeNull()
    expect(lib.rangeOffsets(lf, { first: 0, last: 9 })).toBeNull()
    expect(lib.paragraphsOf(lf)).toEqual(['One.', 'Two.', 'Three.'])
  })

  it('Ask for changes on a part sends the version, its hash and the offsets of the selected paragraphs', async () => {
    await openWith(reviewView())
    await useGuidedScene.getState().loadText(V1)
    expect(useGuidedScene.getState().texts[V1]).toBe('A first paragraph.\n\nA second one.\n\nA third.')
    useGuidedScene.getState().setSelection({ first: 1, last: 2 })
    useGuidedScene.getState().setDraft('changeNote', 0, 'tighten', { label: 'note' })
    handlers['guided:sceneJob'] = () => ok(reviewView(4), job({ kind: 'change', versionId: null }))
    expect(await useGuidedScene.getState().askForChanges('part', 'tighten')).toBe(true)
    expect(sentTo('guided:sceneJob')[0]).toEqual([
      { folder: FOLDER, sceneId: 's1', kind: 'change', versionId: V1, textHash: `th-${V1}`, scope: 'part', note: 'tighten', range: { from: 20, to: 43 } }
    ])
    // No selection: nothing is sent for a part.
    useGuidedScene.getState().setSelection(null)
    expect(await useGuidedScene.getState().askForChanges('part', 'tighten')).toBe(false)
    expect(sentTo('guided:sceneJob')).toHaveLength(1)
  })

  it('lists the paragraph replacements, and Done sends only the accepted ones', async () => {
    const base = 'One.\n\nTwo.\n\nThree.'
    const change = { id: 'x-aaaaaaaaaa', at: AT, jobId: 'j', modelId: 'm', kind: 'whole' as const, baseVersionId: V1, baseTextHash: `th-${V1}`, note: 'n', edits: [{ paragraph: 0, from: 0, to: 4, newText: 'Uno.' }, { paragraph: 2, from: 12, to: 18, newText: 'Tres.' }], warnings: [] }
    const rows = lib.changeRows(change, base)
    expect(rows.map((r) => [r.index, r.old, r.next])).toEqual([[0, 'One.', 'Uno.'], [1, 'Three.', 'Tres.']])
    expect(lib.allDecided({ 0: 'new' }, 2)).toBe(false)
    expect(lib.allDecided({ 0: 'new', 1: 'keep' }, 2)).toBe(true)
    expect(lib.acceptedIndexes({ 0: 'new', 1: 'keep' }, 2)).toEqual([0])
    await openWith({ ...reviewView(), change })
    handlers['guided:decideChange'] = () => ok(reviewView(4))
    expect(await useGuidedScene.getState().decide([1])).toBe(true)
    expect(sentTo('guided:decideChange')[0]).toEqual([{ folder: FOLDER, sceneId: 's1', changeId: 'x-aaaaaaaaaa', accepted: [1] }])
  })
})

// ---------------------------------------------------------------------------------------------
describe('the plan card', () => {
  it('reads a plan into a form and back, and says what is wrong with a bad one', () => {
    const base = plan({ mustInclude: ['the key'], missingPov: 'Oskar' })
    const form = lib.planToForm(base)
    const back = lib.formToPlan(form, base)
    expect('plan' in back && back.plan).toEqual(base)
    expect(lib.planFormChanged(form, base)).toBe(false)
    expect(lib.planFormChanged({ ...form, mood: 'Calm' }, base)).toBe(true)
    expect(lib.formToPlan({ ...form, beats: 'one\ntwo' }, base)).toEqual({ problem: 'A scene plan has 3 to 7 beats, one per line.' })
    expect(lib.formToPlan({ ...form, targetWords: '50' }, base)).toEqual({ problem: 'The target is 300 to 10,000 words.' })
    expect(lib.formToPlan({ ...form, mustInclude: Array.from({ length: 11 }, (_, i) => `x${i}`).join('\n') }, base)).toEqual({ problem: 'Must include can have at most 10 lines.' })
    // A name the bible did not have stays until the author picks a point of view.
    const picked = lib.formToPlan({ ...form, pov: 'ilse' }, base)
    expect('plan' in picked && picked.plan.missingPov).toBeNull()
    expect(lib.missingInPlan(plan({ missingPov: 'Oskar', missingPresent: ['Oskar', 'Greta'] }))).toEqual(['Oskar', 'Greta'])
  })
})

// ---------------------------------------------------------------------------------------------
describe('continuity: Undo and Edit', () => {
  it('Undo and Edit carry the approval, the item and its rev; a no-op is refused before anything is sent', async () => {
    await openWith(approvedView(4, [item({ rev: 3 })]))
    handlers['guided:undoItem'] = () => ok(approvedView(5, [item({ rev: 4, status: 'undone' })]))
    handlers['guided:editItem'] = () => ok(approvedView(5, [item({ rev: 4, status: 'edited' })]))
    expect(await useGuidedScene.getState().editItem('k-aaaaaaaaaa', 'Mara crosses.')).toBe(false)
    expect(sentTo('guided:editItem')).toHaveLength(0)
    expect(await useGuidedScene.getState().editItem('k-aaaaaaaaaa', 'Mara crosses at dawn.')).toBe(true)
    expect(sentTo('guided:editItem')[0]).toEqual([{ folder: FOLDER, sceneId: 's1', approvalId: 'a-aaaaaaaaaa', itemId: 'k-aaaaaaaaaa', itemRev: 3, value: { kind: 'text', text: 'Mara crosses at dawn.' } }])
    await openWith(approvedView(4, [item({ rev: 3 })]))
    expect(await useGuidedScene.getState().undoItem('k-aaaaaaaaaa')).toBe(true)
    expect(sentTo('guided:undoItem')[0]).toEqual([{ folder: FOLDER, sceneId: 's1', approvalId: 'a-aaaaaaaaaa', itemId: 'k-aaaaaaaaaa', itemRev: 3 }])
    expect(lib.itemNoOp(item({ before: { a: 1 }, after: { a: 1 } }), 'undo')).toBe('This item did not change anything, so there is nothing to undo.')
  })

  it('only saved items can be undone, and only summaries and tracked facts edited', () => {
    expect(lib.itemCanUndo(item())).toBe(true)
    expect(lib.itemCanUndo(item({ status: 'undone' }))).toBe(false)
    expect(lib.itemCanEdit(item({ kind: 'entry' }))).toBe(false)
    expect(lib.itemCanEdit(item({ kind: 'stateEnd' }))).toBe(false)
    expect(lib.itemCanEdit(item({ kind: 'stateAdd' }))).toBe(true)
    expect(lib.itemEdit(item({ kind: 'stateAdd' }), 'at the lighthouse')).toEqual({ kind: 'fact', value: 'at the lighthouse' })
  })

  it('a blocked or damaged record offers only Stop continuity; nothing offers Undo or Edit', () => {
    const blocked = { ...approvedView(), continuity: record([item()], { status: 'blocked' }) }
    const acts = sceneActions(blocked, null)
    expect(acts).toContain('stopContinuity')
    expect(acts).toContain('undoItem')
    const damaged = { ...approvedView(), continuity: null }
    const dacts = sceneActions(damaged, null)
    expect(dacts).toContain('stopContinuity')
    expect(dacts).not.toContain('undoItem')
    expect(dacts).not.toContain('editItem')
    expect(dacts).not.toContain('retryContinuity')
  })

  it('groups the items by step with the steps in order', () => {
    const r = record([item(), item({ id: 'k-bbbbbbbbbb', kind: 'entry' }), item({ id: 'k-cccccccccc', kind: 'stateAdd' })])
    expect(lib.itemsByStep(r).map((s) => [s.step, s.items.length])).toEqual([['summary', 1], ['entries', 1], ['state', 1], ['chapter', 0]])
  })
})

// ---------------------------------------------------------------------------------------------
describe('a scene already written in the Editor', () => {
  it('offers Review the text it has first, then Start questions anyway; the import names the file hash it saw', async () => {
    const v = view({ file: { hash: 'fh9', words: 340, journal: false } })
    expect(sceneActions(v, null)).toEqual(['startQuestions', 'skipQuestions', 'reviewFileText'])
    await openWith(v)
    handlers['guided:importFile'] = () => ok(reviewView())
    expect(await useGuidedScene.getState().reviewFile()).toBe(true)
    expect(sentTo('guided:importFile')[0]).toEqual([{ folder: FOLDER, sceneId: 's1', fileHash: 'fh9' }])
  })

  it('a busy scene offers only Stop', () => {
    expect(sceneActions(reviewView(), job({ status: 'writing' }))).toEqual(['stop'])
  })
})

// ---------------------------------------------------------------------------------------------
describe('contract settled with the engine', () => {
  it('Ask me more from the plan step sends questions/more with the last round as a new round; first only with no round', async () => {
    await openWith(planView())
    handlers['guided:sceneJob'] = () => ok(qView())
    expect(await useGuidedScene.getState().askMoreQuestions()).toBe(true)
    expect(sentTo('guided:sceneJob')[0]).toEqual([
      { folder: FOLDER, sceneId: 's1', kind: 'questions', mode: 'more', submit: { roundId: R1, answers: [{ kind: 'blank' }, { kind: 'blank' }], extra: '', asNewRound: true } }
    ])
    await openWith(view({ index: idx({ rev: 2, step: 'plan', plans: [{ id: P1, at: AT, from: 'ai' }], activePlan: P1 }), plan: planFile() }))
    await useGuidedScene.getState().askMoreQuestions()
    expect(sentTo('guided:sceneJob')[1]).toEqual([{ folder: FOLDER, sceneId: 's1', kind: 'questions', mode: 'first' }])
  })

  it('Retry follows the round submittedFor', async () => {
    const r = round({ submittedAt: AT, answers: [{ kind: 'blank' }, { kind: 'blank' }], submittedFor: 'questions' })
    await openWith(qView(r))
    handlers['guided:sceneJob'] = () => ok(qView(r, 2))
    await useGuidedScene.getState().retryAsk(r.submittedFor ?? 'plan')
    expect(sentTo('guided:sceneJob')[0]).toMatchObject([{ kind: 'questions', mode: 'retry', roundId: R1 }])
  })

  it('Show the full reply asks guided:replyText and keeps the cut flag; a late answer for another scene is dropped', async () => {
    await openWith(approvedView())
    handlers['guided:replyText'] = () => ({ text: 'the whole reply', cut: true })
    expect(await useGuidedScene.getState().showReply('r-aaaaaaaaaa', 'The reply')).toBe(true)
    expect(sentTo('guided:replyText')[0]).toEqual([FOLDER, 's1', 'r-aaaaaaaaaa'])
    expect(useGuidedScene.getState().raw).toEqual({ title: 'The reply', text: 'the whole reply', cut: true })
    useGuidedScene.getState().setRaw(null)
    let release: (v: { text: string; cut: boolean }) => void = () => undefined
    handlers['guided:replyText'] = () => new Promise((res) => (release = res as typeof release))
    const p = useGuidedScene.getState().showReply('r-aaaaaaaaaa', 'The reply')
    useGuidedScene.getState().close()
    release({ text: 'late', cut: false })
    expect(await p).toBe(false)
    expect(useGuidedScene.getState().raw).toBeNull()
  })

  it('a scene with a version or approval counts as written for the chapter lock', async () => {
    const { chapterInfos } = await import('../src/lib/guidedPlan')
    const state = useProject.getState().state!
    expect(chapterInfos(state, null)[0].state).not.toBe('written')
    expect(chapterInfos(state, null, new Set(['s1']))[0].state).toBe('written')
  })

  it('a scenes change from the computer reads the list and the open scene again; other projects are ignored', async () => {
    const { useGuided } = await import('../src/stores/guided')
    await openWith(approvedView())
    useGuided.setState({ folder: FOLDER })
    calls.length = 0
    useGuided.getState().change({ folder: 'C:\\Other', story: null, kind: 'scenes' })
    expect(sentTo('guided:scenes')).toHaveLength(0)
    useGuided.getState().change({ folder: FOLDER, story: null, kind: 'scenes' })
    await vi.waitFor(() => expect(sentTo('guided:scenes')).toHaveLength(1))
    await vi.waitFor(() => expect(sentTo('guided:scene')).toHaveLength(1))
  })

  it('a failed Skip leaves the scene fresh and Skip is offered again', async () => {
    await openWith(view())
    handlers['guided:sceneJob'] = () => ({ ok: false, reason: 'error', error: 'It failed.', view: view() }) as GuidedSceneResult
    expect(await useGuidedScene.getState().skipQuestions()).toBe(false)
    expect(sceneActions(useGuidedScene.getState().view!, null)).toContain('skipQuestions')
  })
})
describe('streaming during a catch-up', () => {
  it('chunks that arrive while guided:versionText is pending are merged by offset: complete, no duplicates', async () => {
    await openWith(view({ index: idx({ step: 'drafting', rev: 3 }), job: job() }))
    useGuidedScene.setState({ live: { versionId: V2, text: 'Hello' } })
    await new Promise((r) => setTimeout(r, 20))
    calls.length = 0
    let release: (v: unknown) => void = () => undefined
    handlers['guided:versionText'] = () => new Promise((res) => (release = res))
    // A gap starts the catch-up (held 5, chunk at 12).
    useGuidedScene.getState().job(job({ stream: { versionId: V2, from: 12, text: ' friend' } }))
    await vi.waitFor(() => expect(sentTo('guided:versionText').length).toBe(1))
    // While it waits: one chunk that overlaps the answer, one that follows it.
    useGuidedScene.getState().job(job({ stream: { versionId: V2, from: 12, text: ' friend' } }))
    useGuidedScene.getState().job(job({ stream: { versionId: V2, from: 19, text: '!' } }))
    release({ text: ' there,', from: 5, length: 12, live: true, textHash: null })
    await vi.waitFor(() => expect(useGuidedScene.getState().live?.text).toBe('Hello there, friend!'))
  })
})
describe('an approved scene is read-only', () => {
  it('offers no review action in any continuity state', () => {
    const review = ['approve', 'saveVersion', 'askForChanges', 'writeAgain', 'backToPlan', 'selectVersion', 'decideChange']
    for (const status of ['saved', 'blocked', 'partial', 'failed', 'running'] as const) {
      const v = { ...approvedView(), continuity: record([item()], { status }) }
      const acts = sceneActions(v, null) as string[]
      for (const a of review) expect(acts, `${status}: ${a}`).not.toContain(a)
    }
    const damaged = sceneActions({ ...approvedView(), continuity: null }, null) as string[]
    for (const a of review) expect(damaged).not.toContain(a)
    // In review they are all there to render.
    const rv = sceneActions(reviewView(), null) as string[]
    for (const a of ['approve', 'saveVersion', 'askForChanges', 'writeAgain', 'backToPlan']) expect(rv).toContain(a)
  })
})