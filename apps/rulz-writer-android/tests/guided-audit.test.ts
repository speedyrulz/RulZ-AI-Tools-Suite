import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { GuidedChaptersProposal, GuidedPlanFile, GuidedRedoProposal, GuidedStory, GuidedJob } from '../src/shared/guided'
import { newSceneIndex, type GuidedSceneIndex, type GuidedSceneJob, type GuidedSceneList, type GuidedScenePlan, type GuidedScenePlanFile, type GuidedSceneSummary, type GuidedSceneView } from '../src/shared/guidedScene'
import type { NovelProjectState } from '../src/shared/novel'

// Regression tests for the guided-writing audit (G1-G10): late answers against newer events, flags cleared by another
// request, and a continuation that runs after the author moved to another scene. A pretend computer answers each
// channel from a table; the tests hold answers back and release them in the order that exposes the bug.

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

const { useGuided } = await import('../src/stores/guided')
const { useGuidedPlan } = await import('../src/stores/guidedPlan')
const { useGuidedScene } = await import('../src/stores/guidedScene')
const { useProject } = await import('../src/stores/project')

const FOLDER = 'C:\\Novels\\Ferry'
const OTHER = 'C:\\Novels\\Other'
const AT = '2026-12-11T10:00:00.000Z'
const P1 = 'p-bbbbbbbbbb'
const V1 = 'v-cccccccccc'
const V2 = 'v-dddddddddd'

const story = (rev: number): GuidedStory => ({
  format: 1,
  rev,
  createdAt: AT,
  setup: { planning: 'chapters', length: 'novel', continuityModelId: null, chapters: null, scenesPerChapter: null, wordsPerScene: null }
})
const planFile = (over: Partial<GuidedPlanFile> = {}): GuidedPlanFile => ({ format: 1, rev: 1, chapters: null, redo: [], scenes: [], check: null, ...over })
const PID = (n: number): string => `g-${String(n).padStart(12, '0')}`
const base = { jobId: 'j1', at: AT, modelId: 'm', note: '', warnings: [] as string[] }
const chaptersProposal = (): GuidedChaptersProposal => ({
  ...base,
  id: PID(1),
  kind: 'chapters',
  chapters: [
    { key: 'cA', sceneKey: 'sA', title: 'Departure', act: 'Act I', summary: 'She leaves.' },
    { key: 'cB', sceneKey: 'sB', title: 'Landfall', act: 'Act II', summary: 'She lands.' }
  ],
  basisChapterIds: []
})
const redoProposal = (id = PID(3)): GuidedRedoProposal => ({
  ...base,
  id,
  kind: 'redo',
  chapterId: 'c1',
  basis: { title: 'The Crossing', act: '', summary: 'Mara crosses.' },
  chapter: { title: 'The Long Crossing', act: 'Act I', summary: 'Mara crosses in a storm.' }
})
const got = (s: GuidedStory | null, plan: GuidedPlanFile | null) => ({ story: s, damaged: null, docs: [], plan, planDamaged: null })

const deferred = <T>(): { promise: Promise<T>; resolve: (v: T) => void } => {
  let resolve: (v: T) => void = () => undefined
  const promise = new Promise<T>((r) => (resolve = r))
  return { promise, resolve }
}
const flush = (): Promise<void> => new Promise((r) => setTimeout(r, 0))
const sentTo = (channel: string): unknown[][] => calls.filter((c) => c.channel === channel).map((c) => c.args)

const gjob = (over: Partial<GuidedJob> = {}): GuidedJob => ({ id: 'gj-1', folder: FOLDER, kind: 'fill', template: 'character', fieldId: null, status: 'writing', text: '', result: null, error: null, warnings: [], startedAt: 1, endedAt: null, ...over })

// Scene fixtures (a short copy of the ones in guided-scene.test.ts).
const summary = (over: Partial<GuidedSceneSummary> = {}): GuidedSceneSummary => ({ sceneId: 's1', step: 'questions', damaged: null, started: true, words: 0, approved: null, changedSinceApproval: false, continuity: null, rev: 1, continuityRev: 0, ...over })
const list = (scenes: Record<string, GuidedSceneSummary> = {}): GuidedSceneList => ({ scenes, next: null, finished: false })
const idx = (sceneId: string, over: Partial<GuidedSceneIndex> = {}): GuidedSceneIndex => ({ ...newSceneIndex(sceneId, 'questions', AT), ...over })
const splan = (): GuidedScenePlan => ({ beats: ['She boards.'], pov: 'mara', present: ['mara'], missingPov: null, missingPresent: [], where: '', mood: '', mustInclude: [], avoid: [], targetWords: 1200, ending: '' })
const splanFile = (): GuidedScenePlanFile => ({ id: P1, at: AT, from: 'ai', jobId: null, modelId: null, roundIds: [], note: '', plan: splan(), basis: [], warnings: [] })
const view = (sceneId: string, over: Partial<GuidedSceneView> = {}, folder = FOLDER): GuidedSceneView => ({
  folder,
  sceneId,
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
const planView = (sceneId = 's1', rev = 2, folder = FOLDER): GuidedSceneView =>
  view(sceneId, { plan: splanFile(), index: idx(sceneId, { rev, step: 'plan', plans: [{ id: P1, at: AT, from: 'ai' }], activePlan: P1 }) }, folder)
const sjob = (over: Partial<GuidedSceneJob> = {}): GuidedSceneJob => ({
  id: 'sj-1',
  folder: FOLDER,
  sceneId: 's1',
  kind: 'draft',
  status: 'writing',
  versionId: V2,
  progress: null,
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
const sceneOf = (id: string) => ({ id, title: id, file: `${id}.md`, beats: 'old beats', summary: '', summaryOf: '', status: 'idea', pov: 'mara', present: ['mara'], sticky: [], targetWords: null })

beforeEach(() => {
  for (const k of Object.keys(handlers)) delete handlers[k]
  calls.length = 0
  useGuided.getState().reset()
  useGuidedScene.getState().reset()
  useGuidedScene.setState({ drafts: {}, notSent: [] })
  useProject.setState({ state: { folder: FOLDER, outline: { format: 1, chapters: [{ id: 'c1', title: 'One', act: '', summary: '', summaryOf: '', scenes: [sceneOf('s1'), sceneOf('s2')] }] }, words: {}, bible: [] } as unknown as NovelProjectState })
})

// ---------------------------------------------------------------------------------------------
describe('G1: guided.ts load() against newer events', () => {
  it('keeps a story a guided:changed event brought while guided:get was on its way', async () => {
    const g = deferred<ReturnType<typeof got>>()
    handlers['guided:get'] = () => g.promise
    handlers['guided:jobs'] = () => []
    handlers['guided:planJobs'] = () => []
    handlers['guided:scenes'] = () => list()
    handlers['guided:sceneJobs'] = () => []
    const loading = useGuided.getState().load(FOLDER)
    await flush()
    useGuided.getState().change({ folder: FOLDER, story: story(5) })
    g.resolve(got(story(1), planFile()))
    await loading
    expect(useGuided.getState().story?.rev).toBe(5)
  })

  it('takes a lower story rev when no event came during the load (the story was made anew while away)', async () => {
    handlers['guided:jobs'] = () => []
    handlers['guided:planJobs'] = () => []
    handlers['guided:scenes'] = () => list()
    handlers['guided:sceneJobs'] = () => []
    handlers['guided:get'] = () => got(story(7), planFile())
    await useGuided.getState().load(FOLDER)
    handlers['guided:get'] = () => got(story(1), planFile())
    await useGuided.getState().load(FOLDER)
    expect(useGuided.getState().story?.rev).toBe(1)
  })

  it('does not show a job that finished during the load as running again', async () => {
    const jobs = deferred<GuidedJob[]>()
    handlers['guided:get'] = () => got(story(1), planFile())
    handlers['guided:jobs'] = () => jobs.promise
    handlers['guided:planJobs'] = () => []
    handlers['guided:scenes'] = () => list()
    handlers['guided:sceneJobs'] = () => []
    const loading = useGuided.getState().load(FOLDER)
    await flush()
    useGuided.getState().job(gjob({ status: 'done', endedAt: 2 }))
    jobs.resolve([gjob({ status: 'writing' })])
    await loading
    expect(useGuided.getState().jobs['gj-1'].status).toBe('done')
  })
})

// ---------------------------------------------------------------------------------------------
describe('G2: the plan is never replaced by an older rev', () => {
  it('an older guided:get answer after a newer guided:planChanged keeps the plan and the edits', () => {
    const s = useGuidedPlan.getState()
    s.applyGet(FOLDER, got(story(1), planFile({ rev: 1, chapters: chaptersProposal() })))
    // A request is sent here; rev 2 comes as an event before its answer.
    const mark = useGuidedPlan.getState().planEventMark()
    useGuidedPlan.getState().setPlan({ folder: FOLDER, plan: planFile({ rev: 2, chapters: chaptersProposal() }), damaged: null })
    useGuidedPlan.getState().editChapters(PID(1), (l) => l.slice(1))
    // The answer of a request sent before rev 2 existed.
    useGuidedPlan.getState().applyGet(FOLDER, got(story(1), planFile({ rev: 1, chapters: null })), mark)
    expect(useGuidedPlan.getState().plan?.rev).toBe(2)
    expect(useGuidedPlan.getState().edits[PID(1)]).toBeDefined()
  })

  it('refreshPlan keeps a plan an event brought while guided:get was on its way', async () => {
    useGuidedPlan.getState().applyGet(FOLDER, got(story(1), planFile({ rev: 1 })))
    const g = deferred<ReturnType<typeof got>>()
    handlers['guided:get'] = () => g.promise
    const refreshing = useGuidedPlan.getState().refreshPlan()
    await flush()
    useGuidedPlan.getState().setPlan({ folder: FOLDER, plan: planFile({ rev: 2, chapters: chaptersProposal() }), damaged: null })
    g.resolve(got(story(1), planFile({ rev: 1 })))
    await refreshing
    expect(useGuidedPlan.getState().plan?.rev).toBe(2)
  })

  it('a lower rev with no event during the request is installed (the plan file was made anew while away)', () => {
    useGuidedPlan.getState().applyGet(FOLDER, got(story(1), planFile({ rev: 7 })))
    const mark = useGuidedPlan.getState().planEventMark()
    useGuidedPlan.getState().applyGet(FOLDER, got(story(1), planFile({ rev: 1 })), mark)
    expect(useGuidedPlan.getState().plan?.rev).toBe(1)
  })

  it('another folder still takes its plan even when the rev is lower', () => {
    useGuidedPlan.getState().applyGet(FOLDER, got(story(1), planFile({ rev: 9 })))
    useGuidedPlan.getState().applyGet(OTHER, got(story(1), planFile({ rev: 1 })))
    expect(useGuidedPlan.getState().folder).toBe(OTHER)
    expect(useGuidedPlan.getState().plan?.rev).toBe(1)
  })

  it('a missing or damaged plan still applies', () => {
    useGuidedPlan.getState().applyGet(FOLDER, got(story(1), planFile({ rev: 9 })))
    useGuidedPlan.getState().setPlan({ folder: FOLDER, plan: null, damaged: 'plan.json does not parse' })
    expect(useGuidedPlan.getState().plan).toBeNull()
    expect(useGuidedPlan.getState().damaged).toBe('plan.json does not parse')
  })
})

// ---------------------------------------------------------------------------------------------
describe('G3: a proposal cannot be edited while its Accept is on its way', () => {
  it('an edit made after Accept was sent is ignored (it would be dropped on success)', async () => {
    useGuidedPlan.getState().applyGet(FOLDER, got(story(1), planFile({ chapters: chaptersProposal() })))
    const d = deferred<unknown>()
    handlers['guided:applyProposal'] = () => d.promise
    handlers['guided:get'] = () => got(story(1), planFile({ rev: 2 }))
    handlers['novel:openProject'] = () => useProject.getState().state
    const accepting = useGuidedPlan.getState().accept(PID(1))
    await flush()
    expect(useGuidedPlan.getState().applying).toBe(PID(1))
    useGuidedPlan.getState().editChapters(PID(1), (l) => l.slice(1))
    expect(useGuidedPlan.getState().edits[PID(1)]).toBeUndefined()
    d.resolve({ ok: true, warnings: [] })
    await accepting
  })
})

// ---------------------------------------------------------------------------------------------
describe('G7: a late request does not clear the flag of the request of the new project', () => {
  it('guidedPlan start(): starting stays on for the new project', async () => {
    useGuidedPlan.getState().applyGet(FOLDER, got(story(1), planFile()))
    const a = deferred<unknown>()
    const b = deferred<unknown>()
    let n = 0
    handlers['guided:planJob'] = () => (++n === 1 ? a.promise : b.promise)
    const first = useGuidedPlan.getState().start({ kind: 'planChapters', folder: FOLDER, count: 5, note: '' })
    await flush()
    useGuidedPlan.getState().reset()
    useGuidedPlan.getState().applyGet(OTHER, got(story(1), planFile()))
    const second = useGuidedPlan.getState().start({ kind: 'planChapters', folder: OTHER, count: 5, note: '' })
    await flush()
    expect(useGuidedPlan.getState().starting).toBe(true)
    a.resolve({ id: 'pj-1', folder: FOLDER, kind: 'planChapters', status: 'writing', warnings: [] })
    await first
    expect(useGuidedPlan.getState().starting).toBe(true)
    b.resolve({ id: 'pj-2', folder: OTHER, kind: 'planChapters', status: 'writing', warnings: [] })
    await second
    expect(useGuidedPlan.getState().starting).toBe(false)
  })

  it('guidedPlan accept(): applying stays on for the new project', async () => {
    useGuidedPlan.getState().applyGet(FOLDER, got(story(1), planFile({ redo: [redoProposal()] })))
    const a = deferred<unknown>()
    const b = deferred<unknown>()
    let n = 0
    handlers['guided:applyProposal'] = () => (++n === 1 ? a.promise : b.promise)
    handlers['guided:get'] = () => got(story(1), planFile())
    handlers['novel:openProject'] = () => useProject.getState().state
    const first = useGuidedPlan.getState().accept(PID(3))
    await flush()
    useGuidedPlan.getState().reset()
    useGuidedPlan.getState().applyGet(OTHER, got(story(1), planFile({ redo: [redoProposal(PID(9))] })))
    const second = useGuidedPlan.getState().accept(PID(9))
    await flush()
    expect(useGuidedPlan.getState().applying).toBe(PID(9))
    a.resolve({ ok: true, warnings: [] })
    await first
    expect(useGuidedPlan.getState().applying).toBe(PID(9))
    b.resolve({ ok: false, reason: 'error', error: 'no' })
    await second
    expect(useGuidedPlan.getState().applying).toBeNull()
  })

  it('guidedScene call(): busy stays on for the new project', async () => {
    const answerA = deferred<unknown>()
    const answerB = deferred<unknown>()
    handlers['guided:scenes'] = () => list({ s1: summary() })
    handlers['guided:sceneJobs'] = () => []
    handlers['guided:scene'] = (folder) => planView('s1', 2, folder as string)
    handlers['guided:versionText'] = () => ({ text: '', from: 0, length: 0, live: false, textHash: 'x' })
    handlers['guided:writeScene'] = (req) => ((req as { folder: string }).folder === FOLDER ? answerA.promise : answerB.promise)
    await useGuidedScene.getState().loadList(FOLDER)
    await useGuidedScene.getState().open('s1')
    const first = useGuidedScene.getState().writeScene()
    await flush()
    expect(useGuidedScene.getState().busy).toBe(true)
    // The author opens another project.
    await useGuidedScene.getState().loadList(OTHER)
    useProject.setState({ state: { ...useProject.getState().state!, folder: OTHER } })
    await useGuidedScene.getState().open('s1')
    const second = useGuidedScene.getState().writeScene()
    await flush()
    expect(sentTo('guided:writeScene')).toHaveLength(2)
    expect(useGuidedScene.getState().busy).toBe(true)
    answerA.resolve({ ok: true, view: planView('s1', 3), job: null, warnings: [] })
    await first
    expect(useGuidedScene.getState().busy).toBe(true)
    answerB.resolve({ ok: true, view: planView('s1', 3, OTHER), job: null, warnings: [] })
    await second
    expect(useGuidedScene.getState().busy).toBe(false)
  })
})

// ---------------------------------------------------------------------------------------------
describe('G5/G6: scene list and job answers against newer events', () => {
  it('G5: a scene list answer does not undo a row an event updated or removed while it was on its way', async () => {
    handlers['guided:sceneJobs'] = () => []
    handlers['guided:scenes'] = () => list({ s1: summary({ rev: 1 }), s2: summary({ sceneId: 's2', rev: 1 }) })
    await useGuidedScene.getState().loadList(FOLDER)
    const d = deferred<GuidedSceneList>()
    handlers['guided:scenes'] = () => d.promise
    const loading = useGuidedScene.getState().loadList(FOLDER)
    await flush()
    useGuidedScene.getState().changed({ folder: FOLDER, sceneId: 's1', summary: summary({ rev: 3, step: 'plan' }) })
    useGuidedScene.getState().changed({ folder: FOLDER, sceneId: 's2', summary: null })
    d.resolve(list({ s1: summary({ rev: 1 }), s2: summary({ sceneId: 's2', rev: 1 }) }))
    await loading
    const rows = useGuidedScene.getState().list!.scenes
    expect(rows.s1.rev).toBe(3)
    expect(rows.s2).toBeUndefined()
  })

  it('G5: an event row with the same rev (the manuscript changed after approval) also wins over the older answer', async () => {
    handlers['guided:sceneJobs'] = () => []
    handlers['guided:scenes'] = () => list({ s1: summary() })
    await useGuidedScene.getState().loadList(FOLDER)
    const d = deferred<GuidedSceneList>()
    handlers['guided:scenes'] = () => d.promise
    const loading = useGuidedScene.getState().loadList(FOLDER)
    await flush()
    useGuidedScene.getState().changed({ folder: FOLDER, sceneId: 's1', summary: summary({ changedSinceApproval: true }) })
    d.resolve(list({ s1: summary() }))
    await loading
    expect(useGuidedScene.getState().list!.scenes.s1.changedSinceApproval).toBe(true)
  })

  it('G6: an older running snapshot from guided:sceneJobs does not undo a job that ended meanwhile', async () => {
    handlers['guided:scenes'] = () => list({ s1: summary() })
    handlers['guided:sceneJobs'] = () => []
    handlers['guided:scene'] = () => planView()
    handlers['guided:versionText'] = () => ({ text: '', from: 0, length: 0, live: false, textHash: 'x' })
    await useGuidedScene.getState().loadList(FOLDER)
    await useGuidedScene.getState().open('s1')
    const jobs = deferred<GuidedSceneJob[]>()
    handlers['guided:sceneJobs'] = () => jobs.promise
    const loading = useGuidedScene.getState().loadList(FOLDER)
    await flush()
    useGuidedScene.getState().job(sjob({ status: 'done', endedAt: 2 }))
    jobs.resolve([sjob({ status: 'writing' })])
    await loading
    await flush()
    expect(useGuidedScene.getState().jobs['sj-1'].status).toBe('done')
  })
})

// ---------------------------------------------------------------------------------------------
describe('G8: two stream catch-ups', () => {
  it('the first scene ending its catch-up does not drop the chunks buffered for the second', async () => {
    const pending: Record<string, ((v: unknown) => void)[]> = { s1: [], s2: [] }
    handlers['guided:scenes'] = () => list({ s1: summary(), s2: summary({ sceneId: 's2' }) })
    handlers['guided:sceneJobs'] = () => []
    handlers['guided:scene'] = (_f, sceneId) => view(sceneId as string, { index: idx(sceneId as string, { rev: 3, step: 'drafting' }), job: sjob({ id: `sj-${sceneId}`, sceneId: sceneId as string, versionId: sceneId === 's1' ? V1 : V2 }) })
    handlers['guided:versionText'] = (_f, sceneId) => new Promise((r) => pending[sceneId as string].push(r))
    await useGuidedScene.getState().loadList(FOLDER)
    await useGuidedScene.getState().open('s1')
    await flush()
    await useGuidedScene.getState().open('s2')
    await flush()
    expect(pending.s2.length).toBeGreaterThan(0)
    // A chunk for the second scene arrives while its catch-up waits.
    useGuidedScene.getState().job(sjob({ id: 'sj-s2', sceneId: 's2', stream: { versionId: V2, from: 5, text: ' world' } }))
    for (const r of pending.s1) r({ text: 'Other', from: 0, length: 5, live: true, textHash: null })
    await flush()
    for (const r of pending.s2) r({ text: 'Hello', from: 0, length: 5, live: true, textHash: null })
    await vi.waitFor(() => expect(useGuidedScene.getState().live?.text).toBe('Hello world'))
  })
})

// ---------------------------------------------------------------------------------------------
describe('G9/G10: continuations after the author moved to another scene', () => {
  it('G9: a finished change job does not open the change sheet of the scene the author moved to', async () => {
    const first = deferred<GuidedSceneView>()
    let reads = 0
    handlers['guided:scenes'] = () => list({ s1: summary(), s2: summary({ sceneId: 's2' }) })
    handlers['guided:sceneJobs'] = () => []
    handlers['guided:dismiss'] = () => undefined
    handlers['guided:versionText'] = () => ({ text: '', from: 0, length: 0, live: false, textHash: 'x' })
    handlers['guided:scene'] = (_f, sceneId) => (sceneId === 's1' && ++reads === 2 ? first.promise : planView(sceneId as string))
    await useGuidedScene.getState().loadList(FOLDER)
    await useGuidedScene.getState().open('s1')
    useGuidedScene.setState({ ownJobs: ['sj-c'] })
    // The change job ends: its scene is read again (held back), and the author moves on.
    useGuidedScene.getState().job(sjob({ id: 'sj-c', kind: 'change', status: 'done', versionId: null, result: { changeId: 'ch-1' }, endedAt: 2 }))
    await flush()
    await useGuidedScene.getState().open('s2')
    first.resolve(planView('s1', 3))
    await flush()
    await flush()
    expect(useGuidedScene.getState().openId).toBe('s2')
    expect(useGuidedScene.getState().changeOpen).toBe(false)
  })

  it('G10: an outline conflict of scene A is not installed on scene B after the project was read again', async () => {
    handlers['guided:scenes'] = () => list({ s1: summary(), s2: summary({ sceneId: 's2' }) })
    handlers['guided:sceneJobs'] = () => []
    handlers['guided:versionText'] = () => ({ text: '', from: 0, length: 0, live: false, textHash: 'x' })
    handlers['guided:scene'] = (_f, sceneId) => planView(sceneId as string)
    const reopen = deferred<unknown>()
    handlers['novel:openProject'] = () => reopen.promise
    handlers['guided:writeScene'] = () => ({ ok: false, reason: 'conflict', cause: 'outline', message: 'The outline changed.', canForce: false, view: planView('s1', 3) })
    await useGuidedScene.getState().loadList(FOLDER)
    await useGuidedScene.getState().open('s1')
    const writing = useGuidedScene.getState().writeScene()
    await vi.waitFor(() => expect(sentTo('novel:openProject')).toHaveLength(1))
    await useGuidedScene.getState().open('s2')
    reopen.resolve(useProject.getState().state)
    await writing
    expect(useGuidedScene.getState().openId).toBe('s2')
    expect(useGuidedScene.getState().outlineConflict).toBeNull()
  })
})
