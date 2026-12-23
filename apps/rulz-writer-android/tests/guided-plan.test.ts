import { beforeEach, describe, expect, it, vi } from 'vitest'
import type {
  GuidedChaptersProposal,
  GuidedPlanFile,
  GuidedPlanJob,
  GuidedPlannedScene,
  GuidedRedoProposal,
  GuidedScenesProposal,
  GuidedStory
} from '../src/shared/guided'
import { GUIDED_PHONE_UPDATE_MESSAGE, guidedChecklist } from '../src/shared/guided'
import { chapterKey, readiness } from '../src/shared/guidedPlan'
import type { NovelChapter, NovelProjectState, NovelScene } from '../src/shared/novel'
import { OUTLINE_CONFLICT_MESSAGE } from '../src/shared/novelOutline'

// The phone's chapter guide (guided writing S2): view logic, Accept requests, story size fields, expect on edits and
// the stores, with a pretend computer (each channel answers from a table the test sets).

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
const { useProject } = await import('../src/stores/project')
const plan = await import('../src/lib/guidedPlan')
const form = await import('../src/lib/guidedForm')
const ops = await import('../src/lib/outlineOps')

const FOLDER = 'C:\\Novels\\Ferry'
const story = (extra: Partial<GuidedStory['setup']> = {}, rev = 1): GuidedStory => ({
  format: 1,
  rev,
  createdAt: '2026-12-11T10:00:00.000Z',
  setup: { planning: 'chapters', length: 'novel', continuityModelId: null, chapters: null, scenesPerChapter: null, wordsPerScene: null, ...extra }
})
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
const entry = (id: string, name: string, kind: 'character' | 'place' | 'lore' | 'other', body = ''): NovelProjectState['bible'][number] => ({ id, name, kind, aliases: [], triggers: [], priority: 50, always: false, body, problems: [] })

const READY_CHAPTERS = [
  chapter('c1', 'The Crossing', [scene('s1', 'Ferry', { beats: 'Mara boards.' }), scene('s2', 'Fog', { beats: 'It rolls in.' })], { summary: 'Mara crosses.' }),
  chapter('c2', 'The Harbour', [scene('s3', 'Scene 1')], { summary: 'She arrives.' })
]
const projectState = (chapters: NovelChapter[], words: Record<string, number> = {}, over: Partial<NovelProjectState> = {}): NovelProjectState =>
  ({
    folder: FOLDER,
    project: { title: 'Ferry', povTense: 'Close third, past' },
    bible: [entry('story-overview', 'Story overview', 'lore', '## Premise\nA ferry pilot loses her ship.\n'), entry('mara', 'Mara', 'character'), entry('ilse', 'Ilse', 'character')],
    style: { path: 'style.md', text: 'Plain prose.', hash: 'sh', meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null },
    outline: { format: 1, chapters },
    words,
    ...over
  }) as unknown as NovelProjectState

const PID = (n: number): string => `g-${String(n).padStart(12, '0')}`
const base = { jobId: 'j1', at: '2026-12-11T10:00:00.000Z', modelId: 'm', note: 'darker', warnings: [] as string[] }
const plannedScene = (key: string, title: string, over: Partial<GuidedPlannedScene> = {}): GuidedPlannedScene => ({ key, title, beats: `${title} beats`, pov: 'mara', present: ['mara'], missingPov: null, missingPresent: [], targetWords: 3750, ...over })
const chaptersProposal = (): GuidedChaptersProposal => ({
  ...base,
  id: PID(1),
  kind: 'chapters',
  chapters: [
    { key: 'cA', sceneKey: 'sA', title: 'Departure', act: 'Act I', summary: 'She leaves.' },
    { key: 'cB', sceneKey: 'sB', title: 'The storm', act: 'Act I', summary: 'It breaks.' },
    { key: 'cC', sceneKey: 'sC', title: 'Landfall', act: 'Act II', summary: 'She lands.' }
  ],
  basisChapterIds: ['c1']
})
const scenesProposal = (over: Partial<GuidedScenesProposal> = {}): GuidedScenesProposal => ({
  ...base,
  id: PID(2),
  kind: 'scenes',
  chapterId: 'c2',
  basis: { sceneIds: ['s3'], chapterKey: chapterKey(READY_CHAPTERS[1]) },
  replace: [],
  scenes: [plannedScene('nA', 'Docking'), plannedScene('nB', 'Customs', { missingPov: 'Oskar', missingPresent: ['Oskar', 'Greta'] })],
  usedPending: [],
  staleBasis: null,
  ...over
})
const redoProposal = (): GuidedRedoProposal => ({
  ...base,
  id: PID(3),
  kind: 'redo',
  chapterId: 'c1',
  basis: { title: 'The Crossing', act: '', summary: 'Mara crosses.' },
  chapter: { title: 'The Long Crossing', act: 'Act I', summary: 'Mara crosses in a storm.' }
})
const planFile = (over: Partial<GuidedPlanFile> = {}): GuidedPlanFile => ({ format: 1, rev: 1, chapters: null, redo: [], scenes: [], check: null, ...over })

const flush = (): Promise<void> => new Promise((r) => setTimeout(r, 0))
const sent = (channel: string): { channel: string; args: unknown[] }[] => calls.filter((c) => c.channel === channel)
const job = (over: Partial<GuidedPlanJob>): GuidedPlanJob => ({
  id: 'p1',
  folder: FOLDER,
  kind: 'planChapters',
  chapterId: null,
  status: 'done',
  text: '',
  progress: null,
  proposalIds: [],
  failed: [],
  error: null,
  warnings: [],
  startedAt: 1,
  endedAt: 2,
  ...over
})

let current: GuidedPlanFile | null = planFile()
const loadGuide = async (chapters = READY_CHAPTERS, s: GuidedStory = story()): Promise<void> => {
  useProject.setState({ state: projectState(chapters) })
  handlers['guided:get'] = () => ({ story: s, damaged: null, docs: [{ entryId: 'mara', template: 'character' }], plan: current, planDamaged: null })
  await useGuided.getState().load(FOLDER)
}

beforeEach(() => {
  calls.length = 0
  for (const k of Object.keys(handlers)) delete handlers[k]
  useGuided.getState().reset()
  current = planFile()
  handlers['guided:jobs'] = () => []
  handlers['guided:planJobs'] = () => []
  handlers['novel:openProject'] = () => projectState(READY_CHAPTERS)
  handlers['guided:dismiss'] = () => undefined
})

describe('phone chapter guide: card edits and Accept requests', () => {
  it('moves, removes and edits cards without changing the original list', () => {
    const list = ['a', 'b', 'c']
    expect(plan.moveItem(list, 0, 1)).toEqual(['b', 'a', 'c'])
    expect(plan.moveItem(list, 0, -1)).toEqual(['a', 'b', 'c'])
    expect(plan.moveItem(list, 2, 1)).toEqual(['a', 'b', 'c'])
    expect(plan.removeItem(list, 1)).toEqual(['a', 'c'])
    expect(plan.patchItem([{ n: 1 }, { n: 2 }], 1, { n: 9 })).toEqual([{ n: 1 }, { n: 9 }])
    expect(plan.togglePresent(['mara'], 'ilse')).toEqual(['mara', 'ilse'])
    expect(plan.togglePresent(['mara', 'ilse'], 'mara')).toEqual(['ilse'])
    expect(list).toEqual(['a', 'b', 'c'])
  })

  it('a Plan chapters Accept sends the edited cards in order, removed ones left out', async () => {
    current = planFile({ chapters: chaptersProposal() })
    await loadGuide()
    const id = PID(1)
    useGuidedPlan.getState().editChapters(id, (l) => plan.moveItem(l, 2, -1)) // Landfall before The storm
    useGuidedPlan.getState().editChapters(id, (l) => plan.removeItem(l, 0)) // drop Departure
    useGuidedPlan.getState().editChapters(id, (l) => plan.patchItem(l, 0, { title: 'Landfall at dusk' }))
    expect(useGuidedPlan.getState().hasEdits()).toBe(true)
    handlers['guided:applyProposal'] = () => ({ ok: true, warnings: [] })
    expect(await useGuidedPlan.getState().accept(id)).toBe(true)
    const req = sent('guided:applyProposal')[0].args[0] as { kind: string; proposalId: string; folder: string; chapters: { key: string; title: string }[] }
    expect(req).toMatchObject({ folder: FOLDER, proposalId: id, kind: 'chapters' })
    expect(req.chapters.map((c) => [c.key, c.title])).toEqual([
      ['cC', 'Landfall at dusk'],
      ['cB', 'The storm']
    ])
    // The plan and the project are read again after an Accept; the edits are forgotten.
    expect(sent('guided:get').length).toBeGreaterThan(1)
    expect(sent('novel:openProject')).toHaveLength(1)
    expect(useGuidedPlan.getState().edits[id]).toBeUndefined()
  })

  it('refuses an empty chapter list before sending, and a blank title', () => {
    expect(plan.chaptersProblem([])).toMatch(/Keep at least one chapter/)
    expect(plan.chaptersProblem([{ key: 'a', sceneKey: 's', title: '  ', act: '', summary: '' }])).toMatch(/needs a title/)
    expect(plan.scenesProblem([])).toMatch(/Keep at least one scene/)
    expect(plan.scenesProblem(Array.from({ length: 13 }, (_, i) => plannedScene(`k${i}`, `S${i}`)))).toMatch(/at most 12/)
    const built = plan.applyRequest(FOLDER, chaptersProposal(), { kind: 'chapters', chapters: [] })
    expect(built).toEqual({ problem: expect.stringMatching(/Keep at least one chapter/) })
  })

  it('a scene list Accept sends the edited scenes, the missing names and force only when asked', () => {
    const proposal = scenesProposal()
    const edited = plan.patchItem(proposal.scenes, 0, { beats: 'Docking, edited.', present: ['mara', 'ilse'] })
    const built = plan.applyRequest(FOLDER, proposal, { kind: 'scenes', scenes: plan.moveItem(edited, 0, 1) })
    const req = (built as { request: { kind: 'scenes'; scenes: GuidedPlannedScene[]; force?: boolean } }).request
    expect(req.scenes.map((s) => s.key)).toEqual(['nB', 'nA'])
    expect(req.scenes[0].missingPresent).toEqual(['Oskar', 'Greta'])
    expect(req.scenes[1]).toMatchObject({ beats: 'Docking, edited.', present: ['mara', 'ilse'] })
    expect(req.force).toBeUndefined()
    const forced = plan.scenesApply(FOLDER, proposal, proposal.scenes, true)
    expect(forced).toMatchObject({ kind: 'scenes', force: true })
  })

  it('a redo Accept sends the proposed text only', () => {
    expect(plan.redoApply(FOLDER, redoProposal())).toEqual({ folder: FOLDER, proposalId: PID(3), kind: 'redo', chapter: { title: 'The Long Crossing', act: 'Act I', summary: 'Mara crosses in a storm.' } })
  })

  it('names the people a scene list uses who are not in the bible, each once', () => {
    expect(plan.missingNames(scenesProposal().scenes[1])).toEqual(['Oskar', 'Greta'])
    expect(plan.missingNames(scenesProposal().scenes[0])).toEqual([])
    expect(plan.characterOptions(projectState([]).bible)).toEqual([
      { id: 'mara', name: 'Mara' },
      { id: 'ilse', name: 'Ilse' }
    ])
  })
})

describe('phone chapter guide: a conflict, gone, reject, try again', () => {
  beforeEach(async () => {
    current = planFile({ scenes: [scenesProposal({ replace: ['s3'] })] })
    await loadGuide()
  })

  it('a conflict keeps the card and offers Replace anyway only when the computer says so', async () => {
    handlers['guided:applyProposal'] = () => ({ ok: false, reason: 'conflict', message: 'The chapter changed.', canForce: true })
    expect(await useGuidedPlan.getState().accept(PID(2))).toBe(false)
    expect(useGuidedPlan.getState().conflicts[PID(2)]).toEqual({ message: 'The chapter changed.', canForce: true })
    expect(useGuidedPlan.getState().plan?.scenes).toHaveLength(1)
    handlers['guided:applyProposal'] = () => ({ ok: true, warnings: ['Skipped one.'] })
    expect(await useGuidedPlan.getState().accept(PID(2), true)).toBe(true)
    expect(sent('guided:applyProposal')[1].args[0]).toMatchObject({ kind: 'scenes', force: true })
    expect(useGuidedPlan.getState().conflicts[PID(2)]).toBeUndefined()
  })

  it('a conflict without canForce stays without the Replace anyway button', async () => {
    handlers['guided:applyProposal'] = () => ({ ok: false, reason: 'conflict', message: 'No.', canForce: false })
    await useGuidedPlan.getState().accept(PID(2))
    expect(useGuidedPlan.getState().conflicts[PID(2)].canForce).toBe(false)
  })

  it('gone (accepted on another screen) reloads the plan', async () => {
    current = planFile()
    handlers['guided:applyProposal'] = () => ({ ok: false, reason: 'gone' })
    expect(await useGuidedPlan.getState().accept(PID(2))).toBe(false)
    expect(useGuidedPlan.getState().plan?.scenes).toEqual([])
  })

  it('Reject drops the proposal on the computer and forgets the edits', async () => {
    useGuidedPlan.getState().editScenes(PID(2), (l) => plan.removeItem(l, 0))
    handlers['guided:dropProposal'] = () => {
      current = planFile()
    }
    await useGuidedPlan.getState().reject(PID(2))
    expect(sent('guided:dropProposal')[0].args).toEqual([FOLDER, PID(2)])
    expect(useGuidedPlan.getState().edits[PID(2)]).toBeUndefined()
    expect(useGuidedPlan.getState().plan?.scenes).toEqual([])
  })

  it('Try again repeats the job with the same count and note', () => {
    const p = scenesProposal({ note: 'more tension' })
    expect(plan.repeatRequest(FOLDER, p)).toEqual({ kind: 'planScenes', folder: FOLDER, chapterId: 'c2', count: 2, note: 'more tension' })
    expect(plan.repeatRequest(FOLDER, chaptersProposal())).toMatchObject({ kind: 'planChapters', count: 3, note: 'darker' })
    expect(plan.repeatRequest(FOLDER, redoProposal())).toMatchObject({ kind: 'redoChapter', chapterId: 'c1', note: 'darker' })
  })

  it('a plan event drops the edits of a proposal that is gone', () => {
    useGuidedPlan.getState().editScenes(PID(2), (l) => plan.removeItem(l, 0))
    expect(useGuidedPlan.getState().hasEdits()).toBe(true)
    useGuidedPlan.getState().setPlan({ folder: FOLDER, plan: planFile(), damaged: null })
    expect(useGuidedPlan.getState().edits).toEqual({})
    expect(useGuidedPlan.getState().hasEdits()).toBe(false)
  })

  it('leaving the project asks while proposal cards have edits', async () => {
    expect(await useGuided.getState().askLeave()).toBe(true)
    useGuidedPlan.getState().editScenes(PID(2), (l) => plan.removeItem(l, 0))
    const asked = useGuided.getState().askLeave()
    expect(useGuided.getState().leaveAsk).not.toBeNull()
    useGuided.getState().answerLeave(false)
    expect(await asked).toBe(false)
  })
})

describe('phone chapter guide: notes on a scene list', () => {
  it('says how many scenes are replaced, a changed chapter and a basis that was not kept', () => {
    const outline = projectState(READY_CHAPTERS).outline
    expect(plan.sceneListNotes(scenesProposal({ replace: ['x', 'y', 'z'] }), outline).replaces).toBe('Replaces 3 planned scenes (they go to the project trash).')
    expect(plan.sceneListNotes(scenesProposal({ replace: ['x'] }), outline).replaces).toBe('Replaces 1 planned scene (they go to the project trash).')
    expect(plan.sceneListNotes(scenesProposal(), outline)).toEqual({ replaces: null, changed: false, stale: null })
    const edited = { ...outline, chapters: [outline.chapters[0], { ...outline.chapters[1], title: 'Renamed' }] }
    expect(plan.sceneListNotes(scenesProposal(), edited).changed).toBe(true)
    expect(plan.sceneListNotes(scenesProposal({ staleBasis: "Chapter 2's scene list it was planned on was not kept." }), outline).stale).toMatch(/Chapter 2/)
  })

  it('chapter actions: nothing is offered for a chapter with written scenes', () => {
    const chapters = [...READY_CHAPTERS, chapter('c3', 'The Quay', [scene('s9', 'Quay', { beats: 'b' })])]
    const infos = plan.chapterInfos({ outline: { format: 1, chapters }, words: { 'manuscript/s9.md': 120 } } as never, planFile({ scenes: [scenesProposal()] }))
    expect(infos.map((i) => i.state)).toEqual(['planned', 'unplanned', 'written'])
    expect(plan.canRedo(infos[2])).toBe(false)
    expect(plan.canPlanScenes(infos[2])).toBe(false)
    expect(plan.canRedo(infos[0])).toBe(true)
    expect(infos[1].pending?.id).toBe(PID(2))
    // Plan all remaining skips written, planned and chapters with a waiting list.
    expect(plan.remainingChapters(infos)).toEqual([])
    const open = plan.chapterInfos({ outline: { format: 1, chapters }, words: {} } as never, null)
    expect(plan.remainingChapters(open).map((i) => i.chapter.id)).toEqual(['c2'])
    expect(plan.removeAsk(infos[2])).toMatch(/120 written words/)
    expect(plan.pendingMessage(0)).toBeNull()
    expect(plan.pendingMessage(1)).toBe('1 proposal waits for your approval.')
    expect(plan.pendingMessage(3)).toBe('3 proposals wait for your approval.')
  })
})

describe('phone chapter guide: jobs', () => {
  beforeEach(async () => {
    await loadGuide()
  })

  it('Plan chapters sends the request and does not start a second job while one runs; Stop sends guided:abort', async () => {
    handlers['guided:planJob'] = () => job({ status: 'queued' })
    handlers['guided:abort'] = () => undefined
    await useGuidedPlan.getState().start(plan.planChaptersRequest(FOLDER, 8, '  end on a cliffhanger '))
    expect(sent('guided:planJob')[0].args[0]).toEqual({ kind: 'planChapters', folder: FOLDER, count: 8, note: 'end on a cliffhanger' })
    expect(await useGuidedPlan.getState().start(plan.planAllRequest(FOLDER, ''))).toBeNull()
    expect(sent('guided:planJob')).toHaveLength(1)
    await useGuidedPlan.getState().abort()
    expect(sent('guided:abort')[0].args).toEqual(['p1'])
  })

  it('shows Chapter 3 of 8 for Plan all remaining, and Stop keeps what was stored', () => {
    expect(plan.planJobTitle(job({ kind: 'planAll', status: 'writing', progress: { done: 2, of: 8, chapterId: 'c3' } }))).toBe('Chapter 3 of 8')
    expect(plan.planJobTitle(job({ kind: 'planAll', status: 'writing', progress: { done: 8, of: 8, chapterId: null } }))).toBe('Chapter 8 of 8')
    expect(plan.planJobTitle(job({ kind: 'planChapters', status: 'queued' }))).toBe('Waiting for the computer…')
    expect(plan.planJobTitle(job({ kind: 'storyCheck', status: 'writing' }))).toBe('Checking your story…')
  })

  it('a finished job loads the plan again and the computer is told to forget it', async () => {
    handlers['guided:planJob'] = () => job({ status: 'writing' })
    await useGuidedPlan.getState().start(plan.planChaptersRequest(FOLDER, 3, ''))
    const before = sent('guided:get').length
    current = planFile({ chapters: chaptersProposal() })
    useGuidedPlan.getState().job(job({ status: 'done', proposalIds: [PID(1)], warnings: ['3 story entries were shortened to fit the context.'] }))
    await flush()
    expect(sent('guided:dismiss')).toHaveLength(1)
    expect(sent('guided:get').length).toBe(before + 1)
    expect(useGuidedPlan.getState().plan?.chapters?.id).toBe(PID(1))
  })

  it('a job of another project is ignored', () => {
    useGuidedPlan.getState().job(job({ folder: 'C:\\Novels\\Other', status: 'writing' }))
    expect(useGuidedPlan.getState().jobs).toEqual({})
  })

  it('Redo needs a note; counts are kept inside the limits', () => {
    expect(plan.redoRequest(FOLDER, 'c1', '   ')).toBeNull()
    expect(plan.redoRequest(FOLDER, 'c1', 'darker')).toEqual({ kind: 'redoChapter', folder: FOLDER, chapterId: 'c1', note: 'darker' })
    expect(plan.planChaptersRequest(FOLDER, 199, '')).toMatchObject({ count: 100 })
    expect(plan.planScenesRequest(FOLDER, 'c1', 0, '')).toMatchObject({ count: 1 })
    expect(plan.planScenesRequest(FOLDER, 'c1', 50, '')).toMatchObject({ count: 12 })
    expect(plan.planAllRequest(FOLDER, 'x'.repeat(5000)).kind).toBe('planAll')
    expect((plan.planAllRequest(FOLDER, 'x'.repeat(5000)) as { note: string }).note).toHaveLength(2000)
  })

  it('the Plan sheets start at the story size', async () => {
    // Desktop 0.58.0's storySize() also gives the story's scene range (exact for every length preset).
    expect(plan.planDefaults(story())).toEqual({ chapters: 20, scenesPerChapter: 2, wordsPerScene: 3750, sceneRange: { min: 2, max: 2 } })
    expect(plan.planDefaults(story({ length: 'short' }))).toEqual({ chapters: 3, scenesPerChapter: 2, wordsPerScene: 1800, sceneRange: { min: 2, max: 2 } })
    expect(plan.planDefaults(story({ length: 'novella', chapters: 12 }))).toEqual({ chapters: 12, scenesPerChapter: 3, wordsPerScene: 2250, sceneRange: { min: 3, max: 3 } })
    expect(plan.planDefaults(null).chapters).toBe(20)
  })
})

describe('phone chapter guide: an older computer and a damaged plan', () => {
  it('an S1 computer (no plan keys in guided:get) shows the update message', async () => {
    handlers['guided:get'] = () => ({ story: story(), damaged: null, docs: [] })
    handlers['guided:planJobs'] = () => {
      throw new Error('That is not available from the phone.')
    }
    useProject.setState({ state: projectState(READY_CHAPTERS) })
    await useGuided.getState().load(FOLDER)
    expect(useGuidedPlan.getState().supported).toBe(false)
    expect(useGuided.getState().unsupported).toBe(false)
    expect(plan.PLAN_UPDATE_MESSAGE).toBe('Update RulZ LLM Suite on the computer to plan chapters.')
    expect(plan.planUnsupported({})).toBe(true)
    expect(plan.planUnsupported({ plan: null, planDamaged: null })).toBe(false)
    expect(plan.planError(new Error('That is not available yet.'))).toBe(plan.PLAN_UPDATE_MESSAGE)
    expect(plan.planError(new Error('Something else.'))).toBe('Something else.')
  })

  it('a refused plan channel on an S1 computer turns the guide off', async () => {
    await loadGuide()
    handlers['guided:planJob'] = () => {
      throw new Error('That is not available from the phone.')
    }
    expect(await useGuidedPlan.getState().start(plan.planChaptersRequest(FOLDER, 3, ''))).toBeNull()
    expect(useGuidedPlan.getState().supported).toBe(false)
  })

  it('a damaged plan.json is shown and planning, Accept and Reject are left to the computer', async () => {
    handlers['guided:get'] = () => ({ story: story(), damaged: null, docs: [], plan: null, planDamaged: 'The plan file is not valid JSON.' })
    useProject.setState({ state: projectState(READY_CHAPTERS) })
    await useGuided.getState().load(FOLDER)
    expect(useGuidedPlan.getState().supported).toBe(true)
    expect(useGuidedPlan.getState().damaged).toBe('The plan file is not valid JSON.')
    expect(useGuidedPlan.getState().plan).toBeNull()
  })
})

describe('phone Ready to write and Fix it', () => {
  it('lists each item with its reason, and Start writing is only possible when ready', async () => {
    await loadGuide([chapter('c1', 'Chapter 1', [scene('s1', 'Scene 1')])])
    const s = useProject.getState().state!
    const g = useGuided.getState()
    const r = readiness({ state: s, docs: g.docs, story: g.story!, plan: useGuidedPlan.getState().plan })
    expect(r.ready).toBe(false)
    expect(r.items.find((i) => i.id === 'chapter')).toMatchObject({ done: false, why: 'There are no chapters yet.' })
    expect(r.start).toEqual({ chapterId: 'c1', sceneId: 's1' })
    expect(guidedChecklist(s, g.docs, g.story, useGuidedPlan.getState().plan).items.find((i) => i.id === 'write')?.status).toBe('missing')
    await loadGuide()
    const ok = readiness({ state: useProject.getState().state!, docs: g.docs, story: story(), plan: null })
    expect(ok.ready).toBe(true)
    expect(ok.start).toEqual({ chapterId: 'c1', sceneId: 's1' })
    expect(guidedChecklist(useProject.getState().state!, g.docs, story(), null).items.find((i) => i.id === 'write')?.status).toBe('ready')
  })

  it('counts a waiting proposal of every kind, never blocking', async () => {
    current = planFile({ chapters: chaptersProposal(), scenes: [scenesProposal()], redo: [redoProposal()] })
    await loadGuide()
    const r = readiness({ state: useProject.getState().state!, docs: [], story: story(), plan: useGuidedPlan.getState().plan })
    expect(r.pendingProposals).toBe(3)
    expect(r.ready).toBe(true)
  })

  it('routes each Fix it and Open target', () => {
    expect(plan.routeFor({ kind: 'wizard', template: 'overview', entryId: 'story-overview', fieldId: 'premise' })).toEqual({ screen: 'overview', fieldId: 'premise' })
    expect(plan.routeFor({ kind: 'wizard', template: 'style', entryId: null, fieldId: 'pov' })).toEqual({ screen: 'style', fieldId: 'pov' })
    expect(plan.routeFor({ kind: 'wizard', template: 'character', entryId: 'mara', fieldId: null })).toEqual({ screen: 'entry', template: 'character', entryId: 'mara', fieldId: null })
    expect(plan.routeFor({ kind: 'wizard', template: 'character', entryId: null, fieldId: null })).toEqual({ screen: 'list', template: 'character' })
    expect(plan.routeFor({ kind: 'list', template: 'character' })).toEqual({ screen: 'list', template: 'character' })
    expect(plan.routeFor({ kind: 'chapter', chapterId: null, action: 'planChapters' })).toEqual({ screen: 'guide', chapterId: null, sceneId: null, action: 'planChapters' })
    expect(plan.routeFor({ kind: 'chapter', chapterId: 'c1', action: 'planScenes' })).toEqual({ screen: 'guide', chapterId: 'c1', sceneId: null, action: 'planScenes' })
    expect(plan.routeFor({ kind: 'scene', chapterId: 'c1', sceneId: 's2' })).toEqual({ screen: 'guide', chapterId: 'c1', sceneId: 's2', action: null })
  })

  it('Fix it opens the right screen and Back returns to Ready to write', async () => {
    await loadGuide()
    handlers['novel:readFile'] = () => ({ path: 'x', text: '---\nname: Story overview\nkind: lore\ntemplate: overview\n---\n\n## Premise\n', hash: 'h', meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null })
    useGuided.getState().showReady()
    expect(await useGuided.getState().openTarget({ kind: 'wizard', template: 'overview', entryId: 'story-overview', fieldId: 'premise' }, 'ready')).toBe(true)
    expect(useGuided.getState().screen).toBe('form')
    expect(useGuided.getState().focusField).toBe('premise')
    useGuided.getState().closeForm()
    expect(useGuided.getState().screen).toBe('ready')
    await useGuided.getState().openTarget({ kind: 'list', template: 'character' }, 'ready')
    expect(useGuided.getState().screen).toBe('list')
    useGuided.getState().closeList()
    expect(useGuided.getState().screen).toBe('ready')
    await useGuided.getState().openTarget({ kind: 'chapter', chapterId: 'c2', action: 'planScenes' }, 'ready')
    expect(useGuided.getState().screen).toBe('guide')
    expect(useGuidedPlan.getState().intent).toEqual({ chapterId: 'c2', sceneId: null, action: 'planScenes' })
  })

  it('Add character opens a new character with the missing name and Back returns to the guide', async () => {
    await loadGuide()
    useGuided.getState().showGuide()
    useGuided.getState().addCharacter('Oskar')
    expect(useGuided.getState().screen).toBe('form')
    expect(useGuided.getState().form).toMatchObject({ name: 'Oskar', template: 'character' })
    useGuided.getState().closeForm()
    expect(useGuided.getState().screen).toBe('guide')
  })

  it('a check result and Clear', async () => {
    current = planFile({ check: { id: PID(9), jobId: 'j9', at: '2026-12-11T10:00:00.000Z', modelId: 'm', warnings: [], findings: [{ kind: 'gap', text: 'Mara has no goal.', where: 'Mara', open: { kind: 'wizard', template: 'character', entryId: 'mara', fieldId: null } }] } })
    await loadGuide()
    expect(useGuidedPlan.getState().plan?.check?.findings).toHaveLength(1)
    expect(plan.findingLabel('gap')).toBe('Gap')
    expect(plan.findingLabel('contradiction')).toBe('Contradiction')
    handlers['guided:clearCheck'] = () => {
      current = planFile()
    }
    await useGuidedPlan.getState().clearCheck()
    expect(sent('guided:clearCheck')[0].args).toEqual([FOLDER])
    expect(useGuidedPlan.getState().plan?.check).toBeNull()
    expect(plan.checkRequest(FOLDER)).toEqual({ kind: 'storyCheck', folder: FOLDER })
  })
})

describe('phone story size fields on the overview form', () => {
  const overview = (s: GuidedStory | null = story()) => form.openForm({ template: 'overview', target: { kind: 'new', template: 'overview', requestId: 'abcdef' }, name: 'Story overview', file: null, project: { title: 'Ferry', povTense: '' }, story: s })

  it('an S1 story (no size keys) shows the length defaults', () => {
    const s1 = { format: 1, rev: 0, createdAt: '', setup: { planning: 'chapters', length: 'novella', continuityModelId: null } } as unknown as GuidedStory
    const f = overview(s1)
    expect(f.setup).toMatchObject({ chapters: null, scenesPerChapter: null, wordsPerScene: null })
    expect(form.sizeShown(f, 'chapters')).toBe('8')
    expect(form.sizeShown(f, 'scenesPerChapter')).toBe('3')
    expect(form.sizeShown(f, 'wordsPerScene')).toBe('2250')
    expect(form.isFormDirty(f)).toBe(false)
  })

  it('picking a length fills the three numbers with its defaults and saves them as null', () => {
    let f = overview(story({ chapters: 12, wordsPerScene: 2000 }))
    expect(form.sizeShown(f, 'chapters')).toBe('12')
    f = form.pickLength(f, 'short')
    expect(form.sizeShown(f, 'chapters')).toBe('3')
    expect(form.sizeShown(f, 'scenesPerChapter')).toBe('2')
    expect(form.sizeShown(f, 'wordsPerScene')).toBe('1800')
    const req = form.buildSaveRequest(FOLDER, f)
    expect(req.setupPatch).toEqual({ length: 'short', chapters: null, wordsPerScene: null })
    expect(req.rev).toBe(1)
  })

  it('an edited number is saved as that number and kept when other fields are saved', () => {
    let f = overview()
    f = form.setSizeText(f, 'chapters', '12')
    expect(form.buildSaveRequest(FOLDER, f).setupPatch).toEqual({ chapters: 12 })
    expect(form.isFormDirty(f)).toBe(true)
    // Saved: the number is what the form is based on, and another field's Save does not send it again.
    f = { ...f, setupBefore: { ...f.setup! } }
    f = { ...f, values: { ...f.values, genre: 'Mystery' } }
    expect(form.buildSaveRequest(FOLDER, f).setupPatch).toBeUndefined()
    expect(form.sizeShown(f, 'chapters')).toBe('12')
  })

  it('Use default goes back to null', () => {
    let f = overview(story({ chapters: 12 }))
    f = form.useDefaultSize(f, 'chapters')
    expect(f.setup!.chapters).toBeNull()
    expect(form.sizeShown(f, 'chapters')).toBe('20')
    expect(form.buildSaveRequest(FOLDER, f).setupPatch).toEqual({ chapters: null })
  })

  it('refuses a value out of range or not a whole number before Save, and names the limits', () => {
    const cases: [Parameters<typeof form.setSizeText>[1], string, string][] = [
      ['chapters', '101', 'Chapters must be a whole number from 1 to 100.'],
      ['chapters', '0', 'Chapters must be a whole number from 1 to 100.'],
      ['chapters', '2.5', 'Chapters must be a whole number from 1 to 100.'],
      ['chapters', '', 'Chapters must be a whole number from 1 to 100.'],
      ['scenesPerChapter', '13', 'Scenes per chapter must be a whole number from 1 to 12.'],
      ['wordsPerScene', '299', 'Words per scene must be a whole number from 300 to 10,000.'],
      ['wordsPerScene', 'lots', 'Words per scene must be a whole number from 300 to 10,000.']
    ]
    for (const [key, text, message] of cases) {
      const f = form.setSizeText(overview(), key, text)
      expect(form.saveRefusal(f)).toBe(message)
    }
    expect(form.saveRefusal(form.setSizeText(overview(), 'wordsPerScene', '10000'))).toBeNull()
    expect(form.saveRefusal(form.setSizeText(overview(), 'wordsPerScene', '300'))).toBeNull()
    // A typo fixed again goes through.
    let f = form.setSizeText(overview(), 'chapters', '4x')
    expect(form.saveRefusal(f)).toMatch(/Chapters must be/)
    f = form.setSizeText(f, 'chapters', '4')
    expect(form.saveRefusal(f)).toBeNull()
    expect(f.sizeText).toEqual({})
  })

  it('warns about long scenes above 6,000 words only', () => {
    expect(form.longScenes(form.setSizeText(overview(), 'wordsPerScene', '6000'))).toBe(false)
    expect(form.longScenes(form.setSizeText(overview(), 'wordsPerScene', '6001'))).toBe(true)
    expect(form.LONG_SCENE_NOTE).toBe('Long scenes need a model with a large context for continuity.')
  })

  it('the store: Save sends the three keys with the rev, and a stale rev keeps the typed numbers', async () => {
    useProject.setState({ state: projectState(READY_CHAPTERS) })
    handlers['guided:get'] = () => ({ story: story(), damaged: null, docs: [], plan: planFile(), planDamaged: null })
    handlers['novel:readFile'] = () => ({ path: 'x', text: '---\nname: Story overview\nkind: lore\ntemplate: overview\n---\n\n## Premise\nA tale.\n', hash: 'o1', meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null })
    await useGuided.getState().load(FOLDER)
    await useGuided.getState().openEntry('story-overview', 'overview')
    useGuided.getState().setLength('novella')
    useGuided.getState().setSize('wordsPerScene', '2000')
    handlers['guided:saveDoc'] = () => ({ ok: false, reason: 'stale', message: 'This guided story was changed on another screen. It has been reloaded.' })
    handlers['guided:get'] = () => ({ story: story({}, 5), damaged: null, docs: [], plan: planFile(), planDamaged: null })
    expect(await useGuided.getState().save()).toBe(false)
    expect(sent('guided:saveDoc')[0].args[0]).toMatchObject({ setupPatch: { length: 'novella', wordsPerScene: 2000 }, rev: 1 })
    const f = useGuided.getState().form!
    expect(f.rev).toBe(5)
    expect(f.setup).toMatchObject({ length: 'novella', wordsPerScene: 2000 })
    handlers['guided:saveDoc'] = () => ({ ok: true, hash: 'o2', entryId: 'story-overview', rev: 6 })
    expect(await useGuided.getState().save()).toBe(true)
    expect(useGuided.getState().form!.setupBefore).toMatchObject({ length: 'novella', wordsPerScene: 2000 })
    // Nothing typed is sent again.
    expect(form.buildSaveRequest(FOLDER, useGuided.getState().form!).setupPatch).toBeUndefined()
    // An invalid number is not sent at all.
    useGuided.getState().setSize('chapters', '199')
    const before = sent('guided:saveDoc').length
    expect(await useGuided.getState().save()).toBe(false)
    expect(sent('guided:saveDoc')).toHaveLength(before)
    expect(useGuided.getState().formError).toBe('Chapters must be a whole number from 1 to 100.')
  })
})

describe('phone outline edits carry expect', () => {
  it('a title or beats edit expects the value shown when editing began', () => {
    expect(ops.renameSceneEdit('s1', ' Harbour ', 'Ferry')).toEqual({
      ops: [{ op: 'setScene', sceneId: 's1', field: 'title', value: 'Harbour' }],
      expect: [{ scene: 's1', field: 'title', value: 'Ferry' }]
    })
    expect(ops.renameChapterEdit('c1', 'Crossing', 'One')).toEqual({
      ops: [{ op: 'setChapter', chapterId: 'c1', field: 'title', value: 'Crossing' }],
      expect: [{ chapter: 'c1', field: 'title', value: 'One' }]
    })
    expect(ops.setBeatsEdit('s1', 'New beats', 'Old beats')).toEqual({
      ops: [{ op: 'setScene', sceneId: 's1', field: 'beats', value: 'New beats' }],
      expect: [{ scene: 's1', field: 'beats', value: 'Old beats' }]
    })
    // An empty title gets the placeholder the rename ops use; no change, no ops.
    expect(ops.renameSceneEdit('s1', '   ', 'Ferry').ops[0]).toMatchObject({ value: 'Untitled scene' })
    expect(ops.renameSceneEdit('s1', 'Ferry', 'Ferry')).toEqual({ ops: [], expect: [] })
    expect(ops.setBeatsEdit('s1', 'same', 'same').ops).toEqual([])
  })

  it('only the changed fields of a scene are sent, each with its own start value', () => {
    const base = { title: 'Ferry', beats: 'B', pov: null, present: ['mara'], targetWords: null }
    const edit = ops.sceneEdit('s1', base, { ...base, pov: 'mara', present: ['mara', 'ilse'], targetWords: 2000 })
    expect(edit.ops.map((o) => (o as { field: string }).field)).toEqual(['pov', 'present', 'targetWords'])
    expect(edit.expect).toEqual([
      { scene: 's1', field: 'pov', value: null },
      { scene: 's1', field: 'present', value: ['mara'] },
      { scene: 's1', field: 'targetWords', value: null }
    ])
    // Use mine: the same fields, expected to start from what is there now; untouched fields are not sent.
    const mine = ops.sceneEdit('s1', base, { ...base, beats: 'Mine' }, { ...base, beats: 'Theirs', title: 'Changed elsewhere' })
    expect(mine.ops).toEqual([{ op: 'setScene', sceneId: 's1', field: 'beats', value: 'Mine' }])
    expect(mine.expect).toEqual([{ scene: 's1', field: 'beats', value: 'Theirs' }])
  })

  it('a chapter edit sends title, act and synopsis that changed', () => {
    const base = { title: 'One', act: '', summary: 'S' }
    const edit = ops.chapterEdit('c1', base, { title: 'One', act: 'Act I', summary: 'S2' })
    expect(edit.ops.map((o) => (o as { field: string }).field)).toEqual(['act', 'summary'])
    expect(edit.expect).toEqual([
      { chapter: 'c1', field: 'act', value: '' },
      { chapter: 'c1', field: 'summary', value: 'S' }
    ])
  })

  it('the project store sends expect with the patch, reads the project again on a conflict and does not toast', async () => {
    useProject.setState({ state: projectState(READY_CHAPTERS) })
    handlers['novel:outlinePatch'] = () => projectState(READY_CHAPTERS)
    const edit = ops.setBeatsEdit('s1', 'New', 'Old')
    expect(await useProject.getState().patchOutlineChecked(edit.ops, edit.expect)).toBe('ok')
    expect(sent('novel:outlinePatch')[0].args).toEqual([FOLDER, edit.ops, edit.expect])
    handlers['novel:outlinePatch'] = () => {
      throw new Error(`${OUTLINE_CONFLICT_MESSAGE} The beats of "Ferry" changed.`)
    }
    expect(await useProject.getState().patchOutlineChecked(edit.ops, edit.expect)).toBe('conflict')
    expect(sent('novel:openProject')).toHaveLength(1)
    handlers['novel:outlinePatch'] = () => {
      throw new Error('Disk full.')
    }
    expect(await useProject.getState().patchOutlineChecked(edit.ops, edit.expect)).toBe('error')
    // Without expectations the call is the one older computers know.
    handlers['novel:outlinePatch'] = () => projectState(READY_CHAPTERS)
    await useProject.getState().patchOutline([{ op: 'setScene', sceneId: 's1', field: 'title', value: 'X' }])
    expect(sent('novel:outlinePatch').at(-1)!.args).toHaveLength(2)
  })
})

describe('a story change from another screen on a dirty form', () => {
  it('takes the fresh value for every key the author did not change, and keeps the ones they did', async () => {
    useProject.setState({ state: projectState(READY_CHAPTERS) })
    handlers['guided:get'] = () => ({ story: story(), damaged: null, docs: [], plan: planFile(), planDamaged: null })
    handlers['novel:readFile'] = () => ({ path: 'x', text: '---\nname: Story overview\nkind: lore\ntemplate: overview\n---\n\n## Premise\nA tale.\n', hash: 'o1', meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null })
    await useGuided.getState().load(FOLDER)
    await useGuided.getState().openEntry('story-overview', 'overview')
    useGuided.getState().setSize('wordsPerScene', '2000') // the author's own change
    // The computer sets Chapters 30 on another screen.
    useGuided.getState().change({ folder: FOLDER, story: story({ chapters: 30 }, 4) })
    const f = useGuided.getState().form!
    expect(f.setup).toMatchObject({ chapters: 30, wordsPerScene: 2000 })
    expect(f.setupBefore).toMatchObject({ chapters: 30, wordsPerScene: null })
    expect(f.rev).toBe(4)
    // The next Save sends only what the author changed: chapters is not reverted to null.
    expect(form.buildSaveRequest(FOLDER, f).setupPatch).toEqual({ wordsPerScene: 2000 })
  })

  it('the plan sheet count text is clamped only when asked for', () => {
    expect(plan.planChaptersRequest(FOLDER, 30, '')).toMatchObject({ count: 30 })
    expect(plan.planChaptersRequest(FOLDER, 130, '')).toMatchObject({ count: 100 })
  })
})

describe('late answers after the project changed', () => {
  const later = <T>(): { promise: Promise<T>; resolve: (v: T) => void } => {
    let resolve!: (v: T) => void
    const promise = new Promise<T>((r) => (resolve = r))
    return { promise, resolve }
  }

  it('a conflict reload of project A that resolves after B was opened leaves B alone, with no toast', async () => {
    const { toast } = await import('sonner')
    vi.mocked(toast.error).mockClear()
    const A = projectState(READY_CHAPTERS, {}, { folder: 'C:\\Novels\\A' } as never)
    const B = projectState([chapter('b1', 'Other', [scene('bs', 'Only')])], {}, { folder: 'C:\\Novels\\B' } as never)
    useProject.setState({ state: A })
    const slowA = later<NovelProjectState>()
    handlers['novel:closeProject'] = () => undefined
    handlers['novel:openProject'] = (folder) => (folder === 'C:\\Novels\\A' ? slowA.promise : B)
    const reload = useProject.getState().reopen() // what a conflict starts
    expect(await useProject.getState().open('C:\\Novels\\B')).toBe(true)
    expect(useProject.getState().state?.folder).toBe('C:\\Novels\\B')
    slowA.resolve(A)
    await reload
    expect(useProject.getState().state?.folder).toBe('C:\\Novels\\B')
    expect(toast.error).not.toHaveBeenCalled()
  })

  it('an older guided:get answer arriving after a newer one is ignored', async () => {
    current = planFile({ chapters: chaptersProposal() })
    await loadGuide()
    const older = later<unknown>()
    const answers = [older.promise, Promise.resolve({ story: story(), damaged: null, docs: [], plan: planFile(), planDamaged: null })]
    handlers['guided:get'] = () => answers.shift()
    const first = useGuidedPlan.getState().refreshPlan()
    const second = useGuidedPlan.getState().refreshPlan()
    await second
    expect(useGuidedPlan.getState().plan?.chapters).toBeNull()
    older.resolve({ story: story(), damaged: null, docs: [], plan: planFile({ chapters: chaptersProposal() }), planDamaged: null })
    await first
    expect(useGuidedPlan.getState().plan?.chapters).toBeNull()
  })
})

describe('guided checklist on the phone', () => {
  it('Chapter guide and Write are never "later" any more', () => {
    const list = guidedChecklist(projectState([]), [], story(), null)
    expect(list.items.map((i) => i.status)).not.toContain('later')
    expect(list.items.find((i) => i.id === 'chapterGuide')?.status).toBe('missing')
    expect(GUIDED_PHONE_UPDATE_MESSAGE).toMatch(/Update RulZ LLM Suite/)
  })
})
