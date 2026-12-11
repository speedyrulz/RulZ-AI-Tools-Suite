import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { GuidedPlanFile, GuidedScenesProposal, GuidedStory } from '../src/shared/guided'
import { GUIDED_CHAPTER_GONE_MESSAGE, GUIDED_PHONE_UPDATE_MESSAGE, GUIDED_SCENE_RANGE_MESSAGE } from '../src/shared/guided'
import { chapterSceneRange, sceneRangeLabel } from '../src/shared/guidedPlan'

// Scene ranges per chapter on the phone (0.58.0): the story size form, the chapter's range, the Plan requests, Try
// again, and an older computer (no `sceneRanges` in guided:get) that is never sent the new keys or channel.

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
const { toast } = await import('sonner')

const FOLDER = 'C:\\Novels\\Ferry'
const story = (extra: Partial<GuidedStory['setup']> = {}, rev = 1): GuidedStory => ({
  format: 1,
  rev,
  createdAt: '2026-12-11T10:00:00.000Z',
  setup: { planning: 'chapters', length: 'novel', continuityModelId: null, chapters: null, scenesPerChapter: null, wordsPerScene: null, ...extra }
})
const planFile = (over: Partial<GuidedPlanFile> = {}): GuidedPlanFile => ({ format: 1, rev: 1, chapters: null, redo: [], scenes: [], check: null, ...over })
const sent = (channel: string): { channel: string; args: unknown[] }[] => calls.filter((c) => c.channel === channel)

const scenesProposal = (over: Partial<GuidedScenesProposal> = {}): GuidedScenesProposal =>
  ({
    jobId: 'j1',
    at: '2026-12-11T10:00:00.000Z',
    modelId: 'm',
    note: 'more tension',
    warnings: [],
    id: 'g-000000000002',
    kind: 'scenes',
    chapterId: 'c2',
    basis: { sceneIds: ['s3'], chapterKey: 'k' },
    replace: [],
    scenes: [
      { key: 'a', title: 'A', beats: 'b', pov: null, present: [], missingPov: null, missingPresent: [], targetWords: 3000 },
      { key: 'b', title: 'B', beats: 'b', pov: null, present: [], missingPov: null, missingPresent: [], targetWords: 3000 },
      { key: 'c', title: 'C', beats: 'b', pov: null, present: [], missingPov: null, missingPresent: [], targetWords: 3000 }
    ],
    usedPending: [],
    staleBasis: null,
    ...over
  }) as GuidedScenesProposal

const overview = (s: GuidedStory, sceneRanges: boolean) =>
  form.openForm({ template: 'overview', target: { kind: 'new', template: 'overview', requestId: 'abcdef' }, name: 'Story overview', file: null, project: { title: 'Ferry', povTense: '' }, story: s, sceneRanges })

beforeEach(() => {
  calls.length = 0
  for (const k of Object.keys(handlers)) delete handlers[k]
  useGuided.getState().reset()
  vi.mocked(toast.error).mockClear()
  handlers['guided:jobs'] = () => []
  handlers['guided:planJobs'] = () => []
  handlers['novel:openProject'] = () => useProject.getState().state
})

const load = async (sceneRanges: boolean, s: GuidedStory = story(), p: GuidedPlanFile = planFile()): Promise<void> => {
  useProject.setState({ state: { folder: FOLDER, project: { title: 'Ferry', povTense: '' }, bible: [], outline: { format: 1, chapters: [] }, words: {} } as never })
  handlers['guided:get'] = () => ({ story: s, damaged: null, docs: [], plan: p, planDamaged: null, ...(sceneRanges ? { sceneRanges: true } : {}) })
  await useGuided.getState().load(FOLDER)
}

describe('scene ranges: the capability', () => {
  it('guided:get with sceneRanges turns the range controls on; without it they stay off', async () => {
    await load(true)
    expect(useGuidedPlan.getState().sceneRanges).toBe(true)
    await load(false)
    expect(useGuidedPlan.getState().sceneRanges).toBe(false)
  })
})

describe('scene ranges: the story size form', () => {
  it('shows a stored range as From and To, an exact count as From only, and nothing for the length default', () => {
    expect(form.sceneShown(overview(story({ sceneRange: { min: 3, max: 6 } }), true))).toEqual({ from: '3', to: '6' })
    expect(form.sceneShown(overview(story({ scenesPerChapter: 4 }), true))).toEqual({ from: '4', to: '' })
    expect(form.sceneShown(overview(story(), true))).toEqual({ from: '', to: '' })
    expect(form.isFormDirty(overview(story({ sceneRange: { min: 3, max: 6 }, scenesPerChapter: 3 }), true))).toBe(false)
  })

  it('both fields filled saves sceneRange only, never scenesPerChapter', () => {
    let f = overview(story(), true)
    f = form.setSceneText(f, 'from', '3')
    f = form.setSceneText(f, 'to', '6')
    const req = form.buildSaveRequest(FOLDER, f)
    expect(req.setupPatch).toEqual({ sceneRange: { min: 3, max: 6 } })
    expect(req.setupPatch).not.toHaveProperty('scenesPerChapter')
    expect(form.isFormDirty(f)).toBe(true)
    expect(form.saveRefusal(f)).toBeNull()
  })

  it('one field filled is that exact count', () => {
    let f = form.setSceneText(overview(story(), true), 'to', '5')
    expect(form.buildSaveRequest(FOLDER, f).setupPatch).toEqual({ sceneRange: { min: 5, max: 5 } })
    f = form.setSceneText(overview(story(), true), 'from', '2')
    expect(form.buildSaveRequest(FOLDER, f).setupPatch).toEqual({ sceneRange: { min: 2, max: 2 } })
  })

  it('both empty after a stored range saves null (the length default)', () => {
    let f = overview(story({ sceneRange: { min: 3, max: 6 } }), true)
    f = form.setSceneText(form.setSceneText(f, 'from', ''), 'to', '')
    expect(form.buildSaveRequest(FOLDER, f).setupPatch).toEqual({ sceneRange: null })
    expect(form.buildSaveRequest(FOLDER, form.useDefaultScenes(overview(story({ sceneRange: { min: 3, max: 6 } }), true))).setupPatch).toEqual({ sceneRange: null })
  })

  it('an unchanged range is not sent again, and other fields keep working', () => {
    let f = overview(story({ sceneRange: { min: 3, max: 6 } }), true)
    expect(form.buildSaveRequest(FOLDER, f).setupPatch).toBeUndefined()
    f = form.setSizeText(f, 'chapters', '12')
    expect(form.buildSaveRequest(FOLDER, f).setupPatch).toEqual({ chapters: 12 })
    // Typing the same numbers again is no change.
    f = form.setSceneText(form.setSceneText(overview(story({ sceneRange: { min: 3, max: 6 } }), true), 'from', '3'), 'to', '6')
    expect(form.buildSaveRequest(FOLDER, f).setupPatch).toBeUndefined()
  })

  it('refuses out-of-range, backwards and non-numbers with the pair sentence, and Save is blocked', () => {
    for (const [from, to] of [['0', '3'], ['3', '13'], ['6', '3'], ['x', ''], ['2.5', '4']]) {
      const f = form.setSceneText(form.setSceneText(overview(story(), true), 'from', from), 'to', to)
      expect(form.sceneProblem(f)).toBe(GUIDED_SCENE_RANGE_MESSAGE)
      expect(form.saveRefusal(f)).toBe(GUIDED_SCENE_RANGE_MESSAGE)
      expect(form.isFormDirty(f)).toBe(true)
    }
    // Fixed again: it goes through.
    let f = form.setSceneText(overview(story(), true), 'from', '13')
    f = form.setSceneText(f, 'from', '4')
    expect(form.saveRefusal(f)).toBeNull()
  })

  it('picking a length clears the range and saves null', () => {
    let f = overview(story({ sceneRange: { min: 3, max: 6 } }), true)
    f = form.pickLength(f, 'short')
    expect(form.sceneShown(f)).toEqual({ from: '', to: '' })
    expect(form.buildSaveRequest(FOLDER, f).setupPatch).toEqual({ length: 'short', sceneRange: null })
  })

  it('an older computer keeps the single number and never gets sceneRange', () => {
    let f = overview(story({ sceneRange: { min: 3, max: 6 }, scenesPerChapter: 3 }), false)
    f = form.setSizeText(f, 'scenesPerChapter', '5')
    const patch = form.buildSaveRequest(FOLDER, f).setupPatch!
    expect(patch).toEqual({ scenesPerChapter: 5 })
    expect(patch).not.toHaveProperty('sceneRange')
    expect(form.saveRefusal(form.setSizeText(overview(story(), false), 'scenesPerChapter', '13'))).toBe('Scenes per chapter must be a whole number from 1 to 12.')
    // A pair typed by mistake on an old-mode form changes nothing.
    expect(form.buildSaveRequest(FOLDER, form.pickLength(overview(story({ scenesPerChapter: 4 }), false), 'short')).setupPatch).toEqual({ length: 'short', scenesPerChapter: null })
  })

  it('the store: the form is in range mode only when the computer said so, and Save sends sceneRange', async () => {
    await load(true)
    handlers['novel:readFile'] = () => ({ path: 'x', text: '---\nname: Story overview\nkind: lore\ntemplate: overview\n---\n\n## Premise\nA tale.\n', hash: 'o1', meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null })
    await useGuided.getState().openEntry('story-overview', 'overview')
    expect(useGuided.getState().form!.sceneRanges).toBe(true)
    useGuided.getState().setScene('from', '2')
    useGuided.getState().setScene('to', '4')
    handlers['guided:saveDoc'] = () => ({ ok: true, hash: 'o2', entryId: 'story-overview', rev: 2 })
    handlers['guided:get'] = () => ({ story: story({ sceneRange: { min: 2, max: 4 } }, 2), damaged: null, docs: [], plan: planFile(), planDamaged: null, sceneRanges: true })
    expect(await useGuided.getState().save()).toBe(true)
    expect(sent('guided:saveDoc')[0].args[0]).toMatchObject({ setupPatch: { sceneRange: { min: 2, max: 4 } }, rev: 1 })
    expect(form.buildSaveRequest(FOLDER, useGuided.getState().form!).setupPatch).toBeUndefined()

    await load(false)
    await useGuided.getState().openEntry('story-overview', 'overview')
    expect(useGuided.getState().form!.sceneRanges).toBe(false)
  })

  it('a range changed on another screen shows in a form the author has not touched, and the author’s own typing stays', async () => {
    await load(true)
    handlers['novel:readFile'] = () => ({ path: 'x', text: '---\nname: Story overview\nkind: lore\ntemplate: overview\n---\n\n## Premise\nA tale.\n', hash: 'o1', meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null })
    await useGuided.getState().openEntry('story-overview', 'overview')
    useGuided.getState().change({ folder: FOLDER, story: story({ sceneRange: { min: 2, max: 5 } }, 3) })
    expect(form.sceneShown(useGuided.getState().form!)).toEqual({ from: '2', to: '5' })
    useGuided.getState().setScene('from', '1')
    useGuided.getState().change({ folder: FOLDER, story: story({ sceneRange: { min: 3, max: 6 } }, 4) })
    expect(form.sceneShown(useGuided.getState().form!).from).toBe('1')
  })
})

describe('scene ranges: review fixes', () => {
  const openOverview = async (s: GuidedStory): Promise<void> => {
    await load(true, s)
    handlers['novel:readFile'] = () => ({ path: 'x', text: '---\nname: Story overview\nkind: lore\ntemplate: overview\n---\n\n## Premise\nA tale.\n', hash: 'o1', meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null })
    await useGuided.getState().openEntry('story-overview', 'overview')
  }

  it('a re-typed but equal range is not the author’s change: the other screen’s range wins', async () => {
    await openOverview(story({ sceneRange: { min: 3, max: 6 } }))
    useGuided.getState().setScene('from', '')
    useGuided.getState().setScene('from', '3')
    useGuided.getState().change({ folder: FOLDER, story: story({ sceneRange: { min: 2, max: 5 } }, 3) })
    const f = useGuided.getState().form!
    expect(f.setup!.sceneRange).toEqual({ min: 2, max: 5 })
    expect(form.sceneShown(f)).toEqual({ from: '2', to: '5' })
    expect(form.buildSaveRequest(FOLDER, f).setupPatch).toBeUndefined()
    expect(form.isFormDirty(f)).toBe(false)
  })

  it('a reply with an older plan after a newer plan event is ignored; an equal or newer one is installed', async () => {
    await load(true, story(), planFile({ rev: 5 }))
    handlers['guided:setChapterScenes'] = () => ({ plan: planFile({ rev: 3, chapterScenes: { c1: { min: 1, max: 2 } } }) })
    expect(await useGuidedPlan.getState().setChapterScenes('c1', { min: 1, max: 2 })).toBe(true)
    expect(useGuidedPlan.getState().plan?.rev).toBe(5)
    expect(useGuidedPlan.getState().plan?.chapterScenes).toBeUndefined()
    handlers['guided:setChapterScenes'] = () => ({ plan: planFile({ rev: 5, chapterScenes: { c1: { min: 1, max: 2 } } }) })
    await useGuidedPlan.getState().setChapterScenes('c1', { min: 1, max: 2 })
    expect(useGuidedPlan.getState().plan?.chapterScenes).toEqual({ c1: { min: 1, max: 2 } })
  })

  it('a range-mode form is not sent to a computer that no longer has scene ranges', async () => {
    await openOverview(story())
    useGuided.getState().setScene('from', '2')
    useGuided.getState().setScene('to', '4')
    useGuidedPlan.setState({ sceneRanges: false })
    handlers['guided:saveDoc'] = () => ({ ok: true, hash: 'o2', entryId: 'story-overview', rev: 2 })
    expect(await useGuided.getState().save()).toBe(false)
    expect(sent('guided:saveDoc')).toHaveLength(0)
    expect(useGuided.getState().formError).toBe(GUIDED_PHONE_UPDATE_MESSAGE)
  })

  it('no scenes line while the plan is damaged or missing', () => {
    const s = story()
    expect(plan.chapterRangeView(true, planFile(), null, s, 'c1')).toMatchObject({ own: false })
    expect(plan.chapterRangeView(true, planFile({ chapterScenes: { c1: { min: 2, max: 4 } } }), null, s, 'c1')).toMatchObject({ own: true })
    expect(plan.chapterRangeView(true, null, null, s, 'c1')).toBeNull()
    expect(plan.chapterRangeView(true, null, 'plan.json is damaged.', s, 'c1')).toBeNull()
    expect(plan.chapterRangeView(true, planFile(), 'plan.json is damaged.', s, 'c1')).toBeNull()
    expect(plan.chapterRangeView(false, planFile(), null, s, 'c1')).toBeNull()
  })
})

describe('scene ranges: the chapter guide', () => {
  const setup = story().setup

  it('a chapter shows its own range, or the story default marked as such', () => {
    const p = planFile({ chapterScenes: { c1: { min: 2, max: 4 }, c2: { min: 3, max: 3 } } })
    expect(sceneRangeLabel(chapterSceneRange(p, setup, 'c1').range)).toBe('Scenes 2-4')
    expect(chapterSceneRange(p, setup, 'c1').own).toBe(true)
    expect(sceneRangeLabel(chapterSceneRange(p, setup, 'c2').range)).toBe('Scenes 3')
    const none = chapterSceneRange(p, { ...setup, sceneRange: { min: 3, max: 6 } }, 'c9')
    expect(none.own).toBe(false)
    expect(sceneRangeLabel(none.range)).toBe('Scenes 3-6')
    expect(sceneRangeLabel(chapterSceneRange(null, setup, 'c9').range)).toBe('Scenes 2')
  })

  it('Scenes per chapter... saves with guided:setChapterScenes and takes the plan it answers with', async () => {
    await load(true)
    handlers['guided:setChapterScenes'] = (req) => ({ plan: planFile({ rev: 2, chapterScenes: { [(req as { chapterId: string }).chapterId]: (req as { range: { min: number; max: number } }).range } }) })
    expect(await useGuidedPlan.getState().setChapterScenes('c1', { min: 2, max: 4 })).toBe(true)
    expect(sent('guided:setChapterScenes')[0].args[0]).toEqual({ folder: FOLDER, chapterId: 'c1', range: { min: 2, max: 4 } })
    expect(useGuidedPlan.getState().plan?.chapterScenes).toEqual({ c1: { min: 2, max: 4 } })
  })

  it('Use the story’s default sends null', async () => {
    await load(true, story(), planFile({ chapterScenes: { c1: { min: 2, max: 4 } } }))
    handlers['guided:setChapterScenes'] = () => ({ plan: planFile({ rev: 2 }) })
    expect(await useGuidedPlan.getState().setChapterScenes('c1', null)).toBe(true)
    expect(sent('guided:setChapterScenes')[0].args[0]).toEqual({ folder: FOLDER, chapterId: 'c1', range: null })
    expect(useGuidedPlan.getState().plan?.chapterScenes).toBeUndefined()
  })

  it('a refusal (the chapter is gone) shows its sentence and saves nothing', async () => {
    await load(true)
    handlers['guided:setChapterScenes'] = () => {
      throw new Error(GUIDED_CHAPTER_GONE_MESSAGE)
    }
    expect(await useGuidedPlan.getState().setChapterScenes('c9', { min: 1, max: 2 })).toBe(false)
    expect(toast.error).toHaveBeenCalledWith(GUIDED_CHAPTER_GONE_MESSAGE)
  })

  it('an older computer is never sent the channel', async () => {
    await load(false)
    expect(await useGuidedPlan.getState().setChapterScenes('c1', { min: 1, max: 2 })).toBe(false)
    expect(sent('guided:setChapterScenes')).toHaveLength(0)
  })
})

describe('scene ranges: Plan scenes and Plan all', () => {
  it('From / To send range; both empty send neither; one number is exact', () => {
    expect(plan.planScenesFromFields(FOLDER, 'c1', '3', '6', ' darker ')).toEqual({ kind: 'planScenes', folder: FOLDER, chapterId: 'c1', range: { min: 3, max: 6 }, note: 'darker' })
    expect(plan.planScenesFromFields(FOLDER, 'c1', '4', '', '')).toEqual({ kind: 'planScenes', folder: FOLDER, chapterId: 'c1', range: { min: 4, max: 4 }, note: '' })
    const none = plan.planScenesFromFields(FOLDER, 'c1', '', '', '')
    expect(none).toEqual({ kind: 'planScenes', folder: FOLDER, chapterId: 'c1', note: '' })
    expect(none).not.toHaveProperty('count')
    expect(none).not.toHaveProperty('range')
  })

  it('out-of-range From / To give the sentence instead of a request (the Plan button is off)', () => {
    for (const [from, to] of [['0', '2'], ['1', '13'], ['5', '2'], ['a', '']]) {
      expect(plan.planScenesFromFields(FOLDER, 'c1', from, to, '')).toEqual({ problem: GUIDED_SCENE_RANGE_MESSAGE })
    }
  })

  it('a typed count is refused out of range with the size sentence, not clamped', () => {
    expect(plan.planCountFromText('chapters', ' 30 ')).toEqual({ count: 30 })
    expect(plan.planCountFromText('chapters', '101')).toEqual({ problem: 'Chapters must be a whole number from 1 to 100.' })
    expect(plan.planCountFromText('chapters', '0')).toEqual({ problem: 'Chapters must be a whole number from 1 to 100.' })
    expect(plan.planCountFromText('chapters', '')).toEqual({ problem: 'Chapters must be a whole number from 1 to 100.' })
    expect(plan.planCountFromText('scenesPerChapter', '12')).toEqual({ count: 12 })
    expect(plan.planCountFromText('scenesPerChapter', '13')).toEqual({ problem: 'Scenes per chapter must be a whole number from 1 to 12.' })
    expect(plan.planCountFromText('scenesPerChapter', '2.5')).toEqual({ problem: 'Scenes per chapter must be a whole number from 1 to 12.' })
  })

  it('the request reaches the computer as typed', async () => {
    await load(true)
    handlers['guided:planJob'] = () => ({ id: 'p1', folder: FOLDER, kind: 'planScenes', chapterId: 'c1', status: 'queued', text: '', progress: null, proposalIds: [], failed: [], error: null, warnings: [], startedAt: 1, endedAt: null })
    await useGuidedPlan.getState().start(plan.planScenesRangeRequest(FOLDER, 'c1', { min: 2, max: 4 }, ''))
    expect(sent('guided:planJob')[0].args[0]).toEqual({ kind: 'planScenes', folder: FOLDER, chapterId: 'c1', range: { min: 2, max: 4 }, note: '' })
  })

  it('an older computer gets today’s count request', () => {
    expect(plan.planScenesRequest(FOLDER, 'c1', 3, '')).toEqual({ kind: 'planScenes', folder: FOLDER, chapterId: 'c1', count: 3, note: '' })
  })

  it('Plan all remaining says each chapter uses its own range or the story’s', () => {
    expect(plan.planAllRangeLine(story())).toBe("Each chapter uses its own scene range, or the story's (scenes 2).")
    expect(plan.planAllRangeLine(story({ sceneRange: { min: 3, max: 6 } }))).toBe("Each chapter uses its own scene range, or the story's (scenes 3-6).")
    expect(plan.planAllRequest(FOLDER, 'x')).toEqual({ kind: 'planAll', folder: FOLDER, note: 'x' })
  })
})

describe('scene ranges: Try again and Plan again', () => {
  it('both paths send the proposal’s range when the computer has scene ranges', () => {
    const p = scenesProposal({ range: { min: 2, max: 4 } })
    const want = { kind: 'planScenes', folder: FOLDER, chapterId: 'c2', range: { min: 2, max: 4 }, note: 'more tension' }
    expect(plan.repeatRequest(FOLDER, p, true)).toEqual(want)
    // The Plan again button on a changed chapter uses the same helper, with the edited list's length.
    expect(plan.scenesRetryRequest(FOLDER, p, true, 2)).toEqual(want)
  })

  it('a proposal without a range falls back to count = the list length, on both paths', () => {
    const p = scenesProposal()
    expect(plan.repeatRequest(FOLDER, p, true)).toEqual({ kind: 'planScenes', folder: FOLDER, chapterId: 'c2', count: 3, note: 'more tension' })
    expect(plan.scenesRetryRequest(FOLDER, p, true, 2)).toEqual({ kind: 'planScenes', folder: FOLDER, chapterId: 'c2', count: 2, note: 'more tension' })
  })

  it('an older computer never gets a range, even if the proposal has one', () => {
    const p = scenesProposal({ range: { min: 2, max: 4 } })
    expect(plan.repeatRequest(FOLDER, p)).toEqual({ kind: 'planScenes', folder: FOLDER, chapterId: 'c2', count: 3, note: 'more tension' })
    expect(plan.scenesRetryRequest(FOLDER, p, false, 1)).toEqual({ kind: 'planScenes', folder: FOLDER, chapterId: 'c2', count: 1, note: 'more tension' })
  })
})
