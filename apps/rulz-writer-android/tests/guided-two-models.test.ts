import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { GuidedStory } from '../src/shared/guided'
import { GUIDED_STALE_MESSAGE } from '../src/shared/guided'
import { GUIDED_WRITING_MODEL_MISSING_MESSAGE } from '../src/shared/guidedScene'

// Guided story Models section on the phone (0.61.0): the capability flag, saving the Planning model with `planModelId`
// only, the Writing model as the project's modelId, the warning, a model that is not in the list, and an older computer.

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
const form = await import('../src/lib/guidedForm')
const models = await import('../src/lib/guidedModels')
const { ModelsFields } = await import('../src/components/guided/ModelsSection')
const { toast } = await import('sonner')

const FOLDER = 'C:\\Novels\\Ferry'
const story = (extra: Partial<GuidedStory['setup']> = {}, rev = 1): GuidedStory => ({
  format: 1,
  rev,
  createdAt: '2026-12-11T10:00:00.000Z',
  setup: { planning: 'chapters', length: 'novel', continuityModelId: null, chapters: null, scenesPerChapter: null, wordsPerScene: null, ...extra }
})
const sent = (channel: string): { channel: string; args: unknown[] }[] => calls.filter((c) => c.channel === channel)

beforeEach(() => {
  calls.length = 0
  for (const k of Object.keys(handlers)) delete handlers[k]
  useGuided.getState().reset()
  vi.mocked(toast.error).mockClear()
  handlers['guided:jobs'] = () => []
  handlers['guided:planJobs'] = () => []
})

const load = async (twoModels: boolean, s: GuidedStory = story(), modelId: string | null = null): Promise<void> => {
  useProject.setState({ state: { folder: FOLDER, project: { title: 'Ferry', povTense: '', modelId }, bible: [], outline: { format: 1, chapters: [] }, words: {} } as never })
  handlers['guided:get'] = () => ({ story: s, damaged: null, docs: [], plan: null, planDamaged: null, ...(twoModels ? { twoModels: true } : {}) })
  await useGuided.getState().load(FOLDER)
}

const LIST = [
  { id: 'a', name: 'Alpha', loaded: true },
  { id: 'b', name: 'Beta', loaded: false }
]
const html = (planModelId: string | null, writingModelId: string | null, disabled = false): string =>
  renderToStaticMarkup(createElement(ModelsFields, { models: LIST, planModelId, writingModelId, disabled, onPlan: () => undefined, onWriting: () => undefined }))

describe('two models: the capability', () => {
  it('guided:get with twoModels turns the section on; without it (an older computer) it stays off', async () => {
    await load(true)
    expect(useGuidedPlan.getState().twoModels).toBe(true)
    await load(false)
    expect(useGuidedPlan.getState().twoModels).toBe(false)
  })

  it('an older computer is never sent planModelId', async () => {
    await load(false)
    expect(await useGuided.getState().savePlanModel('a')).toBe(false)
    expect(sent('guided:setSetup')).toHaveLength(0)
  })
})

describe('two models: saving the Planning model', () => {
  it('picking a model sends planModelId only, with the story rev', async () => {
    await load(true, story({}, 4))
    handlers['guided:setSetup'] = (_f, _rev, patch) => story(patch as never, 5)
    expect(await useGuided.getState().savePlanModel('a')).toBe(true)
    expect(sent('guided:setSetup')[0].args).toEqual([FOLDER, 4, { planModelId: 'a' }])
    expect(useGuided.getState().story?.setup.planModelId).toBe('a')
  })

  it('"Same as the Writing model" sends null; an unchanged choice sends nothing', async () => {
    await load(true, story({ planModelId: 'a' }, 2))
    handlers['guided:setSetup'] = (_f, _rev, patch) => story(patch as never, 3)
    expect(await useGuided.getState().savePlanModel('a')).toBe(false)
    expect(sent('guided:setSetup')).toHaveLength(0)
    expect(await useGuided.getState().savePlanModel(null)).toBe(true)
    expect(sent('guided:setSetup')[0].args).toEqual([FOLDER, 2, { planModelId: null }])
  })

  it('a refused save shows the error and keeps the old choice', async () => {
    await load(true, story({}, 2))
    handlers['guided:setSetup'] = () => {
      throw new Error('The planning model must be a model id or none.')
    }
    expect(await useGuided.getState().savePlanModel('a')).toBe(false)
    expect(toast.error).toHaveBeenCalled()
    expect(useGuided.getState().story?.setup.planModelId ?? null).toBeNull()
  })

  it('a stale rev reads the story again', async () => {
    await load(true, story({}, 2))
    handlers['guided:setSetup'] = () => {
      throw new Error(GUIDED_STALE_MESSAGE)
    }
    handlers['guided:get'] = () => ({ story: story({ planModelId: 'b' }, 6), damaged: null, docs: [], plan: null, planDamaged: null, twoModels: true })
    expect(await useGuided.getState().savePlanModel('a')).toBe(false)
    expect(useGuided.getState().story?.rev).toBe(6)
    expect(useGuided.getState().story?.setup.planModelId).toBe('b')
  })

  it('an open overview form follows the new rev, so its own Save does not clash', async () => {
    await load(true, story({}, 4))
    useGuided.setState({ form: form.openForm({ template: 'overview', target: { kind: 'new', template: 'overview', requestId: 'abcdef' }, name: 'Story overview', file: null, project: { title: 'Ferry', povTense: '' }, story: story({}, 4), sceneRanges: false }) })
    handlers['guided:setSetup'] = (_f, _rev, patch) => story(patch as never, 5)
    await useGuided.getState().savePlanModel('a')
    expect(useGuided.getState().form?.rev).toBe(5)
    // The model is not part of the overview save.
    expect(form.buildSaveRequest(FOLDER, useGuided.getState().form!).setupPatch).toBeUndefined()
  })
})

describe('two models: the Writing model', () => {
  it('is the project modelId, saved with novel:projectPatch', async () => {
    await load(true)
    handlers['novel:projectPatch'] = (_f, patch) => ({ title: 'Ferry', povTense: '', ...(patch as object) })
    await useProject.getState().setModel('b')
    expect(sent('novel:projectPatch')[0].args).toEqual([FOLDER, { modelId: 'b' }])
    expect(useProject.getState().state?.project.modelId).toBe('b')
  })
})

describe('two models: the section', () => {
  it('shows both pickers, the empty choices, the notes and the help line', () => {
    const out = html(null, null)
    expect(out).toContain('Planning model')
    expect(out).toContain('Writing model')
    expect(out).toContain(models.PLAN_MODEL_PLACEHOLDER)
    expect(out).toContain(models.WRITE_MODEL_PLACEHOLDER)
    expect(out).toContain(models.WRITE_MODEL_NOTE)
    expect(out).toContain('switches between them by itself')
    expect(out).toContain('Alpha')
    expect(out).toContain('Beta')
    expect(out).not.toContain(GUIDED_WRITING_MODEL_MISSING_MESSAGE)
  })

  it('warns when a Planning model is chosen and the Writing model is empty, and not otherwise', () => {
    expect(html('a', null)).toContain(GUIDED_WRITING_MODEL_MISSING_MESSAGE)
    expect(html('a', 'b')).not.toContain(GUIDED_WRITING_MODEL_MISSING_MESSAGE)
    expect(html(null, 'b')).not.toContain(GUIDED_WRITING_MODEL_MISSING_MESSAGE)
    expect(models.writingModelWarning('a', null)).toBe(GUIDED_WRITING_MODEL_MISSING_MESSAGE)
    expect(models.writingModelWarning(null, null)).toBeNull()
  })

  it('a chosen id that is not in the list is shown as not in your models, in both pickers', () => {
    const out = html('gone-plan', 'gone-write')
    expect(out).toContain('gone-plan (not in your models)')
    expect(out).toContain('gone-write (not in your models)')
    expect(out).toContain('value="gone-plan" selected')
  })

  it('the pickers are off while a save runs', () => {
    expect(html(null, null, true)).toContain('disabled')
    expect(html(null, null, false)).not.toContain('disabled=""')
  })
})
