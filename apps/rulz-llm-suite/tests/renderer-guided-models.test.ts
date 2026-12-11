/// <reference lib="dom" />
// Guided writing, two models, desktop: the Models section's rules (lib/guidedModelsView.ts) and the Planning model save
// through the story store. No component is rendered (as the other renderer-guided tests).
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { GuidedStory } from '../src/shared/guided'

const invokeMock = vi.fn(async (_channel: string, ..._args: unknown[]) => undefined as unknown)
const guidedFake = vi.hoisted(() => ({ refresh: vi.fn(async () => undefined) }))

vi.mock('sonner', () => ({ toast: { error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() } }))
vi.mock('../src/renderer/src/lib/api', () => ({
  invoke: (channel: string, ...args: unknown[]) => invokeMock(channel, ...args),
  on: () => () => undefined,
  errorMessage: (e: unknown) => (e instanceof Error ? e.message : String(e))
}))
vi.mock('../src/renderer/src/stores/novel', async () => {
  const { create } = await import('zustand')
  return { useNovel: create(() => ({ folder: 'C:/books/ferry' as string | null, state: null as unknown })) }
})
vi.mock('../src/renderer/src/stores/guided', async () => {
  const { create } = await import('zustand')
  return { useGuided: create(() => ({ story: null as unknown, refresh: guidedFake.refresh })) }
})

import { ACTIVE_MODEL_LABEL, SAME_AS_WRITING_LABEL, WRITING_MODEL_MISSING, modelChoices, planModelOf, writingModelWarning } from '../src/renderer/src/lib/guidedModelsView'
import { useGuided } from '../src/renderer/src/stores/guided'
import { useGuidedStory } from '../src/renderer/src/stores/guidedStory'

const models = [
  { id: 'a', name: 'Model A' },
  { id: 'b', name: 'Model B' }
]
const story = (rev: number, setup: Record<string, unknown> = {}): GuidedStory => ({ rev, setup: { ...setup } }) as unknown as GuidedStory

describe('Models section rules', () => {
  it('lists the empty choice first, then the library', () => {
    expect(modelChoices(SAME_AS_WRITING_LABEL, models, null)).toEqual([
      { value: '', label: 'Same as the Writing model' },
      { value: 'a', label: 'Model A' },
      { value: 'b', label: 'Model B' }
    ])
    expect(modelChoices(ACTIVE_MODEL_LABEL, models, 'b')[0].label).toBe('The model that is active on the computer')
  })

  it('keeps a chosen id that is no longer in the library, marked', () => {
    const c = modelChoices(SAME_AS_WRITING_LABEL, models, 'gone')
    expect(c[1]).toEqual({ value: 'gone', label: 'gone (not in your models)' })
    expect(c).toHaveLength(4)
  })

  it('reads a missing, null or empty planModelId as none', () => {
    expect(planModelOf({})).toBeNull()
    expect(planModelOf({ planModelId: null })).toBeNull()
    expect(planModelOf({ planModelId: '' })).toBeNull()
    expect(planModelOf({ planModelId: 'a' })).toBe('a')
  })

  it('warns only with a Planning model and an empty Writing model', () => {
    expect(writingModelWarning('a', null)).toBe(WRITING_MODEL_MISSING)
    expect(writingModelWarning('a', 'b')).toBeNull()
    expect(writingModelWarning(null, null)).toBeNull()
    expect(WRITING_MODEL_MISSING).toBe('Choose a Writing model for this story. With a separate Planning model, the active model could be the Planning model.')
  })
})

describe('Planning model save', () => {
  beforeEach(() => {
    invokeMock.mockReset()
    guidedFake.refresh.mockClear()
    useGuided.setState({ story: story(3) })
    useGuidedStory.getState().enter('C:/books/ferry')
  })

  it('saves the chosen id, and null to clear it, through guided:setSetup', async () => {
    invokeMock.mockResolvedValueOnce(story(4, { planModelId: 'a' }))
    await useGuidedStory.getState().saveSetting({ planModelId: 'a' })
    expect(invokeMock).toHaveBeenCalledWith('guided:setSetup', 'C:/books/ferry', 3, { planModelId: 'a' })
    invokeMock.mockResolvedValueOnce(story(5))
    await useGuidedStory.getState().saveSetting({ planModelId: null })
    expect(invokeMock).toHaveBeenLastCalledWith('guided:setSetup', 'C:/books/ferry', 4, { planModelId: null })
  })

  it('shows the error and reads the story again when the save fails or the rev is stale', async () => {
    invokeMock.mockRejectedValueOnce(new Error('The story changed in another window.'))
    await useGuidedStory.getState().saveSetting({ planModelId: 'a' })
    expect(useGuidedStory.getState().settingsMessage).toBe('The story changed in another window.')
    expect(guidedFake.refresh).toHaveBeenCalled()
  })
})
