/// <reference lib="dom" />
// "Continue with A or B" of a side-by-side compare, while the model of that side still loads.
import { expect, it, vi } from 'vitest'
import { DEFAULT_SAMPLING } from '@shared/defaults'
import { newSession, type CompareCandidate } from '@shared/compare'
import type { Conversation, LoadedInstance, ModelEntry } from '@shared/types'
import { gateFake } from './helpers/gateFake'

vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() }) }))

const lock = gateFake()
const saved: Conversation[] = []
const instance = { instanceId: 'i', modelId: 'm.gguf', modelName: 'm', status: 'ready', adapters: [], config: {} } as unknown as LoadedInstance
const loads: ((i: LoadedInstance) => void)[] = []

vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
vi.stubGlobal('window', {
  matchMedia: () => ({ matches: false, addEventListener: () => undefined }),
  rulz: {
    invoke: async (channel: string, ...args: unknown[]) => {
      const g = lock.handle(channel, args)
      if (g) return g.value
      if (channel === 'instances:ensure') return new Promise((r) => loads.push(r))
      if (channel === 'conversations:save') {
        const c = args[0] as Conversation
        saved.push(c)
        return { id: c.id, title: c.title, folder: null, pinned: false, updatedAt: c.updatedAt, messageCount: c.messages.length, modelId: c.modelId }
      }
      if (channel === 'conversations:get') return saved[0]
      return null
    },
    on: () => () => undefined
  }
})

it('a second click on Continue while the model loads makes no second chat', async () => {
  const { useCompare } = await import('../src/renderer/src/stores/compare')
  const { useModels } = await import('../src/renderer/src/stores/models')
  useModels.setState({ models: [{ id: 'm.gguf', name: 'm', files: [], info: null }] as unknown as ModelEntry[], instances: [], activeModelId: 'm.gguf' })
  const side = (label: string): CompareCandidate => ({ label, modelId: 'm.gguf', modelName: 'm', sampling: { ...DEFAULT_SAMPLING }, systemPrompt: '', adapters: [] })
  const session = newSession({ title: 'chat', blind: false, a: side('cold'), b: side('hot') }, '2027-01-02T10:00:00.000Z', 's')
  useCompare.setState({ entries: [{ ok: true, session }], openId: session.id })
  const both = [useCompare.getState().continueWith('b'), useCompare.getState().continueWith('b')]
  await new Promise((r) => setTimeout(r, 10))
  for (const done of loads) done(instance)
  await Promise.all(both)
  expect(saved).toHaveLength(1)
})
