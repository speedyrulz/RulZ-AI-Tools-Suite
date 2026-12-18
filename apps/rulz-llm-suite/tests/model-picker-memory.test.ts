/// <reference lib="dom" />
// The Load a model window remembers things across restarts: its filters (lib/modelFilters.ts) and the model used last
// (lib/lastModel.ts, recorded by stores/models.ts). Storage is an in-memory stand-in that can be made to break.
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { ModelEntry } from '@shared/types'

vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() }) }))

let data = new Map<string, string>()
let broken = false
const fakeStorage = {
  getItem: (k: string) => {
    if (broken) throw new Error('no storage')
    return data.get(k) ?? null
  },
  setItem: (k: string, v: string) => {
    if (broken) throw new Error('no storage')
    data.set(k, v)
  }
}
let loadResult: unknown = { instanceId: 'i1', modelId: 'a', status: 'ready' }
let loadFails = false
vi.stubGlobal('localStorage', fakeStorage)
vi.stubGlobal('window', {
  rulz: {
    invoke: async (channel: string) => {
      if (channel === 'instances:load' || channel === 'instances:ensure') {
        if (loadFails) throw new Error('boom')
        return loadResult
      }
      return null
    },
    on: () => () => undefined
  }
})

beforeEach(() => {
  vi.resetModules()
  data = new Map()
  broken = false
  loadFails = false
})

const filtersMod = (): Promise<typeof import('../src/renderer/src/lib/modelFilters')> => import('../src/renderer/src/lib/modelFilters')
const lastMod = (): Promise<typeof import('../src/renderer/src/lib/lastModel')> => import('../src/renderer/src/lib/lastModel')
const storeMod = (): Promise<typeof import('../src/renderer/src/stores/models')> => import('../src/renderer/src/stores/models')

describe('saved filters', () => {
  it('round trips both lists through storage', async () => {
    const f = await filtersMod()
    f.useModelFilters.getState().set('picker', 'quant', 'Q4_K_M')
    f.useModelFilters.getState().set('page', 'tag', 'chat')
    vi.resetModules()
    const again = await filtersMod()
    expect(again.useModelFilters.getState().picker.quant).toBe('Q4_K_M')
    expect(again.useModelFilters.getState().page.tag).toBe('chat')
    expect(again.useModelFilters.getState().page.quant).toBe('')
    again.useModelFilters.getState().clear('picker')
    vi.resetModules()
    const third = await filtersMod()
    expect(third.useModelFilters.getState().picker).toEqual(third.NO_FILTERS)
    expect(third.useModelFilters.getState().page.tag).toBe('chat')
  })

  it('reads missing, broken and unknown storage as no filters', async () => {
    const f = await filtersMod()
    for (const text of [null, '', 'not json', '[]', '42', '"x"', '{"page":5,"picker":null}']) {
      expect(f.parseSavedFilters(text)).toEqual({ page: f.NO_FILTERS, picker: f.NO_FILTERS })
    }
  })

  it('keeps only known keys with string values', async () => {
    const f = await filtersMod()
    const r = f.parseSavedFilters(JSON.stringify({ page: { quant: 'Q8_0', arch: 5, bogus: 'x', tag: null }, picker: { size: '4-8' } }))
    expect(r.page).toEqual({ ...f.NO_FILTERS, quant: 'Q8_0' })
    expect(r.picker).toEqual({ ...f.NO_FILTERS, size: '4-8' })
    expect('bogus' in r.page).toBe(false)
  })

  it('starts empty and never throws when storage is unavailable', async () => {
    broken = true
    const f = await filtersMod()
    expect(f.useModelFilters.getState().picker).toEqual(f.NO_FILTERS)
    expect(() => f.useModelFilters.getState().set('picker', 'arch', 'llama')).not.toThrow()
    expect(f.useModelFilters.getState().picker.arch).toBe('llama')
  })

  it('does not touch the saved filters when the picker is opened for one model (it only reads them)', async () => {
    const f = await filtersMod()
    f.useModelFilters.getState().set('picker', 'quant', 'Q4_K_M')
    const saved = data.get(f.FILTERS_STORAGE_KEY)
    // The picker shows the preselected model through its own list logic and never calls set or clear.
    expect(f.passesFilters({ id: 'x', name: 'x', sizeBytes: 1, info: { quantization: 'Q8_0' } } as unknown as ModelEntry, f.useModelFilters.getState().picker, {})).toBe(false)
    expect(data.get(f.FILTERS_STORAGE_KEY)).toBe(saved)
  })
})

describe('last used model', () => {
  it('round trips, and a broken storage gives null', async () => {
    const l = await lastMod()
    expect(l.loadLastModelId()).toBeNull()
    l.saveLastModelId('m1')
    expect(l.loadLastModelId()).toBe('m1')
    broken = true
    expect(l.loadLastModelId()).toBeNull()
    expect(() => l.saveLastModelId('m2')).not.toThrow()
  })

  it('opening order: preselect, active, last used, first; a hidden or missing one is skipped', async () => {
    const { pickOpeningModel: pick } = await lastMod()
    const vis = ['a', 'b', 'c']
    expect(pick(vis, 'c', 'b', 'a')).toBe('c')
    expect(pick(vis, null, 'b', 'a')).toBe('b')
    expect(pick(vis, null, null, 'c')).toBe('c')
    expect(pick(vis, null, null, null)).toBe('a')
    // Not in the visible list (gone, or hidden by the saved filters): the next one counts.
    expect(pick(vis, 'zz', 'b', 'a')).toBe('b')
    expect(pick(vis, null, null, 'zz')).toBe('a')
    // The list still scanning: nothing yet, then the last used once it arrives.
    expect(pick([], null, null, 'c')).toBeNull()
    expect(pick(['c', 'd'], null, null, 'c')).toBe('c')
  })
})

describe('what records the last model', () => {
  it('records a load or ensure without a gate token, and setActive', async () => {
    const m = await storeMod()
    const l = await lastMod()
    await m.useModels.getState().load('a', null)
    expect(l.loadLastModelId()).toBe('a')
    loadResult = { instanceId: 'i2', modelId: 'b', status: 'ready' }
    await m.useModels.getState().ensure('b')
    expect(l.loadLastModelId()).toBe('b')
    m.useModels.getState().setActive('c')
    expect(l.loadLastModelId()).toBe('c')
  })

  it('does not record a job load (gate token), a failed load or a cancelled question', async () => {
    const m = await storeMod()
    const l = await lastMod()
    l.saveLastModelId('keep')
    await m.useModels.getState().load('a', null, 'token')
    await m.useModels.getState().ensure('a', undefined, 'token')
    expect(l.loadLastModelId()).toBe('keep')
    loadFails = true
    expect(await m.useModels.getState().load('a', null)).toBeNull()
    expect(l.loadLastModelId()).toBe('keep')
    loadFails = false
    // main asks to unload first; the user cancels
    loadResult = { needsUnload: true, unload: [] }
    const p = m.useModels.getState().load('a', null, undefined, true)
    await new Promise((r) => setTimeout(r, 0))
    m.useModels.getState().answerUnloadPrompt('cancel')
    expect(await p).toBeNull()
    expect(l.loadLastModelId()).toBe('keep')
  })
})
