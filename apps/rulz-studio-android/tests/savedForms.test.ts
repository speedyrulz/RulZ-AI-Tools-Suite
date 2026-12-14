import { describe, expect, it } from 'vitest'
import { afterEach, beforeEach, vi } from 'vitest'
import { computerKeys, createFormSaver, forgetComputerData, formKey, loadForm, seenKey, type PrefStore } from '../src/lib/savedForms'

function memory(initial: Record<string, unknown> = {}): PrefStore & { data: Map<string, unknown> } {
  const data = new Map<string, unknown>(Object.entries(initial))
  return {
    data,
    get: async (k) => data.get(k) ?? null,
    set: async (k, v) => void data.set(k, v),
    remove: async (k) => void data.delete(k)
  }
}

describe('forms per computer', () => {
  it('keeps one form per computer', async () => {
    const s = memory({ [formKey('lastVideo', 'A')]: { ref: 'a' }, [formKey('lastVideo', 'B')]: { ref: 'b' } })
    expect(await loadForm(s, 'lastVideo', 'A')).toEqual({ ref: 'a' })
    expect(await loadForm(s, 'lastVideo', 'B')).toEqual({ ref: 'b' })
    expect(await loadForm(s, 'lastVideo', 'C')).toBeNull()
    expect(await loadForm(s, 'lastVideo', undefined)).toBeNull()
  })

  it('gives the old shared form to the first computer that asks, once', async () => {
    const s = memory({ lastCreate: { recipeId: 'r', gpu: 'card-of-A' } })
    expect(await loadForm(s, 'lastCreate', 'A')).toEqual({ recipeId: 'r', gpu: 'card-of-A' })
    expect(s.data.has('lastCreate')).toBe(false)
    expect(s.data.get(formKey('lastCreate', 'A'))).toEqual({ recipeId: 'r', gpu: 'card-of-A' })
    // Another computer does not get it.
    expect(await loadForm(s, 'lastCreate', 'B')).toBeNull()
    // A computer's own form wins over the old one.
    const t = memory({ lastCreate: { x: 1 }, [formKey('lastCreate', 'A')]: { x: 2 } })
    expect(await loadForm(t, 'lastCreate', 'A')).toEqual({ x: 2 })
  })

  it('keeps the old shared form when saving the per-computer copy failed', async () => {
    const s = memory({ lastCreate: { recipeId: 'r' } })
    s.set = async () => false
    expect(await loadForm(s, 'lastCreate', 'A')).toEqual({ recipeId: 'r' })
    expect(s.data.has('lastCreate')).toBe(true)
    const t = memory({ lastCreate: { recipeId: 'r' } })
    t.set = async () => {
      throw new Error('disk full')
    }
    expect(await loadForm(t, 'lastCreate', 'A')).toEqual({ recipeId: 'r' })
    expect(t.data.has('lastCreate')).toBe(true)
  })

  it('forgetting a computer removes its forms and its seen-batches mark, and only those', async () => {
    const s = memory({ [formKey('lastCreate', 'A')]: 1, [formKey('lastVideo', 'A')]: 2, [seenKey('A')]: 3, [seenKey('B')]: 4, computers: [] })
    expect(computerKeys('A')).toEqual(['lastCreate.A', 'lastVideo.A', 'batchSeen.A'])
    await forgetComputerData(s, 'A')
    expect([...s.data.keys()].sort()).toEqual(['batchSeen.B', 'computers'])
  })
})

describe('form saver', () => {
  beforeEach(() => vi.useFakeTimers())
  afterEach(() => vi.useRealTimers())

  it('saves after a moment, and at once when flushed', async () => {
    const s = memory()
    const saver = createFormSaver(s, 'lastVideo')
    saver.schedule('A', { n: 1 })
    expect(s.data.size).toBe(0)
    await vi.advanceTimersByTimeAsync(800)
    expect(s.data.get('lastVideo.A')).toEqual({ n: 1 })
    saver.schedule('A', { n: 2 })
    saver.flush()
    expect(s.data.get('lastVideo.A')).toEqual({ n: 2 })
  })

  it('does not recreate the form of a computer that was forgotten while its save was waiting', async () => {
    const s = memory()
    const saver = createFormSaver(s, 'lastCreate')
    saver.schedule('A', { n: 1 })
    saver.forget('A')
    await forgetComputerData(s, 'A')
    await vi.advanceTimersByTimeAsync(5000)
    saver.flush()
    expect(s.data.has('lastCreate.A')).toBe(false)
    // Nor does a later change for it (an update that was already on its way).
    saver.schedule('A', { n: 2 })
    await vi.advanceTimersByTimeAsync(5000)
    expect(s.data.has('lastCreate.A')).toBe(false)
    // Other computers are not affected.
    saver.schedule('B', { n: 3 })
    await vi.advanceTimersByTimeAsync(800)
    expect(s.data.get('lastCreate.B')).toEqual({ n: 3 })
  })
})
