import { beforeEach, describe, expect, it, vi } from 'vitest'

// The store of "where was I": what is read once, what is written, and what is never written over.

const h = vi.hoisted(() => ({ prefs: {} as Record<string, unknown>, failRead: new Set<string>(), failWrite: false, writes: 0 }))

vi.mock('../src/lib/native', () => ({
  loadPref: async (key: string, fallback: unknown, onTrouble?: (why: string) => void, check?: (v: unknown) => { value: unknown }) => {
    if (h.failRead.has(key)) {
      onTrouble?.('failed')
      return fallback
    }
    if (!(key in h.prefs)) return fallback
    const v = structuredClone(h.prefs[key])
    return check ? check(v).value : v
  },
  savePref: async (key: string, value: unknown) => {
    if (h.failWrite) return false
    h.writes++
    h.prefs[key] = structuredClone(value)
    return true
  },
  removePref: async (key: string) => {
    delete h.prefs[key]
    return true
  }
}))

const load = async () => (await import('../src/stores/resume')).useResume
const last = { folder: 'A', projectId: 'p1', sceneId: 's1', sceneTitle: 'One' }
const place = { scrollTop: 1, scrollHeight: 2, size: 's', at: 1 }

beforeEach(() => {
  vi.resetModules()
  vi.useRealTimers()
  h.prefs = {}
  h.failRead = new Set()
  h.failWrite = false
  h.writes = 0
})

describe('where was I', () => {
  it('carries the old last scenes over once', async () => {
    h.prefs.lastScenes = { A: 's9' }
    const store = await load()
    await store.getState().ready()
    expect(store.getState().data.legacy).toEqual({ A: 's9' })
    await store.getState().flush()
    expect(h.prefs.lastScenes).toBeUndefined()
    expect((h.prefs.resume as { legacy: unknown }).legacy).toEqual({ A: 's9' })
  })

  it('writes after a pause, not at every change', async () => {
    const store = await load()
    await store.getState().ready()
    vi.useFakeTimers()
    store.getState().setPlace('k', place)
    store.getState().setPlace('k', { ...place, scrollTop: 5 })
    expect(h.writes).toBe(0)
    await vi.advanceTimersByTimeAsync(14_000)
    expect(h.writes).toBe(0)
    await vi.advanceTimersByTimeAsync(1100)
    expect(h.writes).toBe(1)
  })

  it('never writes over what it could not read, and joins both once it can', async () => {
    h.prefs.resume = { last: { pc2: last }, scenes: {}, places: {}, legacy: {} }
    h.failRead.add('resume')
    const store = await load()
    await store.getState().ready()
    store.getState().setLast('pc1', last)
    await store.getState().flush()
    expect(h.writes).toBe(0)
    h.failRead.clear()
    await store.getState().flush()
    expect(Object.keys((h.prefs.resume as { last: object }).last).sort()).toEqual(['pc1', 'pc2'])
  })

  it('writes nothing while the old value can’t be read', async () => {
    h.prefs.lastScenes = { A: 's9' }
    h.failRead.add('lastScenes')
    const store = await load()
    store.getState().setLast('pc1', last)
    await store.getState().flush()
    expect(h.writes).toBe(0)
    expect(h.prefs.lastScenes).toEqual({ A: 's9' })
  })

  it('keeps a value whose write failed, and writes it the next time', async () => {
    const store = await load()
    await store.getState().ready()
    h.failWrite = true
    store.getState().setLast('pc1', last)
    await store.getState().flush()
    expect(store.getState().data.last.pc1).toEqual(last)
    h.failWrite = false
    await store.getState().flush()
    expect((h.prefs.resume as { last: Record<string, unknown> }).last.pc1).toEqual(last)
  })
})
