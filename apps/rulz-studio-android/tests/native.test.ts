import { beforeEach, describe, expect, it, vi } from 'vitest'

const store = new Map<string, string>()
beforeEach(() => {
  store.clear()
  vi.stubGlobal('localStorage', {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => void store.set(k, v),
    removeItem: (k: string) => void store.delete(k)
  })
})

describe('loadPref with damaged values', () => {
  it('keeps a copy of a damaged value for repair', async () => {
    const { loadPref } = await import('../src/lib/native')
    store.set('lastCreate.A', '{broken')
    expect(await loadPref('lastCreate.A', 'fallback')).toBe('fallback')
    expect(store.get('lastCreate.A.corrupt')).toBe('{broken')
  })

  it('never copies the list of computers (it holds pairing codes)', async () => {
    const { loadPref } = await import('../src/lib/native')
    store.set('computers', '[{"token":"secret"')
    expect(await loadPref('computers', [])).toEqual([])
    expect(store.has('computers.corrupt')).toBe(false)
    expect([...store.values()].some((v) => v.includes('secret') && v !== '[{"token":"secret"')).toBe(false)
  })

  it('removes a value', async () => {
    const { removePref } = await import('../src/lib/native')
    store.set('k', '1')
    await removePref('k')
    expect(store.has('k')).toBe(false)
  })
})
