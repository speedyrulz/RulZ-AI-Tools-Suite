/// <reference lib="dom" />
// Work the renderer repeated for nothing: word counts of an unchanged scene and overlapping reads of the recorded sessions.
declare global {
  interface Window {
    rulz: import('@shared/ipc').RulzApi
  }
}

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('sonner', () => ({ toast: { error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() } }))

const counter = vi.hoisted(() => ({ n: 0 }))
vi.mock('@shared/novelText', async (original) => {
  const real = await original<typeof import('@shared/novelText')>()
  return {
    ...real,
    wordCount: (t: string) => {
      counter.n++
      return real.wordCount(t)
    }
  }
})

const g = globalThis as unknown as { window?: unknown }

afterEach(() => {
  delete g.window
})

describe('liveWords', () => {
  beforeEach(() => {
    vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
    vi.useFakeTimers()
    g.window = { matchMedia: () => ({ matches: false, addEventListener: () => undefined }), rulz: { invoke: async () => undefined, on: () => () => undefined } }
    counter.n = 0
  })
  afterEach(() => {
    vi.useRealTimers()
    vi.unstubAllGlobals()
  })

  const path = 'manuscript/s1.md'
  const buffer = (text: string) => ({ path, text, savedText: text, baseHash: 'h', version: 0, dirty: false, saving: false, error: null, conflict: null, changedOnDisk: false, readOnly: false, meta: null, journal: null })

  it('counts an unchanged text once and a changed text again', async () => {
    const { liveWords, useNovel } = await import('../src/renderer/src/stores/novel')
    useNovel.setState({ buffers: { [path]: buffer('one two three') } as never })
    expect([liveWords(useNovel.getState(), path), liveWords(useNovel.getState(), path)]).toEqual([3, 3])
    useNovel.setState({ selection: { from: 1, to: 1 } } as never)
    expect(liveWords(useNovel.getState(), path)).toBe(3)
    expect(counter.n).toBe(1)

    useNovel.getState().edit(path, 'one two three four')
    expect([liveWords(useNovel.getState(), path), liveWords(useNovel.getState(), path)]).toEqual([4, 4])
    expect(counter.n).toBe(2)
  })

  it('keeps the count when only the save flags of the buffer change', async () => {
    const { liveWords, useNovel } = await import('../src/renderer/src/stores/novel')
    useNovel.setState({ folder: '/p', buffers: { [path]: { ...buffer('one two'), dirty: true } } as never })
    expect(liveWords(useNovel.getState(), path)).toBe(2)
    const before = useNovel.getState().buffers[path]
    let answer!: (r: unknown) => void
    g.window = { rulz: { invoke: () => new Promise((r) => (answer = r)), on: () => () => undefined } }
    void useNovel.getState().save(path)
    await vi.advanceTimersByTimeAsync(0)
    expect(useNovel.getState().buffers[path]).not.toBe(before)
    expect(useNovel.getState().buffers[path].saving).toBe(true)
    expect(liveWords(useNovel.getState(), path)).toBe(2)
    expect(counter.n).toBe(1)
    answer({ ok: false, reason: 'conflict', diskHash: 'x', diskText: 'y' })
    await vi.advanceTimersByTimeAsync(0)
  })

  it('is right for a buffer changed in place and for a closed scene', async () => {
    const { liveWords } = await import('../src/renderer/src/stores/novel')
    const b = buffer('one two')
    const s = { buffers: { [path]: b }, state: { words: { [path]: 9 } } } as never
    expect(liveWords(s, path)).toBe(2)
    b.text = 'one'
    expect(liveWords(s, path)).toBe(1)
    expect(liveWords({ buffers: {}, state: { words: { [path]: 9 } } } as never, path)).toBe(9)
    expect(liveWords({ buffers: {}, state: null }, path)).toBe(0)
  })
})

describe('the recorded sessions list', () => {
  type Pending = { ok: (v: unknown) => void; fail: (e: Error) => void }
  let calls: Pending[]
  let changed: (() => void)[]
  const tick = (): Promise<void> => new Promise((r) => setTimeout(r, 0))
  const list = (id: string) => [{ conversationId: id }]

  const load = async () => {
    vi.resetModules()
    calls = []
    changed = []
    g.window = {
      rulz: {
        invoke: () => new Promise((ok, fail) => calls.push({ ok, fail })),
        on: (_: string, fn: () => void) => {
          changed.push(fn)
          return () => undefined
        }
      }
    }
    const { useReTraces } = await import('../src/renderer/src/stores/reTraces')
    return { store: useReTraces, ids: () => useReTraces.getState().traces.map((t) => t.conversationId) }
  }

  it('reads once when several parts of a page ask together', async () => {
    const { store, ids } = await load()
    store.getState().init()
    store.getState().init()
    store.getState().refresh()
    await tick()
    expect(calls.length).toBe(1)
    expect(changed.length).toBe(1)
    calls[0].ok(list('a'))
    await tick()
    expect(ids()).toEqual(['a'])
    expect(calls.length).toBe(1)
  })

  it('reads once more after a change that arrives while it reads, and the last answer wins', async () => {
    const { store, ids } = await load()
    store.getState().init()
    await tick()
    changed[0]()
    changed[0]()
    store.getState().refresh()
    await tick()
    expect(calls.length).toBe(1)
    calls[0].ok(list('old'))
    await tick()
    expect(calls.length).toBe(2)
    calls[1].ok(list('new'))
    await tick()
    expect(ids()).toEqual(['new'])
    expect(calls.length).toBe(2)
  })

  it('reads again after a failed read', async () => {
    const { store, ids } = await load()
    store.getState().refresh()
    await tick()
    calls[0].fail(new Error('no'))
    await tick()
    store.getState().refresh()
    await tick()
    expect(calls.length).toBe(2)
    calls[1].ok(list('b'))
    await tick()
    expect(ids()).toEqual(['b'])
  })
})
