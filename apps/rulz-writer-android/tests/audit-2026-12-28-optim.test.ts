import { createElement, type ReactNode } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { BibleEntry, NovelScene } from '../src/shared/novel'
import type { WritingJob } from '../src/shared/phone'
import { keepSame } from '../src/lib/keepSame'

// Optimization audit of 2026-12-28: what is written, matched and kept in memory for nothing. (The reads of files the
// phone has already are in offline.test.ts, with its pretend computers.)

const h = vi.hoisted(() => ({
  prefs: {} as Record<string, unknown>,
  /** The key of every write. */
  writes: [] as string[],
  failRead: false,
  failWrite: false,
  /** When set, every write waits until its function in here is called. */
  gates: null as (() => void)[] | null,
  removed: [] as string[],
  events: {} as Record<string, ((p: unknown) => void)[]>,
  matched: 0
}))

vi.mock('sonner', () => ({ toast: { error: () => undefined, success: () => undefined, message: () => undefined } }))
vi.mock('../src/lib/native', () => ({
  isNative: false,
  loadPref: async (key: string, fallback: unknown, onTrouble?: (why: string) => void, check?: (v: unknown) => { value: unknown; sound: boolean }) => {
    if (h.failRead) {
      onTrouble?.('failed')
      return fallback
    }
    if (!(key in h.prefs)) return fallback
    const { value, sound } = check ? check(structuredClone(h.prefs[key])) : { value: structuredClone(h.prefs[key]), sound: true }
    if (!sound) onTrouble?.('unreadable')
    return value
  },
  savePref: async (key: string, value: unknown) => {
    h.writes.push(key)
    const kept = structuredClone(value)
    if (h.gates) await new Promise<void>((r) => h.gates!.push(r))
    if (h.failWrite) return false
    h.prefs[key] = kept
    return true
  },
  removePref: async (key: string) => {
    h.removed.push(key)
    delete h.prefs[key]
    return true
  }
}))
vi.mock('../src/stores/app', async () => {
  const { create } = await import('zustand')
  return { useApp: create(() => ({ offline: false, hasCopy: false, connectedOnce: true })) }
})
vi.mock('../src/lib/remote', async (original) => ({
  ...(await original<typeof import('../src/lib/remote')>()),
  link: {
    connected: true,
    state: { kind: 'connected' },
    computerId: 'pc1',
    onState: () => () => undefined,
    on: (channel: string, fn: (p: unknown) => void) => {
      ;(h.events[channel] ??= []).push(fn)
      return () => undefined
    },
    invoke: async () => undefined
  }
}))
vi.mock('@shared/novelTriggers', async (original) => {
  const real = await original<typeof import('../src/shared/novelTriggers')>()
  return {
    ...real,
    matchEntries: (...args: Parameters<typeof real.matchEntries>) => {
      h.matched++
      return real.matchEntries(...args)
    }
  }
})
vi.mock('@radix-ui/react-dialog', () => {
  const pass = ({ children }: { children?: ReactNode }) => children ?? null
  return { Root: ({ open, children }: { open: boolean; children?: ReactNode }) => (open ? children : null), Portal: pass, Overlay: () => null, Content: pass, Title: pass, Description: pass, Close: pass }
})

beforeEach(() => {
  vi.resetModules()
  Object.assign(h, { prefs: {}, writes: [], failRead: false, failWrite: false, gates: null, removed: [], events: {}, matched: 0 })
})
afterEach(() => vi.useRealTimers())

describe('the place in a scene', () => {
  const place = (n: number) => ({ scrollTop: n, scrollHeight: 9000, size: '16/1.6', at: n })

  it('is written 4 times in a minute of typing, not twice a second, and at once when the app is left', async () => {
    const { useResume } = await import('../src/stores/resume')
    await useResume.getState().ready()
    vi.useFakeTimers()
    // A key every 100 ms.
    for (let i = 0; i < 600; i++) {
      useResume.getState().setPlace('k', place(i))
      await vi.advanceTimersByTimeAsync(100)
    }
    expect(h.writes.length).toBeGreaterThanOrEqual(3)
    expect(h.writes.length).toBeLessThanOrEqual(4)
    useResume.getState().setPlace('k', place(601))
    // (App.tsx, when the app goes to the background.)
    await useResume.getState().flush()
    expect((h.prefs.resume as { places: Record<string, unknown> }).places.k).toEqual(place(601))
    // And nothing is written after that for nothing.
    const written = h.writes.length
    await vi.advanceTimersByTimeAsync(60_000)
    expect(h.writes).toHaveLength(written)
  })

  it('is written when a screen fails: its Reload button starts the app anew without going to the background', async () => {
    const { useResume } = await import('../src/stores/resume')
    const { ErrorBoundary } = await import('../src/components/ErrorBoundary')
    await useResume.getState().ready()
    useResume.getState().setPlace('k', place(7))
    const logged = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    new ErrorBoundary({ children: null }).componentDidCatch(new Error('A screen failed.'), { componentStack: '' })
    logged.mockRestore()
    await vi.waitFor(() => expect((h.prefs.resume as { places: Record<string, unknown> } | undefined)?.places.k).toEqual(place(7)))
  })
})

describe('a value a store keeps on the phone', () => {
  const kept = async (o: Partial<import('../src/lib/keptPref').KeptPrefOptions<string>> = {}) => {
    const { keptPref } = await import('../src/lib/keptPref')
    const state = { now: 'a', joined: [] as (string | null)[], stuck: 0 }
    const pref = keptPref<string>({ key: 'k', pauseMs: 500, check: (v) => ({ value: String(v), sound: true }), join: (s) => void state.joined.push(s), value: () => state.now, ...o })
    return { pref, state }
  }
  const settle = async (): Promise<void> => {
    for (let i = 0; i < 20; i++) await Promise.resolve()
  }

  it('is read once for all who ask, and joined once', async () => {
    h.prefs.k = 'stored'
    const { pref, state } = await kept()
    expect(pref.known).toBe(false)
    await Promise.all([pref.ready(), pref.ready(), pref.flush()])
    await pref.ready()
    expect(pref.known).toBe(true)
    expect(state.joined).toEqual(['stored'])
    expect(h.writes).toEqual([])
  })

  it('is written one at a time, so an older value never lands after a newer one', async () => {
    const { pref, state } = await kept()
    await pref.ready()
    h.gates = []
    pref.note()
    const first = pref.flush()
    await settle()
    state.now = 'b'
    pref.note()
    const second = pref.flush()
    await settle()
    expect(h.writes).toHaveLength(1)
    h.gates.shift()!()
    await first
    await settle()
    expect(h.prefs.k).toBe('a')
    h.gates.shift()!()
    await second
    expect(h.prefs.k).toBe('b')
    expect(pref.changed).toBe(false)
  })

  it('is tried again by itself only for a store that tells the owner, who is told once until a write works', async () => {
    let told = 0
    let worth = false
    const loud = await kept({ onStuck: () => (worth ? (told++, true) : false) })
    await loud.pref.ready()
    vi.useFakeTimers()
    h.failWrite = true
    loud.pref.note()
    await vi.advanceTimersByTimeAsync(5600)
    expect(h.writes).toHaveLength(2)
    expect(told).toBe(0)
    worth = true
    await vi.advanceTimersByTimeAsync(15_000)
    expect(told).toBe(1)
    h.failWrite = false
    await vi.advanceTimersByTimeAsync(5000)
    expect(h.prefs.k).toBe('a')
    h.failWrite = true
    loud.pref.note()
    await vi.advanceTimersByTimeAsync(600)
    expect(told).toBe(2)

    vi.clearAllTimers()
    h.writes = []
    const quiet = await kept()
    await quiet.pref.ready()
    quiet.pref.note()
    await vi.advanceTimersByTimeAsync(60_000)
    expect(h.writes).toHaveLength(1)
    // Not forgotten: the next flush writes it.
    expect(quiet.pref.changed).toBe(true)
    h.failWrite = false
    await quiet.pref.flush()
    expect(h.prefs.k).toBe('a')
  })

  it('writes nothing over what could not be read, and an older version’s value is only asked for when there is none', async () => {
    h.failRead = true
    h.prefs.k = 'stored'
    const older = vi.fn(async () => 'older')
    const { pref, state } = await kept({ older })
    pref.note()
    await pref.flush()
    expect(h.writes).toEqual([])
    expect(older).not.toHaveBeenCalled()
    h.failRead = false
    await pref.flush()
    expect(state.joined).toEqual(['stored'])
    expect(older).not.toHaveBeenCalled()
    expect(h.prefs.k).toBe('a')
  })
})

describe('the story bible for a scene', () => {
  const entry = (id: string, name: string, body = ''): BibleEntry => ({ id, name, kind: 'character', aliases: [], triggers: [], priority: 50, always: false, body, problems: [] })
  const scene: NovelScene = { id: 's1', title: 'One', file: 'a.md', beats: 'Alf arrives', summary: '', summaryOf: '', status: 'draft', pov: null, present: [], sticky: [], targetWords: null }

  it('is not matched before the unsent text is known (nothing is shown until then)', async () => {
    const { useProject } = await import('../src/stores/project')
    const { useUi } = await import('../src/stores/ui')
    // A server render reads the store's initial state, and runs no effects: what is seen here is the first render.
    Object.assign(useProject.getInitialState(), {
      state: { folder: 'F', project: { id: 'p', title: 'Book' }, outline: { version: 1, chapters: [{ id: 'c', title: 'C', act: '', scenes: [scene] }] }, bible: [entry('a', 'Alf')], state: { facts: [], problem: null } }
    })
    Object.assign(useUi.getInitialState(), { captureOpen: false })
    const { BibleLookupSheet } = await import('../src/components/BibleLookupSheet')
    renderToStaticMarkup(createElement(BibleLookupSheet, { open: true, onOpenChange: () => undefined, sceneId: 's1' }))
    expect(h.matched).toBe(0)
  })

  it('is found without looking for links in the text of the entries, which are left out', async () => {
    const { matchScene } = await import('../src/lib/bibleLookup')
    let looked = 0
    const bible = [entry('a', 'Alf', 'Friend of Bea.'), entry('b', 'Bea')].map((e) => Object.defineProperty({ ...e }, 'body', { get: () => (looked++, e.body) }))
    const found = matchScene(bible, scene, '')
    expect(found.map((m) => m.reason)).toEqual(['trigger: Alf'])
    // The very entries that were given, so what is shown of them is theirs.
    expect(found[0].entry).toBe(bible[0])
    expect(looked).toBe(0)
  })
})

describe('the list of ended jobs', () => {
  const job = (status: string, over: Partial<WritingJob> = {}): WritingJob =>
    ({ id: 'w1', folder: 'F', label: 'Continue', status, startedAt: 1, endedAt: null, alt: 1, of: 1, progress: null, partial: '', result: null, error: null, warnings: [], request: { action: 'continue', sceneId: 's1' }, ...over }) as unknown as WritingJob

  it('does not keep the texts of a writing job; whoever is told of its end gets them, and so does the job list', async () => {
    const watch = await import('../src/stores/jobWatch')
    const { useJobs } = await import('../src/stores/jobs')
    const { useLink } = await import('../src/stores/link')
    useLink.setState({ computers: [{ id: 'pc1', name: 'PC', host: 'h', port: 1, token: 't' }], currentId: 'pc1' } as never)
    const told: unknown[] = []
    watch.onJobEnd(({ watched }) => {
      told.push(structuredClone(watched.job))
      return true
    })
    watch.useJobWatch.getState().init()
    const result = { kind: 'prose', alts: [{ text: 'Long text.', generated: 'Long text.', seed: 1 }], newSticky: [] } as unknown as WritingJob['result']
    useJobs.setState({ jobs: { w1: job('writing', { partial: 'Long' }) } })
    // While it runs it is kept as it is.
    expect(watch.useJobWatch.getState().jobs.w1.job).toMatchObject({ partial: 'Long' })
    const done = job('done', { result, partial: 'Long text.' })
    useJobs.setState({ jobs: { w1: done } })
    const w = watch.useJobWatch.getState().jobs.w1
    expect(w).toMatchObject({ status: 'done', job: { id: 'w1', label: 'Continue', status: 'done', result: null, partial: '' } })
    expect(told).toEqual([done])
    expect(useJobs.getState().jobs.w1).toBe(done)
    expect(done.result).toBe(result)
    // One the computer lost while it ran, with what it had written so far.
    useJobs.setState({ jobs: { w1: done, w2: job('writing', { id: 'w2', partial: 'Half' }) } })
    useJobs.setState({ jobs: { w1: done } })
    expect(watch.useJobWatch.getState().jobs.w2).toMatchObject({ status: 'gone', job: { partial: '' } })
  })
})

describe('a chapter guide plan that could not be accepted', () => {
  it('says why on both cards that add things, with "Replace anyway" only where that is allowed', async () => {
    const { useGuidedPlan } = await import('../src/stores/guidedPlan')
    const { ChaptersProposalCard, ScenesProposalCard } = await import('../src/components/guided/Proposals')
    const info = { chapter: { id: 'c', title: 'C', act: '', summary: '', scenes: [] }, state: 'planned' }
    const cards = [
      createElement(ChaptersProposalCard, { proposal: { id: 'p', kind: 'chapters', chapters: [], warnings: [] } } as never),
      createElement(ScenesProposalCard, { proposal: { id: 'p', kind: 'scenes', chapterId: 'c', scenes: [], warnings: [] }, info } as never)
    ]
    for (const card of cards) {
      const html = (conflicts: object): string => {
        Object.assign(useGuidedPlan.getInitialState(), { conflicts })
        return renderToStaticMarkup(card)
      }
      const none = html({ other: { message: 'Not this one.', canForce: true } })
      expect(none).not.toContain('Not this one.')
      expect(none).not.toContain('Replace anyway')
      const plain = html({ p: { message: 'The chapter changed.', canForce: false } })
      expect(plain).toContain('The chapter changed.')
      expect(plain).not.toContain('Replace anyway')
      expect(html({ p: { message: 'The chapter changed.', canForce: true } })).toContain('Replace anyway')
    }
  })
})

describe('a state that holds on to what is the same', () => {
  it('gives what is new with every part that is the same taken from before, and changes neither', () => {
    // A fixed series that looks random, the same on every machine.
    let seed = 7
    const pick = (n: number): number => (seed = (Math.imul(seed, 1103515245) + 12345) & 0x7fffffff) % n
    const make = (depth: number): unknown => {
      const kind = pick(depth > 0 ? 8 : 5)
      if (kind === 0) return null
      if (kind === 1) return pick(3)
      if (kind === 2) return `t${pick(3)}`
      if (kind === 3) return pick(2) === 0
      if (kind === 4) return ''
      const parts = Array.from({ length: pick(4) }, () => make(depth - 1))
      return kind === 5 ? parts : Object.fromEntries(parts.map((p, i) => [`k${i + pick(2)}`, p]))
    }
    /** Every part of `now` that equals the one in the same place of `old` is that very object. */
    const check = (old: unknown, now: unknown): void => {
      if (JSON.stringify(old) === JSON.stringify(now)) return expect(now).toBe(old)
      if (!old || !now || typeof old !== 'object' || typeof now !== 'object' || Array.isArray(old) !== Array.isArray(now)) return
      for (const k of Object.keys(now)) if (Object.hasOwn(old, k)) check((old as never)[k], (now as never)[k])
    }
    let differed = 0
    for (let i = 0; i < 3000; i++) {
      const old = make(4)
      const now = pick(3) ? make(4) : (JSON.parse(JSON.stringify(old)) as unknown)
      const [was, is] = [JSON.stringify(old), JSON.stringify(now)]
      const got = keepSame(old, now)
      expect(got).toEqual(now)
      expect([JSON.stringify(old), JSON.stringify(now)]).toEqual([was, is])
      if (was !== is) differed++
      check(old, got)
    }
    expect(differed).toBeGreaterThan(1000)
  })

  it('takes a list for a list, a missing part for missing, and an odd name for a name', () => {
    expect(keepSame<unknown>({ 0: 'a' }, ['a'])).toEqual(['a'])
    expect(keepSame<unknown>([], {})).toEqual({})
    expect(keepSame<object>({ a: 1, b: undefined }, { a: 1 })).toEqual({ a: 1 })
    expect(Object.keys(keepSame<object>({ a: 1, b: undefined }, { a: 1 }))).toEqual(['a'])
    const odd = JSON.parse('{"__proto__":{"x":[1]},"y":2}') as object
    const got = keepSame(odd, JSON.parse('{"__proto__":{"x":[1]},"y":3}') as object)
    expect(JSON.stringify(got)).toBe('{"__proto__":{"x":[1]},"y":3}')
    expect(Object.getPrototypeOf(got)).toBe(Object.prototype)
  })
})
