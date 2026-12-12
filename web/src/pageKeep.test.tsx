// @vitest-environment happy-dom
// Back on a page from another tab (phase 8, slice M): every page that read something on mount draws the last answer at once
// and reads it again behind it; a late answer of a page left behind never replaces a newer kept one; what the person chose
// (a filter, a tab, a sub-view) comes back. One scenario per kept answer.
import { act, createElement } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, describe, expect, it, vi } from 'vitest'

const getJson = vi.fn()
vi.mock('./api', async (orig) => ({ ...(await orig<typeof import('./api')>()), getJson: (p: string) => getJson(p) }))
vi.mock('./store', async (orig) => ({
  ...(await orig<typeof import('./store')>()),
  useLiveTopics: () => {},
  useSnapshot: () => ({ state: null, loaded: true, connected: true, dropped: false, error: false, fatal: false })
}))

const { KeptCache, forgetChoices, useKept } = await import('./kept')
const { ApiError } = await import('./api')
const { emitTopic } = await import('./liveBus')
const runs = await import('./useRuns')
const gpus = await import('./useGpus')
const datasets = await import('./useDatasets')
const compare = await import('./useCompare')
const tests = await import('./useTests')
const fleetQ = await import('./useFleetQueue')
const train = await import('./trainData')
const { schemaFixture, optionsFixture } = await import('./trainFixtures')

afterEach(() => {
  runs.forgetRunsList()
  gpus.forgetGpuRoutes()
  datasets.forgetDatasetKeep()
  compare.forgetCompareKeep()
  tests.forgetTestKeep()
  fleetQ.forgetFleetQueue()
  train.forgetFetched()
  forgetChoices()
  getJson.mockReset()
})

interface Deferred { p: Promise<void>; go: () => void }
const deferred = (): Deferred => {
  let go: () => void = () => undefined
  const p = new Promise<void>((r) => { go = r })
  return { p, go }
}

function mountHook<T>(fn: () => T) {
  const seen: T[] = []
  function Probe() {
    seen.push(fn())
    return null
  }
  const host = document.createElement('div')
  document.body.appendChild(host)
  const root = createRoot(host)
  const ready = act(async () => { root.render(createElement(Probe)) })
  return {
    seen,
    ready,
    first: () => seen[0],
    last: () => seen[seen.length - 1],
    unmount: () => { act(() => root.unmount()); host.remove() }
  }
}

type Which = 'A' | 'B'

/**
 * The two scenarios every kept answer has. `reply(path, which)` is what the server says for answer A (older) or B (newer);
 * `show` is what the page draws (null while it says "Loading").
 */
function scenario(name: string, o: { hook: () => unknown; reply: (path: string, which: Which) => unknown; show: (v: unknown) => unknown; A: unknown; B: unknown }) {
  const serve = (which: Which, d?: Deferred) => {
    getJson.mockImplementation((p: string) => (d ? d.p.then(() => o.reply(p, which)) : Promise.resolve(o.reply(p, which))))
  }
  const never = () => { getJson.mockImplementation(() => new Promise(() => undefined)) }

  const serve404 = (d: Deferred) => {
    getJson.mockImplementation(() => d.p.then(() => { throw new ApiError(404, 'not_found', 'gone') }))
  }

  describe(`${name} keeps its last answer`, () => {
    it('a late 404 of a page left behind does not delete a newer kept answer', async () => {
      const late = deferred()
      serve404(late)
      const m1 = mountHook(o.hook)
      await m1.ready
      m1.unmount()
      serve('B')
      const m2 = mountHook(o.hook)
      await m2.ready
      m2.unmount()
      await act(async () => { late.go(); await Promise.resolve() })
      never()
      const m3 = mountHook(o.hook)
      await m3.ready
      expect(o.show(m3.first())).toEqual(o.B)
      m3.unmount()
    })

    it('shows "loading" only the first time; the next page draws the kept answer at once, then the fresh one', async () => {
      serve('A')
      const m1 = mountHook(o.hook)
      await m1.ready
      expect(o.show(m1.first())).toBeNull()
      expect(o.show(m1.last())).toEqual(o.A)
      m1.unmount()

      serve('B')
      const m2 = mountHook(o.hook)
      await m2.ready
      expect(o.show(m2.first())).toEqual(o.A) // the kept answer, no "Loading"
      expect(o.show(m2.last())).toEqual(o.B) // then the fresh one
      m2.unmount()
    })

    it('a page left behind whose answer comes late does not replace a newer kept answer', async () => {
      const late = deferred()
      serve('A', late)
      const m1 = mountHook(o.hook)
      await m1.ready // its fetch is still on its way
      m1.unmount()
      serve('B')
      const m2 = mountHook(o.hook)
      await m2.ready // the newer page fetches and keeps B
      m2.unmount()
      await act(async () => { late.go(); await Promise.resolve() })
      never()
      const m3 = mountHook(o.hook)
      await m3.ready
      expect(o.show(m3.first())).toEqual(o.B) // the newer answer, not the late one
      m3.unmount()
    })
  })
}

// ---------------------------------------------------------------- the small tools

describe('KeptCache', () => {
  it('keeps the newest keys only', () => {
    const c = new KeptCache<number>(3)
    for (let i = 0; i < 5; i++) c.set(`k${i}`, i)
    expect(c.size).toBe(3)
    expect(c.get('k0')).toBeUndefined()
    expect(c.get('k4')).toBe(4)
  })
  it('only the newest fetch of a key may put; a set or a drop outranks a fetch still on its way', () => {
    const c = new KeptCache<string>()
    const a = c.begin('x')
    const b = c.begin('x')
    expect(c.put('x', b, 'new')).toBe(true)
    expect(c.put('x', a, 'old')).toBe(false)
    expect(c.get('x')).toBe('new')
    const d = c.begin('x')
    c.set('x', 'live')
    expect(c.put('x', d, 'stale')).toBe(false)
    expect(c.get('x')).toBe('live')
    const e = c.begin('x')
    c.drop('x')
    expect(c.put('x', e, 'late')).toBe(false)
    expect(c.get('x')).toBeUndefined()
  })
  it('never shows another key', () => {
    const c = new KeptCache<string>()
    c.set('a', 'A')
    expect(c.get('b')).toBeUndefined()
  })
})

describe('useKept', () => {
  it('a choice comes back when the page is shown again, per key, and another key has its own', async () => {
    const m1 = mountHook(() => useKept('page:a', 'start'))
    await m1.ready
    expect(m1.last()[0]).toBe('start')
    await act(async () => { m1.last()[1]('chosen') })
    expect(m1.last()[0]).toBe('chosen')
    m1.unmount()
    const m2 = mountHook(() => useKept('page:a', 'start'))
    await m2.ready
    expect(m2.first()[0]).toBe('chosen')
    m2.unmount()
    const m3 = mountHook(() => useKept('page:b', 'start'))
    await m3.ready
    expect(m3.first()[0]).toBe('start')
    m3.unmount()
  })
  it('a functional update is kept too, and forgetChoices starts clean', async () => {
    const m1 = mountHook(() => useKept('page:n', 1))
    await m1.ready
    await act(async () => { m1.last()[1]((n) => n + 4) })
    m1.unmount()
    const m2 = mountHook(() => useKept('page:n', 1))
    await m2.ready
    expect(m2.first()[0]).toBe(5)
    m2.unmount()
    forgetChoices()
    const m3 = mountHook(() => useKept('page:n', 1))
    await m3.ready
    expect(m3.first()[0]).toBe(1)
    m3.unmount()
  })
  it('a key that changes on a mounted component shows that key\'s choice, and later updates go to the new key', async () => {
    const out: { v: number; set: (n: number) => void }[] = []
    function P({ k }: { k: string }) {
      const [v, set] = useKept(k, 0)
      out.push({ v, set })
      return null
    }
    const host = document.createElement('div')
    document.body.appendChild(host)
    const root = createRoot(host)
    await act(async () => { root.render(createElement(P, { k: 'k1' })) })
    await act(async () => { out[out.length - 1].set(7) })
    expect(out[out.length - 1].v).toBe(7)
    await act(async () => { root.render(createElement(P, { k: 'k2' })) }) // the same component, another key
    expect(out[out.length - 1].v).toBe(0)
    await act(async () => { out[out.length - 1].set(3) })
    expect(out[out.length - 1].v).toBe(3)
    await act(async () => { root.render(createElement(P, { k: 'k1' })) })
    expect(out[out.length - 1].v).toBe(7) // k1 kept its own, k2's update did not leak into it
    await act(async () => { root.render(createElement(P, { k: 'k2' })) })
    expect(out[out.length - 1].v).toBe(3)
    act(() => root.unmount())
    host.remove()
  })
})
// ---------------------------------------------------------------- the Run page and its views

scenario('the run status', {
  hook: () => runs.useRunStatus('r1'),
  reply: (_p, w) => ({ id: 'r1', canonical: 'r1', state: 'running', status: { step: w === 'A' ? 1 : 2 } }),
  show: (v) => { const s = v as { loaded: boolean; data: { status?: { step?: number } } | null }; return s.loaded ? s.data?.status?.step ?? null : null },
  A: 1,
  B: 2
})

scenario('the run pictures', {
  hook: () => runs.useRunPictures('r1', true),
  reply: (_p, w) => ({ rev: w, probes: [], samples: [], newest: [], source: 'x' }),
  show: (v) => { const s = v as { loaded: boolean; data: { rev: string } | null }; return s.loaded ? s.data?.rev ?? null : null },
  A: 'A',
  B: 'B'
})

scenario('a run route (maps, saved files)', {
  hook: () => runs.useRunRoute<{ n: string }>('r1', '/maps', true),
  reply: (_p, w) => ({ n: w }),
  show: (v) => { const s = v as { loaded: boolean; data: { n: string } | null }; return s.loaded ? s.data?.n ?? null : null },
  A: 'A',
  B: 'B'
})

scenario('the run log', {
  hook: () => runs.useRunLog('r1', true, false),
  reply: (_p, w) => ({ lines: [`line ${w}`], console: [] }),
  show: (v) => { const s = v as { loaded: boolean; lines: string[] }; return s.loaded ? s.lines.join('|') : null },
  A: 'line A',
  B: 'line B'
})

describe('the run views never show another run', () => {
  it('a kept answer of one run is not drawn for another run', async () => {
    getJson.mockImplementation(() => Promise.resolve({ rev: 'one', probes: [], samples: [], newest: [], source: 'x' }))
    const m1 = mountHook(() => runs.useRunPictures('r1', true))
    await m1.ready
    m1.unmount()
    getJson.mockImplementation(() => new Promise(() => undefined))
    const m2 = mountHook(() => runs.useRunPictures('r2', true))
    await m2.ready
    expect(m2.first().data).toBeNull()
    expect(m2.first().loaded).toBe(false)
    m2.unmount()
  })
  it('a run that is gone (404) is not kept', async () => {
    const { ApiError } = await import('./api')
    getJson.mockImplementationOnce(() => Promise.resolve({ id: 'r1', canonical: 'r1', state: 'done' }))
    const m1 = mountHook(() => runs.useRunStatus('r1'))
    await m1.ready
    m1.unmount()
    getJson.mockImplementationOnce(() => Promise.reject(new ApiError(404, 'not_found', 'No such run')))
    const m2 = mountHook(() => runs.useRunStatus('r1'))
    await m2.ready
    m2.unmount()
    getJson.mockImplementation(() => new Promise(() => undefined))
    const m3 = mountHook(() => runs.useRunStatus('r1'))
    await m3.ready
    expect(m3.first().loaded).toBe(false)
    m3.unmount()
  })
})

// ---------------------------------------------------------------- the GPUs place

scenario('a GPUs route', {
  hook: () => gpus.useRoute<{ n: string }>('/api/v1/vast/spend'),
  reply: (_p, w) => ({ n: w }),
  show: (v) => { const s = v as { loaded: boolean; data: { n: string } | null }; return s.loaded ? s.data?.n ?? null : null },
  A: 'A',
  B: 'B'
})

describe('a GPUs route is kept per address', () => {
  it('another address does not show it', async () => {
    getJson.mockImplementation(() => Promise.resolve({ n: 'spend' }))
    const m1 = mountHook(() => gpus.useRoute<{ n: string }>('/api/v1/vast/spend'))
    await m1.ready
    m1.unmount()
    getJson.mockImplementation(() => new Promise(() => undefined))
    const m2 = mountHook(() => gpus.useRoute<{ n: string }>('/api/v1/vast/filters'))
    await m2.ready
    expect(m2.first().data).toBeNull()
    m2.unmount()
  })
})

// ---------------------------------------------------------------- the Datasets place

scenario('the dataset list', {
  hook: () => datasets.useDatasetList(),
  reply: (_p, w) => ({ datasets: w === 'A' ? [{ id: 'a' }] : [{ id: 'a' }, { id: 'b' }], root: 'D:/Datasets' }),
  show: (v) => { const s = v as { list: unknown[] | null; loading: boolean }; return s.list ? s.list.length : null },
  A: 1,
  B: 2
})

scenario('the dataset pictures', {
  hook: () => datasets.usePictures('d1', 0, true),
  reply: (_p, w) => ({ total: w === 'A' ? 3 : 4, pictures: [] }),
  show: (v) => (v as { data: { total: number } | null }).data?.total ?? null,
  A: 3,
  B: 4
})

describe('the dataset pictures never overwrite a caption box', () => {
  it('the kept page is drawn with askedAt 0, so no caption box takes its text', async () => {
    getJson.mockImplementation(() => Promise.resolve({ total: 3, pictures: [] }))
    const m1 = mountHook(() => datasets.usePictures('d1', 0, true))
    await m1.ready
    expect(m1.last().askedAt).toBeGreaterThan(0)
    m1.unmount()
    getJson.mockImplementation(() => new Promise(() => undefined))
    const m2 = mountHook(() => datasets.usePictures('d1', 0, true))
    await m2.ready
    expect(m2.first().data?.total).toBe(3)
    expect(m2.first().askedAt).toBe(0)
    m2.unmount()
  })
})

scenario('the look scores', {
  hook: () => datasets.useLook('d1', true, null),
  reply: (_p, w) => ({ n: w }),
  show: (v) => (v as { look: { n: string } | null }).look?.n ?? null,
  A: 'A',
  B: 'B'
})

// ---------------------------------------------------------------- Compare

scenario('the Compare run columns', {
  hook: () => compare.useCompareRuns(['r1']),
  reply: (p, w) => (p.endsWith('/status') ? { id: 'r1', canonical: 'r1', state: 'done', status: { step: w === 'A' ? 1 : 2 } } : { rev: w, probes: [], samples: [], newest: [], source: 'x' }),
  show: (v) => { const s = (v as Record<string, { loaded: boolean; answer: { status?: { step?: number } } | null }>).r1; return s?.loaded ? s.answer?.status?.step ?? null : null },
  A: 1,
  B: 2
})

scenario('the race configurations', {
  hook: () => compare.useRaceConfigs(['r1']),
  reply: (_p, w) => ({ n: w, configs: [{ state: 'done' }] }),
  show: (v) => { const s = (v as Record<string, { loaded: boolean; data: { n?: string } | null }>).r1; return s?.loaded ? s.data?.n ?? null : null },
  A: 'A',
  B: 'B'
})

scenario('the common scale', {
  hook: () => compare.useScale(['r1', 'r2'], true, ''),
  reply: (_p, w) => ({ n: w, scale: {}, runs: {}, own: [], unknown: [] }),
  show: (v) => (v as { data: { n?: string } | null }).data?.n ?? null,
  A: 'A',
  B: 'B'
})

// ---------------------------------------------------------------- Test pages

scenario('a test page', {
  hook: () => tests.useTestView('this-pc', 't1'),
  reply: (_p, w) => ({ n: w, active: false }),
  show: (v) => { const s = v as { loaded: boolean; view: { n?: string } | null }; return s.loaded ? s.view?.n ?? null : null },
  A: 'A',
  B: 'B'
})

scenario('the list of earlier tests', {
  hook: () => tests.useTestsList(40),
  reply: (_p, w) => ({ tests: w === 'A' ? [{ id: 'a' }] : [{ id: 'a' }, { id: 'b' }] }),
  show: (v) => { const s = v as { loaded: boolean; tests: unknown[] }; return s.loaded ? s.tests.length : null },
  A: 1,
  B: 2
})

scenario('the options of a test target', {
  hook: () => tests.useTestOptions(['r1'], {}, 'this-pc'),
  reply: (_p, w) => ({ n: w }),
  show: (v) => (v as { data: { n?: string } | null }).data?.n ?? null,
  A: 'A',
  B: 'B'
})

// ---------------------------------------------------------------- the Runs page's Fleet queue

scenario('the Fleet queue', {
  hook: () => fleetQ.useFleetQueue(true),
  reply: (_p, w) => ({ n: w }),
  show: (v) => { const s = v as { loaded: boolean; data: { n?: string } | null }; return s.loaded ? s.data?.n ?? null : null },
  A: 'A',
  B: 'B'
})

// ---------------------------------------------------------------- the Train page

describe('the Train page', () => {
  it('the settings list and what this machine offers are drawn at once on the second visit', async () => {
    getJson.mockImplementation((p: string) => Promise.resolve(p.endsWith('/schema') ? schemaFixture() : optionsFixture))
    const m1 = mountHook(() => ({ s: train.useSchema().schema, o: train.useTrainOptions() }))
    await m1.ready
    expect(m1.first().s).toBeNull()
    expect(m1.last().s).not.toBeNull()
    m1.unmount()
    getJson.mockImplementation(() => new Promise(() => undefined))
    const m2 = mountHook(() => ({ s: train.useSchema().schema, o: train.useTrainOptions() }))
    await m2.ready
    expect(m2.first().s).not.toBeNull() // no "Loading the settings."
    expect(m2.first().o).not.toBeNull()
    m2.unmount()
  })
})

scenario('the Train page datasets list', {
  hook: () => train.useDatasets(),
  reply: (_p, w) => ({ datasets: w === 'A' ? [{ path: 'a' }] : [{ path: 'a' }, { path: 'b' }] }),
  show: (v) => { const s = v as { list: unknown[] | null }; return s.list ? s.list.length : null },
  A: 1,
  B: 2
})

// ---------------------------------------------------------------- review fixes

describe('a current 404 clears what was kept and shown', () => {
  it('a GPUs route that is gone is not drawn again on return, and its visible data goes', async () => {
    getJson.mockImplementation(() => Promise.resolve({ n: 'old' }))
    const m1 = mountHook(() => gpus.useRoute<{ n: string }>('/api/v1/vast/spend'))
    await m1.ready
    expect(m1.last().data?.n).toBe('old')
    getJson.mockImplementation(() => Promise.reject(new ApiError(404, 'not_found', 'gone')))
    await act(async () => { m1.last().reload() })
    expect(m1.last().data).toBeNull()
    expect(m1.last().missing).toBe(true)
    m1.unmount()
    getJson.mockImplementation(() => new Promise(() => undefined))
    const m2 = mountHook(() => gpus.useRoute<{ n: string }>('/api/v1/vast/spend'))
    await m2.ready
    expect(m2.first().data).toBeNull()
    m2.unmount()
  })
  it('dataset pictures and look scores that answer 404 are dropped and not shown', async () => {
    getJson.mockImplementation(() => Promise.resolve({ total: 3, pictures: [], n: 1 }))
    const p1 = mountHook(() => ({ p: datasets.usePictures('d1', 0, true), l: datasets.useLook('d1', true, null) }))
    await p1.ready
    expect(p1.last().p.data?.total).toBe(3)
    getJson.mockImplementation(() => Promise.reject(new ApiError(404, 'not_found', 'gone')))
    await act(async () => { p1.last().p.reload(); p1.last().l.reload() })
    expect(p1.last().p.data).toBeNull()
    expect(p1.last().l.look).toBeNull()
    p1.unmount()
    getJson.mockImplementation(() => new Promise(() => undefined))
    const p2 = mountHook(() => ({ p: datasets.usePictures('d1', 0, true), l: datasets.useLook('d1', true, null) }))
    await p2.ready
    expect(p2.first().p.data).toBeNull()
    expect(p2.first().l.look).toBeNull()
    p2.unmount()
  })
})

describe('the run log and live lines', () => {
  it('live lines that come before the first read are kept, and the older read does not replace them on return', async () => {
    const late = deferred()
    getJson.mockImplementation(() => late.p.then(() => ({ lines: ['old'], console: [] })))
    const m1 = mountHook(() => runs.useRunLog('r1', true, true))
    await m1.ready
    await act(async () => { emitTopic('run.log', { id: 'r1', append: ['live'] }) })
    expect(m1.last().lines).toEqual(['live'])
    await act(async () => { late.go(); await Promise.resolve() })
    m1.unmount()
    getJson.mockImplementation(() => new Promise(() => undefined))
    const m2 = mountHook(() => runs.useRunLog('r1', true, true))
    await m2.ready
    expect(m2.first().lines).toEqual(['live'])
    m2.unmount()
  })
})

describe('the runs list and the queue topic', () => {
  it('a queue event that came while a read was out is not replaced by the older queue in that read', async () => {
    const late = deferred()
    const queue = (tag: string) => ({ paused: false, waiting: [], recent: [], after: null, autostop: null, tag })
    getJson.mockImplementationOnce(() => Promise.resolve({ rev: '1', runs: [], queue: queue('first'), history: {} }))
    const m1 = mountHook(() => runs.useRunsList())
    await m1.ready
    getJson.mockImplementation(() => late.p.then(() => ({ rev: '2', runs: [], queue: queue('older'), history: {} })))
    await act(async () => { m1.last().reload() })
    await act(async () => { emitTopic('queue', queue('newer')) })
    await act(async () => { late.go(); await Promise.resolve() })
    expect((m1.last().data?.queue as unknown as { tag: string }).tag).toBe('newer')
    m1.unmount()
    getJson.mockImplementation(() => new Promise(() => undefined))
    const m2 = mountHook(() => runs.useRunsList())
    await m2.ready
    expect((m2.first().data?.queue as unknown as { tag: string }).tag).toBe('newer')
    m2.unmount()
  })
})