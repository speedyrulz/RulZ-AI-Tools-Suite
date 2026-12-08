import { describe, expect, it } from 'vitest'
import { ApiError } from './api'
import { DraftStore, TYPED_MS, type Env } from './draftStore'
import type { Draft, PatchAnswer } from './trainTypes'
import { draftFixture } from './trainFixtures'

type Call = { method: string; path: string; body?: unknown }

/** A store on a fake network: `handlers` answer the calls in order; timers run when the test says. */
function rig(first: Draft | null = draftFixture(), handlers: ((c: Call) => unknown)[] = []) {
  const calls: Call[] = []
  const toasts: string[] = []
  const timers = new Map<number, () => void>()
  let next = 1
  const answer = (c: Call): unknown => {
    calls.push(c)
    if (c.method === 'GET' && handlers.length === 0) return first
    const h = handlers.shift()
    if (!h) throw new Error(`unexpected ${c.method} ${c.path}`)
    return h(c)
  }
  const env: Env = {
    net: {
      get: async (path) => {
        const r = answer({ method: 'GET', path })
        if (r instanceof Error) throw r
        return r as never
      },
      send: async (method, path, body) => {
        const r = answer({ method, path, body })
        if (r instanceof Error) throw r
        return r as never
      }
    },
    setTimer: (fn) => { const id = next++; timers.set(id, fn); return id },
    clearTimer: (h) => { timers.delete(h as number) },
    notify: (t) => { toasts.push(t) }
  }
  const store = new DraftStore(env)
  if (first) store.adopt(first)
  const runTimers = () => { const all = [...timers.values()]; timers.clear(); all.forEach((f) => f()) }
  return { store, calls, toasts, timers, runTimers }
}

const ok = (d: Draft, extra: Partial<PatchAnswer> = {}) => () => ({ ...d, ...extra })
const bumped = (d: Draft, set: Record<string, unknown>, rev = d.rev + 1): Draft => ({ ...d, rev, values: { ...d.values, ...set } })
const rev409 = (d: Draft) => new ApiError(409, 'rev', 'The draft changed', { error: 'rev', draft: d })

describe('DraftStore', () => {
  it('sends a switch at once, on the draft id and rev', async () => {
    const d = draftFixture()
    const r = rig(d, [ok(bumped(d, { dora: true }))])
    r.store.set('dora', true)
    await r.store.settle()
    expect(r.calls).toEqual([{ method: 'PATCH', path: '/api/v1/draft', body: { rev: 12, id: '9f2c41d07ab35e61', set: { dora: true } } }])
    expect(r.store.current()?.rev).toBe(13)
    expect(r.store.current()?.values.dora).toBe(true)
  })

  it('sends no id while the draft has none (draft version 1)', async () => {
    const d = draftFixture({ id: undefined, version: 1 })
    const r = rig(d, [ok(bumped(d, { dora: true }))])
    r.store.set('dora', true)
    await r.store.settle()
    expect(r.calls[0].body).toEqual({ rev: 12, set: { dora: true } })
  })

  it('sends nothing for a box that holds what the draft holds (32 and 32.0)', async () => {
    const r = rig(draftFixture(), [])
    r.store.set('lora_rank', 32.0, true)
    r.store.set('lora_rank', 32)
    await r.store.settle()
    expect(r.calls).toEqual([])
    expect(r.store.getSnapshot().busy).toBe(false)
  })

  it('takes a number back to the draft value before the 400 ms are over: nothing goes out', async () => {
    const r = rig(draftFixture(), [])
    r.store.set('lora_rank', 33, true)
    r.store.set('lora_rank', 32, true)
    r.runTimers()
    await r.store.settle()
    expect(r.calls).toEqual([])
  })

  it('waits 400 ms after the last key for a typed box, and sends at once on flush', async () => {
    const d = draftFixture()
    const r = rig(d, [ok(bumped(d, { lora_rank: 64 }))])
    r.store.set('lora_rank', 6, true)
    r.store.set('lora_rank', 64, true)
    expect(TYPED_MS).toBe(400)
    expect(r.timers.size).toBe(1)
    expect(r.calls).toEqual([])
    expect(r.store.getSnapshot().shown.lora_rank).toBe(64)
    await r.store.flush()
    expect(r.calls).toHaveLength(1)
    expect((r.calls[0].body as { set: Record<string, unknown> }).set).toEqual({ lora_rank: 64 })
    expect(r.timers.size).toBe(0)
  })

  it('sends an emptied number box as null', async () => {
    const d = draftFixture()
    const r = rig(d, [ok(bumped(d, { lora_rank: null }))])
    r.store.set('lora_rank', null, true)
    await r.store.flush()
    expect((r.calls[0].body as { set: Record<string, unknown> }).set).toEqual({ lora_rank: null })
  })

  it('on a 409 rev takes the newer draft and sends the pending change again on it', async () => {
    const d = draftFixture()
    const newer = bumped(d, { learning_rate: 0.5 }, 14)
    const r = rig(d, [() => rev409(newer), ok(bumped(newer, { dora: true }, 15))])
    r.store.set('dora', true)
    await r.store.settle()
    expect(r.calls.map((c) => (c.body as { rev?: number } | undefined)?.rev)).toEqual([12, 14])
    expect(r.store.current()?.rev).toBe(15)
    expect(r.store.current()?.values.learning_rate).toBe(0.5)
    expect(r.store.current()?.values.dora).toBe(true)
  })

  it('drops the replayed change when the newer draft already holds it', async () => {
    const d = draftFixture()
    const newer = bumped(d, { dora: true }, 13)
    const r = rig(d, [() => rev409(newer)])
    r.store.set('dora', true)
    await r.store.settle()
    expect(r.calls).toHaveLength(1)
    expect(r.store.getSnapshot().busy).toBe(false)
  })

  it('gives up after repeated 409s and says so', async () => {
    const d = draftFixture()
    const hs = Array.from({ length: 8 }, (_, i) => () => rev409(bumped(d, { learning_rate: i }, 20 + i)))
    const r = rig(d, hs)
    r.store.set('dora', true)
    await r.store.settle()
    expect(r.toasts.join(' ')).toContain('keep changing')
    expect(r.store.getSnapshot().busy).toBe(false)
  })

  it('one PATCH at a time: a change made while one is out goes after it, on its answer', async () => {
    const d = draftFixture()
    const first = bumped(d, { dora: true })
    const r = rig(d, [ok(first), ok(bumped(first, { element_boost: true }))])
    r.store.set('dora', true)
    r.store.set('element_boost', true)
    await r.store.settle()
    expect(r.calls).toHaveLength(2)
    expect(r.calls[0].body).toMatchObject({ rev: 12, set: { dora: true } })
    expect(r.calls[1].body).toMatchObject({ rev: 13, set: { element_boost: true } })
  })

  it('shows what skipped, overridden, notices and errors say', async () => {
    const d = draftFixture()
    const r = rig(d, [ok(d, {
      skipped: [{ key: 'learning_rate', reason: 'greyed out' }, { key: 'lora_rank', reason: 'not a number' }],
      overridden: ['network_type'],
      notices: [{ type: 'info', message: 'Model changed' }],
      errors: ['ValueError: handler failed']
    })])
    r.store.set('learning_rate', 0.5)
    await r.store.settle()
    const m = r.store.getSnapshot().marks
    expect(m.learning_rate[0]).toEqual({ kind: 'skipped', text: 'Not changed: this setting is greyed out right now.' })
    expect(m.lora_rank[0].text).toContain('not a number')
    expect(m.network_type[0].kind).toBe('overridden')
    expect(r.toasts).toEqual(['Model changed', 'ValueError: handler failed'])
    r.store.set('learning_rate', 0.7)
    expect(r.store.getSnapshot().marks.learning_rate).toBeUndefined()
  })

  it('takes a reset on the same route, and says a version 1 server cannot', async () => {
    const d = draftFixture()
    const r = rig(d, [ok(bumped(d, { lora_alpha: 32 }))])
    r.store.reset('lora_alpha')
    await r.store.settle()
    expect(r.calls[0].body).toEqual({ rev: 12, id: '9f2c41d07ab35e61', reset: ['lora_alpha'] })
    const old = rig(draftFixture({ id: undefined, version: 1 }), [])
    old.store.reset('lora_alpha')
    expect(old.calls).toEqual([])
    expect(old.toasts[0]).toContain('cannot reset')
  })

  it('on a version 1 refusal of some keys, says so under them and sends the rest', async () => {
    const d = draftFixture({ id: undefined, version: 1 })
    const refuse = () => new ApiError(400, 'bad_request', 'Refused', { error: 'bad_request', keys: ['device'] })
    const r = rig(d, [refuse, ok(bumped(d, { dora: true }))])
    r.store.set('device', 'cpu', true)
    r.store.set('dora', true, true)
    await r.store.flush()
    expect(r.calls).toHaveLength(2)
    expect((r.calls[1].body as { set: Record<string, unknown> }).set).toEqual({ dora: true })
    expect(r.store.getSnapshot().marks.device[0].kind).toBe('old')
  })

  it('fetches again for a live pair it does not hold, and not for the one it holds', async () => {
    const d = draftFixture()
    const r = rig(d, [ok(bumped(d, {}, 13))])
    r.store.seen({ id: d.id, rev: 12 })
    await Promise.resolve()
    expect(r.calls).toEqual([])
    r.store.seen({ id: d.id, rev: 13 })
    await Promise.resolve()
    await Promise.resolve()
    expect(r.calls).toEqual([{ method: 'GET', path: '/api/v1/draft' }])
    r.store.seen({ id: 'other', rev: 1 })
    r.store.seen(null)
  })

  it('does not step back to an older rev of the same draft', () => {
    const d = draftFixture()
    const r = rig(d, [])
    r.store.adopt({ ...d, rev: 10 })
    expect(r.store.current()?.rev).toBe(12)
    r.store.adopt({ ...d, id: 'new', rev: 0 })
    expect(r.store.current()?.id).toBe('new')
  })

  it('reports a server with no draft (503) and a failed read', async () => {
    const a = rig(null, [() => new ApiError(503, 'draft', 'No draft in this server')])
    await a.store.load()
    expect(a.store.getSnapshot()).toMatchObject({ loaded: true, unavailable: true, draft: null })
    const b = rig(null, [() => new ApiError(500, 'x', 'boom')])
    await b.store.load()
    expect(b.store.getSnapshot()).toMatchObject({ unavailable: false, error: 'boom' })
  })

  it('tells the person when a change could not be sent, and reads the draft again', async () => {
    const d = draftFixture()
    const r = rig(d, [() => new ApiError(500, 'draft', 'The change could not be applied'), () => d])
    r.store.set('dora', true)
    await r.store.settle()
    expect(r.toasts).toEqual(['The change could not be applied'])
    expect(r.calls[1]).toEqual({ method: 'GET', path: '/api/v1/draft' })
    expect(r.store.getSnapshot().shown).toEqual({})
  })
})

const tick = () => new Promise<void>((r) => setTimeout(r, 0))

describe('DraftStore, the fix round', () => {
  it('settle says false when a change could not be sent, true when it was', async () => {
    const d = draftFixture()
    const bad = rig(d, [() => new ApiError(500, 'draft', 'The change could not be applied'), () => d])
    bad.store.set('dora', true)
    expect(await bad.store.settle()).toBe(false)
    const good = rig(d, [ok(bumped(d, { dora: true }))])
    good.store.set('dora', true)
    expect(await good.store.settle()).toBe(true)
  })

  it('drops the answer of a GET that started before a newer draft (another id) was adopted', async () => {
    const a = draftFixture()
    const b = draftFixture({ id: 'bbbb', rev: 1 })
    let resolveGet: (d: Draft) => void = () => undefined
    let gets = 0
    let sends = 0
    const env: Env = {
      net: {
        get: () => new Promise((res) => { gets++; resolveGet = res as (d: Draft) => void }),
        send: async () => {
          if (sends++ === 0) throw rev409(b)
          return { ...b, rev: 2 } as never
        }
      },
      setTimer: () => 0,
      clearTimer: () => undefined,
      notify: () => undefined
    }
    const store = new DraftStore(env)
    store.adopt(a)
    const slow = store.load()
    store.set('dora', true)
    await store.settle()
    expect(store.current()?.id).toBe('bbbb')
    resolveGet(a)
    await slow
    expect(store.current()?.id).toBe('bbbb')
    expect(store.current()?.rev).toBe(2)
    // dropped, so the page asks again, once; that answer is taken
    expect(gets).toBe(2)
    resolveGet({ ...b, rev: 3 })
    await tick()
    expect(store.current()?.rev).toBe(3)
    expect(gets).toBe(2)
  })

  it('sends a typed value only when its own wait is over, even if another change goes out first', async () => {
    const d = draftFixture()
    const first = bumped(d, { dora: true })
    const r = rig(d, [ok(first), ok(bumped(first, { lora_rank: 64 }))])
    r.store.set('lora_rank', 64, true)
    r.store.set('dora', true)
    await tick()
    expect(r.calls).toHaveLength(1)
    expect((r.calls[0].body as { set: Record<string, unknown> }).set).toEqual({ dora: true })
    expect(r.store.getSnapshot().shown.lora_rank).toBe(64)
    r.runTimers()
    await r.store.settle()
    expect(r.calls).toHaveLength(2)
    expect((r.calls[1].body as { set: Record<string, unknown> }).set).toEqual({ lora_rank: 64 })
  })

  it('a flush (leaving the page) sends a waiting typed change once, and its timer sends nothing more', async () => {
    const d = draftFixture()
    const r = rig(d, [ok(bumped(d, { lora_rank: 64 }))])
    r.store.set('lora_rank', 64, true)
    await r.store.flush()
    r.runTimers()
    await r.store.settle()
    expect(r.calls).toHaveLength(1)
    expect((r.calls[0].body as { set: Record<string, unknown> }).set).toEqual({ lora_rank: 64 })
  })

  it('after too many 409s drops only the change that kept failing, and sends the newer one', async () => {
    const d = draftFixture()
    const hs: ((c: Call) => unknown)[] = Array.from({ length: 6 }, (_, i) => () => rev409(bumped(d, { learning_rate: i }, 20 + i)))
    hs.push(ok(bumped(d, { element_boost: true }, 40)))
    const r = rig(d, hs)
    r.store.set('dora', true)
    r.store.set('element_boost', true)
    expect(await r.store.settle()).toBe(false)
    expect(r.calls).toHaveLength(7)
    expect((r.calls[6].body as { set: Record<string, unknown> }).set).toEqual({ element_boost: true })
    expect(r.toasts.join(' ')).toContain('keep changing')
    expect(r.toasts.join(' ')).toContain('dora')
    expect(r.store.getSnapshot().busy).toBe(false)
  })
})

/** A store whose GETs and PATCHes are answered by the test, when it likes. */
function manual(first: Draft) {
  const sends: { body: { set?: Record<string, unknown>; rev: number }; ok: (d: unknown) => void; fail: (e: unknown) => void }[] = []
  const gets: { ok: (d: Draft) => void; fail: (e: unknown) => void }[] = []
  const toasts: string[] = []
  const env: Env = {
    net: {
      get: () => new Promise((ok, fail) => { gets.push({ ok: ok as (d: Draft) => void, fail }) }),
      send: (_m, _p, body) => new Promise((ok, fail) => { sends.push({ body: body as never, ok: ok as (d: unknown) => void, fail }) })
    },
    setTimer: () => 0,
    clearTimer: () => undefined,
    notify: (t) => { toasts.push(t) }
  }
  const store = new DraftStore(env)
  store.adopt(first)
  return { store, sends, gets, toasts }
}

describe('DraftStore, fix round 2', () => {
  it('after a failed PATCH goes on with a change made while it was out', async () => {
    const d = draftFixture()
    const m = manual(d)
    m.store.set('dora', true)
    m.store.set('element_boost', true)
    expect(m.sends).toHaveLength(1)
    m.sends[0].fail(new ApiError(500, 'draft', 'boom'))
    await tick()
    m.gets.forEach((g) => g.ok(d))
    await tick()
    expect(m.sends).toHaveLength(2)
    expect(m.sends[1].body.set).toEqual({ element_boost: true })
    m.sends[1].ok(bumped(d, { element_boost: true }))
    await tick()
    expect(m.store.getSnapshot().busy).toBe(false)
  })

  it('the same for a flush that came while the failing PATCH was out', async () => {
    const d = draftFixture()
    const m = manual(d)
    m.store.set('dora', true)
    m.store.set('lora_rank', 64, true)
    void m.store.flush()
    m.sends[0].fail(new ApiError(500, 'draft', 'boom'))
    await tick()
    m.gets.forEach((g) => g.ok(d))
    await tick()
    expect(m.sends).toHaveLength(2)
    expect(m.sends[1].body.set).toEqual({ lora_rank: 64 })
  })

  it('for one draft id the rev decides: a higher rev is taken even when its GET started before an adoption', async () => {
    const d = draftFixture({ rev: 10 })
    const m = manual(d)
    m.store.set('dora', true)
    m.store.seen({ id: d.id, rev: 12 })
    expect(m.gets).toHaveLength(1)
    m.sends[0].ok(bumped(d, { dora: true }, 11))
    await tick()
    m.gets[0].ok(bumped(d, { dora: true, learning_rate: 0.5 }, 12))
    await tick()
    expect(m.store.current()?.rev).toBe(12)
    expect(m.store.current()?.values.learning_rate).toBe(0.5)
    // a lower rev is never taken
    m.store.adopt(bumped(d, {}, 11))
    expect(m.store.current()?.rev).toBe(12)
  })

  it('a key the person sets again leaves the retry streak: its newer value is not given up, and no error is shown', async () => {
    const d = draftFixture()
    let store!: DraftStore
    const hs: ((c: Call) => unknown)[] = Array.from({ length: 6 }, (_, i) => () => {
      if (i === 2) store.set('lora_rank', 65)
      return rev409(bumped(d, { learning_rate: i }, 20 + i))
    })
    hs.push(ok(bumped(d, { lora_rank: 65 }, 40)))
    const r = rig(d, hs)
    store = r.store
    r.store.set('lora_rank', 64)
    expect(await r.store.settle()).toBe(true)
    expect(r.toasts).toEqual([])
    expect((r.calls[r.calls.length - 1].body as { set: Record<string, unknown> }).set).toEqual({ lora_rank: 65 })
  })

  it('shows "Not saved" under a control whose change failed, until it is changed again', async () => {
    const d = draftFixture()
    const r = rig(d, [() => new ApiError(500, 'draft', 'The change could not be applied'), () => d])
    r.store.set('dora', true)
    await r.store.settle()
    expect(r.store.getSnapshot().marks.dora).toEqual([{ kind: 'failed', text: 'Not saved: The change could not be applied' }])
    r.store.set('dora', true)
    expect(r.store.getSnapshot().marks.dora).toBeUndefined()
  })

  it('shows "Not saved: the settings kept changing" for a change given up after 409s', async () => {
    const d = draftFixture()
    const hs: ((c: Call) => unknown)[] = Array.from({ length: 6 }, (_, i) => () => rev409(bumped(d, { learning_rate: i }, 20 + i)))
    const r = rig(d, hs)
    r.store.set('dora', true)
    await r.store.settle()
    expect(r.store.getSnapshot().marks.dora).toEqual([{ kind: 'failed', text: 'Not saved: the settings kept changing. Try again.' }])
  })
})

describe('DraftStore, fix round 3', () => {
  it('drops a PATCH answer for an old draft id that arrives after a newer draft was adopted, and asks again once', async () => {
    const a = draftFixture()
    const b = draftFixture({ id: 'bbbb', rev: 1 })
    const m = manual(a)
    m.store.set('dora', true)
    void m.store.load()
    m.gets[0].ok(b)
    await tick()
    expect(m.store.current()?.id).toBe('bbbb')
    m.sends[0].ok(bumped(a, { dora: true }, 13))
    await tick()
    expect(m.store.current()?.id).toBe('bbbb')
    expect(m.gets).toHaveLength(2)
  })

  it('shows no "Not saved" for a key that has a newer value, and a PATCH that goes through leaves none', async () => {
    const d = draftFixture()
    const m = manual(d)
    m.store.set('lora_rank', 64)
    m.store.set('lora_rank', 65)
    m.sends[0].fail(new ApiError(500, 'draft', 'boom'))
    await tick()
    m.gets.forEach((g) => g.ok(d))
    await tick()
    expect(m.store.getSnapshot().marks.lora_rank).toBeUndefined()
    expect(m.sends).toHaveLength(2)
    m.sends[1].ok(bumped(d, { lora_rank: 65 }, 13))
    await tick()
    expect(m.store.getSnapshot().marks.lora_rank).toBeUndefined()
  })

  it('a PATCH that succeeds clears the failed and old marks of the keys it carried', async () => {
    const d = draftFixture()
    const m = manual(d)
    m.store.set('lora_rank', 64)
    m.sends[0].fail(new ApiError(500, 'draft', 'boom'))
    await tick()
    m.gets.forEach((g) => g.ok(d))
    await tick()
    expect(m.store.getSnapshot().marks.lora_rank?.[0].kind).toBe('failed')
    m.store.reset('lora_rank')
    // reset clears it at once; put it back as the server's refusal would, then a success must clear it
    ;(m.store as unknown as { mark(k: string[], kind: 'old', t: string): void }).mark(['lora_rank'], 'old', 'old server')
    m.sends[1].ok(bumped(d, { lora_rank: 32 }, 13))
    await tick()
    expect(m.store.getSnapshot().marks.lora_rank).toBeUndefined()
  })

  it('keeps a set made while a reset of the same key is out, and sends it after the reset', async () => {
    const d = draftFixture()
    const m = manual(d)
    m.store.reset('lora_alpha')
    m.store.set('lora_alpha', 32)
    expect(m.store.getSnapshot().shown.lora_alpha).toBe(32)
    m.sends[0].ok(bumped(d, { lora_alpha: 99 }, 13))
    await tick()
    expect(m.sends).toHaveLength(2)
    expect(m.sends[1].body.set).toEqual({ lora_alpha: 32 })
  })
})

describe('DraftStore, fix round 4', () => {
  it('puts a reset back with the accepted keys after a version 1 refusal of other keys', async () => {
    const d = draftFixture()
    const m = manual(d)
    m.store.set('dora', true)
    m.store.set('lora_rank', 64)
    m.store.set('device', 'cpu')
    m.store.reset('lora_alpha')
    m.sends[0].ok(bumped(d, { dora: true }, 13))
    await tick()
    expect(m.sends[1].body).toMatchObject({ set: { lora_rank: 64, device: 'cpu' }, reset: ['lora_alpha'] })
    m.sends[1].fail(new ApiError(400, 'bad_request', 'Refused', { error: 'bad_request', keys: ['device'] }))
    await tick()
    expect(m.sends[2].body).toMatchObject({ set: { lora_rank: 64 }, reset: ['lora_alpha'] })
  })

  it('gives up a waiting change as failed when there is still no draft after the load: one toast, no loop', async () => {
    const r = rig(null, [() => new ApiError(500, 'x', 'The settings could not be read')])
    r.store.set('dora', true)
    expect(await r.store.settle()).toBe(false)
    expect(r.calls).toHaveLength(1)
    expect(r.toasts).toEqual(['The settings could not be read'])
    expect(r.store.getSnapshot().busy).toBe(false)
  })

  it('a failed GET that started before the newest adoption changes nothing', async () => {
    const d = draftFixture()
    const m = manual(d)
    const p = m.store.load()
    m.store.adopt({ ...d, rev: 13 })
    m.gets[0].fail(new ApiError(503, 'draft', 'No draft in this server'))
    await p
    expect(m.store.getSnapshot()).toMatchObject({ error: null, unavailable: false })
    expect(m.store.current()?.rev).toBe(13)
  })
})

describe('DraftStore, fix round 5', () => {
  it('counts the owners of a hold per key: on while any box holds, off when the last lets go', () => {
    const r = rig()
    const a = {}
    const b = {}
    r.store.hold('datasets', a, true, 'Datasets')
    r.store.hold('datasets', b, true, 'Datasets')
    expect(r.store.getSnapshot().unsent).toEqual({ datasets: 'Datasets' })
    r.store.hold('datasets', a, false, 'Datasets')
    expect(r.store.getSnapshot().unsent).toEqual({ datasets: 'Datasets' })
    r.store.hold('datasets', b, false, 'Datasets')
    expect(r.store.getSnapshot().unsent).toEqual({})
    r.store.hold('datasets', b, false, 'Datasets')
    expect(r.store.getSnapshot().unsent).toEqual({})
  })

  it('a reset ends the hold of its key and counts a new epoch, for all the keys in one request', async () => {
    const d = draftFixture()
    const r = rig(d, [ok(bumped(d, {}))])
    r.store.hold('race_configs', {}, true, 'Race configurations')
    r.store.reset('race_configs', 'lora_alpha')
    expect(r.store.getSnapshot().unsent).toEqual({})
    // the editors take the server's rows when the answer is taken (round 6), not at the click
    expect(r.store.getSnapshot().epochs).toEqual({})
    expect(r.store.getSnapshot().resetting).toEqual({ race_configs: true, lora_alpha: true })
    await r.store.settle()
    expect(r.store.getSnapshot().epochs).toEqual({ race_configs: 1, lora_alpha: 1 })
    expect(r.store.getSnapshot().resetting).toEqual({})
    expect(r.calls).toHaveLength(1)
    expect(r.calls[0].body).toMatchObject({ reset: ['race_configs', 'lora_alpha'] })
  })
})

describe('DraftStore, fix round 6', () => {
  it('keeps the rows an editor could not send: the hold stays without the editor, and a valid list lets both go', () => {
    const r = rig()
    r.store.keepRows('race_configs', 'Configurations', [{ id: 1, text: 'bogus' }])
    expect(r.store.getSnapshot().unsent).toEqual({ race_configs: 'Configurations' })
    // the next editor of the key finds the rows
    expect(r.store.keptRows('race_configs')).toEqual([{ id: 1, text: 'bogus' }])
    r.store.keepRows('race_configs', 'Configurations', [{ id: 1, text: 'bogus 2' }])
    expect(r.store.keptRows('race_configs')).toEqual([{ id: 1, text: 'bogus 2' }])
    r.store.keepRows('race_configs', 'Configurations', null)
    expect(r.store.getSnapshot().unsent).toEqual({})
    expect(r.store.keptRows('race_configs')).toBeUndefined()
  })

  it('a reset gives up the kept rows and the owners of the hold', async () => {
    const d = draftFixture()
    const r = rig(d, [ok(bumped(d, {}))])
    r.store.keepRows('race_configs', 'Configurations', [{ id: 1 }])
    r.store.hold('datasets', {}, true, 'Datasets')
    r.store.reset('race_configs', 'datasets')
    expect(r.store.getSnapshot().unsent).toEqual({})
    expect(r.store.keptRows('race_configs')).toBeUndefined()
    await r.store.settle()
  })

  it('a setting that becomes greyed out gives up what was held for it, with no editor mounted', () => {
    const d = draftFixture()
    const r = rig(d, [])
    r.store.keepRows('race_configs', 'Configurations', [{ id: 1 }])
    r.store.hold('datasets', {}, true, 'Datasets')
    r.store.adopt({ ...d, rev: 13, fields: { ...d.fields, race_configs: { enabled: false }, datasets: { enabled: true } } })
    expect(r.store.getSnapshot().unsent).toEqual({ datasets: 'Datasets' })
    expect(r.store.keptRows('race_configs')).toBeUndefined()
    // a mounted editor retakes the draft's rows: its epoch moved
    expect(r.store.getSnapshot().epochs).toEqual({ race_configs: 1 })
    r.store.adopt({ ...d, rev: 14, fields: { ...d.fields, datasets: { enabled: false } } })
    expect(r.store.getSnapshot().unsent).toEqual({})
    expect(r.store.getSnapshot().epochs).toEqual({ race_configs: 1, datasets: 1 })
  })

  it('a reset that waits behind a PATCH of its key: the editor takes the reset\'s rows only when its answer is in, and nothing of the key goes out after it', async () => {
    const d = draftFixture()
    const m = manual(d)
    m.store.set('race_configs', [{ name: 'c1' }])
    expect(m.sends).toHaveLength(1)
    m.store.reset('race_configs')
    // the click: not the moment to take rows; the editor is switched off from here on
    expect(m.store.getSnapshot().epochs).toEqual({})
    expect(m.store.getSnapshot().resetting).toEqual({ race_configs: true })
    m.sends[0].ok(bumped(d, { race_configs: [{ name: 'c1' }] }, 13))
    await tick()
    expect(m.sends).toHaveLength(2)
    expect(m.sends[1].body).toMatchObject({ reset: ['race_configs'] })
    expect(m.store.getSnapshot().epochs).toEqual({})
    expect(m.store.getSnapshot().resetting).toEqual({ race_configs: true })
    m.sends[1].ok(bumped(d, { race_configs: [] }, 14))
    await tick()
    expect(m.store.getSnapshot().epochs).toEqual({ race_configs: 1 })
    expect(m.store.getSnapshot().resetting).toEqual({})
    expect(m.store.current()?.values.race_configs).toEqual([])
    expect(m.sends).toHaveLength(2)
  })
})
describe('DraftStore, fix round 7', () => {
  const rows = [{ id: 1, text: 'bogus' }]
  const dropText = 'Configurations: your rows that were not saved yet were dropped, because the setting changed elsewhere.'

  it('(a) a draft with another id gives the kept rows up with one word to the person, and a mounted editor takes the server\'s rows', () => {
    const d = draftFixture()
    const r = rig(d, [])
    r.store.keepRows('race_configs', 'Configurations', rows)
    r.store.adopt(draftFixture({ id: 'bbbb', rev: 1 }))
    expect(r.store.getSnapshot().unsent).toEqual({})
    expect(r.store.keptRows('race_configs')).toBeUndefined()
    expect(r.store.getSnapshot().epochs).toEqual({ race_configs: 1 })
    expect(r.toasts).toEqual([dropText])
  })

  it('(b) the same draft with another value of the key gives them up too', () => {
    const d = draftFixture()
    const r = rig(d, [])
    r.store.keepRows('race_configs', 'Configurations', rows)
    r.store.adopt({ ...d, rev: 13, values: { ...d.values, race_configs: [{ name: 'c1' }] } })
    expect(r.store.getSnapshot().unsent).toEqual({})
    expect(r.toasts).toEqual([dropText])
  })

  it('(c) a setting that is not shown any more gives them up, and the hold of an owner too, without a word', () => {
    const d = draftFixture()
    const r = rig(d, [])
    r.store.keepRows('race_configs', 'Configurations', rows)
    r.store.hold('datasets', {}, true, 'Datasets')
    r.store.adopt({ ...d, rev: 13, fields: { ...d.fields, race_configs: { visible: false }, datasets: { visible: false } } })
    expect(r.store.getSnapshot().unsent).toEqual({})
    expect(r.store.getSnapshot().epochs).toEqual({ race_configs: 1, datasets: 1 })
    expect(r.toasts).toEqual([])
  })

  it('a change of another key, or the same value arriving again, drops nothing', () => {
    const d = draftFixture()
    const r = rig(d, [])
    r.store.keepRows('race_configs', 'Configurations', rows)
    r.store.adopt({ ...d, rev: 13, values: { ...d.values, lora_rank: 64 } })
    r.store.adopt({ ...d, rev: 14, values: { ...d.values, lora_rank: 64 } })
    expect(r.store.getSnapshot().unsent).toEqual({ race_configs: 'Configurations' })
    expect(r.store.keptRows('race_configs')).toEqual(rows)
    expect(r.toasts).toEqual([])
  })

  it('the editor\'s own valid save does not trip it: the rows leave because they were sent, with no word', async () => {
    const d = draftFixture()
    const m = manual(d)
    const ok = [{ name: 'c1' }]
    // the valid list goes out; then the person breaks a row: the rows are kept over the value that is on its way
    m.store.set('race_configs', ok)
    m.store.keepRows('race_configs', 'Configurations', rows)
    m.sends[0].ok(bumped(d, { race_configs: ok }, 13))
    await tick()
    expect(m.store.getSnapshot().unsent).toEqual({ race_configs: 'Configurations' })
    expect(m.toasts).toEqual([])
    // and rows that leave because they became valid are sent and gone
    m.store.keepRows('race_configs', 'Configurations', null)
    m.store.set('race_configs', [{ name: 'c2' }])
    m.sends[1].ok(bumped(d, { race_configs: [{ name: 'c2' }] }, 14))
    await tick()
    expect(m.store.getSnapshot().unsent).toEqual({})
    expect(m.toasts).toEqual([])
  })

  it('(3) an editor clears only what it holds itself; a reset and a new draft clear regardless; a taking-over editor owns the entry', () => {
    const d = draftFixture()
    const r = rig(d, [])
    const a = {}
    const b = {}
    r.store.keepRows('race_configs', 'Configurations', rows, a)
    r.store.keepRows('race_configs', 'Configurations', null, b)
    expect(r.store.getSnapshot().unsent).toEqual({ race_configs: 'Configurations' })
    r.store.keepRows('race_configs', 'Configurations', rows, b) // takes it over
    r.store.keepRows('race_configs', 'Configurations', null, a)
    expect(r.store.getSnapshot().unsent).toEqual({ race_configs: 'Configurations' })
    r.store.keepRows('race_configs', 'Configurations', null, b)
    expect(r.store.getSnapshot().unsent).toEqual({})
  })

  it('(2) a reset given up after the 409 limit moves the epoch and clears resetting', async () => {
    const d = draftFixture()
    const hs: ((c: Call) => unknown)[] = Array.from({ length: 6 }, (_, i) => () => rev409(bumped(d, {}, 20 + i)))
    const r = rig(d, hs)
    r.store.keepRows('race_configs', 'Configurations', rows)
    r.store.reset('race_configs')
    await r.store.settle()
    expect(r.store.getSnapshot().epochs).toEqual({ race_configs: 1 })
    expect(r.store.getSnapshot().resetting).toEqual({})
    expect(r.store.getSnapshot().unsent).toEqual({})
  })
})