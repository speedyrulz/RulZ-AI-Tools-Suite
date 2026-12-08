import { describe, expect, it } from 'vitest'
import { backoffMs, LiveClient, liveUrl, SocketLike } from './live'
import { reloadOnce, RELOAD_KEY } from './reloadGuard'
import { applyEvent, mergeLoaded } from './store'
import { isStale } from './pill'
import { EMPTY_STATE } from './types'

class FakeSocket implements SocketLike {
  onopen: SocketLike['onopen'] = null
  onmessage: SocketLike['onmessage'] = null
  onclose: SocketLike['onclose'] = null
  onerror: SocketLike['onerror'] = null
  sent: unknown[] = []
  send(d: string) { this.sent.push(JSON.parse(d)) }
  close() {}
  recv(o: unknown) { this.onmessage?.({ data: JSON.stringify(o) }) }
}

function harness() {
  const socks: FakeSocket[] = []
  const timers: { fn: () => void; ms: number; id: number }[] = []
  const log = { events: [] as [string, unknown][], conn: [] as boolean[], fatal: [] as number[] }
  let id = 0
  const c = new LiveClient({
    url: 'ws://x/api/v1/live', token: 'tok', topics: ['current', 'machine'],
    createSocket: () => { const s = new FakeSocket(); socks.push(s); return s },
    setTimer: (fn, ms) => { timers.push({ fn, ms, id: ++id }); return id },
    clearTimer: (h) => { const i = timers.findIndex((t) => t.id === h); if (i >= 0) timers.splice(i, 1) },
    onEvent: (t, d) => log.events.push([t, d]),
    onConnection: (b) => log.conn.push(b),
    onFatal: (code) => { log.fatal.push(code) }
  })
  return { c, socks, timers, log }
}

describe('backoff', () => {
  it('1, 2, 4, 8, 15, 15', () => {
    expect([0, 1, 2, 3, 4, 5, 9].map(backoffMs)).toEqual([1000, 2000, 4000, 8000, 15000, 15000, 15000])
  })
})

describe('LiveClient', () => {
  it('sends hello with the token on open, and subscribe only after the server hello', () => {
    const h = harness()
    h.c.start()
    h.socks[0].onopen?.({})
    expect(h.socks[0].sent).toEqual([{ type: 'hello', token: 'tok' }])
    h.socks[0].recv({ type: 'hello', version: '4.72.0' })
    expect(h.socks[0].sent).toEqual([{ type: 'hello', token: 'tok' }, { type: 'subscribe', topics: ['current', 'machine'] }])
  })
  it('applies events, marks connected on hello, ignores ping', () => {
    const h = harness()
    h.c.start()
    h.socks[0].recv({ type: 'ping' })
    h.socks[0].recv({ type: 'hello', version: '4.72.0' })
    h.socks[0].recv({ type: 'event', topic: 'current', data: { run: null } })
    expect(h.log.conn).toEqual([true])
    expect(h.log.events).toEqual([['current', { run: null }]])
  })
  it('reconnects with backoff 1, 2, 4 ... capped at 15 s, and resets after a hello', () => {
    const h = harness()
    h.c.start()
    const waits: number[] = []
    for (let i = 0; i < 7; i++) {
      h.socks[h.socks.length - 1].onclose?.({ code: 1006 })
      const t = h.timers.pop()!
      waits.push(t.ms)
      t.fn() // the retry opens a new socket
    }
    expect(waits).toEqual([1000, 2000, 4000, 8000, 15000, 15000, 15000])
    h.socks[h.socks.length - 1].recv({ type: 'hello' })
    h.socks[h.socks.length - 1].onclose?.({ code: 1006 })
    expect(h.timers[h.timers.length - 1].ms).toBe(1000)
    expect(h.log.conn.at(-1)).toBe(false)
  })
  it('a close with 4401 or 4403 is fatal: reported once, no reconnect', () => {
    for (const code of [4401, 4403]) {
      const h = harness()
      h.c.start()
      h.socks[0].onclose?.({ code })
      expect(h.log.fatal).toEqual([code])
      expect(h.timers).toHaveLength(0)
      expect(h.socks).toHaveLength(1)
    }
  })
  it('a close of a socket that is no longer current does nothing', () => {
    const h = harness()
    h.c.start()
    const old = h.socks[0]
    old.onclose?.({ code: 1006 })
    h.timers.pop()!.fn()
    expect(h.socks).toHaveLength(2)
    h.log.conn.length = 0
    old.onclose?.({ code: 4401 })
    old.recv({ type: 'event', topic: 'current', data: {} })
    expect(h.log.conn).toEqual([])
    expect(h.log.fatal).toEqual([])
    expect(h.log.events).toEqual([])
  })
  it('stop() clears all four handlers', () => {
    const h = harness()
    h.c.start()
    const s = h.socks[0]
    h.c.stop()
    expect([s.onopen, s.onmessage, s.onclose, s.onerror]).toEqual([null, null, null, null])
  })
  it('stop() cancels the retry', () => {
    const h = harness()
    h.c.start()
    h.socks[0].onclose?.({ code: 1006 })
    h.c.stop()
    expect(h.timers).toHaveLength(0)
  })
  it('uses ws: or wss: from the page', () => {
    expect(liveUrl({ protocol: 'http:', host: 'pc:7860' })).toBe('ws://pc:7860/api/v1/live')
    expect(liveUrl({ protocol: 'https:', host: 'x.ts.net' })).toBe('wss://x.ts.net/api/v1/live')
  })
})

describe('reload guard', () => {
  const mem = () => { const m = new Map<string, string>(); return { m, getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v) } }
  it('reloads at most once per 30 s', () => {
    const s = mem()
    let n = 0
    const go = (t: number) => reloadOnce(t, s, () => { n += 1 })
    expect(go(1_000_000)).toBe(true)
    expect(go(1_010_000)).toBe(false)
    expect(go(1_029_999)).toBe(false)
    expect(go(1_030_000)).toBe(true)
    expect(n).toBe(2)
    expect(s.m.get(RELOAD_KEY)).toBe('1030000')
  })
  it('does not reload when the time cannot be kept', () => {
    let n = 0
    expect(reloadOnce(5, null, () => { n += 1 })).toBe(false)
    expect(n).toBe(0)
  })
  it('does not reload when the last time cannot be read, even if it could be written', () => {
    let n = 0
    const s = { getItem: () => { throw new Error('blocked') }, setItem: () => undefined }
    expect(reloadOnce(5, s, () => { n += 1 })).toBe(false)
    expect(n).toBe(0)
  })
})

describe('store helpers', () => {
  it('applies current and machine events', () => {
    const a = applyEvent(null, 'current', { run: { job: 'x' }, queue: { waiting: 1, paused: false }, autostop: null })
    expect(a?.run?.job).toBe('x')
    const b = applyEvent(a, 'machine', { machine: { free_gb: 5, level: 'ok', rows: [] }, credit: null })
    expect(b?.machine?.free_gb).toBe(5)
    expect(b?.run?.job).toBe('x')
    expect(applyEvent(b, 'nope', {})).toBe(b)
  })
  it('keeps live data newer than the first load', () => {
    const loaded = { ...EMPTY_STATE, version: '4.72.0' }
    const live = { ...EMPTY_STATE, queue: { waiting: 3, paused: false } }
    expect(mergeLoaded(loaded, live, new Set(['current'])).queue?.waiting).toBe(3)
    expect(mergeLoaded(loaded, live, new Set()).queue).toBeNull()
    expect(mergeLoaded(loaded, live, new Set(['current'])).version).toBe('4.72.0')
  })
})

describe('stale', () => {
  it('only after a real drop, and only with data', () => {
    expect(isStale(true, false)).toBe(false) // the first connection is still opening
    expect(isStale(true, true)).toBe(true)
    expect(isStale(false, true)).toBe(false)
  })
})

describe('LiveClient subscriptions', () => {
  it('sends a changed subscription at once after the hello, with the run id, and nothing for the same one', () => {
    const h = harness()
    h.c.start()
    h.socks[0].onopen?.({})
    h.c.setSubscription(['current', 'machine', 'run.status'], 'history:a') // before the hello: held back
    expect(h.socks[0].sent).toEqual([{ type: 'hello', token: 'tok' }])
    h.socks[0].recv({ type: 'hello', version: '4.72.0' })
    expect(h.socks[0].sent[1]).toEqual({ type: 'subscribe', topics: ['current', 'machine', 'run.status'], run: 'history:a' })
    h.c.setSubscription(['current', 'machine', 'run.status'], 'history:a')
    expect(h.socks[0].sent).toHaveLength(2)
    h.c.setSubscription(['current', 'machine'])
    expect(h.socks[0].sent[2]).toEqual({ type: 'subscribe', topics: ['current', 'machine'] })
    h.c.setSubscription(['current', 'machine'], 'history:b')
    expect(h.socks[0].sent[3]).toEqual({ type: 'subscribe', topics: ['current', 'machine'], run: 'history:b' })
  })
})
