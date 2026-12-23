// @vitest-environment happy-dom
// A hidden browser tab stops getting the live topics (store.ts): after 10 s hidden only the frame's own two are kept, and every
// topic is asked for again at once when the tab is shown. A short flip sends nothing. Counted in subscribe frames.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

class FakeSocket {
  static all: FakeSocket[] = []
  onopen: ((ev: unknown) => void) | null = null
  onmessage: ((ev: { data: unknown }) => void) | null = null
  onclose: ((ev: { code: number }) => void) | null = null
  onerror: ((ev: unknown) => void) | null = null
  sent: { type: string; topics?: string[]; run?: string }[] = []
  constructor(public url: string) { FakeSocket.all.push(this) }
  send(d: string) { this.sent.push(JSON.parse(d)) }
  close() {}
  recv(o: unknown) { this.onmessage?.({ data: JSON.stringify(o) }) }
}

let hidden = false
const setHidden = (v: boolean) => {
  hidden = v
  document.dispatchEvent(new Event('visibilitychange'))
}
type Store = typeof import('./store')
let store: Store
let roots: Root[] = []

/** A page that asks for topics (and a run id) while it is mounted. */
function page(topics: string[], run?: string) {
  const host = document.createElement('div')
  document.body.appendChild(host)
  const root = createRoot(host)
  roots.push(root)
  function Page() {
    store.useLiveTopics(topics, run)
    return null
  }
  act(() => root.render(createElement(Page)))
  return root
}
const subscribes = () => FakeSocket.all[0].sent.filter((m) => m.type === 'subscribe')
const lastTopics = () => subscribes().at(-1)?.topics

beforeEach(async () => {
  vi.useFakeTimers()
  FakeSocket.all = []
  hidden = false
  Object.defineProperty(document, 'hidden', { configurable: true, get: () => hidden })
  vi.stubGlobal('WebSocket', FakeSocket)
  vi.stubGlobal('fetch', () => new Promise(() => undefined))
  vi.resetModules()
  store = await import('./store')
  store.startData()
  const s = FakeSocket.all[0]
  s.onopen?.({})
  s.recv({ type: 'hello', version: '1' })
})
afterEach(() => {
  act(() => roots.forEach((r) => r.unmount()))
  roots = []
  vi.useRealTimers()
  vi.unstubAllGlobals()
  delete (document as unknown as Record<string, unknown>).hidden
})

describe('a hidden tab', () => {
  it('drops everything but the frame topics after 10 s hidden, and asks for all of them again at once when shown', () => {
    page(['runs', 'queue', 'gpus'])
    page(['run.status', 'run.images'], 'history:a')
    expect(lastTopics()).toEqual(['current', 'gpus', 'machine', 'queue', 'run.images', 'run.status', 'runs'])
    const n = subscribes().length

    setHidden(true)
    vi.advanceTimersByTime(store.HIDDEN_AFTER_MS - 1)
    expect(subscribes().length).toBe(n)
    vi.advanceTimersByTime(1)
    expect(subscribes().length).toBe(n + 1)
    expect(subscribes().at(-1)).toEqual({ type: 'subscribe', topics: ['current', 'machine'] })

    setHidden(false)
    expect(subscribes().length).toBe(n + 2)
    expect(subscribes().at(-1)).toEqual({ type: 'subscribe', topics: ['current', 'gpus', 'machine', 'queue', 'run.images', 'run.status', 'runs'], run: 'history:a' })
  })

  it('a short flip to another tab sends nothing, however often it is made', () => {
    page(['runs', 'gpus'])
    const n = subscribes().length
    for (let i = 0; i < 6; i++) {
      setHidden(true)
      vi.advanceTimersByTime(4000)
      setHidden(false)
    }
    vi.advanceTimersByTime(60_000)
    expect(subscribes().length).toBe(n)
  })

  it('a page opened or closed while the tab is paused does not widen the subscription, and one shown later is asked for with the rest', () => {
    page(['runs'])
    setHidden(true)
    vi.advanceTimersByTime(store.HIDDEN_AFTER_MS)
    const n = subscribes().length
    const late = page(['queue', 'gpus'])
    act(() => late.unmount())
    expect(subscribes().length).toBe(n)
    page(['draft'])
    setHidden(false)
    expect(lastTopics()).toEqual(['current', 'draft', 'machine', 'runs'])
  })

  it('the run log is lines that were appended: while a page follows it nothing is dropped', () => {
    page(['run.status', 'run.log'], 'history:a')
    const n = subscribes().length
    setHidden(true)
    vi.advanceTimersByTime(60_000)
    expect(subscribes().length).toBe(n)
    expect(lastTopics()).toEqual(['current', 'machine', 'run.log', 'run.status'])
  })

  it('a reconnect while paused subscribes to the frame topics only, and the live events still arrive', () => {
    page(['runs', 'gpus'])
    setHidden(true)
    vi.advanceTimersByTime(store.HIDDEN_AFTER_MS)
    FakeSocket.all[0].onclose?.({ code: 1006 })
    vi.advanceTimersByTime(1000)
    const s2 = FakeSocket.all[1]
    s2.onopen?.({})
    s2.recv({ type: 'hello', version: '1' })
    expect(s2.sent.filter((m) => m.type === 'subscribe')).toEqual([{ type: 'subscribe', topics: ['current', 'machine'] }])
    s2.recv({ type: 'event', topic: 'current', data: { run: null, queue: { waiting: 3, paused: false }, autostop: null } })
    expect(store.currentState()?.queue).toEqual({ waiting: 3, paused: false })
  })
})
