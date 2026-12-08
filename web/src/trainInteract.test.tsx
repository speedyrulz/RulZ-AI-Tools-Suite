// @vitest-environment happy-dom
// The Train page through the real components: a DOM, React's act, and a fake fetch standing in for the server. The
// page's module-level draftStore is used as it is (its network is getJson/sendJson over fetch), so no seam is needed.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { emitTopic } from './liveBus'
import { TrainPage } from './TrainPage'
import { draftStore } from './trainData'
import { draftFixture, optionsFixture, schemaFixture, summaryFixture } from './trainFixtures'
import type { Draft, Summary } from './trainTypes'

// What the app's store holds for `current` when the summary hook mounts (the page's frame has subscribed already).
const held = vi.hoisted(() => ({ state: null as unknown }))
vi.mock('./store', async (orig) => ({ ...(await orig<typeof import('./store')>()), currentState: () => held.state }))

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

interface Reply { status: number; body: unknown }

/** The server: the draft it holds, what it answers, and every PATCH and POST it saw. */
class Server {
  patches: { rev: number; set?: Record<string, unknown>; reset?: string[] }[] = []
  posts: { path: string; body: unknown }[] = []
  summaryGets = 0
  summary: Summary | null
  summaryStatus = 200
  /** Answers a PATCH; the default applies it. */
  onPatch: (body: { rev: number; set?: Record<string, unknown> }) => Promise<Reply> | Reply
  onPost: (path: string) => Promise<Reply> | Reply = () => ({ status: 200, body: { started: true, run: 'live:x', message: 'Started.' } })

  constructor(public draft: Draft) {
    this.summary = summaryFixture({ id: draft.id, rev: draft.rev, start: { can: true, why: '' }, queue: { can: true, why: '' }, issues: [] })
    this.onPatch = (body) => this.apply(body)
  }

  apply(body: { rev: number; set?: Record<string, unknown> }): Reply {
    this.draft = { ...this.draft, rev: this.draft.rev + 1, values: { ...this.draft.values, ...(body.set ?? {}) } }
    return { status: 200, body: this.draft }
  }

  async handle(path: string, method: string, body: unknown): Promise<Reply> {
    if (path === '/api/v1/draft' && method === 'GET') return { status: 200, body: this.draft }
    if (path === '/api/v1/draft' && method === 'PATCH') {
      this.patches.push(body as never)
      return this.onPatch(body as never)
    }
    if (path === '/api/v1/schema') return { status: 200, body: schemaFixture() }
    if (path === '/api/v1/train/options') return { status: 200, body: optionsFixture }
    if (path === '/api/v1/draft/summary') {
      this.summaryGets++
      if (this.summaryStatus !== 200) return { status: this.summaryStatus, body: { error: 'gone', message: 'no summary here' } }
      return { status: 200, body: this.summary }
    }
    if (method === 'POST') {
      this.posts.push({ path, body })
      return this.onPost(path)
    }
    return { status: 404, body: { error: 'not_found', message: 'not found' } }
  }
}

function install(server: Server): void {
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const r = await server.handle(String(url).split('?')[0], init?.method ?? 'GET', init?.body ? JSON.parse(String(init.body)) : undefined)
    return { ok: r.status < 400, status: r.status, text: async () => JSON.stringify(r.body) } as Response
  })
}

/** Async work is waited for by its condition, never by a sleep: microtask turns, as many as it takes (a generous bound). */
const flush = () => act(async () => { for (let i = 0; i < 30; i++) await Promise.resolve() })
const advance = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms) })
async function until(cond: () => boolean, what: string): Promise<void> {
  for (let i = 0; i < 1000; i++) {
    if (cond()) return
    await flush()
  }
  throw new Error(`timed out waiting for ${what}`)
}

let root: Root | null = null
let host: HTMLElement | null = null

async function mount(path: string, el: ReturnType<typeof createElement> = createElement(TrainPage)): Promise<void> {
  history.replaceState(null, '', path)
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(el) })
  await until(() => document.querySelector('.tp') != null && document.querySelector('.tf') != null, 'the page')
}

async function unmount(): Promise<void> {
  if (root) await act(async () => { root!.unmount() })
  root = null
  host?.remove()
  host = null
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] })
})

afterEach(async () => {
  await unmount()
  await draftStore.settle()
  held.state = null
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

const q = <T extends Element>(sel: string): T => {
  const e = document.querySelector<T>(sel)
  if (!e) throw new Error(`nothing matches ${sel}`)
  return e
}
const byLabel = (label: string) => q<HTMLInputElement>(`[aria-label="${label}"]`)

function typeInto(el: HTMLInputElement | HTMLTextAreaElement, text: string): void {
  const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype
  Object.getOwnPropertyDescriptor(proto, 'value')!.set!.call(el, text)
  el.dispatchEvent(new Event('input', { bubbles: true }))
}

const ADAPTER = '/app/train/adapter?open=type-and-size'
const RACE = '/app/train/experiment?open=run-as,race-settings'
const rankPatches = (s: Server) => s.patches.filter((p) => p.set && 'lora_rank' in p.set)
const startBtn = () => q<HTMLButtonElement>('.sp-start')
/** The page has asked for the summary and the answer is in. */
const summaryIn = async (s: Server) => {
  await advance(300)
  await until(() => s.summaryGets > 0, 'the summary request')
  await flush()
}

describe('a typed number box', () => {
  it('keeps what is being typed when another draft arrives, then sends one PATCH 400 ms after the last key', async () => {
    const s = new Server(draftFixture({ id: 't1' }))
    install(s)
    await mount(ADAPTER)
    await act(async () => { byLabel('Rank').focus() })
    await act(async () => { typeInto(byLabel('Rank'), '64') })
    s.draft = { ...s.draft, rev: 13, values: { ...s.draft.values, lora_rank: 99 } }
    await act(async () => { emitTopic('draft', { id: 't1', rev: 13 }) })
    await until(() => draftStore.current()?.rev === 13, 'the newer draft')
    expect(byLabel('Rank').value).toBe('64')
    expect(s.patches).toHaveLength(0)
    await advance(400)
    await until(() => s.patches.length === 1, 'the PATCH')
    expect(s.patches[0]).toMatchObject({ rev: 13, set: { lora_rank: 64 } })
    await advance(2000)
    expect(s.patches).toHaveLength(1)
  })
})

describe('leaving the page', () => {
  it('sends a typed change that still waits, exactly once', async () => {
    const s = new Server(draftFixture({ id: 't2a' }))
    install(s)
    await mount(ADAPTER)
    await act(async () => { byLabel('Rank').focus() })
    await act(async () => { typeInto(byLabel('Rank'), '48') })
    await unmount()
    await until(() => rankPatches(s).length === 1, 'the PATCH')
    await advance(2000)
    expect(rankPatches(s)).toHaveLength(1)
  })

  it('also when another PATCH is still out and then fails', async () => {
    const s = new Server(draftFixture({ id: 't2b' }))
    let fail: (r: Reply) => void = () => undefined
    let first = true
    s.onPatch = (body) => {
      if (first) {
        first = false
        return new Promise<Reply>((res) => { fail = res })
      }
      return s.apply(body)
    }
    install(s)
    await mount(ADAPTER)
    await act(async () => { q<HTMLButtonElement>('button[aria-label="DoRA"]').click() })
    await until(() => s.patches.length === 1, 'the first PATCH')
    await act(async () => { byLabel('Rank').focus() })
    await act(async () => { typeInto(byLabel('Rank'), '48') })
    await unmount()
    await act(async () => { fail({ status: 500, body: { error: 'draft', message: 'The change could not be applied' } }) })
    await until(() => rankPatches(s).length === 1, 'the PATCH after the failure')
    await advance(2000)
    expect(rankPatches(s)).toHaveLength(1)
    await until(() => !draftStore.getSnapshot().busy, 'nothing left to send')
  })
})

describe('the race rows editor', () => {
  const raceDraft = (id: string) => draftFixture({ id, values: { ...draftFixture().values, race: true, race_configs: [{ name: 'c1' }] } })

  it('keeps text that could not be sent while the draft rows change, and does not lose it on another edit (a list is sent whole: with two devices on one list the later one wins, a known limit)', async () => {
    const s = new Server(raceDraft('t3a'))
    install(s)
    await mount(RACE)
    const text = () => byLabel('Settings that differ in configuration 1')
    await act(async () => { text().focus() })
    await act(async () => { typeInto(text(), 'bogus') })
    expect(document.body.textContent).toContain('is not setting=value')
    // another device adds a row
    s.draft = { ...s.draft, rev: 13, values: { ...s.draft.values, race_configs: [{ name: 'c1' }, { name: 'c2' }] } }
    await act(async () => { emitTopic('draft', { id: 't3a', rev: 13 }) })
    await until(() => draftStore.current()?.rev === 13, 'the newer draft')
    expect(text().value).toBe('bogus')
    expect(document.querySelectorAll('[aria-label^="Name of configuration"]')).toHaveLength(1)
    // a later edit of another field keeps it
    await act(async () => { byLabel('Name of configuration 1').focus() })
    await act(async () => { typeInto(byLabel('Name of configuration 1'), 'first') })
    expect(text().value).toBe('bogus')
    expect(document.body.textContent).toContain('is not setting=value')
    expect(s.patches).toHaveLength(0)
    // valid and sent: the whole list goes, the row the other device added is not in it (the known whole-list behaviour)
    await act(async () => { typeInto(text(), 'learning_rate=0.5') })
    await advance(400)
    await until(() => s.patches.length === 1, 'the PATCH')
    expect(s.patches[0].set).toEqual({ race_configs: [{ name: 'first', learning_rate: 0.5 }] })
  })

  it('ends on the draft rows after blur when the server skipped the rows', async () => {
    const s = new Server(raceDraft('t3b'))
    s.onPatch = () => {
      s.draft = { ...s.draft, rev: s.draft.rev + 1 }
      return { status: 200, body: { ...s.draft, skipped: [{ key: 'race_configs', reason: 'greyed out' }] } }
    }
    install(s)
    await mount(RACE)
    const text = () => byLabel('Settings that differ in configuration 1')
    await act(async () => { text().focus() })
    await act(async () => { typeInto(text(), 'learning_rate=0.5') })
    await advance(400)
    await until(() => s.patches.length === 1 && !draftStore.getSnapshot().busy, 'the PATCH and its answer')
    await act(async () => { text().blur() })
    await flush()
    expect(text().value).toBe('')
  })
})

describe('Start', () => {
  it('posts once for two clicks in the same tick (the ref guard, not the disabled button), and shows the reason of a refusal', async () => {
    const s = new Server(draftFixture({ id: 't4a' }))
    let answer: (r: Reply) => void = () => undefined
    s.onPost = () => new Promise<Reply>((res) => { answer = res })
    install(s)
    await mount(ADAPTER)
    await summaryIn(s)
    await until(() => !startBtn().disabled, 'Start enabled')
    await act(async () => { startBtn().click(); startBtn().click() })
    await until(() => s.posts.length >= 1, 'the POST')
    await flush()
    expect(s.posts).toHaveLength(1)
    await act(async () => { answer({ status: 409, body: { error: 'refused', message: 'A job is already running.' } }) })
    await until(() => document.querySelector('.sp-refusal') != null, 'the refusal')
    expect(q('.sp-refusal').textContent).toContain('A job is already running.')
  })

  it('is disabled with its reason while the summary is not the draft\'s', async () => {
    const s = new Server(draftFixture({ id: 't4b' }))
    s.summary = summaryFixture({ id: 't4b', rev: 11, start: { can: true, why: '' } })
    install(s)
    await mount(ADAPTER)
    await advance(300)
    await until(() => s.summaryGets > 0, 'the summary request')
    await flush()
    expect(startBtn().disabled).toBe(true)
    expect(q('.sp-why').textContent).toBe('Checking the settings...')
  })

  it('drops an earlier summary when the route is gone: too old, buttons off', async () => {
    const s = new Server(draftFixture({ id: 't4c' }))
    install(s)
    await mount(ADAPTER)
    await summaryIn(s)
    await until(() => !startBtn().disabled, 'Start enabled')
    s.summaryStatus = 404
    s.draft = { ...s.draft, rev: 13 }
    await act(async () => { emitTopic('draft', { id: 't4c', rev: 13 }) })
    await until(() => draftStore.current()?.rev === 13, 'the newer draft')
    await advance(300)
    await until(() => (document.querySelector('.sp-why')?.textContent ?? '').includes('too old'), 'the too old reason')
    expect(startBtn().disabled).toBe(true)
  })

  const cur = (step: number, waiting: number, state = 'running') => ({ run: { id: 'live:1', state, step }, queue: { waiting, paused: false } })

  it('asks for the summary again only when the run, whether one goes, or the queue changed, and keeps the buttons on meanwhile', async () => {
    const s = new Server(draftFixture({ id: 't4d' }))
    install(s)
    await mount(ADAPTER)
    await summaryIn(s)
    await until(() => !startBtn().disabled, 'Start enabled')
    let base = s.summaryGets
    // no state in the app store: the first event is the baseline and asks once more, quietly (the buttons stay on)
    await act(async () => { emitTopic('current', cur(1, 0)) })
    expect(startBtn().disabled).toBe(false)
    await advance(300)
    await until(() => s.summaryGets === base + 1, 'the refetch for the first event')
    base = s.summaryGets
    await act(async () => { emitTopic('current', cur(2, 0)); emitTopic('current', cur(3, 0)) })
    await advance(1000)
    expect(s.summaryGets).toBe(base)
    await act(async () => { emitTopic('current', cur(4, 1)) })
    expect(startBtn().disabled).toBe(false)
    await advance(300)
    await until(() => s.summaryGets === base + 1, 'the refetch')
    await flush()
    expect(startBtn().disabled).toBe(false)
  })

  it('takes what the app store holds for current as the baseline, so the first event can be a real change', async () => {
    held.state = { run: { id: 'live:1', state: 'running', step: 5 }, queue: { waiting: 0, paused: false } }
    const s = new Server(draftFixture({ id: 't4e' }))
    install(s)
    await mount(ADAPTER)
    await summaryIn(s)
    await until(() => !startBtn().disabled, 'Start enabled')
    const base = s.summaryGets
    await act(async () => { emitTopic('current', cur(6, 0, 'finished')) })
    await advance(300)
    await until(() => s.summaryGets === base + 1, 'the refetch after the run ended')
  })
})
