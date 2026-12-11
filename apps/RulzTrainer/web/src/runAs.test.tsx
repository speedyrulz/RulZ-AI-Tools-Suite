// @vitest-environment happy-dom
// Release 3b through the real components, with a fake server: the Run as control (one run / several seeds) in All settings
// and in Guided, the runs list, Start / Queue labels for a set, and the summary's estimate lines.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { dismissNote } from './trainActions'
import { forgetRecipes } from './guideCalls'
import { VIEW_KEY } from './guideModel'
import { TrainPage } from './TrainPage'
import { runAsStore } from './runAsStore'
import { draftStore, forgetFetched } from './trainData'
import { estimatesFixture, guidedDraftFixture, guidedSchemaFixture, optionsFixture, recipesFixture, runSetFixture, summaryFixture } from './trainFixtures'
import type { Draft, Summary } from './trainTypes'

const held = vi.hoisted(() => ({ state: null as unknown }))
vi.mock('./store', async (orig) => ({ ...(await orig<typeof import('./store')>()), currentState: () => held.state }))
;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

interface Reply { status: number; body: unknown }

class Server {
  posts: { path: string; body: Record<string, unknown> }[] = []
  estimateUrls: string[] = []
  signals: (AbortSignal | undefined)[] = []
  summary: Summary
  /** What the estimates route answers (a function, so a test can change it between calls). */
  estimates: () => Reply = () => ({ status: 200, body: estimatesFixture({ id: this.draft.id, rev: this.draft.rev }) })
  /** What the run-as route answers instead of taking the change (a refusal). */
  runAsRefusal: Reply | null = null
  /** The run-as request fails like a lost connection. */
  runAsOffline = false
  constructor(public draft: Draft) {
    this.summary = summaryFixture({ id: draft.id, rev: draft.rev, start: { can: true, why: '' }, queue: { can: true, why: '' }, issues: [], changes: [] })
  }

  async handle(url: string, method: string, body: Record<string, unknown>): Promise<Reply> {
    const [path, query = ''] = url.split('?')
    if (method === 'POST' && path === '/api/v1/draft/start') { this.posts.push({ path, body }); return { status: 200, body: { started: true, run: 'noise1', message: 'Started the noise check.', notices: [] } } }
    if (method === 'GET') {
      if (path === '/api/v1/draft') return { status: 200, body: this.draft }
      if (path === '/api/v1/schema') return { status: 200, body: guidedSchemaFixture() }
      if (path === '/api/v1/train/options') return { status: 200, body: optionsFixture }
      if (path === '/api/v1/draft/summary') return { status: 200, body: this.summary }
      if (path === '/api/v1/recipes') return { status: 200, body: recipesFixture }
      if (path === '/api/v1/draft/estimates') { this.estimateUrls.push(query); return this.estimates() }
      return { status: 404, body: { error: 'not_found', message: 'not found' } }
    }
    this.posts.push({ path, body })
    if (path === '/api/v1/draft/run-as') {
      if (this.runAsOffline) throw new Error('offline')
      if (this.runAsRefusal) return this.runAsRefusal
      const next: Draft = JSON.parse(JSON.stringify(this.draft))
      next.rev += 1
      const seeds = String(body.seeds ?? '')
      next.run_as = { mode: body.mode === 'seeds' ? 'seeds' : 'one', seeds }
      next.run_set = body.mode === 'seeds' ? runSetFixture(seeds) : { count: 0, runs: [] }
      this.draft = next
      this.summary = { ...this.summary, rev: next.rev }
      return { status: 200, body: { draft: next } }
    }
    return { status: 404, body: { error: 'not_found', message: 'not found' } }
  }

  posted(path: string) {
    return this.posts.filter((p) => p.path === path)
  }
}

function install(server: Server): void {
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    if (String(url).startsWith('/api/v1/draft/estimates')) server.signals.push(init?.signal ?? undefined)
    const r = await server.handle(String(url), init?.method ?? 'GET', init?.body ? JSON.parse(String(init.body)) : {})
    return { ok: r.status < 400, status: r.status, text: async () => JSON.stringify(r.body) } as Response
  })
}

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
let ids = 0

async function mount(s: Server, where: 'experiment' | 'guided'): Promise<void> {
  install(s)
  localStorage.setItem(VIEW_KEY, where === 'guided' ? 'guided' : 'all')
  history.replaceState(null, '', where === 'guided' ? '/app/train' : '/app/train/experiment')
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(createElement(TrainPage)) })
  await until(() => document.querySelector('.ra') != null, 'the Run as control')
  await advance(300)
  await flush()
}

beforeEach(() => {
  forgetFetched()
  runAsStore.reset()
  forgetRecipes()
  dismissNote()
  localStorage.clear()
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] })
})

afterEach(async () => {
  if (root) await act(async () => { root!.unmount() })
  root = null
  host?.remove()
  host = null
  await draftStore.settle()
  held.state = null
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

const fresh = (over: Partial<Draft> = {}) => new Server(guidedDraftFixture({ id: `r${++ids}`, ...over }, { set_up: true }))
const q = <T extends Element>(sel: string): T => {
  const e = document.querySelector<T>(sel)
  if (!e) throw new Error(`nothing matches ${sel}`)
  return e
}
const click = async (el: Element) => { await act(async () => { el.dispatchEvent(new MouseEvent('click', { bubbles: true })) }); await flush() }
const typeIn = async (input: HTMLInputElement, text: string) => {
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(input, text)
    input.dispatchEvent(new Event('input', { bubbles: true }))
  })
}
const blur = async (el: HTMLElement) => { await act(async () => { el.focus(); el.blur() }); await flush() }
const seedsBox = () => q<HTMLInputElement>('input[aria-label="Seeds"]')
const startLabel = () => q('.sp-start').textContent
const queueLabel = () => q('.sp-queue').textContent

describe('Run as', () => {
  it('sits at the end of the Experiment section and starts as one run, with no seeds box', async () => {
    const s = fresh()
    await mount(s, 'experiment')
    expect(q('.ra').getAttribute('data-runas')).toBe('one')
    expect(q('.ra [data-mode="one"]').getAttribute('aria-pressed')).toBe('true')
    expect(document.querySelector('input[aria-label="Seeds"]')).toBeNull()
    expect(startLabel()).toContain('Start')
    expect(startLabel()).not.toContain('runs')
    expect(queueLabel()).toContain('Add to queue')
  })

  it('writes the route with the draft id, rev, mode and the seeds text, and lists the runs it answers', async () => {
    const s = fresh()
    await mount(s, 'experiment')
    const rev = s.draft.rev
    await click(q('.ra [data-mode="seeds"]'))
    expect(s.posted('/api/v1/draft/run-as')).toEqual([{ path: '/api/v1/draft/run-as', body: { id: s.draft.id, rev, mode: 'seeds', seeds: '' } }])
    const box = seedsBox()
    expect(box.placeholder).toBe('1-4')
    expect(document.querySelector('.ra__hint')!.textContent).toContain('1-4')
    await typeIn(box, '1-3')
    await advance(400)
    await flush()
    const posts = s.posted('/api/v1/draft/run-as')
    expect(posts).toHaveLength(2)
    expect(posts[1].body).toMatchObject({ id: s.draft.id, rev: s.draft.rev - 1, mode: 'seeds', seeds: '1-3' })
    const rows = Array.from(document.querySelectorAll('.ra__runs li')).map((li) => li.textContent)
    expect(rows).toEqual(['seed 1elena_s1', 'seed 2elena_s2', 'seed 3elena_s3'])
    // the buttons say how many runs
    expect(startLabel()).toContain('Start 3 runs')
    expect(queueLabel()).toContain('Queue 3 runs')
    // the noise check stays one run (it is not part of the set)
    await click(q('.ra [data-mode="one"]'))
    expect(s.posted('/api/v1/draft/run-as').at(-1)!.body).toMatchObject({ mode: 'one', seeds: '1-3' })
    expect(startLabel()).not.toContain('runs')
  })

  it('writes a typed box when it loses the focus, before the typing pause is over', async () => {
    const s = fresh({ run_as: { mode: 'seeds', seeds: '' }, run_set: { count: 0, runs: [] } })
    await mount(s, 'experiment')
    await typeIn(seedsBox(), '+1')
    await blur(seedsBox())
    expect(s.posted('/api/v1/draft/run-as').at(-1)!.body).toMatchObject({ mode: 'seeds', seeds: '+1' })
  })

  it('shows the 400 message under the box, keeps what was typed, and holds Start until it is fixed', async () => {
    const s = fresh({ run_as: { mode: 'seeds', seeds: '' }, run_set: { count: 0, runs: [] } })
    await mount(s, 'experiment')
    s.runAsRefusal = { status: 400, body: { error: 'bad_request', message: 'Seeds: "1-" is not a seed list. Use 1-4, 1, 3, 7 or +1.' } }
    await typeIn(seedsBox(), '1-')
    await blur(seedsBox())
    expect(q('.ra .gv-err').textContent).toContain('is not a seed list')
    expect(seedsBox().value).toBe('1-')
    expect(seedsBox().getAttribute('aria-invalid')).toBe('true')
    // the text was never taken: Start says to fix it first
    expect((q('.sp-start') as HTMLButtonElement).disabled).toBe(true)
    expect(document.querySelector('.sp-why')!.textContent).toContain('Fix Run as first')
    // typing again clears the message; a good text is taken
    s.runAsRefusal = null
    await typeIn(seedsBox(), '1-2')
    expect(document.querySelector('.ra .gv-err')).toBeNull()
    await advance(400)
    await flush()
    expect(startLabel()).toContain('Start 2 runs')
    await advance(300)
    await flush()
    expect(document.querySelector('.sp-why')).toBeNull()
  })

  it('names the first 8 runs and then "and N more"', async () => {
    const s = fresh({ run_as: { mode: 'seeds', seeds: '1-12' }, run_set: runSetFixture('1-12') })
    await mount(s, 'experiment')
    const rows = Array.from(document.querySelectorAll('.ra__runs li')).map((li) => li.textContent)
    expect(rows).toHaveLength(9)
    expect(rows[7]).toBe('seed 8elena_s8')
    expect(rows[8]).toBe('and 4 more')
    expect(startLabel()).toContain('Start 12 runs')
  })

  it('is the same value at the end of the Guided view', async () => {
    const s = fresh({ run_as: { mode: 'seeds', seeds: '5, 9' }, run_set: runSetFixture('5, 9') })
    await mount(s, 'guided')
    expect(document.querySelector('.gv')).not.toBeNull()
    expect(seedsBox().value).toBe('5, 9')
    expect(Array.from(document.querySelectorAll('.ra__runs li')).map((li) => li.textContent)).toEqual(['seed 5elena_s5', 'seed 9elena_s9'])
    await click(q('.ra [data-mode="one"]'))
    expect(s.posted('/api/v1/draft/run-as').at(-1)!.body).toMatchObject({ mode: 'one' })
    expect(q('.ra').getAttribute('data-runas')).toBe('one')
  })

  it('takes the newer draft after a 409 rev and sends the same change again on it', async () => {
    const s = fresh()
    await mount(s, 'experiment')
    const old = s.draft
    const newer: Draft = { ...JSON.parse(JSON.stringify(old)), rev: old.rev + 5 }
    let first = true
    const real = s.handle.bind(s)
    s.handle = async (url, method, body) => {
      if (method === 'POST' && url === '/api/v1/draft/run-as' && first) {
        first = false
        s.draft = newer
        s.posts.push({ path: url, body })
        return { status: 409, body: { error: 'rev', message: 'The settings changed.', draft: newer } }
      }
      return real(url, method, body)
    }
    await click(q('.ra [data-mode="seeds"]'))
    const posts = s.posted('/api/v1/draft/run-as')
    expect(posts).toHaveLength(2)
    expect(posts[1].body).toMatchObject({ rev: old.rev + 5, mode: 'seeds' })
    expect(q('.ra').getAttribute('data-runas')).toBe('seeds')
  })
})

describe('the estimate lines', () => {
  const lines = () => Array.from(document.querySelectorAll<HTMLElement>('.sp-est__l')).map((l) => `${l.dataset.est}:${l.dataset.level}:${l.querySelector('.sp-est__t')!.textContent}`)

  it('is fetched once on open for the draft id and rev, and shows three lines with their level and basis', async () => {
    const s = fresh()
    await mount(s, 'experiment')
    await until(() => s.estimateUrls.length > 0, 'the estimates')
    expect(s.estimateUrls).toEqual([`id=${s.draft.id}&rev=${s.draft.rev}`])
    await flush()
    expect(lines()).toEqual([
      expect.stringMatching(/^vram:ok:VRAM.*Fits in 32 GB/),
      expect.stringMatching(/^time:warn:Time.*About 2 h/),
      expect.stringMatching(/^disk:unknown:Disk.*No finished run/)
    ])
    expect(document.querySelector('.sp-est__basis')!.textContent).toBe('Your run elena_v3 on cuda:0')
    expect(document.querySelector('[aria-label="Estimates"] .sp-est__rough')!.textContent).toContain('Rough')
    expect(document.querySelector('.sp-est__l--warn')).not.toBeNull()
    expect(document.querySelector('.sp-est__l--ok')).not.toBeNull()
  })

  it('waits 600 ms after the last change of the draft, and one request answers a burst', async () => {
    const s = fresh()
    await mount(s, 'experiment')
    await until(() => s.estimateUrls.length === 1, 'the first request')
    await click(q('.ra [data-mode="seeds"]'))
    expect(s.estimateUrls).toHaveLength(1)
    await advance(500)
    expect(s.estimateUrls).toHaveLength(1)
    await click(q('.ra [data-mode="one"]'))
    await advance(500)
    expect(s.estimateUrls).toHaveLength(1)
    await advance(200)
    await flush()
    expect(s.estimateUrls).toHaveLength(2)
    expect(s.estimateUrls[1]).toBe(`id=${s.draft.id}&rev=${s.draft.rev}`)
  })

  it('drops an answer for another id:rev than the draft now has', async () => {
    const s = fresh()
    s.estimates = () => ({ status: 200, body: estimatesFixture({ id: s.draft.id, rev: s.draft.rev - 1 }) })
    await mount(s, 'experiment')
    await until(() => s.estimateUrls.length > 0, 'the estimates')
    await flush()
    expect(lines()).toEqual([])
    expect(document.querySelector('[aria-label="Estimates"]')).toBeNull()
  })

  it('keeps the earlier lines while the next answer is on its way', async () => {
    const s = fresh()
    await mount(s, 'experiment')
    await until(() => lines().length === 3, 'the first lines')
    let release: (r: Reply) => void = () => undefined
    s.estimates = () => { throw new Error('use the parked one') }
    const parked = new Promise<Reply>((res) => { release = res })
    const real = s.handle.bind(s)
    s.handle = (url, method, body) => (url.startsWith('/api/v1/draft/estimates') ? (s.estimateUrls.push(url), parked) : real(url, method, body))
    await click(q('.ra [data-mode="seeds"]'))
    await advance(700)
    expect(s.estimateUrls).toHaveLength(2)
    expect(lines()).toHaveLength(3)
    expect(q('[aria-label="Estimates"]').hasAttribute('data-loading')).toBe(true)
    release({ status: 200, body: estimatesFixture({ id: s.draft.id, rev: s.draft.rev, vram: { text: 'Needs 40 GB', level: 'warn', basis: 'Guide table' } }) })
    await flush()
    expect(lines()[0]).toMatch(/^vram:warn:VRAM.*Needs 40 GB/)
    expect(q('[aria-label="Estimates"]').hasAttribute('data-loading')).toBe(false)
  })

  it('says "Estimates unavailable" once when the request fails, and the page keeps working', async () => {
    const s = fresh()
    s.estimates = () => ({ status: 500, body: { error: 'server_error', message: 'boom' } })
    await mount(s, 'experiment')
    await until(() => s.estimateUrls.length > 0, 'the request')
    await flush()
    const note = Array.from(document.querySelectorAll('.sp-est__off'))
    expect(note).toHaveLength(1)
    expect(note[0].textContent).toBe('Estimates unavailable')
    expect(lines()).toEqual([])
    expect((q('.sp-start') as HTMLButtonElement).disabled).toBe(false)
  })

  it('shows nothing on a server that has no such route', async () => {
    const s = fresh()
    s.estimates = () => ({ status: 404, body: { error: 'not_found', message: 'not found' } })
    await mount(s, 'experiment')
    await until(() => s.estimateUrls.length > 0, 'the request')
    await flush()
    expect(document.querySelector('[aria-label="Estimates"]')).toBeNull()
  })
})

/** Park the next requests that match: each call waits for its own release. */
function park(s: Server, match: (url: string, method: string) => boolean) {
  const real = s.handle.bind(s)
  const waiting: { release: (r: Reply) => void; url: string; body: Record<string, unknown> }[] = []
  s.handle = (url, method, body) => {
    if (!match(url, method)) return real(url, method, body)
    if (url.startsWith('/api/v1/draft/estimates')) s.estimateUrls.push(url.split('?')[1])
    else s.posts.push({ path: url, body })
    return new Promise<Reply>((res) => waiting.push({ release: res, url, body }))
  }
  return { waiting, real }
}

describe('writes of the seeds box, one at a time', () => {
  it('sends the newest text again after a 409, never the older one over it', async () => {
    const s = fresh()
    await mount(s, 'experiment')
    await click(q('.ra [data-mode="seeds"]'))
    let first = true
    const real = s.handle.bind(s)
    let release: (r: Reply) => void = () => undefined
    s.handle = (url, method, body) => {
      if (method === 'POST' && url === '/api/v1/draft/run-as' && first) {
        first = false
        s.posts.push({ path: url, body })
        return new Promise<Reply>((res) => { release = res })
      }
      return real(url, method, body)
    }
    await typeIn(seedsBox(), '1-2')
    await blur(seedsBox())
    await typeIn(seedsBox(), '1-3')
    await blur(seedsBox())
    // the older write is still out: the newer one waits, it is not sent beside it
    expect(s.posted('/api/v1/draft/run-as').map((p) => p.body.seeds)).toEqual(['', '1-2'])
    const newer: Draft = { ...JSON.parse(JSON.stringify(s.draft)), rev: s.draft.rev + 4 }
    s.draft = newer
    release({ status: 409, body: { error: 'rev', message: 'The settings changed.', draft: newer } })
    await flush()
    await flush()
    expect(s.posted('/api/v1/draft/run-as').map((p) => p.body.seeds)).toEqual(['', '1-2', '1-3'])
    expect(s.draft.run_as).toEqual({ mode: 'seeds', seeds: '1-3' })
    expect(seedsBox().value).toBe('1-3')
    expect(document.querySelector('.ra .gv-err')).toBeNull()
  })
})

describe('the card across a view switch', () => {
  it('keeps unsent invalid text, its 400 and the Start hold when Guided and All settings swap', async () => {
    const s = fresh({ run_as: { mode: 'seeds', seeds: '' }, run_set: { count: 0, runs: [] } })
    await mount(s, 'guided')
    s.runAsRefusal = { status: 400, body: { error: 'bad_request', message: 'Seeds: "1-" is not a seed list.' } }
    await typeIn(seedsBox(), '1-')
    // switched before the typing pause is over: the text is written, and its answer is not lost
    await click(q('.gv-seg__b[data-view="all"]'))
    await click(q('.tp-sec[data-id="experiment"]'))
    await flush()
    expect(s.posted('/api/v1/draft/run-as').at(-1)!.body).toMatchObject({ mode: 'seeds', seeds: '1-' })
    expect(seedsBox().value).toBe('1-')
    expect(q('.ra .gv-err').textContent).toContain('is not a seed list')
    expect((q('.sp-start') as HTMLButtonElement).disabled).toBe(true)
    await advance(300)
    expect(document.querySelector('.sp-why')!.textContent).toContain('Fix Run as first')
    // and back: the Guided card shows the same text and message
    await click(q('.gv-seg__b[data-view="guided"]'))
    expect(seedsBox().value).toBe('1-')
    expect(q('.ra .gv-err').textContent).toContain('is not a seed list')
  })
})

describe('the box when the draft changes underneath', () => {
  it('takes a replacement of run_as while it has the focus and nothing was typed, and sends nothing on blur', async () => {
    const s = fresh({ run_as: { mode: 'seeds', seeds: '1-2' }, run_set: runSetFixture('1-2') })
    await mount(s, 'experiment')
    await act(async () => { seedsBox().focus() })
    const d = draftStore.current()!
    await act(async () => { draftStore.adoptFrom({ ...d, rev: d.rev + 1, run_as: { mode: 'seeds', seeds: '5-6' }, run_set: runSetFixture('5-6') }, draftStore.startTick()) })
    await flush()
    expect(seedsBox().value).toBe('5-6')
    await blur(seedsBox())
    await advance(500)
    expect(s.posted('/api/v1/draft/run-as')).toHaveLength(0)
  })

  it('keeps what the person typed since the last write, and writes it', async () => {
    const s = fresh({ run_as: { mode: 'seeds', seeds: '1-2' }, run_set: runSetFixture('1-2') })
    await mount(s, 'experiment')
    await act(async () => { seedsBox().focus() })
    await typeIn(seedsBox(), '7-9')
    const d = draftStore.current()!
    await act(async () => { draftStore.adoptFrom({ ...d, rev: d.rev + 1, run_as: { mode: 'seeds', seeds: '5-6' }, run_set: runSetFixture('5-6') }, draftStore.startTick()) })
    await flush()
    expect(seedsBox().value).toBe('7-9')
    await advance(400)
    await flush()
    expect(s.posted('/api/v1/draft/run-as').at(-1)!.body).toMatchObject({ seeds: '7-9' })
  })
})

describe('the noise check beside a set', () => {
  it('keeps its label and sends noise_check with no seeds', async () => {
    const s = fresh({ run_as: { mode: 'seeds', seeds: '1-3' }, run_set: runSetFixture('1-3') })
    s.draft.values.noise_files = 'a.safetensors'
    await mount(s, 'experiment')
    await advance(300)
    await flush()
    expect(startLabel()).toContain('Start 3 runs')
    const btn = q<HTMLButtonElement>('.sp-noise')
    expect(btn.textContent).toContain('Check probe noise')
    await click(btn)
    const start = s.posted('/api/v1/draft/start')
    expect(start).toHaveLength(1)
    expect(start[0].body).toEqual({ id: s.draft.id, rev: s.draft.rev, noise_check: true })
  })
})

describe('the estimate level words', () => {
  it('says Fits only for an ok VRAM line; ok Time and Disk lines say Estimated', async () => {
    const s = fresh()
    s.estimates = () => ({ status: 200, body: estimatesFixture({ id: s.draft.id, rev: s.draft.rev, time: { text: 'About 2 h', level: 'ok', basis: 'b' }, disk: { text: '12 GB', level: 'ok', basis: 'b' } }) })
    await mount(s, 'experiment')
    await until(() => document.querySelectorAll('.sp-est__l').length === 3, 'the lines')
    const say = (k: string) => document.querySelector(`.sp-est__l[data-est="${k}"] .rz-sr`)!.textContent
    expect(say('vram')).toBe(' (Fits)')
    expect(say('time')).toBe(' (Estimated)')
    expect(say('disk')).toBe(' (Estimated)')
  })
  it('says Warning and Unknown for those levels on any line', async () => {
    const s = fresh()
    s.estimates = () => ({ status: 200, body: estimatesFixture({ id: s.draft.id, rev: s.draft.rev, vram: { text: 'x', level: 'warn', basis: '' }, time: { text: 'y', level: 'unknown', basis: '' } }) })
    await mount(s, 'experiment')
    await until(() => document.querySelectorAll('.sp-est__l').length === 3, 'the lines')
    expect(document.querySelector('.sp-est__l[data-est="vram"] .rz-sr')!.textContent).toBe(' (Warning)')
    expect(document.querySelector('.sp-est__l[data-est="time"] .rz-sr')!.textContent).toBe(' (Unknown)')
  })
})

describe('the estimate requests, one at a time', () => {
  const lines = () => document.querySelectorAll('.sp-est__l').length

  it('waits for a slow first request, and does not fire one request per change beside it', async () => {
    const s = fresh()
    const p = park(s, (u) => u.startsWith('/api/v1/draft/estimates'))
    await mount(s, 'experiment')
    await until(() => p.waiting.length === 1, 'the first request')
    await click(q('.ra [data-mode="seeds"]'))
    await advance(700)
    await click(q('.ra [data-mode="one"]'))
    await advance(700)
    expect(p.waiting).toHaveLength(1)
    p.waiting[0].release({ status: 200, body: estimatesFixture({ id: s.draft.id, rev: s.draft.rev - 2 }) })
    await flush()
    await advance(10)
    await flush()
    // the one that follows asks for the latest rev
    expect(p.waiting).toHaveLength(2)
    expect(p.waiting[1].url).toBe(`/api/v1/draft/estimates?id=${s.draft.id}&rev=${s.draft.rev}`)
    p.waiting[1].release({ status: 200, body: estimatesFixture({ id: s.draft.id, rev: s.draft.rev }) })
    await flush()
    expect(lines()).toBe(3)
  })

  it('ignores the failure of an older request: a 404 for an old rev does not hide the lines', async () => {
    const s = fresh()
    const p = park(s, (u) => u.startsWith('/api/v1/draft/estimates'))
    await mount(s, 'experiment')
    await until(() => p.waiting.length === 1, 'the first request')
    await click(q('.ra [data-mode="seeds"]'))
    await advance(700)
    p.waiting[0].release({ status: 404, body: { error: 'not_found', message: 'gone' } })
    await flush()
    await advance(10)
    await flush()
    await until(() => p.waiting.length === 2, 'the request for the latest rev')
    p.waiting[1].release({ status: 200, body: estimatesFixture({ id: s.draft.id, rev: s.draft.rev }) })
    await flush()
    expect(lines()).toBe(3)
    expect(document.querySelector('.sp-est__off')).toBeNull()
  })

  it('aborts a request that is out when the page goes, and its answer sets nothing', async () => {
    const s = fresh()
    const p = park(s, (u) => u.startsWith('/api/v1/draft/estimates'))
    await mount(s, 'experiment')
    await until(() => p.waiting.length === 1, 'the first request')
    const sig = s.signals[0]
    expect(sig).toBeDefined()
    expect(sig!.aborted).toBe(false)
    const err = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    await act(async () => { root!.unmount() })
    root = null
    expect(sig!.aborted).toBe(true)
    p.waiting[0].release({ status: 200, body: estimatesFixture({ id: s.draft.id, rev: s.draft.rev }) })
    await flush()
    expect(err).not.toHaveBeenCalled()
    err.mockRestore()
  })
})

describe('the seeds box after failures and a changed draft', () => {
  const runAsPosts = (s: Server) => s.posted('/api/v1/draft/run-as').map((p) => `${p.body.mode}:${p.body.seeds}`)
  const parkRunAs = (s: Server) => {
    const real = s.handle.bind(s)
    let release: (r: Reply) => void = () => undefined
    let first = true
    s.handle = (url, method, body) => {
      if (method === 'POST' && url === '/api/v1/draft/run-as' && first) {
        first = false
        s.posts.push({ path: url, body })
        return new Promise<Reply>((res) => { release = res })
      }
      return real(url, method, body)
    }
    return (r: Reply) => release(r)
  }

  it('sends the text typed during a write when that write gets a 409 before the typing pause is over', async () => {
    const s = fresh({ run_as: { mode: 'seeds', seeds: '' }, run_set: { count: 0, runs: [] } })
    await mount(s, 'experiment')
    const release = parkRunAs(s)
    await typeIn(seedsBox(), '1-2')
    await blur(seedsBox())
    await typeIn(seedsBox(), '1-3')
    const newer: Draft = { ...JSON.parse(JSON.stringify(s.draft)), rev: s.draft.rev + 4 }
    s.draft = newer
    release({ status: 409, body: { error: 'rev', message: 'The settings changed.', draft: newer } })
    await flush()
    await flush()
    expect(runAsPosts(s)).toEqual(['seeds:1-2', 'seeds:1-3'])
    expect(s.draft.run_as).toEqual({ mode: 'seeds', seeds: '1-3' })
    await advance(1000)
    await flush()
    expect(runAsPosts(s)).toEqual(['seeds:1-2', 'seeds:1-3'])
    expect(seedsBox().value).toBe('1-3')
    expect(document.querySelector('.ra .gv-err')).toBeNull()
    expect(draftStore.getSnapshot().unsent.run_as).toBeUndefined()
  })

  it('sends the same text again on blur after a 400', async () => {
    const s = fresh({ run_as: { mode: 'seeds', seeds: '' }, run_set: { count: 0, runs: [] } })
    await mount(s, 'experiment')
    s.runAsRefusal = { status: 400, body: { error: 'bad_request', message: 'Seeds: no.' } }
    await typeIn(seedsBox(), '1-')
    await blur(seedsBox())
    expect(q('.ra .gv-err').textContent).toContain('no.')
    s.runAsRefusal = null
    await blur(seedsBox())
    expect(runAsPosts(s)).toEqual(['seeds:1-', 'seeds:1-'])
    expect(document.querySelector('.ra .gv-err')).toBeNull()
  })

  it('sends the same text again on blur after a lost connection, and says so meanwhile', async () => {
    const s = fresh({ run_as: { mode: 'seeds', seeds: '' }, run_set: { count: 0, runs: [] } })
    await mount(s, 'experiment')
    s.runAsOffline = true
    await typeIn(seedsBox(), '1-3')
    await blur(seedsBox())
    expect(q('.ra .gv-err').textContent).toContain('Could not save')
    expect(seedsBox().value).toBe('1-3')
    s.runAsOffline = false
    await blur(seedsBox())
    expect(s.draft.run_as).toEqual({ mode: 'seeds', seeds: '1-3' })
    expect(document.querySelector('.ra .gv-err')).toBeNull()
    expect(draftStore.getSnapshot().unsent.run_as).toBeUndefined()
  })

  it('shows a failed mode switch in one-run mode, and holds Start', async () => {
    const s = fresh({ run_as: { mode: 'seeds', seeds: '1-3' }, run_set: runSetFixture('1-3') })
    await mount(s, 'experiment')
    s.runAsRefusal = { status: 400, body: { error: 'bad_request', message: 'Not now.' } }
    await click(q('.ra [data-mode="one"]'))
    expect(q('.ra [data-mode="one"]').getAttribute('aria-pressed')).toBe('true')
    expect(q('.ra .gv-err').textContent).toContain('Not now.')
    expect(draftStore.getSnapshot().unsent.run_as).toBe('Run as')
  })

  it('ignores the late answer of draft A once the page holds draft B', async () => {
    const s = fresh({ run_as: { mode: 'seeds', seeds: '' }, run_set: { count: 0, runs: [] } })
    await mount(s, 'experiment')
    const release = parkRunAs(s)
    await typeIn(seedsBox(), '1-2')
    await blur(seedsBox())
    expect(draftStore.getSnapshot().unsent.run_as).toBe('Run as')
    const other = guidedDraftFixture({ id: `b${++ids}`, run_as: { mode: 'one', seeds: '' }, run_set: { count: 0, runs: [] } }, { set_up: true })
    s.draft = other
    s.summary = { ...s.summary, id: other.id, rev: other.rev }
    await act(async () => { draftStore.adoptFrom(other, draftStore.startTick()) })
    await flush()
    // B shows its own value and Start is not held for A's text
    expect(q('.ra').getAttribute('data-runas')).toBe('one')
    expect(draftStore.getSnapshot().unsent.run_as).toBeUndefined()
    const changed: Draft = { ...JSON.parse(JSON.stringify(other)), rev: other.rev + 1, run_as: { mode: 'seeds', seeds: '9-10' } }
    release({ status: 200, body: { draft: { ...changed, id: 'a-old' } } })
    await flush()
    await flush()
    expect(q('.ra').getAttribute('data-runas')).toBe('one')
    expect(draftStore.getSnapshot().unsent.run_as).toBeUndefined()
    expect(runAsPosts(s)).toEqual(['seeds:1-2'])
  })

  it('treats a write that never answers as a failure after 15 s, so Start is not held for ever by the wait', async () => {
    const s = fresh({ run_as: { mode: 'seeds', seeds: '' }, run_set: { count: 0, runs: [] } })
    await mount(s, 'experiment')
    parkRunAs(s)
    await typeIn(seedsBox(), '1-2')
    await blur(seedsBox())
    await advance(14000)
    expect(document.querySelector('.ra .gv-err')).toBeNull()
    await advance(1500)
    await flush()
    expect(q('.ra .gv-err').textContent).toContain('did not answer')
    // not stuck: blur sends the same text again
    await blur(seedsBox())
    expect(s.draft.run_as).toEqual({ mode: 'seeds', seeds: '1-2' })
    expect(document.querySelector('.ra .gv-err')).toBeNull()
  })
})

describe('one estimate request per rev', () => {
  it('asks once for the latest rev when changes came during a request, and not again for it', async () => {
    const s = fresh()
    const p = park(s, (u) => u.startsWith('/api/v1/draft/estimates'))
    await mount(s, 'experiment')
    await until(() => p.waiting.length === 1, 'the first request')
    const first = s.draft.rev
    await click(q('.ra [data-mode="seeds"]'))
    await advance(100)
    await click(q('.ra [data-mode="one"]'))
    await advance(100)
    p.waiting[0].release({ status: 200, body: estimatesFixture({ id: s.draft.id, rev: first }) })
    await flush()
    await advance(2000)
    await flush()
    const revs = s.estimateUrls.map((u) => u.split('rev=')[1])
    expect(revs).toEqual([String(first), String(s.draft.rev)])
    expect(new Set(revs).size).toBe(revs.length)
  })
})