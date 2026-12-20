// @vitest-environment happy-dom
// Release 3b through the real components, with a fake server: the Run as control (one run / several seeds) in All settings
// and in Guided, bound to the settings draft's store as keys run_as_mode and run_as_seeds of PATCH /draft; the runs list,
// Start / Queue labels for a set, and the summary's estimate lines.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { dismissNote } from './trainActions'
import { forgetRecipes } from './guideCalls'
import { VIEW_KEY } from './guideModel'
import { TrainPage } from './TrainPage'
import { draftStore, forgetFetched } from './trainData'
import { estimatesFixture, guidedDraftFixture, guidedSchemaFixture, optionsFixture, recipesFixture, runSetFixture, summaryFixture } from './trainFixtures'
import type { Draft, Summary } from './trainTypes'

const held = vi.hoisted(() => ({ state: null as unknown }))
vi.mock('./store', async (orig) => ({ ...(await orig<typeof import('./store')>()), currentState: () => held.state }))
;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

interface Reply { status: number; body: unknown }

/** The server's seeds parser, as far as these tests need it: empty, +n, a range, a list. */
const parses = (t: string) => /^\s*(\+\s*\d+|\d+\s*-\s*\d+|\d+(\s*,\s*\d+)*)?\s*$/.test(t)
const NOTE = (t: string) => `'${t.trim()}' is not a seed list: use 1-4, 1, 3, 7 or +1, or leave it empty.`

/** A draft whose run_as keys (values and fields) say what its run_as says, as the server serves them. */
function served(d: Draft): Draft {
  const r = d.run_as ?? { mode: 'one', seeds: '' }
  const note = r.mode === 'seeds' && !parses(r.seeds) ? { note: NOTE(r.seeds) } : {}
  return {
    ...d,
    run_as: r,
    run_set: r.mode === 'seeds' && parses(r.seeds) ? d.run_set ?? runSetFixture(r.seeds) : { count: 0, runs: [] },
    values: { ...d.values, run_as_mode: r.mode, run_as_seeds: r.seeds },
    fields: { ...d.fields, run_as_mode: { enabled: true, visible: true, label: 'Run as' }, run_as_seeds: { enabled: true, visible: true, label: 'Seeds', ...note } }
  }
}

class Server {
  posts: { path: string; body: Record<string, unknown> }[] = []
  estimateUrls: string[] = []
  signals: (AbortSignal | undefined)[] = []
  summary: Summary
  /** What the estimates route answers (a function, so a test can change it between calls). */
  estimates: () => Reply = () => ({ status: 200, body: estimatesFixture({ id: this.draft.id, rev: this.draft.rev }) })
  constructor(public draft: Draft) {
    this.summary = summaryFixture({ id: draft.id, rev: draft.rev, start: { can: true, why: '' }, queue: { can: true, why: '' }, issues: [], changes: [] })
    this.resummarize()
  }

  /** The summary of the draft held: a set whose text does not parse cannot start (the server's issue). */
  resummarize(): void {
    const r = this.draft.run_as
    const bad = r?.mode === 'seeds' && !parses(r.seeds)
    const why = bad ? `The seeds are not usable: ${NOTE(r!.seeds)}` : ''
    this.summary = { ...this.summary, id: this.draft.id, rev: this.draft.rev, start: { can: !bad, why }, queue: { can: !bad, why } }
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
    this.posts.push({ path: method === 'PATCH' ? 'PATCH /draft' : path, body })
    if (method === 'PATCH' && path === '/api/v1/draft') {
      if (body.id !== this.draft.id || body.rev !== this.draft.rev) return { status: 409, body: { error: 'rev', message: 'The settings changed.', draft: this.draft } }
      const set = (body.set ?? {}) as Record<string, unknown>
      const reset = (body.reset ?? []) as string[]
      const r = { ...(this.draft.run_as ?? { mode: 'one' as const, seeds: '' }) }
      if ('run_as_mode' in set) r.mode = set.run_as_mode === 'seeds' ? 'seeds' : 'one'
      if ('run_as_seeds' in set) r.seeds = String(set.run_as_seeds)
      if (reset.includes('run_as_mode')) r.mode = 'one'
      if (reset.includes('run_as_seeds')) r.seeds = ''
      const next: Draft = JSON.parse(JSON.stringify(this.draft))
      next.values = { ...next.values, ...Object.fromEntries(Object.entries(set).filter(([k]) => !k.startsWith('run_as_'))) }
      next.rev += 1
      next.run_as = r
      delete next.run_set
      this.draft = served(next)
      this.resummarize()
      return { status: 200, body: { ...this.draft, skipped: [], overridden: [] } }
    }
    return { status: 404, body: { error: 'not_found', message: 'not found' } }
  }

  /** The PATCH bodies sent so far. */
  patches(): Record<string, unknown>[] {
    return this.posts.filter((p) => p.path === 'PATCH /draft').map((p) => p.body)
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

/** As until, with the clock moving too (the summary waits 300 ms after a change of the draft). */
async function untilTimed(cond: () => boolean, what: string): Promise<void> {
  for (let i = 0; i < 100; i++) {
    if (cond()) return
    await advance(50)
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
  // a desktop window: beside the rail the Train page keeps its ticket column from 1240 px up (happy-dom starts at 1024)
  ;(window as unknown as { happyDOM: { setViewport(v: { width: number; height: number }): void } }).happyDOM.setViewport({ width: 1280, height: 800 })
  forgetFetched()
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

const fresh = (over: Partial<Draft> = {}) => new Server(served(guidedDraftFixture({ id: `r${++ids}`, ...over }, { set_up: true })))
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
const startOff = () => (q('.sp-start') as HTMLButtonElement).disabled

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

  it('sends the switch as run_as_mode at once and the typed box as run_as_seeds after the pause, and lists the runs', async () => {
    const s = fresh()
    await mount(s, 'experiment')
    const rev = s.draft.rev
    await click(q('.ra [data-mode="seeds"]'))
    expect(s.patches()).toEqual([{ id: s.draft.id, rev, set: { run_as_mode: 'seeds' } }])
    const box = seedsBox()
    expect(box.placeholder).toBe('1-4')
    expect(document.querySelector('.ra__hint')!.textContent).toContain('1-4')
    await typeIn(box, '1-3')
    await advance(300)
    await flush()
    expect(s.patches()).toHaveLength(1) // (still inside the 400 ms)
    await advance(100)
    await flush()
    expect(s.patches()).toHaveLength(2)
    expect(s.patches()[1]).toEqual({ id: s.draft.id, rev: rev + 1, set: { run_as_seeds: '1-3' } })
    const rows = Array.from(document.querySelectorAll('.ra__runs li')).map((li) => li.textContent)
    expect(rows).toEqual(['seed 1elena_s1', 'seed 2elena_s2', 'seed 3elena_s3'])
    // the buttons say how many runs
    await untilTimed(() => startLabel()!.includes('Start 3 runs'), 'the run count on Start')
    expect(queueLabel()).toContain('Queue 3 runs')
    // back to one run: only the mode goes (the server keeps the text)
    await click(q('.ra [data-mode="one"]'))
    expect(s.patches().at(-1)).toEqual({ id: s.draft.id, rev: rev + 2, set: { run_as_mode: 'one' } })
    expect(s.draft.run_as).toEqual({ mode: 'one', seeds: '1-3' })
    expect(startLabel()).not.toContain('runs')
  })

  it('sends a typed box when it loses the focus, before the typing pause is over', async () => {
    const s = fresh({ run_as: { mode: 'seeds', seeds: '' } })
    await mount(s, 'experiment')
    await typeIn(seedsBox(), '+1')
    await blur(seedsBox())
    expect(s.patches().at(-1)).toMatchObject({ set: { run_as_seeds: '+1' } })
  })

  it('shows the server\'s note under the box for text that does not parse, and the summary keeps Start off', async () => {
    const s = fresh({ run_as: { mode: 'seeds', seeds: '' } })
    await mount(s, 'experiment')
    await typeIn(seedsBox(), '1-')
    await blur(seedsBox())
    // the text is taken as typed: the server holds it and says what is wrong with it
    expect(s.patches().at(-1)).toMatchObject({ set: { run_as_seeds: '1-' } })
    expect(s.draft.run_as).toEqual({ mode: 'seeds', seeds: '1-' })
    expect(q('.ra .tf__note').textContent).toContain('is not a seed list')
    expect(seedsBox().value).toBe('1-')
    expect(seedsBox().getAttribute('aria-invalid')).toBe('true')
    await untilTimed(() => document.querySelector('.sp-why')?.textContent?.includes('not usable') === true, 'the summary\'s reason')
    expect(startOff()).toBe(true)
    // typing again: the note is not shown for text the server has not seen yet; a good text is taken
    await typeIn(seedsBox(), '1-2')
    expect(document.querySelector('.ra .tf__note')).toBeNull()
    await advance(400)
    await flush()
    await untilTimed(() => startLabel()!.includes('Start 2 runs'), 'Start 2 runs')
    expect(document.querySelector('.ra .tf__note')).toBeNull()
    await untilTimed(() => !startOff(), 'Start on again')
  })

  it('names the first 8 runs and then "and N more"', async () => {
    const s = fresh({ run_as: { mode: 'seeds', seeds: '1-12' } })
    await mount(s, 'experiment')
    const rows = Array.from(document.querySelectorAll('.ra__runs li')).map((li) => li.textContent)
    expect(rows).toHaveLength(9)
    expect(rows[7]).toBe('seed 8elena_s8')
    expect(rows[8]).toBe('and 4 more')
    expect(startLabel()).toContain('Start 12 runs')
  })

  it('is the same value at the end of the Guided view', async () => {
    const s = fresh({ run_as: { mode: 'seeds', seeds: '5, 9' } })
    await mount(s, 'guided')
    expect(document.querySelector('.gv')).not.toBeNull()
    expect(seedsBox().value).toBe('5, 9')
    expect(Array.from(document.querySelectorAll('.ra__runs li')).map((li) => li.textContent)).toEqual(['seed 5elena_s5', 'seed 9elena_s9'])
    await click(q('.ra [data-mode="one"]'))
    expect(s.patches().at(-1)).toMatchObject({ set: { run_as_mode: 'one' } })
    expect(q('.ra').getAttribute('data-runas')).toBe('one')
  })

  it('takes the newer draft after a 409 rev and sends the same change again on it', async () => {
    const s = fresh()
    await mount(s, 'experiment')
    const old = s.draft
    // another tab changed the draft: the page still holds the old rev
    s.draft = { ...JSON.parse(JSON.stringify(old)), rev: old.rev + 5 }
    await click(q('.ra [data-mode="seeds"]'))
    const sent = s.patches()
    expect(sent).toHaveLength(2)
    expect(sent[0]).toMatchObject({ rev: old.rev, set: { run_as_mode: 'seeds' } })
    expect(sent[1]).toMatchObject({ rev: old.rev + 5, set: { run_as_mode: 'seeds' } })
    expect(q('.ra').getAttribute('data-runas')).toBe('seeds')
  })
})

describe('the seeds box and the store', () => {
  it('keeps the text across a Guided / All settings switch mid-typing, holds Start meanwhile, and sends it once', async () => {
    const s = fresh({ run_as: { mode: 'seeds', seeds: '' } })
    await mount(s, 'guided')
    await typeIn(seedsBox(), '1-')
    // the store holds the typed text: Start waits for it
    expect(startOff()).toBe(true)
    await click(q('.gv-seg__b[data-view="all"]'))
    await click(q('.tp-sec[data-id="experiment"]'))
    await flush()
    expect(seedsBox().value).toBe('1-')
    expect(s.patches()).toHaveLength(0)
    await advance(400)
    await flush()
    expect(s.patches()).toEqual([{ id: s.draft.id, rev: s.draft.rev - 1, set: { run_as_seeds: '1-' } }])
    expect(seedsBox().value).toBe('1-')
    expect(q('.ra .tf__note').textContent).toContain('is not a seed list')
    await untilTimed(() => document.querySelector('.sp-why')?.textContent?.includes('not usable') === true, 'the summary\'s reason')
    expect(startOff()).toBe(true)
    // and back: the Guided card shows the same text and note
    await click(q('.gv-seg__b[data-view="guided"]'))
    expect(seedsBox().value).toBe('1-')
    expect(q('.ra .tf__note').textContent).toContain('is not a seed list')
    expect(s.patches()).toHaveLength(1)
  })

  it('does not claim a run count while the box holds text the server has not answered', async () => {
    const s = fresh({ run_as: { mode: 'seeds', seeds: '1-3' } })
    await mount(s, 'experiment')
    expect(startLabel()).toContain('Start 3 runs')
    await typeIn(seedsBox(), '1-5')
    expect(startLabel()).not.toContain('runs')
    await advance(400)
    await flush()
    await untilTimed(() => startLabel()!.includes('Start 5 runs'), 'Start 5 runs')
  })

  it('keeps Start off inside the typing pause, then starts on the rev the seeds text made', async () => {
    const s = fresh({ run_as: { mode: 'seeds', seeds: '1-3' } })
    await mount(s, 'experiment')
    await typeIn(seedsBox(), '2-4')
    expect(startOff()).toBe(true)
    await blur(seedsBox())
    await untilTimed(() => !startOff(), 'Start on')
    await click(q('.sp-start'))
    await flush()
    expect(s.posts.map((p) => p.path)).toEqual(['PATCH /draft', '/api/v1/draft/start'])
    expect(s.posted('/api/v1/draft/start')[0].body).toMatchObject({ id: s.draft.id, rev: s.draft.rev })
  })

  it('takes a Load that replaces run_as into the box and the switch', async () => {
    const s = fresh({ run_as: { mode: 'seeds', seeds: '1-2' } })
    await mount(s, 'experiment')
    expect(seedsBox().value).toBe('1-2')
    const d = draftStore.current()!
    const loaded = served({ ...d, rev: d.rev + 1, run_as: { mode: 'seeds', seeds: '5-6' }, run_set: undefined })
    s.draft = loaded
    await act(async () => { draftStore.adoptFrom(loaded, draftStore.startTick()) })
    await flush()
    expect(seedsBox().value).toBe('5-6')
    expect(Array.from(document.querySelectorAll('.ra__runs li')).map((li) => li.textContent)).toEqual(['seed 5elena_s5', 'seed 6elena_s6'])
    const one = served({ ...loaded, rev: loaded.rev + 1, run_as: { mode: 'one', seeds: '5-6' } })
    s.draft = one
    await act(async () => { draftStore.adoptFrom(one, draftStore.startTick()) })
    await flush()
    expect(q('.ra [data-mode="one"]').getAttribute('aria-pressed')).toBe('true')
    expect(document.querySelector('input[aria-label="Seeds"]')).toBeNull()
    await advance(1000)
    expect(s.patches()).toHaveLength(0)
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
    // (since 4.145.0 the basis is folded under the line: its words are unchanged, one click away)
    expect(document.querySelector('.sp-est__basis p')!.textContent).toBe('Your run elena_v3 on cuda:0')
    expect(document.querySelector('.sp-est__basis summary')!.textContent).toBe('How this is worked out')
    expect(document.querySelector<HTMLDetailsElement>('.sp-est__basis')!.open).toBe(false)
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

describe('the noise check beside a set', () => {
  it('keeps its label and sends noise_check with no seeds', async () => {
    const s = fresh({ run_as: { mode: 'seeds', seeds: '1-3' } })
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
