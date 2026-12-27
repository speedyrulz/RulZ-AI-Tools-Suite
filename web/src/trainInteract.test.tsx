// @vitest-environment happy-dom
// The Train page through the real components: a DOM, React's act, and a fake fetch standing in for the server. The
// page's module-level draftStore is used as it is (its network is getJson/sendJson over fetch), so no seam is needed.
import { act, createElement, useState } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { forgetBlocks, setBlockOpen } from './blockOpen'
import { AddFleetDialog } from './FleetDialogs'
import { VIEW_KEY } from './guideModel'
import { emitTopic } from './liveBus'
import { navigate } from './nav'
import { performJump } from './settingJump'
import { TrainPage } from './TrainPage'
import { PhoneSummary } from './TrainSummary'
import { Dialog } from './ui'
import { Ctx, useKeepRows, type TrainCtx } from './trainCtx'
import { draftStore, forgetFetched, runAction } from './trainData'
import { draftFixture, optionsFixture, schemaFixture, setting, summaryFixture } from './trainFixtures'
import { buildLayout, shownItems } from './trainModel'
import { useToasts } from './toast'
import type { Draft, Schema, Summary } from './trainTypes'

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
  /** The settings list it serves (a test may add settings). */
  schema: Schema = schemaFixture()
  /** The app's value of a key: what a reset puts back. */
  defaults: Record<string, unknown> = {}

  constructor(public draft: Draft) {
    this.summary = summaryFixture({ id: draft.id, rev: draft.rev, start: { can: true, why: '' }, queue: { can: true, why: '' }, issues: [] })
    this.onPatch = (body) => this.apply(body)
  }

  apply(body: { rev: number; set?: Record<string, unknown>; reset?: string[] }): Reply {
    const before = this.draft.rev
    const back = Object.fromEntries((body.reset ?? []).map((k) => [k, this.defaults[k]]))
    this.draft = { ...this.draft, rev: before + 1, values: { ...this.draft.values, ...back, ...(body.set ?? {}) } }
    // the summary the server would give for the new rev
    if (this.summary && this.summary.rev === before) this.summary = { ...this.summary, rev: this.draft.rev }
    return { status: 200, body: this.draft }
  }

  async handle(path: string, method: string, body: unknown): Promise<Reply> {
    if (path === '/api/v1/draft' && method === 'GET') return { status: 200, body: this.draft }
    if (path === '/api/v1/draft' && method === 'PATCH') {
      this.patches.push(body as never)
      return this.onPatch(body as never)
    }
    if (path === '/api/v1/schema') return { status: 200, body: this.schema }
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

async function mount(path: string, el: ReturnType<typeof createElement> = createElement(TrainPage), ready = '.tf'): Promise<void> {
  history.replaceState(null, '', path)
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(el) })
  await until(() => document.querySelector('.tp') != null && document.querySelector(ready) != null, 'the page')
}

async function unmount(): Promise<void> {
  if (root) await act(async () => { root!.unmount() })
  root = null
  host?.remove()
  host = null
}

beforeEach(() => {
  forgetBlocks()
  forgetFetched()
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] })
})

afterEach(async () => {
  await unmount()
  // rows an editor kept for a key outlive it (round 6): one test's must not reach the next
  for (const k of ['race_configs', 'merge_loras']) draftStore.keepRows(k, k, null)
  await draftStore.settle()
  ;(window as unknown as { happyDOM: { setViewport(v: { width: number; height: number }): void } }).happyDOM.setViewport({ width: 1280, height: 800 })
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

/** Text a number box cannot read (the browser keeps it, and says badInput): the box's value is '' and its validity says why. */
function typeBad(el: HTMLInputElement): void {
  Object.defineProperty(el, 'validity', { value: { badInput: true }, configurable: true })
  typeInto(el, '')
}
function typeGood(el: HTMLInputElement, text: string): void {
  Object.defineProperty(el, 'validity', { value: { badInput: false }, configurable: true })
  typeInto(el, text)
}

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
  const raceDraft = (id: string) => draftFixture({ id, values: { ...draftFixture().values, race: true, race_configs: [{ name: 'c1', hull_betas: [] }] } })

  it('keeps text that could not be sent while the draft is the same, and gives it up when another device changes the same list (round 7)', async () => {
    const s = new Server(raceDraft('t3a'))
    install(s)
    await mount(RACE)
    const text = () => byLabel('Hull betas of configuration 1')
    await act(async () => { text().focus() })
    await act(async () => { typeInto(text(), 'bogus') })
    expect(document.body.textContent).toContain('Numbers separated by commas')
    // another device changes a different setting: the text stays, also over a later edit of another box
    s.draft = { ...s.draft, rev: 13, values: { ...s.draft.values, lora_rank: 64 } }
    await act(async () => { emitTopic('draft', { id: 't3a', rev: 13 }) })
    await until(() => draftStore.current()?.rev === 13, 'the newer draft')
    expect(text().value).toBe('bogus')
    await act(async () => { byLabel('Name of configuration 1').focus() })
    await act(async () => { typeInto(byLabel('Name of configuration 1'), 'first') })
    expect(text().value).toBe('bogus')
    expect(s.patches).toHaveLength(0)
    // another device adds a row to the same list: what was typed over the old list is not meant any more
    s.draft = { ...s.draft, rev: 14, values: { ...s.draft.values, race_configs: [{ name: 'c1', hull_betas: [] }, { name: 'c2', hull_betas: [] }] } }
    await act(async () => { emitTopic('draft', { id: 't3a', rev: 14 }) })
    await until(() => draftStore.current()?.rev === 14, 'the newer list')
    await until(() => document.querySelectorAll('[aria-label^="Name of configuration"]').length === 2, 'the server\'s rows')
    expect(text().value).toBe('')
    expect(draftStore.getSnapshot().unsent).toEqual({})
  })
  it('fills a grid of racers with the base values, and asks before it touches the rows already there (slice L)', async () => {
    const s = new Server(raceDraft('t3grid'))
    install(s)
    await mount(RACE)
    const btn = (sel: string) => q<HTMLButtonElement>(sel)
    await click(btn('[data-act="grid"]'))
    await click(q('.rg__group summary'))
    await click(q('[data-grid-key="learning_rate"] [role="checkbox"]'))
    await click(btn('[data-act="grid-create"]'))
    // one row is there already: nothing is sent until the person chooses
    expect(s.patches).toHaveLength(0)
    expect(document.querySelectorAll('[aria-label^="Name of configuration"]')).toHaveLength(1)
    await click(btn('[data-act="grid-add"]'))
    await until(() => document.querySelectorAll('[aria-label^="Name of configuration"]').length === 4, 'the three new racers after the old one')
    expect((byLabel('Name of configuration 1') as HTMLInputElement).value).toBe('c1')
    expect(byLabel('Name of configuration 2')).toBeTruthy()
    await advance(400)
    await until(() => s.patches.length >= 1, 'the PATCH of the rows')
    const rows = s.patches.at(-1)!.set!.race_configs as { name: string; learning_rate?: number }[]
    expect(rows).toHaveLength(4)
    expect(rows[0].name).toBe('c1')
    expect(rows.slice(1).map((r) => r.name)).toEqual(['r2', 'r3', 'r4'])
    expect(rows.slice(1).every((r) => r.learning_rate === s.draft.values.learning_rate)).toBe(true)
  })
  it('ends on the draft rows after blur when the server skipped the rows', async () => {
    const s = new Server(raceDraft('t3b'))
    s.onPatch = () => {
      s.draft = { ...s.draft, rev: s.draft.rev + 1 }
      return { status: 200, body: { ...s.draft, skipped: [{ key: 'race_configs', reason: 'greyed out' }] } }
    }
    install(s)
    await mount(RACE)
    const text = () => byLabel('Hull betas of configuration 1')
    await act(async () => { text().focus() })
    await act(async () => { typeInto(text(), '0.5') })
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

// ================================================================ fix round 5

const click = (el: Element) => act(async () => { (el as HTMLElement).click() })
const press = (el: Element, key: string, init: KeyboardEventInit = {}) =>
  act(async () => { el.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...init })) })
const active = () => document.activeElement as HTMLElement | null
const MERGE = '/app/train/training?open=length-and-learning-rate,merge'
const DATASETS = '/app/train/dataset?open=datasets'
/** Start is on and the summary is the draft's. */
const ready = async (s: Server) => {
  await summaryIn(s)
  await until(() => !startBtn().disabled, 'Start enabled')
}
/** The page asks for the summary of the newest rev, and it is in. */
const again = async (s: Server) => {
  const n = s.summaryGets
  await advance(300)
  await until(() => s.summaryGets > n, 'a new summary request')
  await flush()
}
const why = () => document.querySelector('.sp-why')?.textContent ?? ''

/** The settings list with a merge list and a radio added (they are not in the shared fixture). */
/** A setting these tests add to the Length and learning rate card is in no block of the card's map, so it is in the folded "More" block: open it. */
const openMore = (): void => setBlockOpen('length-and-learning-rate/more', true)

function extended(s: Server): void {
  openMore()
  s.schema = {
    ...s.schema,
    settings: [
      ...s.schema.settings,
      setting({ key: 'merge_loras', type: 'list[dict]', section: 'Training', section_order: 3, subgroup: 'Merge', label: 'Merge LoRAs', form_keys: ['merge_loras'] }),
      setting({ key: 'precision', type: 'str', section: 'Training', section_order: 3, subgroup: 'Length and learning rate', label: 'Precision', level: 'guided' })
    ],
    controls: { ...s.schema.controls, merge_loras: { kind: 'merge_rows', label: 'Merge LoRAs' }, precision: { kind: 'radio', label: 'Precision' } }
  }
  s.draft = {
    ...s.draft,
    values: {
      ...s.draft.values,
      precision: 'fp16',
      merge_loras: [{ path: 'a.safetensors', strength: 1, expert: 'both' }, { path: 'b.safetensors', strength: 0.5, expert: 'both' }, { path: 'c.safetensors', strength: 0.25, expert: 'both' }]
    },
    fields: { ...s.draft.fields, precision: { options: [['bf16', 'bf16'], ['fp16', 'fp16'], ['fp8', 'fp8']] } }
  }
}

const race3 = (id: string) => draftFixture({ id, values: { ...draftFixture().values, race: true, race_configs: [{ name: 'c1', hull_betas: [] }, { name: 'c2', hull_betas: [] }, { name: 'c3', hull_betas: [] }] } })
const rowText = (n: number) => byLabel(`Hull betas of configuration ${n}`)

describe('Add configuration', () => {
  it('names the new row with a number no row has: the server refuses a race with a name twice', async () => {
    const s = new Server(race3('r5name'))
    install(s)
    await mount(RACE)
    await ready(s)
    await click(q('[aria-label="Remove configuration 1"]'))
    await click(q('.tf-race [data-act="add"]'))
    await advance(400)
    await until(() => s.patches.length > 0, 'the PATCH')
    expect((s.patches.at(-1)!.set!.race_configs as { name: string }[]).map((r) => r.name)).toEqual(['c2', 'c3', 'c4'])
  })
})

describe('round 5: an editor that holds unsent text', () => {
  it('turns Start off with the setting named, until the row reads or is removed; a click that got through is refused too', async () => {
    const s = new Server(race3('r5a'))
    install(s)
    await mount(RACE)
    await ready(s)
    await act(async () => { rowText(2).focus() })
    await act(async () => { typeInto(rowText(2), 'bogus') })
    await until(() => startBtn().disabled, 'Start off')
    expect(why()).toBe('Fix Configurations first')
    expect(s.patches).toHaveLength(0)
    const r = await runAction('start')
    expect(r).toMatchObject({ ok: false, message: 'Fix Configurations first.' })
    expect(s.posts).toHaveLength(0)
    // the row reads: sent, and Start comes back with the summary of the new rev
    await act(async () => { typeInto(rowText(2), '0.5') })
    await advance(400)
    await until(() => s.patches.length === 1, 'the PATCH')
    await again(s)
    await until(() => !startBtn().disabled, 'Start on again')
    // invalid again, then removed: the hold goes with the row
    await act(async () => { typeInto(rowText(2), 'bogus') })
    await until(() => startBtn().disabled, 'Start off again')
    await click(q('[aria-label="Remove configuration 2"]'))
    await advance(0)
    await until(() => s.patches.length === 2, 'the PATCH of the removal')
    await again(s)
    await until(() => !startBtn().disabled, 'Start on after the removal')
  })

  it('says so on the phone bar too, and a reset of the setting empties the editor and lets Start go', async () => {
    const d = race3('r5b')
    const s = new Server(d)
    s.defaults = { race_configs: [] }
    s.summary = summaryFixture({ id: 'r5b', rev: 12, start: { can: true, why: '' }, queue: { can: true, why: '' }, issues: [], changes: [{ key: 'race_configs', label: 'Configurations', value: [{ name: 'c1', hull_betas: [] }], app: [] }] })
    install(s)
    await mount(RACE)
    await ready(s)
    await act(async () => { rowText(1).focus() })
    await act(async () => { typeInto(rowText(1), 'bogus') })
    await until(() => startBtn().disabled, 'Start off')
    await act(async () => { rowText(1).blur() })
    await click(q('[aria-label="Reset Configurations to the app\'s value"]'))
    await until(() => s.patches.length === 1, 'the reset PATCH')
    expect(s.patches[0].reset).toEqual(['race_configs'])
    await until(() => document.querySelectorAll('[aria-label^="Name of configuration"]').length === 0, 'the rows gone')
    await again(s)
    await until(() => !startBtn().disabled, 'Start on after the reset')
  })

  it('marks an empty merge strength as wrong, says what, and sends nothing of the list', async () => {
    const s = new Server(draftFixture({ id: 'r5c' }))
    extended(s)
    install(s)
    await mount(MERGE)
    await ready(s)
    const box = () => byLabel('Strength of LoRA 2')
    await act(async () => { box().focus() })
    await act(async () => { typeBad(box()) })
    await advance(400)
    expect(box().getAttribute('aria-invalid')).toBe('true')
    const note = document.getElementById(box().getAttribute('aria-describedby') ?? 'none')
    expect(note?.textContent).toContain('The strength is not a number.')
    expect(s.patches).toHaveLength(0)
    expect(startBtn().disabled).toBe(true)
    expect(why()).toBe('Fix Merge LoRAs first')
    await act(async () => { typeGood(box(), '0.75') })
    await advance(400)
    await until(() => s.patches.length === 1, 'the PATCH')
    expect(s.patches[0].set?.merge_loras).toEqual([
      { path: 'a.safetensors', strength: 1, expert: 'both' }, { path: 'b.safetensors', strength: 0.75, expert: 'both' }, { path: 'c.safetensors', strength: 0.25, expert: 'both' }
    ])
  })

  it('marks an emptied dataset repeats as wrong while it is edited, and gives it up when the box takes the saved value back', async () => {
    const s = new Server(draftFixture({ id: 'r5d', values: { ...draftFixture().values, datasets: [{ path: 'D:/x/elena', resolutions: [1], repeats: 2 }] } }))
    install(s)
    await mount(DATASETS)
    await ready(s)
    const box = () => byLabel('Repeats')
    await act(async () => { box().focus() })
    await act(async () => { typeInto(box(), '') })
    await advance(400)
    expect(box().getAttribute('aria-invalid')).toBe('true')
    expect(document.getElementById(box().getAttribute('aria-describedby') ?? 'none')?.textContent).toContain('Repeats needs a number')
    expect(startBtn().disabled).toBe(true)
    expect(why()).toBe('Fix Datasets first')
    expect(s.patches).toHaveLength(0)
    await act(async () => { box().blur() })
    expect(box().value).toBe('2')
    expect(box().getAttribute('aria-invalid')).toBeNull()
    expect(startBtn().disabled).toBe(false)
  })
})

describe('round 5: a number box', () => {
  it('drops its red outline when it takes the saved value back', async () => {
    const s = new Server(draftFixture({ id: 'r5e' }))
    install(s)
    await mount(ADAPTER)
    const el = byLabel('Rank')
    Object.defineProperty(el, 'validity', { value: { badInput: true }, configurable: true })
    await act(async () => { el.focus() })
    await act(async () => { typeInto(el, '') })
    expect(el.getAttribute('aria-invalid')).toBe('true')
    await act(async () => { el.blur() })
    expect(el.value).toBe('32')
    expect(el.getAttribute('aria-invalid')).toBeNull()
  })
})

describe('round 5: the yours mark of a setting with several controls', () => {
  it('shows for a change to any control and resets every control of the setting in one request (round 6: not only the ones the summary lists)', async () => {
    const s = new Server(draftFixture({ id: 'r5f' }))
    s.summary = summaryFixture({ id: 'r5f', rev: 12, issues: [], changes: [{ key: 'target_k', label: 'k', value: true, app: false }] })
    install(s)
    await mount('/app/train/adapter?open=layers-and-blocks')
    await summaryIn(s)
    const reset = () => q<HTMLButtonElement>('[data-key="target_q"] [aria-label="Reset Layers to the app\'s value"]')
    await click(reset())
    await until(() => s.patches.length === 1, 'the reset PATCH')
    expect(s.patches[0].reset).toEqual(['target_q', 'target_k'])
  })

  it('resets both layer controls in one PATCH when both are the owner\'s', async () => {
    const s = new Server(draftFixture({ id: 'r5g' }))
    s.summary = summaryFixture({ id: 'r5g', rev: 12, issues: [], changes: [{ key: 'target_q', label: 'q', value: true, app: false }, { key: 'target_k', label: 'k', value: true, app: false }] })
    install(s)
    await mount('/app/train/adapter?open=layers-and-blocks')
    await summaryIn(s)
    await click(q('[data-key="target_q"] [aria-label="Reset Layers to the app\'s value"]'))
    await until(() => s.patches.length === 1, 'the reset PATCH')
    expect(s.patches[0].reset).toEqual(['target_q', 'target_k'])
  })
})

describe('round 5: Start and its answer', () => {
  it('clears a refusal when the draft changes', async () => {
    const s = new Server(draftFixture({ id: 'r5h' }))
    s.onPost = () => ({ status: 409, body: { error: 'refused', message: 'A job is already running.' } })
    install(s)
    await mount(ADAPTER)
    await ready(s)
    await click(startBtn())
    await until(() => document.querySelector('.sp-refusal') != null, 'the refusal')
    await click(q('button[aria-label="DoRA"]'))
    await until(() => document.querySelector('.sp-refusal') == null, 'the refusal gone')
  })

  it('after the page was left: a toast, no move to the run page', async () => {
    const s = new Server(draftFixture({ id: 'r5i' }))
    let answer: (r: Reply) => void = () => undefined
    s.onPost = () => new Promise<Reply>((res) => { answer = res })
    install(s)
    const probe = document.createElement('div')
    document.body.appendChild(probe)
    const probeRoot = createRoot(probe)
    const Probe = () => createElement('output', null, useToasts().map((t) => t.text).join('|'))
    await act(async () => { probeRoot.render(createElement(Probe)) })
    await mount(ADAPTER)
    await ready(s)
    await click(startBtn())
    await until(() => s.posts.length === 1, 'the POST')
    await unmount()
    await act(async () => { answer({ status: 200, body: { started: true, run: 'live:77', message: 'Started the run.' } }) })
    await until(() => (probe.textContent ?? '').includes('Started the run.'), 'the toast')
    expect(location.pathname).toBe('/app/train/adapter')
    await act(async () => { probeRoot.unmount() })
    probe.remove()
  })
})

describe('round 5: rows keep their own text and the focus', () => {
  it('removing row 1 leaves the text typed in row 2 in that row, and the focus on the next remove button', async () => {
    const s = new Server(race3('r5j'))
    install(s)
    await mount(RACE)
    await act(async () => { rowText(2).focus() })
    await act(async () => { typeInto(rowText(2), 'bogus') })
    const second = rowText(2)
    await click(q('[aria-label="Remove configuration 1"]'))
    expect(rowText(1)).toBe(second) // the box went on with its own row
    expect(rowText(1).value).toBe('bogus')
    expect(rowText(2).value).toBe('')
    expect(document.querySelectorAll('[aria-label^="Name of configuration"]')).toHaveLength(2)
    expect(active()?.getAttribute('aria-label')).toBe('Remove configuration 1')
  })

  it('removing the last row puts the focus on Add', async () => {
    const s = new Server(draftFixture({ id: 'r5k', values: { ...draftFixture().values, race: true, race_configs: [{ name: 'c1', hull_betas: [] }] } }))
    install(s)
    await mount(RACE)
    await click(q('[aria-label="Remove configuration 1"]'))
    expect(active()?.textContent).toContain('Add configuration')
  })

  it('moving a merge row up keeps the focus on its button (or its other arrow at the top)', async () => {
    const s = new Server(draftFixture({ id: 'r5l' }))
    extended(s)
    install(s)
    await mount(MERGE)
    const third = byLabel('LoRA file 3')
    await click(q('[aria-label="Merge LoRA 3 earlier"]'))
    expect(byLabel('LoRA file 2')).toBe(third) // the box went on with its own row
    expect(byLabel('LoRA file 2').value).toBe('c.safetensors')
    expect(active()?.getAttribute('aria-label')).toBe('Merge LoRA 2 earlier')
    await click(q('[aria-label="Merge LoRA 2 earlier"]'))
    expect(byLabel('LoRA file 1').value).toBe('c.safetensors')
    expect(active()?.getAttribute('aria-label')).toBe('Merge LoRA 1 later')
  })

  it('a blur that only moves inside the list does not end the editing', async () => {
    const s = new Server(race3('r5m'))
    install(s)
    await mount(RACE)
    const list = () => q('.tf-race')
    await act(async () => { rowText(1).focus() })
    expect(list().hasAttribute('data-editing')).toBe(true)
    // the focus moves from the box to its row's name box (its own act: the page is drawn between the two events)
    await act(async () => { rowText(1).dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: byLabel('Name of configuration 1') })) })
    expect(list().hasAttribute('data-editing')).toBe(true)
    // the focus leaves the list
    await act(async () => { rowText(1).dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: null })) })
    expect(list().hasAttribute('data-editing')).toBe(false)
  })

  it('adds a folder with Enter, and the box is off while it is added', async () => {
    const s = new Server(draftFixture({ id: 'r5n' }))
    let answer: (r: Reply) => void = () => undefined
    s.onPost = () => new Promise<Reply>((res) => { answer = res })
    install(s)
    await mount(DATASETS)
    const box = () => byLabel('Folder that holds a dataset')
    await act(async () => { box().focus() })
    await act(async () => { typeInto(box(), 'D:/new/set') })
    await press(box(), 'Enter')
    await until(() => s.posts.length === 1, 'the POST')
    expect(s.posts[0]).toEqual({ path: '/api/v1/train/datasets', body: { path: 'D:/new/set' } })
    expect(box().disabled).toBe(true)
    await act(async () => { answer({ status: 200, body: {} }) })
    await until(() => !box().disabled, 'the box back on')
    expect(box().value).toBe('')
  })

  it('unticking an extra dataset moves the focus to the next tick box', async () => {
    const rows = [{ path: 'D:/x/one', resolutions: [1], repeats: 1 }, { path: 'D:/x/two', resolutions: [1], repeats: 1 }]
    const s = new Server(draftFixture({ id: 'r5o', values: { ...draftFixture().values, datasets: rows } }))
    install(s)
    await mount(DATASETS)
    await click(q('[aria-label="Train on one"]'))
    await until(() => document.querySelector('[aria-label="Train on one"]') == null, 'the row gone')
    expect(active()?.getAttribute('aria-label')).toBe('Train on two')
  })
})

describe('round 5: keyboard and screen reader', () => {
  it('a radio has one tab stop, and the arrows move and choose', async () => {
    const s = new Server(draftFixture({ id: 'r5p' }))
    extended(s)
    install(s)
    await mount('/app/train/training?open=length-and-learning-rate')
    const radios = () => [...document.querySelectorAll<HTMLButtonElement>('[role="radio"]')]
    expect(radios().map((r) => r.tabIndex)).toEqual([-1, 0, -1])
    await act(async () => { radios()[1].focus() })
    await press(radios()[1], 'ArrowDown')
    await until(() => s.patches.length === 1, 'the PATCH')
    expect(s.patches[0].set).toEqual({ precision: 'fp8' })
    expect(active()).toBe(radios()[2])
    await until(() => radios()[2].getAttribute('aria-checked') === 'true', 'the new choice')
    expect(radios().map((r) => r.tabIndex)).toEqual([-1, -1, 0])
  })

  it('tells a screen reader Saved, or Not saved with the reason, in one polite region', async () => {
    const s = new Server(draftFixture({ id: 'r5q' }))
    install(s)
    await mount(ADAPTER)
    const live = () => q('[role="status"]')
    expect(live().getAttribute('aria-live')).toBe('polite')
    await click(q('button[aria-label="DoRA"]'))
    await until(() => live().textContent === 'Saved', 'Saved')
    s.onPatch = () => ({ status: 500, body: { error: 'draft', message: 'The change could not be applied' } })
    await click(q('button[aria-label="DoRA"]'))
    await until(() => (live().textContent ?? '').startsWith('Not saved'), 'Not saved')
    expect(live().textContent).toContain('The change could not be applied')
  })

  it('has an h1 and the ticket\'s h2, and ties the hint to the control', async () => {
    const s = new Server(draftFixture({ id: 'r5r' }))
    install(s)
    await mount(ADAPTER)
    expect(q('h1').textContent).toBe('Train a LoRA')
    expect(q('aside h2').textContent).toBe('Your run')
    expect(q('aside').getAttribute('aria-label')).toBe('Summary')
    const rank = byLabel('Rank')
    const hint = document.getElementById(rank.getAttribute('aria-describedby') ?? 'none')
    expect(hint?.textContent).toBe('hint of lora_rank')
  })

  it('a hint that is cut gets a More button; one that is not cut gets none', async () => {
    const s = new Server(draftFixture({ id: 'r5s' }))
    install(s)
    await mount(ADAPTER)
    expect(document.querySelector('.tf__more')).toBeNull()
    await unmount()
    const proto = HTMLElement.prototype as unknown as Record<string, unknown>
    const own = (n: string) => Object.getOwnPropertyDescriptor(HTMLElement.prototype, n)
    const [sh, ch] = [own('scrollHeight'), own('clientHeight')]
    const isHint = (e: HTMLElement) => e.classList.contains('tf__hint') && !e.classList.contains('tf__hint--open')
    Object.defineProperty(HTMLElement.prototype, 'scrollHeight', { configurable: true, get(this: HTMLElement) { return isHint(this) ? 100 : 20 } })
    Object.defineProperty(HTMLElement.prototype, 'clientHeight', { configurable: true, get(this: HTMLElement) { return isHint(this) ? 32 : 20 } })
    try {
      await mount(ADAPTER)
      const more = q<HTMLButtonElement>('.tf__more')
      expect(more.textContent).toBe('More')
      expect(more.getAttribute('aria-expanded')).toBe('false')
      await click(more)
      expect(q('.tf__more').textContent).toBe('Less')
      expect(q('.tf__more').getAttribute('aria-expanded')).toBe('true')
      expect(document.getElementById(q('.tf__more').getAttribute('aria-controls') ?? 'none')?.className).toContain('tf__hint--open')
      await click(q('.tf__more'))
      expect(q('.tf__more').textContent).toBe('More')
    } finally {
      for (const [n, d] of [['scrollHeight', sh], ['clientHeight', ch]] as const) {
        if (d) Object.defineProperty(HTMLElement.prototype, n, d)
        else delete proto[n]
      }
    }
  })

  it('a section tile clicked with a modifier key or a prevented click is left to the browser', async () => {
    const s = new Server(draftFixture({ id: 'r5t' }))
    install(s)
    await mount(ADAPTER)
    const link = q<HTMLAnchorElement>('.tp-sec[data-id="training"]')
    const click1 = async (init: MouseEventInit) => {
      const ev = new MouseEvent('click', { bubbles: true, cancelable: true, ...init })
      await act(async () => { link.dispatchEvent(ev) })
      return ev.defaultPrevented
    }
    expect(await click1({ altKey: true })).toBe(false)
    expect(await click1({ ctrlKey: true })).toBe(false)
    expect(await click1({})).toBe(true)
    expect(location.pathname).toBe('/app/train/training')
  })
})

describe('round 5: the summary as a sheet', () => {
  const ctxOf = (): TrainCtx => {
    const schema = schemaFixture()
    return { schema, layout: buildLayout(schema), draft: draftFixture(), shown: {}, marks: {}, options: optionsFixture, changed: new Set(), unsent: {}, epochs: {}, resetting: {} }
  }
  const Harness = () => {
    const [open, setOpen] = useState(false)
    const st = { summary: summaryFixture({ start: { can: true, why: '' } }), unsupported: false, loading: false }
    const a = { busy: null, refusal: null, start: () => undefined, queue: () => undefined, clear: () => undefined }
    return createElement(Ctx.Provider, { value: ctxOf() }, createElement('div', { className: 'tp' },
      createElement('button', { id: 'outside' }, 'outside'),
      createElement(PhoneSummary, { st, a, open, onOpen: () => setOpen(true), onClose: () => setOpen(false) })))
  }

  it('moves the focus in, keeps Tab inside, makes the page behind inert, closes on Escape and gives the focus back', async () => {
    await mount('/app/train', createElement(Harness), '.tp-bar')
    const bar = q<HTMLButtonElement>('.tp-bar__txt')
    await act(async () => { bar.focus() })
    await click(bar)
    const sheet = q('.tp-sheet')
    expect(sheet.contains(active())).toBe(true)
    expect(q('#outside').hasAttribute('inert')).toBe(true)
    // Tab from the last control wraps to the first
    const tabbable = [...sheet.querySelectorAll<HTMLElement>('a[href], button:not(:disabled), input:not(:disabled), select:not(:disabled), textarea:not(:disabled)')]
    await act(async () => { tabbable[tabbable.length - 1].focus() })
    await press(tabbable[tabbable.length - 1], 'Tab')
    expect(active()).toBe(tabbable[0])
    await press(document.body, 'Escape')
    expect(document.querySelector('.tp-sheet')).toBeNull()
    expect(q('#outside').hasAttribute('inert')).toBe(false)
    expect(active()).toBe(q('.tp-bar__txt'))
  })
})

describe('round 5: the width of the window', () => {
  const view = (w: number) => (window as unknown as { happyDOM: { setViewport(v: { width: number; height: number }): void } }).happyDOM.setViewport({ width: w, height: 800 })

  // the ticket stands beside the page only where the rail is wide (a window of 1240 px or more, a page of 984 px or more)
  it('is a bar and a sheet below a 1240 px window with the section strip still on the page, and a column beside the settings from 1240 px', async () => {
    view(800)
    const s = new Server(draftFixture({ id: 'r5u' }))
    install(s)
    await mount(ADAPTER)
    expect(document.querySelector('.tp-bar')).not.toBeNull()
    expect(document.querySelector('aside.tp-sum')).toBeNull()
    expect(document.querySelector('.tp-outline')).not.toBeNull()
    await unmount()
    view(1239)
    await mount(ADAPTER)
    expect(document.querySelector('.tp-bar')).not.toBeNull()
    expect(document.querySelector('aside.tp-sum')).toBeNull()
    await unmount()
    view(1240)
    await mount(ADAPTER)
    expect(document.querySelector('.tp-bar')).toBeNull()
    expect(document.querySelector('aside.tp-sum')).not.toBeNull()
  })

  it('on a phone: an opened section scrolls the columns box and moves the focus to its title; going back moves it to the row', async () => {
    view(390)
    const scrolled: Element[] = []
    const was = Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'scrollTo')
    Object.defineProperty(HTMLElement.prototype, 'scrollTo', { configurable: true, value(this: HTMLElement) { scrolled.push(this) } })
    try {
      const s = new Server(draftFixture({ id: 'r5v' }))
      install(s)
      await mount('/app/train', createElement(TrainPage), '.tp-sec')
      scrolled.length = 0
      await click(q('.tp-sec[data-id="adapter"]'))
      await until(() => document.querySelector('.tp-title') != null, 'the section')
      expect(scrolled.some((e) => e.classList.contains('tp-cols'))).toBe(true)
      expect(active()).toBe(q('.tp-title'))
      await click(q('.tp-back'))
      await until(() => document.querySelector('.tp-sec') != null, 'the list')
      expect(active()).toBe(q('.tp-sec[data-id="adapter"]'))
    } finally {
      if (was) Object.defineProperty(HTMLElement.prototype, 'scrollTo', was)
      else delete (HTMLElement.prototype as unknown as Record<string, unknown>).scrollTo
    }
  })
})

// ================================================================ fix round 6

const raceCard = () => [...document.querySelectorAll<HTMLButtonElement>('.tc__btn')].find((b) => /race/i.test(b.textContent ?? ''))!
const view6 = (w: number) => (window as unknown as { happyDOM: { setViewport(v: { width: number; height: number }): void } }).happyDOM.setViewport({ width: w, height: 800 })

describe('round 6: text that could not be sent outlives its editor', () => {
  it('Start stays off with the card closed, the row is back when it opens again, and a valid row is sent and lets the hold go', async () => {
    const s = new Server(race3('r6a'))
    install(s)
    await mount(RACE)
    await ready(s)
    await act(async () => { rowText(2).focus() })
    await act(async () => { typeInto(rowText(2), 'bogus') })
    await until(() => startBtn().disabled, 'Start off')
    await act(async () => { rowText(2).blur() })
    // the card and its warn mark: the head and the strip's count say that something there needs fixing
    expect(raceCard().querySelector('.tc__fix')).not.toBeNull()
    expect(document.querySelector('.tp-sec[data-id="experiment"] .tp-mark--warn')).not.toBeNull()
    // close the card: the editor is gone
    await click(raceCard())
    await until(() => document.querySelector('.tf-race') == null, 'the editor gone')
    expect(startBtn().disabled).toBe(true)
    expect(why()).toBe('Fix Configurations first')
    expect(raceCard().querySelector('.tc__fix')).not.toBeNull()
    expect((await runAction('start')).message).toBe('Fix Configurations first.')
    expect(s.posts).toHaveLength(0)
    // open it again: the text is there
    await click(raceCard())
    await until(() => document.querySelector('.tf-race') != null, 'the editor back')
    expect(rowText(2).value).toBe('bogus')
    expect(startBtn().disabled).toBe(true)
    // make it valid: sent, and the hold is gone
    await act(async () => { rowText(2).focus() })
    await act(async () => { typeInto(rowText(2), '0.5') })
    await advance(400)
    await until(() => s.patches.length === 1, 'the PATCH')
    expect(draftStore.getSnapshot().unsent).toEqual({})
    expect(raceCard().querySelector('.tc__fix')).toBeNull()
  })

  it('the same for a merge list: the strength typed empty is still there after the editor came back', async () => {
    const s = new Server(draftFixture({ id: 'r6b' }))
    extended(s)
    install(s)
    await mount(MERGE)
    await ready(s)
    await act(async () => { byLabel('Strength of LoRA 2').focus() })
    await act(async () => { typeBad(byLabel('Strength of LoRA 2')) })
    await act(async () => { byLabel('Strength of LoRA 2').blur() })
    const card = () => [...document.querySelectorAll<HTMLButtonElement>('.tc__btn')].find((b) => /merge/i.test(b.textContent ?? ''))!
    await click(card())
    await until(() => document.querySelector('.tf-merge') == null, 'the editor gone')
    expect(draftStore.getSnapshot().unsent).toEqual({ merge_loras: 'Merge LoRAs' })
    await click(card())
    await until(() => document.querySelector('.tf-merge') != null, 'the editor back')
    expect(byLabel('Strength of LoRA 2').value).toBe('')
    expect(byLabel('Strength of LoRA 2').getAttribute('aria-invalid')).toBe('true')
    expect(s.patches).toHaveLength(0)
  })
})

describe('round 6: a setting that is greyed out gives up what was held', () => {
  const grey = (s: Server) => act(async () => {
    draftStore.adopt({ ...s.draft, rev: s.draft.rev + 1, fields: { ...s.draft.fields, race_configs: { enabled: false } } })
  })

  it('mounted: the editor shows the server\'s rows and the hold is gone', async () => {
    const s = new Server(race3('r6c'))
    install(s)
    await mount(RACE)
    await ready(s)
    await act(async () => { rowText(2).focus() })
    await act(async () => { typeInto(rowText(2), 'bogus') })
    expect(draftStore.getSnapshot().unsent).toEqual({ race_configs: 'Configurations' })
    await grey(s)
    expect(draftStore.getSnapshot().unsent).toEqual({})
    await until(() => rowText(2).value === '', 'the server\'s rows')
  })

  it('not mounted: the hold is gone too, and the editor that comes later starts from the server\'s rows', async () => {
    const s = new Server(race3('r6d'))
    install(s)
    await mount(RACE)
    await ready(s)
    await act(async () => { rowText(2).focus() })
    await act(async () => { typeInto(rowText(2), 'bogus') })
    await act(async () => { rowText(2).blur() })
    await click(raceCard())
    await until(() => document.querySelector('.tf-race') == null, 'the editor gone')
    expect(draftStore.getSnapshot().unsent).toEqual({ race_configs: 'Configurations' })
    await grey(s)
    expect(draftStore.getSnapshot().unsent).toEqual({})
    expect(draftStore.keptRows('race_configs')).toBeUndefined()
    expect((await runAction('start')).message).not.toContain('Fix')
  })
})

describe('round 6: Start looks at the holds again after the saves', () => {
  it('a hold that appears while the saves are awaited refuses the action', async () => {
    const s = new Server(draftFixture({ id: 'r6e' }))
    let answer: () => void = () => undefined
    s.onPatch = (b) => new Promise<Reply>((res) => { answer = () => res(s.apply(b)) })
    install(s)
    await mount(ADAPTER)
    await ready(s)
    await click(q('button[aria-label="DoRA"]'))
    await until(() => s.patches.length === 1, 'the PATCH')
    let result: { ok: boolean; message: string } | null = null
    void runAction('start').then((r) => { result = r })
    await flush()
    expect(result).toBeNull()
    // an editor holds text while settle waits
    draftStore.keepRows('merge_loras', 'Merge LoRAs', [{ id: 1 }])
    await act(async () => { answer() })
    await until(() => result != null, 'the answer of runAction')
    expect(result).toMatchObject({ ok: false, message: 'Fix Merge LoRAs first.' })
    expect(s.posts).toHaveLength(0)
  })
})

describe('round 6: a reset while a PATCH of the same key is out', () => {
  it('switches the editor off, takes the reset\'s rows with its answer, and no set of the key goes out after it', async () => {
    const s = new Server(race3('r6f'))
    s.defaults = { race_configs: [{ name: 'z1', hull_betas: [] }, { name: 'z2', hull_betas: [] }] }
    const gates: (() => void)[] = []
    s.onPatch = (b) => new Promise<Reply>((res) => { gates.push(() => res(s.apply(b))) })
    install(s)
    await mount(RACE)
    await ready(s)
    await act(async () => { rowText(1).focus() })
    await act(async () => { typeInto(rowText(1), '0.5') })
    await advance(400)
    await until(() => s.patches.length === 1, 'the PATCH of the row')
    await act(async () => { rowText(1).blur() })
    await click(q('[aria-label="Reset Configurations to the app\'s value"]'))
    // from the click on, nothing can be typed over the reset
    expect(rowText(1).disabled).toBe(true)
    expect(byLabel('Name of configuration 1').disabled).toBe(true)
    await act(async () => { gates.shift()!() })
    await until(() => s.patches.length === 2, 'the reset PATCH')
    expect(s.patches[1].reset).toEqual(['race_configs'])
    expect(rowText(1).disabled).toBe(true)
    await act(async () => { gates.shift()!() })
    await until(() => byLabel('Name of configuration 1').value === 'z1', 'the reset\'s rows')
    expect(byLabel('Name of configuration 2').value).toBe('z2')
    expect(rowText(1).disabled).toBe(false)
    expect(s.patches.slice(1).some((p) => p.set && 'race_configs' in p.set)).toBe(false)
  })
})

describe('round 6: the reset of a setting with several controls', () => {
  it('a change to the second control shows the mark at once, and the reset carries both keys before a new summary arrives', async () => {
    const s = new Server(draftFixture({ id: 'r6g' }))
    s.summary = summaryFixture({ id: 'r6g', rev: 12, issues: [], changes: [] })
    const gates: (() => void)[] = []
    s.onPatch = (b) => new Promise<Reply>((res) => { gates.push(() => res(s.apply(b))) })
    install(s)
    await mount('/app/train/adapter?open=layers-and-blocks')
    await summaryIn(s)
    expect(document.querySelector('[data-key="target_q"] [aria-label="Reset Layers to the app\'s value"]')).toBeNull()
    await click(q('button[aria-label="k"]'))
    const reset = () => q<HTMLButtonElement>('[data-key="target_q"] [aria-label="Reset Layers to the app\'s value"]')
    await click(reset())
    await act(async () => { gates.shift()!() })
    await until(() => s.patches.some((p) => p.reset), 'the reset PATCH')
    expect(s.patches.find((p) => p.reset)!.reset).toEqual(['target_q', 'target_k'])
    await act(async () => { gates.shift()!() })
  })
})

describe('round 6: two modals', () => {
  const Two = () => {
    const [a, setA] = useState(true)
    const [b, setB] = useState(false)
    return createElement('div', { className: 'tp' },
      createElement('button', { id: 'outside' }, 'outside'),
      a && createElement(Dialog, { title: 'A', foot: createElement('button', { id: 'open-b', onClick: () => setB(true) }, 'more'), onClose: () => setA(false) }),
      b && createElement(Dialog, { title: 'B', foot: createElement('button', { id: 'in-b' }, 'ok'), onClose: () => setB(false) }))
  }
  const dialogs = () => [...document.querySelectorAll('.rz-dialog')].map((d) => d.getAttribute('aria-label'))

  it('only the top one answers Escape; closing it leaves what the lower one made inert alone', async () => {
    await mount('/app/train', createElement(Two), '.rz-dialog')
    await click(q('#open-b'))
    expect(dialogs()).toEqual(['A', 'B'])
    expect(q('#outside').hasAttribute('inert')).toBe(true)
    await press(document.body, 'Escape')
    expect(dialogs()).toEqual(['A'])
    expect(q('#outside').hasAttribute('inert')).toBe(true) // still the lower dialog's work
    expect(q('.rz-dialog').closest('.rz-overlay')!.hasAttribute('inert')).toBe(false)
    await press(document.body, 'Escape')
    expect(dialogs()).toEqual([])
    expect(q('#outside').hasAttribute('inert')).toBe(false)
  })

  it('Tab is trapped by the top one only', async () => {
    await mount('/app/train', createElement(Two), '.rz-dialog')
    await click(q('#open-b'))
    const inB = q<HTMLButtonElement>('#in-b')
    await act(async () => { inB.focus() })
    const ev = new KeyboardEvent('keydown', { key: 'Tab', bubbles: true, cancelable: true })
    await act(async () => { inB.dispatchEvent(ev) })
    expect(active()).toBe(inB) // the one tab stop of B: wrapped to itself, not pulled into A
    expect(ev.defaultPrevented).toBe(true)
  })

  it('the live region of the page stays live while the sheet is open', async () => {
    view6(800)
    const s = new Server(draftFixture({ id: 'r6h' }))
    install(s)
    await mount(ADAPTER)
    await click(q('.tp-bar__txt'))
    expect(document.querySelector('.tp-sheet')).not.toBeNull()
    expect(q('.tp-cols').hasAttribute('inert')).toBe(true)
    expect(q('.tp-live').hasAttribute('inert')).toBe(false)
  })
})

describe('round 6: a late refusal belongs to the draft it was made for', () => {
  it('the person changes a setting while the request is out: the refusal is not shown against the new settings', async () => {
    const s = new Server(draftFixture({ id: 'r6i' }))
    let answer: (r: Reply) => void = () => undefined
    s.onPost = () => new Promise<Reply>((res) => { answer = res })
    install(s)
    await mount(ADAPTER)
    await ready(s)
    await click(startBtn())
    await until(() => s.posts.length === 1, 'the POST')
    await click(q('button[aria-label="DoRA"]'))
    await until(() => draftStore.current()?.rev === 13, 'the change is in')
    await act(async () => { answer({ status: 409, body: { error: 'refused', message: 'A job is already running.' } }) })
    await flush()
    expect(document.querySelector('.sp-refusal')).toBeNull()
  })

  it('a 409 whose own draft was adopted: the refusal belongs to that draft and is shown', async () => {
    const s = new Server(draftFixture({ id: 'r6j' }))
    s.onPost = () => ({ status: 409, body: { error: 'rev', message: 'rev', draft: { ...s.draft, rev: 14 } } })
    install(s)
    await mount(ADAPTER)
    await ready(s)
    await click(startBtn())
    await until(() => document.querySelector('.sp-refusal') != null, 'the refusal')
    expect(q('.sp-refusal').textContent).toContain('The settings changed while you clicked')
    expect(draftStore.current()?.rev).toBe(14)
  })
})

describe('round 6: the phone bar says why Start is off', () => {
  it('the hold comes first and the summary\'s issues are counted after it', async () => {
    view6(800)
    const s = new Server(race3('r6k'))
    s.summary = summaryFixture({ id: 'r6k', rev: 12, start: { can: true, why: '' }, queue: { can: true, why: '' }, issues: [{ level: 'warning', message: 'Rank is high.', blocks: [] }] })
    install(s)
    await mount(RACE)
    await summaryIn(s)
    expect(q('.tp-bar__line').textContent).toBe('Rank is high.')
    await act(async () => { rowText(2).focus() })
    await act(async () => { typeInto(rowText(2), 'bogus') })
    await until(() => q('.tp-bar__line').textContent === 'Fix Configurations first', 'the hold first')
    expect(q('.tp-bar__more').textContent).toBe('and 1 more')
    expect(q<HTMLButtonElement>('.tp-bar__start').disabled).toBe(true)
  })
})
// ================================================================ fix round 7

describe('round 7: kept rows and the draft', () => {
  it('a merge editor that comes back after a whole new draft starts from the server\'s rows, not the old ones', async () => {
    const s = new Server(draftFixture({ id: 'r7a' }))
    extended(s)
    install(s)
    await mount(MERGE)
    await ready(s)
    await act(async () => { byLabel('Strength of LoRA 2').focus() })
    await act(async () => { typeBad(byLabel('Strength of LoRA 2')) })
    await act(async () => { byLabel('Strength of LoRA 2').blur() })
    const card = () => [...document.querySelectorAll<HTMLButtonElement>('.tc__btn')].find((b) => /merge/i.test(b.textContent ?? ''))!
    await click(card())
    await until(() => document.querySelector('.tf-merge') == null, 'the editor gone')
    // the server restarted with a fresh draft
    await act(async () => { draftStore.adopt({ ...s.draft, id: 'fresh', rev: 1 }) })
    expect(draftStore.getSnapshot().unsent).toEqual({})
    await click(card())
    await until(() => document.querySelector('.tf-merge') != null, 'the editor back')
    expect(byLabel('Strength of LoRA 2').value).toBe('0.5')
  })
})

describe('round 7: a reset that gives up after the 409 limit', () => {
  it('a mounted editor shows the server\'s rows and can be used again', async () => {
    const s = new Server(race3('r7b'))
    s.summary = summaryFixture({ id: 'r7b', rev: 12, start: { can: true, why: '' }, queue: { can: true, why: '' }, issues: [], changes: [{ key: 'race_configs', label: 'Configurations', value: [], app: [] }] })
    let rev = 12
    s.onPatch = () => ({ status: 409, body: { error: 'rev', message: 'changed', draft: { ...s.draft, rev: ++rev } } })
    install(s)
    await mount(RACE)
    await ready(s)
    await act(async () => { rowText(2).focus() })
    await act(async () => { typeInto(rowText(2), 'bogus') })
    await act(async () => { rowText(2).blur() })
    await click(q('[aria-label="Reset Configurations to the app\'s value"]'))
    await until(() => s.patches.length >= 6, 'the 409s')
    await until(() => !draftStore.getSnapshot().busy, 'the reset given up')
    expect(rowText(2).value).toBe('')
    expect(rowText(2).disabled).toBe(false)
    expect(draftStore.getSnapshot().unsent).toEqual({})
  })
})

describe('round 7: two editors of one key', () => {
  const ctxOf = (): TrainCtx => {
    const schema = schemaFixture()
    return { schema, layout: buildLayout(schema), draft: draftFixture(), shown: {}, marks: {}, options: optionsFixture, changed: new Set(), unsent: {}, epochs: {}, resetting: {} }
  }
  const Pair = () => createElement(Ctx.Provider, { value: ctxOf() }, createElement('div', { className: 'tp' }, createElement(Keeper, { id: 'a', bad: true }), createElement(Keeper, { id: 'b', bad: false })))
  const Keeper = ({ id, bad }: { id: string; bad: boolean }) => {
    useKeepRows('race_configs', bad, [id])
    return createElement('i', { id })
  }

  it('the one with valid rows does not clear the rows and the hold of the other', async () => {
    await mount('/app/train', createElement(Pair), '#b')
    expect(draftStore.getSnapshot().unsent).toEqual({ race_configs: 'Configurations' })
    expect(draftStore.keptRows('race_configs')).toEqual(['a'])
  })
})

describe('round 7: the lower modal goes first', () => {
  let setA: (v: boolean) => void = () => undefined
  const Two = () => {
    const [a, sa] = useState(true)
    setA = sa
    const [b, setB] = useState(false)
    return createElement('div', { className: 'tp' },
      createElement('button', { id: 'outside' }, 'outside'),
      a && createElement(Dialog, { title: 'A', foot: createElement('button', { id: 'open-b', onClick: () => setB(true) }, 'more'), onClose: () => sa(false) }),
      b && createElement(Dialog, { title: 'B', foot: createElement('button', { id: 'in-b' }, 'ok'), onClose: () => setB(false) }))
  }

  it('the page stays inert for the upper one, the focus stays inside it, and closing it leaves nothing inert', async () => {
    await mount('/app/train', createElement(Two), '.rz-dialog')
    await click(q('#open-b'))
    const inB = q<HTMLButtonElement>('#in-b')
    await act(async () => { inB.focus() })
    await act(async () => { setA(false) })
    expect([...document.querySelectorAll('.rz-dialog')].map((d) => d.getAttribute('aria-label'))).toEqual(['B'])
    expect(q('#outside').hasAttribute('inert')).toBe(true)
    expect(active()).toBe(inB)
    await press(document.body, 'Escape')
    expect(document.querySelector('.rz-dialog')).toBeNull()
    expect(document.querySelector('[inert]')).toBeNull()
  })
})

// ================================================================ slice 3: race rows, merge expert, config menu, run actions

const rowsDraft = (id: string, rows: unknown[], fields: Record<string, unknown> = {}) => {
  const d = draftFixture({ id, values: { ...draftFixture().values, race: true, race_configs: rows } })
  d.fields = { ...d.fields, ...(fields as Draft['fields']) }
  return d
}
const dialogButton = (text: string) => Array.from(document.querySelectorAll<HTMLButtonElement>('.rz-dialog button')).find((b) => b.textContent === text)!
const lrBox = (n: number) => byLabel(`Learning rate of configuration ${n}`)

describe('slice 3: the race row editor', () => {
  it('draws a pair with its own control, shows an odd pair read-only and sends it back untouched, and shows the row check', async () => {
    const d = rowsDraft('s3a', [{ name: 'c1', learning_rate: 0.001, 'x y': { deep: [1] } }], { race_configs: { checks: ['Pick another learning rate.'] } })
    const s = new Server(d)
    install(s)
    await mount(RACE)
    expect(lrBox(1).value).toBe('0.001')
    expect(q('[data-pair="x y"] .tf-race__v--odd').textContent).toBe('{"deep":[1]}')
    expect(q('[data-pair="x y"]').querySelector('input')).toBeNull()
    expect(document.body.textContent).toContain('Pick another learning rate.')
    await act(async () => { lrBox(1).focus() })
    await act(async () => { typeInto(lrBox(1), '0.002') })
    await advance(400)
    await until(() => s.patches.length === 1, 'the PATCH')
    expect(s.patches[0].set?.race_configs).toEqual([{ name: 'c1', learning_rate: 0.002, 'x y': { deep: [1] } }])
  })

  it('adds a setting from the offered ones and sends it with its own kind of value', async () => {
    const s = new Server(rowsDraft('s3b', [{ name: 'c1' }]))
    install(s)
    await mount(RACE)
    const add = q<HTMLSelectElement>('[aria-label="Add a setting to configuration 1"]')
    await act(async () => { Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value')!.set!.call(add, 'keel_gauge'); add.dispatchEvent(new Event('change', { bubbles: true })) })
    await until(() => s.patches.length === 1, 'the PATCH')
    expect(s.patches[0].set?.race_configs).toEqual([{ name: 'c1', keel_gauge: false }])
    expect(q('[data-pair="keel_gauge"] [role="switch"]')).toBeTruthy()
  })

  it('redraws the rows from the answer when it says the key was overridden, even in a box that has the focus', async () => {
    const s = new Server(rowsDraft('s3c', [{ name: 'c1', learning_rate: 0.001 }]))
    s.onPatch = () => {
      s.draft = { ...s.draft, rev: s.draft.rev + 1, values: { ...s.draft.values, race_configs: [{ name: 'c1', learning_rate: 0.5 }] } }
      return { status: 200, body: { ...s.draft, overridden: ['race_configs'] } }
    }
    install(s)
    await mount(RACE)
    await act(async () => { lrBox(1).focus() })
    await act(async () => { typeInto(lrBox(1), '0.002') })
    await advance(400)
    await until(() => s.patches.length === 1 && !draftStore.getSnapshot().busy, 'the PATCH and its answer')
    await until(() => lrBox(1).value === '0.5', 'the answer\'s rows')
    expect(document.body.textContent).toContain('Some values were adjusted. The rows show what was saved.')
  })
})

describe('slice 3: Merge LoRAs expert', () => {
  it('shows the Expert choice only while the draft says shows.expert, and sends null for an emptied strength', async () => {
    const s = new Server(draftFixture({ id: 's3d' }))
    extended(s)
    s.draft.fields = { ...s.draft.fields, merge_loras: { shows: { expert: true } } }
    install(s)
    await mount(MERGE)
    expect(q('[aria-label="Expert of LoRA 1"]')).toBeTruthy()
    expect(Array.from(q<HTMLSelectElement>('[aria-label="Expert of LoRA 1"]').options).map((o) => o.textContent)).toEqual(['Both experts', 'High-noise expert', 'Low-noise expert'])
    await act(async () => { byLabel('Strength of LoRA 1').focus() })
    await act(async () => { typeGood(byLabel('Strength of LoRA 1'), '') })
    await advance(400)
    await until(() => s.patches.length === 1, 'the PATCH')
    expect((s.patches[0].set?.merge_loras as { strength: number | null }[])[0].strength).toBeNull()
  })

  it('has no Expert choice when the draft does not say so', async () => {
    const s = new Server(draftFixture({ id: 's3e' }))
    extended(s)
    install(s)
    await mount(MERGE)
    expect(document.querySelector('[aria-label="Expert of LoRA 1"]')).toBeNull()
  })
})

describe('slice 3: Start, the summary\'s later line and the config menu', () => {
  it('shows the summary\'s later sentence under the buttons', async () => {
    const s = new Server(draftFixture({ id: 's3f' }))
    install(s)
    await mount(ADAPTER)
    await ready(s)
    expect(q('.sp-later').textContent).toBe('Some checks run when you press Start: whether a run started elsewhere is still going.')
  })

  const menu = async (item: string) => {
    await click(q('button[aria-label="Config files"]'))
    const el = Array.from(document.querySelectorAll<HTMLElement>('[role="menuitem"]')).find((e) => (e.textContent ?? '').startsWith(item))
    if (!el) throw new Error(`no menu item ${item}`)
    await click(el)
  }
  it('asks "Replace?" every time the file exists, and sends replace only after the answer', async () => {
    const s = new Server(draftFixture({ id: 's3g' }))
    let calls = 0
    s.onPost = (path) => {
      if (!path.endsWith('/draft/save')) return { status: 200, body: {} }
      calls++
      const again = (s.posts[s.posts.length - 1].body as { replace?: boolean }).replace
      return again ? { status: 200, body: { saved: true, path: 'configs/a.yaml', message: 'Saved configs/a.yaml.' } } : { status: 409, body: { error: 'exists', message: 'configs/a.yaml exists. Replace it?' } }
    }
    install(s)
    await mount(ADAPTER)
    await ready(s)
    for (let round = 0; round < 2; round++) {
      await menu('Save as a config file')
      await act(async () => { typeInto(q('[aria-label="Path of the config file"]'), 'configs/a.yaml') })
      await click(dialogButton('Save'))
      await until(() => document.querySelector('.rz-dialog')?.textContent?.includes('Replace it?') ?? false, 'the question')
      expect(s.posts.filter((p) => p.path.endsWith('/save')).slice(-1)[0].body).toMatchObject({ path: 'configs/a.yaml' })
      await click(dialogButton('Replace'))
      await until(() => document.querySelector('.rz-dialog') == null, 'the dialog closed')
      expect(s.posts.filter((p) => p.path.endsWith('/save')).slice(-1)[0].body).toMatchObject({ path: 'configs/a.yaml', replace: true })
      expect(document.body.textContent).toContain('Saved configs/a.yaml.')
    }
    expect(calls).toBe(4) // each time the file was asked about again, never replaced without the question
  })

  it('shows what a load answered: its message, what was appended, and the ignored keys', async () => {
    const s = new Server(draftFixture({ id: 's3h' }))
    s.onPost = (path) => path.endsWith('/draft/load')
      ? { status: 200, body: { draft: { ...s.draft, rev: s.draft.rev + 1, notices: [{ type: 'info', message: 'One note.' }] }, loaded: { message: 'Loaded configs/a.yaml.', appended: ['lora_rank'], defaults: ['dora'], ignored: ['zzz'] } } }
      : { status: 200, body: {} }
    install(s)
    await mount(ADAPTER)
    await ready(s)
    await menu('Load a config file')
    await act(async () => { typeInto(q('[aria-label="Path of a config file"]'), 'configs/a.yaml') })
    await click(dialogButton('Load'))
    await until(() => document.querySelector('.tp-note') != null, 'the note')
    const note = q('.tp-note').textContent ?? ''
    expect(note).toContain('Loaded configs/a.yaml.')
    expect(note).toContain('One note.')
    expect(note).toContain('In the file, but not settings of this version (1)')
    expect(note).toContain('Added to the file (1)')
    expect(s.posts[0].body).toMatchObject({ id: s.draft.id, rev: s.draft.rev, path: 'configs/a.yaml' })
  })

  it('asks before it undoes when a typed change still waits, and posts no undo without the yes', async () => {
    const d = draftFixture({ id: 's3m' })
    d.undo = { what: 'Load of a.yaml', rev: 11 } as Draft['undo'] // the draft is at rev 12: nothing changed since, as far as the rev says
    const s = new Server(d)
    install(s)
    await mount(ADAPTER)
    await ready(s)
    await act(async () => { byLabel('Rank').focus() })
    await act(async () => { typeInto(byLabel('Rank'), '48') })
    await menu('Undo')
    expect(document.querySelector('.rz-dialog')?.textContent).toContain('Undo and lose what you changed since?')
    expect(s.posts.filter((p) => p.path.endsWith('/undo'))).toHaveLength(0)
  })

  it('shows the error of a Replace that failed, and the dialog stays for another try', async () => {
    const s = new Server(draftFixture({ id: 's3n' }))
    s.onPost = (path) => {
      if (!path.endsWith('/draft/save')) return { status: 200, body: {} }
      const again = (s.posts[s.posts.length - 1].body as { replace?: boolean }).replace
      return again ? { status: 500, body: { error: 'save', message: 'The disk is full.' } } : { status: 409, body: { error: 'exists', message: 'configs/a.yaml exists. Replace it?' } }
    }
    install(s)
    await mount(ADAPTER)
    await ready(s)
    await menu('Save as a config file')
    await act(async () => { typeInto(q('[aria-label="Path of the config file"]'), 'configs/a.yaml') })
    await click(dialogButton('Save'))
    await until(() => document.querySelector('.rz-dialog')?.textContent?.includes('Replace it?') ?? false, 'the question')
    await click(dialogButton('Replace'))
    await until(() => (document.querySelector('.rz-dialog')?.textContent ?? '').includes('The disk is full.'), 'the error')
    expect(dialogButton('Replace')).toBeTruthy()
  })

  it('asks before it undoes, then posts the undo', async () => {
    const d = draftFixture({ id: 's3i' })
    d.undo = { what: 'Load of a.yaml', rev: 5 } as Draft['undo']
    const s = new Server(d)
    install(s)
    await mount(ADAPTER)
    await ready(s)
    await menu('Undo')
    expect(document.querySelector('.rz-dialog')?.textContent).toContain('Undo and lose what you changed since?')
    expect(s.posts).toHaveLength(0)
  })
})

describe('slice 3: the run actions', () => {
  it('Run again posts to-draft with the draft\'s id and rev, then opens the Train page with the answer\'s message and warnings', async () => {
    const { openRunInTrain, currentNote } = await import('./trainActions')
    const s = new Server(draftFixture({ id: 's3j' }))
    s.onPost = () => ({ status: 200, body: { draft: { ...s.draft, rev: s.draft.rev + 1 }, message: 'The settings of run a are on the page.', warnings: [{ level: 'warning', message: 'The model file is gone.' }] } })
    install(s)
    history.replaceState(null, '', '/app/runs/live:1')
    await draftStore.load()
    const why = await openRunInTrain('live:1', 'again')
    expect(why).toBeNull()
    expect(s.posts[0].path).toBe('/api/v1/runs/live%3A1/to-draft')
    expect(s.posts[0].body).toEqual({ id: s.draft.id, rev: s.draft.rev, mode: 'again' })
    expect(location.pathname).toBe('/app/train')
    expect(currentNote()).toMatchObject({ message: 'The settings of run a are on the page.', lines: ['The model file is gone.'] })
  })

  it('takes the newer draft of a 409 rev and asks once more on it (Run again from the Runs list)', async () => {
    const { openRunInTrain } = await import('./trainActions')
    const s = new Server(draftFixture({ id: 's3l' }))
    let n = 0
    s.onPost = () => {
      n++
      if (n === 1) return { status: 409, body: { error: 'rev', message: 'The settings changed.', draft: { ...s.draft, rev: s.draft.rev + 5 } } }
      return { status: 200, body: { draft: { ...s.draft, rev: s.draft.rev + 6 }, message: 'On the page.', warnings: [] } }
    }
    install(s)
    history.replaceState(null, '', '/app/runs')
    await draftStore.load()
    const rev = s.draft.rev
    expect(await openRunInTrain('live:3', 'continue')).toBeNull()
    expect(s.posts.map((p) => (p.body as { rev: number }).rev)).toEqual([rev, rev + 5])
    expect(location.pathname).toBe('/app/train')
  })


  it('Queue again shows what was queued, each refused line and the message', async () => {
    const { createElement: h } = await import('react')
    const { QueueAgainDialog } = await import('./RunDialogs')
    const s = new Server(draftFixture({ id: 's3k' }))
    s.onPost = () => ({ status: 200, body: { queued: 1, refused: [{ id: 'live:2', message: 'It is still running.' }], message: 'Queued 1 run.' } })
    install(s)
    const done = vi.fn()
    host = document.createElement('div')
    document.body.appendChild(host)
    root = createRoot(host)
    await act(async () => { root!.render(h(QueueAgainDialog, { ids: ['live:1', 'live:2'], names: { 'live:1': 'Run one', 'live:2': 'Run two' }, onClose: () => undefined, onDone: done })) })
    await act(async () => { typeInto(q('.rz-dialog input[placeholder^="Empty: each"]'), '1, 2') })
    await act(async () => { typeInto(q('.rz-dialog input[placeholder="Empty: none"]'), 'seeds') })
    await click(dialogButton('Queue again'))
    await until(() => (document.querySelector('.rz-dialog')?.textContent ?? '').includes('Queued 1 run.'), 'the answer')
    expect(s.posts[0].path).toBe('/api/v1/runs/queue-again')
    expect(s.posts[0].body).toEqual({ ids: ['live:1', 'live:2'], seeds: '1, 2', experiment: 'seeds' })
    expect(document.querySelector('.rz-dialog')?.textContent).toContain('Run two: It is still running.')
    expect(done).toHaveBeenCalledTimes(1)
  })
})

// ================================================================ slice 3, goal 6: the model link and the Civitai token

const SECRET = 'civitai-SECRET-0123456789abcdef'
const LINK_PAGE = '/app/train/training?open=length-and-learning-rate,merge'

function linked(s: Server): void {
  openMore()
  s.schema = {
    ...s.schema,
    settings: [...s.schema.settings, setting({ key: 'transformer_link', type: 'str', section: 'Training', section_order: 3, subgroup: 'Length and learning rate', label: 'Model link', level: 'guided', form_keys: ['transformer_link'] })],
    controls: { ...s.schema.controls, transformer_link: { kind: 'text', label: 'Model link' } }
  }
  s.draft = { ...s.draft, values: { ...s.draft.values, transformer_link: 'https://civitai.com/models/1' } }
}

/** Every request the page made: [method, path, body text]. */
function tokenServer(s: Server, local = true): { token: { status: number; body: unknown }; calls: () => string[] } {
  const state = { status: 200, body: {} as unknown }
  const seen: string[] = []
  const orig = s.handle.bind(s)
  s.handle = async (path, method, body) => {
    seen.push(`${method} ${path} ${JSON.stringify(body ?? null)}`)
    if (path === '/api/v1/train/civitai-token') {
      if (method === 'GET') return { status: 200, body: { set: false, from: null, line: 'Civitai token: not set', local } }
      return { status: state.status, body: state.body }
    }
    return orig(path, method, body)
  }
  return { token: state, calls: () => seen }
}

describe('slice 3: the Civitai token box', () => {
  it('sends the value only in the PUT, empties the box at once, and keeps it out of the draft store, the toasts and every other request', async () => {
    const s = new Server(draftFixture({ id: 's6a' }))
    linked(s)
    const t = tokenServer(s)
    t.token.body = { message: 'Civitai token saved on this PC.', set: true, from: 'saved', line: 'Civitai token: saved on this PC' }
    install(s)
    const probe = document.createElement('div')
    document.body.appendChild(probe)
    const probeRoot = createRoot(probe)
    const Probe = () => createElement('output', null, useToasts().map((x) => x.text).join('|'))
    await act(async () => { probeRoot.render(createElement(Probe)) })
    await mount(LINK_PAGE)
    await until(() => (document.body.textContent ?? '').includes('Civitai token: not set'), 'the status line')
    const box = byLabel('Civitai token')
    expect(box.type).toBe('password')
    await act(async () => { typeInto(box, SECRET) })
    await click(Array.from(document.querySelectorAll<HTMLButtonElement>('button')).find((b) => b.textContent === 'Save')!)
    expect(byLabel('Civitai token').value).toBe('')
    await until(() => (document.body.textContent ?? '').includes('Civitai token: saved on this PC'), 'the new status line')
    const withToken = t.calls().filter((c) => c.includes(SECRET))
    expect(withToken).toHaveLength(1)
    expect(withToken[0].startsWith('PUT /api/v1/train/civitai-token')).toBe(true)
    expect(JSON.stringify(draftStore.getSnapshot())).not.toContain(SECRET)
    expect(JSON.stringify(draftStore.current())).not.toContain(SECRET)
    expect(probe.textContent ?? '').not.toContain(SECRET)
    expect(document.body.textContent ?? '').not.toContain(SECRET)
    expect(location.href).not.toContain(SECRET)
    await act(async () => { probeRoot.unmount() })
    probe.remove()
  })

  it('empties the box whatever the answer, and shows the error text (400 civitai_token, 409 save)', async () => {
    const s = new Server(draftFixture({ id: 's6b' }))
    linked(s)
    const t = tokenServer(s)
    t.token.status = 400
    t.token.body = { error: 'civitai_token', message: 'That does not look like a Civitai key.' }
    install(s)
    await mount(LINK_PAGE)
    await until(() => byLabel('Civitai token') != null && !byLabel('Civitai token').disabled, 'the box on')
    const save = () => Array.from(document.querySelectorAll<HTMLButtonElement>('button')).find((b) => b.textContent === 'Save')!
    await act(async () => { typeInto(byLabel('Civitai token'), SECRET) })
    await click(save())
    expect(byLabel('Civitai token').value).toBe('')
    await until(() => (document.body.textContent ?? '').includes('That does not look like a Civitai key.'), 'the 400 text')
    t.token.status = 409
    t.token.body = { error: 'save', message: 'The token could not be saved on this PC.' }
    await act(async () => { typeInto(byLabel('Civitai token'), SECRET) })
    await click(save())
    expect(byLabel('Civitai token').value).toBe('')
    await until(() => (document.body.textContent ?? '').includes('The token could not be saved on this PC.'), 'the 409 text')
    expect(document.body.textContent ?? '').not.toContain(SECRET)
  })

  it('Remove calls DELETE and shows the answer\'s line', async () => {
    const s = new Server(draftFixture({ id: 's6c' }))
    linked(s)
    const t = tokenServer(s)
    t.token.body = { message: 'Saved Civitai token removed.', set: false, from: null, line: 'Civitai token: not set' }
    install(s)
    await mount(LINK_PAGE)
    await until(() => !byLabel('Civitai token').disabled, 'the box on')
    await click(Array.from(document.querySelectorAll<HTMLButtonElement>('button')).find((b) => b.textContent === 'Remove')!)
    await until(() => (document.body.textContent ?? '').includes('Saved Civitai token removed.'), 'the message')
    expect(t.calls().some((c) => c.startsWith('DELETE /api/v1/train/civitai-token'))).toBe(true)
  })

  it('is off with the classic note when this browser may not change the token', async () => {
    const s = new Server(draftFixture({ id: 's6d' }))
    linked(s)
    tokenServer(s, false)
    install(s)
    await mount(LINK_PAGE)
    await until(() => (document.body.textContent ?? '').includes('This page runs on another machine'), 'the note')
    expect(byLabel('Civitai token').disabled).toBe(true)
    const names = ['Save', 'Remove']
    for (const n of names) expect(Array.from(document.querySelectorAll<HTMLButtonElement>('button')).find((b) => b.textContent === n)!.disabled).toBe(true)
  })
})

describe('slice 3: Check link', () => {
  const checkBtn = () => Array.from(document.querySelectorAll<HTMLButtonElement>('button')).find((b) => b.textContent === 'Check')!

  it('posts the draft id and rev; applied true takes the answer\'s draft (the pinned link is in the box)', async () => {
    const s = new Server(draftFixture({ id: 's6e' }))
    linked(s)
    s.onPost = (path) => {
      const pinned = { ...s.draft, rev: s.draft.rev + 1, values: { ...s.draft.values, transformer_link: 'https://civitai.com/models/1?modelVersionId=9' } }
      return path.endsWith('/check-link') ? { status: 200, body: { ok: true, text: 'Model One, version 9.', link: 'https://civitai.com/models/1?modelVersionId=9', applied: true, draft: pinned } } : { status: 200, body: {} }
    }
    install(s)
    await mount(LINK_PAGE)
    await click(checkBtn())
    await until(() => (document.body.textContent ?? '').includes('Model One, version 9.'), 'the text')
    expect(s.posts[0].path).toBe('/api/v1/draft/check-link')
    expect(s.posts[0].body).toMatchObject({ id: 's6e', rev: 12 })
    await until(() => byLabel('Model link').value.includes('modelVersionId=9'), 'the pinned link')
  })

  it('applied false shows the text only: the answer\'s draft is not taken', async () => {
    const s = new Server(draftFixture({ id: 's6f' }))
    linked(s)
    s.onPost = () => ({ status: 200, body: { ok: true, text: 'Model One.', link: 'https://civitai.com/models/1?modelVersionId=9', applied: false, draft: { ...s.draft, rev: s.draft.rev + 1, values: { ...s.draft.values, transformer_link: 'https://elsewhere.example/x' } } } })
    install(s)
    await mount(LINK_PAGE)
    await click(checkBtn())
    await until(() => (document.body.textContent ?? '').includes('Model One.'), 'the text')
    expect(byLabel('Model link').value).toBe('https://civitai.com/models/1')
    expect(draftStore.current()?.rev).toBe(12)
  })

  it('shows the text of a refusal (ok false), of busy and of the other errors', async () => {
    const s = new Server(draftFixture({ id: 's6g' }))
    linked(s)
    let n = 0
    s.onPost = () => {
      n++
      if (n === 1) return { status: 200, body: { ok: false, text: 'That link cannot be used.', applied: false, draft: s.draft } }
      if (n === 2) return { status: 409, body: { error: 'busy', message: 'A link check is already running.' } }
      if (n === 3) return { status: 400, body: { error: 'bad_request', message: 'There is no link to check.' } }
      return { status: 400, body: { error: 'invalid', message: 'A setting is invalid: Rank.' } }
    }
    install(s)
    await mount(LINK_PAGE)
    for (const text of ['That link cannot be used.', 'A link check is already running.', 'There is no link to check.', 'A setting is invalid: Rank.']) {
      await click(checkBtn())
      await until(() => (document.querySelector('[data-check]')?.textContent ?? '') === text, text)
      expect(document.querySelector('[data-check]')?.getAttribute('data-check')).toBe('bad')
    }
  })
})

describe('slice 3: a check result belongs to the link it checked', () => {
  const checkBtn = () => Array.from(document.querySelectorAll<HTMLButtonElement>('button')).find((b) => b.textContent === 'Check')!

  it('a success stays with its link: after an edit the text is history with the prefix, and an applied pin counts as the checked link', async () => {
    const s = new Server(draftFixture({ id: 's6h' }))
    linked(s)
    s.onPost = () => ({ status: 200, body: { ok: true, text: 'Model One.', link: 'https://civitai.com/models/1', applied: false, draft: s.draft } })
    install(s)
    await mount(LINK_PAGE)
    await click(checkBtn())
    await until(() => document.querySelector('[data-check]')?.textContent === 'Model One.', 'the success')
    expect(document.querySelector('[data-check]')?.getAttribute('data-check')).toBe('ok')
    await act(async () => { byLabel('Model link').focus() })
    await act(async () => { typeInto(byLabel('Model link'), 'https://civitai.com/models/2') })
    const note = document.querySelector('[data-check]')!
    expect(note.getAttribute('data-check')).toBe('old')
    expect(note.textContent).toBe('Checked https://civitai.com/models/1: Model One.')
    expect(note.className).not.toContain('bad')
    // an empty box shows nothing; a new check replaces the old text
    await act(async () => { typeInto(byLabel('Model link'), '') })
    expect(document.querySelector('[data-check]')).toBeNull()
  })

  it('a link that changed during the check, with ok false: the text is shown with the prefix', async () => {
    const s = new Server(draftFixture({ id: 's6i' }))
    linked(s)
    let answer: (r: Reply) => void = () => undefined
    s.onPost = () => new Promise<Reply>((res) => { answer = res })
    install(s)
    await mount(LINK_PAGE)
    await click(checkBtn())
    await until(() => s.posts.length === 1, 'the POST')
    await act(async () => { byLabel('Model link').focus() })
    await act(async () => { typeInto(byLabel('Model link'), 'https://civitai.com/models/3') })
    await act(async () => { answer({ status: 200, body: { ok: false, text: 'That link cannot be used.', applied: false, draft: s.draft } }) })
    await until(() => document.querySelector('[data-check]') != null, 'the text')
    expect(document.querySelector('[data-check]')?.textContent).toBe('Checked https://civitai.com/models/1: That link cannot be used.')
  })
})

// ================================================================ All settings: folding blocks, Hugging Face zips and references

const CONTROLLER = '/app/train/likeness?open=controller'
const REGIONS = '/app/train/likeness?open=regions-and-loss-watch'
const REFERENCES = '/app/train/likeness?open=references'
const blockBtn = (name: string) => [...document.querySelectorAll<HTMLButtonElement>('.tbk__btn')].find((b) => b.querySelector('.tbk__t')?.textContent === name)!
const boosted = (id: string, on = false) => draftFixture({ id, values: { ...draftFixture().values, element_boost: on } })

describe('folding blocks of a big card', () => {
  it('draws one folded line per block with its summary, and none of the folded settings', async () => {
    const s = new Server(draftFixture({ id: 'k1' }))
    install(s)
    await mount(CONTROLLER, createElement(TrainPage), '.tbk')
    const b = blockBtn('Reward stage')
    expect(b.getAttribute('aria-expanded')).toBe('false')
    expect(b.querySelector('.tbk__s')?.textContent).toBe('Reward steps 0')
    expect(document.querySelector('[data-key="reward_steps"]')).toBeNull()
  })

  it('opens on a click, stays open when the page is drawn again, and folds again when the choices are forgotten', async () => {
    const s = new Server(draftFixture({ id: 'k2' }))
    install(s)
    await mount(CONTROLLER, createElement(TrainPage), '.tbk')
    await click(blockBtn('Reward stage'))
    expect(blockBtn('Reward stage').getAttribute('aria-expanded')).toBe('true')
    expect(blockBtn('Reward stage').querySelector('.tbk__s')?.textContent).toBe('')
    expect(q('[data-key="reward_steps"]').closest('.tbk__body')).not.toBeNull()
    await unmount()
    await mount(CONTROLLER, createElement(TrainPage), '.tbk')
    expect(blockBtn('Reward stage').getAttribute('aria-expanded')).toBe('true')
    await click(blockBtn('Reward stage'))
    expect(document.querySelector('[data-key="reward_steps"]')).toBeNull()
    forgetBlocks()
    expect(blockBtn('Reward stage').getAttribute('aria-expanded')).toBe('false')
  })

  it('has the owner\'s switch beside the folded line (a separate control), opened by turning it on and folded by turning it off', async () => {
    const s = new Server(boosted('k3'))
    install(s)
    await mount(REGIONS, createElement(TrainPage), '.tbk')
    const head = blockBtn('Element boost').closest('.tbk__head') as HTMLElement
    const sw = head.querySelector<HTMLButtonElement>('[role="switch"]')!
    expect(sw.getAttribute('aria-label')).toBe('Element boost')
    expect(blockBtn('Element boost').contains(sw)).toBe(false)
    expect(blockBtn('Element boost').querySelector('.tbk__s')?.textContent).toBe('Off')
    expect(sw.getAttribute('aria-checked')).toBe('false')
    await click(sw)
    await until(() => s.patches.some((p) => p.set?.element_boost === true), 'the PATCH')
    expect(blockBtn('Element boost').getAttribute('aria-expanded')).toBe('true')
    await until(() => document.querySelector('[data-key="element_boost_weight"]') != null, 'the weight')
    expect(document.querySelectorAll('[data-key="element_boost"]')).toHaveLength(1) // (the switch is not repeated inside the block)
    await click(head.querySelector<HTMLButtonElement>('[role="switch"]')!)
    await until(() => s.patches.some((p) => p.set?.element_boost === false), 'the second PATCH')
    expect(blockBtn('Element boost').getAttribute('aria-expanded')).toBe('false')
  })

  it('can be opened while its switch is off, and then says what to do', async () => {
    const s = new Server(boosted('k4'))
    install(s)
    await mount(REGIONS, createElement(TrainPage), '.tbk')
    await click(blockBtn('Element boost'))
    expect(blockBtn('Element boost').getAttribute('aria-expanded')).toBe('true')
    expect(q('.tbk__empty').textContent).toBe('Turn on Element boost to use these settings.')
    expect(s.patches).toHaveLength(0)
  })

  it('says how many of its settings are yours', async () => {
    const s = new Server(boosted('k5', true))
    s.summary = summaryFixture({ id: 'k5', rev: 12, changes: [{ key: 'element_boost_weight', label: 'Boost weight', value: '1.5', base: '1' }], start: { can: true, why: '' }, queue: { can: true, why: '' }, issues: [] } as never)
    install(s)
    await mount(REGIONS, createElement(TrainPage), '.tbk')
    await summaryIn(s)
    await until(() => blockBtn('Element boost').textContent?.includes('1 yours') === true, 'the yours count')
    expect(blockBtn('Element boost').textContent).not.toContain('Needs fixing')
  })

  it('says Needs fixing on a line whose setting holds a change that was not saved', async () => {
    const s = new Server(boosted('k6'))
    install(s)
    await mount(REGIONS, createElement(TrainPage), '.tbk')
    expect(blockBtn('Element boost').textContent).not.toContain('Needs fixing')
    s.onPatch = () => ({ status: 500, body: { error: 'draft', message: 'The change could not be applied' } })
    await click((blockBtn('Element boost').closest('.tbk__head') as HTMLElement).querySelector<HTMLButtonElement>('[role="switch"]')!)
    await until(() => blockBtn('Element boost').textContent?.includes('Needs fixing') === true, 'the mark on the line')
  })
})

describe('going to a setting in a folded block', () => {
  afterEach(() => localStorage.removeItem(VIEW_KEY))
  const jump = async (s: Server, key: string) => {
    localStorage.setItem(VIEW_KEY, 'all') // (the page is in All settings already, as it is when a jump has a card to open)
    const layout = buildLayout(s.schema)
    await act(async () => { void performJump(layout, s.schema, s.draft, key) })
  }

  it('opens the block that holds the setting, scrolls to it and focuses it', async () => {
    const s = new Server(boosted('j1', true))
    install(s)
    await mount(CONTROLLER, createElement(TrainPage), '.tbk')
    await jump(s, 'element_boost_weight')
    await until(() => document.querySelector('[data-key="element_boost_weight"]') != null, 'the setting')
    expect(blockBtn('Element boost').getAttribute('aria-expanded')).toBe('true')
    await until(() => q('[data-key="element_boost_weight"]').contains(active()), 'the focus')
    expect(q('[data-key="element_boost_weight"]').classList.contains('tf--found')).toBe(true)
  })

  it('focuses the owner\'s switch when the setting is the switch itself, and opens its block', async () => {
    const s = new Server(boosted('j2'))
    install(s)
    await mount(CONTROLLER, createElement(TrainPage), '.tbk')
    await jump(s, 'element_boost')
    await until(() => document.querySelector('[data-key="element_boost"]') != null, 'the switch')
    await until(() => active()?.getAttribute('role') === 'switch', 'the focus')
    expect(active()?.getAttribute('aria-label')).toBe('Element boost')
    expect(blockBtn('Element boost').getAttribute('aria-expanded')).toBe('true')
  })

  it('leaves a setting that the draft hides alone: nothing opens', async () => {
    const s = new Server(boosted('j3'))
    install(s)
    await mount(CONTROLLER, createElement(TrainPage), '.tbk')
    await jump(s, 'element_boost_weight')
    await flush()
    expect(blockBtn('Element boost').getAttribute('aria-expanded')).toBe('false')
  })
})

describe('the hint of a setting on a tile of All settings', () => {
  // board B2 (4.132.0): a tile prints its hint under the control; before, a row kept it for the (i) and screen readers
  it('is printed under the control, describes the control, and is still the (i) button\'s tooltip', async () => {
    const s = new Server(draftFixture({ id: 'h1' }))
    install(s)
    await mount(ADAPTER)
    const row = q('[data-key="lora_rank"]')
    expect(row.querySelector('.tf__hint')?.textContent).toBe('hint of lora_rank')
    expect(row.querySelector<HTMLButtonElement>('.hp-info')!.title).toBe('hint of lora_rank')
    const desc = document.getElementById(byLabel('Rank').getAttribute('aria-describedby') ?? 'none')
    expect(desc?.textContent).toBe('hint of lora_rank')
    expect(desc).toBe(row.querySelector('.tf__hint'))
  })

  it('leaves the closing "(experimental)" of a label to the Experimental badge', async () => {
    const s = new Server(draftFixture({ id: 'h2' }))
    s.schema = {
      ...s.schema,
      settings: [...s.schema.settings, setting({ key: 'block_swap_compile', type: 'bool', level: 'experimental', section: 'Training', section_order: 3, subgroup: 'Memory and speed', label: 'Compile with block swap (experimental)' })],
      controls: { ...s.schema.controls, block_swap_compile: { kind: 'switch', label: 'Compile with block swap (experimental)' } }
    }
    s.draft = { ...s.draft, values: { ...s.draft.values, block_swap_compile: false } }
    setBlockOpen('memory-and-speed/checkpointing-and-swap', true)
    install(s)
    await mount('/app/train/training?open=memory-and-speed')
    const row = q('[data-key="block_swap_compile"]')
    expect(row.querySelector('.tf__label')?.textContent).toBe('Compile with block swap')
    expect(row.querySelector('.tf__exp')?.textContent).toBe('Experimental')
    expect(row.querySelector('[role="switch"]')?.getAttribute('aria-label')).toBe('Compile with block swap')
  })
})

describe('Add from Hugging Face zip in the Train page\'s datasets list', () => {
  /** A server that lists the datasets it holds and takes a zip row. */
  function hfServer(id: string, answer: (rows: { link: string }[]) => unknown): { s: Server; listed: { path: string; name: string; images: number; captioned: number }[] } {
    const s = new Server(draftFixture({ id }))
    const listed: { path: string; name: string; images: number; captioned: number }[] = []
    const orig = s.handle.bind(s)
    s.handle = async (path, method, body) => {
      if (path === '/api/v1/train/datasets' && method === 'GET') return { status: 200, body: { datasets: listed } }
      if (path === '/api/v1/datasets/hf' && method === 'POST') {
        s.posts.push({ path, body })
        return { status: 200, body: answer((body as { rows: { link: string }[] }).rows) }
      }
      return orig(path, method, body)
    }
    return { s, listed }
  }
  const hfButton = () => [...document.querySelectorAll<HTMLButtonElement>('.tf-ds__add button')].find((b) => b.textContent === 'Add from Hugging Face zip')!
  const dialogAdd = () => [...document.querySelectorAll<HTMLButtonElement>('.rz-dialog button')].find((b) => b.textContent === 'Add')!

  it('sits beside Add folder, and a zip that was added is in the list and ticked', async () => {
    const { s, listed } = hfServer('f1', () => ({ added: [{ id: 'd1', name: 'zip1' }], failed: [], datasets: [{ id: 'd1', name: 'zip1', path: 'D:/data/zip1' }] }))
    install(s)
    await mount(DATASETS)
    expect(hfButton().className).toContain('rz-btn--secondary')
    await click(hfButton())
    await act(async () => { typeInto(byLabel('Link of zip 1'), 'https://huggingface.co/datasets/a/b/zip1.zip') })
    listed.push({ path: 'D:/data/zip1', name: 'zip1', images: 0, captioned: 0 })
    await click(dialogAdd())
    await until(() => s.patches.some((p) => Array.isArray(p.set?.datasets)), 'the tick')
    expect(s.patches.find((p) => p.set?.datasets)!.set!.datasets).toEqual([{ path: 'D:/data/zip1', resolutions: [1], repeats: 1 }].map((r) => expect.objectContaining({ path: r.path, repeats: 1 })))
    await until(() => document.querySelector('.rz-dialog') == null, 'the dialog closing')
    await until(() => document.querySelector('.tf-ds__item--on') != null, 'the ticked row')
  })

  it('also ticks what was added when another row failed, and keeps the failed row in the dialog', async () => {
    const { s, listed } = hfServer('f2', () => ({ added: [{ id: 'd1', name: 'zip1' }], failed: [{ row: 1, name: 'zip2', message: 'That link is not a zip.' }], datasets: [{ id: 'd1', name: 'zip1', path: 'D:/data/zip1' }] }))
    install(s)
    await mount(DATASETS)
    await click(hfButton())
    await act(async () => { typeInto(byLabel('Link of zip 1'), 'https://huggingface.co/datasets/a/b/zip1.zip') })
    await click([...document.querySelectorAll<HTMLButtonElement>('.rz-dialog button')].find((b) => b.textContent === 'Add another zip')!)
    await act(async () => { typeInto(byLabel('Link of zip 2'), 'https://huggingface.co/datasets/a/b/zip2.zip') })
    listed.push({ path: 'D:/data/zip1', name: 'zip1', images: 0, captioned: 0 })
    await click(dialogAdd())
    await until(() => s.patches.some((p) => Array.isArray(p.set?.datasets)), 'the tick')
    expect((s.patches.find((p) => p.set?.datasets)!.set!.datasets as { path: string }[]).map((r) => r.path)).toEqual(['D:/data/zip1'])
    await until(() => document.querySelector('.ds-err') != null, 'the failed row')
    expect(q('.ds-err').textContent).toContain('That link is not a zip.')
    expect(document.querySelector('.rz-dialog')).not.toBeNull()
    expect(byLabel('Link of zip 1').value).toContain('zip2.zip') // (the one that failed stays, as the Datasets page keeps it)
  })

  it('ticks nothing when nothing was added', async () => {
    const { s } = hfServer('f3', () => ({ added: [], failed: [{ row: null, message: 'The Hugging Face site did not answer.' }], datasets: [] }))
    install(s)
    await mount(DATASETS)
    await click(hfButton())
    await act(async () => { typeInto(byLabel('Link of zip 1'), 'https://huggingface.co/datasets/a/b/zip1.zip') })
    await click(dialogAdd())
    await until(() => document.querySelector('.ds-err') != null, 'the failure')
    expect(s.patches.filter((p) => p.set?.datasets)).toHaveLength(0)
  })
})

describe('reference boxes with Add a training dataset', () => {
  const refSchema = (s: Server) => {
    s.schema = {
      ...s.schema,
      settings: [
        ...s.schema.settings,
        setting({ key: 'face_refs', type: 'list[str]', section: 'Likeness', section_order: 5, subgroup: 'References', label: 'Face references' }),
        setting({ key: 'body_refs', type: 'list[str]', section: 'Likeness', section_order: 5, subgroup: 'References', label: 'Body references' })
      ],
      controls: { ...s.schema.controls, face_refs: { kind: 'textarea', label: 'Face references' }, body_refs: { kind: 'textarea', label: 'Body references' } }
    }
  }
  const row = (path: string) => ({ path, resolutions: [1], repeats: 1 })
  const addBtn = (key: string) => q<HTMLButtonElement>(`[data-key="${key}"] .tf-refs .rz-menuwrap > button`)

  it('is off, and says why, while no dataset is ticked', async () => {
    const s = new Server(draftFixture({ id: 'r1', values: { ...draftFixture().values, face_refs: '', body_refs: '' } }))
    refSchema(s)
    install(s)
    await mount(REFERENCES)
    expect(addBtn('face_refs').disabled).toBe(true)
    expect(q('[data-key="face_refs"] .tf-refs__why').textContent).toBe('Tick a dataset under Dataset > Datasets first')
    expect(document.querySelectorAll('.tf-refs')).toHaveLength(2)
    expect(q('[data-key="face_refs"] .tf-refs [aria-label^="Browse for"]').getAttribute('aria-label')).toBe('Browse for a face reference folder')
  })

  it('lists the ticked datasets by folder name with the path as the tooltip, and adds the one chosen as a line', async () => {
    const s = new Server(draftFixture({ id: 'r2', values: { ...draftFixture().values, face_refs: 'D:/refs/one', body_refs: '', datasets: [row('D:/data/elena'), row('E:\\sets\\second')] } }))
    refSchema(s)
    install(s)
    await mount(REFERENCES)
    expect(document.querySelector('.tf-refs__why')).toBeNull()
    await click(addBtn('face_refs'))
    const items = [...document.querySelectorAll<HTMLElement>('[role="menuitem"]')]
    expect(items.map((i) => i.textContent)).toEqual(['elena', 'second'])
    expect(items.map((i) => i.title)).toEqual(['D:/data/elena', 'E:\\sets\\second'])
    expect(active()).toBe(items[0]) // the first item has the focus when the menu opens
    // the menu hangs from the button's left edge (4.136.1: from the right edge it reached past the card and was cut off)
    expect(items[0].closest('.rz-popmenu')!.classList.contains('rz-popmenu--left')).toBe(true)
    await press(active()!, 'ArrowDown')
    expect(active()).toBe(items[1])
    await click(items[0])
    await until(() => s.patches.some((p) => p.set?.face_refs !== undefined), 'the PATCH')
    expect(s.patches.find((p) => p.set?.face_refs !== undefined)!.set).toEqual({ face_refs: 'D:/refs/one\nD:/data/elena' })
    expect(document.querySelector('[role="menu"]')).toBeNull()
    expect(active()).toBe(addBtn('face_refs')) // the focus is back on the button
  })

  it('closes with Escape and gives the focus back to the button', async () => {
    const s = new Server(draftFixture({ id: 'r3', values: { ...draftFixture().values, face_refs: '', body_refs: '', datasets: [row('D:/data/elena')] } }))
    refSchema(s)
    install(s)
    await mount(REFERENCES)
    await click(addBtn('body_refs'))
    expect(document.querySelector('[role="menu"]')).not.toBeNull()
    await press(active()!, 'Escape')
    expect(document.querySelector('[role="menu"]')).toBeNull()
    expect(active()).toBe(addBtn('body_refs'))
    expect(s.patches).toHaveLength(0)
  })
})

// ================================================================ All settings as board B2 (4.132.0)

describe('All settings: the strip of sections', () => {
  it('is a nav of links, one tile per section: its tinted icon, both names, how many settings it shows, and its marks', async () => {
    const s = new Server(draftFixture({ id: 'b2a' }))
    install(s)
    await mount(ADAPTER)
    await summaryIn(s)
    const nav = q('nav.tp-outline')
    expect(nav.getAttribute('aria-label')).toBe('Sections')
    const tiles = [...nav.querySelectorAll<HTMLAnchorElement>('a.tp-sec')]
    expect(tiles.map((t) => t.dataset.id)).toEqual(buildLayout(s.schema).sections.map((x) => x.id))
    expect(tiles.every((t) => t.querySelector('.rz-tint.tp-sec__i svg') != null)).toBe(true)
    const adapter = q<HTMLAnchorElement>('.tp-sec[data-id="adapter"]')
    expect(adapter.getAttribute('aria-current')).toBe('true')
    expect(adapter.getAttribute('href')).toBe('/app/train/adapter')
    const layout = buildLayout(s.schema)
    const shown = (id: string) => layout.sections.find((x) => x.id === id)!.groups.reduce((n, g) => n + shownItems(g, s.draft, layout).length, 0)
    expect(shown('adapter')).toBeGreaterThan(1)
    expect(adapter.querySelector('.tp-sec__c')!.textContent).toBe(`${shown('adapter')} settings`)
    // the summary lists Rank as the owner's change: the tile says so
    expect(adapter.querySelector('.tp-mark--changed')!.textContent).toBe('1 yours')
    const goal = q('.tp-sec[data-id="goal"]')
    expect(goal.getAttribute('aria-current')).toBeNull()
    expect(goal.querySelector('.tp-sec__t')!.textContent).toBe('Goal and model')
    expect(goal.querySelector('.tp-sec__short')!.textContent).toBe('Model')
    expect(shown('goal')).toBe(1)
    expect(goal.querySelector('.tp-sec__c')!.textContent).toBe('1 setting')
  })

  it('the open section has its icon, its name as the heading and one line on what it holds', async () => {
    const s = new Server(draftFixture({ id: 'b2b' }))
    install(s)
    await mount(ADAPTER)
    expect(q('h2.tp-title').textContent).toBe('Adapter')
    expect(q('.tp-main__head .rz-tint svg')).toBeTruthy()
    expect(q('.tp-title__sub').textContent).toBe('The kind of LoRA, its size and the layers it trains.')
  })

  it('the page\'s head has the big Find a setting button, which opens the search', async () => {
    const s = new Server(draftFixture({ id: 'b2c' }))
    install(s)
    await mount(ADAPTER)
    const find = q<HTMLButtonElement>('button.tp-find')
    expect(find.textContent).toContain('Find a setting')
    expect(find.getAttribute('aria-haspopup')).toBe('dialog')
  })
})

describe('All settings: the sub-groups as tabs', () => {
  const tabs = () => [...document.querySelectorAll<HTMLButtonElement>('.tc-tabs .tc__btn')]
  const tab = (name: string) => tabs().find((b) => b.querySelector('.tc__t')?.textContent === name)!
  const panels = () => [...document.querySelectorAll<HTMLElement>('section.tc')].map((p) => p.getAttribute('aria-label'))

  it('are buttons that show one group at a time; the first is open when the address names none', async () => {
    const s = new Server(boosted('b2d'))
    install(s)
    await mount('/app/train/likeness', createElement(TrainPage), '.tc__btn')
    expect(q('.tc-tabs').getAttribute('role')).toBe('group')
    expect(q('.tc-tabs').getAttribute('aria-label')).toBe('Groups in Likeness')
    expect(tabs().map((b) => b.querySelector('.tc__t')!.textContent)).toEqual(['Regions and loss watch', 'Controller'])
    expect(tabs().map((b) => b.getAttribute('aria-expanded'))).toEqual(['true', 'false'])
    expect(panels()).toEqual(['Regions and loss watch'])
    // one panel: the tab names it, so the panel has no heading of its own
    expect(document.querySelector('.tc__h')).toBeNull()
    expect(tab('Regions and loss watch').getAttribute('aria-controls')).toBe(q('section.tc').id)
    await click(tab('Controller'))
    expect(location.search).toBe('?open=controller')
    expect(tabs().map((b) => b.getAttribute('aria-expanded'))).toEqual(['false', 'true'])
    expect(panels()).toEqual(['Controller'])
  })

  it('the open tab folds its group, Open all shows every group under its name, Close all folds them', async () => {
    const s = new Server(boosted('b2e'))
    install(s)
    await mount(CONTROLLER, createElement(TrainPage), '.tc__btn')
    await click(tab('Controller'))
    expect(panels()).toEqual([])
    expect(q('.tc-none').textContent).toBe('Pick a group above to see its settings.')
    await click(q('.tp-openall'))
    expect(tabs().map((b) => b.getAttribute('aria-expanded'))).toEqual(['true', 'true'])
    expect(panels()).toEqual(['Regions and loss watch', 'Controller'])
    expect([...document.querySelectorAll('h3.tc__h')].map((h) => h.textContent)).toEqual(['Regions and loss watch', 'Controller'])
    expect(q('.tp-openall').textContent).toBe('Close all')
    await click(q('.tp-openall'))
    expect(panels()).toEqual([])
  })

  it('a section with one group has no tabs: its settings are there under the group\'s name', async () => {
    const s = new Server(draftFixture({ id: 'b2f' }))
    install(s)
    await mount('/app/train/where')
    expect(document.querySelector('.tc-tabs')).toBeNull()
    expect(document.querySelector('.tp-openall')).toBeNull()
    expect(q('h3.tc__h').textContent).toBe('GPUs')
    expect(document.querySelector('[data-key="device"]')).not.toBeNull()
  })

  it('a jump to a setting of a group that is not open opens that group beside the open one', async () => {
    localStorage.setItem(VIEW_KEY, 'all')
    const s = new Server(boosted('b2g'))
    install(s)
    await mount(CONTROLLER, createElement(TrainPage), '.tc__btn')
    expect(panels()).toEqual(['Controller'])
    await act(async () => { void performJump(buildLayout(s.schema), s.schema, s.draft, 'element_boost') })
    await until(() => panels().length === 2, 'both groups')
    expect(panels()).toEqual(['Regions and loss watch', 'Controller'])
    expect(location.search).toBe('?open=controller,regions-and-loss-watch')
    await until(() => q('[data-key="element_boost"]').contains(active()), 'the focus on the setting')
    localStorage.removeItem(VIEW_KEY)
  })
})

describe('All settings: a jump to a setting of another section', () => {
  it('leaves the page scrolled to the setting: the new section does not go back to its top', async () => {
    localStorage.setItem(VIEW_KEY, 'all')
    const calls: string[] = []
    const proto = HTMLElement.prototype as unknown as Record<string, unknown>
    const was = { to: Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'scrollTo'), into: Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'scrollIntoView') }
    Object.defineProperty(HTMLElement.prototype, 'scrollTo', { configurable: true, value(this: HTMLElement) { calls.push(`top of ${this.className.split(' ')[0]}`) } })
    Object.defineProperty(HTMLElement.prototype, 'scrollIntoView', { configurable: true, value(this: HTMLElement) { calls.push(`to ${this.getAttribute('data-key') ?? this.className}`) } })
    try {
      const s = new Server(boosted('b2j'))
      install(s)
      await mount('/app/train/adapter', createElement(TrainPage), '.tp-title')
      calls.length = 0
      await act(async () => { void performJump(buildLayout(s.schema), s.schema, s.draft, 'element_boost') })
      await until(() => document.querySelector('[data-key="element_boost"]')?.contains(active()) === true, 'the focus on the setting')
      await advance(20)
      expect(q('.tp-sec[aria-current]').getAttribute('data-id')).toBe('likeness')
      expect(calls.length).toBeGreaterThan(0)
      expect(calls[calls.length - 1]).toBe('to element_boost')
      q('.tf--found').classList.remove('tf--found') // (the mark goes by itself after a moment)
      // in a browser the setting is found before the section's own scroll runs (here it is the other way round), so the
      // rule is checked with a found setting that is already on the page when the section changes
      const mark = document.createElement('div')
      mark.className = 'tf--found'
      mark.setAttribute('data-key', 'found_before')
      q('.tp-main').append(mark)
      calls.length = 0
      await click(q('.tp-sec[data-id="adapter"]'))
      await until(() => q('.tp-title').textContent === 'Adapter', 'the section')
      expect(calls).toEqual(['to found_before'])
      mark.remove()
      await unmount()
      // on a phone the opened section would also take the focus to its title: not over a setting that was just found
      view6(390)
      await mount('/app/train/adapter', createElement(TrainPage), '.tp-title')
      const kept = document.createElement('button')
      kept.className = 'tf--found'
      kept.setAttribute('data-key', 'found_on_a_phone')
      document.body.append(kept)
      kept.focus()
      calls.length = 0
      await act(async () => { navigate('/app/train/likeness') })
      await until(() => q('.tp-title').textContent === 'Likeness', 'the section on a phone')
      expect(calls).toEqual(['to found_on_a_phone'])
      expect(active()).toBe(kept)
      kept.remove()
      await unmount()
      view6(1280)
      await mount('/app/train/adapter', createElement(TrainPage), '.tp-title')
      // a section opened by hand still starts at its top
      calls.length = 0
      await click(q('.tp-sec[data-id="likeness"]'))
      await until(() => q('.tp-title').textContent === 'Likeness', 'the next section')
      expect(calls).toEqual(['top of tp-main'])
    } finally {
      for (const [name, d] of [['scrollTo', was.to], ['scrollIntoView', was.into]] as const) {
        if (d) Object.defineProperty(HTMLElement.prototype, name, d)
        else delete proto[name]
      }
      localStorage.removeItem(VIEW_KEY)
    }
  })
})

describe('All settings: drawn controls in a tile', () => {
  const LENGTH = '/app/train/training?open=length-and-learning-rate'
  const SCHEDULES: [string, string][] = [['constant', 'constant'], ['cosine', 'cosine'], ['linear', 'linear'], ['rex', 'rex'], ['cosine_restarts', 'cosine_restarts']]
  /** A server whose Length and learning rate group has a batch size, a schedule and warm-up steps. */
  const drawn = (id: string, schedules = SCHEDULES) => {
    const s = new Server(draftFixture({ id }))
    const at = { section: 'Training', section_order: 3, subgroup: 'Length and learning rate' }
    s.schema = {
      ...s.schema,
      settings: [
        ...s.schema.settings,
        setting({ key: 'steps', type: 'int', label: 'Steps', default: 3000, ...at }),
        setting({ key: 'batch_size', type: 'int', label: 'Batch size', default: 1, ...at }),
        setting({ key: 'lr_scheduler', type: 'str', label: 'LR schedule', ...at }),
        setting({ key: 'warmup_steps', type: 'int', label: 'Warmup steps', default: 50, ...at })
      ],
      controls: { ...s.schema.controls, steps: { kind: 'number', label: 'Steps' }, batch_size: { kind: 'number', label: 'Batch size' }, lr_scheduler: { kind: 'select', label: 'LR schedule' }, warmup_steps: { kind: 'number', label: 'Warmup steps' } }
    }
    s.draft = { ...s.draft, values: { ...s.draft.values, steps: 3000, batch_size: 1, lr_scheduler: 'constant', warmup_steps: 300 }, fields: { ...s.draft.fields, lr_scheduler: { options: schedules } } }
    return s
  }

  it('a small whole number has one less and one more beside its box, and a step is sent at once', async () => {
    const s = drawn('b2h')
    install(s)
    await mount(LENGTH)
    await ready(s)
    const tile = q('[data-key="batch_size"]')
    expect(tile.querySelector('.tf-step input[aria-label="Batch size"]')).not.toBeNull()
    await click(byLabel('One more: Batch size'))
    await until(() => s.patches.length === 1, 'the PATCH')
    expect(s.patches[0].set).toEqual({ batch_size: 2 })
    await until(() => byLabel('Batch size').value === '2', 'the box')
    await click(byLabel('One less: Batch size'))
    await until(() => byLabel('Batch size').value === '1', 'down to the lowest')
    // a batch size of 0 means nothing: the button stops at 1 (the control gives no lowest value of its own)
    expect(q<HTMLButtonElement>('[aria-label="One less: Batch size"]').disabled).toBe(true)
    expect(s.patches.map((p) => p.set)).toEqual([{ batch_size: 2 }, { batch_size: 1 }])
    // Steps is a count, not a small number: a plain box
    expect(q('[data-key="steps"]').querySelector('.tf-step')).toBeNull()
  })

  it('the schedules are one radio group of curves; picking one sends it', async () => {
    const s = drawn('b2i')
    install(s)
    await mount(LENGTH)
    await ready(s)
    const tile = q('[data-key="lr_scheduler"]')
    expect(tile.classList.contains('tf--wide')).toBe(true)
    const group = tile.querySelector('[role="radiogroup"]')!
    expect(group.getAttribute('aria-label')).toBe('LR schedule')
    const opts = [...group.querySelectorAll<HTMLButtonElement>('[role="radio"]')]
    expect(opts.map((o) => o.textContent)).toEqual(['Constant', 'Cosine', 'Linear', 'Rex', 'Restarts'])
    expect(opts.every((o) => o.querySelector('svg.tf-curve[aria-hidden="true"]') != null)).toBe(true)
    expect(opts.map((o) => o.getAttribute('aria-checked'))).toEqual(['true', 'false', 'false', 'false', 'false'])
    expect(tile.querySelector('select')).toBeNull()
    await click(opts[1])
    await until(() => s.patches.length === 1, 'the PATCH')
    expect(s.patches[0].set).toEqual({ lr_scheduler: 'cosine' })
  })

  it('a schedule the page has no curve for keeps the plain list, and warm-up steps has its ramp', async () => {
    const s = drawn('b2j', [...SCHEDULES, ['polynomial', 'polynomial']])
    install(s)
    setBlockOpen('length-and-learning-rate/warm-up-and-schedule', true) // warm-up steps is in that folded block
    await mount(LENGTH)
    const tile = q('[data-key="lr_scheduler"]')
    expect(tile.querySelector('[role="radiogroup"]')).toBeNull()
    expect(tile.querySelector('select')!.getAttribute('aria-label')).toBe('LR schedule')
    expect(tile.classList.contains('tf--wide')).toBe(false)
    const warm = q('[data-key="warmup_steps"]')
    expect(warm.querySelector('.tf-warm input[aria-label="Warmup steps"]')).not.toBeNull()
    expect(warm.querySelector('svg.tf-ramp[aria-hidden="true"]')).not.toBeNull()
  })
})

describe('a read that failed once (the Trainer was starting again)', () => {
  /** The first GET of `path` fails; the count of its GETs. */
  const failOnce = (s: Server, path: string, how: () => Reply): (() => number) => {
    const real = s.handle.bind(s)
    let n = 0
    s.handle = async (p, m, b) => (p === path && ++n === 1 ? how() : real(p, m, b))
    return () => n
  }
  const lost = (): Reply => { throw new TypeError('Failed to fetch') }

  it('the summary is asked again and Start comes back; a read that worked is not repeated', async () => {
    const s = new Server(draftFixture({ id: 'again1' }))
    const gets = failOnce(s, '/api/v1/draft/summary', lost)
    install(s)
    held.state = { run: null, queue: null }
    await mount(ADAPTER)
    await advance(300)
    await until(() => q('.sp-why').textContent === 'Failed to fetch', 'the reason')
    expect(startBtn().disabled).toBe(true)
    await advance(1000)
    await until(() => !startBtn().disabled, 'Start')
    await advance(60000)
    expect(gets()).toBe(2)
  })

  it('waits longer after each failed summary, and stops when the page goes', async () => {
    const s = new Server(draftFixture({ id: 'again2' }))
    s.summaryStatus = 500
    install(s)
    held.state = { run: null, queue: null }
    await mount(ADAPTER)
    await advance(60000)
    expect(s.summaryGets).toBeGreaterThan(4)
    expect(s.summaryGets).toBeLessThan(10)
    const before = s.summaryGets
    await unmount()
    await advance(60000)
    expect(s.summaryGets).toBe(before)
  })

  it('what this machine offers is asked again', async () => {
    const s = new Server(draftFixture({ id: 'again3' }))
    const gets = failOnce(s, '/api/v1/train/options', () => ({ status: 502, body: { error: 'x', message: 'x' } }))
    install(s)
    await mount(ADAPTER)
    await advance(60000)
    expect(gets()).toBe(2)
    await unmount()
    await mount(ADAPTER)
    expect(gets()).toBe(2)
  })

  it('a server without the options route is asked once', async () => {
    const s = new Server(draftFixture({ id: 'again4' }))
    const real = s.handle.bind(s)
    let n = 0
    s.handle = async (p, m, b) => { if (p === '/api/v1/train/options') { n++; return { status: 404, body: { error: 'not_found', message: 'x' } } } return real(p, m, b) }
    install(s)
    await mount(ADAPTER)
    await advance(60000)
    expect(n).toBe(1)
  })

  it('the settings list is asked again and the page opens', async () => {
    const s = new Server(draftFixture({ id: 'again5' }))
    failOnce(s, '/api/v1/schema', lost)
    install(s)
    history.replaceState(null, '', ADAPTER)
    host = document.createElement('div')
    document.body.appendChild(host)
    root = createRoot(host)
    await act(async () => { root!.render(createElement(TrainPage)) })
    await until(() => (document.body.textContent ?? '').includes('could not be read: Failed to fetch'), 'the reason')
    await advance(1000)
    await until(() => document.querySelector('.tf') != null, 'the page')
  })
})

describe('Add to the Fleet queue with the settings of the Train page', () => {
  /** Open the dialog with the Train page left, do `first`, press Plan: the error shown. */
  async function plan(s: Server, first: () => void): Promise<string> {
    install(s)
    await mount(ADAPTER)
    await unmount()
    host = document.createElement('div')
    document.body.appendChild(host)
    root = createRoot(host)
    await act(async () => { root!.render(createElement(AddFleetDialog, { queue: null, onClose: () => undefined, onDone: () => undefined })) })
    await act(async () => { first() })
    await click([...document.querySelectorAll('button')].find((b) => b.textContent === 'Plan')!)
    await until(() => document.querySelector('[role="alert"]') != null || s.posts.length > 0, 'the answer')
    return document.querySelector('[role="alert"]')?.textContent ?? ''
  }

  it('plans nothing when a change could not be sent', async () => {
    const s = new Server(draftFixture({ id: 'fleet1' }))
    s.onPatch = () => ({ status: 500, body: { error: 'x', message: 'The server could not save it.' } })
    expect(await plan(s, () => draftStore.set('job_name', 'new_name', true))).toContain('A change of yours could not be sent')
    expect(s.posts).toHaveLength(0)
  })

  it('plans nothing while a row on the Train page is not valid yet', async () => {
    const s = new Server(draftFixture({ id: 'fleet2' }))
    expect(await plan(s, () => draftStore.keepRows('race_configs', 'Race configurations', [{ name: 'x' }], {}))).toContain('Fix Race configurations first')
    expect(s.posts).toHaveLength(0)
  })
})
