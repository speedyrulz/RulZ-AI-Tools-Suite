// @vitest-environment happy-dom
// Settings that do not go together, on the real Train page: what the page asks (after the summary, once per rev), what
// it does with the answer (a blocked switch or choice greyed out with its reason printed, never what is on now) and what it
// does when the answer is late, for another rev, or not there.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { forgetBlocks } from './blockOpen'
import { VIEW_KEY } from './guideModel'
import { blockedOptions, parseConflicts, splitReason, switchConflict } from './conflictsModel'
import { emitTopic } from './liveBus'
import { TrainPage } from './TrainPage'
import { CONFLICTS_HOLD_MS, CONFLICTS_RETRY_MS, draftStore, forgetFetched } from './trainData'
import { draftFixture, optionsFixture, schemaFixture, summaryFixture } from './trainFixtures'
import type { Draft, Schema } from './trainTypes'

const held = vi.hoisted(() => ({ state: null as unknown }))
vi.mock('./store', async (orig) => ({ ...(await orig<typeof import('./store')>()), currentState: () => held.state }))
;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

interface Reply { status: number; body: unknown }
type Member = { kind?: string; by: string; by_label: string; text: string; why?: string }

const member = (by: string, by_label: string, text: string): Member => ({ kind: 'not_with', by, by_label, text, why: `why: ${text}` })
const answer = (id: string, rev: number, conflicts: Record<string, Member> = {}, option_conflicts: Record<string, (Member & { value: unknown })[]> = {}) => ({ id, rev, conflicts, option_conflicts })

class Server {
  summaryGets = 0
  conflictGets: { id: string; rev: number }[] = []
  /** Order of the two reads, for "after the summary". */
  log: string[] = []
  onConflicts: (id: string, rev: number) => Promise<Reply> | Reply
  schema: Schema = schemaFixture()
  patches: unknown[] = []

  constructor(public draft: Draft) {
    this.onConflicts = (id, rev) => ({ status: 200, body: answer(id, rev) })
  }

  async handle(path: string, query: URLSearchParams, method: string, body: unknown): Promise<Reply> {
    if (path === '/api/v1/draft' && method === 'GET') return { status: 200, body: this.draft }
    if (path === '/api/v1/draft' && method === 'PATCH') {
      this.patches.push(body)
      return { status: 200, body: this.draft }
    }
    if (path === '/api/v1/schema') return { status: 200, body: this.schema }
    if (path === '/api/v1/train/options') return { status: 200, body: optionsFixture }
    if (path === '/api/v1/draft/summary') {
      this.summaryGets++
      this.log.push('summary')
      return { status: 200, body: summaryFixture({ id: this.draft.id, rev: this.draft.rev, start: { can: true, why: '' }, queue: { can: true, why: '' }, issues: [], changes: [] }) }
    }
    if (path === '/api/v1/train/conflicts') {
      const rec = { id: query.get('id') ?? '', rev: Number(query.get('rev')) }
      this.conflictGets.push(rec)
      this.log.push('conflicts')
      return this.onConflicts(rec.id, rec.rev)
    }
    return { status: 404, body: { error: 'not_found', message: 'not found' } }
  }
}

function install(server: Server): void {
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const [path, qs] = String(url).split('?')
    const r = await server.handle(path, new URLSearchParams(qs ?? ''), init?.method ?? 'GET', init?.body ? JSON.parse(String(init.body)) : undefined)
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

async function mount(path: string, ready = '.tf'): Promise<void> {
  history.replaceState(null, '', path)
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(createElement(TrainPage)) })
  await until(() => document.querySelector('.tp') != null && document.querySelector(ready) != null, 'the page')
}

beforeEach(() => {
  forgetBlocks()
  forgetFetched()
  localStorage.removeItem(VIEW_KEY)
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

const q = <T extends Element>(sel: string): T => {
  const e = document.querySelector<T>(sel)
  if (!e) throw new Error(`nothing matches ${sel}`)
  return e
}
const click = (el: Element) => act(async () => { (el as HTMLElement).click() })
const ADAPTER = '/app/train/adapter?open=type-and-size'
const REGIONS = '/app/train/likeness?open=regions-and-loss-watch'
const dora = () => q<HTMLButtonElement>('[data-key="dora"] [role="switch"]')
const select = () => q<HTMLSelectElement>('[data-key="network_type"] select')
const blockBtn = (name: string) => [...document.querySelectorAll<HTMLButtonElement>('.tbk__btn')].find((b) => b.querySelector('.tbk__t')?.textContent === name)!

/** The summary for the page's rev is in, and the conflicts request after it. */
async function settled(s: Server, gets: number): Promise<void> {
  await advance(300)
  await until(() => s.conflictGets.length >= gets, 'the conflicts request')
  await flush()
}

const doraBlocked = (id: string, rev: number) => answer(id, rev, { dora: member('network_type', 'Adapter type', 'Not with Adapter type LoRA. Pick another adapter type first.') })

describe('what the page asks', () => {
  it('asks once per rev, after the summary of that rev, with the draft\'s id and rev', async () => {
    const s = new Server(draftFixture({ id: 'c1' }))
    install(s)
    await mount(ADAPTER)
    expect(s.conflictGets).toHaveLength(0) // (the summary is 300 ms away)
    await settled(s, 1)
    expect(s.conflictGets).toEqual([{ id: 'c1', rev: 12 }])
    expect(s.log).toEqual(['summary', 'conflicts'])
    await advance(3000)
    expect(s.conflictGets).toHaveLength(1) // (not again for the same rev, not even when the summary is read again)
    s.draft = { ...s.draft, rev: 13 }
    await act(async () => { emitTopic('draft', { id: 'c1', rev: 13 }) })
    await until(() => draftStore.current()?.rev === 13, 'the newer draft')
    await settled(s, 2)
    expect(s.conflictGets[1]).toEqual({ id: 'c1', rev: 13 })
    expect(s.log.slice(-2)).toEqual(['summary', 'conflicts'])
  })

  it('does not block while the answer is out, and drops an answer that comes after the draft moved on', async () => {
    const s = new Server(draftFixture({ id: 'c2' }))
    const late: ((r: Reply) => void)[] = []
    s.onConflicts = () => new Promise<Reply>((res) => { late.push(res) })
    install(s)
    await mount(ADAPTER)
    await settled(s, 1)
    expect(dora().disabled).toBe(false)
    // the draft moves on while the answer for rev 12 is out: that answer must not block anything
    s.draft = { ...s.draft, rev: 13 }
    await act(async () => { emitTopic('draft', { id: 'c2', rev: 13 }) })
    await until(() => draftStore.current()?.rev === 13, 'the newer draft')
    await advance(400)
    await act(async () => { late[0]({ status: 200, body: doraBlocked('c2', 12) }) })
    await flush()
    expect(dora().disabled).toBe(false)
    expect(document.querySelector('.tf__why')).toBeNull()
    // one request is out at a time: the one for rev 13 comes when the first ended
    await until(() => s.conflictGets.length === 2, 'the request for rev 13')
    expect(s.conflictGets[1]).toEqual({ id: 'c2', rev: 13 })
    await act(async () => { late[1]({ status: 200, body: doraBlocked('c2', 13) }) })
    await until(() => dora().disabled, 'the block for rev 13')
  })

  it('drops an answer whose id or rev is not the draft\'s', async () => {
    const s = new Server(draftFixture({ id: 'c3' }))
    s.onConflicts = () => ({ status: 200, body: doraBlocked('c3', 11) })
    install(s)
    await mount(ADAPTER)
    await settled(s, 1)
    await flush()
    expect(dora().disabled).toBe(false)
    expect(document.querySelector('.tf__why')).toBeNull()
  })

  it('keeps the blocks while the next rev is asked, drops them when that ask fails (a 409), and asks again', async () => {
    const s = new Server(draftFixture({ id: 'c4' }))
    s.onConflicts = (id, rev) => ({ status: 200, body: doraBlocked(id, rev) })
    install(s)
    await mount(ADAPTER)
    await settled(s, 1)
    await until(() => dora().disabled, 'the block')
    s.onConflicts = () => ({ status: 409, body: { error: 'rev', message: 'The draft moved on.', draft: s.draft } })
    s.draft = { ...s.draft, rev: 13 }
    await act(async () => { emitTopic('draft', { id: 'c4', rev: 13 }) })
    await until(() => draftStore.current()?.rev === 13, 'the newer draft')
    expect(dora().disabled).toBe(true) // (rev 12's answer stays until rev 13's comes)
    await settled(s, 2)
    await flush()
    expect(dora().disabled).toBe(false)
    expect(document.querySelector('.tf__why')).toBeNull()
    expect(document.querySelector('[role="alert"]')).toBeNull()
    // the next rev asks again
    s.onConflicts = (id, rev) => ({ status: 200, body: doraBlocked(id, rev) })
    s.draft = { ...s.draft, rev: 14 }
    await act(async () => { emitTopic('draft', { id: 'c4', rev: 14 }) })
    await settled(s, 3)
    await until(() => dora().disabled, 'the block for rev 14')
  })

  it('asks again after a pending answer (a model layout still being built) and blocks once it is settled', async () => {
    const s = new Server(draftFixture({ id: 'c4p' }))
    let asks = 0
    s.onConflicts = (id, rev) => {
      asks += 1
      return asks === 1
        ? { status: 200, body: { id, rev, conflicts: {}, option_conflicts: {}, pending: true } }
        : { status: 200, body: doraBlocked(id, rev) }
    }
    install(s)
    await mount(ADAPTER)
    await settled(s, 1)
    await flush()
    expect(dora().disabled).toBe(false) // (nothing blocked while pending)
    await advance(CONFLICTS_RETRY_MS[0] + 50)
    await until(() => dora().disabled, 'the settled block')
    expect(asks).toBe(2)
  })

  it('drops the last answer after CONFLICTS_HOLD_MS when the next rev never gets one', async () => {
    const s = new Server(draftFixture({ id: 'c4h' }))
    s.onConflicts = (id, rev) => ({ status: 200, body: doraBlocked(id, rev) })
    install(s)
    await mount(ADAPTER)
    await settled(s, 1)
    await until(() => dora().disabled, 'the block')
    s.onConflicts = () => new Promise<Reply>(() => {}) // (rev 21's answer never comes)
    s.draft = { ...s.draft, rev: 21 }
    await act(async () => { emitTopic('draft', { id: 'c4h', rev: 21 }) })
    await until(() => draftStore.current()?.rev === 21, 'the newer draft')
    expect(dora().disabled).toBe(true) // (held while it loads)
    await advance(CONFLICTS_HOLD_MS + 100)
    await flush()
    expect(dora().disabled).toBe(false)
  })

  it('blocks nothing when the answer is empty, when the request fails, or when the server has no such route', async () => {
    const empty = new Server(draftFixture({ id: 'c5' }))
    install(empty)
    await mount(ADAPTER)
    await settled(empty, 1)
    expect(dora().disabled).toBe(false)
    expect(document.querySelector('.tf__why')).toBeNull()
    await act(async () => { root!.unmount() })
    root = null
    host?.remove()

    const broken = new Server(draftFixture({ id: 'c5b' }))
    broken.onConflicts = () => ({ status: 500, body: { error: 'x', message: 'boom' } })
    install(broken)
    forgetFetched()
    await mount(ADAPTER)
    await settled(broken, 1)
    expect(dora().disabled).toBe(false)
    await act(async () => { root!.unmount() })
    root = null
    host?.remove()

    const none = new Server(draftFixture({ id: 'c5c' }))
    none.onConflicts = () => ({ status: 404, body: { error: 'not_found', message: 'not found' } })
    install(none)
    forgetFetched()
    await mount(ADAPTER)
    await settled(none, 1)
    expect(dora().disabled).toBe(false)
    none.draft = { ...none.draft, rev: 13 }
    await act(async () => { emitTopic('draft', { id: 'c5c', rev: 13 }) })
    await until(() => draftStore.current()?.rev === 13, 'the newer draft')
    await advance(1000)
    expect(none.conflictGets).toHaveLength(1) // (a server without the route is not asked again)
  })
})

describe('a switch that cannot be turned on now', () => {
  async function blockedPage(id = 'sw1', draft?: Draft): Promise<Server> {
    const s = new Server(draft ?? draftFixture({ id }))
    s.onConflicts = (i, r) => ({ status: 200, body: doraBlocked(i, r) })
    install(s)
    await mount(ADAPTER)
    await settled(s, 1)
    await until(() => dora().disabled, 'the block')
    return s
  }

  it('is greyed out, dimmed like the page\'s other disabled rows, with the reason printed under it', async () => {
    const s = await blockedPage()
    const row = q('[data-key="dora"]')
    expect(dora().disabled).toBe(true)
    expect(dora().getAttribute('aria-disabled')).toBe('true')
    expect(dora().getAttribute('aria-checked')).toBe('false')
    expect(row.classList.contains('tf--off')).toBe(true)
    const why = row.querySelector('.tf__why')!
    expect(why.textContent).toBe('Not with Adapter type LoRA. Pick another adapter type first.')
    expect(why.getAttribute('title')).toBe('why: Not with Adapter type LoRA. Pick another adapter type first.')
    // the control is described by the reason (a screen reader reads it with the switch)
    expect(dora().getAttribute('aria-describedby')).toContain(row.querySelector('.tf__whys')!.id)
    // it cannot be clicked: nothing is sent
    await click(dora())
    await flush()
    expect(s.patches).toHaveLength(0)
  })

  it('has the name of the setting that causes it as a button that goes there', async () => {
    localStorage.setItem(VIEW_KEY, 'all') // (the page is in All settings already, as it is when a jump has a card to open)
    await blockedPage('sw2')
    const jump = q<HTMLButtonElement>('[data-key="dora"] .tf__jump')
    expect(jump.textContent).toBe('Adapter type')
    await click(jump)
    await until(() => q('[data-key="network_type"]').contains(document.activeElement), 'the focus on the setting that blocks')
    expect(q('[data-key="network_type"]').classList.contains('tf--found')).toBe(true)
  })

  it('is never greyed out while it is on, whatever the answer says', async () => {
    const on = draftFixture({ id: 'sw3' })
    on.values = { ...on.values, dora: true }
    const s = new Server(on)
    s.onConflicts = (i, r) => ({ status: 200, body: doraBlocked(i, r) })
    install(s)
    await mount(ADAPTER)
    await settled(s, 1)
    await flush()
    expect(dora().getAttribute('aria-checked')).toBe('true')
    expect(dora().disabled).toBe(false)
    expect(q('[data-key="dora"]').classList.contains('tf--off')).toBe(false)
    expect(document.querySelector('.tf__why')).toBeNull()
  })

  it('does not block what the answer does not name', async () => {
    await blockedPage('sw4')
    expect(q<HTMLSelectElement>('[data-key="network_type"] select').disabled).toBe(false)
    expect(q('[data-key="network_type"]').classList.contains('tf--off')).toBe(false)
    expect(q<HTMLInputElement>('[aria-label="Rank"]').disabled).toBe(false)
    expect(document.querySelectorAll('.tf__why')).toHaveLength(1)
  })

  it('says "Needs ..." for a setting that waits for another one, and keeps the reason without a jump when the setting is not on the page', async () => {
    const s = new Server(draftFixture({ id: 'sw5' }))
    s.onConflicts = (i, r) => ({
      status: 200,
      body: answer(i, r, { dora: { kind: 'needs', by: 'not_on_this_page', by_label: 'Mystery switch', text: 'Needs Mystery switch. Turn that on first.', why: 'x' } })
    })
    install(s)
    await mount(ADAPTER)
    await settled(s, 1)
    await until(() => dora().disabled, 'the block')
    expect(q('[data-key="dora"] .tf__why').textContent).toBe('Needs Mystery switch. Turn that on first.')
    expect(document.querySelector('[data-key="dora"] .tf__jump')).toBeNull()
  })
})

describe('choices of a select that cannot be picked now', () => {
  const five = (id: string): Draft => {
    const d = draftFixture({ id })
    d.fields = { ...d.fields, network_type: { options: [['lora', 'LoRA'], ['lokr', 'LoKr'], ['loha', 'LoHa'], ['oft', 'OFT'], ['boft', 'BOFT']] } }
    return d
  }
  const opt = (value: string, _label: string): Member & { value: unknown } => ({ ...member('dora', 'DoRA', 'Not with DoRA. Turn that off first.'), value })

  it('are disabled in the list and say so, with one visible line each', async () => {
    const s = new Server(five('o1'))
    s.onConflicts = (i, r) => ({ status: 200, body: answer(i, r, {}, { network_type: [opt('lokr', 'LoKr')] }) })
    install(s)
    await mount(ADAPTER)
    await settled(s, 1)
    await until(() => [...select().options].some((o) => o.disabled), 'the disabled option')
    const opts = [...select().options]
    expect(opts.map((o) => o.textContent)).toEqual(['LoRA', 'LoKr (not available)', 'LoHa', 'OFT', 'BOFT'])
    expect(opts.map((o) => o.disabled)).toEqual([false, true, false, false, false])
    expect(select().disabled).toBe(false)
    const lines = [...q('[data-key="network_type"]').querySelectorAll('.tf__why')]
    expect(lines.map((l) => l.textContent)).toEqual(['Not available now: LoKr — Not with DoRA. Turn that off first.'])
    // the cause is a way to it
    expect(lines[0].querySelector('.tf__jump')?.textContent).toBe('DoRA')
    expect(select().getAttribute('aria-describedby')).toContain(q('[data-key="network_type"] .tf__whys').id)
    // the row itself is not dimmed: the choices that are left can be picked
    expect(q('[data-key="network_type"]').classList.contains('tf--off')).toBe(false)
  })

  it('print three lines at most and then "and N more"', async () => {
    const s = new Server(five('o2'))
    s.onConflicts = (i, r) => ({ status: 200, body: answer(i, r, {}, { network_type: [opt('lokr', 'LoKr'), opt('loha', 'LoHa'), opt('oft', 'OFT'), opt('boft', 'BOFT')] }) })
    install(s)
    await mount(ADAPTER)
    await settled(s, 1)
    await until(() => q('[data-key="network_type"]').querySelector('.tf__why') != null, 'the lines')
    const lines = [...q('[data-key="network_type"]').querySelectorAll('.tf__why')].map((l) => l.textContent)
    expect(lines).toHaveLength(4)
    expect(lines.slice(0, 3).every((t) => t?.startsWith('Not available now: '))).toBe(true)
    expect(lines[3]).toBe('and 1 more')
    expect([...select().options].filter((o) => o.disabled)).toHaveLength(4)
  })

  it('never disable the chosen one, and a choice that is not in the list is left alone', async () => {
    const s = new Server(five('o3'))
    s.onConflicts = (i, r) => ({ status: 200, body: answer(i, r, {}, { network_type: [opt('lora', 'LoRA'), opt('nope', 'Nothing')] }) })
    install(s)
    await mount(ADAPTER)
    await settled(s, 1)
    await flush()
    expect([...select().options].some((o) => o.disabled)).toBe(false)
    expect(document.querySelector('[data-key="network_type"] .tf__why')).toBeNull()
  })

  it('are skipped by the arrows of a radio group, which cannot pick them either', async () => {
    const s = new Server(five('o4'))
    s.schema = { ...s.schema, controls: { ...s.schema.controls, network_type: { kind: 'radio', label: 'Adapter type' } } }
    s.onConflicts = (i, r) => ({ status: 200, body: answer(i, r, {}, { network_type: [opt('lokr', 'LoKr')] }) })
    install(s)
    await mount(ADAPTER, '[role="radiogroup"]')
    await settled(s, 1)
    const radios = () => [...document.querySelectorAll<HTMLButtonElement>('[data-key="network_type"] [role="radio"]')]
    await until(() => radios().some((r) => r.disabled), 'the disabled choice')
    expect(radios().map((r) => r.textContent)).toEqual(['LoRA', 'LoKr (not available)', 'LoHa', 'OFT', 'BOFT'])
    expect(radios().map((r) => r.disabled)).toEqual([false, true, false, false, false])
    const lines = [...q('[data-key="network_type"]').querySelectorAll('.tf__why')].map((l) => l.textContent)
    expect(lines).toEqual(['Not available now: LoKr — Not with DoRA. Turn that off first.'])
    await act(async () => { radios()[0].focus() })
    await act(async () => { radios()[0].dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true })) })
    await until(() => s.patches.length > 0, 'the PATCH')
    expect(s.patches[0]).toMatchObject({ set: { network_type: 'loha' } }) // (LoKr was skipped)
  })
})

describe('an owner switch on a folded group line', () => {
  const answerFor = (id: string, rev: number) => answer(id, rev, { element_boost: member('reward_steps', 'Reward steps', 'Not with Reward steps. Turn that off first.') })

  async function boostPage(id: string, on = false): Promise<Server> {
    const d = draftFixture({ id })
    d.values = { ...d.values, element_boost: on }
    const s = new Server(d)
    s.onConflicts = (i, r) => ({ status: 200, body: answerFor(i, r) })
    install(s)
    await mount(REGIONS, '.tbk')
    await settled(s, 1)
    return s
  }

  it('is disabled with the reason on the head line, and does not count as needing a fix', async () => {
    await boostPage('b1')
    const head = blockBtn('Element boost').closest('.tbk__head') as HTMLElement
    const sw = head.querySelector<HTMLButtonElement>('[role="switch"]')!
    await until(() => sw.disabled, 'the owner switch to be off')
    const block = head.closest('.tbk') as HTMLElement
    expect(block.getAttribute('data-blocked')).toBe('true')
    const why = block.querySelector('.tbk__notes .tf__why')!
    expect(why.textContent).toBe('Not with Reward steps. Turn that off first.')
    expect(blockBtn('Element boost').textContent).not.toContain('Needs fixing')
    expect(sw.getAttribute('aria-describedby')).toContain(block.querySelector('.tf__whys')!.id)
    // the line can still be opened and folded (it only says to turn the switch on)
    await click(blockBtn('Element boost'))
    expect(blockBtn('Element boost').getAttribute('aria-expanded')).toBe('true')
    expect(q('.tbk__empty').textContent).toBe('Turn on Element boost to use these settings.')
  })

  it('goes to the setting that blocks it, in another card, and opens the folded block that holds it', async () => {
    localStorage.setItem(VIEW_KEY, 'all')
    await boostPage('b2')
    const jump = q<HTMLButtonElement>('.tbk__notes .tf__jump')
    expect(jump.textContent).toBe('Reward steps')
    await click(jump)
    await until(() => location.search.includes('controller'), 'the Controller card to open')
    await until(() => blockBtn('Reward stage')?.getAttribute('aria-expanded') === 'true', 'the folded block to open')
    await until(() => q('[data-key="reward_steps"]').contains(document.activeElement), 'the focus')
  })

  it('stays on when it is on, even if the answer names it', async () => {
    await boostPage('b3', true)
    const sw = (blockBtn('Element boost').closest('.tbk__head') as HTMLElement).querySelector<HTMLButtonElement>('[role="switch"]')!
    expect(sw.getAttribute('aria-checked')).toBe('true')
    expect(sw.disabled).toBe(false)
    expect(document.querySelector('.tbk[data-blocked]')).toBeNull()
    expect(document.querySelector('.tbk__notes .tf__why')).toBeNull()
  })
})

describe('the answer\'s rules (conflictsModel)', () => {
  const raw = {
    id: 'm', rev: 3,
    conflicts: { a: { kind: 'needs', by: 'b', by_label: 'B (the second)', text: 'Needs B. Turn that on first.', why: 'w' }, bad: { text: '' }, worse: 7 },
    option_conflicts: { s: [{ value: 'x', kind: 'not_with', by: 'c', by_label: 'C', text: 'Not with C.', why: 'w' }, { kind: 'not_with', text: 't' }], t: 'nope' }
  }

  it('reads what is well formed and nothing else, and only for its own id and rev', () => {
    expect(parseConflicts(raw, 'm', 4)).toBeNull()
    expect(parseConflicts(raw, 'n', 3)).toBeNull()
    expect(parseConflicts(null, 'm', 3)).toBeNull()
    const c = parseConflicts(raw, 'm', 3)!
    expect(Object.keys(c.conflicts)).toEqual(['a'])
    expect(c.conflicts.a.kind).toBe('needs')
    expect(c.options.s).toHaveLength(1) // (a member with no value is no choice)
    expect(c.options.t).toBeUndefined()
  })

  it('blocks a switch that is off, never one that is on, and a choice that is listed and not chosen', () => {
    const c = parseConflicts(raw, 'm', 3)!
    expect(switchConflict(c, 'a', false)?.text).toBe('Needs B. Turn that on first.')
    expect(switchConflict(c, 'a', true)).toBeNull()
    expect(switchConflict(c, 'z', false)).toBeNull()
    expect(switchConflict(null, 'a', false)).toBeNull()
    const opts: [unknown, string][] = [['x', 'X'], ['y', 'Y']]
    expect(blockedOptions(c, 's', opts, 'y')).toHaveLength(1)
    expect(blockedOptions(c, 's', opts, 'x')).toHaveLength(0)
    expect(blockedOptions(c, 's', [['y', 'Y']], 'y')).toHaveLength(0)
    expect(blockedOptions(null, 's', opts, 'y')).toHaveLength(0)
  })

  it('cuts the reason around the name of the cause, hint after the label left out', () => {
    expect(splitReason({ kind: 'needs', by: 'b', by_label: 'B (the second)', text: 'Needs B. Turn that on first.', why: '' })).toEqual(['Needs ', 'B', '. Turn that on first.'])
    expect(splitReason({ kind: 'not_with', by: 'b', by_label: 'Zed', text: 'Nothing like it.', why: '' })).toEqual(['Nothing like it.', '', ''])
  })
})
