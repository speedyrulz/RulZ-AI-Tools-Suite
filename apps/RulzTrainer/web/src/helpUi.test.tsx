// @vitest-environment happy-dom
// Phase 7 through the real components with a fake server: the Help panel and its address, the (i) buttons, "What is this?",
// the Ctrl+K search (navigation only), the first-run guide and Settings > Keys.
import { act, createElement, Fragment, useRef } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { readFileSync } from 'node:fs'
import { Toasts } from './Toasts'
import { dismissNote } from './trainActions'
import { forgetRecipes } from './guideCalls'
import { VIEW_KEY } from './guideModel'
import { TrainPage } from './TrainPage'
import { draftStore, forgetFetched } from './trainData'
import { guidedDraftFixture, optionsFixture, summaryFixture } from './trainFixtures'
import { HelpPanel } from './HelpPanel'
import { closeHelp, forgetHelp, installHelpAddress, openHelp, openSetting, openTopic, resetHelp, useHelp, helpState } from './helpStore'
import { closeSearch, openSearch, SearchPalette, SearchPhoneButton, useSearchKey } from './Search'
import { FirstRun } from './FirstRun'
import { FIRST_RUN_KEY, closeFirstRun } from './firstRunModel'
import { KeysSection } from './KeysSection'
import { useTrainEpoch } from './settingJump'
import { navigate } from './nav'
import { guidedSchemaFixture } from './trainFixtures'

const held = vi.hoisted(() => ({ state: null as unknown }))
vi.mock('./store', async (orig) => ({ ...(await orig<typeof import('./store')>()), currentState: () => held.state }))
;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

interface Reply { status: number; body: unknown }

const TOPICS = [
  { id: 'lora', title: 'LoRA basics', group: 'Train', families: null, summary: 'What rank means' },
  { id: 'start', title: 'Welcome', group: 'Getting started', families: null, summary: 'First steps' }
]
const BODIES: Record<string, unknown> = {
  lora: { id: 'lora', title: 'LoRA basics', group: 'Train', markdown: '# LoRA basics\n\nSee [welcome](topic:start) and [rank](setting:lora_rank).\n\n<script>alert(1)</script> **x**', settings: ['lora_rank'] },
  start: { id: 'start', title: 'Welcome', group: 'Getting started', markdown: 'Hello there.', settings: [] }
}
const LONG: Record<string, unknown> = {
  lora_rank: { key: 'lora_rank', long: 'Rank is the size of the adapter.', topics: ['lora'] },
  dora: { key: 'dora', long: 'DoRA splits size and direction.', topics: [] },
  element_boost: { key: 'element_boost', long: 'Element boost text.', topics: [] },
  reward_lr: { key: 'reward_lr', long: 'The reward learning rate.', topics: [] }
}

class Server {
  patches = 0
  gets: string[] = []
  puts: { path: string; method: string; body: unknown }[] = []
  keys: Record<string, unknown> = {
    keys: {
      hf: { set: true, from: 'saved', line: 'Saved on this PC (hf_...abcd).', local: true },
      civitai: { set: false, from: null, line: 'Not set.', local: true },
      vast: { set: true, from: 'env', line: 'From VAST_API_KEY.', local: true }
    }
  }
  keyReply: Reply | null = null
  longText = true
  /** A setting-text request waits for its gate (a late answer). */
  gates: Record<string, Promise<void>> = {}
  schemaMod: (sc: ReturnType<typeof guidedSchemaFixture>) => void = () => undefined
  constructor(public draft: ReturnType<typeof guidedDraftFixture>) {}
  async handle(path: string, method: string, body: unknown): Promise<Reply> {
    if (method === 'PATCH') this.patches++
    if (method !== 'GET') {
      this.puts.push({ path, method, body })
      if (path.startsWith('/api/v1/settings/keys')) return this.keyReply ?? { status: 200, body: {} }
      return { status: 200, body: this.draft }
    }
    this.gets.push(path)
    if (path === '/api/v1/draft') return { status: 200, body: this.draft }
    if (path === '/api/v1/schema') {
      const sc = guidedSchemaFixture()
      this.schemaMod(sc)
      return { status: 200, body: sc }
    }
    if (path === '/api/v1/train/options') return { status: 200, body: optionsFixture }
    if (path === '/api/v1/draft/summary') return { status: 200, body: summaryFixture({ id: this.draft.id, rev: this.draft.rev, start: { can: true, why: '' }, queue: { can: true, why: '' }, issues: [], changes: [] }) }
    if (path === '/api/v1/help/topics') return { status: 200, body: { topics: TOPICS } }
    if (path === '/api/v1/help/index') return { status: 200, body: { topics: [{ id: 'lora', title: 'LoRA basics', summary: 'What rank means', headings: ['Rank'], words: 'adapter size' }] } }
    if (path.startsWith('/api/v1/help/topics/')) {
      const b = BODIES[decodeURIComponent(path.split('/').pop()!)]
      return b ? { status: 200, body: b } : { status: 404, body: { error: 'not_found', message: 'no' } }
    }
    if (path.startsWith('/api/v1/help/settings/')) {
      const k = decodeURIComponent(path.split('/').pop()!)
      await this.gates[k]
      const b = this.longText ? LONG[k] : null
      return b ? { status: 200, body: b } : { status: 404, body: { error: 'not_found', message: 'no' } }
    }
    if (path === '/api/v1/runs') return { status: 200, body: { rev: '1', runs: [{ id: 'history:a', label: 'Elena v4', name: 'elena_v4', job: 'elena_v4', model: 'Krea', adapter: 'lora', state: 'finished', experiment: null }], queue: {}, history: {} } }
    if (path === '/api/v1/settings/keys') return { status: 200, body: this.keys }
    if (path === '/api/v1/recipes') return { status: 200, body: { recipes: [] } }
    return { status: 404, body: { error: 'not_found', message: 'not found' } }
  }
}

function install(s: Server): void {
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const r = await s.handle(String(url).split('?')[0], init?.method ?? 'GET', init?.body ? JSON.parse(String(init.body)) : undefined)
    return { ok: r.status < 400, status: r.status, text: async () => JSON.stringify(r.body) } as Response
  })
}

const flush = () => act(async () => { for (let i = 0; i < 30; i++) await Promise.resolve() })
async function until(cond: () => boolean, what: string): Promise<void> {
  for (let i = 0; i < 1000; i++) {
    if (cond()) return
    await flush()
  }
  throw new Error(`timed out waiting for ${what}`)
}
const q = <T extends Element>(sel: string): T => {
  const e = document.querySelector<T>(sel)
  if (!e) throw new Error(`nothing matches ${sel}`)
  return e
}
const all = <T extends Element>(sel: string): T[] => Array.from(document.querySelectorAll<T>(sel))
const byText = (sel: string, text: string | RegExp): HTMLElement => {
  const e = all<HTMLElement>(sel).find((x) => (typeof text === 'string' ? x.textContent?.includes(text) : text.test(x.textContent ?? '')))
  if (!e) throw new Error(`no ${sel} with ${text}`)
  return e
}
const label = (text: string): HTMLElement => {
  const e = all<HTMLElement>('[aria-label]').find((x) => x.getAttribute('aria-label') === text)
  if (!e) throw new Error(`no element labelled ${text}`)
  return e
}
const click = async (el: Element) => { await act(async () => { el.dispatchEvent(new MouseEvent('click', { bubbles: true })) }); await flush() }
const key = async (el: Element | Document, k: string, extra: KeyboardEventInit = {}) => {
  await act(async () => { el.dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true, ...extra })) })
  await flush()
}
async function typeInto(el: HTMLInputElement, v: string) {
  await act(async () => {
    const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!
    set.call(el, v)
    el.dispatchEvent(new Event('input', { bubbles: true }))
  })
  await flush()
}

let root: Root | null = null
let host: HTMLElement | null = null
let ids = 0
let stopAddress: (() => void) | null = null

/** What App holds of phase 7: the Train page (restarted on a jump), the Help panel, the search. */
function Shell({ train = true }: { train?: boolean }) {
  const help = useHelp()
  const epoch = useTrainEpoch()
  const btn = useRef<HTMLButtonElement>(null)
  useSearchKey()
  return createElement(Fragment, null,
    createElement('button', { ref: btn, 'aria-label': 'Help' }),
    createElement(SearchPhoneButton),
    train ? createElement(TrainPage, { key: epoch }) : null,
    help.open ? createElement(HelpPanel, { returnFocus: btn }) : null,
    createElement(SearchPalette),
    createElement(Toasts))
}

async function mount(s: Server, path = '/app/train', el: ReturnType<typeof createElement> = createElement(Shell), ready = '.tf') {
  install(s)
  history.replaceState(null, '', path)
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(el) })
  if (ready) await until(() => document.querySelector(ready) != null, `the page (${ready})`)
}

const fresh = (guide = {}) => new Server(guidedDraftFixture({ id: `h${++ids}` }, guide))

beforeEach(() => {
  // a desktop window: beside the rail the Train page keeps its ticket column from 1240 px up (happy-dom starts at 1024)
  ;(window as unknown as { happyDOM: { setViewport(v: { width: number; height: number }): void } }).happyDOM.setViewport({ width: 1280, height: 800 })
  forgetFetched()
  forgetRecipes()
  dismissNote()
  resetHelp()
  closeSearch()
  closeFirstRun()
  localStorage.clear()
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] })
})

afterEach(async () => {
  closeSearch()
  stopAddress?.()
  stopAddress = null
  if (root) await act(async () => { root!.unmount() })
  root = null
  host?.remove()
  host = null
  await draftStore.settle()
  resetHelp()
  held.state = null
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

describe('the Help panel: the review fixes', () => {
  it('reads the draft again when the search opens, and before a jump decides what is hidden', async () => {
    const s = fresh({ set_up: true })
    await mount(s, '/app/train', createElement(Shell, { train: false }), '')
    await act(async () => { openSearch() })
    await typeInto(q<HTMLInputElement>('.sr__input'), 'reward learning')
    await until(() => document.querySelector('.sr__n') != null, 'the note')
    expect(q('.sr__n').textContent).toContain('shown when Reward steps is on')
    closeSearch()
    await flush()
    // another tab switched Reward steps on
    s.draft = { ...s.draft, rev: s.draft.rev + 1, values: { ...s.draft.values, reward_steps: 5 } }
    await act(async () => { openSearch() })
    await typeInto(q<HTMLInputElement>('.sr__input'), 'reward learning')
    await until(() => document.querySelector('.sr__opt') != null, 'the result')
    await until(() => document.querySelector('.sr__n') == null, 'the note gone')
  })

  it('makes a history entry for each step, so Back retraces the help views', async () => {
    await mount(fresh({ set_up: true }), '/app/train', createElement(Shell, { train: false }), '')
    stopAddress = installHelpAddress()
    const push = vi.spyOn(history, 'pushState')
    await act(async () => { openTopic('lora') })
    await act(async () => { openTopic('start') })
    expect(push.mock.calls.map((c) => c[2])).toEqual(['/app/train#help=lora', '/app/train#help=start'])
    // the browser's Back: the address says lora again; the panel follows and its own Back stack loses that step
    await act(async () => { history.replaceState(null, '', '/app/train#help=lora'); window.dispatchEvent(new PopStateEvent('popstate')) })
    expect(helpState()).toMatchObject({ open: true, view: { kind: 'topic', id: 'lora' }, stack: [] })
    await act(async () => { closeHelp() })
    expect(push.mock.calls[push.mock.calls.length - 1][2]).toBe('/app/train')
    push.mockRestore()
  })

  it('Ctrl+K: leaves an event another handler took, opens from a box and sends what is typed there first', async () => {
    await mount(fresh({ set_up: true }), '/app/train', createElement(Shell, { train: false }), '')
    const flushSpy = vi.spyOn(draftStore, 'flush')
    const taken = (e: Event) => e.preventDefault()
    document.addEventListener('keydown', taken, true)
    await key(document, 'k', { ctrlKey: true })
    document.removeEventListener('keydown', taken, true)
    expect(document.querySelector('.sr')).toBeNull()
    const box = document.createElement('input')
    document.body.appendChild(box)
    box.focus()
    await key(box, 'k', { ctrlKey: true })
    expect(document.querySelector('.sr')).not.toBeNull()
    expect(flushSpy).toHaveBeenCalled()
    box.remove()
    flushSpy.mockRestore()
  })

  it('gives the focus back to what opened the panel, or to the Help button when that is gone', async () => {
    localStorage.setItem(VIEW_KEY, 'all')
    await mount(fresh({ set_up: true }), '/app/train/adapter?open=type-and-size', undefined, '.tf[data-key="lora_rank"]')
    const info = label('About Rank')
    info.focus()
    await click(info)
    await until(() => document.querySelector('.rz-panel') != null, 'the panel')
    await click(label('Close help'))
    expect(document.activeElement).toBe(info)
    // the opener is gone: the Help button gets it
    const gone = document.createElement('button')
    document.body.appendChild(gone)
    gone.focus()
    await act(async () => { openTopic('lora') })
    gone.remove()
    await click(label('Close help'))
    expect(document.activeElement).toBe(label('Help'))
  })

  it('holds the focus inside the full-screen sheet on a phone', async () => {
    vi.stubGlobal('matchMedia', (query: string) => ({ matches: true, media: query, addEventListener: () => undefined, removeEventListener: () => undefined }))
    await mount(fresh({ set_up: true }), '/app/train', createElement(Shell, { train: false }), '')
    await act(async () => { openHelp() })
    await until(() => document.querySelector('.hp-topic') != null, 'the list')
    const tabbable = all<HTMLElement>('.rz-panel button, .rz-panel input')
    tabbable[tabbable.length - 1].focus()
    await key(document, 'Tab')
    expect(document.activeElement).toBe(tabbable[0])
    await key(document, 'Tab', { shiftKey: true })
    expect(document.activeElement).toBe(tabbable[tabbable.length - 1])
  })

  it('All settings on a phone scrolls the title, the switch and the search away with the settings', async () => {
    localStorage.setItem(VIEW_KEY, 'all')
    await mount(fresh({ set_up: true }), '/app/train', undefined, '.tp-head')
    // a desktop window: the head stays above the columns, which scroll on their own
    expect(document.querySelector('.tp > .tp-head')).not.toBeNull()
    expect(document.querySelector('.tp-cols .tp-head')).toBeNull()
    await act(async () => { root!.unmount() })
    host!.remove()
    vi.stubGlobal('matchMedia', (query: string) => ({ matches: true, media: query, addEventListener: () => undefined, removeEventListener: () => undefined }))
    await mount(fresh({ set_up: true }), '/app/train', undefined, '.tp-head')
    // a phone: the head is the first thing inside the part that scrolls
    expect(document.querySelector('.tp > .tp-head')).toBeNull()
    const cols = document.querySelector('.tp-cols--all')!
    expect(cols.firstElementChild?.classList.contains('tp-head')).toBe(true)
    expect(cols.querySelector('.tp-head .tp-find')).not.toBeNull()
    expect(document.querySelectorAll('.tp-head')).toHaveLength(1)
  })

  it('moves the focus to the title once it is drawn, with no timer', async () => {
    await mount(fresh({ set_up: true }), '/app/train', createElement(Shell, { train: false }), '')
    await act(async () => { openTopic('lora') })
    await until(() => document.querySelector('.hp-md a') != null, 'the topic')
    await click(byText('.hp-md a', 'welcome'))
    await until(() => document.activeElement?.classList.contains('hp-title') === true, 'the focus on the title')
    expect(document.activeElement?.textContent).toBe('Welcome')
  })

  it('"What is this?": the latest click wins, and a late answer after leaving is dropped', async () => {
    localStorage.setItem(VIEW_KEY, 'guided')
    const s = fresh({ set_up: true, extras_yes: true, extras_open: true, extras: { dora: { shown: true, on: false, off: false }, element_boost: { shown: true, on: false, off: false } } })
    let release!: () => void
    s.gates.dora = new Promise<void>((r) => { release = r })
    await mount(s, '/app/train', undefined, '.gv-extra')
    await click(byText('.gv-extra[data-extra="dora"] button', 'What is this?'))
    await click(byText('.gv-extra[data-extra="element_boost"] button', 'What is this?'))
    await until(() => helpState().open, 'the later answer')
    expect(helpState().view).toEqual({ kind: 'setting', key: 'element_boost' })
    release()
    await flush()
    expect(helpState().view).toEqual({ kind: 'setting', key: 'element_boost' })
    // leaving the page drops an answer that is still on its way
    closeHelp()
    forgetHelp()
    s.gates.dora = new Promise<void>((r) => { release = r })
    await click(byText('.gv-extra[data-extra="dora"] button', 'What is this?'))
    await act(async () => { root!.unmount() })
    root = null
    release()
    await flush()
    expect(helpState().open).toBe(false)
  })

  it('gives each control of a multi-control item its own (i)', async () => {
    localStorage.setItem(VIEW_KEY, 'all')
    const s = fresh({ set_up: true })
    s.schemaMod = (sc) => { sc.settings.find((x) => x.key === 'lora_alpha')!.form_keys = ['lora_alpha', 'lora_dropout'] }
    s.draft = { ...s.draft, values: { ...s.draft.values, lora_dropout: 0.1 } }
    await mount(s, '/app/train/adapter?open=type-and-size', undefined, '.tf[data-key="lora_alpha"]')
    expect(all('.tf[data-key="lora_alpha"] .tf__sub .hp-info')).toHaveLength(2)
    await click(label('About lora_dropout'))
    expect(helpState().view).toMatchObject({ kind: 'setting', key: 'lora_dropout' })
  })
})

describe('the Help panel', () => {
  it('lists the topics by group, filters them, opens one and goes back', async () => {
    await mount(fresh({ set_up: true }), '/app/train', createElement(Shell, { train: false }), '')
    await act(async () => { openHelp() })
    await until(() => document.querySelector('.hp-topic') != null, 'the topics')
    expect(all('.hp-group__h').map((h) => h.textContent)).toEqual(['Getting started', 'Train'])
    await typeInto(q<HTMLInputElement>('input[aria-label="Filter help topics"]'), 'rank')
    expect(all('.hp-topics .hp-topic__t').map((t) => t.textContent)).toEqual(['LoRA basics'])
    await click(byText('.hp-topics .hp-topic', 'LoRA basics'))
    await until(() => document.querySelector('.hp-title') != null, 'the topic')
    expect(q('.hp-title').textContent).toBe('LoRA basics')
    expect(location.hash).toBe('#help=lora')
    await click(label('Back'))
    expect(document.querySelector('.hp-topic')).not.toBeNull()
    expect(location.hash).toBe('#help')
    await click(label('Close help'))
    expect(document.querySelector('.rz-panel')).toBeNull()
    expect(location.hash).toBe('')
  })

  it('shows HTML in a text as text, follows topic and setting links, and keeps the way back', async () => {
    await mount(fresh({ set_up: true }), '/app/train', createElement(Shell, { train: false }), '')
    await act(async () => { openTopic('lora') })
    await until(() => document.querySelector('.hp-md') != null, 'the text')
    expect(document.querySelector('.hp-md script')).toBeNull()
    expect(q('.hp-md').textContent).toContain('<script>alert(1)</script>')
    await click(byText('.hp-md a', 'welcome'))
    await until(() => document.body.textContent!.includes('Hello there.'), 'the linked topic')
    expect(location.hash).toBe('#help=start')
    await click(label('Back'))
    await until(() => document.querySelector('.hp-md a') != null, 'the first topic again')
    await click(byText('.hp-md a', 'rank'))
    await until(() => document.body.textContent!.includes('Rank is the size of the adapter.'), 'the setting text')
    expect(location.hash).toBe('#help=setting%3Alora_rank')
    // the topics that read more, and the way to the setting
    expect(byText('.hp-chips button', 'LoRA basics')).toBeTruthy()
    expect(byText('button', 'Go to the setting')).toBeTruthy()
  })

  it('says so when a setting has no full text yet, and still offers its short hint', async () => {
    const s = fresh({ set_up: true })
    s.longText = false
    await mount(s, '/app/train', createElement(Shell, { train: false }), '')
    await act(async () => { openSetting('lora_rank') })
    await until(() => document.body.textContent!.includes('no full explanation'), 'the note')
    expect(document.body.textContent).toContain('hint of lora_rank')
  })

  it('shows the setting\'s short hint at the top, above the full text, where the Train page no longer prints it', async () => {
    const s = fresh({ set_up: true })
    await mount(s, '/app/train', createElement(Shell, { train: false }), '')
    await act(async () => { openSetting('lora_rank') })
    await until(() => document.body.textContent!.includes('Rank is the size of the adapter.'), 'the text')
    expect(q('.hp-hint').textContent).toBe('hint of lora_rank')
    expect(q('.hp-hint').compareDocumentPosition(q('.hp-md')) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(document.querySelectorAll('.hp-hint')).toHaveLength(1)
  })

  it('survives a reload (the hash) and a page change, but a plain address leaves it closed', async () => {
    history.replaceState(null, '', '/app/runs#help=lora')
    await mount(fresh(), '/app/runs#help=lora', createElement(Shell, { train: false }), '')
    stopAddress = installHelpAddress()
    await flush()
    expect(helpState()).toMatchObject({ open: true, view: { kind: 'topic', id: 'lora' } })
    await until(() => document.querySelector('.hp-title') != null, 'the topic')
    // a page change drops the hash from the address: the panel puts it back
    await act(async () => { navigate('/app/compare') })
    expect(location.pathname).toBe('/app/compare')
    expect(location.hash).toBe('#help=lora')
    expect(document.querySelector('.rz-panel')).not.toBeNull()
    // Back to a step with no hash closes it
    await act(async () => { history.replaceState(null, '', '/app/runs'); window.dispatchEvent(new PopStateEvent('popstate')) })
    expect(helpState().open).toBe(false)
  })

  it('has a full-screen sheet and a Help and a search button for a phone', () => {
    const css = readFileSync('src/help.css', 'utf8')
    const phone = css.slice(css.indexOf('@media (max-width: 699.98px)'))
    expect(phone).toMatch(/\.rz-panel\.hp-panel\s*\{[^}]*top: 0;[^}]*width: 100vw/)
    expect(phone).toMatch(/\.rz-phone-only\s*\{\s*display: inline-flex/)
    expect(readFileSync('src/Rail.tsx', 'utf8')).toContain('aria-label="Help topics"')
  })
})

describe('the (i) buttons', () => {
  it('opens the full text of a normal setting in All settings', async () => {
    localStorage.setItem(VIEW_KEY, 'all')
    await mount(fresh({ set_up: true }), '/app/train/adapter?open=type-and-size', undefined, '.tf[data-key="lora_rank"]')
    const btn = label('About Rank')
    expect(btn.tagName).toBe('BUTTON')
    await click(btn)
    await until(() => document.body.textContent!.includes('Rank is the size of the adapter.'), 'the text')
    expect(helpState().view).toEqual({ kind: 'setting', key: 'lora_rank' })
  })

  it('"What is this?" in Guided opens that same text, and keeps the old sheet when there is none', async () => {
    localStorage.setItem(VIEW_KEY, 'guided')
    const s = fresh({ set_up: true, extras_yes: true, extras_open: true })
    await mount(s, '/app/train', undefined, '.gv-extra')
    await click(byText('.gv-extra[data-extra="dora"] button', 'What is this?'))
    await until(() => document.body.textContent!.includes('DoRA splits size and direction.'), 'the panel text')
    expect(document.querySelector('.gv-what')).toBeNull()
    closeHelp()
    s.longText = false
    // the answer for dora is cached: ask for another extra key through a fresh store state
    const { forgetHelp } = await import('./helpStore')
    forgetHelp()
    await click(byText('.gv-extra[data-extra="dora"] button', 'What is this?'))
    await until(() => document.querySelector('.gv-what') != null, 'the old sheet')
  })

  it('a setting the draft hides: its text says where it is and why, and going there changes nothing', async () => {
    localStorage.setItem(VIEW_KEY, 'all')
    const s = fresh({ set_up: true })
    await mount(s, '/app/train/likeness?open=controller', undefined, '.tf')
    expect(document.querySelector('.tf[data-key="reward_lr"]')).toBeNull() // hidden: no control, so no (i) beside it
    await act(async () => { openSetting('reward_lr') })
    await until(() => document.body.textContent!.includes('The reward learning rate.'), 'the text')
    await until(() => document.querySelector('.hp-hidden') != null, 'the reason')
    expect(q('.hp-hidden').textContent).toContain('shown when Reward steps is on')
    await click(byText('button', 'Go to the setting'))
    expect(s.patches).toBe(0)
    expect(document.querySelector('.rz-panel')).toBeNull()
    expect(document.querySelector('.tf[data-key="reward_lr"]')).toBeNull()
  })
})

describe('the Ctrl+K search', () => {
  it('opens with Ctrl+K, groups results, and Escape closes it', async () => {
    await mount(fresh({ set_up: true }))
    await key(document, 'k', { ctrlKey: true })
    expect(document.querySelector('.sr')).not.toBeNull()
    const input = q<HTMLInputElement>('.sr__input')
    expect(document.activeElement).toBe(input)
    await typeInto(input, 'rank')
    await until(() => document.querySelector('.sr__group') != null, 'results')
    expect(all('.sr__gh').map((g) => g.textContent)).toContain('Settings')
    await typeInto(input, 'elena')
    await until(() => all('.sr__gh').some((g) => g.textContent === 'Runs'), 'the run')
    await typeInto(input, 'basics')
    await until(() => all('.sr__gh').some((g) => g.textContent === 'Help topics'), 'the topic')
    await key(input, 'Escape')
    expect(document.querySelector('.sr')).toBeNull()
  })

  it('a setting result goes to Train > All at that setting, open and focused (arrows and Enter)', async () => {
    localStorage.setItem(VIEW_KEY, 'guided')
    const s = fresh({ set_up: true })
    await mount(s, '/app/train', undefined, '.gv')
    await act(async () => { openSearch() })
    const input = q<HTMLInputElement>('.sr__input')
    await typeInto(input, 'rank')
    await until(() => all('.sr__opt').some((o) => o.textContent?.includes('Rank')), 'the setting')
    const opts = all('.sr__opt')
    expect(opts[0].getAttribute('aria-selected')).toBe('true')
    await key(input, 'ArrowDown')
    expect(all('.sr__opt')[1].getAttribute('aria-selected')).toBe('true')
    await key(input, 'ArrowUp')
    expect(all('.sr__opt')[0].getAttribute('aria-selected')).toBe('true')
    await key(input, 'Enter')
    await until(() => document.querySelector('.tf[data-key="lora_rank"]') != null, 'the setting on the page')
    expect(location.pathname + location.search).toBe('/app/train/adapter?open=type-and-size')
    expect(localStorage.getItem(VIEW_KEY)).toBe('all')
    await act(async () => { await vi.advanceTimersByTimeAsync(50) }) // happy-dom delivers mutations by timer
    await until(() => document.querySelector('.tf[data-key="lora_rank"]')!.contains(document.activeElement), `the focus (on ${document.activeElement?.outerHTML.slice(0, 80)})`)
    expect(s.patches).toBe(0)
  })

  it('a hidden setting: shows where it is and why, and does not change the draft', async () => {
    localStorage.setItem(VIEW_KEY, 'all')
    const s = fresh({ set_up: true })
    await mount(s, '/app/train', undefined, '.tf')
    await act(async () => { openSearch() })
    const input = q<HTMLInputElement>('.sr__input')
    await typeInto(input, 'reward learning')
    await until(() => document.querySelector('.sr__n') != null, 'the note')
    expect(q('.sr__n').textContent).toContain('shown when Reward steps is on')
    await key(input, 'Enter')
    await flush()
    expect(location.pathname).toBe('/app/train/likeness')
    expect(document.body.textContent).toContain('is in Likeness > Controller, but it is not shown now')
    expect(document.querySelector('.tf[data-key="reward_lr"]')).toBeNull()
    expect(s.patches).toBe(0)
  })

  it('a run opens its page, a topic opens the Help panel, a page navigates; nothing is started', async () => {
    const s = fresh({ set_up: true })
    await mount(s, '/app/train', undefined, '.tf')
    await act(async () => { openSearch() })
    await typeInto(q('.sr__input'), 'elena')
    await until(() => document.querySelector('.sr__opt') != null, 'the run')
    await click(q('.sr__opt'))
    expect(location.pathname).toBe('/app/runs/history%3Aa')
    expect(document.querySelector('.sr')).toBeNull()
    await act(async () => { openSearch() })
    await typeInto(q('.sr__input'), 'basics')
    await until(() => document.querySelector('.sr__opt') != null, 'the topic')
    await click(q('.sr__opt'))
    expect(helpState()).toMatchObject({ open: true, view: { kind: 'topic', id: 'lora' } })
    await act(async () => { openSearch() })
    await typeInto(q('.sr__input'), 'compare')
    await until(() => document.querySelector('.sr__opt') != null, 'the page')
    await click(q('.sr__opt'))
    expect(location.pathname).toBe('/app/compare')
    expect(s.puts.filter((p) => p.method !== 'GET' && p.method !== 'PATCH')).toEqual([])
    expect(s.patches).toBe(0)
  })

  it('a setting with no control opens its help text', async () => {
    await mount(fresh({ set_up: true }), '/app/train', createElement(Shell, { train: false }), '')
    await act(async () => { openSearch() })
    await typeInto(q('.sr__input'), 'no control')
    await until(() => document.querySelector('.sr__opt') != null, 'the setting')
    expect(q('.sr__n').textContent).toContain('help text')
    await key(q('.sr__input'), 'Enter')
    await flush()
    expect(helpState()).toMatchObject({ open: true, view: { kind: 'setting', key: 'no_control' } })
  })

  it('opens from the phone button', async () => {
    await mount(fresh({ set_up: true }), '/app/train', createElement(Shell, { train: false }), '')
    await click(label('Search'))
    expect(document.querySelector('.sr')).not.toBeNull()
  })
})

describe('the first-run guide', () => {
  const wrap = () => createElement(FirstRun, { theme: 'dark', onTheme: (t) => { localStorage.setItem('rulz.theme', t) } })

  it('starts with the look, then four steps, and is seen once when finished', async () => {
    await mount(fresh(), '/app/train', wrap(), '')
    expect(q('.rz-dialog__title').textContent).toBe('Choose a look')
    await click(byText('[role="radio"]', 'Light'))
    expect(localStorage.getItem('rulz.theme')).toBe('light')
    const titles: string[] = []
    for (let i = 0; i < 4; i++) {
      await click(byText('button', 'Next'))
      titles.push(q('.rz-dialog__title').textContent!)
    }
    expect(titles).toEqual(['The five places', 'Guided or All settings', 'Help and search', 'The classic UI'])
    expect(localStorage.getItem(FIRST_RUN_KEY)).toBeNull()
    await click(byText('button', 'Done'))
    expect(localStorage.getItem(FIRST_RUN_KEY)).toBe('1')
  })

  it('skips the look step when a look was chosen before (the classic marker), and Skip ends it', async () => {
    localStorage.setItem('rulz.theme', 'dark')
    await mount(fresh(), '/app/train', wrap(), '')
    expect(q('.rz-dialog__title').textContent).toBe('The five places')
    await click(byText('button', 'Skip'))
    expect(localStorage.getItem(FIRST_RUN_KEY)).toBe('1')
  })

  it('says where the places are, and draws Guided\'s three goals on the Guided step only', async () => {
    localStorage.setItem('rulz.theme', 'dark')
    await mount(fresh(), '/app/train', wrap(), '')
    // the places are in the rail (a phone has them along the bottom), not in tabs along the top
    expect(q('.fr__text').textContent).toContain('left rail')
    expect(q('.fr__text').textContent).not.toContain('tabs')
    expect(all('.fr__art')).toHaveLength(0)
    await click(byText('button', 'Next'))
    expect(q('.rz-dialog__title').textContent).toBe('Guided or All settings')
    // each picture carries its own name, so a screen reader hears three pictures and not three blanks
    const names = all('.fr__art svg[role="img"]').map((e) => e.getAttribute('aria-label'))
    expect(names).toHaveLength(3)
    expect(new Set(names).size).toBe(3)
    expect(names.every((n) => !!n && n.length > 8)).toBe(true)
    // and its name under it, for everyone
    expect(all('.fr__goal figcaption').map((e) => e.textContent)).toEqual(['A character or person', 'A style', 'An object'])
    await click(byText('button', 'Next'))
    expect(all('.fr__art')).toHaveLength(0)
  })
})

describe('Settings > Keys', () => {
  it('shows each key\'s status line and never a value', async () => {
    const s = fresh()
    await mount(s, '/app/settings', createElement(KeysSection), '.kd-row')
    await until(() => all('.kd-row').length === 3, 'the keys')
    expect(document.body.textContent).toContain('Saved on this PC (hf_...abcd).')
    expect(all<HTMLInputElement>('.kd-input').every((i) => i.type === 'password' && i.value === '')).toBe(true)
    // an environment key cannot be removed here, and says why
    const vast = q('.kd-row[aria-label="vast.ai API key"]')
    expect(byText('.kd-row[aria-label="vast.ai API key"] button', 'Remove').hasAttribute('disabled')).toBe(true)
    expect(vast.textContent).toContain('environment variable')
    // a key that is not set has nothing to remove
    expect(byText('.kd-row[aria-label="Civitai token"] button', 'Remove').hasAttribute('disabled')).toBe(true)
  })

  it('sets a token with a PUT body, empties the box, and shows no value', async () => {
    const s = fresh()
    await mount(s, '/app/settings', createElement(KeysSection), '.kd-row')
    await until(() => all('.kd-row').length === 3, 'the keys')
    const box = q<HTMLInputElement>('input[aria-label="New Civitai token"]')
    await typeInto(box, 'civ-secret-123')
    await click(byText('.kd-row[aria-label="Civitai token"] button', 'Set'))
    expect(s.puts).toEqual([{ path: '/api/v1/settings/keys/civitai', method: 'PUT', body: { token: 'civ-secret-123' } }])
    expect(q<HTMLInputElement>('input[aria-label="New Civitai token"]').value).toBe('')
    expect(document.body.textContent).not.toContain('civ-secret-123')
  })

  it('asks before Remove, with the warning, then sends the DELETE', async () => {
    const s = fresh()
    await mount(s, '/app/settings', createElement(KeysSection), '.kd-row')
    await until(() => all('.kd-row').length === 3, 'the keys')
    await click(byText('.kd-row[aria-label="Hugging Face token"] button', 'Remove'))
    expect(q('.rz-dialog').textContent).toContain('The other RulZ apps and the vast.ai / Hugging Face tools on this PC lose it too.')
    expect(s.puts).toEqual([])
    await click(byText('.rz-dialog button', 'Remove'))
    expect(s.puts).toEqual([{ path: '/api/v1/settings/keys/hf', method: 'DELETE', body: undefined }])
  })

  it('shows the server\'s message for 403 and 409, and greys the row off this PC', async () => {
    const s = fresh()
    await mount(s, '/app/settings', createElement(KeysSection), '.kd-row')
    await until(() => all('.kd-row').length === 3, 'the keys')
    s.keyReply = { status: 403, body: { error: 'local_only', message: 'Only from a browser on this PC.' } }
    await typeInto(q<HTMLInputElement>('input[aria-label="New Civitai token"]'), 'x')
    await click(byText('.kd-row[aria-label="Civitai token"] button', 'Set'))
    expect(q('.kd-row[aria-label="Civitai token"] [role="alert"]').textContent).toContain('Only from a browser on this PC.')
    s.keyReply = { status: 409, body: { error: 'from_env', message: 'The token comes from HF_TOKEN; remove it there.' } }
    await click(byText('.kd-row[aria-label="Hugging Face token"] button', 'Remove'))
    await click(byText('.rz-dialog button', 'Remove'))
    expect(q('.kd-row[aria-label="Hugging Face token"] [role="alert"]').textContent).toContain('comes from HF_TOKEN')
    await unmountAndRemount(s)
  })
})

async function unmountAndRemount(s: Server) {
  if (root) await act(async () => { root!.unmount() })
  host?.remove()
  s.keys = { keys: { hf: { set: true, from: 'saved', line: 'Saved.', local: false }, civitai: { set: false, from: null, line: 'Not set.', local: false }, vast: { set: false, from: null, line: 'Not set.', local: false } } }
  await mount(s, '/app/settings', createElement(KeysSection), '.kd-row')
  await until(() => all('.kd-row').length === 3, 'the keys')
  expect(all<HTMLInputElement>('.kd-input').every((i) => i.disabled)).toBe(true)
  expect(all('.kd-row button').every((b) => b.hasAttribute('disabled'))).toBe(true)
  expect(document.body.textContent).toContain('Only from a browser on this PC')
}
