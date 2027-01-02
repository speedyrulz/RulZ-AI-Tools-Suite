// @vitest-environment happy-dom
// Pages driven through their real components with a fake server, one case per bug an audit of the new UI proved: an answer
// that comes after the person changed the question, text typed while a read is out, and choices that must not be lost.
import { act, createElement, type ReactElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { BlindChooser } from './BlindCompare'
import { AveragePanel } from './CompareAverage'
import { ExperimentSection } from './CompareExperiment'
import { ComparePage } from './ComparePage'
import { resetExtrasStore } from './extrasStore'
import { FilesView } from './FilesView'
import { SpendPanel } from './GpusMore'
import { RentPanel } from './GpusRent'
import { forgetChoices } from './kept'
import { CardSection } from './PickCard'
import { PicturesView } from './PicturesView'
import type { StatusAnswer } from './runTypes'
import { SettingsPage, forgetSettingsKeep } from './SettingsPage'
import { forgetCompareKeep } from './useCompare'
import { forgetGpuRoutes } from './useGpus'
import { forgetRunsList } from './useRuns'
import { useSends } from './useSends'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

interface Call { method: string; path: string; body: Record<string, unknown> }
type Reply = [number, unknown] | Error
type Handler = (c: Call) => Reply | Promise<Reply>

let calls: Call[] = []
let routes: Record<string, Handler> = {}
const on = (key: string, h: Handler | object) => { routes[key] = typeof h === 'function' ? (h as Handler) : () => [200, h] }
const sent = (method: string, path: string) => calls.filter((c) => c.method === method && c.path === path)
/** A reply that waits until `go` is called with it. */
const held = () => {
  let go: (r: Reply) => void = () => undefined
  const wait = new Promise<Reply>((r) => { go = r })
  return { wait, go: async (r: Reply) => { await act(async () => { go(r); await Promise.resolve() }); await flush() } }
}

const flush = () => act(async () => { for (let i = 0; i < 40; i++) await Promise.resolve() })
const advance = async (ms: number) => { await act(async () => { await vi.advanceTimersByTimeAsync(ms) }); await flush() }
let root: Root | null = null
let host: HTMLElement | null = null
async function mount(el: ReactElement): Promise<void> {
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(el) })
  await flush()
}
async function unmount(): Promise<void> {
  if (root) await act(async () => { root!.unmount() })
  root = null
  host?.remove()
  host = null
}

beforeEach(() => {
  calls = []
  routes = {}
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] })
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const c: Call = { method: init?.method ?? 'GET', path: decodeURIComponent(String(url).split('?')[0]), body: init?.body ? JSON.parse(String(init.body)) : {} }
    calls.push(c)
    const h = routes[`${c.method} ${c.path}`]
    const r = h ? await h(c) : ([404, { error: 'not_found', message: `no route ${c.method} ${c.path}` }] as Reply)
    if (r instanceof Error) throw r
    return { ok: r[0] < 400, status: r[0], text: async () => JSON.stringify(r[1]), headers: new Headers() } as Response
  })
})
afterEach(async () => {
  await unmount()
  forgetChoices()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

const q = <T extends Element>(sel: string): T => {
  const e = document.querySelector<T>(sel)
  if (!e) throw new Error(`nothing matches ${sel}`)
  return e
}
const text = () => document.body.textContent ?? ''
const click = async (el: Element) => { await act(async () => { el.dispatchEvent(new MouseEvent('click', { bubbles: true })) }); await flush() }
const typeIn = async (el: HTMLInputElement | HTMLSelectElement, value: string) => {
  const select = el instanceof HTMLSelectElement
  await act(async () => {
    Object.getOwnPropertyDescriptor(select ? HTMLSelectElement.prototype : HTMLInputElement.prototype, 'value')!.set!.call(el, value)
    el.dispatchEvent(new Event(select ? 'change' : 'input', { bubbles: true }))
  })
  await flush()
}
const button = (label: string): HTMLButtonElement => {
  const b = [...document.querySelectorAll<HTMLButtonElement>('button')].filter((x) => (x.textContent ?? '').trim().startsWith(label)).pop()
  if (!b) throw new Error(`no button "${label}"`)
  return b
}

const FILTERS = {
  groups: ['Price'], defaults: { price: [null, 0.5] }, saved: null, template: null, catalog: { gpus: [], countries: [], live: true },
  filters: [{ key: 'price', group: 'Price', label: 'Price per hour', kind: 'range', unit: '$', lo: 0, hi: 5, step: null, default: [null, 0.5], hint: '', options: [] }]
}
const offerRow = (id: number) => ({ id, gpu_name: 'RTX 4090', num_gpus: 1, dph_total: 0.4, disk_gb: 200, type: 'ask', can_rent: true, why_not: '', fit: null, recommended: false, favorite: false, within_margin: true })
const offers = (ids: number[], total: number) => ({ mode: 'all', total, offset: 0, offers: ids.map(offerRow), hidden: 0, not_fitting: 0, machines_error: null, filters: {}, template: null, margin: 0.15, needs: null })
const rentPanel = () => createElement(RentPanel, { local: true, intents: [], onChanged: () => undefined, onRented: () => undefined })
const highest = () => q<HTMLInputElement>('input[aria-label="Highest Price per hour"]')

describe('the filters of Rent GPUs', () => {
  beforeEach(() => {
    forgetGpuRoutes()
    on('GET /api/v1/vast/filters', FILTERS)
  })
  it('a price edited from 0.5 to 0.6 one key at a time stays 0.6: the point typed is not taken out of the box', async () => {
    on('POST /api/v1/vast/offers', offers([1], 1))
    await mount(rentPanel())
    expect(highest().value).toBe('0.5')
    await typeIn(highest(), '0.')
    await typeIn(highest(), `${highest().value}6`)
    expect(highest().value).toBe('0.6')
    await click(button('All offers'))
    expect(sent('POST', '/api/v1/vast/offers').pop()!.body.filters).toEqual({ price: [null, 0.6] })
    await click(button('Reset')) // a value set from outside is still drawn
    expect(highest().value).toBe('0.5')
  })
})

describe('Show more of Rent GPUs', () => {
  it('goes on with the search on the page, not with filters changed since and not searched yet', async () => {
    forgetGpuRoutes()
    on('GET /api/v1/vast/filters', FILTERS)
    on('POST /api/v1/vast/offers', (c) => [200, offers(c.body.offset ? [3] : [1, 2], 3)])
    await mount(rentPanel())
    await click(button('All offers'))
    await typeIn(highest(), '4')
    await click(button('Show more'))
    const last = sent('POST', '/api/v1/vast/offers').pop()!.body
    expect(last.offset).toBe(2)
    expect(last.filters).toEqual({ price: [null, 0.5] })
    await click(button('Search again'))
    expect(sent('POST', '/api/v1/vast/offers').pop()!.body.filters).toEqual({ price: [null, 4] })
  })
})

const settings = (after: Record<string, unknown> = {}) => ({
  local: true, native_dialog: true, history: { folder: 'D:/hist', missing: false, moving: false }, notify: { configured: false, channels: 0 },
  after: { action: 'nothing', command: '', counting: false, seconds_left: null, notice: '', ...after }, autostop: null
})
const planOf = (path: string) => ({ plan: { path, old: 'D:/hist', files: 3, bytes: 10, has_old: true, warnings: [] } })
const HISTORY = '/api/v1/settings/history'
const folderBox = () => q<HTMLInputElement>('input[placeholder="E:/runs/_history"]')

describe('the run records folder', () => {
  beforeEach(() => {
    forgetSettingsKeep()
    on('GET /api/v1/settings', settings())
  })
  it('a folder picked with Browse takes the plan of the other folder away, so Move never moves somewhere the plan does not say', async () => {
    on(`PUT ${HISTORY}`, (c) => [200, planOf(String(c.body.folder))])
    on('POST /api/v1/settings/pick-folder', { path: 'F:/two' })
    await mount(createElement(SettingsPage))
    await typeIn(folderBox(), 'E:/one')
    await click(button('Show the plan'))
    expect(text()).toContain('The new folder is E:/one')
    await click(button('Browse'))
    expect(folderBox().value).toBe('F:/two')
    expect(text()).not.toContain('The new folder is E:/one')
    expect(text()).not.toContain('Move the records there')
  })
  it('a plan that comes after the folder was changed is not shown', async () => {
    const late = held()
    on(`PUT ${HISTORY}`, () => late.wait)
    await mount(createElement(SettingsPage))
    await typeIn(folderBox(), 'E:/one')
    await click(button('Show the plan'))
    await typeIn(folderBox(), 'F:/two')
    await late.go([200, planOf('E:/one')])
    expect(text()).not.toContain('Move the records there')
  })
})

describe('the command run when the queue ends', () => {
  it('shows the saved command, and Save without a change keeps it', async () => {
    forgetSettingsKeep()
    on('GET /api/v1/settings', settings({ action: 'command', command: 'backup.bat' }))
    on('PUT /api/v1/settings/after', { ok: true })
    await mount(createElement(SettingsPage))
    expect(q<HTMLInputElement>('input[placeholder="The command to run"]').value).toBe('backup.bat')
    await click(button('Save'))
    expect(sent('PUT', '/api/v1/settings/after')[0].body).toEqual({ action: 'command', command: 'backup.bat' })
  })
})

describe('the This PC card', () => {
  const BOX = '[role="checkbox"][aria-label="Keep this PC awake while it works"]'
  const GB = '.st-card input[inputmode="decimal"]'
  const withPc = (pc: Record<string, unknown>, local = true) => ({ ...settings(), local, pc: { gpu_busy_warn_gb: 2.5, ...pc } })
  beforeEach(() => { forgetSettingsKeep() })
  it('shows the saved choice and saves the other one', async () => {
    let on_ = true
    on('GET /api/v1/settings', () => [200, withPc({ keep_awake: on_, windows: true })])
    on('PUT /api/v1/settings/pc', (c) => { on_ = Boolean(c.body.keep_awake); return [200, { ok: true, keep_awake: on_, windows: true }] })
    await mount(createElement(SettingsPage))
    expect(q(BOX).getAttribute('aria-checked')).toBe('true')
    expect(document.body.textContent).toContain('while Render on this PC is switched on')
    await click(q(BOX))
    expect(sent('PUT', '/api/v1/settings/pc')[0].body).toEqual({ keep_awake: false })
    expect(q(BOX).getAttribute('aria-checked')).toBe('false')
  })
  it('offers only the GPU warning when this computer is not Windows', async () => {
    on('GET /api/v1/settings', withPc({ keep_awake: true, windows: false }))
    await mount(createElement(SettingsPage))
    expect(document.querySelector(BOX)).toBeNull()
    expect(q<HTMLInputElement>(GB).value).toBe('2.5')
    expect(text()).not.toContain('go to sleep by itself')
  })
  it('saves the GB from which a GPU counts as in use, and 0 to switch the warning off', async () => {
    let gb = 2.5
    on('GET /api/v1/settings', () => [200, withPc({ keep_awake: true, gpu_busy_warn_gb: gb, windows: true })])
    on('PUT /api/v1/settings/pc', (c) => { gb = Number(c.body.gpu_busy_warn_gb); return [200, { ok: true, keep_awake: true, gpu_busy_warn_gb: gb, windows: true }] })
    await mount(createElement(SettingsPage))
    // nothing changed yet: off, but not `disabled`, which would take the focus from it after a save
    expect(button('Save the warning').getAttribute('aria-disabled')).toBe('true')
    await click(button('Save the warning'))
    expect(sent('PUT', '/api/v1/settings/pc')).toHaveLength(0)
    for (const bad of ['', '65']) {
      await typeIn(q<HTMLInputElement>(GB), bad)
      expect((button('Save the warning') as HTMLButtonElement).disabled).toBe(true)
    }
    await typeIn(q<HTMLInputElement>(GB), '0')
    await click(button('Save the warning'))
    expect(sent('PUT', '/api/v1/settings/pc')[0].body).toEqual({ gpu_busy_warn_gb: 0 })
    expect(q<HTMLInputElement>(GB).value).toBe('0')
  })
  const TEST_BOX = '[role="checkbox"][aria-label="Test the LoRAs when a run ends"]'
  it('switches the automatic test on, says what is skipped and how the last one went', async () => {
    let on_ = false
    const last = { note: 'Last run, a: Winner: the best save at strength 0.80 (combined 61.2).', state: 'done' }
    on('GET /api/v1/settings', () => [200, withPc({ keep_awake: true, windows: false, auto_test: on_, auto_test_last: last })])
    on('PUT /api/v1/settings/pc', (c) => { on_ = Boolean(c.body.auto_test); return [200, { ok: true }] })
    await mount(createElement(SettingsPage))
    expect(q(TEST_BOX).getAttribute('aria-checked')).toBe('false')
    expect(text()).toContain('Not tested: runs you stopped, failed runs, video, races, fine-tunes, LoRA Isolation')
    expect(text()).toContain(last.note)
    await click(q(TEST_BOX))
    expect(sent('PUT', '/api/v1/settings/pc')[0].body).toEqual({ auto_test: true })
    expect(q(TEST_BOX).getAttribute('aria-checked')).toBe('true')
  })
  it('has no automatic test on a vast.ai instance', async () => {
    on('GET /api/v1/settings', withPc({ keep_awake: true, windows: false, auto_test: null }))
    await mount(createElement(SettingsPage))
    expect(document.querySelector(TEST_BOX)).toBeNull()
  })
  it('changes nothing from another computer', async () => {
    on('GET /api/v1/settings', withPc({ keep_awake: true, windows: true }, false))
    await mount(createElement(SettingsPage))
    await click(q(BOX))
    expect(sent('PUT', '/api/v1/settings/pc')).toHaveLength(0)
  })
})

describe('a countdown that waits for a download', () => {
  it('says what it waits for, and can still be cancelled', async () => {
    forgetSettingsKeep()
    on('GET /api/v1/settings', settings({ action: 'sleep', counting: true, held: true }))
    on('POST /api/v1/settings/after/cancel', { ok: true })
    await mount(createElement(SettingsPage))
    expect(text()).toContain('Waiting for a download from vast.ai to finish. Then a new countdown starts: Sleep the PC.')
    expect(text()).not.toContain('in 0 s')
    await click(button('Cancel'))
    expect(sent('POST', '/api/v1/settings/after/cancel')).toHaveLength(1)
  })
})

describe('the alerts of Spend', () => {
  it('a budget being typed stays when the spending is read again with the same settings', async () => {
    forgetGpuRoutes()
    const answer = { periods: [], instances: [], runs: [], lines: [], billed: false, charges_error: null, settings: { daily_budget: 5, low_hours: 0 }, alerts_note: '' }
    on('GET /api/v1/vast/spend', () => [200, answer])
    on('GET /api/v1/vast/account', { available: true, local: true, intents: [] })
    await mount(createElement(SpendPanel, { acct: null, onAcct: () => undefined }))
    const box = () => q<HTMLInputElement>('section[aria-label="Alerts"] input')
    expect(box().value).toBe('5')
    await typeIn(box(), '12')
    await click(button("Read vast.ai's charges again"))
    expect(sent('GET', '/api/v1/vast/spend').length).toBeGreaterThan(1)
    expect(box().value).toBe('12')
  })
})

describe('Keep newest in Files', () => {
  it('a plan that comes after the number was changed is not shown: the button would move other files than it lists', async () => {
    const run = { id: 'history:a', canonical: 'history:a', kind: 'run', state: 'finished', interrupted: false, where: 'pc', files: true, status: null, record: null, activity: null, notes: {} } as unknown as StatusAnswer
    const late = held()
    on('GET /api/v1/runs/history:a/saved', { groups: [], states: [], zips: { loras: null, all: null }, comfyui: null })
    on('POST /api/v1/runs/history:a/trim', () => late.wait)
    await mount(createElement(FilesView, { answer: run, isLive: false }))
    await click(button('Show the plan'))
    await typeIn(q<HTMLInputElement>('.fv-keep'), '1')
    await late.go([200, { count: 2, summary: 'Would move 2 files.', files: ['a_1.safetensors', 'a_2.safetensors'], refused: null, keep: 3 }])
    expect(text()).not.toContain('Would move 2 files.')
    on('POST /api/v1/runs/history:a/trim', (c) => [200, { count: 4, summary: `Keeps ${String(c.body.keep)}.`, files: ['a_1.safetensors'], refused: null, keep: 1 }])
    await click(button('Show the plan'))
    expect(text()).toContain('Keeps 1.')
  })
})

describe('following a send to vast.ai', () => {
  const going = (text: string) => ({ available: true, local: true, runs_here: true, sends: [{ id: 's1', state: 'going', step: text, steps: [] }] })
  function Sends() {
    const s = useSends(true, true)
    return createElement('p', null, `${s.data?.sends[0]?.step ?? 'none'} ${s.error ?? ''}`)
  }
  it('goes on after a read that failed while a send is going', async () => {
    let n = 0
    on('GET /api/v1/sends', () => (++n === 2 ? new TypeError('Failed to fetch') : [200, going(n === 1 ? 'boot' : 'files')]))
    await mount(createElement(Sends))
    expect(text()).toContain('boot')
    await advance(2100)
    expect(n).toBe(2)
    await advance(20000)
    expect(text()).toContain('files')
  })
  it('does not ask again and again when nothing was going', async () => {
    let n = 0
    on('GET /api/v1/sends', () => { n++; return new TypeError('Failed to fetch') })
    await mount(createElement(Sends))
    await advance(20000)
    expect(n).toBe(1)
  })
})

vi.mock('./Chart', () => ({ Chart: () => null }))

describe('the step of Compare', () => {
  it('a step past the runs read so far is kept until every run is read', async () => {
    forgetCompareKeep()
    forgetRunsList()
    const status = (id: string, last: number) => ({ id, canonical: id, kind: 'history', state: 'finished', interrupted: false, where: '', files: true, status: null, record: { step: last, probes: { combined: [[100, 40], [last, 60]] }, config: {} }, activity: null, notes: {} })
    on('GET /api/v1/runs', { rev: '1', runs: [], queue: { paused: false, waiting: [], recent: [], after: null, autostop: null }, history: { folder: '', missing: false, moving: false } })
    for (const id of ['history:a', 'history:b']) {
      on(`GET /api/v1/runs/${id}/status`, status(id, id === 'history:a' ? 500 : 2000))
      on(`GET /api/v1/runs/${id}/pictures`, { rev: '', source: 'folder', samples: [], newest: [], probes: [] })
    }
    const slider = () => q<HTMLInputElement>('input[aria-label="Step to compare at"]')
    history.replaceState(null, '', '/app/compare?runs=history:a:0,history:b:1')
    await mount(createElement(ComparePage))
    await typeIn(slider(), '1500')
    expect(slider().value).toBe('1500')
    await unmount()

    forgetCompareKeep() // the answers are not kept any more: the runs are read again, the longer one last
    const late = held()
    on('GET /api/v1/runs/history:b/status', () => late.wait)
    await mount(createElement(ComparePage))
    await late.go([200, status('history:b', 2000)])
    expect(slider().value).toBe('1500')
  })
})

describe('the saved choices of an experiment', () => {
  it('a choice waiting for one experiment is still saved when another experiment is changed meanwhile', async () => {
    const choices = { metric: 'combined', start: 'half', how: 'mean', baseline_arm: '' }
    const exp = (name: string, ids: string[]) => ({ name, runs: 1, arms: [{ arm: 'x', runs: 1, finished: 1, ids }], choices })
    on('GET /api/v1/experiments', { experiments: [exp('one', ['history:a']), exp('two', ['history:b'])], choices_unreadable: false, metrics: ['combined', 'face'], hows: ['mean', 'best'] })
    const first = held()
    let n = 0
    on('PUT /api/v1/experiments/choices', () => (++n === 1 ? first.wait : [200, { moved_aside: null }]))
    await mount(createElement(ExperimentSection, { ids: ['history:a', 'history:b'] }))
    await typeIn(q<HTMLSelectElement>('select[aria-label="Experiment"]'), 'one')
    await typeIn(q<HTMLSelectElement>('select[aria-label="Metric"]'), 'face')
    await typeIn(q<HTMLSelectElement>('select[aria-label="Score"]'), 'best') // waits
    await typeIn(q<HTMLSelectElement>('select[aria-label="Experiment"]'), 'two')
    await typeIn(q<HTMLSelectElement>('select[aria-label="Metric"]'), 'face')
    await first.go([200, { moved_aside: null }])
    const saved = sent('PUT', '/api/v1/experiments/choices').map((c) => `${String(c.body.name)} ${String(c.body.metric)} ${String(c.body.how)}`)
    expect(saved).toEqual(['one face mean', 'one face best', 'two face mean'])
  })
})

describe('the model card form', () => {
  const card = (live = false) => ({
    file: 'a.safetensors', step: 300, files: [], defaults: { title: 'LoRA', repo_file: 'lora.safetensors', trigger_word: '', description: '', license_id: '', license_name: '', license_link: '', widget_prompt: '', include_scores: false, images: [] },
    licenses: [{ id: '', label: 'Not chosen' }], pictures: [], pictures_at_step: true, scores: null, card: { exists: false, ready: false }, job_name_warning: false, saved_login: false, live
  })
  const title = () => q<HTMLInputElement>('input[aria-label="Title"]')
  it('keeps what was typed when it is hidden and shown again', async () => {
    on('GET /api/v1/runs/history:a/card', () => [200, card()])
    await mount(createElement(CardSection, { id: 'history:a', file: 'a.safetensors' }))
    await click(button('Model card'))
    await typeIn(title(), 'My own title')
    await click(button('Hide the model card'))
    expect(document.querySelector('input[aria-label="Title"]')).toBeNull()
    await click(button('Model card'))
    expect(title().value).toBe('My own title')
  })
  it('a card opened while the run was running is read again when it is shown again', async () => {
    let live = true
    on('GET /api/v1/runs/history:a/card', () => [200, card(live)])
    await mount(createElement(CardSection, { id: 'history:a', file: 'a.safetensors' }))
    await click(button('Model card'))
    expect(text()).toContain('This run is running now')
    live = false
    await click(button('Hide the model card'))
    await click(button('Model card'))
    expect(text()).not.toContain('This run is running now')
  })
})

describe('Average after a lost reply', () => {
  it('shows the job that did start, also when an earlier finished one is still on the panel', async () => {
    resetExtrasStore()
    const f = (run: string, name: string) => ({ key: `${run}::${name}`, name, kind: 'final', step: null, expert: null, size: 1, modified: 1, url: '' })
    const run = (id: string, name: string) => ({ id, label: id, job: id, ok: true, reason: null, live: false, files: [f(id, name)], checkpoints: [] })
    const job = (id: string, state: string, message: string) => ({ id, kind: 'soup', run: 'history:a', state, message, started: 1, ended: null, seconds: null, error: null, result: state === 'done' ? { file: `${id}.safetensors`, url: '/x', saved: '/y', text: message, report: null } : null })
    on('GET /api/v1/compare/average/options', { runs: [run('history:a', 'a.safetensors'), run('history:b', 'b.safetensors')], busy: false, defaults: { rank: 32, strengths: '1.0', ema: { mode: 'power', sigma: 0.15, decay: 0.5, end_decay: null, rank: null } } })
    let list: unknown[] = []
    on('GET /api/v1/compare/average/jobs', () => [200, { busy: false, jobs: list }])
    on('GET /api/v1/compare/average/jobs/j1', { job: job('j1', 'done', 'The first one.') })
    on('GET /api/v1/compare/average/jobs/j2', { job: job('j2', 'running', 'Averaging the second one') })
    let n = 0
    on('POST /api/v1/compare/soup', () => {
      if (++n === 1) return [202, { job: 'j1' }]
      list = [job('j2', 'running', 'Averaging the second one')]
      return new TypeError('Failed to fetch')
    })
    const runs = [{ id: 'history:a', name: 'Run A', slot: 1 }, { id: 'history:b', name: 'Run B', slot: 2 }]
    await mount(createElement(AveragePanel, { runs, onClose: () => undefined, onPick: () => undefined, onTest: () => undefined }))
    const start = async () => { await click(q('[aria-label="Seed soup"] .rz-btn--primary, [aria-label="Seed soup"] .ex-go')); await click(q('.rz-dialog .rz-btn--primary')); await advance(1100) }
    await start()
    expect(text()).toContain('j1.safetensors')
    await start()
    expect(text()).toContain('may have started')
    expect(text()).toContain('Averaging the second one')
  })
})

describe('Blind compare cancelled while it starts', () => {
  it('does not open the blind view any more, and ends the session the server made', async () => {
    const steps = (id: string) => ({ id, ok: true, note: '', steps: [100, 200], default: 200 })
    on('GET /api/v1/compare/blind/options', { runs: [steps('history:a'), steps('history:b')] })
    const late = held()
    on('POST /api/v1/compare/blind', () => late.wait)
    const started = vi.fn()
    await mount(createElement(BlindChooser, { runs: [{ id: 'history:a', name: 'A' }, { id: 'history:b', name: 'B' }] as never, step: 200, onStart: started, onClose: () => undefined }))
    await click(button('Start'))
    expect(sent('POST', '/api/v1/compare/blind')).toHaveLength(1)
    await act(async () => { root!.render(null) }) // Cancel: the page takes the chooser away
    await late.go([200, { session: 's9', pairs: [] }])
    expect(started).not.toHaveBeenCalled()
    expect(sent('DELETE', '/api/v1/compare/blind/s9')).toHaveLength(1)
  })
})

describe('the newest sample files', () => {
  it('the picture open in the viewer stays when a newer file comes first in the list', async () => {
    const f = (name: string) => ({ name, url: `/f/${name}`, media: 'image', modified: 1, score: null })
    const data = (names: string[]) => ({ error: null, loaded: true, data: { rev: String(names.length), source: 'folder', probes: [], samples: [], newest: names.map(f) } }) as never
    const view = (names: string[]) => createElement(PicturesView, { pictures: data(names), state: 'running', sampleEvery: 100, id: 'history:a' })
    await mount(view(['b.png', 'a.png']))
    await click(q('button[aria-label="b.png"]'))
    expect(q('.rp-view__cap').textContent).toBe('b.png')
    await act(async () => { root!.render(view(['c.png', 'b.png', 'a.png'])) })
    await flush()
    expect(q('.rp-view__cap').textContent).toBe('b.png')
    await click(q('button[aria-label="Next picture"]'))
    expect(q('.rp-view__cap').textContent).toBe('a.png')
  })
})
