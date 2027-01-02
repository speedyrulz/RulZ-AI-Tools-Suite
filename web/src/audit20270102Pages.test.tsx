// @vitest-environment happy-dom
// The screens audit of 2 January 2027: the run page's Stop and save, the dataset page, Settings, Test LoRAs, a failed
// test, the search while the server does not answer, and the rent question.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { act, createElement, type ReactElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DatasetPage } from './DatasetPage'
import { forgetDatasetStores } from './datasetStore'
import { RentDialog } from './GpusRent'
import type { Offer } from './gpusModel'
import { forgetChoices } from './kept'
import { KeyRow } from './KeysSection'
import { RunPage } from './RunPage'
import { closeSearch, openSearch, SearchPalette } from './Search'
import { forgetSettingsKeep, SettingsPage } from './SettingsPage'
import { TestLorasPanel } from './TestLoras'
import { TestPage } from './TestPage'
import { resetTestStore } from './testStore'
import { forgetDatasetKeep, forgetLocal } from './useDatasets'
import { forgetRunsList } from './useRuns'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

type Reply = [number, unknown] | Promise<[number, unknown]>
let on: Record<string, (query: string) => Reply> = {}
let calls: string[] = []
let root: Root | null = null
const wait = (ms: number) => act(async () => { await new Promise((r) => setTimeout(r, ms)) })
async function show(el: ReactElement) {
  root = createRoot(document.body.appendChild(document.createElement('div')))
  await act(async () => { root!.render(el) })
  await wait(20)
}
const all = (sel: string) => [...document.querySelectorAll<HTMLElement>(sel)]
const button = (text: string, box: ParentNode = document) => [...box.querySelectorAll('button')].find((b) => b.textContent === text) as HTMLButtonElement
const press = async (b: HTMLElement) => { b.focus(); await act(async () => { b.click() }); await wait(20) }
const dialog = () => document.querySelector<HTMLElement>('[role="dialog"]')
const text = () => document.body.textContent ?? ''
async function set(el: HTMLElement, v: string) {
  const proto = el instanceof HTMLSelectElement ? HTMLSelectElement : el instanceof HTMLTextAreaElement ? HTMLTextAreaElement : HTMLInputElement
  await act(async () => {
    Object.getOwnPropertyDescriptor(proto.prototype, 'value')!.set!.call(el, v)
    el.dispatchEvent(new Event(el instanceof HTMLSelectElement ? 'change' : 'input', { bubbles: true }))
  })
}

beforeEach(() => {
  on = {}
  calls = []
  forgetRunsList(); forgetDatasetStores(); forgetDatasetKeep(); forgetLocal(); forgetChoices(); forgetSettingsKeep(); resetTestStore()
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const [path, query = ''] = String(url).split('?')
    const key = `${init?.method ?? 'GET'} ${path.replace('/api/v1', '')}`
    calls.push(key)
    const [status, body] = await (on[key]?.(query) ?? [404, { error: 'not_found', message: 'not found' }])
    return { ok: status < 400, status, text: async () => JSON.stringify(body), headers: new Headers() } as Response
  })
})
afterEach(async () => {
  await act(async () => { closeSearch(); root?.unmount() })
  root = null
  document.body.innerHTML = ''
  vi.unstubAllGlobals()
})

describe('Stop and save on the run page', () => {
  const RUN = 'history:a'
  const open = async (waiting: unknown[] = []) => {
    on['GET /runs'] = () => [200, { rev: '1', runs: [], queue: { paused: false, waiting, recent: [], after: null, autostop: null }, history: { folder: '', missing: false, moving: false } }]
    on['GET /runs/history%3Aa/status'] = () => [200, { id: RUN, canonical: RUN, kind: 'history', state: 'running', interrupted: false, where: { place: 'This PC', detail: '' }, files: true, status: null, record: { step: 3, probes: {}, config: {} }, activity: null, notes: {} }]
    history.replaceState(null, '', '/app/runs/history%3Aa/settings')
    await show(createElement(RunPage, { id: RUN, view: 'settings' }))
  }
  it('asks first, and only the second press stops the run; the focus stays on the button', async () => {
    let free: () => void = () => undefined
    on['POST /runs/history%3Aa/stop'] = () => new Promise((r) => { free = () => r([200, { message: 'Stop requested.' }]) })
    await open()
    const stop = button('Stop and save')
    await press(stop)
    expect(calls).not.toContain('POST /runs/history%3Aa/stop')
    expect(dialog()!.textContent).toContain('The trainer saves the LoRA after the current step, then ends the run.')
    expect(dialog()!.textContent).not.toContain('waiting run')
    expect(document.activeElement?.textContent).toBe('Keep running')
    await press(button('Stop and save', dialog()!))
    expect(calls.filter((c) => c === 'POST /runs/history%3Aa/stop')).toHaveLength(1)
    expect(dialog()).toBeNull()
    expect(stop.textContent).toBe('Stopping')
    expect(stop.getAttribute('aria-disabled')).toBe('true')
    expect(document.activeElement).toBe(stop)
    await press(stop)
    expect(dialog()).toBeNull()
    await act(async () => free())
  })
  it('says that the next waiting run starts when there is one', async () => {
    await open([{ id: 'queue:b', entry: 'b', job: 'b', label: '', position: 0 }])
    await press(button('Stop and save'))
    expect(dialog()!.textContent).toContain('The next waiting run then starts.')
  })
})

describe('the dataset page', () => {
  const pic = (name: string, caption: string) => ({ name, bytes: 1, caption: { file: `${name}.txt`, kind: 'txt', text: caption, stamp: 's' }, refs: { face: false, body: false }, look: null })
  const open = async (missing = 1, pics?: () => Reply) => {
    on['GET /datasets'] = () => [200, { root: 'D:/data', datasets: [{ id: 'd1', name: 'elena', path: 'D:/data/elena', source: 'folder', owned: true, deletable: true, network: false, exists: true, images: 2, captions: 1, videos: 0, thumbs: [], training: false, check: null, hf: null, in_use: null }] }]
    on['GET /datasets/d1/pictures'] = (q) => q.includes('show=no_caption') && pics ? pics() : [200, { total: 2, matching: q.includes('show=no_caption') ? missing : 2, offset: 0, pictures: [pic('a', 'a woman'), pic('b', ' ')], pairs: null, videos: 0, json_captions: false, family: 'flux' }]
    on['GET /datasets/d1/check'] = () => [200, { report: null, stale: false, findings: [], resolutions: null, near_dups: [], captions: { limit: null, repeated: [], too_long: [], common: [] } }]
    await show(createElement(DatasetPage, { id: 'd1' }))
  }
  it('a picture without a caption is not said to be saved and well', async () => {
    await open()
    expect(all('.ds-cap__state').map((e) => e.textContent)).toEqual(['Saved', 'No caption'])
  })
  it('Check counts the pictures without a caption and leads to them', async () => {
    await open()
    await press(button('Check'))
    expect(text()).not.toContain('No caption problems found.')
    expect(all('.ds-caps .ds-find__text').map((e) => e.textContent)).toEqual(['No caption: 1 picture.'])
    await press(button('Show 1 picture'))
    expect(all('.ds-filter [aria-pressed="true"]').map((e) => e.textContent)).toEqual(['No caption'])
  })
  it('Check says all is well only when every picture has one', async () => {
    await open(0)
    await press(button('Check'))
    expect(text()).toContain('No caption problems found.')
  })
  it('Check does not say all is well when the count failed', async () => {
    await open(0, () => [500, { error: 'x', message: 'no' }])
    await press(button('Check'))
    expect(text()).not.toContain('No caption problems found.')
    expect(text()).toContain('could not be counted')
  })
  it('a refused Delete dataset keeps the focus', async () => {
    on['POST /datasets/d1/delete'] = async () => { await new Promise((r) => setTimeout(r, 10)); return [409, { error: 'busy', message: 'In use.' }] }
    await open()
    const b = button('Delete dataset')
    b.focus()
    await act(async () => { b.click() })
    // (a button that is off for the wait loses the focus in a browser)
    expect([b.disabled, b.getAttribute('aria-disabled')]).toEqual([false, 'true'])
    await press(b)
    await wait(30)
    expect(calls.filter((c) => c === 'POST /datasets/d1/delete')).toHaveLength(1)
    expect(text()).toContain('In use.')
    expect(document.activeElement).toBe(b)
    expect(b.getAttribute('aria-disabled')).toBeNull()
  })
})

describe('Settings', () => {
  const open = async () => {
    on['GET /settings'] = () => [200, { local: true, history: { folder: 'E:/runs', missing: false, moving: false }, notify: { configured: false, channels: 0 }, after: { action: 'nothing', command: '' }, autostop: null, pc: { keep_awake: true, gpu_busy_warn_gb: 2, windows: true }, native_dialog: false }]
    on['PUT /settings/after'] = () => [200, {}]
    await show(createElement(SettingsPage))
  }
  const card = () => all('.st-card').find((c) => c.querySelector('h2')?.textContent === 'When the queue ends')!
  it('"Run a command" cannot be saved without a command', async () => {
    await open()
    await set(card().querySelector('select')!, 'command')
    expect(button('Save', card()).disabled).toBe(true)
    expect(card().textContent).toContain('Type the command first.')
    await set(card().querySelector('input')!, 'shutdown-lights.bat')
    expect(button('Save', card()).disabled).toBe(false)
    expect(card().textContent).not.toContain('Type the command first.')
  })
  it('a wrong number of GB says what is taken', async () => {
    await open()
    const box = all('.st-card input[inputmode="decimal"]')[0]
    expect(text()).not.toContain('A number from 0 to 64.')
    for (const v of ['-4', '', '999']) {
      await set(box, v)
      expect(text(), v).toContain('A number from 0 to 64.')
      expect(box.getAttribute('aria-invalid')).toBe('true')
    }
    await set(box, '4')
    expect(text()).not.toContain('A number from 0 to 64.')
    expect(button('Save the warning').disabled).toBe(false)
  })
  it('a key that is not set says so once', async () => {
    const row = (st: object) => show(createElement(KeyRow, { def: { id: 'hf', label: 'Hugging Face token' }, st: { from: null, local: true, ...st } as never, onChanged: () => undefined }))
    await row({ set: false, line: 'Hugging Face token: not set' })
    expect(text().match(/not set/gi)).toHaveLength(1)
    await row({ set: null, line: 'The Hugging Face token could not be read.' })
    expect(text()).toContain('could not be read')
  })
})

describe('LoRA tests', () => {
  it('the reason Start is off stands beside it, outside the part that scrolls', async () => {
    const f = { key: 'run:a::a', label: 'final', name: 'a', step: null, size: 1, unavailable: null }
    on['GET /tests/options'] = () => [200, { target: 'pc', targets: [{ id: 'pc', label: 'This PC' }], runs: [{ id: 'history:a', run_id: 'a', label: 'Run A', ok: true, reason: null, files: [f], default: f.key }], others: [], presets: [], trigger_found: false, defaults: { name: 'T', seeds: [1], strengths: [1], devices: [] }, gpus: [], live: null, contact: null, on_instance: false }]
    on['GET /tests'] = () => [200, { tests: [], live: null }]
    on['POST /tests/check'] = () => [200, { ok: false, target: 'pc', pictures: 1, estimate: '1 picture', refusal: 'Pick a GPU that no training job is using.', picks: [], driver: null, devices: [], live: null }]
    await show(createElement(TestLorasPanel, { runs: [{ id: 'history:a', name: 'Run A', slot: 1 }], step: 0, search: '', onClose: () => undefined }))
    await wait(1200)
    const foot = document.querySelector('.tl-foot')!
    expect(foot.textContent).toContain('Pick a GPU that no training job is using.')
    expect(document.querySelector('.tl-body')!.textContent).not.toContain('Pick a GPU')
    expect(document.getElementById(button('Start', foot).getAttribute('aria-describedby')!)!.textContent).toContain('Pick a GPU')
    await set(all('input[aria-label="Seeds"]')[0], 'x')
    expect(foot.querySelector('.cp-err')!.textContent).toBe(document.querySelector('.tl-two .cp-err')!.textContent)
  })
  it('a failed test shows its error as an error', async () => {
    on['GET /tests/pc/t1'] = () => [200, { id: 't1', where: 'pc', instance: null, url: '', name: 'T', created: null, state: 'failed', state_text: 'Failed', active: false, done: 0, total: 1, eta_text: '', current: null, error: 'Out of memory.', reason: null, can_stop: false, spec: { contestants: [], prompts: [], seeds: [1], strengths: [1], devices: [], pictures: 1 }, results: null, grid: { columns: [], rows: [] }, exports: { grid: [], scores: false, report: false } }]
    await show(createElement(TestPage, { where: 'pc', id: 't1' }))
    const e = all('[role="alert"]').find((x) => x.textContent === 'Out of memory.')!
    expect(e.className).toContain('gp-err')
    expect(e.querySelector('svg')).not.toBeNull()
  })
})

describe('words', () => {
  it('a search whose lists were never read does not say that nothing matches', async () => {
    await show(createElement(SearchPalette))
    await act(async () => openSearch())
    await wait(20)
    await set(all('.sr__input')[0], 'zzzz')
    expect(text()).not.toContain('Nothing matches that.')
    expect(text()).toContain('the runs')
    expect(text()).toContain('could not be read')
  })
  it('the rent question says once that it bills and once how long the credit lasts', async () => {
    const leave = 'Nothing stops this machine by itself, also when this PC is off: it bills until you stop it.'
    on['POST /vast/rent/preview'] = () => [200, { offer: {}, disk_gb: 200, price_per_hour: 0.9, per_day: 21.6, bid: null, min_bid: null, credit: 10, burn_per_hour: 0, hours_after: 9, warnings: [], ssh: 'on_account', templates: [], template: 'builtin', templates_error: null, intents: [], blocked: [], can_rent: true, local: true, billing_note: 'It keeps billing until you stop or destroy it.', no_timer_note: leave }]
    await show(createElement(RentDialog, { offer: { id: 1, gpu_name: 'RTX 5090', num_gpus: 1, type: 'ask', min_bid: null } as unknown as Offer, onChanged: () => undefined, onClose: () => undefined, onRented: () => undefined, onSearchAgain: () => undefined }))
    expect(text()).toContain(leave)
    expect(text().match(/until you stop/g)).toHaveLength(1)
    expect(text().match(/credit lasts/g)).toHaveLength(1)
  })
})

describe('the styles', () => {
  const css = (f: string) => readFileSync(join(__dirname, f), 'utf8')
  it("a dialog's buttons wrap, by one shared rule", () => {
    expect(css('runs.css')).toMatch(/^\.rz-dialog__foot \{ flex-wrap: wrap; \}/m)
    for (const f of ['datasets.css', 'gpus.css']) expect(css(f), f).not.toContain('.rz-dialog__foot')
  })
  it('a hidden header cannot leave the box a table scrolls in', () => {
    expect(css('runs.css')).toMatch(/^\.cv-tablewrap \{ position: relative; overflow-x: auto; \}/m)
  })
  it('the Keep radios and the watch tick box are 20 px and in the accent colour', () => {
    for (const [f, sel] of [['datasets.css', '.ds-dup__pic input'], ['gpus.css', '.gp-tick input']]) {
      const rule = css(f).split('\n').find((l) => l.startsWith(`${sel} {`)) ?? ''
      expect(rule).toContain('width: 20px')
      expect(rule).toContain('accent-color: var(--accent)')
    }
  })
})
