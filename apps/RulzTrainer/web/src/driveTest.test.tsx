// @vitest-environment happy-dom
// Test LoRAs with LoRAs of Google Drive, through the real panel and Pick with a fake server: the group in the picker with
// its reasons, the start that is a job (progress, Cancel, how it ends, the start key, a reload) and Pick this file of a
// column whose LoRA came from Google Drive.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DRIVE_RETRY_MS, resetDriveStore } from './driveTestStore'
import { TestLorasPanel } from './TestLoras'
import { TestPage } from './TestPage'
import { TestPick } from './TestParts'
import { resetTestStore, savedForm } from './testStore'
import { driveOptionText, type CheckAnswer, type DriveLora, type DriveOptions, type DriveStartJob, type TestOptions, type TestView } from './testsModel'
import { forgetDownloads, forgetTestKeep } from './useTests'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const UID_A = '0123456789abcdef'
const UID_B = 'fedcba9876543210'
const lora = (uid: string, over: Partial<DriveLora> = {}): DriveLora => ({
  key: `drive:${uid}`, label: 'anna · 001000', name: 'anna_001000.safetensors', job: 'anna', size: 150 * 1024 ** 2, at: 1_780_000_000, ok: true, reason: null, note: null, ...over
})
const BAD = lora(UID_B, { label: 'old', name: 'old.safetensors', job: null, size: 2 * 1024 ** 2, ok: false, reason: 'It has no settings, so it cannot be tested.' })
const TWO: DriveOptions = { loras: [lora(UID_A, { note: 'Its text encoder is taken from the instance.' }), BAD], error: null, note: null }
const PC_NOTE = 'LoRAs in Google Drive are tested on an instance only: choose one under Run on.'

function optionsFor(target: string, drive: DriveOptions): TestOptions {
  const there = target !== 'pc'
  return {
    target, targets: [{ id: 'pc', label: 'This PC' }, { id: '4242', label: 'Instance 4242' }],
    runs: [{ id: 'history:a', run_id: 'a', label: 'Run A', ok: !there, reason: there ? 'Not on instance 4242.' : null, files: there ? [] : [{ key: 'run:a::a.safetensors', label: 'final', name: 'a.safetensors', step: null, size: 1024 ** 2, unavailable: null }], default: there ? null : 'run:a::a.safetensors' }],
    others: [], presets: [{ key: 'f', label: 'Face', kind: 'face', text: 'a face' }], trigger_found: true,
    defaults: { name: 'LoRA test', seeds: [1], strengths: [1], devices: ['cuda:0'] }, gpus: [{ id: 'cuda:0', label: 'GPU 0', busy: null }],
    live: null, contact: null, on_instance: false,
    drive: there ? drive : { loras: [], error: null, note: PC_NOTE }
  }
}

const CHECK: CheckAnswer = { ok: true, target: '4242', pictures: 4, estimate: '4 pictures', refusal: null, picks: [{ key: `drive:${UID_A}`, label: 'anna', reason: null, note: 'Its text encoder is taken from the instance.' }], driver: null, devices: ['cuda:0'], live: null }

const job = (over: Partial<DriveStartJob> = {}): DriveStartJob => ({
  id: 'job-1', state: 'fetching', cancelling: false, can_cancel: true, instance: '4242', name: 'LoRA test', pictures: 4, created: 1_780_000_000,
  bytes: 50 * 1024 ** 2, size: 150 * 1024 ** 2, frac: 0.3333, file: 'anna_001000.safetensors', file_number: 1, files: 1, note: null, error: null, message: null, test_id: null, url: null, ...over
})
const DONE: Partial<DriveStartJob> = { state: 'started', can_cancel: false, test_id: 't9', url: '/api/v1/tests/4242/t9', message: 'Started test t9 on instance 4242.' }
const accepted = (j: DriveStartJob, repeat = false) => ({ status: 202, body: { started: false, test_id: null, where: '4242', url: null, repeat, message: 'Instance 4242 fetches a LoRA from Google Drive; the test starts when that is done.', start: j } })

interface Reply { status: number; body: unknown }
class Server {
  calls: { method: string; path: string; body: Record<string, unknown> }[] = []
  drive: DriveOptions = TWO
  start: (n: number) => Reply | Error | Promise<Reply> = () => accepted(job())
  starts = 0
  job: () => Reply | Error = () => ({ status: 200, body: job() })
  running: Reply = { status: 200, body: { starts: [] } }
  cancel: () => Reply | Promise<Reply> = () => ({ status: 200, body: job({ cancelling: true, can_cancel: false }) })
  pick: Reply = { status: 404, body: { error: 'not_found', message: 'no' } }
  handle(url: string, method: string, body: Record<string, unknown>): Reply | Error | Promise<Reply> {
    const [path, query = ''] = url.split('?')
    this.calls.push({ method, path, body })
    if (path === '/api/v1/tests/options') return { status: 200, body: optionsFor(new URLSearchParams(query).get('target') ?? 'pc', this.drive) }
    if (path === '/api/v1/tests' && method === 'GET') return { status: 200, body: { tests: [], live: null } }
    if (path === '/api/v1/tests' && method === 'POST') return this.start(++this.starts)
    if (path === '/api/v1/tests/check') return { status: 200, body: CHECK }
    if (path === '/api/v1/tests/starts') return this.running
    if (path.endsWith('/cancel')) return this.cancel()
    if (path.startsWith('/api/v1/tests/starts/')) return this.job()
    if (path.includes('/pick/')) return this.pick
    return { status: 404, body: { error: 'not_found', message: 'not found' } }
  }
  posts(path: string) { return this.calls.filter((c) => c.method === 'POST' && c.path === path) }
  reads(path: string) { return this.calls.filter((c) => c.method === 'GET' && c.path === path) }
  keys() { return this.posts('/api/v1/tests').map((c) => c.body.start_key) }
}

function install(s: Server): void {
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const r = await s.handle(String(url), init?.method ?? 'GET', init?.body ? JSON.parse(String(init.body)) : {})
    if (r instanceof Error) throw r
    return { ok: r.status < 400, status: r.status, text: async () => JSON.stringify(r.body) } as Response
  })
}

const flush = () => act(async () => { for (let i = 0; i < 30; i++) await Promise.resolve() })
const advance = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms) })
async function until(cond: () => boolean, what: string): Promise<void> {
  for (let i = 0; i < 100; i++) {
    if (cond()) return
    await advance(100)
    await flush()
  }
  throw new Error(`timed out waiting for ${what}`)
}

let root: Root | null = null
let host: HTMLElement | null = null
let closed = 0
async function render(el: ReturnType<typeof createElement>): Promise<void> {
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
async function mount(s: Server): Promise<void> {
  install(s)
  history.replaceState(null, '', '/app/compare?runs=history%3Aa:1')
  await render(createElement(TestLorasPanel, { runs: [{ id: 'history:a', name: 'Run A', slot: 1 }], step: 500, search: '?runs=history%3Aa:1', onClose: () => { closed++ } }))
  await until(() => document.querySelector('select[aria-label="Run on"]') != null && /Files/.test(document.body.textContent ?? ''), 'the panel')
}

beforeEach(() => { vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] }); resetTestStore(); resetDriveStore(); forgetTestKeep(); forgetDownloads(); closed = 0 })
afterEach(async () => {
  await unmount()
  resetDriveStore()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

const q = <T extends Element>(sel: string): T => {
  const e = document.querySelector<T>(sel)
  if (!e) throw new Error(`nothing matches ${sel}`)
  return e
}
const text = () => document.body.textContent ?? ''
const button = (label: string) => [...document.querySelectorAll<HTMLButtonElement>('button')].find((b) => (b.textContent ?? '').trim() === label)
const startBtn = () => [...document.querySelectorAll<HTMLButtonElement>('.tl-foot > button')].find((b) => /Start/.test(b.textContent ?? ''))!
const click = async (el: Element) => { await act(async () => { el.dispatchEvent(new MouseEvent('click', { bubbles: true })) }); await flush() }
const select = async (el: HTMLSelectElement, value: string) => {
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value')!.set!.call(el, value)
    el.dispatchEvent(new Event('change', { bubbles: true }))
  })
  await flush()
}
/** The panel on instance 4242 with the Drive LoRA picked and checked: Start can be pressed. */
async function picked(s: Server): Promise<void> {
  await mount(s)
  await select(q<HTMLSelectElement>('select[aria-label="Run on"]'), '4242')
  await until(() => button('Add a LoRA from Google Drive') != null, 'the Drive group')
  await click(button('Add a LoRA from Google Drive')!)
  await until(() => !startBtn().disabled, 'the check')
}
const card = () => document.querySelector('[data-start]')

describe('the picker', () => {
  it('This PC: only the line about where LoRAs of Google Drive are tested', async () => {
    const s = new Server()
    await mount(s)
    expect(text()).toContain(PC_NOTE)
    expect(document.querySelector('[data-drive]')).toBeNull()
  })

  it('an instance: a group of its own; a row that cannot be tested says why and cannot be picked; nothing is picked by itself', async () => {
    const s = new Server()
    await mount(s)
    await select(q<HTMLSelectElement>('select[aria-label="Run on"]'), '4242')
    await until(() => document.querySelector('[data-drive]') != null, 'the group')
    expect(document.querySelector('select[aria-label="LoRA from Google Drive"]')).toBeNull()
    expect(q('ul[aria-label="LoRAs of Google Drive that cannot be tested"]').textContent).toBe('old: It has no settings, so it cannot be tested.')
    await click(button('Add a LoRA from Google Drive')!)
    const options = [...q<HTMLSelectElement>('select[aria-label="LoRA from Google Drive"]').options]
    expect(options.map((o) => [o.textContent, o.disabled])).toEqual([['anna · 001000, 150 MB', false], ['old, 2.0 MB (cannot be tested)', true]])
    expect(text()).toContain('Its text encoder is taken from the instance.')
    expect(button('Add another LoRA from Google Drive')!.disabled).toBe(true)
    expect(text()).toContain('Every LoRA of Google Drive that can be tested is in the test.')
    expect(text()).not.toContain(UID_A)
    await until(() => !startBtn().disabled, 'the check')
    expect((s.posts('/api/v1/tests/check').at(-1)!.body.draft as { picks: unknown }).picks).toEqual([{ key: `drive:${UID_A}` }])
  })

  it('an error: said, and none of them can be picked', async () => {
    const s = new Server()
    s.drive = { loras: [lora(UID_A, { ok: false, reason: 'Google Drive is not connected.' })], error: 'Google Drive is not connected.', note: null }
    await mount(s)
    await select(q<HTMLSelectElement>('select[aria-label="Run on"]'), '4242')
    await until(() => document.querySelector('[data-drive]') != null, 'the group')
    expect(q('[data-drive] [role="alert"]').textContent).toBe('Google Drive is not connected.')
    expect(button('Add a LoRA from Google Drive')!.disabled).toBe(true)
  })

  it('keeps a picked LoRA of Google Drive when the panel is closed and opened again', async () => {
    const s = new Server()
    await picked(s)
    await unmount()
    await mount(s)
    await until(() => document.querySelector('select[aria-label="LoRA from Google Drive"]') != null, 'the pick')
    expect(q<HTMLSelectElement>('select[aria-label="LoRA from Google Drive"]').value).toBe(`drive:${UID_A}`)
  })
})

describe('a start that fetches from Google Drive', () => {
  it('shows the progress, sends once on a double press, keeps Start off, and goes to the test when it has started', async () => {
    const s = new Server()
    await picked(s)
    await act(async () => {
      startBtn().dispatchEvent(new MouseEvent('click', { bubbles: true }))
      startBtn().dispatchEvent(new MouseEvent('click', { bubbles: true }))
    })
    await flush()
    expect(s.posts('/api/v1/tests')).toHaveLength(1)
    expect(text()).toContain('The instance is fetching a LoRA from Google Drive')
    expect(text()).toContain('50.0 MB of 150 MB · file 1 of 1: anna_001000.safetensors')
    expect(q('[role="progressbar"][aria-label="Google Drive download progress"]').getAttribute('aria-valuenow')).toBe('33')
    expect(startBtn().disabled).toBe(true)
    expect(text()).toContain('A test is already on its way to this instance')
    expect(location.pathname).toBe('/app/compare')
    s.job = () => ({ status: 200, body: job({ note: 'Google Drive is busy. Trying again in 30 seconds.' }) })
    await until(() => text().includes('Trying again in 30 seconds.'), 'the note')
    s.job = () => ({ status: 200, body: job(DONE) })
    await until(() => location.pathname === '/app/compare/test/4242/t9', 'the test')
    expect(closed).toBe(1)
    expect(savedForm()).toBeNull() // the start took the form
  })

  it('a panel in which another test is being set up is not left when the start has gone through', async () => {
    const s = new Server()
    await picked(s)
    await click(startBtn())
    const seeds = q<HTMLInputElement>('input[aria-label="Seeds"]')
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(seeds, '7, 8')
      seeds.dispatchEvent(new Event('input', { bubbles: true }))
    })
    s.job = () => ({ status: 200, body: job(DONE) })
    await until(() => card()?.getAttribute('data-start') === 'started', 'started')
    expect(location.pathname).toBe('/app/compare')
    expect(closed).toBe(0)
    expect(text()).toContain('Look at the test')
    expect(savedForm()).not.toBeNull()
  })

  it('Cancel is sent once, the card says cancelled, and the next press uses a new start key', async () => {
    const s = new Server()
    await picked(s)
    await click(startBtn())
    let release: (r: Reply) => void = () => undefined
    s.cancel = () => new Promise<Reply>((res) => { release = res })
    await act(async () => {
      button('Cancel')!.dispatchEvent(new MouseEvent('click', { bubbles: true }))
      button('Cancel')!.dispatchEvent(new MouseEvent('click', { bubbles: true }))
    })
    await flush()
    expect(s.posts('/api/v1/tests/starts/job-1/cancel').map((c) => c.body)).toEqual([{ confirm: true }])
    s.job = () => ({ status: 200, body: job({ state: 'cancelled', can_cancel: false }) })
    await act(async () => { release({ status: 200, body: job({ cancelling: true, can_cancel: false }) }) })
    await flush()
    expect(text()).toContain('It is being cancelled.')
    expect(button('Cancel')!.disabled).toBe(true)
    await until(() => card()?.getAttribute('data-start') === 'cancelled', 'cancelled')
    expect(text()).toContain('Cancelled: the test was not started.')
    s.start = () => accepted(job({ id: 'job-2' }))
    await until(() => !startBtn().disabled, 'Start again')
    await click(startBtn())
    expect(s.keys()).toHaveLength(2)
    expect(s.keys()[1]).not.toBe(s.keys()[0])
  })

  it('too late to cancel: the server says so; while it is being sent Cancel is off with the reason', async () => {
    const s = new Server()
    await picked(s)
    await click(startBtn())
    s.cancel = () => ({ status: 409, body: { error: 'too_late', message: 'It is too late to cancel this start: follow the test, and stop it there.' } })
    await click(button('Cancel')!)
    expect(text()).toContain('It is too late to cancel this start')
    s.job = () => ({ status: 200, body: job({ state: 'starting', can_cancel: false }) })
    await until(() => text().includes('Starting the test'), 'starting')
    expect(button('Cancel')!.disabled).toBe(true)
    expect(text()).toContain('it cannot be cancelled any more')
  })

  it('failed: the reason is shown and Start can be pressed again', async () => {
    const s = new Server()
    await picked(s)
    await click(startBtn())
    s.job = () => ({ status: 200, body: job({ state: 'failed', can_cancel: false, error: 'There is not enough disk on the instance.' }) })
    await until(() => card()?.getAttribute('data-start') === 'failed', 'failed')
    expect(text()).toContain('The test was not started')
    expect(text()).toContain('There is not enough disk on the instance.')
    expect(startBtn().disabled).toBe(false)
    await click(button('Dismiss')!)
    expect(card()).toBeNull()
  })

  it('unknown: the message is shown, and pressing again repeats the start key instead of starting a second test', async () => {
    const s = new Server()
    await picked(s)
    await click(startBtn())
    const unknown = job({ state: 'unknown', can_cancel: false, test_id: 't9', message: 'The test may have started: check it before starting again.' })
    s.job = () => ({ status: 200, body: unknown })
    s.start = () => accepted(unknown, true)
    await until(() => card()?.getAttribute('data-start') === 'unknown', 'unknown')
    expect(text()).toContain('The test may have started: check it before starting again.')
    await click(startBtn())
    expect(s.keys()).toHaveLength(2)
    expect(s.keys()[1]).toBe(s.keys()[0])
    expect(document.querySelectorAll('[data-start]')).toHaveLength(1)
    expect(location.pathname).toBe('/app/compare')
  })

  it('a lost answer: the same start key is sent again, and the job it made is followed', async () => {
    const s = new Server()
    s.start = (n) => (n === 1 ? new TypeError('Failed to fetch') : accepted(job(), true))
    await picked(s)
    await click(startBtn())
    expect(text()).toContain('may have started')
    await click(startBtn())
    expect(s.keys()[1]).toBe(s.keys()[0])
    expect(card()?.getAttribute('data-start')).toBe('fetching')
  })

  it('a refusal is shown and nothing is followed', async () => {
    const s = new Server()
    s.start = () => ({ status: 409, body: { error: 'not_started', message: 'Another test is on its way to instance 4242: wait until it has started, or cancel it.' } })
    await picked(s)
    await click(startBtn())
    expect(text()).toContain('Another test is on its way to instance 4242')
    expect(card()).toBeNull()
  })

  it('the panel can be closed meanwhile; the start is still followed and only said when it has started', async () => {
    const s = new Server()
    await picked(s)
    await click(startBtn())
    await click(q('button[aria-label="Close"]'))
    expect(closed).toBe(1)
    await unmount()
    s.job = () => ({ status: 200, body: job(DONE) })
    await advance(1100)
    await flush()
    expect(s.reads('/api/v1/tests/starts/job-1').length).toBeGreaterThan(0)
    expect(location.pathname).toBe('/app/compare') // the person is elsewhere: the page is not moved
    const read = s.reads('/api/v1/tests/starts/job-1').length
    await advance(5000)
    expect(s.reads('/api/v1/tests/starts/job-1')).toHaveLength(read)
  })

  it('after a reload a running start is picked up again, and an ended one is not', async () => {
    const s = new Server()
    s.running = { status: 200, body: { starts: [job(), job({ id: 'old', state: 'failed', instance: '7', error: 'x' })] } }
    await mount(s)
    await until(() => card() != null, 'the card')
    expect(document.querySelectorAll('[data-start]')).toHaveLength(1)
    s.job = () => ({ status: 200, body: job(DONE) })
    await until(() => location.pathname === '/app/compare/test/4242/t9', 'the test')
  })

  it('a start the Trainer no longer knows (404) is said and not asked about again; another failed read is tried again', async () => {
    const s = new Server()
    await picked(s)
    await click(startBtn())
    s.job = () => new TypeError('Failed to fetch')
    await until(() => text().includes('It could not be followed'), 'the failed read')
    s.job = () => ({ status: 404, body: { error: 'start', message: 'No such start (it ended long ago, or the Trainer restarted meanwhile).' } })
    await advance(DRIVE_RETRY_MS + 100)
    await flush()
    expect(text()).toContain('This start is not known any more')
    expect(text()).toContain('No such start')
    expect(button('Cancel')).toBeUndefined()
    const read = s.reads('/api/v1/tests/starts/job-1').length
    await advance(20_000)
    expect(s.reads('/api/v1/tests/starts/job-1')).toHaveLength(read)
  })
})

/** A finished test with one column whose contestant has no run: a LoRA of Google Drive looks like this in the view. */
function view(where: string, source?: 'drive'): TestView {
  const cell = { face: 70, body: 60, gold: null, combined: 66, img: '/img/a' }
  return {
    id: 't1', where, instance: where === 'pc' ? null : where, url: `/api/v1/tests/${where}/t1`, name: 'LoRA test', created: '2026-11-30T06:00:00Z', state: 'done', state_text: 'Done',
    active: false, done: 1, total: 1, eta_text: '', current: null, error: null, reason: null, can_stop: false,
    spec: { contestants: [{ id: 'c1', label: 'anna', kind: 'file', run_id: null, ...(source ? { source } : {}) }], prompts: [{ index: 0, text: 'a face', kind: 'face' }], seeds: [1], strengths: [1], devices: ['cuda:0'], pictures: 1 },
    results: { complete: true, scale: 'run', scale_note: null, best_strength: { c1: 1 }, winner: null, render: null },
    grid: { columns: [{ contestant: 'c1', label: 'anna', kind: 'file', strength: 1, face: 70, body: 60, gold: null, combined: 66, n: 1, winner: false, best: false }], rows: [{ prompt_index: 0, prompt: 'a face', kind: 'face', seed: 1, cells: [cell] }] },
    exports: { grid: [], scores: false, report: false }
  }
}

describe('the results page', () => {
  const page = async (where: string, source?: 'drive'): Promise<HTMLButtonElement> => {
    const s = new Server()
    const handle = s.handle.bind(s)
    s.handle = (url, method, body) => (url.split('?')[0] === `/api/v1/tests/${where}/t1` ? { status: 200, body: view(where, source) } : handle(url, method, body))
    install(s)
    history.replaceState(null, '', `/app/compare/test/${where}/t1`)
    await render(createElement(TestPage, { where, id: 't1' }))
    await until(() => document.querySelector('.tr-head button') != null, 'the grid')
    return q<HTMLButtonElement>('.tr-head button')
  }

  it('offers Pick on a column of an instance whose LoRA came from Google Drive, though it has no run', async () => {
    expect((await page('4242', 'drive')).disabled).toBe(false)
  })

  it('does not offer it for a loose file of an instance', async () => {
    expect((await page('4242')).disabled).toBe(true)
  })

  it('still does not offer it for a file of This PC that is from no run', async () => {
    expect((await page('pc')).disabled).toBe(true)
  })
})

describe('two LoRAs with one label', () => {
  it('are told apart by the day they were added', () => {
    const o: DriveOptions = { loras: [lora(UID_A), lora(UID_B, { at: 1_770_000_000 })], error: null, note: null }
    const [a, b] = o.loras.map((l) => driveOptionText(l, o))
    expect(a).toContain(', added ')
    expect(a).not.toBe(b)
  })
})

describe('Pick this file of a LoRA from Google Drive', () => {
  const info = { run_id: null, source: 'drive', file: 'anna_001000.safetensors', label: 'anna · 001000', step: 1000, strength: 1, where: '4242', local: false, instance: '4242', job: `drive-${UID_A}`, fetched: null }

  it('downloads from Google Drive, says nothing about a run and shows no id', async () => {
    const s = new Server()
    s.pick = { status: 200, body: info }
    install(s)
    await render(createElement(TestPick, { where: '4242', id: 't9', cid: 'c1', label: 'anna · 001000', slot: 1, strength: 1, note: 'Strength 1.0', onClose: () => undefined }))
    expect(text()).toContain('The file is in Google Drive. Copy it here first.')
    expect(button('Download from Google Drive')).toBeDefined()
    expect(text()).not.toContain('The run is not renamed')
    expect(text()).not.toContain(UID_A)
  })

  it('once it is here: Download and Copy to ComfyUI, nothing about a run, no id', async () => {
    const s = new Server()
    s.pick = { status: 200, body: info }
    const file = `/api/v1/tests/fetched/4242/drive-${UID_A}/anna_001000.safetensors`
    const handle = s.handle.bind(s)
    s.handle = (url, method, body) => (method === 'POST' && url.endsWith('/pick/c1/download')
      ? { status: 200, body: { id: 'd1', state: 'done', instance: '4242', job: `drive-${UID_A}`, file: 'anna_001000.safetensors', bytes: 4096, size: 4096, frac: 1, error: null, fetched: { download: file, comfyui: `${file}/comfyui` } } }
      : handle(url, method, body))
    install(s)
    await render(createElement(TestPick, { where: '4242', id: 't9', cid: 'c1', label: 'anna · 001000', slot: 1, strength: 1, note: 'Strength 1.0', onClose: () => undefined }))
    await click(button('Download from Google Drive')!)
    await until(() => text().includes('The file is here.'), 'the copy')
    expect(q<HTMLAnchorElement>('.cp-actions a').getAttribute('href')).toBe(file)
    expect(button('Copy to ComfyUI')!.disabled).toBe(false)
    expect(text()).not.toMatch(/\brun\b/i)
    expect(text()).not.toMatch(/instance/i)
    expect(text()).not.toContain(UID_A)
  })
})
