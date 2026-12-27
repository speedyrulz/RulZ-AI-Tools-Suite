// @vitest-environment happy-dom
// The Test LoRAs panel through the real component with a fake server: the defaults fill it so Test LoRAs, Start is the whole
// path; the check follows the draft after a pause; switching Run on reloads the options; the start key is reused when a
// reply was lost; and the answers of Start (refused, in progress, may have started) read as the contract says.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { TestLorasPanel } from './TestLoras'
import { resetTestStore } from './testStore'
import type { CheckAnswer, OptFile, TestOptions } from './testsModel'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const f = (run: string, name: string, step: number | null): OptFile => ({ key: `run:${run}::${name}`, label: step == null ? 'final' : String(step).padStart(6, '0'), name, step, size: 10 * 1024 ** 2, unavailable: null })

function optionsFor(target: string): TestOptions {
  if (target === '4242') {
    return {
      target, targets: [{ id: 'pc', label: 'This PC' }, { id: '4242', label: 'Instance 4242' }],
      runs: [{ id: 'history:a', run_id: 'a', label: 'Run A', ok: false, reason: 'Not on instance 4242.', files: [], default: null }],
      others: [{ key: 'job:other-run', job: 'other-run', label: 'other-run', run_id: null, reason: null, files: null, running: false }],
      presets: [], trigger_found: false, defaults: { name: 'LoRA test', seeds: [1, 2], strengths: [0.8, 1, 1.2], devices: ['cuda:0'] },
      gpus: [{ id: 'cuda:0', label: 'GPU 0', busy: null }], live: null, contact: { ok: true, error: null }, on_instance: false
    }
  }
  return {
    target, targets: [{ id: 'pc', label: 'This PC' }, { id: '4242', label: 'Instance 4242' }],
    runs: [
      { id: 'history:a', run_id: 'a', label: 'Run A', ok: true, reason: null, files: [f('a', 'a_000500.safetensors', 500), f('a', 'a.safetensors', null)], default: 'run:a::a_000500.safetensors' },
      { id: 'history:b', run_id: 'b', label: 'Run B', ok: true, reason: null, files: [f('b', 'b.safetensors', null)], default: 'run:b::b.safetensors' }
    ],
    others: [],
    presets: [{ key: 'f', label: 'Face', kind: 'face', text: 'a face of ohwx' }, { key: 'b', label: 'Body', kind: 'body', text: 'a body of ohwx' }],
    trigger_found: true, defaults: { name: 'LoRA test', seeds: [1, 2], strengths: [0.8, 1, 1.2], devices: ['cuda:0'] },
    gpus: [{ id: 'cuda:0', label: 'GPU 0', busy: null }, { id: 'cuda:1', label: 'GPU 1', busy: 'training' }], live: null, contact: null, on_instance: false
  }
}

const CHECK: CheckAnswer = { ok: true, target: 'pc', pictures: 24, estimate: '24 pictures, about 5 min to 15 min on 1 GPU', refusal: null, picks: [], driver: { contestant: 'c1', label: 'Run A', model: 'flux', render: null, references: null, note: 'The first LoRA decides.' }, devices: ['cuda:0'] , live: null }

interface Reply { status: number; body: unknown }
type Answer = Reply | Error | Promise<Reply | Error>
class Server {
  calls: { method: string; path: string; body: Record<string, unknown> }[] = []
  start: (n: number) => Answer = () => ({ status: 200, body: { started: true, test_id: 't1', where: 'pc', message: 'Started test t1.', url: '/api/v1/tests/pc/t1', repeat: false } })
  starts = 0
  check: (n: number) => Reply = () => ({ status: 200, body: CHECK })
  checks = 0
  jobFiles: () => Answer = () => ({ status: 200, body: { job: 'other-run', files: [f('other', 'other.safetensors', null)], reason: null } })
  handle(url: string, method: string, body: Record<string, unknown>): Answer {
    const [path, query = ''] = url.split('?')
    this.calls.push({ method, path: `${path}${query ? `?${query}` : ''}`, body })
    if (method === 'GET' && path === '/api/v1/tests/options/files') return this.jobFiles()
    if (method === 'GET' && path === '/api/v1/tests/options') return { status: 200, body: optionsFor(new URLSearchParams(query).get('target') ?? 'pc') }
    if (method === 'GET' && path === '/api/v1/tests') return { status: 200, body: { tests: [{ id: 't0', where: 'pc', instance: null, name: 'Earlier test', state: 'done', state_text: 'Done', created: '2026-11-30 06:00', url: '/api/v1/tests/pc/t0' }], live: null } }
    if (method === 'POST' && path === '/api/v1/tests/check') return this.check(++this.checks)
    if (method === 'POST' && path === '/api/v1/tests') return this.start(++this.starts)
    return { status: 404, body: { error: 'not_found', message: 'not found' } }
  }
  posts(path: string) { return this.calls.filter((c) => c.method === 'POST' && c.path === path) }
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
  for (let i = 0; i < 200; i++) {
    if (cond()) return
    await advance(100)
    await flush()
  }
  throw new Error(`timed out waiting for ${what}`)
}

let root: Root | null = null
let host: HTMLElement | null = null
const RUNS = [{ id: 'history:a', name: 'Run A', slot: 1 }, { id: 'history:b', name: 'Run B', slot: 2 }]

let closed = 0
async function mount(s: Server, fresh = true): Promise<void> {
  install(s)
  if (fresh) history.replaceState(null, '', '/app/compare?runs=history%3Aa:1,history%3Ab:2')
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(createElement(TestLorasPanel, { runs: RUNS, step: 500, search: '?runs=history%3Aa:1,history%3Ab:2', onClose: () => { closed++ } })) })
  await until(() => document.querySelector('select[aria-label="File of Run A"]') != null, 'the files')
}
/** Closes the panel the way the page does (unmounts it); what the panel kept outside itself stays. */
async function unmount(): Promise<void> {
  if (root) await act(async () => { root!.unmount() })
  root = null
  host?.remove()
  host = null
}

beforeEach(() => { vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] }); resetTestStore(); closed = 0 })
afterEach(async () => {
  await unmount()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

const q = <T extends Element>(sel: string): T => {
  const e = document.querySelector<T>(sel)
  if (!e) throw new Error(`nothing matches ${sel}`)
  return e
}
const startBtn = () => [...document.querySelectorAll<HTMLButtonElement>('.tl-foot button')].find((b) => /Start/.test(b.textContent ?? ''))!
const click = async (el: Element) => { await act(async () => { el.dispatchEvent(new MouseEvent('click', { bubbles: true })) }); await flush() }
const typeIn = async (input: HTMLInputElement, text: string) => {
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(input, text)
    input.dispatchEvent(new Event('input', { bubbles: true }))
  })
}
const select = async (el: HTMLSelectElement, value: string) => {
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value')!.set!.call(el, value)
    el.dispatchEvent(new Event('change', { bubbles: true }))
  })
  await flush()
}

describe('the Test LoRAs panel', () => {
  it('opens filled in: the files at the slider step, the face and body prompts, 1 and 2, 0.8 1.0 1.2, the free GPU, and the check answer', async () => {
    const s = new Server()
    await mount(s)
    const opt = s.calls.find((c) => c.path.startsWith('/api/v1/tests/options?'))!
    expect(opt.path).toContain('runs=history%3Aa,history%3Ab')
    expect(opt.path).toContain('steps=history%3Aa:500,history%3Ab:500')
    expect(opt.path).toContain('target=pc')
    expect(q<HTMLSelectElement>('select[aria-label="File of Run A"]').value).toBe('run:a::a_000500.safetensors')
    expect(q<HTMLTextAreaElement>('textarea[aria-label="Text of prompt 1"]').value).toBe('a face of ohwx')
    expect(q<HTMLTextAreaElement>('textarea[aria-label="Text of prompt 2"]').value).toBe('a body of ohwx')
    expect(q<HTMLInputElement>('input[aria-label="Seeds"]').value).toBe('1, 2')
    expect(q<HTMLInputElement>('input[aria-label="Strengths"]').value).toBe('0.8, 1, 1.2')
    expect(q<HTMLInputElement>('input[aria-label="Name"]').value).toBe('LoRA test')
    const gpus = [...document.querySelectorAll<HTMLInputElement>('.tl-gpu input[type="checkbox"]')].filter((b) => b.closest('[aria-label="GPUs"]'))
    expect(gpus.map((g) => [g.checked, g.disabled])).toEqual([[true, false], [false, true]])
    expect(document.body.textContent).toContain('busy: training')
    expect(document.body.textContent).toContain('Drives the render')
    expect(document.body.textContent).toContain('Earlier test')
    expect(startBtn().disabled).toBe(true) // the check has not been asked yet
    await until(() => !startBtn().disabled, 'the check')
    expect(document.body.textContent).toContain('24 pictures')
    expect(s.posts('/api/v1/tests/check')).toHaveLength(1)
  })

  it('starts with one click after the panel is open (Test LoRAs, Start) and goes to the results address, keeping the page runs', async () => {
    const s = new Server()
    await mount(s)
    await until(() => !startBtn().disabled, 'the check')
    await click(startBtn())
    const p = s.posts('/api/v1/tests')
    expect(p).toHaveLength(1)
    expect(p[0].body.confirm).toBe(true)
    expect(String(p[0].body.start_key)).toMatch(/^[A-Za-z0-9_-]{8,80}$/)
    const d = p[0].body.draft as Record<string, unknown>
    expect(d).toMatchObject({ target: 'pc', name: 'LoRA test', seeds: [1, 2], strengths: [0.8, 1, 1.2], devices: ['cuda:0'], base: true })
    expect(d.picks).toEqual([{ key: 'run:a::a_000500.safetensors' }, { key: 'run:b::b.safetensors' }])
    expect(location.pathname).toBe('/app/compare/test/pc/t1')
    expect(location.search).toBe('?runs=history%3Aa:1,history%3Ab:2')
  })

  it('adds an Also load file with its strength to the draft, and takes it out again', async () => {
    const s = new Server()
    await mount(s)
    const add = () => [...document.querySelectorAll<HTMLButtonElement>('button')].find((b) => b.textContent === 'Add an extra LoRA')!
    await click(add())
    await typeIn(q<HTMLInputElement>('input[aria-label="File of extra LoRA 1"]'), 'loras/detail.safetensors')
    await typeIn(q<HTMLInputElement>('input[aria-label="Strength of extra LoRA 1"]'), '0.6')
    await until(() => (s.posts('/api/v1/tests/check').at(-1)?.body.draft as Record<string, unknown> | undefined)?.companions != null, 'the check with it')
    expect((s.posts('/api/v1/tests/check').at(-1)!.body.draft as Record<string, unknown>).companions).toEqual([{ path: 'loras/detail.safetensors', strength: 0.6 }])
    expect(document.querySelector('button[aria-label="Browse for extra LoRA 1"]')).not.toBeNull()
    await click(q('button[aria-label="Remove extra LoRA 1"]'))
    expect(document.querySelector('input[aria-label="File of extra LoRA 1"]')).toBeNull()
  })

  it('has "Also render without the LoRA" ticked, and sends the draft without it once it is unticked', async () => {
    const s = new Server()
    await mount(s)
    await until(() => !startBtn().disabled, 'the check')
    const box = [...document.querySelectorAll('label')].find((l) => l.textContent === 'Also render without the LoRA')!.querySelector('input')!
    expect(box.checked).toBe(true)
    await click(box)
    expect(box.checked).toBe(false)
    await advance(600)
    await flush()
    expect((s.posts('/api/v1/tests/check').at(-1)!.body.draft as { base: boolean }).base).toBe(false)
  })

  it('checks again only after the draft has stood still, and does not ask while a number is wrong', async () => {
    const s = new Server()
    await mount(s)
    await until(() => !startBtn().disabled, 'the check')
    expect(s.posts('/api/v1/tests/check')).toHaveLength(1)
    await typeIn(q<HTMLInputElement>('input[aria-label="Seeds"]'), '1, 2, 3')
    await advance(200)
    await typeIn(q<HTMLInputElement>('input[aria-label="Seeds"]'), '1, 2, 3, 4')
    await advance(200)
    expect(s.posts('/api/v1/tests/check')).toHaveLength(1)
    expect(startBtn().disabled).toBe(true)
    await advance(300)
    await flush()
    expect(s.posts('/api/v1/tests/check')).toHaveLength(2)
    expect((s.posts('/api/v1/tests/check')[1].body.draft as { seeds: number[] }).seeds).toEqual([1, 2, 3, 4])
    await typeIn(q<HTMLInputElement>('input[aria-label="Seeds"]'), '1, x')
    await advance(1000)
    expect(s.posts('/api/v1/tests/check')).toHaveLength(2)
    expect(document.body.textContent).toContain("Seeds: 'x' is not a whole number")
    expect(startBtn().disabled).toBe(true)
  })

  it('switches Run on: the options are read again for that target and the picks start over', async () => {
    const s = new Server()
    await mount(s)
    await select(q<HTMLSelectElement>('select[aria-label="Run on"]'), '4242')
    await until(() => document.body.textContent?.includes('Not on instance 4242.') ?? false, 'the instance options')
    expect(s.calls.filter((c) => c.path.startsWith('/api/v1/tests/options?')).at(-1)!.path).toContain('target=4242')
    expect(document.querySelector('select[aria-label="File of Run A"]')).toBeNull()
    expect(document.body.textContent).toContain('Add a file from this instance')
    await select(q<HTMLSelectElement>('select[aria-label="Run on"]'), 'pc')
    await until(() => document.querySelector('select[aria-label="File of Run A"]') != null, 'This PC again')
  })

  it('keeps what was typed when Run on changes and changes back; what was not typed is the new target\'s own', async () => {
    const s = new Server()
    await mount(s)
    const value = (sel: string) => q<HTMLInputElement | HTMLTextAreaElement>(sel).value
    const toInstance = async () => {
      await select(q<HTMLSelectElement>('select[aria-label="Run on"]'), '4242')
      await until(() => document.body.textContent?.includes('Not on instance 4242.') ?? false, 'the instance options')
    }
    const toPc = async () => {
      await select(q<HTMLSelectElement>('select[aria-label="Run on"]'), 'pc')
      await until(() => document.querySelector('select[aria-label="File of Run A"]') != null, 'This PC again')
    }
    // nothing typed: the instance offers no prompt, so there is none, and This PC has its own again
    await toInstance()
    expect(document.querySelector('textarea[aria-label="Text of prompt 1"]')).toBeNull()
    await toPc()
    expect(value('textarea[aria-label="Text of prompt 1"]')).toBe('a face of ohwx')
    await typeIn(q<HTMLInputElement>('input[aria-label="Seeds"]'), '11, 22, 33')
    await act(async () => {
      const box = q<HTMLTextAreaElement>('textarea[aria-label="Text of prompt 1"]')
      Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')!.set!.call(box, 'my own prompt')
      box.dispatchEvent(new Event('input', { bubbles: true }))
    })
    for (const go of [toInstance, toPc]) {
      await go()
      expect(value('input[aria-label="Seeds"]')).toBe('11, 22, 33')
      expect(value('input[aria-label="Strengths"]')).toBe('0.8, 1, 1.2')
      expect(value('textarea[aria-label="Text of prompt 1"]')).toBe('my own prompt')
      expect(value('textarea[aria-label="Text of prompt 2"]')).toBe('a body of ohwx')
    }
  })

  it('reuses the start key when the reply of a Start was lost, and a fresh one after an answer', async () => {
    const s = new Server()
    s.start = (n) => (n === 1 ? new TypeError('Failed to fetch') : { status: 409, body: { error: 'not_started', message: 'Not started: cuda:0 is busy (training).' } })
    await mount(s)
    await until(() => !startBtn().disabled, 'the check')
    await click(startBtn())
    expect(document.body.textContent).toContain('may have started')
    await click(startBtn())
    const keys = s.posts('/api/v1/tests').map((c) => c.body.start_key)
    expect(keys).toHaveLength(2)
    expect(keys[1]).toBe(keys[0])
    expect(document.body.textContent).toContain('Not started: cuda:0 is busy (training).')
    await click(startBtn())
    const again = s.posts('/api/v1/tests').map((c) => c.body.start_key)
    expect(again[2]).not.toBe(again[0])
    expect(location.pathname).toBe('/app/compare')
  })

  it('shows the check refusal and keeps Start off', async () => {
    const s = new Server()
    s.check = () => ({ status: 200, body: { ...CHECK, ok: false, refusal: 'Pick a GPU that no training job is using.' } })
    await mount(s)
    await until(() => document.body.textContent?.includes('Pick a GPU that no training job is using.') ?? false, 'the refusal')
    expect(startBtn().disabled).toBe(true)
  })

  it('follows a start that may have happened (started null) to its results', async () => {
    const s = new Server()
    s.start = () => ({ status: 200, body: { started: null, test_id: 't7', where: '4242', message: 'May have started on instance 4242 as test t7. Check that test before starting again.', url: '/api/v1/tests/4242/t7', repeat: false } })
    await mount(s)
    await until(() => !startBtn().disabled, 'the check')
    await click(startBtn())
    expect(location.pathname).toBe('/app/compare/test/4242/t7')
  })

  it('keeps the start key and the note when the panel is closed and opened again with the same draft', async () => {
    const s = new Server()
    s.start = (n) => (n === 1 ? new TypeError('Failed to fetch') : { status: 200, body: { started: true, test_id: 't1', where: 'pc', message: 'Started test t1.', url: '/api/v1/tests/pc/t1', repeat: true } })
    await mount(s)
    await until(() => !startBtn().disabled, 'the check')
    await click(startBtn())
    expect(document.body.textContent).toContain('may have started')
    await unmount()
    await mount(s)
    expect(document.body.textContent).toContain('may have started') // still said, before anything is pressed
    await until(() => !startBtn().disabled, 'the check again')
    await click(startBtn())
    const keys = s.posts('/api/v1/tests').map((c) => c.body.start_key)
    expect(keys).toHaveLength(2)
    expect(keys[1]).toBe(keys[0])
    expect(location.pathname).toBe('/app/compare/test/pc/t1')
  })

  it('keeps what was typed when the panel is closed and opened again, and starts clean after a start', async () => {
    const s = new Server()
    await mount(s)
    await typeIn(q<HTMLInputElement>('input[aria-label="Seeds"]'), '5, 6, 7')
    await typeIn(q<HTMLInputElement>('input[aria-label="Name"]'), 'Kept test')
    await unmount()
    await mount(s)
    expect(q<HTMLInputElement>('input[aria-label="Seeds"]').value).toBe('5, 6, 7')
    expect(q<HTMLInputElement>('input[aria-label="Name"]').value).toBe('Kept test')
    await until(() => !startBtn().disabled, 'the check')
    await click(startBtn())
    expect(location.pathname).toBe('/app/compare/test/pc/t1')
    await unmount()
    await mount(s)
    expect(q<HTMLInputElement>('input[aria-label="Seeds"]').value).toBe('1, 2') // a start took the form
  })

  it('does not close while a Start is on its way, and still moves to the test when the panel is gone before the answer', async () => {
    const s = new Server()
    let release: (r: Reply) => void = () => undefined
    s.start = () => new Promise<Reply>((res) => { release = res })
    await mount(s)
    await until(() => !startBtn().disabled, 'the check')
    await click(startBtn())
    expect(startBtn().textContent).toContain('Starting...')
    expect(startBtn().disabled).toBe(true)
    await click(startBtn()) // a second press does nothing
    await click(q('button[aria-label="Close"]'))
    await act(async () => { document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true })) })
    await act(async () => { q('.cp-overlay').dispatchEvent(new MouseEvent('mousedown', { bubbles: true })) })
    expect(closed).toBe(0)
    expect(s.posts('/api/v1/tests')).toHaveLength(1)
    await unmount() // closed anyway (the page went elsewhere)
    await act(async () => { release({ status: 200, body: { started: true, test_id: 't9', where: 'pc', message: 'Started test t9.', url: '/api/v1/tests/pc/t9', repeat: false } }) })
    await flush()
    expect(location.pathname).toBe('/app/compare/test/pc/t9')
  })

  it('keeps the key on a 502 unknown, names the test it may have started, and links to it', async () => {
    const s = new Server()
    s.start = () => ({ status: 502, body: { error: 'unknown', started: null, test_id: 't20261122-153012-a3f9', where: '4242', message: 'May have started on instance 4242 as test t20261122-153012-a3f9.', url: null, repeat: false } })
    await mount(s)
    await until(() => !startBtn().disabled, 'the check')
    await click(startBtn())
    expect(document.body.textContent).toContain('May have started on instance 4242')
    const link = [...document.querySelectorAll<HTMLAnchorElement>('.tl-foot a')].find((a) => /Look at test/.test(a.textContent ?? ''))!
    expect(link.getAttribute('href')).toBe('/app/compare/test/4242/t20261122-153012-a3f9?runs=history%3Aa:1,history%3Ab:2')
    expect(location.pathname).toBe('/app/compare')
    expect(startBtn().disabled).toBe(false)
    await click(startBtn())
    const keys = s.posts('/api/v1/tests').map((c) => c.body.start_key)
    expect(keys[1]).toBe(keys[0]) // no fresh key: the server keeps the answer for this one
  })

  it('drops the files of an instance job that arrive after Run on was switched', async () => {
    const s = new Server()
    let release: (r: Reply) => void = () => undefined
    s.jobFiles = () => new Promise<Reply>((res) => { release = res })
    await mount(s)
    await select(q<HTMLSelectElement>('select[aria-label="Run on"]'), '4242')
    await until(() => document.body.textContent?.includes('Add a file from this instance') ?? false, 'the instance options')
    await select(q<HTMLSelectElement>('select[aria-label="Add a file from this instance"]'), 'job:other-run')
    expect(document.body.textContent).toContain('Looking for the files.')
    await select(q<HTMLSelectElement>('select[aria-label="Run on"]'), 'pc')
    await until(() => document.querySelector('select[aria-label="File of Run A"]') != null, 'This PC again')
    await act(async () => { release({ status: 200, body: { job: 'other-run', files: [f('other', 'other.safetensors', null)], reason: null } }) })
    await flush()
    expect(document.querySelector('select[aria-label="File of other-run"]')).toBeNull()
    expect(document.body.textContent).not.toContain('Looking for the files.')
    await until(() => !startBtn().disabled, 'the check')
    const d = s.posts('/api/v1/tests/check').at(-1)!.body.draft as { picks: { key: string }[] }
    expect(d.picks.map((p) => p.key)).toEqual(['run:a::a_000500.safetensors', 'run:b::b.safetensors'])
  })

  it('shows a failed check with Try again, which asks again without an edit', async () => {
    const s = new Server()
    s.check = (n) => (n === 1 ? { status: 500, body: { error: 'boom', message: 'The check broke.' } } : { status: 200, body: CHECK })
    await mount(s)
    await until(() => document.body.textContent?.includes('The check failed: The check broke.') ?? false, 'the failed check')
    expect(startBtn().disabled).toBe(true)
    const again = [...document.querySelectorAll<HTMLButtonElement>('.tl-check button')].find((b) => /Try again/.test(b.textContent ?? ''))!
    await click(again)
    await until(() => !startBtn().disabled, 'the check after Try again')
    expect(s.posts('/api/v1/tests/check')).toHaveLength(2)
  })

  it('fixes the files at the slider step of the opening and says so', async () => {
    const s = new Server()
    await mount(s)
    expect(document.body.textContent).toContain('Files at step 500')
    await select(q<HTMLSelectElement>('select[aria-label="Run on"]'), '4242')
    await until(() => document.body.textContent?.includes('Not on instance 4242.') ?? false, 'the instance options')
    expect(s.calls.filter((c) => c.path.startsWith('/api/v1/tests/options?')).at(-1)!.path).toContain('steps=history%3Aa:500,history%3Ab:500')
  })

  it('keeps soup ticks on their rows when a file is removed', async () => {
    const s = new Server()
    await mount(s)
    const soups = q<HTMLDetailsElement>('details.tl-soups')
    soups.open = true
    const ticks = () => [...soups.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')]
    await click(ticks()[1])
    expect(ticks().map((t) => t.checked)).toEqual([false, true])
    await click(q('button[aria-label="Remove this file of Run A"]'))
    expect(document.body.textContent).toContain('Pick two or more files to mix a soup.') // one row left: the soup chooser is gone
    await click(q('.tl-group .rz-btn--ghost')) // Run A's "Add a file": its row now comes after Run B's
    const rows = ticks()
    expect(rows).toHaveLength(2)
    expect(rows.map((t) => t.checked)).toEqual([true, false]) // Run B's row is still the ticked one
  })
})
