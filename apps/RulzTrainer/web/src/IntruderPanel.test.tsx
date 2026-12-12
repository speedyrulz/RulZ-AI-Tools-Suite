// @vitest-environment happy-dom
// Intruder reduction in the Test LoRAs panel (parity release, slice A), through the real panels with a fake server: the
// first file is the tester's, Start sends the fields as typed and shows the classic refusal, a running reduction is found
// again (and followed, and stopped), a finished one hands its files to the tester's form after the options are read
// again, and a phone or an instance target greys Start with the classic words.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { resetIntruderStore } from './IntruderPanel'
import type { Handoff, ItRun, ItState } from './intruderModel'
import { FILLED, HAND_READ_FAILED, PC_FIRST } from './intruderModel'
import { TestLorasPanel } from './TestLoras'
import { resetTestStore } from './testStore'
import type { OptFile, TestOptions } from './testsModel'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const f = (run: string, name: string, step: number | null): OptFile => ({ key: `run:${run}::${name}`, label: step == null ? 'final' : String(step).padStart(6, '0'), name, step, size: 1, unavailable: null })
const NEW = ['a_000500_intruders-l0.75.safetensors', 'a_000500_intruders-l0.5.safetensors']

class Server {
  calls: { method: string; path: string; body: Record<string, unknown> }[] = []
  listed = false
  local = true
  failing = 0
  optionsFailing = 0
  run: ItRun | null = null
  start: () => { status: number; body: unknown } = () => ({ status: 409, body: { error: 'not_started', message: 'Lambdas: 1.0 is the original file itself. Use a number from 0 up to, not including, 1.' } })
  handoff: Handoff = {
    error: null, option: 'run:a', strengths: '1.0', prompts: [{ text: 'face of ohwx', kind: 'face' }, { text: 'body of ohwx', kind: 'body' }],
    picks: [{ key: 'run:a::a_000500.safetensors', label: 'Run A · 000500 · original' }, ...NEW.map((n, i) => ({ key: `run:a::${n}`, label: `Run A · lambda ${i ? 0.5 : 0.75}` }))]
  }

  options(target: string): TestOptions {
    const files = [f('a', 'a_000500.safetensors', 500), f('a', 'a.safetensors', null), ...(this.listed ? NEW.map((n) => f('a', n, null)) : [])]
    return {
      target, targets: [{ id: 'pc', label: 'This PC' }, { id: '4242', label: 'Instance 4242' }],
      runs: target === 'pc'
        ? [{ id: 'history:a', run_id: 'a', label: 'Run A', ok: true, reason: null, files, default: 'run:a::a_000500.safetensors' },
           { id: 'history:b', run_id: 'b', label: 'Run B', ok: true, reason: null, files: [f('b', 'b.safetensors', null)], default: 'run:b::b.safetensors' }]
        : [{ id: 'history:a', run_id: 'a', label: 'Run A', ok: false, reason: 'Not on instance 4242.', files: [], default: null }],
      others: [], presets: [{ key: 'f', label: 'Face', kind: 'face', text: 'a face' }], trigger_found: true,
      defaults: { name: 'LoRA test', seeds: [1, 2], strengths: [0.8, 1, 1.2], devices: ['cuda:0'] },
      gpus: [{ id: 'cuda:0', label: 'GPU 0', busy: null }], live: null, contact: null, on_instance: false
    }
  }

  state(target: string): ItState {
    return {
      available: true, local: this.local, target, explain: 'Turns down the new directions a LoRA learned.', remote_hint: 'Set Run on to This PC to use this.',
      defaults: { lambdas: '0.75, 0.5', top_k: '10', threshold: '0.5', lowrank: true, device: 'cpu' },
      runs: target === 'pc' ? [
        { key: 'run:b', label: 'Run B', files: [{ key: 'run:b::b.safetensors', label: 'final', name: 'b.safetensors' }] },
        { key: 'run:a', label: 'Run A', files: [{ key: 'run:a::a.safetensors', label: 'final', name: 'a.safetensors' }, { key: 'run:a::a_000500.safetensors', label: '000500', name: 'a_000500.safetensors' }] }
      ] : [],
      devices: [{ id: 'cpu', label: 'CPU (slow)', busy: null }, { id: 'cuda:0', label: 'GPU 0', busy: 'a LoRA test uses it' }, { id: 'cuda:1', label: 'GPU 1', busy: null }],
      live: this.run?.active ? this.run.id : null, run: this.run
    }
  }

  handle(url: string, method: string, body: Record<string, unknown>): { status: number; body: unknown } {
    const [path, query = ''] = url.split('?')
    this.calls.push({ method, path: `${path}${query ? `?${query}` : ''}`, body })
    const target = new URLSearchParams(query).get('target') ?? 'pc'
    if (method === 'GET' && path === '/api/v1/tests/options') {
      if (this.optionsFailing > 0) { this.optionsFailing--; return { status: 502, body: { error: 'down', message: 'The Trainer is restarting.' } } }
      return { status: 200, body: this.options(target) }
    }
    if (method === 'GET' && path === '/api/v1/tests') return { status: 200, body: { tests: [], live: null } }
    if (method === 'POST' && path === '/api/v1/tests/check') return { status: 200, body: { ok: true, target: 'pc', pictures: 4, estimate: '4 pictures', refusal: null, picks: [], driver: null, devices: ['cuda:0'], live: null } }
    if (method === 'GET' && path === '/api/v1/intruders') {
      if (this.failing > 0) { this.failing--; return { status: 502, body: { error: 'down', message: 'The Trainer is restarting.' } } }
      return { status: 200, body: this.state(target) }
    }
    if (method === 'POST' && path === '/api/v1/intruders') return this.start()
    if (method === 'POST' && /^\/api\/v1\/intruders\/[^/]+\/stop$/.test(path)) {
      this.run = this.run && { ...this.run, state: 'stopped', word: 'Stopped', active: false, can_stop: false, error: 'Stopped. Nothing was saved.' }
      return { status: 200, body: { stopped: true, message: 'Stopped. Nothing was saved.', run: this.run } }
    }
    if (method === 'GET' && /^\/api\/v1\/intruders\/[^/]+\/handoff$/.test(path)) { this.listed = true; return { status: 200, body: this.handoff } }
    return { status: 404, body: { error: 'not_found', message: 'not found' } }
  }
  count(method: string, path: string) { return this.calls.filter((c) => c.method === method && c.path.split('?')[0] === path).length }
}

const RUN = (over: Partial<ItRun> = {}): ItRun => ({
  id: '20261212-101010-a_000500', state: 'running', word: 'Finding intruders', progress: 0.25, line: 'Layer 3 of 12: blocks.2 · 1 direction found so far', eta: 'about 2 min left',
  active: true, can_stop: true, error: null, done: [], can_test: false, file: 'a_000500.safetensors', lambdas: [0.75, 0.5], device: 'cpu', ...over
})

function install(s: Server): void {
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const r = s.handle(String(url), init?.method ?? 'GET', init?.body ? JSON.parse(String(init.body)) : {})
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

async function mount(s: Server): Promise<void> {
  install(s)
  history.replaceState(null, '', '/app/compare?runs=history%3Aa:1,history%3Ab:2')
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(createElement(TestLorasPanel, { runs: RUNS, step: 500, search: '', onClose: () => undefined })) })
  await until(() => document.querySelector('select[aria-label="File of Run A"]') != null && document.querySelector('select[aria-label="Intruder run"]') != null, 'the panels')
}

beforeEach(() => { vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] }); resetTestStore(); resetIntruderStore() })
afterEach(async () => {
  if (root) await act(async () => { root!.unmount() })
  root = null
  host?.remove()
  host = null
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

const q = <T extends Element>(sel: string): T => {
  const e = document.querySelector<T>(sel)
  if (!e) throw new Error(`nothing matches ${sel}`)
  return e
}
const button = (text: RegExp) => [...document.querySelectorAll<HTMLButtonElement>('.it-sec button')].find((b) => text.test(b.textContent ?? ''))
const click = async (el: Element) => { await act(async () => { el.dispatchEvent(new MouseEvent('click', { bubbles: true })) }); await flush() }
const typeIn = async (input: HTMLInputElement, text: string) => {
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(input, text)
    input.dispatchEvent(new Event('input', { bubbles: true }))
  })
}
const text = () => q('.it-sec').textContent ?? ''
const switchTarget = async (value: string) => {
  const sel = q<HTMLSelectElement>('select[aria-label="Run on"]')
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value')!.set!.call(sel, value)
    sel.dispatchEvent(new Event('change', { bubbles: true }))
  })
  await flush()
  await until(() => !document.body.textContent?.includes('Looking at the files of'), `the options of ${value}`)
}

describe('Intruder reduction on Test LoRAs', () => {
  it('starts on the tester\'s first file with the classic defaults, greys a busy GPU, and shows a refusal in the classic words', async () => {
    const s = new Server()
    await mount(s)
    expect(q<HTMLDetailsElement>('.it-sec').open).toBe(false) // nothing running: closed
    expect(q<HTMLSelectElement>('select[aria-label="Intruder run"]').value).toBe('run:a')
    expect(q<HTMLSelectElement>('select[aria-label="Intruder LoRA file"]').value).toBe('run:a::a_000500.safetensors')
    expect(q<HTMLInputElement>('input[aria-label="Lambdas"]').value).toBe('0.75, 0.5')
    expect(q<HTMLInputElement>('input[aria-label="Top k"]').value).toBe('10')
    expect(q<HTMLInputElement>('input[aria-label="Threshold"]').value).toBe('0.5')
    expect(q<HTMLInputElement>('input[aria-label="Low-rank pre-filter"]').checked).toBe(true)
    const dev = [...q<HTMLSelectElement>('select[aria-label="Intruder device"]').options].map((o) => [o.value, o.disabled, o.textContent])
    expect(dev).toEqual([['cpu', false, 'CPU (slow)'], ['cuda:0', true, 'GPU 0 (busy: a LoRA test uses it)'], ['cuda:1', false, 'GPU 1']])
    await typeIn(q<HTMLInputElement>('input[aria-label="Lambdas"]'), '1.0')
    await click(button(/^Start/)!)
    const post = s.calls.find((c) => c.method === 'POST' && c.path === '/api/v1/intruders')!
    expect(post.body).toEqual({ confirm: true, target: 'pc', file: 'run:a::a_000500.safetensors', lambdas: '1.0', top_k: '10', threshold: '0.5', lowrank: true, device: 'cpu' })
    expect(text()).toContain('Lambdas: 1.0 is the original file itself.')
  })

  it('finds a running reduction again, follows it every 2 s, and stops it', async () => {
    const s = new Server()
    s.run = RUN()
    await mount(s)
    await until(() => q<HTMLDetailsElement>('.it-sec').open, 'the section to open')
    expect(text()).toContain('Finding intruders')
    expect(text()).toContain('Layer 3 of 12')
    expect(q('.it-sec [role="progressbar"]').getAttribute('aria-valuenow')).toBe('25')
    expect(button(/^Start/)!.disabled).toBe(true) // one run at a time
    const before = s.count('GET', '/api/v1/intruders')
    await advance(2100)
    await flush()
    expect(s.count('GET', '/api/v1/intruders')).toBeGreaterThan(before)
    expect(s.calls.filter((c) => c.path.startsWith('/api/v1/intruders?')).at(-1)!.path).toContain('reduction=20261212-101010-a_000500')
    await click(button(/^Stop/)!)
    expect(s.count('POST', '/api/v1/intruders/20261212-101010-a_000500/stop')).toBe(1)
    await until(() => text().includes('Stopped. Nothing was saved.'), 'the stopped text')
    expect(button(/^Stop/)).toBeUndefined()
  })

  it('keeps following after a failed read, and stays closed once closed by hand', async () => {
    const s = new Server()
    s.run = RUN()
    await mount(s)
    await until(() => q<HTMLDetailsElement>('.it-sec').open, 'the section to open')
    await act(async () => {
      const d = q<HTMLDetailsElement>('.it-sec')
      d.open = false
      d.dispatchEvent(new Event('toggle'))
    })
    s.failing = 1
    const before = s.count('GET', '/api/v1/intruders')
    await advance(2100)
    await flush()
    expect(s.count('GET', '/api/v1/intruders')).toBe(before + 1) // the failed one
    s.run = RUN({ progress: 0.5, line: 'Layer 6 of 12' })
    await advance(2100)
    await flush()
    expect(s.count('GET', '/api/v1/intruders')).toBe(before + 2)
    await until(() => text().includes('Layer 6 of 12'), 'the next answer')
    expect(q<HTMLDetailsElement>('.it-sec').open).toBe(false)
  })

  it('hands a finished run\'s files to the tester\'s form once the options are read again', async () => {
    const s = new Server()
    s.run = RUN({ state: 'done', word: 'Done', progress: 1, active: false, can_stop: false, can_test: true, line: '', eta: '', done: ['Layers with intruders: 2 of 4', `New files: ${NEW.join(', ')}`] })
    await mount(s)
    expect(text()).toContain('Layers with intruders: 2 of 4')
    const optsBefore = s.count('GET', '/api/v1/tests/options')
    await click(button(/Test in LoRA tester/)!)
    await until(() => document.querySelectorAll('select[aria-label="File of Run A"]').length === 3, 'the three files')
    expect(s.count('GET', '/api/v1/tests/options')).toBe(optsBefore + 1)
    expect([...document.querySelectorAll<HTMLSelectElement>('select[aria-label="File of Run A"]')].map((x) => x.value)).toEqual(s.handoff.picks.map((p) => p.key))
    expect(document.querySelector('select[aria-label="File of Run B"]')).toBeNull()
    expect(q<HTMLInputElement>('input[aria-label="Strengths"]').value).toBe('1.0')
    expect(q<HTMLTextAreaElement>('textarea[aria-label="Text of prompt 1"]').value).toBe('face of ohwx')
    expect(q<HTMLTextAreaElement>('textarea[aria-label="Text of prompt 2"]').value).toBe('body of ohwx')
    expect(text()).toContain(FILLED)
  })

  it('a failed read of the options says so, and the hand-off is never applied on a later change', async () => {
    const s = new Server()
    s.run = RUN({ state: 'done', word: 'Done', progress: 1, active: false, can_stop: false, can_test: true })
    await mount(s)
    s.optionsFailing = 1
    await click(button(/Test in LoRA tester/)!)
    await until(() => text().includes(HAND_READ_FAILED), 'the failed-read note')
    expect(text()).toContain('The Trainer is restarting.')
    // the options come back by hand (Try again), then Run on goes to the instance and back: the form is the usual one each time
    await click([...document.querySelectorAll<HTMLButtonElement>('button')].find((b) => b.textContent === 'Try again')!)
    await until(() => document.querySelector('select[aria-label="File of Run A"]') != null, 'the files')
    const files = () => [...document.querySelectorAll<HTMLSelectElement>('select[aria-label="File of Run A"]')].map((x) => x.value)
    expect(files()).toEqual(['run:a::a_000500.safetensors'])
    expect(document.querySelector('select[aria-label="File of Run B"]')).not.toBeNull()
    expect(q<HTMLInputElement>('input[aria-label="Strengths"]').value).toBe('0.8, 1, 1.2')
    await switchTarget('4242')
    await switchTarget('pc')
    await until(() => document.querySelector('select[aria-label="File of Run A"]') != null, 'the files again')
    expect(files()).toEqual(['run:a::a_000500.safetensors'])
    expect(text()).not.toContain(FILLED)
  })

  it('a hand-off is applied once: a later change of the options keeps the user\'s edits', async () => {
    const s = new Server()
    s.run = RUN({ state: 'done', word: 'Done', progress: 1, active: false, can_stop: false, can_test: true })
    await mount(s)
    await click(button(/Test in LoRA tester/)!)
    await until(() => document.querySelectorAll('select[aria-label="File of Run A"]').length === 3, 'the three files')
    await typeIn(q<HTMLInputElement>('input[aria-label="Strengths"]'), '0.6, 0.9')
    await click(q<HTMLButtonElement>('button[aria-label="Remove prompt 2"]'))
    const reads = s.count('GET', '/api/v1/tests/options')
    // the options read again for another reason (Run on to the instance and back): the edits are the saved form's, the hand-off is not applied again
    await switchTarget('4242')
    await switchTarget('pc')
    await until(() => s.count('GET', '/api/v1/tests/options') === reads + 2 && document.querySelector('select[aria-label="File of Run A"]') != null, 'the options again')
    await flush()
    expect(q<HTMLInputElement>('input[aria-label="Strengths"]').value).not.toBe('1.0')
    expect(document.querySelectorAll('select[aria-label="File of Run A"]').length).toBe(1)
  })

  it('says the server\'s hand-off refusal', async () => {
    const s = new Server()
    s.run = RUN({ state: 'done', word: 'Done', progress: 1, active: false, can_stop: false, can_test: true })
    s.handoff = { error: 'That run or file is not in the tester\'s list any more.', option: null, picks: [], strengths: '1.0', prompts: [] }
    await mount(s)
    const optsBefore = s.count('GET', '/api/v1/tests/options')
    await click(button(/Test in LoRA tester/)!)
    await until(() => text().includes('not in the tester\'s list any more'), 'the refusal')
    expect(s.count('GET', '/api/v1/tests/options')).toBe(optsBefore)
  })

  it('greys Start on a phone with the local-only reason', async () => {
    const s = new Server()
    s.local = false
    s.run = RUN()
    await mount(s)
    await until(() => text().includes('Finding intruders'), 'the run')
    expect(button(/^Start/)!.disabled).toBe(true)
    expect(button(/^Start/)!.title).toBe('Only from a browser on this PC.')
    expect(button(/^Stop/)!.disabled).toBe(true)
    expect(text()).toContain('Only from a browser on this PC.')
  })

  it('with Run on an instance: no runs, the classic hint, and the hand-off refused', async () => {
    const s = new Server()
    s.run = RUN({ state: 'done', word: 'Done', progress: 1, active: false, can_stop: false, can_test: true })
    await mount(s)
    const sel = q<HTMLSelectElement>('select[aria-label="Run on"]')
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value')!.set!.call(sel, '4242')
      sel.dispatchEvent(new Event('change', { bubbles: true }))
    })
    await until(() => text().includes('Set Run on to This PC to use this.'), 'the hint')
    expect(button(/^Start/)!.disabled).toBe(true)
    expect(q<HTMLSelectElement>('select[aria-label="Intruder run"]').options.length).toBe(1)
    await click(button(/Test in LoRA tester/)!)
    expect(text()).toContain(PC_FIRST)
    expect(s.count('GET', '/api/v1/intruders/20261212-101010-a_000500/handoff')).toBe(1)
  })
})
