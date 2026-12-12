// @vitest-environment happy-dom
// The Compare extras through the real components with a fake server (phase 4, release 4d): the settings table, the
// experiment panel and its saved choices, Average (seed soup, soup run, post-hoc EMA) with its confirms, jobs and start
// keys, Score sample folders, and the model card with Upload to Hugging Face (the token never kept, the upload key kept).
import { act, createElement, type ReactElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { AveragePanel } from './CompareAverage'
import { ExperimentSection } from './CompareExperiment'
import { ScorePanel } from './CompareScore'
import { SettingsSection } from './CompareSettings'
import { resetExtrasStore } from './extrasStore'
import { CardSection } from './PickCard'

vi.mock('./Chart', () => ({ Chart: (p: { label: string }) => createElement('div', { role: 'img', 'aria-label': p.label }) }))
;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

interface Reply { status: number; body: unknown }
type Answer = Reply | Error | Promise<Reply | Error>
type Handler = (body: Record<string, unknown>, query: URLSearchParams) => Answer

class Server {
  calls: { method: string; path: string; query: string; body: Record<string, unknown> }[] = []
  routes = new Map<string, Handler>()
  on(key: string, h: Handler | unknown, status = 200): void {
    this.routes.set(key, typeof h === 'function' ? (h as Handler) : () => ({ status, body: h }))
  }
  handle(url: string, method: string, body: Record<string, unknown>): Answer {
    const [path, query = ''] = url.split('?')
    this.calls.push({ method, path, query, body })
    const h = this.routes.get(`${method} ${path}`)
    return h ? h(body, new URLSearchParams(query)) : { status: 404, body: { error: 'not_found', message: `no route ${method} ${path}` } }
  }
  posts(path: string) { return this.calls.filter((c) => c.method === 'POST' && c.path === path) }
  puts(path: string) { return this.calls.filter((c) => c.method === 'PUT' && c.path === path) }
  gets(path: string) { return this.calls.filter((c) => c.method === 'GET' && c.path === path) }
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
async function mount(el: ReactElement): Promise<void> {
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(el) })
}
async function unmount(): Promise<void> {
  if (root) await act(async () => { root!.unmount() })
  root = null
  host?.remove()
  host = null
}

beforeEach(() => { vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] }); resetExtrasStore() })
afterEach(async () => {
  await unmount()
  vi.unstubAllGlobals()
  vi.useRealTimers()
  document.body.innerHTML = ''
})

const q = <T extends Element>(sel: string, within: ParentNode = document): T => {
  const e = within.querySelector<T>(sel)
  if (!e) throw new Error(`nothing matches ${sel}`)
  return e
}
const text = (sel: string, within: ParentNode = document): string => q(sel, within).textContent ?? ''
const click = async (el: Element) => { await act(async () => { el.dispatchEvent(new MouseEvent('click', { bubbles: true })) }); await flush() }
const typeIn = async (el: HTMLInputElement | HTMLTextAreaElement, value: string) => {
  const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype
  await act(async () => { Object.getOwnPropertyDescriptor(proto, 'value')!.set!.call(el, value); el.dispatchEvent(new Event('input', { bubbles: true })) })
  await flush()
}
const choose = async (el: HTMLSelectElement, value: string) => {
  await act(async () => { Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value')!.set!.call(el, value); el.dispatchEvent(new Event('change', { bubbles: true })) })
  await flush()
}
const button = (label: string, within: ParentNode = document): HTMLButtonElement => {
  const b = [...within.querySelectorAll<HTMLButtonElement>('button')].find((x) => (x.textContent ?? '').trim() === label)
  if (!b) throw new Error(`no button "${label}"`)
  return b
}
const dialog = () => q<HTMLElement>('.rz-dialog')
const storageDump = () => JSON.stringify({ l: { ...localStorage }, s: { ...sessionStorage } })

// ---------- settings that differ ----------

const RUNS = [{ id: 'history:a', name: 'Run A', slot: 1 }, { id: 'history:b', name: 'Run B', slot: 2 }]

describe('Settings that differ', () => {
  it('draws a column per run in its colour, marks a partial run and a hidden difference, and scrolls sideways', async () => {
    const s = new Server()
    s.on('GET /api/v1/compare/settings', {
      runs: [{ id: 'history:a', label: 'Run A', partial: false }, { id: 'history:b', label: 'Run B', partial: true }],
      rows: [{ setting: 'job_name', head: true, values: ['job-a', 'job-b'], hidden_difference: false }, { setting: 'lora_rank', head: false, values: ['16', '32'], hidden_difference: false }, { setting: 'api_token', head: false, values: ['<hidden>', '<hidden>'], hidden_difference: true }],
      same: false, partial: true, left_out: ['seed'], unavailable: []
    })
    install(s)
    await mount(createElement(SettingsSection, { runs: RUNS }))
    await until(() => document.querySelector('.ex-settings') != null, 'the table')
    expect(s.gets('/api/v1/compare/settings')[0].query).toBe('runs=history%3Aa,history%3Ab')
    const heads = [...document.querySelectorAll('.ex-settings thead th')].map((h) => h.textContent)
    expect(heads[0]).toBe('Setting')
    expect(heads[1]).toContain('Run A')
    expect(heads[2]).toContain('Run B')
    expect(heads[2]).toContain('partial')
    expect(document.querySelectorAll('.ex-settings thead svg').length).toBe(2) // a coloured line swatch per run
    expect(text('.ex-settings tbody')).toContain('lora_rank')
    expect(text('.ex-settings tbody')).toContain('differs (hidden)')
    expect(text('.ex-sec')).toContain('2 settings differ')
    expect(document.querySelector('.ex-scroll .ex-sticky')).not.toBeNull() // the phone scrolls the table sideways and the names stay
  })
  it('says plainly when fewer than two runs have settings', async () => {
    const s = new Server()
    s.on('GET /api/v1/compare/settings', { error: 'state', message: 'Fewer than two of these runs have recorded settings.' }, 409)
    install(s)
    await mount(createElement(SettingsSection, { runs: RUNS }))
    await until(() => document.querySelector('[role=alert]') != null, 'the message')
    expect(text('[role=alert]')).toContain('Fewer than two of these runs have recorded settings.')
  })
})

// ---------- the experiment ----------

const LIST = {
  experiments: [{ name: 'demo-exp', runs: 4, arms: [{ arm: 'rank 16', runs: 2, finished: 2, ids: ['history:a', 'history:c'] }, { arm: 'rank 32', runs: 2, finished: 2, ids: ['history:b', 'history:d'] }], choices: { metric: 'combined', start: 'half', how: 'mean', baseline_arm: '' } }],
  choices_unreadable: false, metrics: ['combined', 'face', 'body', 'gold'], hows: ['mean', 'best', 'final']
}
const REPORT = {
  name: 'demo-exp', choices: { metric: 'combined', start: 'half', how: 'mean', baseline_arm: '' },
  rows: [
    { arm: 'rank 16', runs: 2, total: 2, mean: 75.4, sd: 2.7, ci_low: 60.1, ci_high: 90.7, copy_over: 1, kept: null, source: 'history-smoothed', points: [{ label: 'r16 s1', score: 74, seed: 1 }, { label: 'r16 s2', score: 76.8, seed: 2 }], labels: ['r16 s1', 'r16 s2'] },
    { arm: 'rank 32', runs: 2, total: 2, mean: 80.4, sd: 2.7, ci_low: 65, ci_high: 95, copy_over: 0, kept: 'all', source: 'history-smoothed', points: [{ label: 'r32 s1', score: 79, seed: 1 }, { label: 'r32 s2', score: 81.8, seed: 2 }], labels: ['r32 s1', 'r32 s2'] }
  ],
  arms: ['rank 16', 'rank 32'], baseline: 'rank 16',
  verdicts: ['rank 32 is ahead of rank 16 by 5.0 points (95% interval -3.0 to 13.0): not settled. About 3 more runs per arm would give a good chance (80%) of settling a 5-point gap, if the gap is real.'],
  pool: 'Runs with the same settings as rank 16 in your history: 2, mean 75.4, sd 1.9.'
}

describe('Experiment', () => {
  it('shows the arms, the verdicts, the runs needed and the pooled note, and a table view for the chart', async () => {
    const s = new Server()
    s.on('GET /api/v1/experiments', LIST)
    s.on('GET /api/v1/experiments/report', REPORT)
    install(s)
    await mount(createElement(ExperimentSection, { ids: ['history:a', 'history:b'] }))
    await until(() => document.querySelector('table[aria-label="Arms"]') != null, 'the arms table')
    const rows = [...document.querySelectorAll('table[aria-label="Arms"] tbody tr')].map((r) => r.textContent ?? '')
    expect(rows[0]).toContain('rank 16')
    expect(rows[0]).toContain('75.4')
    expect(rows[0]).toContain('60.1 to 90.7')
    expect(rows[1]).toContain('80.4')
    expect(rows[1]).toContain('history smoothed')
    expect(text('[aria-label="Against the baseline"]')).toContain('not settled')
    expect(text('[aria-label="Runs needed"]')).toContain('3 points: 13, 5 points: 5, 8 points: 2')
    expect(text('.ex-pool')).toContain('Runs with the same settings as rank 16')
    expect(document.querySelector('[role=img][aria-label^="Runs, means and 95% intervals"]')).not.toBeNull()
    await click(button('Table'))
    expect(document.querySelector('table[aria-label="Runs and means"]')).not.toBeNull()
    expect(text('table[aria-label="Runs and means"]')).toContain('r16 s1')
    expect(s.gets('/api/v1/experiments/report')[0].query).toBe('name=demo-exp&metric=combined&start=half&how=mean')
  })
  it('saves a choice, asks for the numbers with it, and says plainly when the save is refused as busy (nothing lost)', async () => {
    const s = new Server()
    s.on('GET /api/v1/experiments', LIST)
    s.on('GET /api/v1/experiments/report', REPORT)
    s.on('PUT /api/v1/experiments/choices', { error: 'busy', message: 'Another page is saving the choices. Try again in a moment.' }, 409)
    install(s)
    await mount(createElement(ExperimentSection, { ids: ['history:a', 'history:b'] }))
    await until(() => document.querySelector('table[aria-label="Arms"]') != null, 'the arms table')
    await choose(q<HTMLSelectElement>('select[aria-label="Metric"]'), 'face')
    await until(() => s.puts('/api/v1/experiments/choices').length === 1, 'the save')
    expect(s.puts('/api/v1/experiments/choices')[0].body).toEqual({ name: 'demo-exp', metric: 'face', start: 'half', how: 'mean', baseline_arm: '' })
    await until(() => document.querySelector('[role=alert]') != null, 'the busy note')
    expect(text('[role=alert]')).toContain('Another page is saving the choices.')
    expect(text('[role=alert]')).toContain('Nothing was lost')
    await until(() => s.gets('/api/v1/experiments/report').some((c) => c.query.includes('metric=face')), 'the report with the choice')
    expect(q<HTMLSelectElement>('select[aria-label="Metric"]').value).toBe('face') // the choice stays on screen
  })
  it('saves a step range and a baseline arm, and shows a bad step as a problem without saving it', async () => {
    const s = new Server()
    s.on('GET /api/v1/experiments', LIST)
    s.on('GET /api/v1/experiments/report', REPORT)
    s.on('PUT /api/v1/experiments/choices', { name: 'demo-exp', choices: {}, moved_aside: null })
    install(s)
    await mount(createElement(ExperimentSection, { ids: ['history:a', 'history:b'] }))
    await until(() => document.querySelector('table[aria-label="Arms"]') != null, 'the arms table')
    await choose(q<HTMLSelectElement>('select[aria-label="Range"]'), 'step')
    await until(() => s.puts('/api/v1/experiments/choices').length === 1, 'the immediate save of From step')
    expect(s.puts('/api/v1/experiments/choices')[0].body).toMatchObject({ start: 0 })
    const step = q<HTMLInputElement>('input[aria-label="First step"]')
    await typeIn(step, 'abc')
    await act(async () => { step.dispatchEvent(new FocusEvent('focusout', { bubbles: true })); step.blur() })
    await flush()
    expect(text('[role=alert]')).toContain('whole number')
    expect(s.puts('/api/v1/experiments/choices')).toHaveLength(1) // the bad step is not saved
    await typeIn(step, '150')
    await act(async () => { step.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true })) })
    await until(() => s.puts('/api/v1/experiments/choices').length === 2, 'the save')
    expect(s.puts('/api/v1/experiments/choices')[1].body).toMatchObject({ start: 150 })
    await choose(q<HTMLSelectElement>('select[aria-label="Baseline arm"]'), 'rank 32')
    await until(() => s.puts('/api/v1/experiments/choices').length === 3, 'the second save')
    expect(s.puts('/api/v1/experiments/choices')[2].body).toMatchObject({ start: 150, baseline_arm: 'rank 32' })
    await until(() => text('.ex-sec').includes('Saved.'), 'the saved note')
  })
  it('offers the chooser when none of the compared runs is in an experiment', async () => {
    const s = new Server()
    s.on('GET /api/v1/experiments', LIST)
    install(s)
    await mount(createElement(ExperimentSection, { ids: ['history:x', 'history:y'] }))
    await until(() => document.querySelector('select[aria-label="Experiment"]') != null, 'the chooser')
    expect(text('.ex-sec')).toContain('None of the compared runs belongs to an experiment')
    expect(document.querySelector('table[aria-label="Arms"]')).toBeNull()
  })
})

// ---------- Average ----------

const file = (run: string, name: string, kind: string, step: number | null) => ({ key: `${run}::${name}`, name, kind, step, expert: null, size: 1024, modified: 1, url: '' })
const OPTIONS = (busy = false) => ({
  runs: [
    { id: 'history:a', label: 'Run A', job: 'job-a', ok: true, reason: null, live: false, files: [file('history:a', 'a.safetensors', 'final', null), file('history:a', 'a_000100.safetensors', 'step', 100), file('history:a', 'a_000200.safetensors', 'step', 200)], checkpoints: ['history:a::a_000100.safetensors', 'history:a::a_000200.safetensors'] },
    { id: 'history:b', label: 'Run B', job: 'job-b', ok: true, reason: null, live: false, files: [file('history:b', 'b.safetensors', 'final', null)], checkpoints: [] }
  ],
  busy, defaults: { rank: 32, strengths: '1.0, 1.15, 1.3', ema: { mode: 'power', sigma: 0.15, decay: 0.5, end_decay: null, rank: null } }
})
const JOB = (state: string, extra: Record<string, unknown> = {}) => ({ job: { id: 'j1', kind: 'soup', run: 'history:a', state, message: state === 'running' ? 'Averaging layer 3 of 20' : 'Done', started: 1, ended: state === 'running' ? null : 5, seconds: state === 'running' ? null : 4, error: null, result: null, ...extra } })
const DONE = JOB('done', { result: { file: 'job-a_soup_plain.safetensors', url: '/x', saved: '/y', text: 'Averaged 2 files at rank 32.', report: { agreement: 0.97, norm_ratio: 1.02, energy: 0.9 } } })

function averageServer(): Server {
  const s = new Server()
  s.on('GET /api/v1/compare/average/options', () => ({ status: 200, body: OPTIONS() }))
  s.on('GET /api/v1/compare/average/jobs', { busy: false, jobs: [] })
  return s
}
async function mountAverage(s: Server): Promise<{ picked: string[][]; tested: string[] }> {
  install(s)
  const spy = { picked: [] as string[][], tested: [] as string[] }
  await mount(createElement(AveragePanel, { runs: RUNS, onClose: () => undefined, onPick: (run: string, f: string) => { spy.picked.push([run, f]) }, onTest: (run: string) => { spy.tested.push(run) } }))
  await until(() => document.querySelector('[aria-label="Files to average"]') != null, 'the files')
  return spy
}
const goButton = () => button('Average now', q('[aria-label="Seed soup"]'))

describe('Average: Seed soup', () => {
  it('ticks each run\'s final file, confirms with the output named and nothing replaced, then follows the job and offers Test LoRAs and Pick this file', async () => {
    const s = averageServer()
    let polls = 0
    s.on('POST /api/v1/compare/soup', { job: 'j1' }, 202)
    s.on('GET /api/v1/compare/average/jobs/j1', () => ({ status: 200, body: ++polls < 2 ? JOB('running') : DONE }))
    const spy = await mountAverage(s)
    const ticked = [...document.querySelectorAll<HTMLInputElement>('[aria-label="Files to average"] input:checked')].map((i) => i.getAttribute('aria-label'))
    expect(ticked).toEqual(['Average a.safetensors of Run A', 'Average b.safetensors of Run B'])
    await click(goButton())
    expect(dialog().textContent).toContain('Nothing is replaced')
    expect(dialog().textContent).toContain('job-a_soup_plain.safetensors')
    expect(s.posts('/api/v1/compare/soup')).toHaveLength(0) // nothing is sent before the confirm
    await click(button('Average now', dialog()))
    expect(s.posts('/api/v1/compare/soup')[0].body).toEqual({ files: ['history:a::a.safetensors', 'history:b::b.safetensors'], rank: 32, confirm: true })
    await until(() => document.querySelector('[aria-label="Averaging job"]') != null, 'the job')
    expect(text('[aria-label="Averaging job"]')).toContain('Averaging layer 3 of 20')
    await until(() => text('[aria-label="Averaging job"]').includes('job-a_soup_plain.safetensors'), 'the result')
    expect(text('[aria-label="Averaging job"]')).toContain('Agreement 0.97')
    expect(text('[aria-label="Averaging job"]')).toContain('Retained energy 0.9')
    await click(button('Pick this file', q('[aria-label="Averaging job"]')))
    expect(spy.picked).toEqual([['history:a', 'job-a_soup_plain.safetensors']])
    await click(button('Test LoRAs', q('[aria-label="Averaging job"]')))
    expect(spy.tested).toEqual(['history:a'])
  })
  it('shows a mixed soup\'s note once (it is first in the result text and also in `note`)', async () => {
    const NOTE = "This soup mixes configurations, so it is in the race's own files, not in a column."
    const s = averageServer()
    s.on('POST /api/v1/compare/soup', { job: 'j1', note: NOTE }, 202)
    s.on('GET /api/v1/compare/average/jobs/j1', JOB('done', { result: { file: 'job_soup_plain.safetensors', url: '/x', saved: '/y', text: `${NOTE} Averaged 2 files at rank 32.`, report: {}, note: NOTE } }))
    await mountAverage(s)
    await click(goButton())
    await click(button('Average now', dialog()))
    await until(() => text('[aria-label="Averaging job"]').includes('job_soup_plain.safetensors'), 'the result')
    expect(text('[aria-label="Averaging job"]').split('not in a column').length).toBe(2)
  })
  it('needs two files, and shows another averaging job busy with its progress', async () => {
    const s = new Server()
    s.on('GET /api/v1/compare/average/options', () => ({ status: 200, body: OPTIONS(true) }))
    s.on('GET /api/v1/compare/average/jobs', { busy: true, jobs: [JOB('running').job] })
    s.on('GET /api/v1/compare/average/jobs/j1', JOB('running'))
    await mountAverage(s)
    await until(() => document.querySelector('[aria-label="Averaging job"]') != null, 'the running job')
    expect(text('[aria-label="Averaging job"]')).toContain('Averaging layer 3 of 20')
    expect(goButton().disabled).toBe(true)
    await click(q('[aria-label="Average b.safetensors of Run B"]')) // untick one: fewer than 2 files
    expect(text('[aria-label="Seed soup"]')).toContain('Tick at least 2 files.')
  })
  it('shows a busy refusal from the server in plain words', async () => {
    const s = averageServer()
    s.on('POST /api/v1/compare/soup', { error: 'busy', message: 'Another averaging job is running.' }, 409)
    await mountAverage(s)
    await click(goButton())
    await click(button('Average now', dialog()))
    await until(() => document.querySelector('.ex-panel [role=alert]') != null, 'the message')
    expect(text('.ex-panel [role=alert]')).toContain('Another averaging job (Seed soup or Post-hoc EMA) is running; wait for it to finish.')
  })
})

describe('Average: probe-selected soup run', () => {
  const CHECK = {
    ok: true, can_queue: true, source: { id: 'history:a', label: 'Run A', job: 'job-a' }, job: 'job-a-soup',
    files: [{ key: 'history:a::a.safetensors', run: 'history:a', name: 'a.safetensors' }, { key: 'history:b::b.safetensors', run: 'history:b', name: 'b.safetensors' }],
    rank: 32, strengths: '1, 1.15, 1.3', refusal: null, start: [], queue: [], warnings: ['The probe prompts are the first run\'s.'], notes: []
  }
  async function openRun(s: Server) {
    s.on('POST /api/v1/compare/soup-run/check', CHECK)
    await mountAverage(s)
    await click(button('Soup run'))
    await until(() => document.querySelector('[aria-label="Check"]')?.textContent?.includes('come from') === true, 'the check')
  }
  it('shows the check first (source, job name, warnings), then a confirm, and sends the start key', async () => {
    const s = averageServer()
    s.on('POST /api/v1/compare/soup-run', { started: true, run: 'history:new', entry: null, message: 'Started the soup run.', notices: [], repeat: false })
    await openRun(s)
    expect(text('[aria-label="Check"]')).toContain('Run A')
    expect(text('[aria-label="Check"]')).toContain('job-a-soup')
    expect(text('[aria-label="Check"]')).toContain('The probe prompts are the first run')
    expect(s.posts('/api/v1/compare/soup-run/check')[0].body).toEqual({ files: ['history:a::a.safetensors', 'history:b::b.safetensors'], rank: 32, strengths: '1.0, 1.15, 1.3' })
    await click(button('Start now', q('[aria-label="Probe-selected soup run"]')))
    expect(dialog().textContent).toContain('Start the soup run now?')
    expect(s.posts('/api/v1/compare/soup-run')).toHaveLength(0)
    await click(button('Start now', dialog()))
    const body = s.posts('/api/v1/compare/soup-run')[0].body
    expect(body).toMatchObject({ start: 'now', confirm: true, files: ['history:a::a.safetensors', 'history:b::b.safetensors'] })
    expect(String(body.start_key)).toMatch(/^[A-Za-z0-9_-]{8,80}$/)
    expect(document.querySelector('.rz-dialog')).toBeNull()
    expect(text('[aria-label="Probe-selected soup run"]')).toContain('Started the soup run.')
    expect(q<HTMLAnchorElement>('[aria-label="Probe-selected soup run"] a').getAttribute('href')).toBe('/app/runs/history%3Anew')
  })
  it('shows the check\'s notes line (whose settings a mixed soup run uses)', async () => {
    const s = averageServer()
    s.on('POST /api/v1/compare/soup-run/check', { ...CHECK, notes: ['The soup run uses the settings of My race: fast.'] })
    await mountAverage(s)
    await click(button('Soup run'))
    await until(() => text('[aria-label="Check"]').includes('uses the settings of My race: fast'), 'the notes')
    expect(text('[aria-label="Check"]').split('uses the settings of').length).toBe(2)
  })
  it('disables Start now and Add to queue with the reasons the check gives, and shows a refusal', async () => {
    const s = averageServer()
    s.on('POST /api/v1/compare/soup-run/check', { ...CHECK, ok: false, can_queue: false, refusal: 'These settings were not all recorded.', start: ['A LoRA test is running.'], queue: ['The queue is full.'] })
    await mountAverage(s)
    await click(button('Soup run'))
    await until(() => document.querySelector('[aria-label="Check"]')?.textContent?.includes('not all recorded') === true, 'the refusal')
    expect(button('Start now', q('[aria-label="Probe-selected soup run"]')).disabled).toBe(true)
    expect(button('Add to queue', q('[aria-label="Probe-selected soup run"]')).disabled).toBe(true)
    expect(text('[aria-label="Check"]')).toContain('Start now: A LoRA test is running.')
  })
  it('keeps the start key after a 502 "may have started" and sends the same one on the next press; never says not started', async () => {
    const s = averageServer()
    let n = 0
    s.on('POST /api/v1/compare/soup-run', () => (++n === 1
      ? { status: 502, body: { error: 'unknown', started: null, message: 'The run may have started. Look at Runs and the queue before you try again.' } }
      : { status: 200, body: { started: false, run: null, entry: 'queue:9', message: 'Added to the queue.', notices: [], repeat: true } }))
    await openRun(s)
    await click(button('Add to queue', q('[aria-label="Probe-selected soup run"]')))
    await click(button('Add to queue', dialog()))
    const first = s.posts('/api/v1/compare/soup-run')[0].body
    expect(first.start).toBe('queue')
    expect(text('[aria-label="Probe-selected soup run"]')).toContain('may have started')
    expect(text('[aria-label="Probe-selected soup run"]')).not.toMatch(/not started/i)
    expect(q<HTMLAnchorElement>('[aria-label="Probe-selected soup run"] a').getAttribute('href')).toBe('/app/runs')
    await unmount() // the panel is closed: the key lives outside it
    s.calls.length = 0
    const s2 = s
    install(s2)
    await mount(createElement(AveragePanel, { runs: RUNS, onClose: () => undefined, onPick: () => undefined, onTest: () => undefined }))
    await until(() => document.querySelector('[aria-label="Files to average"]') != null, 'the files')
    await click(button('Soup run'))
    await until(() => document.querySelector('[aria-label="Check"]')?.textContent?.includes('come from') === true, 'the check')
    await click(button('Add to queue', q('[aria-label="Probe-selected soup run"]')))
    expect(dialog().textContent).toContain('waiting for its answer')
    await click(button('Add to queue', dialog()))
    expect(s.posts('/api/v1/compare/soup-run')[0].body.start_key).toBe(first.start_key)
  })
  it('treats a lost reply as "may have started" too, with the same key afterwards', async () => {
    const s = averageServer()
    let n = 0
    s.on('POST /api/v1/compare/soup-run', () => (++n === 1 ? new TypeError('Failed to fetch') : { status: 200, body: { started: true, run: 'history:new', entry: null, message: 'Started.', notices: [], repeat: true } }))
    await openRun(s)
    await click(button('Start now', q('[aria-label="Probe-selected soup run"]')))
    await click(button('Start now', dialog()))
    expect(text('[aria-label="Probe-selected soup run"]')).toContain('may have started or been queued')
    await click(button('Start now', q('[aria-label="Probe-selected soup run"]')))
    await click(button('Start now', dialog()))
    const [a, b] = s.posts('/api/v1/compare/soup-run')
    expect(b.body.start_key).toBe(a.body.start_key)
  })
})

describe('Average: post-hoc EMA', () => {
  it('sends this run\'s checkpoints with power mode after a confirm that names the file, then follows the job', async () => {
    const s = averageServer()
    s.on('POST /api/v1/runs/history%3Aa/ema', { job: 'j1' }, 202)
    s.on('GET /api/v1/compare/average/jobs/j1', JOB('done', { kind: 'ema', result: { file: 'job-a_posthoc_ema_sr0.15.safetensors', url: '/x', saved: '/y', text: 'EMA.', report: { agreement: 0.9 } } }))
    await mountAverage(s)
    await click(button('Post-hoc EMA'))
    expect(q<HTMLInputElement>('input[name="ema-files"]').checked).toBe(true)
    await click(button('Make EMA'))
    expect(dialog().textContent).toContain('job-a_posthoc_ema_sr0.15.safetensors')
    await click(button('Make EMA', dialog()))
    expect(s.posts('/api/v1/runs/history%3Aa/ema')[0].body).toEqual({ files: 'checkpoints', mode: 'power', sigma: 0.15, rank: null, confirm: true })
    await until(() => text('[aria-label="Averaging job"]').includes('job-a_posthoc_ema_sr0.15.safetensors'), 'the result')
  })
  it('sends picked checkpoints with decay and an end decay, and refuses a bad sigma before anything is sent', async () => {
    const s = averageServer()
    s.on('POST /api/v1/runs/history%3Aa/ema', { job: 'j1' }, 202)
    s.on('GET /api/v1/compare/average/jobs/j1', JOB('running'))
    await mountAverage(s)
    await click(button('Post-hoc EMA'))
    await typeIn(q<HTMLInputElement>('input[aria-label="Sigma"]'), '0.5')
    expect(text('[aria-label="Post-hoc EMA"]')).toContain('Sigma is a number from 0.01 to 0.28.')
    expect(button('Make EMA').disabled).toBe(true)
    await typeIn(q<HTMLInputElement>('input[aria-label="Sigma"]'), '0.15')
    await click(q<HTMLInputElement>('input[name="ema-files"]:not(:checked)'))
    await click(q('input[aria-label="Checkpoint a_000100.safetensors"]'))
    await click(q('input[aria-label="Checkpoint a_000200.safetensors"]'))
    await click(q<HTMLInputElement>('input[name="ema-mode"]:not(:checked)'))
    await typeIn(q<HTMLInputElement>('input[aria-label="Decay"]'), '0.9')
    await typeIn(q<HTMLInputElement>('input[aria-label="End decay"]'), '0.99')
    await typeIn(q<HTMLInputElement>('input[aria-label="EMA rank"]'), '0')
    await click(button('Make EMA'))
    await click(button('Make EMA', dialog()))
    expect(s.posts('/api/v1/runs/history%3Aa/ema')[0].body).toEqual({ files: ['history:a::a_000100.safetensors', 'history:a::a_000200.safetensors'], mode: 'decay', decay: 0.9, end_decay: 0.99, rank: 0, confirm: true })
  })
})

// ---------- Score sample folders ----------

const SCORE_CHECK = {
  ok: true,
  runs: [{ name: 'Run A', source: 'run', id: 'history:a', path: null, ok: true, reason: null, pictures: 8, face: 4, body: 4, both: 0, steps: [0, 100] }, { name: 'one', source: 'folder', id: null, path: 'C:\\pics\\one', ok: true, reason: null, pictures: 5, face: 5, body: 0, both: 0, steps: null }],
  baseline: null, refs: { from: 'history:a', face: 3, body: 2, missing: null, typed: false }, pictures: 13, face_pictures: 9, body_pictures: 4, estimate_s: 120,
  gpu: { device: 'cpu', free: true, held_by: null }, refusals: [], notes: ['The references come from Run A.'], face_weight: 0.7
}
const SCORE_RUN = (state: string) => ({
  id: 'sf1', state, created: 1, device: 'cpu', names: ['Run A', 'one'], text: state === 'scoring' ? 'Scoring 4 of 13' : null, stopping: false, frac: state === 'scoring' ? 0.3 : 1,
  sources: [], baseline: null, face_weight: 0.7, summary: ['run   face   body', 'Run A   72.0   65.0'], error: null, workbook: state === 'done' ? '/api/v1/compare/score-folders/sf1/workbook' : null,
  by_step: state === 'done' ? [{ run: 'Run A', step: 0, face: 0.3, gold: null, body: null, n_face: 1, n_body: 0 }, { run: 'Run A', step: 100, face: 0.6, gold: null, body: null, n_face: 1, n_body: 0 }] : [], pictures: 13
})

function scoreServer(): Server {
  const s = new Server()
  s.on('GET /api/v1/train/options', { gpus: [{ id: 'cpu', label: 'cpu', name: null, vram_gb: null }, { id: 'cuda:0', label: 'cuda:0', name: 'RTX', vram_gb: 24 }] })
  s.on('GET /api/v1/compare/score-folders', { runs: [{ id: 'sf0', state: 'done', created: 1, device: 'cpu', names: ['Older'], text: null, stopping: false, frac: 1 }], live: null })
  s.on('POST /api/v1/compare/score-folders/check', SCORE_CHECK)
  return s
}
async function mountScore(s: Server): Promise<void> {
  install(s)
  await mount(createElement(ScorePanel, { runs: RUNS, onClose: () => undefined }))
  await until(() => document.querySelector('textarea[aria-label="Folders"]') != null, 'the panel')
}

describe('Score sample folders', () => {
  it('checks first (rows, estimate, GPU), and asks for the full path of a folder', async () => {
    const s = scoreServer()
    await mountScore(s)
    expect(button('Check').disabled).toBe(false)
    await typeIn(q<HTMLTextAreaElement>('textarea[aria-label="Folders"]'), 'pics/one')
    expect(text('.ex-panel')).toContain('The full path is needed: pics/one')
    expect(button('Check').disabled).toBe(true)
    await typeIn(q<HTMLTextAreaElement>('textarea[aria-label="Folders"]'), 'C:\\pics\\one')
    await click(button('Check'))
    await until(() => text('[aria-label="Check"]').includes('13 pictures'), 'the answer')
    expect(s.posts('/api/v1/compare/score-folders/check')[0].body).toEqual({ runs: ['history:a', 'history:b'], folders: [{ path: 'C:\\pics\\one' }], gpu: 'cpu', face_weight: 70 })
    expect(text('[aria-label="Check"]')).toContain('about 2 min')
    expect(text('[aria-label="Check"]')).toContain('On the CPU')
    expect(text('[aria-label="Check"]')).toContain('one')
    expect(button('Score').disabled).toBe(false)
    await typeIn(q<HTMLTextAreaElement>('textarea[aria-label="Folders"]'), 'C:\\pics\\two') // the draft changed: the check no longer holds
    expect(button('Score').disabled).toBe(true)
  })
  it('lists a GPU that is held, and does not offer Score when the check refuses', async () => {
    const s = scoreServer()
    s.on('POST /api/v1/compare/score-folders/check', { ...SCORE_CHECK, ok: false, refusals: ['cuda:0 is held by a training run.'], gpu: { device: 'cuda:0', free: false, held_by: 'a training run' } })
    await mountScore(s)
    await click(button('Check'))
    await until(() => text('[aria-label="Check"]').includes('held by a training run'), 'the answer')
    expect(button('Score').disabled).toBe(true)
  })
  it('scores after a confirm, repeats the same key after a lost reply, then follows it and shows the results (chart or table) and the workbook', async () => {
    const s = scoreServer()
    let n = 0
    s.on('POST /api/v1/compare/score-folders', () => (++n === 1 ? new TypeError('Failed to fetch') : { status: 200, body: { id: 'sf1', message: 'Scoring started.', repeat: true } }))
    let polls = 0
    s.on('GET /api/v1/compare/score-folders/sf1', () => ({ status: 200, body: SCORE_RUN(++polls < 2 ? 'scoring' : 'done') }))
    await mountScore(s)
    await click(button('Check'))
    await until(() => text('[aria-label="Check"]').includes('13 pictures'), 'the answer')
    await click(button('Score'))
    expect(dialog().textContent).toContain('13 pictures')
    expect(dialog().textContent).toContain('Folders are only read')
    expect(s.posts('/api/v1/compare/score-folders')).toHaveLength(0)
    await click(button('Score', dialog()))
    expect(text('.ex-panel')).toContain('may have started')
    await click(button('Score'))
    await click(button('Score', dialog()))
    const [a, b] = s.posts('/api/v1/compare/score-folders')
    expect(b.body.start_key).toBe(a.body.start_key)
    expect(String(a.body.start_key)).toMatch(/^[A-Za-z0-9_-]{8,80}$/)
    await until(() => document.querySelector('[aria-label="Scoring"]') != null, 'the scoring')
    await until(() => document.querySelector('[aria-label="Summary"]') != null, 'the results')
    expect(text('[aria-label="Summary"]')).toContain('Run A   72.0')
    expect(document.querySelector('[role=img][aria-label$="score by step of the scored runs and folders"]')).not.toBeNull()
    await click(button('Table', q('[aria-label="Scoring"]')))
    expect(text('table[aria-label="Scores by step"]')).toContain('0.60')
    expect(q<HTMLAnchorElement>('[aria-label="Scoring"] a[download]').getAttribute('href')).toBe('/api/v1/compare/score-folders/sf1/workbook')
  })
  it('stops a running scoring after a confirm', async () => {
    const s = scoreServer()
    s.on('GET /api/v1/compare/score-folders/sf0', SCORE_RUN('scoring'))
    s.on('POST /api/v1/compare/score-folders/sf0/stop', { ok: true })
    await mountScore(s)
    await until(() => document.querySelector('.ex-earlier') != null, 'the earlier list')
    await click(q('.ex-earlier'))
    await until(() => document.querySelector('.ex-stop') != null, 'the running scoring')
    expect(text('[aria-label="Scoring"]')).toContain('Scoring 4 of 13')
    await click(q('.ex-stop'))
    expect(s.posts('/api/v1/compare/score-folders/sf0/stop')).toHaveLength(0)
    await click(button('Stop', dialog()))
    expect(s.posts('/api/v1/compare/score-folders/sf0/stop')[0].body).toEqual({ confirm: true })
  })
})

// ---------- the model card and the upload ----------

const CARD = (over: Record<string, unknown> = {}) => ({
  file: 'a.safetensors', step: 300, files: [{ name: 'a.safetensors', step: 300, final: true, size: 1288 }],
  defaults: { title: 'LoRA', repo_file: 'lora.safetensors', trigger_word: '', description: '', license_id: '', license_name: '', license_link: '', widget_prompt: '', include_scores: false, images: [] },
  licenses: [{ id: '', label: 'Not chosen' }, { id: 'other', label: 'Other' }, { id: 'mit', label: 'MIT' }],
  pictures: [{ key: 'step000300_face_1.png', step: 300, url: '/api/v1/runs/history:a/files/probes/step000300_face_1.png' }, { key: 'step000300_body_1.png', step: 300, url: '/api/v1/runs/history:a/files/probes/step000300_body_1.png' }],
  pictures_at_step: true, scores: null, card: { exists: false, ready: false }, job_name_warning: false, saved_login: false, live: false, ...over
})
const WRITTEN = { files: [{ name: 'README.md', size: 1200 }, { name: 'lora.safetensors', size: 1288 }], readme: '---\nx\n---\n# T', readme_body: '# T\n<img src=x onerror="alert(1)">\n', civitai: 'civitai.txt', manifest_hash: 'fp1', card: { exists: true, ready: true }, file_url: '/x/', never_uploaded: ['civitai.txt', 'card.json'] }
const PLAN = { repo_id: 'demo/new-repo', exists: false, visibility: null, will_create: true, private: true, files: [{ name: 'README.md', size: 1200 }, { name: 'lora.safetensors', size: 1288 }], readme_replaced: false, public_warning: false, manifest_hash: 'h1' }
const CARD_PATH = '/api/v1/runs/history%3Aa/card'

function cardServer(card = CARD()): Server {
  const s = new Server()
  s.on(`GET ${CARD_PATH}`, card)
  s.on(`POST ${CARD_PATH}`, WRITTEN)
  s.on(`POST ${CARD_PATH}/upload/plan`, PLAN)
  return s
}
async function openCard(s: Server): Promise<void> {
  install(s)
  await mount(createElement(CardSection, { id: 'history:a', file: 'a.safetensors' }))
  await click(button('Model card'))
  await until(() => document.querySelector('input[aria-label="Title"]') != null, 'the form')
}
const fakeToken = 'hf_demo_not_real'

describe('Pick this file: Model card', () => {
  it('starts from the file\'s defaults, lists selectable pictures, writes the card and shows the README as text only', async () => {
    const s = cardServer()
    await openCard(s)
    expect(s.gets(CARD_PATH)[0].query).toBe('file=a.safetensors')
    expect(q<HTMLInputElement>('input[aria-label="Title"]').value).toBe('LoRA')
    expect(q<HTMLInputElement>('input[aria-label="File name in the repo"]').value).toBe('lora.safetensors')
    expect(q<HTMLInputElement>('input[aria-label="Include the scores"]').disabled).toBe(true)
    expect(document.querySelectorAll('.ex-pic')).toHaveLength(2)
    expect(button('Upload to Hugging Face').disabled).toBe(true) // no card yet
    await typeIn(q<HTMLInputElement>('input[aria-label="Title"]'), 'My LoRA')
    await click(q('input[aria-label="Picture step000300_face_1.png"]'))
    await click(button('Write the card'))
    await until(() => document.querySelector('.ex-readme') != null, 'the preview')
    expect(s.posts(CARD_PATH)[0].body).toMatchObject({ file: 'a.safetensors', title: 'My LoRA', images: ['step000300_face_1.png'], replace_existing: false, confirm: true })
    expect(q('.ex-readme').textContent).toContain('<img src=x onerror="alert(1)">') // shown as text
    expect(document.querySelector('.ex-readme img')).toBeNull()
    expect(text('.ex-written')).toContain('README.md (1 KB)')
    expect(button('Upload to Hugging Face').disabled).toBe(false)
  })
  it('lists the privacy refusals and offers the job name switch when only that was found', async () => {
    const s = cardServer()
    s.on(`POST ${CARD_PATH}`, { error: 'privacy', message: 'The card was not finished: it has problems.', problems: [{ level: 'warn', where: 'README', message: 'The job name shows.' }], only_job_name: true }, 400)
    await openCard(s)
    await click(button('Write the card'))
    await until(() => document.querySelector('.ex-cardform [role=alert]') != null, 'the refusal')
    expect(text('.ex-cardform')).toContain('The job name shows.')
    expect(text('.ex-cardform')).toContain('Tick "Allow the job name"')
    await click(q('input[aria-label="Allow the job name"]'))
    s.on(`POST ${CARD_PATH}`, WRITTEN)
    await click(button('Write the card'))
    await until(() => document.querySelector('.ex-readme') != null, 'the preview')
    expect(s.posts(CARD_PATH)[1].body).toMatchObject({ allow_job_name: true })
  })
  it('asks before it replaces a card that is there', async () => {
    const s = cardServer(CARD({ card: { exists: true, ready: true } }))
    await openCard(s)
    await click(button('Write the card'))
    expect(dialog().textContent).toContain('Replace the card?')
    expect(s.posts(CARD_PATH)).toHaveLength(0)
    await click(button('Replace the card', dialog()))
    await until(() => s.posts(CARD_PATH).length === 1, 'the write')
    expect(s.posts(CARD_PATH)[0].body).toMatchObject({ replace_existing: true })
  })
  it('asks for the licence name when "other" is chosen', async () => {
    const s = cardServer()
    await openCard(s)
    await choose(q<HTMLSelectElement>('select[aria-label="Licence"]'), 'other')
    expect(text('.ex-cardform')).toContain('Give the licence a name')
    expect(button('Write the card').disabled).toBe(true)
    await typeIn(q<HTMLInputElement>('input[aria-label="Licence name"]'), 'Mine')
    expect(button('Write the card').disabled).toBe(false)
  })
})

describe('Pick this file: Upload to Hugging Face', () => {
  async function toPlan(s: Server, repo = 'demo/new-repo'): Promise<void> {
    await openCard(cardOnly(s))
    await click(button('Upload to Hugging Face'))
    await typeIn(q<HTMLInputElement>('input[aria-label="Repo"]', dialog()), repo)
    await typeIn(q<HTMLInputElement>('input[aria-label="Hugging Face token"]', dialog()), fakeToken)
    await click(button('Plan', dialog()))
    await until(() => document.querySelector('[aria-label="The plan"]') != null, 'the plan')
  }
  const cardOnly = (s: Server) => { s.on(`GET ${CARD_PATH}`, CARD({ card: { exists: true, ready: true } })); return s }

  it('plans first (nothing is created), shows the facts, then confirms them again before it uploads', async () => {
    const s = cardServer()
    await toPlan(s)
    const planCall = s.posts(`${CARD_PATH}/upload/plan`)[0].body
    expect(planCall).toEqual({ repo_id: 'demo/new-repo', private: true, allow_job_name: false, token: fakeToken })
    expect(text('[aria-label="The plan"]')).toContain('does not exist: it will be created as private')
    expect(text('[aria-label="The plan"]')).toContain('README.md (1 KB)')
    expect(s.posts(`${CARD_PATH}/upload`)).toHaveLength(0)
    await click(button('Upload', dialog()))
    const confirm = [...document.querySelectorAll<HTMLElement>('.rz-dialog')].pop()!
    expect(confirm.textContent).toContain('Upload these files?')
    expect(confirm.textContent).toContain('will be created as private')
    expect(s.posts(`${CARD_PATH}/upload`)).toHaveLength(0)
  })
  it('warns when the repo will be public and says an existing repo keeps its visibility', async () => {
    const s = cardServer()
    s.on(`POST ${CARD_PATH}/upload/plan`, { ...PLAN, exists: true, visibility: 'public', will_create: false, readme_replaced: true, public_warning: true })
    await toPlan(s, 'demo/existing')
    expect(text('[aria-label="The plan"]')).toContain('exists and is public. Its visibility is kept.')
    expect(text('[aria-label="The plan"]')).toContain('README in the repo is replaced')
    expect(text('[aria-label="The plan"]')).toContain('This repo is public')
  })
  it('has no token box when a login is saved, and no token in the plan call', async () => {
    const s = cardServer()
    s.on(`GET ${CARD_PATH}`, CARD({ card: { exists: true, ready: true }, saved_login: true }))
    await openCard(s)
    await click(button('Upload to Hugging Face'))
    expect(document.querySelector('input[aria-label="Hugging Face token"]')).toBeNull()
    await typeIn(q<HTMLInputElement>('input[aria-label="Repo"]', dialog()), 'demo/new-repo')
    await click(button('Plan', dialog()))
    await until(() => document.querySelector('[aria-label="The plan"]') != null, 'the plan')
    expect(s.posts(`${CARD_PATH}/upload/plan`)[0].body).not.toHaveProperty('token')
  })
  it('keeps the upload key after a lost reply, keeps the typed token only while the dialog is open, and clears it when the upload is accepted', async () => {
    const s = cardServer()
    let n = 0
    s.on(`POST ${CARD_PATH}/upload`, () => (++n === 1 ? new TypeError('Failed to fetch') : { status: 202, body: { job: { id: 'u1', run: 'history:a', repo_id: 'demo/new-repo', state: 'uploading' }, repeat: true } }))
    s.on(`GET ${CARD_PATH}/upload/jobs/u1`, { job: { id: 'u1', run: 'history:a', repo_id: 'demo/new-repo', state: 'done', outcome: 'done', url: 'https://huggingface.co/demo/new-repo', message: null, started: 1, ended: 2 } })
    await toPlan(s)
    await click(button('Upload', dialog()))
    const ask = () => [...document.querySelectorAll<HTMLElement>('.rz-dialog')].pop()!
    await click(button('Upload', ask()))
    const first = s.posts(`${CARD_PATH}/upload`)[0].body
    expect(first).toMatchObject({ repo_id: 'demo/new-repo', private: true, manifest_hash: 'h1', confirm: true, token: fakeToken })
    expect(String(first.upload_key)).toMatch(/^[A-Za-z0-9_-]{8,80}$/)
    expect(text('.rz-dialog')).toContain('may have started')
    expect(text('.rz-dialog').match(/may have started/g)).toHaveLength(1) // said once, not doubled
    expect(text('.rz-dialog')).not.toContain('Type the token again')
    expect(storageDump()).not.toContain(fakeToken)
    // the retry: the same key, and the token is still in the open dialog's own field
    expect(q<HTMLInputElement>('input[aria-label="Hugging Face token"]').value).toBe(fakeToken)
    await click(button('Upload', dialog()))
    await click(button('Upload', ask()))
    const second = s.posts(`${CARD_PATH}/upload`)[1].body
    expect(second.upload_key).toBe(first.upload_key)
    await until(() => text('.rz-dialog').includes('Uploaded to demo/new-repo.'), 'the outcome')
    expect(document.querySelector('input[aria-label="Hugging Face token"]')).toBeNull() // gone once the upload was accepted
    expect(document.body.innerHTML).not.toContain(fakeToken)
    expect(storageDump()).not.toContain(fakeToken)
    expect(q<HTMLAnchorElement>('.rz-dialog a').getAttribute('href')).toBe('https://huggingface.co/demo/new-repo')
    expect(q<HTMLAnchorElement>('.rz-dialog a').getAttribute('rel')).toContain('noopener')
  })
  it('after the dialog closes a retry needs the token again, and the key is still the same', async () => {
    const s = cardServer()
    s.on(`POST ${CARD_PATH}/upload`, { status: 502, body: { error: 'unknown', message: 'The upload may have started: check the repo before trying again.' } } as unknown as Reply1)
    await toPlan(s)
    await click(button('Upload', dialog()))
    const ask = () => [...document.querySelectorAll<HTMLElement>('.rz-dialog')].pop()!
    await click(button('Upload', ask()))
    const first = s.posts(`${CARD_PATH}/upload`)[0].body
    expect(text('.rz-dialog')).toContain('may have started')
    expect(text('.rz-dialog')).not.toMatch(/nothing was uploaded/i)
    await click(button('Cancel', dialog())) // the dialog closes: the token goes with it
    expect(document.querySelector('.rz-dialog')).toBeNull()
    expect(storageDump()).not.toContain(fakeToken)
    await click(button('Upload to Hugging Face'))
    expect(q<HTMLInputElement>('input[aria-label="Hugging Face token"]', dialog()).value).toBe('') // typed again
    await typeIn(q<HTMLInputElement>('input[aria-label="Repo"]', dialog()), 'demo/new-repo')
    await typeIn(q<HTMLInputElement>('input[aria-label="Hugging Face token"]', dialog()), fakeToken)
    await click(button('Plan', dialog()))
    await until(() => document.querySelector('[aria-label="The plan"]') != null, 'the plan')
    expect(text('[aria-label="The plan"]')).toContain('waiting for its answer')
    await click(button('Upload', dialog()))
    await click(button('Upload', ask()))
    expect(s.posts(`${CARD_PATH}/upload`)[1].body.upload_key).toBe(first.upload_key)
  })
  it.each([
    ['failed_nothing_uploaded', 'Nothing was uploaded.'],
    ['repo_created_nothing_uploaded', 'was created, but nothing was uploaded'],
    ['repo_may_exist_nothing_uploaded', 'may exist: look at the repo and its visibility first'],
    ['may_have_uploaded', 'check the repo demo/new-repo before trying again']
  ])('words the outcome %s and never retries by itself', async (outcome, words) => {
    const s = cardServer()
    s.on(`POST ${CARD_PATH}/upload`, { job: { id: 'u1', run: 'history:a', repo_id: 'demo/new-repo', state: 'uploading' }, repeat: false }, 202)
    s.on(`GET ${CARD_PATH}/upload/jobs/u1`, { job: { id: 'u1', run: 'history:a', repo_id: 'demo/new-repo', state: 'failed', outcome, url: null, message: 'The hub said no.', started: 1, ended: 2 } })
    await toPlan(s)
    await click(button('Upload', dialog()))
    await click(button('Upload', [...document.querySelectorAll<HTMLElement>('.rz-dialog')].pop()!))
    await until(() => text('.rz-dialog').includes(words), 'the outcome')
    await advance(10000)
    await flush()
    expect(s.posts(`${CARD_PATH}/upload`)).toHaveLength(1)
    expect(document.querySelector('.rz-dialog a')).toBeNull() // no repo link unless it was done
  })
  it('shows a busy refusal and a changed card plainly', async () => {
    const s = cardServer()
    s.on(`POST ${CARD_PATH}/upload`, { error: 'changed', message: 'The card changed after the plan. Nothing was uploaded: plan again.' }, 409)
    await toPlan(s)
    await click(button('Upload', dialog()))
    await click(button('Upload', [...document.querySelectorAll<HTMLElement>('.rz-dialog')].pop()!))
    await until(() => text('.rz-dialog').includes('plan again'), 'the refusal')
    expect(text('.rz-dialog')).toContain('Nothing was uploaded')
  })
})

type Reply1 = (b: Record<string, unknown>, q: URLSearchParams) => Answer

// ---------- the review fixes ----------

const SR_CHECK = {
  ok: true, can_queue: true, source: { id: 'history:a', label: 'Run A', job: 'job-a' }, job: 'job-a-soup',
  files: [{ key: 'history:a::a.safetensors', run: 'history:a', name: 'a.safetensors' }, { key: 'history:b::b.safetensors', run: 'history:b', name: 'b.safetensors' }],
  rank: 32, strengths: '1, 1.15, 1.3', refusal: null, start: [], queue: [], warnings: [], notes: []
}

describe('Review fixes: keys and replace', () => {
  it('a stale "no card yet" view: the 409 exists opens the replace confirm, and Replace sends replace_existing', async () => {
    const s = cardServer()
    let n = 0
    s.on(`POST ${CARD_PATH}`, () => (++n === 1 ? { status: 409, body: { error: 'exists', message: 'A card is already there.' } } : { status: 200, body: WRITTEN }))
    await openCard(s)
    await click(button('Write the card'))
    expect(dialog().textContent).toContain('Replace the card?')
    expect(s.posts(CARD_PATH)[0].body).toMatchObject({ replace_existing: false })
    await click(button('Replace the card', dialog()))
    await until(() => document.querySelector('.ex-readme') != null, 'the preview')
    expect(s.posts(CARD_PATH)[1].body).toMatchObject({ replace_existing: true })
    expect(document.querySelector('.rz-dialog')).toBeNull()
  })
  it('a start key of an unknown outcome is kept for its own body: A lost, B started, A again repeats A\'s key', async () => {
    const s = averageServer()
    s.on('POST /api/v1/compare/soup-run/check', SR_CHECK)
    let n = 0
    s.on('POST /api/v1/compare/soup-run', () => (++n === 1 ? new TypeError('Failed to fetch') : { status: 200, body: { started: true, run: 'history:new', entry: null, message: 'Started.', notices: [], repeat: false } }))
    await mountAverage(s)
    await click(button('Soup run'))
    const checked = () => until(() => (document.querySelector('[aria-label="Check"]')?.textContent ?? '').includes('come from'), 'the check')
    await checked()
    const press = async () => { await click(button('Start now', q('[aria-label="Probe-selected soup run"]'))); await click(button('Start now', dialog())) }
    await press() // A: lost
    await typeIn(q<HTMLInputElement>('input[aria-label="Strengths"]'), '1.0')
    await checked()
    await press() // B: started
    await typeIn(q<HTMLInputElement>('input[aria-label="Strengths"]'), '1.0, 1.15, 1.3')
    await checked()
    await press() // A again
    const [a, b, c] = s.posts('/api/v1/compare/soup-run')
    expect(b.body.start_key).not.toBe(a.body.start_key)
    expect(c.body.start_key).toBe(a.body.start_key)
  })
})

describe('Review fixes: Average', () => {
  const jobsRoute = (s: Server, list: () => unknown[]) => s.on('GET /api/v1/compare/average/jobs', () => ({ status: 200, body: { busy: false, jobs: list() } }))
  it('reloads the options and the jobs when the followed job ends, so Average now is not stuck disabled, and a finished job is not followed again', async () => {
    const s = new Server()
    let optionsCalls = 0
    s.on('GET /api/v1/compare/average/options', () => ({ status: 200, body: OPTIONS(++optionsCalls === 1) }))
    let over = false
    jobsRoute(s, () => [over ? JOB('done').job : JOB('running').job])
    let polls = 0
    s.on('GET /api/v1/compare/average/jobs/j1', () => { if (++polls >= 2) over = true; return { status: 200, body: polls >= 2 ? DONE : JOB('running') } })
    await mountAverage(s)
    await until(() => text('[aria-label="Averaging job"]').includes('job-a_soup_plain.safetensors'), 'the finished job')
    expect(optionsCalls).toBeGreaterThanOrEqual(2)
    expect(s.gets('/api/v1/compare/average/jobs').length).toBeGreaterThanOrEqual(2)
    expect(goButton().disabled).toBe(false)
    await click(button('Average something else'))
    expect(document.querySelector('[aria-label="Averaging job"]')).toBeNull()
    const before = s.gets('/api/v1/compare/average/jobs/j1').length
    await advance(5000)
    await flush()
    expect(document.querySelector('[aria-label="Averaging job"]')).toBeNull()
    expect(s.gets('/api/v1/compare/average/jobs/j1').length).toBe(before)
  })
  it('a job of another comparison shows its result with a note and no Pick or Test buttons', async () => {
    const s = averageServer()
    jobsRoute(s, () => [JOB('running', { run: 'history:zzz' }).job])
    s.on('GET /api/v1/compare/average/jobs/j1', JOB('done', { run: 'history:zzz', result: { file: 'z.safetensors', url: '/x', saved: '/y', text: 'x', report: null } }))
    await mountAverage(s)
    await until(() => text('[aria-label="Averaging job"]').includes('z.safetensors'), 'the result')
    expect(text('[aria-label="Averaging job"]')).toContain('From another comparison')
    expect([...document.querySelectorAll('[aria-label="Averaging job"] button')].map((b) => b.textContent)).not.toContain('Pick this file')
    expect([...document.querySelectorAll('[aria-label="Averaging job"] button')].map((b) => b.textContent)).not.toContain('Test LoRAs')
  })
  it('a lost reply of Average now says it may have started and follows a running job it then finds', async () => {
    const s = new Server()
    s.on('GET /api/v1/compare/average/options', () => ({ status: 200, body: OPTIONS() }))
    let lost = false
    jobsRoute(s, () => (lost ? [JOB('running').job] : []))
    s.on('POST /api/v1/compare/soup', () => { lost = true; return new TypeError('Failed to fetch') })
    s.on('GET /api/v1/compare/average/jobs/j1', JOB('running'))
    await mountAverage(s)
    await click(goButton())
    await click(button('Average now', dialog()))
    await until(() => document.querySelector('[aria-label="Averaging job"]') != null, 'the job it found')
    expect(text('.ex-panel')).toContain('may have started')
    expect(text('.ex-panel')).not.toMatch(/Failed to fetch/)
  })
  it('the tabs are real tabs: no aria-pressed, each controls a panel, arrow keys move between them', async () => {
    const s = averageServer()
    await mountAverage(s)
    const tabs = [...document.querySelectorAll<HTMLElement>('[role=tab]')]
    expect(tabs).toHaveLength(3)
    for (const t of tabs) {
      expect(t.hasAttribute('aria-pressed')).toBe(false)
      expect(t.getAttribute('aria-controls')).toBeTruthy()
    }
    expect(document.getElementById(tabs[0].getAttribute('aria-controls')!)?.getAttribute('role')).toBe('tabpanel')
    expect(tabs[0].tabIndex).toBe(0)
    expect(tabs[1].tabIndex).toBe(-1)
    await act(async () => { tabs[0].dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true })) })
    await flush()
    expect(document.querySelectorAll<HTMLElement>('[role=tab]')[1].getAttribute('aria-selected')).toBe('true')
    expect(document.getElementById('ex-tabpanel-run')).not.toBeNull()
  })
})

describe('Review fixes: Experiment', () => {
  it('saves one at a time: a newer choice waits for the one in flight and replaces older waiting ones', async () => {
    const s = new Server()
    s.on('GET /api/v1/experiments', LIST)
    s.on('GET /api/v1/experiments/report', REPORT)
    let release: () => void = () => undefined
    let n = 0
    s.on('PUT /api/v1/experiments/choices', () => (++n === 1
      ? new Promise<Reply>((res) => { release = () => res({ status: 200, body: { moved_aside: null } }) })
      : { status: 200, body: { moved_aside: null } }))
    install(s)
    await mount(createElement(ExperimentSection, { ids: ['history:a', 'history:b'] }))
    await until(() => document.querySelector('table[aria-label="Arms"]') != null, 'the arms table')
    await choose(q<HTMLSelectElement>('select[aria-label="Metric"]'), 'face')
    await choose(q<HTMLSelectElement>('select[aria-label="Baseline arm"]'), 'rank 32')
    await choose(q<HTMLSelectElement>('select[aria-label="Score"]'), 'best')
    expect(s.puts('/api/v1/experiments/choices')).toHaveLength(1)
    release()
    await until(() => s.puts('/api/v1/experiments/choices').length === 2, 'the second save')
    expect(s.puts('/api/v1/experiments/choices')[1].body).toMatchObject({ metric: 'face', how: 'best', baseline_arm: 'rank 32' })
    await advance(2000)
    await flush()
    expect(s.puts('/api/v1/experiments/choices')).toHaveLength(2)
    expect(q<HTMLSelectElement>('select[aria-label="Baseline arm"]').value).toBe('rank 32')
  })
  it('shows a list error with Try again instead of hiding the panel', async () => {
    const s = new Server()
    s.on('GET /api/v1/experiments', { error: 'boom', message: 'The list is not available.' }, 500)
    install(s)
    await mount(createElement(ExperimentSection, { ids: ['history:a', 'history:b'] }))
    await until(() => document.querySelector('[role=alert]') != null, 'the error')
    expect(text('[aria-label="Experiment"]')).toContain('could not be listed')
    s.on('GET /api/v1/experiments', LIST)
    s.on('GET /api/v1/experiments/report', REPORT)
    await click(button('Try again'))
    await until(() => document.querySelector('table[aria-label="Arms"]') != null, 'the arms table')
  })
})

describe('Review fixes: Score', () => {
  it('clears the references when their run is unticked', async () => {
    const s = scoreServer()
    await mountScore(s)
    await choose(q<HTMLSelectElement>('select[aria-label="References"]'), 'history:a')
    expect(q<HTMLSelectElement>('select[aria-label="References"]').value).toBe('history:a')
    await click(q('input[aria-label="Score Run A"]'))
    expect(q<HTMLSelectElement>('select[aria-label="References"]').value).toBe('')
  })
  it('colours a run by its place among all runs and says so when a metric has no scores', async () => {
    const s = scoreServer()
    const by = [
      { run: 'Run A', step: 0, face: 0.3, gold: null, body: null, n_face: 1, n_body: 0 }, { run: 'Run A', step: 100, face: 0.6, gold: null, body: null, n_face: 1, n_body: 0 },
      { run: 'Run B', step: 0, face: 0.4, gold: 0.5, body: null, n_face: 1, n_body: 0 }, { run: 'Run B', step: 100, face: 0.5, gold: 0.7, body: null, n_face: 1, n_body: 0 }
    ]
    s.on('GET /api/v1/compare/score-folders/sf0', { ...SCORE_RUN('done'), id: 'sf0', by_step: by })
    await mountScore(s)
    await until(() => document.querySelector('.ex-earlier') != null, 'the earlier list')
    await click(q('.ex-earlier'))
    await until(() => document.querySelector('[aria-label="Summary"]') != null, 'the result')
    await click(button('body', q('[aria-label="Scoring"]')))
    expect(text('[aria-label="Scoring"]')).toContain('No body scores in this result.')
  })
})

describe('Review fixes: card and upload', () => {
  const existing = () => cardServer(CARD({ card: { exists: true, ready: true } }))
  async function planned(s: Server): Promise<void> {
    await openCard(s)
    await click(button('Upload to Hugging Face'))
    await typeIn(q<HTMLInputElement>('input[aria-label="Repo"]', dialog()), 'demo/new-repo')
    await typeIn(q<HTMLInputElement>('input[aria-label="Hugging Face token"]', dialog()), fakeToken)
    await click(button('Plan', dialog()))
    await until(() => document.querySelector('[aria-label="The plan"]') != null, 'the plan')
  }
  const confirmUpload = async () => {
    await click(button('Upload', dialog()))
    await click(button('Upload', [...document.querySelectorAll<HTMLElement>('.rz-dialog')].pop()!))
  }
  it('a card that was not written in this session is flagged as maybe for another file, and Upload is off while the run is live', async () => {
    await openCard(existing())
    expect(text('.ex-cardform')).toContain('may be for a different file')
    await unmount()
    document.body.innerHTML = ''
    await openCard(cardServer(CARD({ card: { exists: true, ready: true }, live: true })))
    expect(button('Upload to Hugging Face').disabled).toBe(true)
    expect(button('Write the card').disabled).toBe(true)
  })
  it('the dialog can be closed once the upload is accepted, and opening it again picks the job up and shows its end', async () => {
    const s = existing()
    s.on(`POST ${CARD_PATH}/upload`, { job: { id: 'u1', run: 'history:a', repo_id: 'demo/new-repo', state: 'uploading' }, repeat: false }, 202)
    let ended = false
    s.on(`GET ${CARD_PATH}/upload/jobs/u1`, () => ({ status: 200, body: { job: { id: 'u1', run: 'history:a', repo_id: 'demo/new-repo', state: ended ? 'done' : 'uploading', outcome: ended ? 'done' : null, url: ended ? 'https://huggingface.co/demo/new-repo' : null, message: null, started: 1, ended: ended ? 2 : null } } }))
    await planned(s)
    await confirmUpload()
    await until(() => text('.rz-dialog').includes('Uploading to demo/new-repo'), 'the following state')
    expect(button('Close', dialog()).disabled).toBe(false)
    await click(button('Close', dialog()))
    expect(document.querySelector('.rz-dialog')).toBeNull()
    ended = true
    await click(button('Upload to Hugging Face'))
    expect(document.querySelector('input[aria-label="Hugging Face token"]')).toBeNull() // no token box: this is the job, not a new upload
    await until(() => text('.rz-dialog').includes('Uploaded to demo/new-repo.'), 'the outcome')
    expect(s.posts(`${CARD_PATH}/upload`)).toHaveLength(1)
  })
  it('clears the plan after a refusal so the next Upload needs a new plan', async () => {
    const s = existing()
    s.on(`POST ${CARD_PATH}/upload`, { error: 'changed', message: 'The card changed after the plan. Nothing was uploaded: plan again.' }, 409)
    await planned(s)
    await confirmUpload()
    await until(() => text('.rz-dialog').includes('plan again'), 'the refusal')
    expect(document.querySelector('[aria-label="The plan"]')).toBeNull()
    expect(button('Plan', dialog()).disabled).toBe(false)
  })
  it('the token is only ever in the open dialog\'s own field: not in a stored key, storage, or any input after the upload is accepted or the dialog closes', async () => {
    const { uploadAttempt } = await import('./extrasStore')
    const s = existing()
    s.on(`POST ${CARD_PATH}/upload`, { job: { id: 'u1', run: 'history:a', repo_id: 'demo/new-repo', state: 'uploading' }, repeat: false }, 202)
    s.on(`GET ${CARD_PATH}/upload/jobs/u1`, { job: { id: 'u1', run: 'history:a', repo_id: 'demo/new-repo', state: 'uploading', outcome: null, url: null, message: null, started: 1, ended: null } })
    await planned(s)
    const values = () => [...document.querySelectorAll<HTMLInputElement | HTMLTextAreaElement>('input,textarea')].map((i) => i.value)
    expect(values()).toContain(fakeToken) // while the dialog is open it is in its field
    await confirmUpload()
    await until(() => text('.rz-dialog').includes('Uploading to demo/new-repo'), 'the following state')
    expect(values().some((v) => v.includes(fakeToken))).toBe(false)
    const kept = uploadAttempt as unknown as { kept: Map<string, string> }
    expect([...kept.kept.entries()].flat().some((v) => v.includes(fakeToken))).toBe(false)
    expect(storageDump()).not.toContain(fakeToken)
    await click(button('Close', dialog()))
    expect(values().some((v) => v.includes(fakeToken))).toBe(false)
  })
})
