// @vitest-environment happy-dom
// The results page of a test through the real component with a fake server: the grid draws headers and cells from one
// ordered list of columns (also when the server's order is not grouped), a failed read is said and a 404 after a good read
// says the test is gone, an instance test's reads stop when its copy does not arrive (and start again on "Read again"), a
// file from no run cannot be picked, and Pick on a test's column gives that one file of its checkpoint.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { PICK_REMEMBERS } from './ComparePick'
import { TestPage } from './TestPage'
import { forgetDownloads } from './useTests'
import { COPY_TRIES, type GridColumn, type PickInfo, type TestView } from './testsModel'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const col = (contestant: string, label: string, strength: number, over: Partial<GridColumn> = {}): GridColumn => ({
  contestant, label, kind: 'file', strength, face: 70, body: 60, gold: null, combined: 66, n: 2, winner: false, best: false, ...over
})
const cell = (name: string) => ({ face: 70, body: 60, gold: null, combined: 66, img: `/img/${name}` })

function baseView(over: Partial<TestView> = {}): TestView {
  return {
    id: 't1', where: 'pc', instance: null, url: '/api/v1/tests/pc/t1', name: 'LoRA test', created: '2026-11-30T06:00:00Z', state: 'done', state_text: 'Done',
    active: false, done: 4, total: 4, eta_text: '', current: null, error: null, reason: null, can_stop: false,
    spec: {
      contestants: [{ id: 'c1', label: 'Run A', kind: 'file', run_id: 'a' }, { id: 'c2', label: 'Loose file', kind: 'file', run_id: null }],
      prompts: [{ index: 0, text: 'a face', kind: 'face' }], seeds: [1], strengths: [0.8, 1], devices: ['cuda:0'], pictures: 4
    },
    results: { complete: true, scale: 'run', scale_note: null, best_strength: { c1: 1, c2: 0.8 }, winner: null, render: null },
    // the server's order is not grouped: c1 0.8, c2 0.8, c1 1.0, c2 1.0
    grid: {
      columns: [col('c1', 'Run A', 0.8), col('c2', 'Loose file', 0.8), col('c1', 'Run A', 1, { best: true }), col('c2', 'Loose file', 1)],
      rows: [{ prompt_index: 0, prompt: 'a face', kind: 'face', seed: 1, cells: [cell('c1-0.8'), cell('c2-0.8'), cell('c1-1'), cell('c2-1')] }]
    },
    exports: { grid: [], scores: false, report: false }, ...over
  }
}

interface Reply { status: number; body: unknown }
const FETCHED = { download: '/api/v1/tests/fetched/4242/job/hi.safetensors', comfyui: '/api/v1/tests/fetched/4242/job/hi.safetensors/comfyui' }
const dl = (state: 'running' | 'done' | 'failed', over: Record<string, unknown> = {}) => ({ id: 'd1', state, instance: '4242', job: 'job', file: 'hi.safetensors', bytes: 1024, size: 4096, frac: 0.25, error: null, fetched: state === 'done' ? FETCHED : null, ...over })
class Server {
  calls: { method: string; path: string }[] = []
  view: (n: number) => Reply = () => ({ status: 200, body: baseView() })
  reads = 0
  pick: Reply = { status: 200, body: {} }
  saved: Reply = { status: 404, body: { error: 'not_found', message: 'no' } }
  downloads = 0
  download: (n: number) => Reply = () => ({ status: 200, body: dl('running') })
  dlState: (n: number) => Reply = () => ({ status: 200, body: dl('running') })
  dlReads = 0
  handle(url: string, method: string): Reply {
    const [path] = url.split('?')
    this.calls.push({ method, path })
    if (method === 'POST' && path.endsWith('/download')) return this.download(++this.downloads)
    if (path.startsWith('/api/v1/tests/downloads/')) return this.dlState(++this.dlReads)
    if (/^\/api\/v1\/tests\/(pc|\d+)\/t1$/.test(path) && method === 'GET') return this.view(++this.reads)
    if (path.includes('/pick/')) return this.pick
    if (path.endsWith('/saved')) return this.saved
    return { status: 404, body: { error: 'not_found', message: 'not found' } }
  }
  count(re: RegExp): number { return this.calls.filter((c) => re.test(c.path)).length }
}

function install(s: Server): void {
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const r = s.handle(String(url), init?.method ?? 'GET')
    return { ok: r.status < 400, status: r.status, text: async () => JSON.stringify(r.body), headers: new Headers() } as Response
  })
}

const flush = () => act(async () => { for (let i = 0; i < 30; i++) await Promise.resolve() })
const advance = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms) })
async function until(cond: () => boolean, what: string): Promise<void> {
  for (let i = 0; i < 100; i++) {
    if (cond()) return
    await advance(50)
    await flush()
  }
  throw new Error(`timed out waiting for ${what}`)
}

let root: Root | null = null
let host: HTMLElement | null = null
async function mount(s: Server, where = 'pc'): Promise<void> {
  install(s)
  history.replaceState(null, '', `/app/compare/test/${where}/t1?runs=history%3Aa:1`)
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(createElement(TestPage, { where, id: 't1' })) })
  await until(() => document.querySelector('.tr-head') != null || document.querySelector('[role="alert"]') != null, 'the page')
}

beforeEach(() => { vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] }); forgetDownloads() })
afterEach(async () => {
  if (root) await act(async () => { root!.unmount() })
  root = null
  host?.remove()
  host = null
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

const click = async (el: Element) => { await act(async () => { el.dispatchEvent(new MouseEvent('click', { bubbles: true })) }); await flush() }
const text = () => document.body.textContent ?? ''

describe('the results page', () => {
  it('lists the Also load files with how much matched, and names strength 0 as without the tested LoRA', async () => {
    const s = new Server()
    s.view = () => ({
      status: 200, body: baseView({
        results: {
          complete: true, scale: 'run', scale_note: null, best_strength: {}, winner: null, render: null,
          companions: [{ name: 'detail.safetensors', strength: 0.6, matched: 12, missed: 2, warning: 'Partial match.' }]
        },
        grid: { columns: [col('c1', 'Run A', 0), col('c1', 'Run A', 1)], rows: [{ prompt_index: 0, prompt: 'a face', kind: 'face', seed: 1, cells: [cell('base'), cell('a')] }] }
      })
    })
    await mount(s)
    expect(text()).toContain('detail.safetensors at strength 0.60: 12 of 14 layers matched.')
    expect(text()).toContain('Warning: Partial match.')
    expect(text()).toContain('No tested LoRA')
    expect(text()).toContain('The base model with the Also load files: nothing to pick')
  })

  it('names the Also load files from the spec while there are no results (running or failed)', async () => {
    const s = new Server()
    s.view = () => ({
      status: 200, body: baseView({
        state: 'failed', state_text: 'Failed', results: null,
        spec: { ...baseView().spec, strengths: [0, 1], companions: [{ name: 'detail.safetensors', strength: 0.6 }] },
        grid: { columns: [col('c1', 'Run A', 0), col('c1', 'Run A', 1)], rows: [{ prompt_index: 0, prompt: 'a face', kind: 'face', seed: 1, cells: [cell('base'), cell('a')] }] }
      })
    })
    await mount(s)
    expect(text()).toContain('detail.safetensors at strength 0.60')
    expect(text()).toContain('No tested LoRA')
    expect(text()).toContain('The base model with the Also load files: nothing to pick')
    expect(text()).not.toContain('The base model alone')
  })

  it('puts every picture under its own header when the server order is not grouped by contestant', async () => {
    const s = new Server()
    await mount(s)
    const heads = [...document.querySelectorAll('.tr-head')].map((h) => `${h.querySelector('b')?.textContent}|${h.textContent?.match(/Strength ([\d.]+)/)?.[1]}`)
    expect(heads).toEqual(['Run A|0.8', 'Run A|1.0', 'Loose file|0.8', 'Loose file|1.0'])
    const imgs = [...document.querySelectorAll<HTMLImageElement>('.tr-row img')].map((i) => i.getAttribute('src'))
    expect(imgs).toEqual(['/img/c1-0.8', '/img/c1-1', '/img/c2-0.8', '/img/c2-1'])
    // the scores table follows the same order
    const rows = [...document.querySelectorAll('.tr-scores tbody tr')].map((r) => r.textContent)
    expect(rows[0]).toContain('Run A')
    expect(rows[0]).toContain('0.8')
    expect(rows[2]).toContain('Loose file')
  })

  it('shows the suggestion as advice beside the winner, with marks on the columns and no Pick on the column without a LoRA', async () => {
    const s = new Server()
    const none = col('c1', 'Run A', 0)
    s.view = () => ({
      status: 200, body: baseView({
        results: {
          complete: true, scale: 'run', scale_note: null, best_strength: { c1: 1 }, render: null, winner: { contestant: 'c1', strength: 1, combined: 66, label: 'Run A' },
          measures: { clarity: { ok: true, note: null }, framing: { ok: true, note: null }, copy: { ok: true, note: null, limit: 0.5 } },
          suggested: { contestant: 'c1', strength: 0.8, label: 'Run A', why: 'Framing kept 2 of 2, not soft, no copies.', not_checked: [] }
        },
        grid: {
          columns: [none, col('c1', 'Run A', 0.8, { framing: { kept: 2, counted: 2, base_miss: 0 }, copied: 0 }),
            col('c1', 'Run A', 1, { winner: true, soft: true, copied: 1, copy_limit: 0.5, framing: { kept: 1, counted: 2, base_miss: 0 } })],
          rows: [{ prompt_index: 0, prompt: 'a face', kind: 'face', seed: 1, cells: [cell('base'), cell('a'), { ...cell('b'), kept: false, copy: 0.9 }] }]
        }
      })
    })
    await mount(s)
    expect(text()).toContain('Winner: Run A at strength 1.0')
    expect(text()).toContain('Suggested (advice): Run A at strength 0.8. Framing kept 2 of 2, not soft, no copies.')
    expect(text()).toContain('The winner is still the highest likeness.')
    const heads = [...document.querySelectorAll('.tr-head')]
    expect(heads.map((h) => h.querySelector('b')?.textContent)).toEqual(['No LoRA', 'Run A', 'Run A'])
    expect(heads[0].querySelector('button')).toBeNull()
    expect(heads[1].textContent).toContain('Suggested')
    expect(heads[2].textContent).toContain('Framing 1 of 2')
    expect(heads[2].textContent).toContain('Soft')
    expect(heads[2].textContent).toContain('1 copy')
    expect([...document.querySelectorAll('.tr-mark')].map((m) => m.textContent)).toEqual(['framing lost', 'copy'])
    expect(document.querySelector('.tr-scores thead')?.textContent).toContain('Framing kept')
  })

  it('shows none of it for a test of an older Trainer', async () => {
    const s = new Server()
    await mount(s)
    expect(text()).not.toContain('Suggest')
    expect(text()).not.toContain('Framing')
    expect(text()).not.toContain('No LoRA')
  })

  it('does not offer Pick on a file that is from no run', async () => {
    const s = new Server()
    await mount(s)
    const picks = [...document.querySelectorAll<HTMLButtonElement>('.tr-head button')]
    expect(picks.map((b) => b.disabled)).toEqual([false, false, true, true])
    expect(picks[2].title).toContain('not from a run')
  })

  it('says a failed read, keeps the last good picture of the test, and says the test is gone after a 404', async () => {
    const s = new Server()
    s.view = (n) => (n === 1 ? { status: 200, body: baseView({ state: 'rendering', state_text: 'Rendering', active: true, can_stop: true, done: 1 }) } : n === 2 ? { status: 500, body: { error: 'boom', message: 'The server broke.' } } : n === 3 ? { status: 200, body: baseView({ state: 'rendering', state_text: 'Rendering', active: true, can_stop: true, done: 2 }) } : { status: 404, body: { error: 'not_found', message: 'No such test.' } })
    await mount(s)
    expect(text()).toContain('1 of 4 pictures')
    await advance(2100)
    await flush()
    expect(text()).toMatch(/Could not refresh \(\d\d:\d\d\): The server broke\./)
    expect(text()).toContain('1 of 4 pictures') // the last good view stays
    await advance(5100) // a failed read is tried again after 5 s
    await flush()
    expect(text()).not.toContain('Could not refresh')
    expect(text()).toContain('2 of 4 pictures')
    await advance(2100)
    await flush()
    expect(text()).toContain('This test is gone')
    expect(text()).toContain('2 of 4 pictures')
    const n = s.reads
    await advance(60000)
    expect(s.reads).toBe(n) // and it is not asked again
  })

  it('stops asking about an instance test whose copy does not arrive, says so, and asks again on Read again', async () => {
    const s = new Server()
    s.view = () => ({ status: 200, body: baseView({ where: '4242', instance: '4242', pulled: false, unconfirmed: false, contact: { state: 'ok', last_answer: null, last_try: null, error: null, retry_in: null, pull_error: null } }) })
    await mount(s, '4242')
    await advance(300000)
    await flush()
    expect(s.reads).toBe(COPY_TRIES + 1)
    expect(text()).toContain('stopped asking')
    expect(text()).not.toContain('Instance 4242 answered') // the contact line is for a test that is still followed
    const before = s.reads
    await advance(120000)
    expect(s.reads).toBe(before)
    const again = [...document.querySelectorAll<HTMLButtonElement>('.tr-note button')].find((b) => /Read again/.test(b.textContent ?? ''))!
    await click(again)
    expect(s.reads).toBe(before + 1)
  })

  it('stops asking at once about a settled instance test whose copy is here', async () => {
    const s = new Server()
    s.view = () => ({ status: 200, body: baseView({ where: '4242', instance: '4242', pulled: true, unconfirmed: false }) })
    await mount(s, '4242')
    await advance(120000)
    expect(s.reads).toBe(1)
    expect(text()).not.toContain('stopped asking')
  })
})

describe('Pick this file of a test column', () => {
  const info = (over: Partial<PickInfo> = {}): Reply => ({ status: 200, body: { run_id: 'a', file: 'hi.safetensors', label: '000900', step: 900, strength: 1, where: 'pc', local: true, instance: null, job: 'a', fetched: null, ...over } })
  const file = (name: string, step: number | null) => ({ name, url: `/f/${name}`, size: 1024 * 1024, modified: null, step, kind: 'lora', likeness: null, best: false })

  it('gives the file the test used and no other file of its group, and says so when another checkpoint is chosen', async () => {
    const s = new Server()
    s.pick = info()
    s.saved = { status: 200, body: { groups: [{ title: 'pair 900', files: [file('hi.safetensors', 900), file('lo.safetensors', 900)] }, { title: 'a_000500.safetensors', files: [file('a_000500.safetensors', 500)] }], states: [], zips: { loras: null, logs: null, probes: null, samples: null }, comfyui: true } }
    await mount(s)
    await click(document.querySelector('button[aria-label="Pick this file: Run A at 1.0"]')!)
    await until(() => document.querySelector('.cp-files') != null, 'the saved files')
    // the list stays a list, and the group of radios is around it (a list with the group's role has no list items)
    const files = document.querySelector('.cp-files')!
    expect([files.tagName, files.getAttribute('role'), files.parentElement?.getAttribute('role')]).toEqual(['UL', null, 'radiogroup'])
    expect(files.parentElement?.getAttribute('aria-label')).toBe('Saved files')
    expect(document.querySelector('[role="dialog"]')?.tagName).toBe('SECTION') // an aside may not be a dialog
    expect(text()).toContain('This is the file the test used: hi.safetensors.')
    const links = [...document.querySelectorAll<HTMLAnchorElement>('.cp-actions a')]
    expect(links.map((a) => a.getAttribute('href'))).toEqual(['/f/hi.safetensors']) // not lo.safetensors
    expect(text()).not.toContain('2 files')
    const other = [...document.querySelectorAll<HTMLInputElement>('.cp-files input[type="radio"]')].find((r) => !r.checked)!
    await click(other)
    expect(text()).toContain('This is not the file the test used (hi.safetensors).')
    expect(text()).not.toContain('This is the file the test used')
  })

  it('remembers the strength when the tested file is downloaded or copied, before the copy, and never for another file', async () => {
    const s = new Server()
    s.pick = info()
    s.saved = { status: 200, body: { groups: [{ title: 'pair 900', files: [file('hi.safetensors', 900)] }, { title: 'a_000500.safetensors', files: [file('a_000500.safetensors', 500)] }], states: [], zips: { loras: null, logs: null, probes: null, samples: null }, comfyui: true } }
    await mount(s)
    const sent: unknown[] = []
    const served = globalThis.fetch
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (init?.method === 'POST' && String(url).endsWith('/pick/c1')) sent.push(JSON.parse(String(init.body)))
      return served(url, init)
    })
    await click(document.querySelector('button[aria-label="Pick this file: Run A at 1.0"]')!)
    await until(() => document.querySelector('.cp-files') != null, 'the saved files')
    const button = (label: string) => [...document.querySelectorAll<HTMLElement>('.cp-actions > *')].find((b) => (b.textContent ?? '').trim() === label)!
    const posts = () => s.calls.filter((c) => c.method === 'POST').map((c) => c.path)
    expect(sent).toEqual([]) // opening the panel remembers nothing
    expect(text()).toContain(PICK_REMEMBERS)
    await click(button('Download'))
    expect(sent).toEqual([{ strength: 1 }])
    await click(button('Copy to ComfyUI'))
    expect(posts().slice(-2)).toEqual(['/api/v1/tests/pc/t1/pick/c1', '/api/v1/runs/history%3Aa/comfyui'])
    await click([...document.querySelectorAll<HTMLInputElement>('.cp-files input[type="radio"]')].find((r) => !r.checked)!)
    expect(text()).not.toContain(PICK_REMEMBERS)
    const before = sent.length
    await click(button('Download'))
    await click(button('Copy to ComfyUI'))
    expect(sent).toHaveLength(before)
  })

  describe('an instance test', () => {
    const open = async (s: Server) => {
      s.view = () => ({ status: 200, body: baseView({ where: '4242', instance: '4242', pulled: true, unconfirmed: false }) })
      s.pick = info({ instance: '4242', where: '4242', local: false })
      await mount(s, '4242')
      await click(document.querySelector('button[aria-label="Pick this file: Run A at 1.0"]')!)
      await until(() => text().includes('Download from instance 4242'), 'the download panel')
    }
    const dlButton = () => [...document.querySelectorAll<HTMLButtonElement>('.cp-panel .cp-actions button')][0]

    it('leaves a failed copy with Try again (not a button that stays off), and a new press joins or restarts it', async () => {
      const s = new Server()
      s.dlState = () => ({ status: 404, body: { error: 'not_found', message: 'No such copy.' } })
      await open(s)
      await click(dlButton())
      await until(() => text().includes('no longer knows this copy'), 'the lost copy')
      expect(dlButton().disabled).toBe(false)
      expect(dlButton().textContent).toContain('Try again')
      expect(document.querySelector('.cp-panel [role="progressbar"]')).toBeNull()
      s.dlState = () => ({ status: 200, body: dl('done') })
      await click(dlButton())
      await until(() => text().includes('The file is here.'), 'the copy done')
      expect(s.downloads).toBe(2)
      expect([...document.querySelectorAll<HTMLAnchorElement>('.cp-panel a')].map((a) => a.getAttribute('href'))).toContain(FETCHED.download)
      // the fetched file is the tested one: taking it remembers the strength for its info card
      const remembered = () => s.calls.filter((c) => c.method === 'POST' && c.path === '/api/v1/tests/4242/t1/pick/c1').length
      expect(remembered()).toBe(0)
      await click(document.querySelector(`.cp-panel a[href="${FETCHED.download}"]`)!)
      expect(remembered()).toBe(1)
    })

    it('stops following a copy whose reads keep failing, and says so', async () => {
      const s = new Server()
      s.dlState = () => ({ status: 500, body: { error: 'boom', message: 'The server broke.' } })
      await open(s)
      await click(dlButton())
      await advance(9000) // 700 ms, then four more reads 1.5 s apart
      await flush()
      await until(() => text().includes('The copy could not be followed'), 'the failed reads')
      expect(dlButton().disabled).toBe(false)
    })

    it('follows a running copy again when the panel is closed and opened again', async () => {
      const s = new Server()
      await open(s)
      await click(dlButton())
      await until(() => document.querySelector('.cp-panel [role="progressbar"]') != null, 'the progress')
      await click(document.querySelector('.cp-panel button[aria-label="Close"]')!)
      await click(document.querySelector('button[aria-label="Pick this file: Run A at 1.0"]')!)
      await until(() => text().includes('Download from instance 4242'), 'the panel again')
      s.dlState = () => ({ status: 200, body: dl('done') })
      await until(() => text().includes('The file is here.'), 'the resumed copy')
      expect(s.downloads).toBe(1) // no second POST: the first copy is followed
    })
  })

  it('says why a pick is refused for good (409 cannot_pick) without a Try again', async () => {
    const s = new Server()
    s.pick = { status: 409, body: { error: 'cannot_pick', message: 'This test has no notes on the file.' } }
    await mount(s)
    await click(document.querySelector('button[aria-label="Pick this file: Run A at 1.0"]')!)
    await until(() => text().includes('This test has no notes on the file.'), 'the refusal')
    expect([...document.querySelectorAll('.cp-panel button')].some((b) => /Try again/.test(b.textContent ?? ''))).toBe(false)
  })

  it('offers Try again when the pick cannot be asked', async () => {
    const s = new Server()
    s.pick = { status: 500, body: { error: 'boom', message: 'The server broke.' } }
    await mount(s)
    await click(document.querySelector('button[aria-label="Pick this file: Run A at 1.0"]')!)
    await until(() => text().includes('The server broke.'), 'the error')
    s.pick = info()
    s.saved = { status: 200, body: { groups: [{ title: 'hi.safetensors', files: [file('hi.safetensors', 900)] }], states: [], zips: { loras: null, logs: null, probes: null, samples: null }, comfyui: false } }
    await click([...document.querySelectorAll<HTMLButtonElement>('.cp-panel button')].find((b) => /Try again/.test(b.textContent ?? ''))!)
    await until(() => document.querySelector('.cp-files') != null, 'the saved files after Try again')
  })
})

describe('Blind compare of two columns, cancelled while it starts', () => {
  it('does not open the blind view, and ends the session the server made', async () => {
    const s = new Server()
    await mount(s)
    let answer: () => void = () => undefined
    const ended: string[] = []
    const served = globalThis.fetch
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (init?.method === 'DELETE') ended.push(String(url))
      if (init?.method !== 'POST' || !String(url).endsWith('/blind')) return served(url, init)
      await new Promise<void>((r) => { answer = r })
      return { ok: true, status: 200, text: async () => JSON.stringify({ session: 's9', pairs: [], count: 0 }), headers: new Headers() } as Response
    })
    const button = (label: string) => [...document.querySelectorAll<HTMLButtonElement>('button')].filter((b) => (b.textContent ?? '').trim() === label).pop()!
    await click(button('Blind compare'))
    await click(button('Start'))
    await click(button('Cancel'))
    await act(async () => { answer(); await Promise.resolve() })
    await flush()
    expect(ended).toEqual(['/api/v1/compare/blind/s9'])
    expect(document.querySelector('[aria-modal="true"]')).toBeNull()
  })
})
