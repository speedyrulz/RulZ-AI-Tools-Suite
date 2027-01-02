// @vitest-environment happy-dom
// Parity release 4.105.0, the web part of slices C, D and G: Queue again on the Fleet (the plan step, the upload confirm, the
// commit of exactly that plan), Import old runs on the Runs page, and the run page's honest line for a live vast.ai run
// this PC's Fleet has no record of. Real components, a fake server (no network).
import { act, createElement, StrictMode } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { QueueAgainDialog, RemoveDialog } from './RunDialogs'
import { RunsPage } from './RunsPage'
import { RunPage } from './RunPage'
import { commitFailure, distinctUploads, followImport, type AgainPlan, type ImportJob } from './runsParityModel'
import { ApiError } from './api'
import { forgetLocal } from './useDatasets'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const toasts: [string, string | undefined][] = []
vi.mock('./toast', () => ({ toast: (text: string, kind?: string) => { toasts.push([text, kind]) } }))
// the charts and the live socket are not part of this
vi.mock('./Chart', () => ({ Chart: () => null }))

interface Call { method: string; path: string; body: unknown }
type Reply = { status: number; body: unknown }

class Server {
  calls: Call[] = []
  routes: Record<string, (body: unknown) => Reply> = {}
  on(key: string, r: Reply | ((body: unknown) => Reply)): void { this.routes[key] = typeof r === 'function' ? r : () => r }
  posts(path: string): Call[] { return this.calls.filter((c) => c.method === 'POST' && c.path === path) }
  handle(method: string, url: string, body: unknown): Reply {
    const path = url.split('?')[0]
    this.calls.push({ method, path, body })
    const h = this.routes[`${method} ${path}`]
    return h ? h(body) : { status: 404, body: { error: 'not_found', message: 'not found' } }
  }
}

function install(s: Server): void {
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const r = s.handle(init?.method ?? 'GET', String(url), init?.body ? JSON.parse(String(init.body)) : undefined)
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
async function mount(el: React.ReactElement, address = '/app/runs'): Promise<void> {
  history.replaceState(null, '', address)
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(el) })
  await flush()
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'Date'] })
  toasts.length = 0
  forgetLocal()
})
afterEach(async () => {
  if (root) await act(async () => { root!.unmount() })
  root = null
  host?.remove()
  host = null
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

const click = async (el: Element) => { await act(async () => { el.dispatchEvent(new MouseEvent('click', { bubbles: true })) }); await flush() }
const button = (label: string): HTMLButtonElement => {
  const b = [...document.querySelectorAll('button')].find((x) => (x.textContent ?? '').trim() === label || x.getAttribute('aria-label') === label)
  if (!b) throw new Error(`no button ${label}: ${[...document.querySelectorAll('button')].map((x) => x.textContent).join(' | ')}`)
  return b as HTMLButtonElement
}
const setSelect = async (el: HTMLSelectElement, value: string) => {
  await act(async () => {
    const set = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value')!.set!
    set.call(el, value)
    el.dispatchEvent(new Event('change', { bubbles: true }))
  })
  await flush()
}

const plan = (over: Partial<AgainPlan> = {}): AgainPlan => ({
  plan: 'plan-1', uploads_hash: 'hash-1', needs_confirm: false, upload_bytes: 0, upload_text: '', refused: [],
  runs: [{ id: 'history:a', name: 'Alice', job: 'alice_s1', uploads: [], upload_text: '' }], ...over
})
const withFiles = (): AgainPlan => plan({
  needs_confirm: true, upload_bytes: 3_000_000, upload_text: '1 item, 2.9 MB in all',
  runs: [
    { id: 'history:a', name: 'Alice', job: 'alice_s1', uploads: [{ path: 'D:/data/a', size: 3_000_000, kind: 'folder' }], upload_text: '1 item, 2.9 MB in all' },
    { id: 'history:b', name: 'Bob', job: 'bob_s1', uploads: [{ path: 'D:/data/a', size: 3_000_000, kind: 'folder' }], upload_text: '1 item, 2.9 MB in all' }
  ],
  refused: [{ id: 'history:c', message: 'Cy (cy): its settings name a path of this PC (D:/x)' }]
})

const NAMES = { 'history:a': 'Alice', 'history:b': 'Bob', 'history:c': 'Cy' }
async function dialog(s: Server, vast: boolean, ids = ['history:a', 'history:b'], done = vi.fn()): Promise<ReturnType<typeof vi.fn>> {
  install(s)
  await mount(createElement(QueueAgainDialog, { ids, names: NAMES, vast, onClose: () => undefined, onDone: done }))
  return done
}
const dlg = () => document.querySelector('.rz-dialog')?.textContent ?? ''

describe('Queue again: This PC or the Fleet', () => {
  it('offers the Fleet when it has instances, defaults to it for a vast.ai run, and plans before it queues anything', async () => {
    const s = new Server()
    s.on('GET /api/v1/runs/queue-again/targets', { status: 200, body: { fleet: true, local: true } })
    s.on('POST /api/v1/runs/queue-again/plan', { status: 200, body: plan() })
    await dialog(s, true)
    const where = document.querySelector<HTMLSelectElement>('select[aria-label="Queue on"]')!
    expect(where.value).toBe('fleet')
    expect(dlg()).toContain('the first idle instance takes each run')
    await act(async () => { const i = document.querySelector<HTMLInputElement>('.rz-dialog input[placeholder^="Empty: each"]')!; Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(i, '1-2'); i.dispatchEvent(new Event('input', { bubbles: true })) })
    await click(button('Plan on the Fleet'))
    await until(() => dlg().includes('1 run will be queued on the Fleet.'), 'the plan')
    expect(s.posts('/api/v1/runs/queue-again/plan')[0].body).toEqual({ ids: ['history:a', 'history:b'], seeds: '1-2', experiment: '' })
    expect(s.posts('/api/v1/runs/queue-again/fleet')).toHaveLength(0)
    expect(s.posts('/api/v1/runs/queue-again')).toHaveLength(0)
    expect(dlg()).toContain('Nothing is queued yet')
    expect(dlg()).toContain('alice_s1')
    expect(dlg()).toContain('from Alice')
  })

  it('shows each upload with its size and the refused runs, and queues only after the confirm, with the plan\'s hash', async () => {
    const s = new Server()
    s.on('GET /api/v1/runs/queue-again/targets', { status: 200, body: { fleet: true, local: true } })
    s.on('POST /api/v1/runs/queue-again/plan', { status: 200, body: withFiles() })
    s.on('POST /api/v1/runs/queue-again/fleet', { status: 200, body: { queued: 2, refused: [{ id: 'history:c', message: 'Cy (cy): its settings name a path of this PC (D:/x)' }], message: 'Queued 2 runs in the Fleet queue. 1 not queued: Cy (cy): its settings name a path of this PC (D:/x)' } })
    const done = await dialog(s, true)
    await click(button('Plan on the Fleet'))
    await until(() => dlg().includes('will be queued on the Fleet'), 'the plan')
    expect(dlg()).toContain('2 runs will be queued on the Fleet, and 1 item, 2.9 MB in all of this PC will be uploaded first.')
    expect(dlg()).toContain('D:/data/a')
    expect(dlg()).toContain('folder, 2.9 MB')
    expect(document.querySelectorAll('.fq-uploads li')).toHaveLength(1) // (a shared dataset is listed once)
    expect(dlg()).toContain('Cy: Cy (cy): its settings name a path of this PC (D:/x)')
    expect(dlg()).toContain('Not queued')
    const go = button('Upload and queue')
    expect(go.disabled).toBe(true)
    await click(go)
    expect(s.posts('/api/v1/runs/queue-again/fleet')).toHaveLength(0)
    await click(document.querySelector('.fq-confirm [role="checkbox"], .fq-confirm input, .fq-confirm button')!)
    expect(button('Upload and queue').disabled).toBe(false)
    await click(button('Upload and queue'))
    await until(() => dlg().includes('Queued 2 runs in the Fleet queue.'), 'the answer')
    const body = s.posts('/api/v1/runs/queue-again/fleet')[0].body as Record<string, unknown>
    expect(body).toMatchObject({ plan: 'plan-1', uploads_hash: 'hash-1', confirm_uploads: true })
    expect(String(body.start_key)).toMatch(/^[A-Za-z0-9_-]{8,80}$/)
    expect(dlg()).toContain('2 queued.')
    expect(dlg()).toContain('Cy: Cy (cy)')
    expect(done).toHaveBeenCalledTimes(1)
  })

  it('queues a plan with no uploads at once, without a confirm in the body', async () => {
    const s = new Server()
    s.on('GET /api/v1/runs/queue-again/targets', { status: 200, body: { fleet: true, local: true } })
    s.on('POST /api/v1/runs/queue-again/plan', { status: 200, body: plan() })
    s.on('POST /api/v1/runs/queue-again/fleet', { status: 200, body: { queued: 1, refused: [], message: 'Queued 1 run in the Fleet queue.' } })
    await dialog(s, true)
    await click(button('Plan on the Fleet'))
    await until(() => !!document.querySelector('.rz-dialog')?.textContent?.includes('Queue on the Fleet'), 'the plan')
    expect(document.querySelector('.fq-uploads')).toBeNull()
    await click(button('Queue on the Fleet'))
    await until(() => dlg().includes('Queued 1 run in the Fleet queue.'), 'the answer')
    const body = s.posts('/api/v1/runs/queue-again/fleet')[0].body as Record<string, unknown>
    expect(Object.keys(body).sort()).toEqual(['plan', 'start_key'])
  })

  it('Back from the plan returns to the form, and a new plan is asked for (the old one is not reused)', async () => {
    const s = new Server()
    s.on('GET /api/v1/runs/queue-again/targets', { status: 200, body: { fleet: true, local: true } })
    s.on('POST /api/v1/runs/queue-again/plan', { status: 200, body: plan() })
    await dialog(s, true)
    await click(button('Plan on the Fleet'))
    await until(() => dlg().includes('Nothing is queued yet'), 'the plan')
    await click(button('Back'))
    expect(document.querySelector('input[placeholder="Empty: none"]')).not.toBeNull()
    await click(button('Plan on the Fleet'))
    await until(() => s.posts('/api/v1/runs/queue-again/plan').length === 2, 'a second plan')
    expect(s.posts('/api/v1/runs/queue-again/fleet')).toHaveLength(0)
  })

  it('a plan that changed meanwhile (files, or used up) goes back to the form with the words, nothing queued', async () => {
    const s = new Server()
    s.on('GET /api/v1/runs/queue-again/targets', { status: 200, body: { fleet: true, local: true } })
    s.on('POST /api/v1/runs/queue-again/plan', { status: 200, body: withFiles() })
    s.on('POST /api/v1/runs/queue-again/fleet', { status: 409, body: { error: 'plan_changed', message: 'The files of this PC changed since the plan was made: plan the runs again.' } })
    const done = await dialog(s, true)
    await click(button('Plan on the Fleet'))
    await until(() => dlg().includes('will be queued on the Fleet'), 'the plan')
    await click(document.querySelector('.fq-confirm [role="checkbox"], .fq-confirm input, .fq-confirm button')!)
    await click(button('Upload and queue'))
    await until(() => dlg().includes('The files of this PC changed'), 'the refusal')
    expect(dlg()).toContain('Nothing was queued.')
    expect(button('Plan on the Fleet')).toBeTruthy() // (back at the form: plan again)
    expect(done).not.toHaveBeenCalled()
  })

  it('when every run is refused there is nothing to queue: the reasons, no queue button', async () => {
    const s = new Server()
    s.on('GET /api/v1/runs/queue-again/targets', { status: 200, body: { fleet: true, local: true } })
    s.on('POST /api/v1/runs/queue-again/plan', { status: 200, body: plan({ plan: null, uploads_hash: null, runs: [], refused: [{ id: 'history:a', message: 'Alice: only some of its settings were recorded, so it cannot be run again as it was.' }] }) })
    await dialog(s, true)
    await click(button('Plan on the Fleet'))
    await until(() => dlg().includes('No run can be queued on the Fleet.'), 'the plan')
    expect(dlg()).toContain('Alice: Alice: only some of its settings')
    expect([...document.querySelectorAll('button')].some((b) => /Queue on the Fleet|Upload and queue/.test(b.textContent ?? ''))).toBe(false)
  })

  it('a lost answer to the commit keeps the same start key for the next press', async () => {
    const s = new Server()
    s.on('GET /api/v1/runs/queue-again/targets', { status: 200, body: { fleet: true, local: true } })
    s.on('POST /api/v1/runs/queue-again/plan', { status: 200, body: plan() })
    let n = 0
    const keys: string[] = []
    s.on('POST /api/v1/runs/queue-again/fleet', (b) => {
      keys.push((b as { start_key: string }).start_key)
      return { status: 200, body: { queued: 1, refused: [], repeat: true, message: 'Queued 1 run in the Fleet queue.' } }
    })
    install(s)
    const real = globalThis.fetch
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (String(url).endsWith('/queue-again/fleet') && n++ === 0) { // (the server got it; the answer never came back)
        s.handle('POST', String(url), JSON.parse(String(init!.body)))
        throw new TypeError('network down')
      }
      return real(url, init)
    })
    await mount(createElement(QueueAgainDialog, { ids: ['history:a'], names: NAMES, vast: true, onClose: () => undefined, onDone: () => undefined }))
    await click(button('Plan on the Fleet'))
    await until(() => dlg().includes('Nothing is queued yet'), 'the plan')
    await click(button('Queue on the Fleet'))
    await until(() => dlg().includes('No answer came'), 'the uncertain note')
    await click(button('Queue on the Fleet'))
    await until(() => dlg().includes('Queued 1 run'), 'the answer')
    expect(keys).toHaveLength(2)
    expect(keys[0]).toBe(keys[1])
  })

  it('keeps This PC when the Fleet is offered but the run is not on vast.ai, and posts to the old route', async () => {
    const s = new Server()
    s.on('GET /api/v1/runs/queue-again/targets', { status: 200, body: { fleet: true, local: true } })
    s.on('POST /api/v1/runs/queue-again', { status: 200, body: { queued: 2, refused: [], message: 'Queued 2 runs in the queue.' } })
    await dialog(s, false)
    expect(document.querySelector<HTMLSelectElement>('select[aria-label="Queue on"]')!.value).toBe('pc')
    await click(button('Queue again'))
    await until(() => dlg().includes('Queued 2 runs in the queue.'), 'the answer')
    expect(s.posts('/api/v1/runs/queue-again/plan')).toHaveLength(0)
  })

  it('can be switched to the Fleet by hand', async () => {
    const s = new Server()
    s.on('GET /api/v1/runs/queue-again/targets', { status: 200, body: { fleet: true, local: true } })
    await dialog(s, false)
    await setSelect(document.querySelector<HTMLSelectElement>('select[aria-label="Queue on"]')!, 'fleet')
    expect(() => button('Plan on the Fleet')).not.toThrow()
  })

  it('has no choice without a Fleet (or when the server does not answer): This PC only, as before', async () => {
    const s = new Server()
    s.on('GET /api/v1/runs/queue-again/targets', { status: 200, body: { fleet: false, local: true } })
    await dialog(s, true)
    expect(document.querySelector('select[aria-label="Queue on"]')).toBeNull()
    expect(() => button('Queue again')).not.toThrow()
  })

  it('from another device the Fleet is greyed with the reason, and This PC stays', async () => {
    const s = new Server()
    s.on('GET /api/v1/runs/queue-again/targets', { status: 200, body: { fleet: true, local: false } })
    await dialog(s, true)
    const where = document.querySelector<HTMLSelectElement>('select[aria-label="Queue on"]')!
    expect(where.value).toBe('pc')
    const fleet = [...where.options].find((o) => o.value === 'fleet')!
    expect(fleet.disabled).toBe(true)
    expect(fleet.textContent).toBe('Fleet (only from a browser on this pc)')
    expect(() => button('Queue again')).not.toThrow()
  })
})

describe('Remove from the list', () => {
  const ITEMS = [
    { id: 'history:a', name: 'Alice', running: false },
    { id: 'local:0123456789abcdef01234567', name: 'cat Dec 18', running: false },
    { id: 'history:live', name: 'Going', running: true }
  ]
  async function open(s: Server, items = ITEMS): Promise<{ done: ReturnType<typeof vi.fn>; close: ReturnType<typeof vi.fn> }> {
    const done = vi.fn()
    const close = vi.fn()
    install(s)
    await mount(createElement(RemoveDialog, { items, hasVast: false, onClose: close, onDone: done }))
    return { done, close }
  }

  it('sends every ticked run that is not running, folder rows too, and says how many went', async () => {
    const s = new Server()
    s.on('POST /api/v1/runs/remove', (body) => ({ status: 200, body: { ok: true, removed: (body as { ids: string[] }).ids.length, skipped: [] } }))
    const { done, close } = await open(s)
    expect(dlg()).toContain('Remove 2 runs from the list?')
    expect(dlg()).toContain('The job folders and their files are not touched.')
    expect(dlg()).toContain('1 ticked run is running now and stays in the list.')
    expect(dlg()).toContain('Import old runs brings back every run whose folder is still there.')
    await click(button('Remove'))
    expect(s.posts('/api/v1/runs/remove').map((c) => c.body)).toEqual([{ ids: ['history:a', 'local:0123456789abcdef01234567'] }])
    expect(toasts).toEqual([['2 runs are removed from the list.', undefined]])
    expect(done).toHaveBeenCalledTimes(1)
    expect(close).toHaveBeenCalledTimes(1)
  })

  it('names a run the server left by its name in the list, never by its id', async () => {
    const s = new Server()
    s.on('POST /api/v1/runs/remove', { status: 200, body: { ok: true, removed: 1, skipped: [{ id: 'local:0123456789abcdef01234567', why: 'It is running now.' }] } })
    const { done } = await open(s)
    await click(button('Remove'))
    expect(toasts).toEqual([['1 run is removed from the list.', undefined], ['1 run stays in the list. cat Dec 18: It is running now.', 'error']])
    expect(toasts.flat().join(' ')).not.toContain('local:')
    expect(done).toHaveBeenCalledTimes(1)
  })

  it('a refusal changes nothing: the words are shown and the dialog stays for another try', async () => {
    const s = new Server()
    s.on('POST /api/v1/runs/remove', { status: 409, body: { error: 'state', message: 'The save folder is missing or being moved: nothing was removed.' } })
    const { done, close } = await open(s)
    await click(button('Remove'))
    expect(toasts).toEqual([['The save folder is missing or being moved: nothing was removed.', 'error']])
    expect(done).not.toHaveBeenCalled()
    expect(close).not.toHaveBeenCalled()
    expect(button('Remove').disabled).toBe(false)
  })

  const PLAN = {
    runs: [
      { id: 'history:a', files: 'delete', why: '', bytes: 3 * 1024 ** 3, recycle: true, token: 'tok-a' },
      { id: 'local:0123456789abcdef01234567', files: 'keep', why: 'Its folder holds other job folders.', bytes: 0, recycle: false, token: 'tok-l' }
    ],
    folders: 1, bytes: 3 * 1024 ** 3, disposal: 'recycle'
  }
  const tickFiles = () => click(document.querySelector('[role="checkbox"][aria-label="Also delete the files of these runs"]')!)

  it('deletes no file unless the box is ticked, and then shows the plan before the press', async () => {
    const s = new Server()
    s.on('POST /api/v1/runs/remove-plan', { status: 200, body: PLAN })
    s.on('POST /api/v1/runs/remove', { status: 200, body: { ok: true, removed: 2, skipped: [], failed: [], deleted: { folders: 1, bytes: 3 * 1024 ** 3, recycled: 1 } } })
    const { done } = await open(s)
    expect(s.posts('/api/v1/runs/remove-plan')).toHaveLength(0) // nothing is counted until it is asked for
    await tickFiles()
    expect(s.posts('/api/v1/runs/remove-plan').map((c) => c.body)).toEqual([{ ids: ['history:a', 'local:0123456789abcdef01234567'] }])
    expect(dlg()).toContain('Their job folders and files are deleted too.')
    expect(dlg()).toContain('1 job folder (3.00 GB) will be deleted with everything in them: the checkpoints (the trained LoRA files)')
    expect(dlg()).toContain('They go to the Recycle Bin of the PC that runs RulZ AI Trainer')
    expect(dlg()).toContain('1 run keeps its files. Its folder holds other job folders.')
    await click(button('Remove and delete 1 folder'))
    expect(s.posts('/api/v1/runs/remove').map((c) => c.body)).toEqual([
      { ids: ['history:a', 'local:0123456789abcdef01234567'], files: true, plan: { 'history:a': 'tok-a', 'local:0123456789abcdef01234567': 'tok-l' } }
    ])
    expect(toasts).toEqual([['2 runs are removed from the list. 1 job folder (3.00 GB) was deleted. Look in the Recycle Bin: it is there unless Windows found it too large for it.', undefined]])
    expect(done).toHaveBeenCalledTimes(1)
  })

  it('unticking the box again removes from the list only', async () => {
    const s = new Server()
    s.on('POST /api/v1/runs/remove-plan', { status: 200, body: PLAN })
    s.on('POST /api/v1/runs/remove', { status: 200, body: { ok: true, removed: 2, skipped: [] } })
    await open(s)
    await tickFiles()
    await tickFiles()
    expect(dlg()).toContain('The job folders and their files are not touched.')
    await click(button('Remove'))
    expect(s.posts('/api/v1/runs/remove').map((c) => c.body)).toEqual([{ ids: ['history:a', 'local:0123456789abcdef01234567'] }])
  })

  it('names a run whose files could not be deleted, and says a plan that deletes nothing in words', async () => {
    const s = new Server()
    s.on('POST /api/v1/runs/remove-plan', { status: 200, body: { ...PLAN, runs: [{ ...PLAN.runs[0], files: 'none' }, PLAN.runs[1]], folders: 0, bytes: 0, disposal: 'none' } })
    await open(s)
    await tickFiles()
    expect(dlg()).toContain('None of these runs has files that can be deleted from here.')
    expect(dlg()).toContain('1 run has no folder of its own any more')
    expect(button('Remove').disabled).toBe(false)
    s.on('POST /api/v1/runs/remove', { status: 200, body: { ok: true, removed: 1, skipped: [], failed: [{ id: 'history:a', why: 'Its files could not be deleted (The file is in use: lora.safetensors). The run stays listed; some of its files may already be gone.' }], deleted: { folders: 0, bytes: 0, recycled: 0 } } })
    await click(button('Remove'))
    expect(toasts[1]).toEqual(['1 run stays in the list. Alice: Its files could not be deleted (The file is in use: lora.safetensors). The run stays listed; some of its files may already be gone.', 'error'])
  })

  it('a plan that cannot be read deletes nothing: the words, and Remove takes the runs off the list only', async () => {
    const s = new Server()
    s.on('POST /api/v1/runs/remove-plan', { status: 503, body: { error: 'unavailable', message: 'Deleting a run\'s files is not available in this server.' } })
    s.on('POST /api/v1/runs/remove', { status: 200, body: { ok: true, removed: 2, skipped: [] } })
    await open(s)
    await tickFiles()
    expect(dlg()).toContain('The files could not be looked at: Deleting a run\'s files is not available in this server.')
    await click(button('Remove'))
    expect(s.posts('/api/v1/runs/remove').map((c) => c.body)).toEqual([{ ids: ['history:a', 'local:0123456789abcdef01234567'] }])
  })

  it('a plan read at the second try takes the first try\'s error away', async () => {
    const s = new Server()
    s.on('POST /api/v1/runs/remove-plan', { status: 503, body: { error: 'unavailable', message: 'Busy.' } })
    await open(s)
    await tickFiles()
    await tickFiles()
    s.on('POST /api/v1/runs/remove-plan', { status: 200, body: PLAN })
    await tickFiles()
    button('Remove and delete 1 folder')
    expect(dlg()).not.toContain('The files could not be looked at')
    expect(dlg()).not.toContain('takes the runs off the list only')
  })

  it('has nothing to send when every ticked run is running', async () => {
    const s = new Server()
    await open(s, [ITEMS[2]])
    expect(dlg()).toContain('Remove 0 runs from the list?')
    expect(button('Remove').disabled).toBe(true)
  })
})

describe('Remove with runs on vast.ai ticked (4.149.0)', () => {
  const fleet = (n: number) => Array.from({ length: n }, (_, i) => ({ id: `fleet:k${i}`, name: `run ${i}`, running: false, fleet: `k${i}` }))
  async function open(s: Server, items: { id: string; name: string; running: boolean; fleet?: string }[]): Promise<{ done: ReturnType<typeof vi.fn> }> {
    const done = vi.fn()
    install(s)
    await mount(createElement(RemoveDialog, { items, hasVast: false, onClose: vi.fn(), onDone: done }))
    return { done }
  }

  it('forgets the vast.ai runs 50 at a time with a key of their own each, and the saved runs go as before', async () => {
    const s = new Server()
    s.on('POST /api/v1/runs/remove', (body) => ({ status: 200, body: { ok: true, removed: (body as { ids: string[] }).ids.length, skipped: [] } }))
    s.on('POST /api/v1/fleet/runs/forget', (body) => ({ status: 200, body: { forgot: (body as { keys: string[] }).keys, failed: [] } }))
    const { done } = await open(s, [{ id: 'history:a', name: 'Alice', running: false }, ...fleet(120)])
    expect(dlg()).toContain('Remove 121 runs from the list?')
    expect(dlg()).toContain('120 runs are on vast.ai: this PC forgets them')
    await click(button('Remove'))
    expect(s.posts('/api/v1/runs/remove').map((c) => c.body)).toEqual([{ ids: ['history:a'] }]) // (never a fleet: id)
    const sent = s.posts('/api/v1/fleet/runs/forget').map((c) => c.body as { keys: string[]; start_key: string })
    expect(sent.map((b) => b.keys.length)).toEqual([50, 50, 20])
    expect(sent.flatMap((b) => b.keys)).toEqual(fleet(120).map((f) => f.fleet))
    expect(new Set(sent.map((b) => b.start_key)).size).toBe(3)
    expect(toasts).toEqual([['121 runs are removed from the list.', undefined]])
    expect(done).toHaveBeenCalledTimes(1)
  })

  it('says the vast.ai runs that stay, with the Fleet\'s reason', async () => {
    const s = new Server()
    s.on('POST /api/v1/fleet/runs/forget', { status: 200, body: { forgot: ['k0'], failed: ['run 1: That run is still going.'] } })
    await open(s, fleet(2))
    await click(button('Remove'))
    expect(toasts).toEqual([['1 run is removed from the list.', undefined], ['1 vast.ai run stays in the list. run 1: That run is still going.', 'error']])
  })

  it('with the files ticked: the Fleet\'s remove plan per 50, shown, then each confirmed with its own hash', async () => {
    const s = new Server()
    s.on('POST /api/v1/fleet/runs/remove-plan', (body) => {
      const keys = (body as { keys: string[] }).keys
      return { status: 200, body: { runs: keys.map((k) => ({ key: k, job: k, instance: 1, folder: k === 'k0' ? '/dl/k0' : '', mb: k === 'k0' ? 300 : 0, skip: '' })), total_mb: 0, plan_hash: `h-${keys[0]}` } }
    })
    s.on('POST /api/v1/fleet/runs/remove', (body) => ({ status: 200, body: { removed: (body as { keys: string[] }).keys.map((k) => ({ key: k, job: k, mb: 0, binned: true, had_files: true })), failed: [], binned_mb: 150 } }))
    await open(s, fleet(60))
    await click(document.querySelector('[role="checkbox"][aria-label="Also delete the files of these runs"]')!)
    expect(s.posts('/api/v1/fleet/runs/remove-plan').map((c) => (c.body as { keys: string[] }).keys.length)).toEqual([50, 10])
    expect(dlg()).toContain('1 downloaded vast.ai folder (300 MB) go to the Recycle Bin.')
    await click(button('Remove and delete 1 folder'))
    const sent = s.posts('/api/v1/fleet/runs/remove').map((c) => c.body as { keys: string[]; plan_hash: string; confirm: boolean })
    expect(sent.map((b) => [b.keys.length, b.plan_hash, b.confirm])).toEqual([[50, 'h-k0', true], [10, 'h-k50', true]])
    expect(s.posts('/api/v1/fleet/runs/forget')).toHaveLength(0)
    expect(toasts).toEqual([['60 runs are removed from the list. 300 MB of downloaded vast.ai files went to the Recycle Bin.', undefined]])
  })
})

describe('the model helpers', () => {
  it('lists a shared upload once', () => {
    expect(distinctUploads(withFiles())).toHaveLength(1)
  })

  it('words a failed commit: replan for a used or changed plan, uncertain for a lost answer', () => {
    expect(commitFailure(new ApiError(409, 'plan_gone', 'x'))).toMatchObject({ replan: true, uncertain: false })
    expect(commitFailure(new ApiError(409, 'plan_changed', 'The files changed.')).text).toBe('The files changed. Nothing was queued.')
    expect(commitFailure(new TypeError('network'))).toMatchObject({ replan: false, uncertain: true })
    expect(commitFailure(new ApiError(409, 'confirm_uploads', 'Confirm the files.'))).toEqual({ text: 'Confirm the files.', replan: false, uncertain: false })
  })

  it('follows an import job until it ends, and gives up on a job the server forgot', async () => {
    const s = new Server()
    const jobs: ImportJob[] = [
      { id: 'j1', state: 'running', message: '', result: null },
      { id: 'j1', state: 'done', message: 'Imported 1 earlier run(s) from the output folder', result: { local: 1, fleet: 0 } }
    ]
    s.on('GET /api/v1/runs/import-old/jobs/j1', () => ({ status: 200, body: { job: jobs.shift() } }))
    install(s)
    const sleeps: number[] = []
    const end = await followImport({ id: 'j1', state: 'running', message: '', result: null }, async (ms) => { sleeps.push(ms) })
    expect(end?.state).toBe('done')
    expect(sleeps).toHaveLength(2)
    s.on('GET /api/v1/runs/import-old/jobs/j2', { status: 404, body: { error: 'job', message: 'gone' } })
    expect(await followImport({ id: 'j2', state: 'running', message: '', result: null }, async () => undefined)).toBeNull()
    expect((await followImport({ id: null, state: 'busy', message: 'x', result: null }, async () => undefined))?.state).toBe('busy')
  })
})

const row = (id: string) => ({
  id, kind: 'history', job: id.split(':')[1], label: '', name: id.split(':')[1], state: 'finished', interrupted: false, step: 3, total: 3,
  where: { place: 'This PC', detail: '' }, adapter: 'lora', lr: null, model: 'm', best: null, last: null, started: 1, updated: 2, error: null,
  experiment: null, files: true
})

describe('Import old runs on the Runs page', () => {
  function runsServer(local: boolean): Server {
    const s = new Server()
    s.on('GET /api/v1/runs', () => ({ status: 200, body: { rev: '1', runs: [row('history:a')], queue: { paused: false, waiting: [], recent: [], after: null, autostop: null }, history: { folder: '', missing: false, moving: false } } }))
    s.on('GET /api/v1/settings', { status: 200, body: { local, native_dialog: false } })
    return s
  }
  const importButton = (): HTMLButtonElement =>
    ([...document.querySelectorAll('.rn-bar button')].find((b) => /^Import/.test(b.textContent ?? '')) as HTMLButtonElement | undefined) ?? button('Import old runs')

  it('says beside the queue that the next run waits for an automatic LoRA test', async () => {
    const s = runsServer(true)
    const hold = 'Waiting for the automatic LoRA test of a to start.'
    const waiting = [{ id: 'queue:q1', entry: 'q1', job: 'b', label: '', added: 1, position: 0, steps: 5, model: 'm', adapter: 'lora', race: false }]
    s.on('GET /api/v1/runs', () => ({ status: 200, body: { rev: '1', runs: [row('history:a')], queue: { paused: false, hold, waiting, recent: [], after: null, autostop: null }, history: { folder: '', missing: false, moving: false } } }))
    install(s)
    await mount(createElement(RunsPage))
    await until(() => !!document.querySelector(`.rn-grp__ops [title="${hold}"]`), 'the badge')
    expect(document.querySelector(`.rn-grp__ops [title="${hold}"]`)?.textContent).toBe('Waits for a LoRA test')
  })

  it('starts the job, follows it, says what was imported and reads the list again', async () => {
    const s = runsServer(true)
    let polled = 0
    s.on('POST /api/v1/runs/import-old', { status: 202, body: { job: { id: 'j1', state: 'running', message: 'Importing...', result: null } } })
    s.on('GET /api/v1/runs/import-old/jobs/j1', () => ({ status: 200, body: { job: ++polled < 2 ? { id: 'j1', state: 'running', message: '', result: null } : { id: 'j1', state: 'done', message: 'Imported 3 earlier run(s) from the output folder and 2 from vast.ai', result: { local: 3, fleet: 2 } } } }))
    install(s)
    await mount(createElement(RunsPage))
    await until(() => !importButton().disabled, 'the button')
    const before = s.calls.filter((c) => c.path === '/api/v1/runs').length
    await click(importButton())
    expect(importButton().textContent).toBe('Importing')
    expect(importButton().getAttribute('aria-disabled')).toBe('true') // (not `disabled`: the focus stays on it)
    await until(() => toasts.length > 0, 'the notice')
    expect(toasts[0][0]).toBe('Imported 3 earlier run(s) from the output folder and 2 from vast.ai')
    expect(s.posts('/api/v1/runs/import-old')).toHaveLength(1)
    await until(() => s.calls.filter((c) => c.path === '/api/v1/runs').length > before, 'the list read again')
    expect(importButton().disabled).toBe(false)
    expect(importButton().getAttribute('aria-disabled')).toBeNull()
  })

  it('still settles under StrictMode\'s double mount (the alive flag is set again on the second mount)', async () => {
    const s = runsServer(true)
    let polled = 0
    s.on('POST /api/v1/runs/import-old', { status: 202, body: { job: { id: 'j1', state: 'running', message: '', result: null } } })
    s.on('GET /api/v1/runs/import-old/jobs/j1', () => ({ status: 200, body: { job: ++polled < 2 ? { id: 'j1', state: 'running', message: '', result: null } : { id: 'j1', state: 'done', message: 'Imported 1 earlier run(s) from the output folder', result: { local: 1, fleet: 0 } } } }))
    install(s)
    await mount(createElement(StrictMode, null, createElement(RunsPage)))
    await until(() => !importButton().disabled, 'the button')
    await click(importButton())
    await until(() => toasts.length > 0, 'the notice')
    expect(toasts[0][0]).toBe('Imported 1 earlier run(s) from the output folder')
    await until(() => !importButton().disabled && importButton().textContent === 'Import old runs', 'the button back')
  })

  it('says "nothing new" in the server\'s words and does not read the list again for nothing', async () => {
    const s = runsServer(true)
    s.on('POST /api/v1/runs/import-old', { status: 202, body: { job: { id: 'j1', state: 'done', message: 'Nothing new to import: every job folder with scores already has a saved run, and so does every run of the Fleet.', result: { local: 0, fleet: 0 } } } })
    install(s)
    await mount(createElement(RunsPage))
    await until(() => !importButton().disabled, 'the button')
    await click(importButton())
    await until(() => toasts.length > 0, 'the notice')
    expect(toasts[0][0]).toMatch(/^Nothing new to import/)
  })

  it('says the classic words when the start-up import is still going, and a failure as an error', async () => {
    const s = runsServer(true)
    s.on('POST /api/v1/runs/import-old', { status: 200, body: { job: { id: null, state: 'busy', message: 'The earlier runs are being imported already; they show up here when it is done.', result: null } } })
    install(s)
    await mount(createElement(RunsPage))
    await until(() => !importButton().disabled, 'the button')
    await click(importButton())
    await until(() => toasts.length > 0, 'the notice')
    expect(toasts[0]).toEqual(['The earlier runs are being imported already; they show up here when it is done.', 'info'])
    expect(importButton().disabled).toBe(false)
    s.on('POST /api/v1/runs/import-old', { status: 202, body: { job: { id: 'j9', state: 'failed', message: 'The earlier runs could not be imported: disk', result: null } } })
    await click(importButton())
    await until(() => toasts.length > 1, 'the failure')
    expect(toasts[1]).toEqual(['The earlier runs could not be imported: disk', 'error'])
  })

  it('is greyed with the reason from another device, and sends nothing', async () => {
    const s = runsServer(false)
    install(s)
    await mount(createElement(RunsPage))
    await flush()
    await advance(100)
    expect(importButton().disabled).toBe(true)
    expect(importButton().title).toBe('Only from a browser on this PC.')
    await click(importButton())
    expect(s.posts('/api/v1/runs/import-old')).toHaveLength(0)
  })

  it('finds an import that is running when the page opens (a reload) and follows it', async () => {
    const s = runsServer(true)
    s.on('GET /api/v1/runs/import-old/jobs', { status: 200, body: { busy: true, jobs: [{ id: 'j5', state: 'running', message: '', result: null }] } })
    s.on('GET /api/v1/runs/import-old/jobs/j5', { status: 200, body: { job: { id: 'j5', state: 'done', message: 'Imported 1 earlier run(s) from the output folder', result: { local: 1, fleet: 0 } } } })
    install(s)
    await mount(createElement(RunsPage))
    await until(() => toasts.length > 0, 'the notice')
    expect(toasts[0][0]).toBe('Imported 1 earlier run(s) from the output folder')
    expect(s.posts('/api/v1/runs/import-old')).toHaveLength(0)
  })

  it('opens the Queue again dialog with the Fleet chosen for a vast.ai run', async () => {
    const s = runsServer(true)
    s.on('GET /api/v1/runs', () => ({ status: 200, body: { rev: '1', runs: [{ ...row('history:v'), where: { place: 'vast.ai', detail: 'RTX' }, actions: { again: true, continue: false, queue_again: true } }], queue: { paused: false, waiting: [], recent: [], after: null, autostop: null }, history: { folder: '', missing: false, moving: false } } }))
    s.on('GET /api/v1/runs/queue-again/targets', { status: 200, body: { fleet: true, local: true } })
    install(s)
    await mount(createElement(RunsPage))
    await until(() => !!document.querySelector('[data-id="history:v"]'), 'the row')
    await click(document.querySelector('[data-id="history:v"] input, [data-id="history:v"] [role="checkbox"]')!)
    await click(document.querySelector('.rn-bar button[title^="Queue the ticked runs again"]')!)
    await until(() => !!document.querySelector('select[aria-label="Queue on"]'), 'the dialog')
    expect(document.querySelector<HTMLSelectElement>('select[aria-label="Queue on"]')!.value).toBe('fleet')
  })
})

describe('a live vast.ai run this PC\'s Fleet has no record of', () => {
  const status = (over: Record<string, unknown>) => ({
    id: 'history:v', canonical: 'history:v', kind: 'history', state: 'running', interrupted: false, where: { place: 'vast.ai', detail: 'RTX' },
    files: false, status: null, record: { step: 3, probes: {}, config: {} }, activity: null, notes: {}, ...over
  })
  const server = (st: Record<string, unknown>): Server => {
    const s = new Server()
    s.on('GET /api/v1/runs', () => ({ status: 200, body: { rev: '1', runs: [{ ...row('history:v'), state: 'running', where: { place: 'vast.ai', detail: 'RTX' } }], queue: { paused: false, waiting: [], recent: [], after: null, autostop: null }, history: { folder: '', missing: false, moving: false } } }))
    s.on('GET /api/v1/runs/history%3Av/status', { status: 200, body: st })
    return s
  }

  it('says so in plain words and points to the GPUs page, not to the classic UI', async () => {
    const s = server(status({}))
    install(s)
    await mount(createElement(RunPage, { id: 'history:v', view: 'overview' }), '/app/runs/history%3Av')
    await until(() => !!document.querySelector('.rp-cloudnote'), 'the note')
    const note = document.querySelector('.rp-cloudnote')!
    expect(note.textContent).toContain("This run is on vast.ai, but this PC's Fleet has no record of it, so it cannot be stopped from here.")
    expect(note.textContent).not.toMatch(/classic/i)
    expect(note.querySelector('a')?.getAttribute('href')).toBe('/app/gpus')
    expect(document.querySelector('.rp-cloudnote a[href="/classic"]')).toBeNull()
  })

  it('is not shown while the page is about to move to the run\'s fleet address', async () => {
    const s = server(status({ canonical: 'fleet:k' }))
    install(s)
    await mount(createElement(RunPage, { id: 'history:v', view: 'overview' }), '/app/runs/history%3Av')
    await flush()
    await advance(200)
    expect(document.querySelector('.rp-cloudnote')).toBeNull()
  })
})
