// @vitest-environment happy-dom
// The Datasets place and the dataset page through the real components with a fake server: the caption box (debounce, one
// save in flight, Changed elsewhere), bulk captions (preview, confirm, changed, undo), destructive actions (plan, then
// token), draft-only rows, the folder dialog, upload and jobs.
import { act, createElement, Fragment, useEffect } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DatasetPage, DatasetSidePanel } from './DatasetPage'
import { DatasetsPage } from './DatasetsPage'
import { forgetDatasetKeep, forgetLocal } from './useDatasets'
import { forgetChoices, useKept } from './kept'
import { confirmLeave, forgetDatasetStores, leaveWarning, UploadStore } from './datasetStore'
import { Toasts } from './Toasts'
import { draftFixture } from './trainFixtures'
import type { DatasetItem, Picture } from './datasetModel'

/** Every picture whose thumbnail was asked for by a drawing: which rows were drawn. */
const drawn = vi.hoisted((): string[] => [])
vi.mock('./datasetModel', async (orig) => {
  const m = await orig<typeof import('./datasetModel')>()
  return { ...m, thumbUrl: (id: string, name: string, ...rest: []) => { drawn.push(name); return m.thumbUrl(id, name, ...rest) } }
})

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const item = (over: Partial<DatasetItem> = {}): DatasetItem => ({
  id: 'd1', name: 'elena', path: 'D:/data/elena', source: 'folder', owned: true, deletable: true, network: false, exists: true, images: 2, captions: 2, videos: 0,
  thumbs: ['a.png'], training: false, check: null, hf: null, in_use: null, ...over
})
const pic = (name: string, text: string, stamp: string): Picture => ({
  name, bytes: 100, caption: { file: name.replace('.png', '.txt'), kind: 'txt', text, stamp }, refs: { face: false, body: false }, look: null
})
const PICS = { total: 2, offset: 0, pictures: [pic('a.png', 'a woman', 's-a'), pic('b.png', 'a man', 's-b')], pairs: null, videos: 0, json_captions: false, family: 'flux' }

interface Reply { status: number; body: unknown }
type Handler = (method: string, path: string, body: unknown, query: URLSearchParams) => Reply | Promise<Reply> | undefined
interface Call { method: string; path: string; body: unknown; query: string }

class Server {
  calls: Call[] = []
  datasets: DatasetItem[] = [item()]
  settings = { local: false, native_dialog: false }
  handlers: Handler[] = []
  handle(url: string, method: string, raw: unknown): Reply | Promise<Reply> {
    const [path, q = ''] = url.split('?')
    let body: unknown = raw
    if (typeof raw === 'string') { try { body = JSON.parse(raw) } catch { body = raw } }
    this.calls.push({ method, path, body, query: q })
    for (const h of this.handlers) {
      const r = h(method, path, body, new URLSearchParams(q))
      if (r) return r
    }
    if (method === 'GET' && path === '/api/v1/datasets') return { status: 200, body: { datasets: this.datasets, root: 'D:/data' } }
    if (method === 'GET' && path === '/api/v1/settings') return { status: 200, body: this.settings }
    if (method === 'GET' && path === '/api/v1/datasets/d1/pictures') return { status: 200, body: PICS }
    if (method === 'GET' && path === '/api/v1/datasets/d1/captions/undo') return { status: 200, body: { available: false } }
    return { status: 404, body: { error: 'not_found', message: 'not found' } }
  }
  to(method: string, re: RegExp): Call[] { return this.calls.filter((c) => c.method === method && re.test(c.path)) }
}

function install(s: Server): void {
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const r = await s.handle(String(url), init?.method ?? 'GET', init?.body)
    return { ok: r.status < 400, status: r.status, text: async () => JSON.stringify(r.body), headers: new Headers() } as Response
  })
}

const flush = () => act(async () => { for (let i = 0; i < 30; i++) await Promise.resolve() })
const advance = async (ms: number) => { await act(async () => { await vi.advanceTimersByTimeAsync(ms) }); await flush() }
async function until(cond: () => boolean, what: string): Promise<void> {
  for (let i = 0; i < 60; i++) {
    if (cond()) return
    await advance(50)
  }
  throw new Error(`timed out waiting for ${what}`)
}

let root: Root | null = null
let host: HTMLElement | null = null
async function mount(s: Server, el: ReturnType<typeof createElement>, ready: () => boolean): Promise<void> {
  install(s)
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(el) })
  await until(ready, 'the page')
}

beforeEach(() => { vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] }); forgetLocal(); forgetDatasetStores(); forgetDatasetKeep(); forgetChoices() })
afterEach(async () => {
  if (root) await act(async () => { root!.unmount() })
  root = null
  host?.remove()
  host = null
  document.body.innerHTML = ''
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

const text = () => document.body.textContent ?? ''
const click = async (el: Element | null | undefined) => { if (!el) throw new Error('no element to click'); await act(async () => { el.dispatchEvent(new MouseEvent('click', { bubbles: true })) }); await flush() }
const btn = (label: string | RegExp): HTMLButtonElement | null => [...document.querySelectorAll<HTMLButtonElement>('button')].find((b) => (typeof label === 'string' ? (b.textContent ?? '').trim() === label || b.getAttribute('aria-label') === label : label.test((b.textContent ?? '') + ' ' + (b.getAttribute('aria-label') ?? '')))) ?? null
const box = (name: string) => document.querySelector<HTMLTextAreaElement>(`textarea[aria-label="Caption of ${name}"]`)!
async function type(el: HTMLInputElement | HTMLTextAreaElement, value: string): Promise<void> {
  await act(async () => {
    const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype
    Object.getOwnPropertyDescriptor(proto, 'value')!.set!.call(el, value)
    el.dispatchEvent(new Event('input', { bubbles: true }))
  })
  await flush()
}
const page = (s: Server) => mount(s, createElement(DatasetPage, { id: 'd1' }), () => document.querySelector('textarea') != null || document.querySelector('[role="alert"]') != null)

describe('a kept page of pictures past the end', () => {
  it('goes to the last page that exists when the dataset shrank', async () => {
    const s = new Server()
    // the kept offset (48) of an earlier visit; the dataset has 20 pictures now
    function Seed() {
      const [, set] = useKept('ds:d1:offset', 0)
      useEffect(() => { set(48) }, [set])
      return null
    }
    const seedHost = document.createElement('div')
    document.body.appendChild(seedHost)
    const seedRoot = createRoot(seedHost)
    await act(async () => { seedRoot.render(createElement(Seed)) })
    await act(async () => { seedRoot.unmount() })
    seedHost.remove()
    s.handlers.push((m, p, _b, q) => (m === 'GET' && p === '/api/v1/datasets/d1/pictures'
      ? { status: 200, body: { ...PICS, total: 20, offset: Number(q.get('offset')), pictures: Number(q.get('offset')) === 0 ? PICS.pictures : [] } }
      : undefined))
    await page(s)
    expect(s.calls.some((c) => c.path.endsWith('/pictures') && c.query.includes('offset=0'))).toBe(true)
    expect(document.querySelector('textarea')).not.toBeNull()
  })
})

describe('the caption box on the dataset page', () => {
  it('saves 600 ms after the last key with the stamp it read, and shows Saved', async () => {
    const s = new Server()
    s.handlers.push((m, p) => (m === 'PUT' && p === '/api/v1/datasets/d1/caption/a.png' ? { status: 200, body: { stamp: 's-a2' } } : undefined))
    await page(s)
    await type(box('a.png'), 'a woman in red')
    await advance(500)
    expect(s.to('PUT', /caption/)).toHaveLength(0)
    await advance(150)
    const puts = s.to('PUT', /caption/)
    expect(puts).toHaveLength(1)
    expect(puts[0].body).toEqual({ text: 'a woman in red', stamp: 's-a', file: 'a.txt' })
    expect(text()).toContain('Saved')
  })

  it('keeps one save in flight and sends the latest text after it, with the stamp the first answer brought', async () => {
    const s = new Server()
    let release: (r: Reply) => void = () => undefined
    s.handlers.push((m, p) => {
      if (m !== 'PUT' || p !== '/api/v1/datasets/d1/caption/a.png') return undefined
      const n = s.to('PUT', /caption/).length
      return n === 1 ? new Promise<Reply>((r) => { release = r }) : { status: 200, body: { stamp: 's-a3' } }
    })
    await page(s)
    await type(box('a.png'), 'one')
    await advance(650)
    expect(s.to('PUT', /caption/)).toHaveLength(1)
    await type(box('a.png'), 'two')
    await advance(650)
    await type(box('a.png'), 'three')
    await advance(650)
    expect(s.to('PUT', /caption/)).toHaveLength(1)
    expect(text()).toContain('Saving')
    await act(async () => { release({ status: 200, body: { stamp: 's-a2' } }) })
    await flush()
    const puts = s.to('PUT', /caption/)
    expect(puts).toHaveLength(2)
    expect(puts[1].body).toEqual({ text: 'three', stamp: 's-a2', file: 'a.txt' })
  })

  it('says Changed elsewhere on a 409, Use mine sends again with force, Load theirs takes the text on disk', async () => {
    const s = new Server()
    s.handlers.push((m, p, b) => {
      if (m !== 'PUT' || !p.startsWith('/api/v1/datasets/d1/caption/')) return undefined
      if ((b as { force?: boolean }).force) return { status: 200, body: { stamp: 's-new' } }
      return { status: 409, body: { error: 'changed', message: 'Changed.', theirs: p.endsWith('a.png') ? 'from the captioner' : 'other', stamp: 'T1' } }
    })
    await page(s)
    await type(box('a.png'), 'mine')
    await advance(650)
    expect(text()).toContain('Changed elsewhere')
    await click(btn('Use mine'))
    const puts = s.to('PUT', /caption\/a\.png/)
    expect(puts[puts.length - 1].body).toEqual({ text: 'mine', stamp: 'T1', file: 'a.txt', force: true })
    expect(text()).not.toContain('Changed elsewhere')
    await type(box('b.png'), 'mine b')
    await advance(650)
    await click(btn('Load theirs'))
    expect(box('b.png').value).toBe('other')
    expect(text()).not.toContain('Changed elsewhere')
  })

  it('shows the reload message for 409 target', async () => {
    const s = new Server()
    s.handlers.push((m) => (m === 'PUT' ? { status: 409, body: { error: 'target', message: 'The caption file for this picture changed. Reload the dataset.' } } : undefined))
    await page(s)
    await type(box('a.png'), 'x')
    await advance(650)
    expect(text()).toContain('The caption file for this picture changed. Reload the dataset.')
  })
})

describe('bulk captions', () => {
  const PREVIEW = { count: 2, changes: [{ name: 'a.png', before: 'a woman', after: 'ohwx, a woman' }, { name: 'b.png', before: 'a man', after: 'ohwx, a man' }], json_skipped: 1, no_caption: 3, note: "This dataset already adds 'ohwx' at training time.", token: 'tok1' }
  async function toBulk(s: Server): Promise<void> {
    await page(s)
    await click(btn('Captions in bulk'))
    await type(document.querySelector<HTMLInputElement>('input[placeholder="e.g. ohwx woman"]')!, 'ohwx')
  }

  it('previews with counts, notes and rows, then applies with the preview token after a confirm with the count', async () => {
    const s = new Server()
    s.handlers.push((m, p, b) => {
      if (m === 'POST' && p.endsWith('/captions/bulk')) return (b as { apply: boolean }).apply ? { status: 200, body: { count: 2 } } : { status: 200, body: PREVIEW }
      return undefined
    })
    await toBulk(s)
    expect(btn('Apply')!.disabled).toBe(true)
    await click(btn('Preview'))
    expect(text()).toContain('2 captions would change.')
    expect(text()).toContain('1 JSON caption left alone')
    expect(text()).toContain('3 pictures without a caption skipped')
    expect(text()).toContain("already adds 'ohwx'")
    expect(text()).toContain('ohwx, a woman')
    await click(btn('Apply'))
    expect(document.querySelector('[role="dialog"]')?.textContent).toContain('Change 2 captions?')
    expect(s.to('POST', /bulk/).filter((c) => (c.body as { apply: boolean }).apply)).toHaveLength(0)
    await click([...document.querySelectorAll('[role="dialog"] button')].find((b) => b.textContent === 'Change 2 captions'))
    const apply = s.to('POST', /bulk/).filter((c) => (c.body as { apply: boolean }).apply)
    expect(apply).toHaveLength(1)
    expect(apply[0].body).toMatchObject({ apply: true, token: 'tok1', trigger: 'ohwx' })
    expect(document.querySelector('[role="dialog"]')).toBeNull()
  })

  it('asks to preview again when the captions changed since the preview', async () => {
    const s = new Server()
    s.handlers.push((m, p, b) => {
      if (m === 'POST' && p.endsWith('/captions/bulk')) return (b as { apply: boolean }).apply ? { status: 409, body: { error: 'changed', message: 'Changed.' } } : { status: 200, body: PREVIEW }
      return undefined
    })
    await toBulk(s)
    await click(btn('Preview'))
    await click(btn('Apply'))
    await click([...document.querySelectorAll('[role="dialog"] button')].find((b) => b.textContent === 'Change 2 captions'))
    expect(text()).toContain('Press Preview again')
    expect(btn('Apply')!.disabled).toBe(true)
  })

  it('offers one undo and says what was restored and what was skipped', async () => {
    const s = new Server()
    s.handlers.push((m, p) => {
      if (m === 'GET' && p.endsWith('/captions/undo')) return { status: 200, body: { available: true, count: 3, time: 1 } }
      if (m === 'POST' && p.endsWith('/captions/undo')) return { status: 200, body: { restored: 2, skipped: ['b.png'] } }
      return undefined
    })
    await page(s)
    await click(btn('Captions in bulk'))
    await until(() => btn(/Undo the last bulk change/) != null, 'the undo button')
    await click(btn(/Undo the last bulk change/))
    expect(text()).toContain('Restored 2 captions. Skipped 1 caption that changed since.')
  })
})

describe('destructive actions', () => {
  it('Delete asks for the plan first, says its words, and only then sends the token', async () => {
    const s = new Server()
    s.handlers.push((m, p, b) => {
      if (m === 'POST' && p === '/api/v1/datasets/d1/delete') return (b as { apply: boolean }).apply ? { status: 200, body: { ok: true } } : { status: 200, body: { images: 2, captions: 2, bytes: 2048, disposal: 'recycle', why: 'It is in your Datasets folder.', token: 'del-tok' } }
      return undefined
    })
    await page(s)
    await click(btn('Delete dataset'))
    expect(s.to('POST', /delete/)).toHaveLength(1)
    expect(s.to('POST', /delete/)[0].body).toEqual({ apply: false })
    const dlg = document.querySelector('[role="dialog"]')!.textContent!
    expect(dlg).toContain('Delete elena?')
    expect(dlg).toContain('2 pictures and 2 caption files')
    expect(dlg).toContain('They go to the Recycle Bin')
    await click([...document.querySelectorAll('[role="dialog"] button')].find((b) => b.textContent === 'Delete dataset'))
    expect(s.to('POST', /delete/)[1].body).toEqual({ apply: true, token: 'del-tok' })
  })

  it('says the plan changed on a 409 and keeps the dialog', async () => {
    const s = new Server()
    s.handlers.push((m, p, b) => {
      if (m === 'POST' && p === '/api/v1/datasets/d1/delete') return (b as { apply: boolean }).apply ? { status: 409, body: { error: 'changed', message: 'x' } } : { status: 200, body: { images: 2, captions: 2, bytes: 1, disposal: 'permanent', token: 't' } }
      return undefined
    })
    await page(s)
    await click(btn('Delete dataset'))
    expect(document.querySelector('[role="dialog"]')!.textContent).toContain('deleted for good')
    await click([...document.querySelectorAll('[role="dialog"] button')].find((b) => b.textContent === 'Delete dataset'))
    expect(document.querySelector('[role="dialog"]')!.textContent).toContain('The dataset changed since this plan')
  })

  it('Remove from list says what is only forgotten, and has no plan call', async () => {
    const s = new Server()
    s.datasets = [item({ source: 'registry', deletable: false })]
    s.handlers.push((m, p) => (m === 'POST' && p.endsWith('/unlist') ? { status: 200, body: { datasets: [], draft_rev: 4 } } : undefined))
    await page(s)
    expect(btn('Delete dataset')).toBeNull()
    await click(btn('Remove from list'))
    expect(document.querySelector('[role="dialog"]')!.textContent).toContain('stay on disk where they are')
    await click([...document.querySelectorAll('[role="dialog"] button')].find((b) => b.textContent === 'Remove from list'))
    expect(s.to('POST', /unlist/)).toHaveLength(1)
  })
})

describe('the Datasets place', () => {
  it('lists a draft-only row with Add to list and no link, and says a network folder must be added', async () => {
    const s = new Server()
    s.datasets = [item(), item({ id: 'd2', name: 'lone', path: 'D:/x/lone', source: 'draft', owned: false, deletable: false, thumbs: [] }), item({ id: 'd3', name: 'netset', path: '//srv/share/netset', source: 'draft', owned: false, deletable: false, network: true, exists: false, thumbs: [] })]
    s.handlers.push((m, p) => (m === 'POST' && p === '/api/v1/datasets/add' ? { status: 200, body: { id: 'd2', datasets: [] } } : undefined))
    await mount(s, createElement(DatasetsPage), () => document.querySelector('.ds-card') != null)
    const cards = [...document.querySelectorAll('.ds-card')]
    expect(cards).toHaveLength(3)
    expect(cards[0].querySelector('a')?.getAttribute('href')).toBe('/app/datasets/d1')
    expect(cards[1].querySelector('a')).toBeNull()
    expect(cards[1].textContent).toContain('Add to list')
    expect(cards[2].textContent).toContain('Network folder: add it to use it')
    await click(cards[1].querySelector('button'))
    expect(s.to('POST', /datasets\/add/)[0].body).toEqual({ path: 'D:/x/lone' })
  })

  it('shows Pick folder only on a viewer on this PC with the native dialog', async () => {
    const remote = new Server()
    await mount(remote, createElement(DatasetsPage), () => document.querySelector('.ds-card') != null)
    await click(btn('Add a folder'))
    expect(btn('Pick folder')).toBeNull()
    await act(async () => { root!.unmount() })
    root = null
    host!.remove()
    document.body.innerHTML = ''
    forgetLocal()
    const here = new Server()
    here.settings = { local: true, native_dialog: true }
    await mount(here, createElement(DatasetsPage), () => document.querySelector('.ds-card') != null)
    await click(btn('Add a folder'))
    expect(btn('Pick folder')).not.toBeNull()
  })

  it('Add from Hugging Face zip: rows of link, name and password; the download box is off; a password is never in the page afterwards', async () => {
    const s = new Server()
    s.handlers.push((m, p) => (m === 'POST' && p === '/api/v1/datasets/hf' ? { status: 200, body: { datasets: [] } } : undefined))
    await mount(s, createElement(DatasetsPage), () => document.querySelector('.ds-card') != null)
    await click(btn('Add from Hugging Face zip'))
    const dl = document.querySelector('[role="checkbox"][aria-label="Download and unzip on this PC now"]')!
    expect(dl.getAttribute('aria-checked')).toBe('false')
    expect(text()).toContain('This page runs on another machine')
    await type(document.querySelector('input[aria-label="Link of zip 1"]')!, 'https://huggingface.co/datasets/x/y/a.zip')
    await type(document.querySelector('input[aria-label="Password of zip 1"]')!, 'hunter2')
    await click([...document.querySelectorAll('[role="dialog"] button')].find((b) => b.textContent === 'Add'))
    expect(s.to('POST', /datasets\/hf$/)[0].body).toEqual({ rows: [{ link: 'https://huggingface.co/datasets/x/y/a.zip', name: '', password: 'hunter2' }], download: false })
    expect(document.documentElement.innerHTML).not.toContain('hunter2')
  })
})

describe('upload', () => {
  it('sends a file with offset and total, and says when it replaced one', async () => {
    const s = new Server()
    s.handlers.push((m, p) => (m === 'PUT' && p.endsWith('/upload') ? { status: 200, body: { replaced: true } } : undefined))
    await page(s)
    const input = document.querySelector<HTMLInputElement>('input[type="file"]')!
    const file = new File(['hello'], 'new one.png', { type: 'image/png' })
    Object.defineProperty(input, 'files', { value: [file], configurable: true })
    await act(async () => { input.dispatchEvent(new Event('change', { bubbles: true })) })
    await until(() => text().includes('Uploaded'), 'the upload')
    const up = s.to('PUT', /upload$/)
    expect(up).toHaveLength(1)
    expect(up[0].query).toMatch(/^name=new%20one\.png&offset=0&total=5&uid=[a-z0-9]{6,40}$/)
    expect(text()).toContain('replaced a file with the same name')
  })
})

describe('what the server added', () => {
  it('shows the row note of a network folder and a bulk apply\'s skipped captions; a download is always plan then apply', async () => {
    const s = new Server()
    s.datasets = [item({ hf: { name: 'zip1', has_password: false, downloaded: false, link: 'https://huggingface.co/x/a.zip' }, source: 'hf', in_use: null })]
    s.handlers.push((m, p, b) => {
      if (m === 'POST' && p === '/api/v1/datasets/hf/zip1/download') return (b as { apply: boolean }).apply ? { status: 200, body: { job: { id: 'h1', dataset_id: 'd1', kind: 'hf', state: 'running', progress: null, text: 'Downloading' } } } : { status: 200, body: { name: 'zip1', id: 'd1', changed: true, message: 'Files changed here will be replaced.', token: 'hf-tok' } }
      if (m === 'GET' && p === '/api/v1/datasets/jobs/h1') return { status: 200, body: { job: { id: 'h1', dataset_id: 'd1', kind: 'hf', state: 'running', progress: null, text: 'Downloading' } } }
      if (m === 'POST' && p.endsWith('/captions/bulk')) return (b as { apply: boolean }).apply ? { status: 200, body: { count: 1, undo: { available: true, count: 1 }, skipped: ['b.txt'] } } : { status: 200, body: { count: 2, changes: [], json_skipped: 0, no_caption: 0, token: 'k' } }
      return undefined
    })
    await page(s)
    await click(btn('Download here'))
    expect(s.to('POST', /hf\/zip1\/download/)).toHaveLength(1)
    expect(document.querySelector('[role="dialog"]')!.textContent).toContain('Files changed here will be replaced.')
    await click([...document.querySelectorAll('[role="dialog"] button')].find((b) => b.textContent === 'Download'))
    expect(s.to('POST', /hf\/zip1\/download/)[1].body).toEqual({ apply: true, token: 'hf-tok' })
    await until(() => text().includes('Downloading'), 'the download job')
    await click(btn('Captions in bulk'))
    await type(document.querySelector<HTMLInputElement>('input[placeholder="e.g. ohwx woman"]')!, 'ohwx')
    await click(btn('Preview'))
    await click(btn('Apply'))
    await click([...document.querySelectorAll('[role="dialog"] button')].find((b) => /^Change 2 captions$/.test(b.textContent ?? '')))
    expect(text()).toContain('1 caption changed by another program during the change and was left alone: b.txt')
  })

  it('counts sound recordings beside the video clips, and does not call a folder of recordings empty', async () => {
    const s = new Server()
    s.datasets = [item({ images: 0, captions: 0, videos: 1, recordings: 3 })]
    s.handlers.unshift((m, p) => (m === 'GET' && p === '/api/v1/datasets/d1/pictures' ? { status: 200, body: { ...PICS, total: 0, pictures: [], recordings: 3, videos: 1 } } : undefined))
    await mount(s, createElement(DatasetPage, { id: 'd1' }), () => text().includes('No pictures, 3'))
    expect(text()).toContain('0 pictures, 0 captioned, 1 video, 3 recordings')
    expect(text()).toContain('No pictures, 3 recordings (a voice trains from these).')
  })

  it('shows the note of a row on the Datasets place', async () => {
    const s = new Server()
    s.datasets = [item({ id: 'd3', name: 'netset', path: '//srv/share/netset', source: 'draft', owned: false, deletable: false, network: true, exists: false, images: null, captions: null, videos: null, thumbs: [], note: 'Network folder: add it to use it.' })]
    await mount(s, createElement(DatasetsPage), () => document.querySelector('.ds-card') != null)
    expect(document.querySelector('.ds-card')!.textContent).toContain('Network folder: add it to use it.')
  })
})

describe('jobs', () => {
  it('polls every second while running, can be cancelled, and shows a failure\'s text', async () => {
    const s = new Server()
    let polls = 0
    s.handlers.push((m, p) => {
      if (m === 'POST' && p.endsWith('/copy-from')) return { status: 200, body: { job: { id: 'j1', dataset_id: 'd1', kind: 'copy', state: 'running', progress: null, text: 'Starting' } } }
      if (m === 'GET' && p === '/api/v1/datasets/jobs/j1') {
        polls++
        return { status: 200, body: { job: polls < 4 ? { id: 'j1', dataset_id: 'd1', kind: 'copy', state: 'running', progress: 0.5, text: 'Copying 5 of 10' } : { id: 'j1', dataset_id: 'd1', kind: 'copy', state: 'failed', progress: 0.5, text: '', error: 'The disk is full.' } } }
      }
      if (m === 'POST' && p.endsWith('/jobs/j1/cancel')) return { status: 200, body: {} }
      return undefined
    })
    await page(s)
    await click(btn('Copy from a folder'))
    await type(document.querySelector<HTMLInputElement>('[role="dialog"] input')!, 'E:/more')
    await click([...document.querySelectorAll('[role="dialog"] button')].find((b) => b.textContent === 'Copy'))
    expect(s.to('POST', /copy-from/)[0].body).toEqual({ path: 'E:/more' })
    await until(() => text().includes('Copying 5 of 10'), 'the progress')
    const before = polls
    await advance(3000)
    expect(polls - before).toBeGreaterThanOrEqual(2)
    expect(polls - before).toBeLessThanOrEqual(3)
    expect(text()).toContain('The disk is full.')
    expect(text()).toContain('Copy: failed')
  })

  it('Cancel sends the cancel call', async () => {
    const s = new Server()
    s.handlers.push((m, p) => {
      if (m === 'POST' && p.endsWith('/copy-from')) return { status: 200, body: { job: 'j2' } }
      if (m === 'GET' && p === '/api/v1/datasets/jobs/j2') return { status: 200, body: { id: 'j2', dataset_id: 'd1', kind: 'copy', state: 'running', progress: 0.1, text: 'Copying' } }
      if (m === 'POST' && p.endsWith('/jobs/j2/cancel')) return { status: 200, body: {} }
      return undefined
    })
    await page(s)
    await click(btn('Copy from a folder'))
    await type(document.querySelector<HTMLInputElement>('[role="dialog"] input')!, 'E:/more')
    await click([...document.querySelectorAll('[role="dialog"] button')].find((b) => b.textContent === 'Copy'))
    await until(() => btn('Cancel') != null, 'the Cancel button')
    await click(btn('Cancel'))
    expect(s.to('POST', /jobs\/j2\/cancel/)).toHaveLength(1)
  })
})

describe('check, near-duplicates and the look filter (slice 2)', () => {
  const look = (mode: 'face' | 'body', marks: string[]) => ({ mode, scores: { 'a.png': 0.2, 'b.png': 0.8, 'c.png': 0.7, 'd.png': 0.6 }, marks, baselines: ['b.png'], median: 0.5, cutoff: 0.3, device: mode === 'face' ? 'cpu' : 'cuda:1', excluded: 2 })

  it('reads the look of the chosen kind, saves marks with the kind, shows the suggest note and a gpu_busy refusal', async () => {
    const s = new Server()
    s.handlers.push((m, p, b, q) => {
      if (p === '/api/v1/datasets/d1/look' && m === 'GET') return { status: 200, body: look((q.get('mode') as 'face' | 'body') ?? 'face', q.get('mode') === 'body' ? ['b.png'] : []) }
      if (p.endsWith('/look/marks')) return { status: 200, body: { mode: (b as { mode: string }).mode, marks: (b as { marked: string[] }).marked } }
      if (p.endsWith('/look/suggest')) return { status: 200, body: { mode: 'body', marks: ['a.png'], cutoff: 0.31, note: 'One picture is under the fence.' } }
      if (p.endsWith('/look/scan')) return { status: 409, body: { error: 'gpu_busy', message: 'Not started: a training run holds the GPU.' } }
      return undefined
    })
    await page(s)
    await click(btn('Look filter'))
    await until(() => text().includes('Median 0.50'), 'the scores')
    expect(text()).toContain('Move all back (2)')
    await click(btn('Body'))
    await until(() => s.calls.some((c) => c.path.endsWith('/look') && c.query === 'mode=body'), 'the body read')
    expect(text()).toContain('cuda:1')
    await click(btn('Mark a.png'))
    expect(s.to('PUT', /look\/marks/)[0].body).toEqual({ marked: ['b.png', 'a.png'], mode: 'body' })
    await click(btn('Auto-suggest'))
    expect(s.to('POST', /look\/suggest/)[0].body).toEqual({ mode: 'body' })
    expect(text()).toContain('One picture is under the fence.')
    await click(btn('Scan'))
    expect(text()).toContain('Not started: a training run holds the GPU.')
  })

  it('moves near-duplicates out after a plan, says what moved, and reads the draft again', async () => {
    const s = new Server()
    s.handlers.push((m, p, b) => {
      if (p === '/api/v1/datasets/d1/check' && m === 'GET') return { status: 200, body: { report: {}, stale: false, findings: [{ kind: 'too_small', text: '1 picture is small.', pictures: ['a.png'] }], resolutions: { buckets: 3, sizes: { '512x512': 2 }, target_mp: 1, upscaled: 1 }, near_dups: [{ pictures: ['a.png', 'b.png'], score: 0.99 }] } }
      if (p.endsWith('/near-dups/move')) return (b as { apply: boolean }).apply ? { status: 200, body: { moved: ['b.png'], errors: [], draft_rev: 5, datasets: [] } } : { status: 200, body: { count: 1, images: 1, captions: 1, bytes: 2048, text: 'One picture moves.', names: ['b.png'], token: 'nd' } }
      return undefined
    })
    await page(s)
    await click(btn('Check'))
    await until(() => text().includes('3 aspect buckets'), 'the report')
    expect(text()).toContain('512x512 (2)')
    await click(btn('Move the others out'))
    expect(document.querySelector('[role="dialog"]')!.textContent).toContain('One picture moves.')
    expect(document.querySelector('[role="dialog"]')!.textContent).toContain('b.png')
    const before = s.calls.filter((c) => c.path === '/api/v1/draft').length
    await click([...document.querySelectorAll('[role="dialog"] button')].find((b) => b.textContent === 'Move them out'))
    expect(s.to('POST', /near-dups\/move/)[1].body).toMatchObject({ apply: true, token: 'nd' })
    expect(s.calls.filter((c) => c.path === '/api/v1/draft').length).toBeGreaterThan(before)
  })
})

// ---------------------------------------------------------------- the review fixes (15 items)

const shell = (s: Server) => mount(s, createElement(DatasetPage, { id: 'd1' }), () => document.querySelector('.ds-head') != null)
const dlg = () => document.querySelector('[role="dialog"]')
const dbtn = (label: string) => [...document.querySelectorAll('[role="dialog"] button')].find((b) => (b.textContent ?? '').trim() === label) as HTMLButtonElement | undefined
let draftRev = 1000
const withDraft = (s: Server, values: Record<string, unknown>) => {
  // the draft store is shared by the tests: each draft is newer than the one before
  draftRev += 100
  let d = { ...draftFixture(), rev: draftRev, values: { ...draftFixture().values, ...values } }
  s.handlers.push((m, p, b) => {
    if (p !== '/api/v1/draft') return undefined
    if (m === 'GET') return { status: 200, body: d }
    if (m === 'PATCH') { d = { ...d, rev: d.rev + 1, values: { ...d.values, ...(b as { set: Record<string, unknown> }).set } }; return { status: 200, body: d } }
    return undefined
  })
}

describe('review fixes: references and training', () => {
  it('1: a reference is written and read as text, one path per line, and removed by the server rule', async () => {
    const s = new Server()
    withDraft(s, { face_refs: 'D:\\Data\\Elena\\a.png\nD:/other/x.png', body_refs: '', datasets: [] })
    s.handlers.unshift((m, p) => (m === 'GET' && p === '/api/v1/datasets/d1/pictures' ? { status: 200, body: { ...PICS, pictures: [{ ...pic('a.png', 'a woman', 's-a'), refs: { face: true, body: false } }, pic('b.png', 'a man', 's-b')] } } : undefined))
    await page(s)
    await until(() => document.querySelector('[aria-pressed="true"]') != null, 'the ref flag')
    const roles = (n: string) => [...document.querySelectorAll(`[aria-label="Roles of ${n}"] button`)]
    await click(roles('a.png')[0])
    await advance(500)
    const patches = s.to('PATCH', /^\/api\/v1\/draft$/)
    expect(patches[patches.length - 1].body).toMatchObject({ set: { face_refs: 'D:/other/x.png' } })
    await click(roles('b.png')[1])
    await advance(500)
    const last = s.to('PATCH', /^\/api\/v1\/draft$/).pop()!.body as { set: { body_refs: unknown } }
    expect(typeof last.set.body_refs).toBe('string')
    expect(last.set.body_refs).toBe('D:/data/elena/b.png')
  })

  it('5: Train on this dataset follows the server flag; unticking removes every row of the folder', async () => {
    const s = new Server()
    s.datasets = [item({ training: true, draft_rows: [0, 1] })]
    withDraft(s, { face_refs: '', body_refs: '', datasets: [{ path: 'D:/data/elena', repeats: 1 }, { path: 'd:\\data\\elena\\', repeats: 2 }, { path: 'E:/keep', repeats: 1 }] })
    await page(s)
    await until(() => text().includes('Training'), 'the training badge')
    await click(document.querySelector('[role="checkbox"]'))
    await advance(500)
    const set = (s.to('PATCH', /^\/api\/v1\/draft$/).pop()!.body as { set: { datasets: { path: string }[] } }).set.datasets
    expect(set.map((r) => r.path)).toEqual(['E:/keep'])
  })
})

describe('review fixes: the action row, dialogs and panel', () => {
  it('2: a zip that is not downloaded and a folder that vanished still offer what works without the folder', async () => {
    const s = new Server()
    s.datasets = [item({ source: 'hf', exists: false, deletable: false, hf: { name: 'zip1', has_password: true, downloaded: false, link: 'https://huggingface.co/x/a.zip' } })]
    await shell(s)
    expect(btn('Download here')).not.toBeNull()
    expect(btn('Change password')).not.toBeNull()
    expect(btn('Forget')).not.toBeNull()
    expect(btn('Upload')).toBeNull()
    const s2 = new Server()
    s2.datasets = [item({ source: 'registry', exists: false, deletable: false })]
    await act(async () => { root!.unmount() })
    root = null
    host?.remove()
    await shell(s2)
    expect(btn('Remove from list')).not.toBeNull()
  })

  it('3: a refused confirm keeps its dialog open with the error inside, and Cancel works', async () => {
    const s = new Server()
    s.handlers.push((m, p, b) => {
      if (m === 'POST' && p.endsWith('/delete')) return (b as { apply: boolean }).apply ? { status: 500, body: { error: 'x', message: 'The disk said no.' } } : { status: 200, body: { count: 1, images: 2, captions: 2, bytes: 10, token: 't' } }
      return undefined
    })
    await page(s)
    await click(btn('Delete dataset'))
    await click(dbtn('Delete dataset'))
    expect(dlg()!.textContent).toContain('The disk said no.')
    expect(dbtn('Delete dataset')!.disabled).toBe(false)
    await click(dbtn('Cancel'))
    expect(dlg()).toBeNull()
  })

  it('3: a refused Remove from list stays in its dialog too', async () => {
    const s = new Server()
    s.datasets = [item({ source: 'registry', deletable: false })]
    s.handlers.push((m, p) => (m === 'POST' && p.endsWith('/unlist') ? { status: 500, body: { error: 'x', message: 'Could not save the list.' } } : undefined))
    await page(s)
    await click(btn('Remove from list'))
    await click(dbtn('Remove from list'))
    expect(dlg()!.textContent).toContain('Could not save the list.')
    await click(dbtn('Cancel'))
    expect(dlg()).toBeNull()
  })

  it('6: Move all back says a taken name gets a numbered name', async () => {
    const s = new Server()
    s.handlers.push((m, p, b, q) => {
      if (m === 'GET' && p === '/api/v1/datasets/d1/look') return { status: 200, body: { mode: 'face', scores: { 'a.png': 0.2, 'b.png': 0.8, 'c.png': 0.7, 'd.png': 0.6 }, marks: [], baselines: [], device: 'cpu', excluded: 2 } }
      if (p.endsWith('/look/move-back')) return { status: 200, body: { count: 2, images: 2, captions: 2, bytes: 1, token: 'b' } }
      return undefined
    })
    await page(s)
    await click(btn('Look filter'))
    await until(() => text().includes('Move all back (2)'), 'the look')
    await click(btn('Move all back (2)'))
    expect(dlg()!.textContent).toContain('numbered name')
    expect(dlg()!.textContent).toContain('blue_2.png')
  })

  it('14: the folder box has a real label, and the side panel is a dialog that closes on Escape', async () => {
    const s = new Server()
    await mount(s, createElement(DatasetSidePanel, { path: 'D:/data/elena', onClose: () => { closed++ } }), () => document.querySelector('textarea') != null)
    const panel = document.querySelector('section.ds-sheet')!
    expect(panel.getAttribute('role')).toBe('dialog')
    await act(async () => { panel.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true })) })
    expect(closed).toBe(1)
  })

  it('15b: Save cache for reuse shows the saved cache and sends the switch', async () => {
    const s = new Server()
    s.datasets = [item({ source: 'hf', hf: { name: 'zip1', has_password: true, downloaded: true, link: 'https://huggingface.co/x/a.zip', save_cache: false, cache: { size: 3 * 1024 ** 3, commit: 'abc', saved: 1797465600 } } })]
    s.handlers.push((m, p) => (m === 'PUT' && p.endsWith('/save_cache') ? { status: 200, body: { name: 'zip1', save_cache: true, cache: null } } : undefined))
    await page(s)
    expect(document.querySelector('[data-testid="saved-cache"]')?.textContent).toBe('Saved cache: 3.00 GB, 2026-12-17')
    const box = document.querySelector<HTMLButtonElement>('button[aria-label="Save cache for reuse"]')
    expect(box?.getAttribute('aria-checked')).toBe('false')
    await click(box)
    expect(s.to('PUT', /\/datasets\/hf\/zip1\/save_cache$/)[0].body).toEqual({ on: true })
  })

  it('15: an empty password says the password is removed; Forget says what stays and what goes', async () => {
    const s = new Server()
    s.datasets = [item({ source: 'hf', hf: { name: 'zip1', has_password: true, downloaded: true, link: 'https://huggingface.co/x/a.zip' } })]
    s.handlers.push((m, p) => (m === 'PUT' && p.endsWith('/password') ? { status: 200, body: { ok: true } } : m === 'POST' && p.endsWith('/forget') ? { status: 200, body: { token: 'f', can_delete_folder: true, message: 'Forget it.' } } : undefined))
    await page(s)
    await click(btn('Change password'))
    expect(dbtn('Remove the password')).toBeDefined()
    await click(dbtn('Remove the password'))
    expect(s.to('PUT', /password$/)[0].body).toEqual({ password: '' })
    expect(dlg()).toBeNull()
    await click(btn('Forget'))
    await until(() => (dlg()?.textContent ?? '').includes('Stays:'), 'the forget plan')
    expect(dlg()!.textContent).toContain('Goes: only the saved link and password.')
  })
})
let closed = 0

describe('review fixes: captions are never lost', () => {
  it('7: leaving with an unsaved caption asks first; a no keeps the page', async () => {
    const s = new Server()
    s.handlers.push((m, p) => (m === 'PUT' && p.endsWith('/caption/a.png') ? new Promise<Reply>(() => undefined) : undefined))
    await page(s)
    await type(box('a.png'), 'typed')
    await advance(650)
    const ask = vi.fn(() => false)
    expect(confirmLeave('d1', ask)).toBe(false)
    expect(ask.mock.calls[0][0]).toContain('1 caption is not saved')
    expect(leaveWarning('d1')).toContain('Leave anyway?')
  })

  it('7: a save that answered after the page was closed is shown when it opens again', async () => {
    const s = new Server()
    let release: (r: Reply) => void = () => undefined
    s.handlers.push((m, p) => (m === 'PUT' && p.endsWith('/caption/a.png') ? new Promise<Reply>((r) => { release = r }) : undefined))
    await page(s)
    await type(box('a.png'), 'typed')
    await advance(650)
    await act(async () => { root!.unmount() })
    root = null
    release({ status: 409, body: { error: 'changed', message: 'Changed.', theirs: 'from the captioner', stamp: 'T1' } })
    await flush()
    host?.remove()
    await page(s)
    expect(box('a.png').value).toBe('typed')
    expect(text()).toContain('Changed elsewhere')
  })

  it('7: a refused caption (target) offers Reload, and a bulk change will not start over it', async () => {
    const s = new Server()
    s.handlers.push((m, p) => (m === 'PUT' && p.endsWith('/caption/a.png') ? { status: 409, body: { error: 'target', message: 'The caption target changed.' } } : undefined))
    await page(s)
    await type(box('a.png'), 'x')
    await advance(650)
    expect(btn('Reload')).not.toBeNull()
    await click(btn('Captions in bulk'))
    await type(document.querySelector<HTMLInputElement>('input[placeholder="e.g. ohwx woman"]')!, 'ohwx')
    await click(btn('Preview'))
    expect(s.to('POST', /captions\/bulk/)).toHaveLength(0)
    expect(text()).toContain('a.png')
    expect(text()).toContain('are not saved')
  })
})

describe('review fixes: uploads', () => {
  const pick = async (files: File[]) => {
    const input = document.querySelector<HTMLInputElement>('input[type="file"]')!
    Object.defineProperty(input, 'files', { value: files, configurable: true })
    await act(async () => { input.dispatchEvent(new Event('change', { bubbles: true })) })
  }
  it('8: a waiting file can be cancelled and never starts; the queue is there when the page opens again', async () => {
    const s = new Server()
    let hold: (r: Reply) => void = () => undefined
    s.handlers.push((m, p) => (m === 'PUT' && p.endsWith('/upload') ? new Promise<Reply>((r) => { hold = r }) : undefined))
    await page(s)
    await pick([new File(['aa'], 'one.png'), new File(['bb'], 'two.png')])
    await flush()
    await click(btn('Cancel the upload of two.png'))
    expect(text()).toContain('Cancelled')
    await act(async () => { root!.unmount() })
    root = null
    host?.remove()
    await page(s)
    expect(text()).toContain('one.png')
    expect(text()).toContain('Cancelled')
    expect(confirmLeave('d1', () => false)).toBe(false)
    hold({ status: 200, body: {} })
    await flush()
    expect(s.to('PUT', /upload$/).every((c) => !c.query.includes('two.png'))).toBe(true)
  })
})

describe('review fixes: check and look', () => {
  it('9: a Check job keeps its progress when you switch tabs; in_use disables the start button with the text', async () => {
    const s = new Server()
    s.handlers.push((m, p) => {
      if (m === 'GET' && p === '/api/v1/datasets/d1/check') return { status: 200, body: { findings: [], resolutions: {}, near_dups: [] } }
      if (m === 'POST' && p === '/api/v1/datasets/d1/check') return { status: 200, body: { job: { id: 'c1', dataset_id: 'd1', kind: 'check', state: 'running', progress: 0.4, text: 'Checking' } } }
      if (m === 'GET' && p === '/api/v1/datasets/jobs/c1') return { status: 200, body: { job: { id: 'c1', dataset_id: 'd1', kind: 'check', state: 'running', progress: 0.4, text: 'Checking pictures' } } }
      return undefined
    })
    await page(s)
    await click(btn('Check'))
    await click(btn('Run the check'))
    await until(() => text().includes('Checking pictures'), 'the job')
    await click(btn('Pictures'))
    await click(btn('Check'))
    expect(text()).toContain('Checking pictures')
    const s2 = new Server()
    s2.datasets = [item({ in_use: 'A run is using this dataset.' })]
    s2.handlers.push((m, p) => (m === 'GET' && p === '/api/v1/datasets/d1/check' ? { status: 200, body: { findings: [], resolutions: {}, near_dups: [] } } : undefined))
    root!.unmount(); root = null
    forgetDatasetStores(); forgetDatasetKeep(); forgetChoices()
    await page(s2)
    await click(btn('Check'))
    expect(btn('Run the check')!.disabled).toBe(true)
  })

  it('11: near-duplicate keep choices default to the first picture and reset when the report reloads; findings use plain words', async () => {
    const s = new Server()
    let reads = 0
    s.handlers.push((m, p) => (m === 'GET' && p === '/api/v1/datasets/d1/check' ? { status: 200, body: { report: {}, findings: [{ kind: 'no_face', text: '1 picture.', pictures: ['a.png'] }, { kind: 'warning', text: 'Odd thing.', pictures: [] }], resolutions: {}, near_dups: reads++ === 0 ? [{ pictures: ['a.png', 'b.png'], score: 0.99 }] : [{ pictures: ['c.png', 'd.png'], score: 0.98 }] } } : undefined))
    s.handlers.push((m, p, b) => {
      if (p.endsWith('/near-dups/move')) return (b as { apply: boolean }).apply ? { status: 200, body: { moved: ['b.png'], errors: [], datasets: [] } } : { status: 200, body: { count: 1, images: 1, captions: 1, bytes: 1, token: 'nd' } }
      return undefined
    })
    await page(s)
    await click(btn('Check'))
    await until(() => text().includes('No face found'), 'the report')
    expect(text()).not.toContain('no_face')
    expect(text()).toContain('Odd thing.')
    await click(document.querySelector('input[aria-label="Keep b.png"]'))
    await click(btn('Move the others out'))
    expect(s.to('POST', /near-dups\/move/)[0].body).toMatchObject({ groups: [{ keep: 'b.png', others: ['a.png'] }] })
    await click(dbtn('Move them out'))
    await until(() => text().includes('similarity 0.98'), 'the new report')
    await click(btn('Move the others out'))
    expect(s.to('POST', /near-dups\/move/).pop()!.body).toMatchObject({ groups: [{ keep: 'c.png', others: ['d.png'] }] })
  })

  it('10: marks are sent one at a time, the latest wanted set last, and the look is read again', async () => {
    const s = new Server()
    const puts: ((r: Reply) => void)[] = []
    s.handlers.push((m, p, b) => {
      if (m === 'GET' && p === '/api/v1/datasets/d1/look') return { status: 200, body: { mode: 'face', scores: { 'a.png': 0.2, 'b.png': 0.8, 'c.png': 0.7, 'd.png': 0.6 }, marks: [], baselines: [], device: 'cpu', excluded: 0 } }
      if (m === 'PUT' && p.endsWith('/look/marks')) return new Promise<Reply>((r) => { puts.push((x) => r(x)); void b })
      return undefined
    })
    await page(s)
    await click(btn('Look filter'))
    await until(() => btn('Mark a.png') != null, 'the look')
    await click(btn('Mark a.png'))
    await click(btn('Mark b.png'))
    await click(btn('Mark c.png'))
    expect(s.to('PUT', /look\/marks/)).toHaveLength(1)
    const firstBody = s.to('PUT', /look\/marks/)[0].body as { marked: string[] }
    puts[0]({ status: 200, body: { marks: firstBody.marked } })
    await flush()
    const all = s.to('PUT', /look\/marks/)
    expect(all).toHaveLength(2)
    expect((all[1].body as { marked: string[] }).marked).toEqual(['a.png', 'b.png', 'c.png'])
    const before = s.calls.filter((c) => c.method === 'GET' && c.path.endsWith('/look')).length
    puts[1]({ status: 200, body: { marks: ['a.png', 'b.png', 'c.png'] } })
    await flush()
    expect(s.calls.filter((c) => c.method === 'GET' && c.path.endsWith('/look')).length).toBeGreaterThan(before)
  })
})

describe('review fixes: small things', () => {
  it('12: an empty note falls back to the local text', async () => {
    const s = new Server()
    s.datasets = [item({ source: 'draft', owned: false, deletable: false, network: true, exists: false, note: '' })]
    await shell(s)
    expect(text()).toContain('Network folder: add it to use it.')
  })

  it('13: a failed row with no row number keeps every row sent, with the message', async () => {
    const s = new Server()
    s.handlers.push((m, p) => (m === 'POST' && p === '/api/v1/datasets/hf' ? { status: 200, body: { added: [], failed: [{ row: null, message: 'The Hugging Face site did not answer.' }] } } : undefined))
    await mount(s, createElement(DatasetsPage), () => document.querySelector('.ds-card') != null || btn(/Hugging Face/) != null)
    await click(btn(/Hugging Face/))
    const links = [...document.querySelectorAll<HTMLInputElement>('[role="dialog"] input')]
    await type(links[0], 'https://huggingface.co/x/a.zip')
    await click(dbtn('Add'))
    expect(dlg()!.textContent).toContain('The Hugging Face site did not answer.')
    expect((document.querySelector<HTMLInputElement>('[role="dialog"] input')!).value).toBe('https://huggingface.co/x/a.zip')
  })
})

describe('review fixes: the server fields of the second round', () => {
  it('an unreadable caption is shown read-only with its sentence, and a control note is shown', async () => {
    const s = new Server()
    s.handlers.push((m, p) => (m === 'GET' && p === '/api/v1/datasets/d1/pictures' ? { status: 200, body: { ...PICS, control_note: 'Control pictures come from the folder control.', pictures: [{ ...pic('a.png', '', 'none'), caption: { file: 'a.txt', kind: 'txt', text: '', stamp: 'none', error: 'This caption is a link out of the dataset.' } }, pic('b.png', 'a man', 's-b')] } } : undefined))
    await page(s)
    expect(box('a.png').readOnly).toBe(true)
    expect(text()).toContain('This caption is a link out of the dataset.')
    expect(text()).toContain('Control pictures come from the folder control.')
    await type(box('a.png'), 'x')
    await advance(700)
    expect(s.to('PUT', /caption\/a\.png/)).toHaveLength(0)
  })

  it('a control folder that is not set as the control folder is a warning on the dataset', async () => {
    const hint = 'This dataset has a `control` folder. Until it is set, its 4 pictures train as ordinary pictures.'
    const s = new Server()
    s.handlers.push((m, p) => (m === 'GET' && p === '/api/v1/datasets/d1/pictures' ? { status: 200, body: { ...PICS, control_hint: hint } } : undefined))
    await page(s)
    const note = document.querySelector('[data-testid="control-hint"]')
    expect(note?.textContent).toBe(hint)
    expect(note?.className).toContain('ds-note--warn')
  })

  it('no warning when the server sends none', async () => {
    const s = new Server()
    await page(s)
    expect(document.querySelector('[data-testid="control-hint"]')).toBeNull()
    expect(document.querySelector('[data-testid="left-out"]')).toBeNull()
  })

  it('pictures of a type that is not read are a warning on the dataset, also when it has no other picture', async () => {
    const left = '2 pictures are left out, because the Trainer does not read their types: 2 .heic (IMG_1.heic, IMG_2.heic).'
    const s = new Server()
    s.handlers.unshift((m, p) => (m === 'GET' && p === '/api/v1/datasets/d1/pictures' ? { status: 200, body: { ...PICS, total: 0, pictures: [], left_out: left } } : undefined))
    await mount(s, createElement(DatasetPage, { id: 'd1' }), () => text().includes('No pictures.'))
    const note = document.querySelector('[data-testid="left-out"]')
    expect(note?.textContent).toBe(left)
    expect(note?.className).toContain('ds-note--warn')
  })

  it('a save refused as unreadable shows the server words in the error line', async () => {
    const s = new Server()
    s.handlers.push((m, p) => (m === 'PUT' && p.endsWith('/caption/a.png') ? { status: 409, body: { error: 'unreadable', message: 'The caption on disk cannot be read now.' } } : undefined))
    await page(s)
    await type(box('a.png'), 'x')
    await advance(650)
    expect(text()).toContain('The caption on disk cannot be read now.')
  })

  it('the bulk preview says how many captions cannot be read', async () => {
    const s = new Server()
    s.handlers.push((m, p) => (m === 'POST' && p.endsWith('/captions/bulk') ? { status: 200, body: { count: 1, changes: [], json_skipped: 0, no_caption: 0, unreadable: 2, token: 'k' } } : undefined))
    await page(s)
    await click(btn('Captions in bulk'))
    await type(document.querySelector<HTMLInputElement>('input[placeholder="e.g. ohwx woman"]')!, 'ohwx')
    await click(btn('Preview'))
    expect(text()).toContain('2 captions that cannot be read or changed left alone')
  })

  it('Forget with the folder says deleted for good and shows the changed-files warning', async () => {
    const s = new Server()
    s.datasets = [item({ source: 'hf', hf: { name: 'zip1', has_password: false, downloaded: true, link: 'https://huggingface.co/x/a.zip' } })]
    s.handlers.push((m, p) => (m === 'POST' && p.endsWith('/forget') ? { status: 200, body: { token: 'f', can_delete_folder: true, images: 2, captions: 2, bytes: 2048, disposal: 'permanent', warning: '3 files were changed here since the unzip.', message: 'Forget it.' } } : undefined))
    await page(s)
    await click(btn('Forget'))
    await until(() => (dlg()?.textContent ?? '').includes('Also delete'), 'the plan')
    expect(dlg()!.textContent).not.toContain('3 files were changed')
    await click(document.querySelector('[role="dialog"] [role="checkbox"]'))
    await until(() => (dlg()?.textContent ?? '').includes('3 files were changed'), 'the plan with the folder')
    expect(dlg()!.textContent).toContain('deleted for good')
  })

  it('unticking removes the rows the server counts (draft_rows), whatever their spelling', async () => {
    const s = new Server()
    s.datasets = [item({ training: true, draft_rows: [1] })]
    withDraft(s, { face_refs: '', body_refs: '', datasets: [{ path: 'E:/keep', repeats: 1 }, { path: 'E:/link-to-elena', repeats: 1 }] })
    await page(s)
    await until(() => text().includes('Training'), 'the badge')
    await click(document.querySelector('[role="checkbox"]'))
    await advance(500)
    const set = (s.to('PATCH', /^\/api\/v1\/draft$/).pop()!.body as { set: { datasets: { path: string }[] } }).set.datasets
    expect(set.map((r) => r.path)).toEqual(['E:/keep'])
  })

  it('Move out sends the kind with the plan and with the apply, and shows a refusal as given', async () => {
    const s = new Server()
    s.handlers.push((m, p, b) => {
      if (m === 'GET' && p === '/api/v1/datasets/d1/look') return { status: 200, body: { mode: 'face', scores: { 'a.png': 0.2, 'b.png': 0.8, 'c.png': 0.7, 'd.png': 0.6 }, marks: ['a.png'], baselines: [], device: 'cpu', excluded: 0 } }
      if (p.endsWith('/look/move-out')) return (b as { apply: boolean }).apply ? { status: 409, body: { error: 'refused', message: 'The excluded_by_look folder is a link.' } } : { status: 200, body: { count: 1, images: 1, captions: 1, bytes: 1, text: '1 picture marked in the Face scan moves.', token: 'm' } }
      return undefined
    })
    await page(s)
    await click(btn('Look filter'))
    await until(() => btn('Mark a.png') != null, 'the look')
    await click(btn(/Move .*out/))
    expect(s.to('POST', /look\/move-out/)[0].body).toEqual({ apply: false, mode: 'face' })
    expect(dlg()!.textContent).toContain('marked in the Face scan')
    await click(dbtn('Move them out'))
    expect(s.to('POST', /look\/move-out/)[1].body).toMatchObject({ apply: true, mode: 'face' })
    expect(dlg()!.textContent).toContain('The excluded_by_look folder is a link.')
  })
})

describe('failed writes of a bulk change', () => {
  it('names the captions that could not be written after an apply and after an undo', async () => {
    const s = new Server()
    s.handlers.push((m, p, b) => {
      if (m === 'POST' && p.endsWith('/captions/bulk')) return (b as { apply: boolean }).apply ? { status: 200, body: { count: 1, undo: { available: true, count: 1 }, failed: ['a.txt', 'b.txt'] } } : { status: 200, body: { count: 2, changes: [], json_skipped: 0, no_caption: 0, token: 'k' } }
      if (m === 'GET' && p.endsWith('/captions/undo')) return { status: 200, body: { available: true, count: 1 } }
      if (m === 'POST' && p.endsWith('/captions/undo')) return { status: 200, body: { restored: 1, skipped: [], failed: ['c.txt'] } }
      return undefined
    })
    await page(s)
    await click(btn('Captions in bulk'))
    await type(document.querySelector<HTMLInputElement>('input[placeholder="e.g. ohwx woman"]')!, 'ohwx')
    await click(btn('Preview'))
    await click(btn('Apply'))
    await click(dbtn('Change 2 captions'))
    expect(text()).toContain('2 captions could not be written: a.txt, b.txt.')
    await click(btn(/Undo the last bulk change/))
    expect(text()).toContain('1 caption could not be written: c.txt. The undo copy is kept: try Undo again.')
  })
})

describe('demo check fixes', () => {
  const checkBody = (near: unknown[]) => ({ report: {}, findings: [], resolutions: { buckets: 1, sizes: { '512x512': 2 }, upscaled: [['beach_01.png', 256], ['beach_02.png', 256]] }, near_dups: near })

  it('1, 2, 3: upscaled pairs become a count and a Show link; the intro is true; the near-dup confirm shows only the server text', async () => {
    const s = new Server()
    s.handlers.push((m, p, b) => {
      if (m === 'GET' && p === '/api/v1/datasets/d1/check') return { status: 200, body: checkBody([{ pictures: ['a.png', 'b.png'], score: 0.99 }]) }
      if (p.endsWith('/near-dups/move')) return { status: 200, body: { count: 1, images: 1, captions: 1, bytes: 2048, text: 'One picture moves to excluded_by_look.', names: ['b.png'], token: 'nd' } }
      return undefined
    })
    await page(s)
    await click(btn('Check'))
    await until(() => text().includes('would be made larger'), 'the report')
    expect(text()).toContain('2 pictures would be made larger to fit.')
    expect(text()).not.toContain('beach_01.png,256')
    expect(btn('Show 2 pictures')).not.toBeNull()
    expect(text()).toContain('Looks for faces that are missing, too small or cut off, pictures that would be upscaled a lot, and near-duplicates.')
    await click(btn('Move the others out'))
    expect(dlg()!.textContent).toContain('Move 1 picture out?')
    expect(dlg()!.textContent).toContain('One picture moves to excluded_by_look.')
    expect(dlg()!.textContent).not.toContain('These pictures are moved into')
  })

  it('4: Move all back is off when nothing is excluded, and shows the count when something is', async () => {
    const mk = (excluded: number) => {
      const s = new Server()
      s.handlers.push((m, p) => (m === 'GET' && p === '/api/v1/datasets/d1/look' ? { status: 200, body: { mode: 'face', scores: { 'a.png': 0.2 }, marks: [], baselines: [], device: 'cpu', excluded } } : undefined))
      return s
    }
    await page(mk(0))
    await click(btn('Look filter'))
    await until(() => btn(/Move all back/) != null, 'the look')
    expect(btn(/Move all back/)!.disabled).toBe(true)
    await act(async () => { root!.unmount() })
    root = null
    host?.remove()
    forgetDatasetStores(); forgetDatasetKeep(); forgetChoices()
    await page(mk(3))
    await click(btn('Look filter'))
    await until(() => btn('Move all back (3)') != null, 'the count')
    expect(btn('Move all back (3)')!.disabled).toBe(false)
  })

  it('5: a zip that is not downloaded yet says so', async () => {
    const s = new Server()
    s.datasets = [item({ source: 'hf', exists: false, deletable: false, hf: { name: 'zip1', has_password: false, downloaded: false, link: 'https://huggingface.co/x/a.zip' } })]
    await shell(s)
    expect(text()).toContain('Not downloaded yet: press Download here.')
    expect(text()).not.toContain('not on this PC any more')
  })
})

describe('dataset clean-up in place', () => {
  const answer = (extra: Record<string, unknown> = {}) => ({ ...PICS, matching: 2, ...extra })
  const pictures = (s: Server, body: (q: URLSearchParams) => unknown) =>
    s.handlers.push((m, p, _b, q) => (m === 'GET' && p === '/api/v1/datasets/d1/pictures' ? { status: 200, body: body(q) } : undefined))
  const moves = (s: Server) => s.handlers.push((m, p, b) => {
    if (m !== 'POST' || !p.startsWith('/api/v1/datasets/d1/pictures/move-')) return undefined
    const { names, apply } = b as { names: string[]; apply?: boolean }
    if (p.endsWith('move-back')) return { status: 200, body: { moved: names, errors: [], excluded: 0 } }
    if (!apply) return { status: 200, body: { token: `t-${names[0]}` } }
    return { status: 200, body: { moved: names, places: { [names[0]]: names[0] === 'a.png' ? 'a_2.png' : names[0] }, errors: [], draft_rev: 1 } }
  })
  const query = () => document.querySelector<HTMLInputElement>('.ds-filter input')!
  /** The page with the app's messages beside it (Undo is a button in one). */
  const withToasts = (s: Server) => mount(s, createElement(Fragment, null, createElement(DatasetPage, { id: 'd1' }), createElement(Toasts)), () => document.querySelector('textarea') != null)

  it('asks for the filtered pictures from the first page, and the pager counts the matches', async () => {
    const s = new Server()
    pictures(s, (q) => answer({ total: 80, matching: q.get('q') ? 30 : 80, offset: Number(q.get('offset')) }))
    await page(s)
    await click(btn('Next'))
    await type(query(), 'red coat')
    await advance(400)
    const last = s.to('GET', /pictures$/).at(-1)!.query
    expect(new URLSearchParams(last).get('q')).toBe('red coat')
    expect(new URLSearchParams(last).get('offset')).toBe('0')
    expect(text()).toContain('Matches 1 to 24 of 30 (80 pictures in the dataset)')
    await click(btn('Next'))
    expect(btn('Next')!.disabled).toBe(true)
    await click(btn('No caption'))
    expect(new URLSearchParams(s.to('GET', /pictures$/).at(-1)!.query).get('show')).toBe('no_caption')
    expect(new URLSearchParams(s.to('GET', /pictures$/).at(-1)!.query).get('offset')).toBe('0')
  })

  it('queues quick clicks: plan then apply, one picture after the other, and one Undo sends the places back', async () => {
    const s = new Server()
    pictures(s, () => answer())
    moves(s)
    await withToasts(s)
    const first = btn('Set aside a.png')!, second = btn('Set aside b.png')!
    await act(async () => { first.click(); second.click() })
    await flush()
    await until(() => s.to('POST', /move-out$/).length === 4, 'both moves')
    expect(s.to('POST', /move-out$/).map((c) => c.body)).toEqual([
      { names: ['a.png'], apply: false }, { names: ['a.png'], apply: true, token: 't-a.png' },
      { names: ['b.png'], apply: false }, { names: ['b.png'], apply: true, token: 't-b.png' }
    ])
    await until(() => text().includes('Set aside 2 pictures'), 'one message for both')
    await click(btn('Undo'))
    await until(() => s.to('POST', /move-back$/).length === 1, 'the undo')
    expect(s.to('POST', /move-back$/)[0].body).toEqual({ names: ['a_2.png', 'b.png'] })
    await until(() => text().includes('Tick Face ref and Body ref again'), 'what to tick again')
  })

  it('saves the caption being typed before its picture moves, and keeps the picture when it cannot', async () => {
    const s = new Server()
    let fail = false
    pictures(s, () => answer())
    moves(s)
    s.handlers.push((m, p) => (m === 'PUT' && p.startsWith('/api/v1/datasets/d1/caption/')
      ? fail ? { status: 500, body: { error: 'write', message: 'disk full' } } : { status: 200, body: { stamp: 's-new' } } : undefined))
    await withToasts(s)
    await type(box('a.png'), 'typed just now')
    await click(btn('Set aside a.png'))
    await until(() => s.to('POST', /move-out$/).length === 2, 'the move')
    const order = s.calls.filter((c) => c.method !== 'GET' && c.path.startsWith('/api/v1/datasets/d1')).map((c) => c.method)
    expect(order).toEqual(['PUT', 'POST', 'POST'])
    fail = true
    await type(box('b.png'), 'will not save')
    await click(btn('Set aside b.png'))
    await until(() => text().includes('b.png was not set aside'), 'the refusal')
    expect(s.to('POST', /move-out$/)).toHaveLength(2)
    expect(box('b.png').value).toBe('will not save')
  })

  it('takes a set aside picture off the Look scan baselines, also from the answer kept from before', async () => {
    const s = new Server()
    pictures(s, () => answer())
    moves(s)
    // (this server still names it: the page itself must not send it on)
    s.handlers.push((m, p) => (m === 'GET' && p === '/api/v1/datasets/d1/look' ? { status: 200, body: { mode: 'face', scores: {}, marks: [], baselines: ['a.png', 'b.png'], median: null, cutoff: null, device: 'cpu', excluded: 0 } } : undefined))
    s.handlers.push((m, p) => (m === 'POST' && p.endsWith('/look/scan') ? { status: 409, body: { error: 'gpu_busy', message: 'no' } } : undefined))
    await page(s)
    const scanned = async () => {
      await click(btn('Look filter'))
      await click(btn('Scan'))
      const sent = s.to('POST', /look\/scan$/).at(-1)!.body
      await click(btn('Pictures'))
      return sent
    }
    await click(btn('Set aside a.png'))
    await until(() => s.to('POST', /move-out$/).length === 2, 'the move')
    expect(await scanned()).toEqual({ mode: 'face', baselines: ['b.png'] })
    // the page opened again
    await act(async () => { root!.unmount() })
    root = null
    host!.remove()
    host = null
    await page(s)
    expect(await scanned()).toEqual({ mode: 'face', baselines: ['b.png'] })
  })

  it('says when some of an Undo were not set aside any more', async () => {
    const s = new Server()
    pictures(s, () => answer())
    s.handlers.push((m, p) => (m === 'POST' && p.endsWith('/pictures/move-back') ? { status: 200, body: { moved: ['b.png'], errors: [], gone: ['a_2.png'], excluded: 0 } } : undefined))
    moves(s)
    await withToasts(s)
    await click(btn('Set aside a.png'))
    await click(btn('Set aside b.png'))
    await until(() => text().includes('Set aside 2 pictures'), 'one message for both')
    await click(btn('Undo'))
    await until(() => text().includes('1 picture was not set aside any more.'), 'the note')
    expect(text()).toContain('Brought back b.png.')
    expect(text()).not.toContain('Not brought back')
  })

  it('shows the set aside pictures read only, with Restore', async () => {
    const s = new Server()
    pictures(s, (q) => q.get('show') === 'moved' ? answer({ matching: 1, pictures: [{ ...pic('a.png', 'old words', 's'), moved: true, flags: [] }] }) : answer())
    moves(s)
    await page(s)
    await click(btn('Set aside'))
    expect(text()).toContain('old words')
    expect(document.querySelector('textarea')).toBeNull()
    expect(document.querySelector('.ds-pic img')!.getAttribute('src')).toContain('/thumb/a.png?moved=1')
    await click(btn('Restore a.png'))
    await until(() => s.to('POST', /move-back$/).length === 1, 'the restore')
    expect(s.to('POST', /move-back$/)[0].body).toEqual({ names: ['a.png'] })
  })

  it('lists the caption findings of the check, without a saved report, and opens their pictures', async () => {
    const s = new Server()
    s.handlers.push((m, p) => (m === 'GET' && p === '/api/v1/datasets/d1/check' ? { status: 200, body: {
      report: null, stale: false, findings: [], resolutions: null, near_dups: [],
      captions: { limit: 77, repeated: [{ text: 'a woman', pictures: ['a.png', 'b.png'] }], too_long: [{ name: 'a.png', tokens: 90 }], common: [{ word: 'beach', count: 10, of: 10, pictures: ['a.png'] }] }
    } } : undefined))
    await page(s)
    await click(btn('Check'))
    await until(() => text().includes('Same caption on 2 pictures'), 'the findings')
    expect(text()).toContain('Probably too long')
    expect(text()).toContain('"beach" is in 10 of 10 captions')
    await click(btn('Show 2 pictures'))
    expect(document.querySelector('img[src*="/image/a.png"]')).not.toBeNull()
  })
})

describe('a queue of many files, and a look with many pictures', () => {
  const start = async (files: File[]) => {
    const input = document.querySelector<HTMLInputElement>('input[type="file"]')!
    Object.defineProperty(input, 'files', { value: files, configurable: true })
    await act(async () => { input.dispatchEvent(new Event('change', { bubbles: true })) })
  }
  it('reads the dataset again a few times for many files, not once per file, and once more at the end', async () => {
    const s = new Server()
    let up = 0
    let readAt = 0
    s.handlers.push((m, p) => {
      if (m === 'PUT' && p.endsWith('/upload')) { up++; return { status: 200, body: {} } }
      if (m === 'GET' && p.endsWith('/pictures')) readAt = up
      return undefined
    })
    await page(s)
    const reads = () => s.to('GET', /d1\/pictures$/).length + s.to('GET', /\/datasets$/).length
    const before = reads()
    await start(Array.from({ length: 60 }, (_, i) => new File(['aa'], `n${i}.png`)))
    await until(() => (text().match(/Uploaded/g) ?? []).length === 60, 'all files')
    await flush()
    expect(up).toBe(60)
    expect(readAt).toBe(60) // the last read saw every file
    expect(reads() - before).toBeLessThanOrEqual(6)
    await advance(5000)
    expect(reads() - before).toBeLessThanOrEqual(6)
  })
  it('tells the page of many files a few times, shows the end at once, and Cancel all is one change', async () => {
    const files = (n: number) => Array.from({ length: n }, (_, i) => new File(['aa'], `n${i}.png`))
    const store = new UploadStore('d1', { put: async () => ({}), there: async () => false })
    let told = 0
    store.subscribe(() => { told++ })
    store.add(files(50))
    for (let i = 0; i < 100 && store.busy; i++) await flush()
    expect(store.getSnapshot().items.every((i) => i.state === 'done')).toBe(true)
    expect(told).toBeLessThanOrEqual(5)
    const slow = new UploadStore('d2', { put: (_i, _n, _o, _t, _p, _u, signal) => new Promise((_r, no) => { signal.addEventListener('abort', () => no(new Error('aborted'))) }), there: async () => false })
    slow.add(files(50))
    await flush()
    told = 0
    slow.subscribe(() => { told++ })
    slow.cancelAll()
    expect(told).toBe(1)
    expect(slow.getSnapshot().items.filter((i) => i.state === 'cancelled')).toHaveLength(49)
    await flush()
    expect(slow.busy).toBe(false)
    expect(slow.getSnapshot().items.every((i) => i.state === 'cancelled')).toBe(true)
  })
  it('draws only the marked row again', async () => {
    const s = new Server()
    const scores = Object.fromEntries(Array.from({ length: 40 }, (_, i) => [`p${i}.png`, i / 40]))
    let marks = ['p3.png']
    s.handlers.push((m, p, b) => {
      if (m === 'GET' && p.endsWith('/look')) return { status: 200, body: { mode: 'face', scores, marks, baselines: [], device: 'cpu', excluded: 0 } }
      if (m === 'PUT' && p.endsWith('/look/marks')) {
        marks = (b as { marked: string[] }).marked
        return { status: 200, body: { marks } }
      }
      return undefined
    })
    await page(s)
    await click(btn('Look filter'))
    await until(() => btn('Mark p0.png') != null, 'the look')
    drawn.length = 0
    await click(btn('Mark p1.png'))
    expect(btn('Mark p1.png')!.getAttribute('aria-pressed')).toBe('true')
    expect(btn('Mark p3.png')!.getAttribute('aria-pressed')).toBe('true')
    expect((s.to('PUT', /look\/marks/)[0].body as { marked: string[] }).marked).toEqual(['p3.png', 'p1.png'])
    expect(new Set(drawn.filter((n) => /^p\d/.test(n)))).toEqual(new Set(['p1.png']))
  })
})

describe('is this a viewer on this PC', () => {
  it('asks again after a settings read that failed', async () => {
    const s = new Server()
    s.settings = { local: true, native_dialog: true }
    let n = 0
    s.handlers.push((m, p) => (m === 'GET' && p === '/api/v1/settings' && ++n === 1 ? { status: 502, body: { error: 'x', message: 'x' } } : undefined))
    await mount(s, createElement(DatasetsPage), () => text().includes('elena'))
    await advance(1500)
    expect(n).toBe(2)
    await click(btn('Add a folder'))
    expect(btn('Pick folder')).not.toBeNull()
  })
})
