// @vitest-environment happy-dom
// "Ignore areas" through the real dataset page with a fake server: the cards' share, painting with the pointer and the
// keys, undo, clear, save, the unsaved-changes question, a changed mask and paint kept when the page goes.
import { inflateSync } from 'node:zlib'
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DatasetPage } from './DatasetPage'
import { forgetDatasetKeep, forgetLocal } from './useDatasets'
import { forgetChoices } from './kept'
import { forgetDatasetStores, leaveWarning } from './datasetStore'
import { readMaskBits } from './maskImage'
import type { DatasetItem, Picture } from './datasetModel'
import type { MaskAnswer } from './maskModel'

vi.mock('./maskImage', () => ({ readMaskBits: vi.fn() }))
;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const item: DatasetItem = {
  id: 'd1', name: 'elena', path: 'D:/data/elena', source: 'folder', owned: true, deletable: true, network: false, exists: true, images: 2, captions: 2, videos: 0,
  thumbs: [], training: false, check: null, hf: null, in_use: null
}
const pic = (name: string, over: Partial<Picture> = {}): Picture => ({
  name, bytes: 100, caption: { file: name.replace('.png', '.txt'), kind: 'txt', text: 'x', stamp: 's' }, refs: { face: false, body: false }, look: null, ignored: null, ...over
})

interface Call { method: string; path: string; query: string; body: unknown }
class Server {
  calls: Call[] = []
  pictures: Picture[] = [pic('a.png'), pic('b.png')]
  pairs: unknown = null
  mask: MaskAnswer = { width: 100, height: 50, photo: 'p1', stamp: 'none', png: null, ignored: null }
  /** Answers for the next writes of the mask, before the plain yes. */
  refusals: { status: number; body: unknown }[] = []
  handle(url: string, method: string, body: unknown): { status: number; body: unknown } {
    const [path, query = ''] = url.split('?')
    this.calls.push({ method, path, query, body })
    if (path === '/api/v1/datasets') return { status: 200, body: { datasets: [item], root: 'D:/data' } }
    if (path === '/api/v1/settings') return { status: 200, body: { local: false, native_dialog: false } }
    if (path === '/api/v1/datasets/d1/pictures') return { status: 200, body: { total: 2, offset: 0, pictures: this.pictures, pairs: this.pairs, videos: 0, json_captions: false, family: 'flux' } }
    if (path.startsWith('/api/v1/datasets/d1/mask/')) {
      if (method === 'GET') return { status: 200, body: this.mask }
      return this.refusals.shift() ?? { status: 200, body: method === 'DELETE' ? { stamp: 'none', ignored: null } : { stamp: 'new', ignored: 0.1 } }
    }
    return { status: 404, body: { error: 'not_found', message: 'not found' } }
  }
  writes(): Call[] { return this.calls.filter((c) => c.method !== 'GET' && c.path.includes('/mask/')) }
}

/** The black pixels of the PNG a write sent, as "x,y". */
async function black(call: Call): Promise<Set<string>> {
  const png = new Uint8Array(await (call.body as Blob).arrayBuffer())
  const view = new DataView(png.buffer)
  const width = view.getUint32(16)
  const height = view.getUint32(20)
  const data: number[] = []
  for (let at = 8; at < png.length; at += view.getUint32(at) + 12) {
    if (String.fromCharCode(...png.slice(at + 4, at + 8)) === 'IDAT') data.push(...png.slice(at + 8, at + 8 + view.getUint32(at)))
  }
  const raw = inflateSync(Uint8Array.from(data))
  const row = 1 + Math.ceil(width / 8)
  const out = new Set<string>()
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) if (!(raw[y * row + 1 + (x >> 3)] & (128 >> (x & 7)))) out.add(`${x},${y}`)
  return out
}

let root: Root | null = null
let host: HTMLElement | null = null
const tick = () => act(async () => { await new Promise((r) => setTimeout(r, 5)) })
async function until(cond: () => boolean, what: string): Promise<void> {
  for (let i = 0; i < 100; i++) {
    if (cond()) return
    await tick()
  }
  throw new Error(`timed out waiting for ${what}`)
}
async function mount(s: Server): Promise<void> {
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const r = s.handle(String(url), init?.method ?? 'GET', init?.body)
    return { ok: r.status < 400, status: r.status, text: async () => JSON.stringify(r.body), headers: new Headers() } as Response
  })
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(createElement(DatasetPage, { id: 'd1' })) })
  await until(() => document.querySelector('textarea') != null, 'the page')
}
async function unmount(): Promise<void> {
  if (root) await act(async () => { root!.unmount() })
  root = null
  host?.remove()
}

beforeEach(() => { forgetLocal(); forgetDatasetStores(); forgetDatasetKeep(); forgetChoices(); vi.mocked(readMaskBits).mockReset() })
afterEach(async () => { await unmount(); document.body.innerHTML = ''; vi.unstubAllGlobals() })

const text = () => document.body.textContent ?? ''
const btn = (label: string) => [...document.querySelectorAll<HTMLButtonElement>('button')].find((b) => b.getAttribute('aria-label') === label || (b.textContent ?? '').trim() === label) ?? null
const click = async (el: Element | null) => { if (!el) throw new Error('no element to click'); await act(async () => { el.dispatchEvent(new MouseEvent('click', { bubbles: true })) }); await tick() }
const editor = () => document.querySelector<HTMLElement>('.me')
const area = () => document.querySelector<HTMLElement>('[data-testid="paint-area"]')!

/** Open the editor of a.png; the painting area is 200 x 100 on screen, twice the picture. */
async function open(): Promise<void> {
  await click(btn('Ignore areas of a.png'))
  await until(() => !!document.querySelector('[data-testid="paint-area"]'), 'the editor')
  place()
}
/** Where the painting area is on screen (a new element each time the photo is read). */
function place(): void {
  area().getBoundingClientRect = () => ({ left: 10, top: 20, width: 200, height: 100 }) as DOMRect
}
async function pointer(type: string, x: number, y: number, over: PointerEventInit = {}): Promise<void> {
  await act(async () => { area().dispatchEvent(new PointerEvent(type, { bubbles: true, cancelable: true, pointerId: 1, button: 0, clientX: 10 + x * 2, clientY: 20 + y * 2, ...over })) })
}
/** A stroke in picture pixels. */
async function paint(from: [number, number], to: [number, number] = from, over: PointerEventInit = {}): Promise<void> {
  await pointer('pointerdown', ...from, over)
  await pointer('pointermove', ...to, over)
  await pointer('pointerup', ...to, over)
}
async function key(el: Element | Document, k: string, over: KeyboardEventInit = {}): Promise<void> {
  await act(async () => { el.dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true, ...over })) })
  await tick()
}
async function save(s: Server): Promise<Call> {
  const before = s.writes().length
  await click(btn('Save'))
  await until(() => s.writes().length > before && !text().includes('Saving'), 'the save')
  return s.writes()[before]
}

describe('the picture cards', () => {
  it('say how much is ignored, warn when it is most of the photo, and say when paint is not used', async () => {
    const s = new Server()
    s.pictures = [pic('a.png', { ignored: 0.1234 }), pic('b.png', { ignored: 0.9, ignored_problem: 'The picture was changed.' })]
    await mount(s)
    expect(text()).toContain('12% ignored')
    expect([...document.querySelectorAll('.ds-pic__mark')].map((e) => [e.textContent, e.className.includes('rz-badge--warn')])).toEqual([['12% ignored', false], ['90% ignored', true]])
    expect(text()).toContain('The picture was changed.')
    expect(btn('Ignore areas of a.png')).not.toBeNull()
  })

  it('offer no painting on an edit dataset, and say why', async () => {
    const s = new Server()
    s.pairs = { control_dir: 'control', missing: 0, duplicates: 0 }
    await mount(s)
    expect(btn('Ignore areas of a.png')).toBeNull()
    expect(text()).toContain('edit training does not use painted areas')
  })
})

describe('the Ignore areas editor', () => {
  it('paints with the pointer and saves a PNG of the photo size with the stamp that was read', async () => {
    const s = new Server()
    await mount(s)
    await open()
    expect(editor()!.getAttribute('aria-modal')).toBe('true')
    expect(text()).toContain('Nothing ignored')
    expect(btn('Save')!.disabled).toBe(true)
    await paint([10, 25], [90, 25])
    expect(text()).toContain('Not saved yet')
    expect(text()).toMatch(/\d+% ignored/)
    const loads = s.calls.filter((c) => c.path.endsWith('/pictures')).length
    const put = await save(s)
    expect([put.method, put.path, put.query]).toEqual(['PUT', '/api/v1/datasets/d1/mask/a.png', 'stamp=none&photo=p1'])
    const got = await black(put)
    for (let x = 10; x <= 90; x++) expect(got.has(`${x},25`)).toBe(true)
    expect(got.has('50,45')).toBe(false)
    expect(got.has('50,5')).toBe(false)
    expect(text()).toContain('Saved.')
    expect(btn('Save')!.disabled).toBe(true)
    await until(() => s.calls.filter((c) => c.path.endsWith('/pictures')).length > loads, 'the cards read again')
    await click(btn('Close'))
    expect(editor()).toBeNull()
  })

  it('paints with a finger, ignores a second finger and the right button', async () => {
    const s = new Server()
    await mount(s)
    await open()
    await paint([20, 20], [20, 20], { button: 2 })
    expect(btn('Undo')!.disabled).toBe(true)
    await pointer('pointerdown', 20, 20, { pointerType: 'touch', pointerId: 7 })
    await pointer('pointerdown', 80, 20, { pointerType: 'touch', pointerId: 8 })
    await pointer('pointermove', 80, 40, { pointerType: 'touch', pointerId: 8 })
    await pointer('pointerup', 20, 20, { pointerType: 'touch', pointerId: 7 })
    const got = await black(await save(s))
    expect(got.has('20,20')).toBe(true)
    expect(got.has('80,20')).toBe(false)
  })

  it('takes strokes back, erases, clears, and removes the file when nothing is painted', async () => {
    const s = new Server()
    await mount(s)
    await open()
    await paint([20, 25])
    await paint([80, 25])
    await click(btn('Undo'))
    let got = await black(await save(s))
    expect([got.has('20,25'), got.has('80,25')]).toEqual([true, false])
    await click(btn('Eraser'))
    expect(btn('Eraser')!.getAttribute('aria-pressed')).toBe('true')
    await paint([20, 25])
    expect(text()).toContain('Nothing ignored')
    await click(btn('Undo'))
    expect(text()).not.toContain('Not saved yet') // back to what is saved
    await click(btn('Clear'))
    const del = await save(s)
    expect([del.method, del.query]).toEqual(['DELETE', 'stamp=new&photo=p1'])
    expect(text()).toContain('Saved. Nothing is ignored in this photo.')
    await click(btn('Undo'))
    got = await black(await save(s))
    expect(got.has('20,25')).toBe(true)
    expect(s.writes().at(-1)!.query).toBe('stamp=none&photo=p1')
  })

  it('works from the keyboard: paint, a line, sizes, tools, undo and Ctrl+S', async () => {
    const s = new Server()
    await mount(s)
    await open()
    expect(area().tabIndex).toBe(0)
    await key(area(), ' ') // a dot in the middle
    await key(area(), 'ArrowRight') // move without painting
    await key(area(), 'ArrowRight', { shiftKey: true }) // and paint on
    await key(area(), 'ArrowDown', { shiftKey: true })
    await key(area(), 'z', { ctrlKey: true })
    const size = () => document.querySelector<HTMLInputElement>('input[aria-label="Brush size"]')!.value
    await key(area(), ']')
    expect(size()).toBe('7')
    await key(area(), '[')
    await key(area(), '[')
    expect(size()).toBe('5')
    await key(area(), 'e')
    expect(btn('Eraser')!.getAttribute('aria-pressed')).toBe('true')
    await key(area(), 'b')
    expect(btn('Brush')!.getAttribute('aria-pressed')).toBe('true')
    await key(area(), 's', { ctrlKey: true })
    await until(() => s.writes().length === 1, 'the save')
    const got = await black(s.writes()[0])
    expect(got.has('50,25')).toBe(true)
    expect(got.has('56,25')).toBe(true) // radius 3: two steps right of the middle
    expect(got.has('56,28')).toBe(false) // the line down was taken back
  })

  it('asks before unsaved paint is lost, on Close and on Escape', async () => {
    const s = new Server()
    await mount(s)
    await open()
    await key(document, 'Escape')
    expect(editor()).toBeNull() // nothing painted: no question
    await open()
    await paint([20, 25])
    await click(btn('Close'))
    expect(text()).toContain('Save the painted areas?')
    await click(btn('Keep painting'))
    expect(editor()).not.toBeNull()
    await key(document, 'Escape')
    await key(document, 'Escape') // Escape in the question keeps painting
    expect(text()).not.toContain('Save the painted areas?')
    await click(btn('Close'))
    await click(btn('Discard'))
    expect(editor()).toBeNull()
    expect(s.writes()).toEqual([])
    expect(leaveWarning('d1')).toBeNull()
    await open()
    await paint([20, 25])
    await click(btn('Close'))
    await click(btn('Save and close'))
    await until(() => !editor(), 'closed')
    expect(s.writes().map((c) => c.method)).toEqual(['PUT'])
  })

  it('keeps paint that was not saved when the page goes, and asks before the tab does', async () => {
    const s = new Server()
    await mount(s)
    await open()
    await paint([20, 25])
    const e = new Event('beforeunload', { cancelable: true })
    window.dispatchEvent(e)
    expect(e.defaultPrevented).toBe(true)
    await unmount() // the browser's Back
    expect(leaveWarning('d1')).toContain('the painted areas of 1 picture are not saved')
    await mount(s)
    expect(text()).toContain('Painted areas not saved')
    await open()
    expect(text()).toContain('Your unsaved paint from before is back.')
    expect((await black(await save(s))).has('20,25')).toBe(true)
    expect(leaveWarning('d1')).toBeNull()
  })

  it('never puts paint on a photo that replaced the one it was painted on', async () => {
    const s = new Server()
    await mount(s)
    await open()
    expect(document.querySelector<HTMLImageElement>('.me__frame img')!.getAttribute('src')).toContain('/image/a.png?v=p1')
    await paint([20, 25])
    await unmount() // the browser's Back, and another photo of the same size is saved under the name
    s.mask = { ...s.mask, photo: 'p2' }
    await mount(s)
    await open()
    expect(text()).toContain('Your unsaved paint from before was dropped')
    expect(text()).toContain('Nothing ignored')
    expect(document.querySelector<HTMLImageElement>('.me__frame img')!.getAttribute('src')).toContain('?v=p2')
    // replaced while the editor is open: refused by the server, and not saved over a mask that changed either
    await paint([20, 25])
    s.refusals = [{ status: 409, body: { error: 'changed', message: 'Changed somewhere else.', stamp: 'theirs' } }]
    expect((await save(s)).query).toBe('stamp=none&photo=p2')
    s.mask = { ...s.mask, photo: 'p3', stamp: 'theirs' }
    await click(btn('Save mine over it'))
    expect(text()).toContain('The picture changed: open it again.')
    expect(s.writes().length).toBe(1)
    await click(btn('Open again, drop my paint'))
    await until(() => text().includes('Nothing ignored'), 'the photo that is there now')
    place()
    await paint([20, 25])
    expect((await save(s)).query).toBe('stamp=theirs&photo=p3')
  })

  it('offers to save over a mask that changed elsewhere, reading it again first', async () => {
    const s = new Server()
    s.refusals = [{ status: 409, body: { error: 'changed', message: 'Changed somewhere else.', stamp: 'theirs' } }]
    await mount(s)
    await open()
    await paint([20, 25])
    await save(s)
    expect(text()).toContain('Changed somewhere else.')
    expect(text()).toContain('Not saved yet')
    s.mask = { ...s.mask, stamp: 'theirs' }
    await click(btn('Save mine over it'))
    await until(() => s.writes().length === 2, 'the second save')
    expect(s.writes()[1].query).toBe('stamp=theirs&photo=p1')
    expect((await black(s.writes()[1])).has('20,25')).toBe(true)
  })

  it('opens the saved areas, warns above 75%, and replaces or removes a mask that is not used', async () => {
    const s = new Server()
    s.mask = { width: 100, height: 50, photo: 'p1', stamp: 'old', png: 'AAAA', ignored: 0.8 }
    vi.mocked(readMaskBits).mockImplementation(async (_png, w, h) => Uint8Array.from({ length: w * h }, (_, i) => (i % w < 80 ? 1 : 0)))
    await mount(s)
    await open()
    expect(vi.mocked(readMaskBits)).toHaveBeenCalledWith('AAAA', 100, 50)
    expect(text()).toContain('80% ignored')
    expect(text()).toContain('More than 75% is ignored.')
    expect(btn('Save')!.disabled).toBe(true)
    await click(btn('Close'))
    s.mask = { width: 100, height: 50, photo: 'p2', stamp: 'old', png: null, ignored: null, problem: 'The picture was changed after its areas were painted.' }
    await open()
    expect(text()).toContain('The picture was changed after its areas were painted.')
    const del = await save(s)
    expect([del.method, del.query]).toEqual(['DELETE', 'stamp=old&photo=p2'])
    expect(text()).not.toContain('The picture was changed after')
  })

  it('shows why the areas cannot be read and tries again', async () => {
    const s = new Server()
    await mount(s)
    const plain = s.handle.bind(s)
    let broken = true
    s.handle = (url, method, body) => (broken && url.includes('/mask/') ? { status: 409, body: { error: 'unreadable', message: 'a.png cannot be read as a picture.' } } : plain(url, method, body))
    await click(btn('Ignore areas of a.png'))
    await until(() => text().includes('cannot be read as a picture'), 'the error')
    broken = false
    await click(btn('Try again'))
    await until(() => !!document.querySelector('[data-testid="paint-area"]'), 'the editor')
  })
})

describe('Undo while a save is on its way', () => {
  it('does nothing then, and the step is still there afterwards', async () => {
    const s = new Server()
    await mount(s)
    const real = globalThis.fetch
    let go: () => void = () => undefined
    vi.stubGlobal('fetch', async (u: string, init?: RequestInit) => {
      if (init?.method === 'PUT') await new Promise<void>((r) => { go = r })
      return real(u, init)
    })
    await open()
    await paint([10, 10], [90, 10])
    const one = /\d+% ignored/.exec(editor()!.textContent ?? '')?.[0]
    await paint([10, 40], [90, 40])
    await click(btn('Save'))
    await until(() => text().includes('Saving'), 'the save')
    await key(editor()!, 'z', { ctrlKey: true })
    await until(() => { go(); return !text().includes('Saving') }, 'the answer')
    await click(btn('Undo'))
    expect(one).toBeTruthy()
    expect(editor()!.textContent).toContain(one)
    expect(btn('Undo')!.disabled).toBe(false)
  })
})
