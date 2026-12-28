// @vitest-environment happy-dom
// The picture grids (a run's Pictures, Compare, a test's results) ask for a picture's small copy, not for the file; the
// viewer, a tile drawn larger than the copy, a kept picture and a run on an instance get the file itself.
import { act, createElement, type ReactElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { PictureGrid } from './ComparePictures'
import { PicturesView } from './PicturesView'
import { TestPage } from './TestPage'
import { needsWhole, TileImg, tileUrl } from './TileImg'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const file = (name: string) => `/api/v1/runs/history:a/files/${name}`
const COPY = '?w=640'

let root: Root | null = null
let host: HTMLElement | null = null
let width = 280
// (the page's one observer is made once: it stands in for the browser's in every test here)
const watched = new Set<Element>()
let resized: () => void = () => undefined
;(globalThis as unknown as { ResizeObserver: unknown }).ResizeObserver = class {
  constructor(cb: (e: { target: Element }[]) => void) { resized = () => cb([...watched].map((target) => ({ target }))) }
  observe(el: Element) { watched.add(el) }
  unobserve(el: Element) { watched.delete(el) }
}

const flush = () => act(async () => { for (let i = 0; i < 30; i++) await Promise.resolve() })
async function show(el: ReactElement) {
  if (!root) {
    host = document.body.appendChild(document.createElement('div'))
    root = createRoot(host)
  }
  await act(async () => { root!.render(el) })
  await flush()
}
const drawn = (sel = 'img') => [...document.querySelectorAll<HTMLImageElement>(sel)].map((i) => i.getAttribute('src'))
const click = async (sel: string) => { await act(async () => { document.querySelector<HTMLElement>(sel)!.click() }); await flush() }

beforeEach(() => {
  width = 280
  vi.spyOn(HTMLImageElement.prototype, 'clientWidth', 'get').mockImplementation(() => width)
  vi.spyOn(HTMLImageElement.prototype, 'clientHeight', 'get').mockImplementation(() => width)
})
afterEach(async () => {
  if (root) await act(async () => { root!.unmount() })
  root = null
  host?.remove()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

const pictures = (over: Record<string, unknown> = {}) => ({
  error: null, loaded: true, data: {
    rev: '1', source: 'folder',
    probes: [{ step: 100, summary: '', images: [{ url: file('probes/face_1.png'), kind: 'face', seed: 1 }] }],
    samples: [{ step: 100, summary: '', images: [{ url: file('samples/a.webp'), poster: file('samples/a.png'), media: 'clip', prompt: 'a' }] }],
    newest: [{ name: 'b.png', url: file('samples/b.png'), media: 'image', modified: 1, score: null }], ...over
  }
}) as never
const view = (p: never = pictures()) => createElement(PicturesView, { pictures: p, state: 'finished', sampleEvery: 100, id: 'history:a' })

it("a run's Pictures draws the small copies, the viewer the file", async () => {
  await show(view())
  expect(drawn('.pv-grid img')).toEqual([file('probes/face_1.png'), file('samples/a.png'), file('samples/b.png')].map((u) => u + COPY))
  await click('button[aria-label="b.png"]')
  expect(drawn('.rp-view__stage img')).toEqual([file('samples/b.png')])
})

it('the pictures of Compare are the small copies, the viewer has the file', async () => {
  const run = (id: string) => ({
    id, name: id, slot: 0, answer: null, steps: {} as never, loaded: true,
    pictures: { rev: '1', source: 'folder', samples: [], newest: [], probes: [{ step: 100, summary: '', images: [{ url: `/api/v1/runs/${id}/files/probes/f.png`, kind: 'face', seed: 1 }] }] }
  })
  await show(createElement(PictureGrid, { runs: [run('history:a'), run('history:b')] as never, step: 100, phone: false, onPick: () => undefined }))
  expect(drawn('.cp-img img')).toEqual([`/api/v1/runs/history:a/files/probes/f.png${COPY}`, `/api/v1/runs/history:b/files/probes/f.png${COPY}`])
  await click('.cp-img')
  expect(drawn('.rp-view__stage img')).toEqual(['/api/v1/runs/history:a/files/probes/f.png'])
})

it("a test's grid is the small copies, the viewer has the file", async () => {
  const cell = { face: 70, body: 60, gold: null, combined: 66, img: '/api/v1/tests/pc/t1/img/images/p0.png' }
  const answer = {
    id: 't1', where: 'pc', instance: null, url: '/api/v1/tests/pc/t1', name: 'T', created: null, state: 'done', state_text: 'Done', active: false, done: 1, total: 1,
    eta_text: '', current: null, error: null, reason: null, can_stop: false,
    spec: { contestants: [{ id: 'c1', label: 'A', kind: 'file', run_id: 'a' }], prompts: [{ index: 0, text: 'x', kind: 'face' }], seeds: [1], strengths: [1], devices: [], pictures: 1 },
    results: null,
    grid: { columns: [{ contestant: 'c1', label: 'A', kind: 'file', strength: 1, face: 70, body: 60, gold: null, combined: 66, n: 1, winner: false, best: false }], rows: [{ prompt_index: 0, prompt: 'x', kind: 'face', seed: 1, cells: [cell] }] },
    exports: { grid: [], scores: false, report: false }
  }
  vi.stubGlobal('fetch', async (url: string) => {
    const ok = String(url).endsWith('/tests/pc/t1')
    return { ok, status: ok ? 200 : 404, text: async () => JSON.stringify(ok ? answer : { error: 'not_found', message: 'no' }), headers: new Headers() } as Response
  })
  await show(createElement(TestPage, { where: 'pc', id: 't1' }))
  expect(drawn('.tr-cell img')).toEqual([cell.img + COPY])
  await click('.tr-cell .cp-img')
  expect(drawn('.rp-view__stage img')).toEqual([cell.img])
})

it('a tile larger than the copy takes the file, at once or when it grows, and keeps it', async () => {
  const url = file('samples/b.png')
  width = 900
  await show(createElement(TileImg, { url, key: 'large' }))
  expect(drawn()).toEqual([url])
  width = 300
  await show(createElement(TileImg, { url, key: 'small' }))
  expect(drawn()).toEqual([url + COPY])
  width = 900
  await act(async () => { resized() })
  expect(drawn()).toEqual([url])
  width = 300
  await act(async () => { resized() })
  expect(drawn()).toEqual([url]) // (the file is here by then)
  expect(watched.size).toBe(0)
})

it('counts the screen: a phone with 3 device pixels per CSS pixel still gets the copy, a large tile there does not', () => {
  expect(needsWhole(180, 180, 3)).toBe(false)
  expect(needsWhole(360, 360, 3)).toBe(true)
  expect(needsWhole(280, 280, 1)).toBe(false)
})

it('a kept picture and one of a run on an instance have no copy', () => {
  for (const url of ['/api/v1/runs/history:a/kept/face_1.jpg', '/api/v1/runs/fleet:7-a/files/samples/a.png', '/api/v1/runs/fleet%3A7-a/files/samples/a.png', '/api/v1/compare/blind/img/tok', '']) {
    expect(tileUrl(url)).toBe(url)
  }
  expect(tileUrl(file('samples/a%3Fb.png'))).toBe(file('samples/a%3Fb.png') + COPY)
})
