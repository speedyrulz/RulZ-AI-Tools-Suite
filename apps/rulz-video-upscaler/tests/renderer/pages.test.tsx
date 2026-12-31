// The pages as React draws them, without layout: what they say and which keys they know.
import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { NO_TAOMATE, type AppState, type Project } from '@shared/types'
import type { Store as StoreType } from '@renderer/store'
import { app, box, fakeApi, info, job, project, result, source, type FakeApi } from './make'
import { miniDom, type MiniNode } from './miniDom'

let root: MiniNode
let fake: FakeApi
let store: StoreType
let done: () => void = () => undefined

async function open(first: AppState): Promise<void> {
  root = miniDom({ devicePixelRatio: 1 })
  vi.stubGlobal('requestAnimationFrame', () => 1)
  vi.stubGlobal('cancelAnimationFrame', () => undefined)
  const { createRoot } = await import('react-dom/client')
  const { Store } = await import('@renderer/store')
  const { App } = await import('@renderer/App')
  fake = fakeApi(first)
  store = new Store(fake.api, first)
  const react = createRoot(root as unknown as Element)
  await act(async () => react.render(<App store={store} />))
  done = () => act(() => react.unmount())
}
const text = (selector: string): string => root.querySelector(selector)?.textContent ?? ''
const key = (name: string, more: object = {}, at: MiniNode = root): Promise<void> => act(async () => void at.key(name, more))

beforeEach(() => vi.resetModules())
afterEach(() => {
  done()
  vi.unstubAllGlobals()
})

describe('the foot of the Upscale page', () => {
  it('names the file when another one did not finish', async () => {
    await open(app({ job: job({ state: 'error', error: 'The disk is full.', sourceName: 'film.mkv', sourceStamp: 'film-1' }) }))
    expect(text('.vu-ended')).toContain('This was film.mkv. The disk is full.')
  })
  it('does not name the file that is open', async () => {
    await open(app({ job: job({ state: 'error', error: 'The disk is full.' }) }))
    expect(text('.vu-ended')).not.toContain('This was')
  })
  it('says nothing about another file that was stopped', async () => {
    await open(app({ job: job({ state: 'stopped', sourceStamp: 'film-1' }) }))
    expect(root.querySelector('.vu-ended')).toBeNull()
    await act(async () => store.take(app({ seq: 2, job: job({ state: 'stopped' }) })))
    expect(root.querySelector('.vu-ended')).not.toBeNull()
  })
})

describe('staying true to the clip', () => {
  const sw = (): MiniNode => root.querySelector('.vu-panel .vu-switch .rz-switch')!
  it('is on, says what it does and can be switched off', async () => {
    await open(app({ source: source() }))
    expect([sw().getAttribute('aria-checked'), text('.vu-panel .vu-switch')]).toEqual(['true', expect.stringContaining('yours is kept')])
    await act(async () => store.choose({ faithful: false }))
    expect([sw().getAttribute('aria-checked'), text('.vu-panel .vu-switch')]).toEqual(['false', expect.stringContaining('Faces and fast movement can change')])
  })
  it('is not offered for HDR, where it does nothing', async () => {
    await open(app({ source: source({ project: project({ mode: 'hdr' }) }) }))
    expect(root.querySelector('.vu-panel .vu-switch')).toBeNull()
  })
  it('is explained at a box that may change more', async () => {
    const free = (faithful: boolean): Project => project({ faithful, boxes: [box({ trust: 0.6 })] })
    await open(app({ source: source({ project: free(true) }) }))
    await act(async () => store.chooseBox('b1'))
    expect(text('.vu-panel')).toContain('Stay true to the clip is on')
    await act(async () => store.choose({ faithful: false }))
    expect(text('.vu-panel')).not.toContain('Stay true to the clip is on')
  })
})

describe('TaoMate', () => {
  const photo = { id: 'p1', name: 'Ana.png', url: 'photo://p1' }
  const add = (): Promise<void> => act(async () => { root.querySelector('.vu-photo--empty')!.click(); for (let i = 0; i < 12; i++) await Promise.resolve() })
  it('takes photos and says for which shot they are', async () => {
    await open(app({ source: source({ project: project({ mode: 'taomate' }) }) }))
    fake.answers['pickPhoto'] = () => Promise.resolve({ ok: true, value: photo })
    expect(text('.vu-panel')).toContain('MiniMax H3')
    expect(text('.vu-sum')).toBe('3 shots, no photos, 1920 x 1080')
    await add()
    await act(async () => store.patchTaomatePhoto('t1', { text: 'Ana', shot: 60 }))
    expect(store.getState().project!.taomate.photos).toEqual([{ id: 't1', photo, text: 'Ana', shot: 60 }])
    expect([text('.vu-sum'), text('.vu-taophoto select')]).toEqual(['3 shots, 1 photo, 1920 x 1080', 'In every shotOnly in shot 1Only in shot 2Only in shot 3'])
    await act(async () => store.toggleShot(60))
    expect(text('.vu-sum')).toBe('2 shots, no photos, 1920 x 1080')
    await act(async () => store.toggleShot(60))
    for (let i = 0; i < 5; i++) await add()
    expect(store.getState().project!.taomate.photos).toHaveLength(6)
    expect(root.querySelector('.vu-photo--empty')).toBeNull()
    await act(async () => store.removeTaomatePhoto('t2'))
    await add()
    expect(store.getState().project!.taomate.photos.map((p) => p.id)).toEqual(['t1', 't3', 't4', 't5', 't6', 't7'])
    await act(async () => store.undo())
    expect(store.getState().project!.taomate.photos).toHaveLength(5)
  })
  it('changes a photo in its place', async () => {
    const first = { id: 't1', photo, text: 'Ana', shot: 60 }
    await open(app({ source: source({ project: project({ mode: 'taomate', taomate: { ...NO_TAOMATE, photos: [first] } }) }) }))
    const other = { ...photo, id: 'p2' }
    fake.answers['dropPhoto'] = () => Promise.resolve({ ok: true, value: other })
    await act(async () => store.replaceTaomatePhoto('t1', {} as File))
    expect(store.getState().project!.taomate.photos).toEqual([{ ...first, photo: other }])
  })
  it('is not offered for a picture or an HDR video', async () => {
    await open(app({ source: source({ info: info({ hdr: true }) }) }))
    expect(root.querySelector('[data-value="taomate"]')!.getAttribute('aria-disabled')).toBe('true')
    expect(text('.vu-panel')).toContain('TaoMate does not take HDR videos')
  })
  it('names MiniMax H3 beside its results, and where to report forbidden use', async () => {
    await open(app({ results: [result({ mode: 'taomate' }), result({ id: 'r2' })] }))
    await act(async () => store.go('results'))
    expect(text('.vu-card')).toContain('made by AI with MiniMax H3')
    await act(async () => store.compare('r1'))
    expect(text('.vu-cmp__notes')).toContain('Made by AI with MiniMax H3.')
    await act(async () => root.querySelectorAll('button').find((b) => b.textContent.includes('Report forbidden use'))!.click())
    expect(fake.calls.at(-1)).toEqual(['openLink', 'h3-report'])
    await act(async () => store.compare('r2'))
    expect(text('.vu-cmp__notes')).not.toContain('MiniMax')
  })
})

describe('two results of one clip', () => {
  it('can be told apart when one is as the model drew it', async () => {
    await open(app({ results: [result({ id: 'r2', faithful: false }), result()] }))
    await act(async () => store.go('results'))
    const facts = root.querySelectorAll('.vu-card').map((card) => card.querySelector('.vu-card__facts')!.textContent)
    expect(facts).toEqual(['Upscale, 1920 x 1088, as the model drew it', 'Upscale, 1920 x 1088'])
  })
})

describe('the shots', () => {
  it('say when the cuts could not be looked for', async () => {
    await open(app({ source: source({ project: project({ cuts: null }) }) }))
    expect(text('.vu-shots')).toContain('Press Look for cuts again.')
    await act(async () => store.take(app({ seq: 2, source: source({ revision: 2, project: project({ cuts: [0] }) }) })))
    expect(text('.vu-shots')).toContain('No cuts were found.')
  })
})

describe('Enter while a box is being added', () => {
  const boxes = (): number => store.getState().project!.boxes.length
  it('makes it, also after a click on a button, but not on a button that was reached with Tab', async () => {
    await open(app())
    await key('b')
    await key('Enter')
    expect(boxes()).toBe(1)
    await key('b')
    await act(async () => void root.fire('pointerdown'))
    await key('Enter', {}, root.named('Undo')!)
    expect(boxes()).toBe(2)
    await key('b')
    await key('Tab')
    await key('Enter', {}, root.named('Undo')!)
    expect(boxes()).toBe(2)
    await key('Enter')
    expect(boxes()).toBe(3)
    await key('Enter')
    expect(boxes()).toBe(3)
  })
})

describe('the comparison', () => {
  const after = (): MiniNode => root.querySelector('[aria-label="After"]')!
  const compare = (more: Parameters<typeof result>[0] = {}): Promise<void> => open(app({ results: [result(more)] })).then(() => act(async () => store.compare('r1')))
  it('moves the zoomed picture with Ctrl and the arrows', async () => {
    await compare()
    for (let i = 0; i < 4; i++) await key('+')
    const old = { ...after().style }
    await key('ArrowRight', { ctrlKey: true })
    await key('ArrowUp', { ctrlKey: true })
    expect(parseFloat(String(after().style.left))).toBeCloseTo(parseFloat(String(old.left)) - 80)
    expect(parseFloat(String(after().style.top))).toBeGreaterThan(parseFloat(String(old.top)))
  })
  it('shows no half of a picture, and no word about HDR, when the result cannot be shown', async () => {
    await compare({ hdr: true })
    expect(text('.vu-cmp__notes')).toContain('This file is HDR')
    await act(async () => void after().fire('error'))
    expect(root.querySelector('[aria-label="Before"]')).toBeNull()
    expect(text('.vu-cmp')).toContain('cannot be shown here')
    expect(text('.vu-cmp__notes')).not.toContain('HDR')
  })
  it('shows all of the result when only the original cannot be shown', async () => {
    await compare()
    await act(async () => void root.querySelector('[aria-label="Before"]')!.fire('error'))
    expect(after().parentNode!.style.clipPath ?? '').toBe('')
    expect(root.querySelector('[data-wipe]')).toBeNull()
  })
  it('steps by the frames of the result, whatever is open', async () => {
    const { PairPlayer } = await import('@renderer/lib/sync')
    const made: unknown[] = []
    vi.spyOn(PairPlayer.prototype, 'pause').mockImplementation(function (this: { frameTime: number }) { made.push(this.frameTime) } as never)
    await open(app({ source: source({ info: info({ fps: 60 }) }), results: [result({ fps: 25 })] }))
    await act(async () => store.compare('r1'))
    await act(async () => store.backToResults())
    expect(made).toContain(1 / 25)
  })
})
