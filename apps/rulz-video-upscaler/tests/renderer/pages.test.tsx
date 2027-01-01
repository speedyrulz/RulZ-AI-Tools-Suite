// The pages as React draws them, without layout: what they say and which keys they know.
import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { NO_TAOMATE, type AppState, type Project } from '@shared/types'
import type { Store as StoreType } from '@renderer/store'
import { app, box, fakeApi, info, job, project, result, source, type FakeApi } from './make'
import { focused, miniDom, type MiniNode } from './miniDom'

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

describe('saving the project as a file', () => {
  const button = (): MiniNode => root.querySelector('.vu-head button[aria-label="Save a copy as a file"]')!
  it('works with the button and with Ctrl+S, also while someone types', async () => {
    await open(app({ source: source({ project: project({ boxes: [box()] }) }) }))
    await act(async () => { button().click(); for (let i = 0; i < 12; i++) await Promise.resolve() })
    await act(async () => store.chooseBox('b1'))
    await key('s', { ctrlKey: true }, root.querySelector('.vu-panel input[type="text"]') ?? root.querySelector('.vu-panel textarea')!)
    await act(async () => { for (let i = 0; i < 12; i++) await Promise.resolve() })
    expect(fake.names().filter((n) => n === 'saveProjectFile')).toHaveLength(2)
    expect(button().getAttribute('title')).toBe('Save a copy as a file (Ctrl+S)')
  })
  it('waits for the cuts', async () => {
    await open(app({ source: source({ looking: true }) }))
    expect([button().getAttribute('title'), button().getAttribute('disabled')]).toEqual(['Wait until the cuts are found', ''])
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

describe('Real skin', () => {
  const made = { before: 'b.png', after: 'a.png', width: 900, height: 600, faces: [[0.3, 0.4], [0.7, 0.4]], face: 0 }
  const button = (name: string): MiniNode => root.querySelectorAll('button').find((b) => b.textContent.includes(name))!
  const later = (): Promise<void> => act(async () => { await new Promise((r) => setTimeout(r, 300)) })
  it('opens with its switch, and undo takes a slider back', async () => {
    await open(app({ source: source() }))
    expect(text('.vu-panel')).not.toContain('Whose skin')
    await act(async () => store.patchSkin({ on: true }, null))
    expect(text('.vu-panel')).toContain('Whose skin')
    expect(text('.vu-sum')).toContain('Real skin')
    await act(async () => store.patchSkin({ freckles: 1.5 }))
    await act(async () => store.undo())
    expect(store.getState().project!.skin).toMatchObject({ on: true, freckles: 0 })
  })
  it('starts without the license of the models', async () => {
    await open(app({ source: source({ project: project({ mode: 'skin' }) }), settings: { ...app().settings, licences: { ltx: null, wangp: '2.0' } } }))
    await act(async () => store.start())
    expect([store.getState().dialog, fake.names().includes('start')]).toEqual([null, true])
  })
  it('is shown on a face, and only the newest wish is asked for', async () => {
    await open(app({ source: source({ project: project({ mode: 'skin' }) }) }))
    let answer: () => void = () => undefined
    fake.answers['skinShot'] = () => new Promise((r) => { answer = () => r({ ok: true, value: made }) })
    await act(async () => button('Look at it on a face').click())
    await later()
    const asked = (): Record<string, unknown>[] => fake.calls.filter((c) => c[0] === 'skinShot').map((c) => c[1] as Record<string, unknown>)
    expect(asked()).toMatchObject([{ frame: 0, shot: [0, 60], width: 1280, face: null }])
    for (const freckles of [0.5, 1, 1.5]) {
      await act(async () => store.patchSkin({ freckles }))
      await later()
    }
    expect(asked()).toHaveLength(1)
    await act(async () => answer())
    expect(asked()).toHaveLength(2)
    expect(asked()[1]).toMatchObject({ skin: { freckles: 1.5 } })
    await act(async () => answer())
    expect(root.querySelector('.vu-look img')!.getAttribute('src')).toBe('b.png')
    await act(async () => button('Face 1 of 2').click())
    await later()
    expect(asked()[2]).toMatchObject({ face: [0.7, 0.4] })
    await act(async () => store.choose({ mode: 'upscale' }))
    expect(root.querySelector('.vu-look')).toBeNull()
  })
  it('says why there is nothing to see', async () => {
    await open(app({ source: source({ project: project({ mode: 'skin' }) }) }))
    fake.answers['skinShot'] = () => Promise.resolve({ ok: false, message: 'No face is big enough.' })
    await act(async () => store.lookAtSkin(true))
    await later()
    expect(text('.vu-look')).toContain('No face is big enough.')
  })
  it('says that it is working when the frame changes', async () => {
    await open(app({ source: source({ project: project({ mode: 'skin' }) }) }))
    fake.answers['skinShot'] = () => Promise.resolve({ ok: false, message: 'No face is big enough.' })
    await act(async () => store.lookAtSkin(true))
    await later()
    fake.answers['skinShot'] = () => new Promise(() => undefined)
    await act(async () => store.player.seek(9))
    expect(text('.vu-look')).toContain('Working on the face')
    await later()
    const asked = (): number => fake.names().filter((n) => n === 'skinShot').length
    expect(asked()).toBe(2)
  })
  it('asks again when the same file was opened again', async () => {
    await open(app({ source: source({ project: project({ mode: 'skin' }) }) }))
    fake.answers['skinShot'] = () => Promise.resolve({ ok: false, message: 'Another file was opened.' })
    await act(async () => store.lookAtSkin(true))
    await later()
    fake.answers['skinShot'] = () => Promise.resolve({ ok: true, value: made })
    await act(async () => store.take(app({ seq: 2, source: source({ revision: 2, project: project({ mode: 'skin' }) }) })))
    if (!store.getState().skinLook) await act(async () => store.lookAtSkin(true))
    await later()
    expect(root.querySelector('.vu-look img')!.getAttribute('src')).toBe('b.png')
  })
  it('gives way to the boxes, to undo and to Esc', async () => {
    await open(app({ source: source({ project: project({ boxes: [box()] }) }) }))
    fake.answers['skinShot'] = () => Promise.resolve({ ok: true, value: made })
    const look = (): boolean => root.querySelector('.vu-look') !== null
    await act(async () => store.patchSkin({ on: true }, null))
    await act(async () => store.lookAtSkin(true))
    expect([look(), root.querySelector('.vu-box')]).toEqual([true, null])
    await act(async () => store.showBox('b1'))
    expect([look(), root.querySelector('.vu-box') !== null]).toEqual([false, true])
    await act(async () => store.lookAtSkin(true))
    await act(async () => store.pressAdd(true))
    expect(look()).toBe(false)
    await act(async () => store.undo())
    await act(async () => store.lookAtSkin(true))
    await key('Escape')
    expect(look()).toBe(false)
    await act(async () => store.lookAtSkin(true))
    await act(async () => store.undo())
    expect([store.getState().project!.skin.on, look()]).toEqual([false, false])
  })
  it('still says that it is working when an old answer comes just after a change', async () => {
    await open(app({ source: source({ project: project({ mode: 'skin' }) }) }))
    let answer: () => void = () => undefined
    fake.answers['skinShot'] = () => new Promise((r) => { answer = () => r({ ok: false, message: 'No face is big enough.' }) })
    await act(async () => store.lookAtSkin(true))
    await later()
    await act(async () => store.player.seek(9))
    await act(async () => answer())
    expect(text('.vu-look')).toContain('Working on the face')
    await later()
    await act(async () => answer())
    expect(text('.vu-look')).toContain('No face is big enough.')
  })
  it('says when the shot gets no skin', async () => {
    await open(app({ source: source({ project: project({ mode: 'skin', cuts: [0, 60], skipped: [0] }) }) }))
    await act(async () => store.lookAtSkin(true))
    expect(text('.vu-look')).toContain('gets no skin')
    await act(async () => store.toggleShot(0))
    expect(text('.vu-look')).not.toContain('gets no skin')
  })
  it('names the scans beside its results', async () => {
    await open(app({ results: [result({ skin: true }), result({ id: 'r2' })] }))
    await act(async () => store.go('results'))
    expect(text('.vu-card')).toContain('Real skin')
    await act(async () => store.compare('r1'))
    expect(text('.vu-cmp__notes')).toContain('HSRD-100 (CC BY 4.0)')
    await act(async () => store.compare('r2'))
    expect(text('.vu-cmp__notes')).not.toContain('HSRD-100')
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

describe('Follow the face', () => {
  const button = (name: string): MiniNode | undefined => root.querySelectorAll('.vu-followface button').find((b) => b.textContent === name)
  const two = project({ boxes: [box(), box({ id: 'b2', name: 'Sign' })] })
  const shown = async (more: object): Promise<void> => {
    await open(app({ source: source({ project: two, ...more }) }))
    await act(async () => store.listen())
    await act(async () => store.chooseBox('b1'))
  }
  it('can be cancelled, and the keyboard stays there', async () => {
    await shown({})
    button('Follow the face')!.focus()
    await act(async () => button('Follow the face')!.click())
    expect(fake.names()).toContain('followFace')
    await act(async () => fake.push(app({ seq: 2, source: source({ project: two, following: { box: 'b1', share: 0.42 } }) })))
    expect(text('.vu-followface')).toContain('42 %')
    expect(focused()!.textContent).toBe('Cancel')
    expect(focused()!.key('Enter', { repeat: true }).defaultPrevented).toBe(true)
    await act(async () => focused()!.click())
    expect(fake.names()).toContain('stopFollowing')
  })
  it('waits for the cuts and for another box, and says so', async () => {
    await shown({ looking: true })
    expect([button('Follow the face')!.hasAttribute('disabled'), button('Follow the face')!.getAttribute('title')]).toEqual([true, 'Wait until the cuts are found'])
    done()
    await shown({ following: { box: 'b2', share: 0.1 } })
    expect([button('Cancel'), button('Follow the face')!.hasAttribute('disabled'), button('Follow the face')!.getAttribute('title')]).toEqual([undefined, true, 'Another box is being followed'])
  })
})

describe('a command from outside', () => {
  const send = (args: Record<string, string | number>, cmd: 'add-box' | 'box' = 'add-box'): Promise<unknown> => act(() => fake.send({ cmd, args }))

  it('chooses its box, but never takes the keyboard out of a field or another box', async () => {
    await open(app({ source: source({ project: project({ boxes: [box()] }) }) }))
    await act(async () => store.chooseBox('b1'))
    const name = root.querySelector('.vu-boxedit input')!
    await act(async () => name.focus())
    await send({ x: 25, y: 25 })
    expect([focused(), store.getState().boxId]).toEqual([name, 'b1'])
    const onStage = root.querySelector('[data-box="b1"]')!
    await act(async () => onStage.focus())
    await send({ box: 'b2', width: 30 }, 'box')
    expect([focused(), store.getState().boxId]).toEqual([onStage, 'b1'])
    await act(async () => onStage.blur())
    await send({ box: 'b2', width: 35 }, 'box')
    expect([focused(), store.getState().boxId]).toEqual([null, 'b2'])
  })

  it('waits until the mouse lets a box go', async () => {
    await open(app({ source: source({ project: project({ boxes: [box()] }) }) }))
    const pic = root.querySelector('.vu-pic')!
    Object.assign(pic, { setPointerCapture: () => undefined })
    const at = (clientX: number): object => ({ button: 0, pointerId: 1, clientX, clientY: 300 })
    await act(async () => void root.querySelector('[data-box="b1"]')!.fire('pointerdown', at(400)))
    let answered = false
    const asked = fake.send({ cmd: 'add-box', args: { x: 50, y: 50 } }).then(() => (answered = true))
    await act(async () => { for (let i = 0; i < 12; i++) await Promise.resolve() })
    expect([answered, store.getState().project!.boxes.length]).toEqual([false, 1])
    await act(async () => { pic.fire('pointerup', at(400)); await asked })
    expect(store.getState().project!.boxes).toHaveLength(2)
  })
})
