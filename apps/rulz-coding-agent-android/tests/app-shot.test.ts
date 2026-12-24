import { beforeEach, describe, expect, it, vi } from 'vitest'
import {
  BAD_PICTURE_MESSAGE,
  clampZoom,
  createAppShotStore,
  createGesture,
  DOUBLE_TAP_ZOOM,
  FIT,
  fitSize,
  hasPageToSee,
  LOST_PICTURE_MESSAGE,
  MAX_SHOT_CHARS,
  MAX_ZOOM,
  moveZoom,
  readShot,
  takenLabel,
  toggleZoom,
  zoomAbout,
  type AppShotDeps,
  type Box,
  type Point,
  type Zoom
} from '../src/lib/appShotLogic'
import type { AppShot, AppShotView } from '../src/shared/types'

const tick = (): Promise<void> => new Promise((r) => setTimeout(r, 0))
const shot = (view: AppShotView, extra: Partial<AppShot> = {}): AppShot => ({ jpegBase64: '/9j/4AAQSkZJRg==', width: 390, height: 844, view, takenAt: 1_700_000_000_000, ...extra })

describe('is there a page to see', () => {
  it('a running app needs a web address', () => {
    expect(hasPageToSee({ running: true, url: 'http://localhost:5173/' })).toBe(true)
    expect(hasPageToSee({ running: true })).toBe(false)
  })
  it('a stopped app does not count, whatever address it had', () => {
    expect(hasPageToSee({ running: false, url: 'http://localhost:5173/' })).toBe(false)
    expect(hasPageToSee({ running: false })).toBe(false)
    expect(hasPageToSee(null)).toBe(false)
  })
  it('an opened plain web page counts, anything else opened does not', () => {
    for (const opened of ['index.html', 'public/INDEX.HTM', 'src\\index.html ']) expect(hasPageToSee({ running: false, opened })).toBe(true)
    for (const opened of ['tool.exe', 'start.bat', '\\\\server\\share', 'index.html.bak', '']) expect(hasPageToSee({ running: false, opened })).toBe(false)
  })
})

describe('the answer of the computer', () => {
  it('becomes a data: URL', () => {
    expect(readShot(shot('phone'), 'phone')).toEqual({ url: 'data:image/jpeg;base64,/9j/4AAQSkZJRg==', width: 390, height: 844, takenAt: 1_700_000_000_000 })
  })
  it('takes a picture of the size the computer sends at most', () => {
    const data = '/9j/' + 'A'.repeat(Math.ceil((2 * 1024 * 1024) / 3) * 4)
    expect(readShot(shot('computer', { jpegBase64: data }), 'computer')?.url.length).toBe(data.length + 'data:image/jpeg;base64,'.length)
  })
  it('refuses anything else', () => {
    const bad: unknown[] = [
      null,
      undefined,
      'x',
      {},
      shot('computer'),
      shot('phone', { jpegBase64: '' }),
      shot('phone', { jpegBase64: 'iVBORw0KGgo=' }),
      shot('phone', { jpegBase64: '/9j/" onerror="x' }),
      shot('phone', { jpegBase64: 42 as never }),
      shot('phone', { jpegBase64: '/9j/' + 'A'.repeat(MAX_SHOT_CHARS) }),
      shot('phone', { width: 0 }),
      shot('phone', { width: 390.5 }),
      shot('phone', { height: Infinity }),
      shot('phone', { height: '844' as never }),
      shot('phone', { width: 1e9 }),
      shot('phone', { takenAt: NaN }),
      shot('phone', { takenAt: 1e20 })
    ]
    for (const b of bad) expect(readShot(b, 'phone')).toBeNull()
  })
  it('says when it was taken', () => {
    expect(takenLabel(new Date(2026, 11, 24, 14, 32).getTime())).toMatch(/^Taken .*[0-9]{1,2}.32/)
  })
})

/** Where the picture point under `at` is, in picture coordinates at scale 1. */
const under = (z: Zoom, at: Point): Point => ({ x: (at.x - z.x) / z.scale, y: (at.y - z.y) / z.scale })

/** Checks that no gap opens beside a picture larger than the stage, and a smaller side is centred. */
function onScreen(z: Zoom, { stage, fit }: Box): void {
  expect(z.scale).toBeGreaterThanOrEqual(1)
  expect(z.scale).toBeLessThanOrEqual(MAX_ZOOM)
  expect(Math.abs(z.x)).toBeLessThanOrEqual(Math.max(0, (fit.width * z.scale - stage.width) / 2) + 1e-9)
  expect(Math.abs(z.y)).toBeLessThanOrEqual(Math.max(0, (fit.height * z.scale - stage.height) / 2) + 1e-9)
}

const stage = { width: 390, height: 600 }
/** A computer-width picture: fitted to the width of an upright phone, with room above and below. */
const wide: Box = { stage, fit: fitSize({ width: 1280, height: 800 }, stage) }

describe('zoom', () => {
  it('fits the whole picture on the screen', () => {
    expect(wide.fit).toEqual({ width: 390, height: 243.75 })
    expect(fitSize({ width: 390, height: 844 }, { width: 844, height: 300 }).height).toBe(300)
    // Smaller than the screen: enlarged, keeping its shape.
    expect(fitSize({ width: 100, height: 100 }, stage)).toEqual({ width: 390, height: 390 })
    // The screen turned: fitted again.
    expect(fitSize({ width: 1280, height: 800 }, { width: 600, height: 390 })).toEqual({ width: 600, height: 375 })
    expect(fitSize({ width: 1280, height: 800 }, { width: 0, height: 0 })).toEqual({ width: 0, height: 0 })
  })
  it('keeps the scale between 1 and 5 and the picture on the screen', () => {
    expect(clampZoom({ scale: 0.3, x: 50, y: -50 }, wide)).toEqual(FIT)
    expect(clampZoom({ scale: 9, x: 0, y: 0 }, wide).scale).toBe(MAX_ZOOM)
    // At 2x it is wider than the screen but not taller: it can be dragged sideways only.
    expect(clampZoom({ scale: 2, x: 9999, y: 9999 }, wide)).toEqual({ scale: 2, x: 195, y: 0 })
    onScreen(clampZoom({ scale: 4, x: -9999, y: 9999 }, wide), wide)
  })
  it('zooms about the tapped or pinched point', () => {
    const tall: Box = { stage, fit: { width: 390, height: 600 } }
    const at = { x: 60, y: -100 }
    const z = zoomAbout(FIT, 2, at, tall)
    expect(under(z, at)).toEqual(under(FIT, at))
    const again = zoomAbout(z, 3, at, tall)
    expect(under(again, at).x).toBeCloseTo(at.x)
    expect(under(again, at).y).toBeCloseTo(at.y)
    onScreen(zoomAbout(z, 1, at, tall), tall)
    expect(zoomAbout(z, 1, at, tall)).toEqual(FIT)
  })
  it('a pinch moves with the fingers', () => {
    const tall: Box = { stage, fit: { width: 390, height: 600 } }
    const from = { x: 0, y: 0 }
    const to = { x: 20, y: 30 }
    const z = moveZoom(FIT, from, to, 2, tall)
    expect(under(z, to)).toEqual({ x: 0, y: 0 })
    // At the limit the fingers still drag it.
    const max = moveZoom({ scale: MAX_ZOOM, x: 0, y: 0 }, from, to, 2, tall)
    expect(max).toEqual({ scale: MAX_ZOOM, x: 20, y: 30 })
  })
  it('a double tap zooms in and out again', () => {
    const inn = toggleZoom(FIT, { x: 100, y: 0 }, wide)
    expect(inn.scale).toBe(DOUBLE_TAP_ZOOM)
    onScreen(inn, wide)
    expect(toggleZoom(inn, { x: 0, y: 0 }, wide)).toEqual(FIT)
  })
})

describe('fingers', () => {
  const zoomed: Zoom = { scale: 3, x: 0, y: 0 }
  it('one drags, after a little slop', () => {
    const g = createGesture()
    g.down(1, { x: 0, y: 0 })
    expect(g.move(1, { x: 5, y: 0 }, zoomed, wide)).toBe(zoomed)
    const a = g.move(1, { x: 30, y: 0 }, zoomed, wide)
    expect(a.x).toBe(25)
    expect(g.move(1, { x: 40, y: 0 }, a, wide).x).toBe(35)
    expect(g.up(1, 100)).toBeNull()
  })
  it('two pinch about the point between them, and the one left drags without a jump', () => {
    const g = createGesture()
    g.down(1, { x: -50, y: 0 })
    g.down(2, { x: 50, y: 0 })
    let z = g.move(1, { x: -100, y: 0 }, FIT, wide)
    z = g.move(2, { x: 100, y: 0 }, z, wide)
    expect(z.scale).toBeCloseTo(2)
    onScreen(z, wide)
    expect(g.up(2, 10)).toBeNull()
    const after = g.move(1, { x: -90, y: 0 }, z, wide)
    expect(after.scale).toBeCloseTo(2)
    expect(after.x - z.x).toBeCloseTo(10)
    expect(g.up(1, 20)).toBeNull()
  })
  it('two quick taps in one place are a double tap', () => {
    const g = createGesture()
    g.down(1, { x: 10, y: 10 })
    expect(g.up(1, 1000)).toBeNull()
    g.down(2, { x: 18, y: 14 })
    expect(g.up(2, 1200)).toEqual({ x: 18, y: 14 })
    // A third tap starts over.
    g.down(3, { x: 18, y: 14 })
    expect(g.up(3, 1300)).toBeNull()
  })
  it('slow taps, far taps, drags, pinches and cancelled touches are not', () => {
    const tap = (g: ReturnType<typeof createGesture>, p: Point, t: number): Point | null => {
      g.down(1, p)
      return g.up(1, t)
    }
    const slow = createGesture()
    tap(slow, { x: 0, y: 0 }, 0)
    expect(tap(slow, { x: 0, y: 0 }, 400)).toBeNull()
    const far = createGesture()
    tap(far, { x: 0, y: 0 }, 0)
    expect(tap(far, { x: 100, y: 0 }, 100)).toBeNull()

    const drag = createGesture()
    tap(drag, { x: 0, y: 0 }, 0)
    drag.down(1, { x: 0, y: 0 })
    drag.move(1, { x: 60, y: 0 }, FIT, wide)
    drag.move(1, { x: 0, y: 0 }, FIT, wide)
    expect(drag.up(1, 100)).toBeNull()
    expect(tap(drag, { x: 0, y: 0 }, 150)).toBeNull()

    const pinch = createGesture()
    tap(pinch, { x: 0, y: 0 }, 0)
    pinch.down(1, { x: 0, y: 0 })
    pinch.down(2, { x: 50, y: 0 })
    pinch.up(2, 50)
    expect(pinch.up(1, 60)).toBeNull()
    expect(tap(pinch, { x: 0, y: 0 }, 100)).toBeNull()

    const taken = createGesture()
    tap(taken, { x: 0, y: 0 }, 0)
    taken.down(1, { x: 0, y: 0 })
    taken.cancel(1)
    expect(taken.up(1, 100)).toBeNull()
    // A finger that never touched this screen changes nothing.
    expect(taken.move(9, { x: 1, y: 1 }, zoomed, wide)).toBe(zoomed)
  })
})

/** A computer that answers when the test says so. */
function fake(): { deps: AppShotDeps; asked: { project: string; view: AppShotView; ok: (v?: unknown) => Promise<void>; fail: (e: Error) => Promise<void> }[] } {
  const asked: ReturnType<typeof fake>['asked'] = []
  return {
    asked,
    deps: {
      take: (project, view) =>
        new Promise((resolve, reject) => {
          asked.push({
            project,
            view,
            ok: async (v = shot(view)) => {
              resolve(v)
              await tick()
            },
            fail: async (e) => {
              reject(e)
              await tick()
            }
          })
        }),
      isLost: (e) => e instanceof Error && e.name === 'Lost',
      message: (e) => (e as Error).message
    }
  }
}
const lost = (): Error => Object.assign(new Error('Lost the connection to PC.'), { name: 'Lost' })

describe('the store', () => {
  const scope = { computer: 'pc', project: 'C:/p' }
  const setUp = () => {
    const f = fake()
    const store = createAppShotStore(f.deps)
    store.getState().setScope(scope)
    store.getState().show()
    return { ...f, s: () => store.getState() }
  }

  it('asks for the phone width first and keeps each picture, so switching back is instant', async () => {
    const { s, asked } = setUp()
    expect(s()).toMatchObject({ open: true, view: 'phone', taking: 'phone' })
    await asked[0].ok()
    s().setView('computer')
    await asked[1].ok(shot('computer', { width: 1280, height: 800 }))
    s().setView('phone')
    expect(s().pictures.phone?.width).toBe(390)
    expect(s().pictures.computer?.width).toBe(1280)
    expect(asked.map((a) => [a.project, a.view])).toEqual([['C:/p', 'phone'], ['C:/p', 'computer']])
  })

  it('without an open project nothing is shown or asked', () => {
    const f = fake()
    const store = createAppShotStore(f.deps)
    store.getState().show()
    store.getState().setView('computer')
    store.getState().retake()
    expect(store.getState().open).toBe(false)
    expect(f.asked).toHaveLength(0)
  })

  it('never asks for two at once: the newest wish waits for the one on its way', async () => {
    const { s, asked } = setUp()
    s().setView('computer')
    expect(asked).toHaveLength(1)
    expect(s()).toMatchObject({ view: 'computer', taking: 'phone', wanted: 'computer' })
    await asked[0].ok()
    // The late phone picture is kept for Phone, not shown as the computer's.
    expect(s().pictures.computer).toBeUndefined()
    expect(s().pictures.phone).toBeDefined()
    expect(asked.map((a) => a.view)).toEqual(['phone', 'computer'])
  })

  it('switching back before then asks for nothing more', async () => {
    const { s, asked } = setUp()
    s().setView('computer')
    s().setView('phone')
    expect(s().wanted).toBeNull()
    await asked[0].ok()
    expect(asked).toHaveLength(1)
  })

  it('a screen closed and opened again waits for the earlier request, and drops its answer', async () => {
    const { s, asked } = setUp()
    s().close()
    s().show()
    expect(asked).toHaveLength(1)
    await asked[0].ok()
    expect(s().pictures).toEqual({})
    expect(asked).toHaveLength(2)
    await asked[1].ok(shot('phone', { takenAt: 5 }))
    expect(s().pictures.phone?.takenAt).toBe(5)
  })

  it('closing drops the pictures, and a late answer or refusal is never shown', async () => {
    const { s, asked } = setUp()
    await asked[0].ok()
    s().retake()
    s().close()
    expect(s()).toMatchObject({ open: false, pictures: {}, errors: {} })
    await asked[1].fail(new Error('The agent is checking a page right now. Try again in a moment.'))
    expect(s()).toMatchObject({ pictures: {}, errors: {}, taking: null })
    expect(asked).toHaveLength(2)
  })

  it.each([
    ['another project', { computer: 'pc', project: 'C:/q' }],
    ['another computer', { computer: 'laptop', project: 'C:/p' }],
    ['no project', null]
  ])('%s closes the screen and drops pictures, wishes and late answers', async (_name, next) => {
    const { s, asked } = setUp()
    await asked[0].ok()
    s().retake()
    s().setView('computer')
    s().setScope(next)
    expect(s()).toMatchObject({ open: false, pictures: {}, wanted: null })
    await asked[1].ok()
    expect(s().pictures).toEqual({})
    expect(asked).toHaveLength(2)
  })

  it('the same project again (a reconnect) keeps the pictures', async () => {
    const { s, asked } = setUp()
    await asked[0].ok()
    s().setScope({ ...scope })
    expect(s().open).toBe(true)
    expect(s().pictures.phone).toBeDefined()
  })

  it("shows the computer's sentence as it is, and Try again asks again", async () => {
    const { s, asked } = setUp()
    const why = 'The agent is checking a page right now. Try again in a moment.'
    await asked[0].fail(new Error(why))
    expect(s().errors.phone).toBe(why)
    s().retake()
    expect(s().errors.phone).toBeUndefined()
    await asked[1].ok()
    expect(s().pictures.phone).toBeDefined()
  })

  it('a failed new picture keeps the older one', async () => {
    const { s, asked } = setUp()
    await asked[0].ok()
    s().retake()
    await asked[1].fail(lost())
    expect(s().errors.phone).toBe(LOST_PICTURE_MESSAGE)
    expect(s().pictures.phone).toBeDefined()
  })

  it('an error of one width is not shown for the other', async () => {
    const { s, asked } = setUp()
    s().setView('computer')
    await asked[0].fail(new Error('Run your app first, then look at it.'))
    expect(s().errors.computer).toBeUndefined()
    expect(s().errors.phone).toBeDefined()
    // Going back to a width with no picture asks again, once the computer is free.
    s().setView('phone')
    expect(s().errors.phone).toBeUndefined()
    await asked[1].ok()
    expect(asked.map((a) => a.view)).toEqual(['phone', 'computer', 'phone'])
  })

  it('an answer that is no picture says so', async () => {
    const { s, asked } = setUp()
    await asked[0].ok({ view: 'phone' })
    expect(s().errors.phone).toBe(BAD_PICTURE_MESSAGE)
    expect(s().pictures.phone).toBeUndefined()
  })
})

const invoke = vi.fn()
vi.mock('../src/lib/api', () => ({
  invoke: (...args: unknown[]) => invoke(...args),
  on: () => () => undefined,
  errorMessage: (e: unknown) => (e instanceof Error ? e.message : String(e))
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), message: vi.fn() } }))

describe("the app's store", async () => {
  const { useAppShot } = await import('../src/stores/appShot')
  const { useLink } = await import('../src/stores/link')
  const { useWorkspace } = await import('../src/stores/workspace')
  const { UnconfirmedError } = await import('../src/lib/remote')

  beforeEach(() => {
    invoke.mockReset()
    useWorkspace.setState({ project: null })
    useLink.setState({ currentId: 'pc' })
    useWorkspace.setState({ project: { path: 'C:/p', name: 'p' } as never })
  })

  it('follows the computer and project, and asks run:screenshot', async () => {
    invoke.mockResolvedValue(shot('phone'))
    useAppShot.getState().show()
    await tick()
    expect(invoke).toHaveBeenCalledWith('run:screenshot', 'C:/p', 'phone')
    expect(useAppShot.getState().pictures.phone).toBeDefined()
    useLink.setState({ currentId: 'laptop' })
    expect(useAppShot.getState()).toMatchObject({ open: false, pictures: {} })
  })

  it('tells a lost connection from a slow computer', async () => {
    invoke.mockRejectedValueOnce(new UnconfirmedError('Lost the connection to PC.'))
    useAppShot.getState().show()
    await tick()
    expect(useAppShot.getState().errors.phone).toBe(LOST_PICTURE_MESSAGE)
    invoke.mockRejectedValueOnce(new UnconfirmedError('Your computer took too long to answer.'))
    useAppShot.getState().retake()
    await tick()
    expect(useAppShot.getState().errors.phone).toBe('Your computer took too long to answer.')
  })
})
