import { EventEmitter } from 'node:events'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanWindowState, quitAfterFlush, startBounds, trackWindowState, type TrackedWindow } from '../src/main/windowState'

const good = { x: 100, y: 50, width: 1200, height: 800, maximized: false }

describe('cleanWindowState', () => {
  it('keeps a good value', () => {
    expect(cleanWindowState(good)).toEqual(good)
  })

  it('rounds numbers', () => {
    expect(cleanWindowState({ x: 10.4, y: -20.6, width: 1200.5, height: 800.4, maximized: true })).toEqual({
      x: 10,
      y: -21,
      width: 1201,
      height: 800,
      maximized: true
    })
  })

  it('drops anything that is not a window state', () => {
    const bad: unknown[] = [
      'x',
      null,
      undefined,
      7,
      [],
      [1, 2, 3, 4],
      {},
      { x: 1, y: 1, width: 1200 },
      { ...good, x: '1' },
      { ...good, y: null },
      { ...good, width: NaN },
      { ...good, height: Infinity },
      { ...good, x: 2_000_000 },
      { ...good, y: -2_000_000 },
      { ...good, width: 200_000 },
      { ...good, height: -5 },
      { ...good, width: 0 },
      { ...good, width: 0.4 }
    ]
    for (const b of bad) expect(cleanWindowState(b), JSON.stringify(b)).toBeUndefined()
  })

  it('raises a size under the minimum', () => {
    expect(cleanWindowState({ ...good, width: 300, height: 100 })).toMatchObject({ width: 1000, height: 640 })
  })

  it('is maximized only when exactly true', () => {
    for (const m of ['true', 1, null, undefined, {}]) expect(cleanWindowState({ ...good, maximized: m })?.maximized).toBe(false)
    expect(cleanWindowState({ ...good, maximized: true })?.maximized).toBe(true)
  })

  it('drops extra keys', () => {
    expect(Object.keys(cleanWindowState({ ...good, extra: 1 })!).sort()).toEqual(['height', 'maximized', 'width', 'x', 'y'])
  })
})

describe('startBounds', () => {
  const screen1 = { x: 0, y: 0, width: 1920, height: 1040 }
  const left = { x: -1920, y: 0, width: 1920, height: 1040 }
  const def = { width: 1400, height: 900, maximized: false }

  it('gives the default, without x and y, when nothing valid is saved', () => {
    const r = startBounds(undefined, [screen1])
    expect(r).toEqual(def)
    expect('x' in r).toBe(false)
    expect(startBounds('nonsense', [screen1])).toEqual(def)
  })

  it('uses a window on a screen', () => {
    expect(startBounds(good, [screen1])).toEqual(good)
  })

  it('uses a window on a second screen to the left', () => {
    const s = { x: -1800, y: 100, width: 1200, height: 800, maximized: false }
    expect(startBounds(s, [screen1, left])).toEqual(s)
  })

  it('falls back when the monitor it was on is gone, even if it was maximized', () => {
    const s = { x: -1800, y: 100, width: 1200, height: 800, maximized: true }
    expect(startBounds(s, [screen1])).toEqual(def)
  })

  it('falls back when only a sliver of the strip is on the screen', () => {
    expect(startBounds({ ...good, x: 1820, width: 1200 }, [screen1])).toEqual(def) // 100 px visible
  })

  it('falls back when the strip is above the top of the screen', () => {
    expect(startBounds({ ...good, y: -48 }, [screen1])).toEqual(def)
    expect(startBounds({ ...good, y: -30 }, [screen1])).toEqual(def) // 18 px visible
  })

  it('uses a window with exactly 120 x 24 px of the strip visible', () => {
    const s = { ...good, x: 1800, y: 1016 }
    expect(startBounds(s, [screen1])).toEqual(s)
    expect(startBounds({ ...s, x: 1801 }, [screen1])).toEqual(def)
    expect(startBounds({ ...s, y: 1017 }, [screen1])).toEqual(def)
  })

  it('keeps maximized with the normal bounds', () => {
    expect(startBounds({ ...good, maximized: true }, [screen1])).toEqual({ ...good, maximized: true })
  })

  it('gives the default with no work areas', () => {
    expect(startBounds(good, [])).toEqual(def)
  })
})

interface FakeWindow extends EventEmitter {
  bounds: { x: number; y: number; width: number; height: number }
  maximized: boolean
  minimized: boolean
  fullScreen: boolean
  destroyed: boolean
}

function fakeWindow(): FakeWindow & TrackedWindow {
  const w = new EventEmitter() as FakeWindow
  w.bounds = { x: 100, y: 50, width: 1200, height: 800 }
  w.maximized = false
  w.minimized = false
  w.fullScreen = false
  w.destroyed = false
  return Object.assign(w, {
    getNormalBounds: () => ({ ...w.bounds }),
    isMaximized: () => w.maximized,
    isMinimized: () => w.minimized,
    isFullScreen: () => w.fullScreen,
    isDestroyed: () => w.destroyed
  }) as FakeWindow & TrackedWindow
}

describe('trackWindowState', () => {
  beforeEach(() => vi.useFakeTimers())
  afterEach(() => vi.useRealTimers())

  it('saves once for several events inside the delay', async () => {
    const win = fakeWindow()
    const save = vi.fn(async () => undefined)
    trackWindowState(win, save, 500)
    win.emit('move')
    await vi.advanceTimersByTimeAsync(300)
    win.bounds.width = 1300
    win.emit('resize')
    win.emit('resize')
    await vi.advanceTimersByTimeAsync(300)
    expect(save).not.toHaveBeenCalled()
    await vi.advanceTimersByTimeAsync(300)
    expect(save).toHaveBeenCalledTimes(1)
    expect(save).toHaveBeenCalledWith({ x: 100, y: 50, width: 1300, height: 800, maximized: false })
  })

  it('saves the normal bounds and the maximized flag', async () => {
    const win = fakeWindow()
    const save = vi.fn(async () => undefined)
    trackWindowState(win, save)
    win.maximized = true
    win.emit('maximize')
    await vi.advanceTimersByTimeAsync(600)
    expect(save).toHaveBeenCalledWith({ ...good, maximized: true })
  })

  it('does not save while minimized, full screen or destroyed', async () => {
    const win = fakeWindow()
    const save = vi.fn(async () => undefined)
    trackWindowState(win, save)
    win.minimized = true
    win.bounds = { x: -32000, y: -32000, width: 160, height: 28 }
    win.emit('move')
    await vi.advanceTimersByTimeAsync(600)
    win.minimized = false
    win.fullScreen = true
    win.emit('resize')
    await vi.advanceTimersByTimeAsync(600)
    win.fullScreen = false
    win.destroyed = true
    win.emit('resize')
    await vi.advanceTimersByTimeAsync(600)
    expect(save).not.toHaveBeenCalled()
  })

  it('does not save an unchanged state twice', async () => {
    const win = fakeWindow()
    const save = vi.fn(async () => undefined)
    trackWindowState(win, save)
    win.emit('move')
    await vi.advanceTimersByTimeAsync(600)
    win.emit('move')
    await vi.advanceTimersByTimeAsync(600)
    expect(save).toHaveBeenCalledTimes(1)
    win.bounds.x = 200
    win.emit('move')
    await vi.advanceTimersByTimeAsync(600)
    expect(save).toHaveBeenCalledTimes(2)
  })

  it('saves at once on close and never prevents it', async () => {
    const win = fakeWindow()
    const save = vi.fn(async () => undefined)
    trackWindowState(win, save)
    win.emit('move')
    const e = { defaultPrevented: false, preventDefault: vi.fn() }
    win.emit('close', e)
    expect(save).toHaveBeenCalledTimes(1)
    expect(e.preventDefault).not.toHaveBeenCalled()
    await vi.advanceTimersByTimeAsync(600)
    expect(save).toHaveBeenCalledTimes(1)
  })

  it('saves nothing on a close that was already prevented', async () => {
    const win = fakeWindow()
    const save = vi.fn(async () => undefined)
    trackWindowState(win, save)
    win.emit('move')
    win.emit('close', { defaultPrevented: true, preventDefault: vi.fn() })
    expect(save).not.toHaveBeenCalled()
  })

  it('on close while minimized saves the last captured state if unsaved', async () => {
    const win = fakeWindow()
    const save = vi.fn(async () => undefined)
    trackWindowState(win, save)
    win.emit('move')
    await vi.advanceTimersByTimeAsync(600) // captured and saved
    win.bounds.x = 300
    win.emit('move') // timer waiting, not yet captured
    win.minimized = true
    win.emit('close', { defaultPrevented: false })
    // The move was captured when it happened (fix 3), so the minimized close saves it.
    expect(save).toHaveBeenCalledTimes(2)
    expect(save).toHaveBeenLastCalledWith({ ...good, x: 300 })
  })

  it('flush saves a waiting change and resolves after the save', async () => {
    const win = fakeWindow()
    let finished = false
    const save = vi.fn(async () => {
      await new Promise((r) => setTimeout(r, 100))
      finished = true
    })
    const t = trackWindowState(win, save)
    win.emit('move')
    const p = t.flush()
    expect(save).toHaveBeenCalledTimes(1)
    expect(finished).toBe(false)
    await vi.advanceTimersByTimeAsync(150)
    await p
    expect(finished).toBe(true)
    await vi.advanceTimersByTimeAsync(600)
    expect(save).toHaveBeenCalledTimes(1)
  })

  it('tries a state again after its save failed', async () => {
    const win = fakeWindow()
    const save = vi.fn().mockRejectedValueOnce(new Error('locked')).mockResolvedValue(undefined)
    const t = trackWindowState(win, save)
    win.emit('resize')
    await vi.advanceTimersByTimeAsync(600)
    expect(save).toHaveBeenCalledTimes(1)
    win.emit('close', { defaultPrevented: false })
    expect(save).toHaveBeenCalledTimes(2)
    await expect(t.flush()).resolves.toBeUndefined()
  })

  it('flush tries again once when a save that was in flight at close fails', async () => {
    const win = fakeWindow()
    let rejectFirst: (e: Error) => void = () => undefined
    const save = vi
      .fn()
      .mockImplementationOnce(() => new Promise((_, rej) => (rejectFirst = rej)))
      .mockResolvedValue(undefined)
    const t = trackWindowState(win, save)
    win.emit('move')
    await vi.advanceTimersByTimeAsync(600) // save in flight
    win.emit('close', { defaultPrevented: false }) // same state: skipped
    expect(save).toHaveBeenCalledTimes(1)
    win.destroyed = true
    rejectFirst(new Error('locked'))
    await expect(t.flush()).resolves.toBeUndefined()
    expect(save).toHaveBeenCalledTimes(2)
    expect(save).toHaveBeenLastCalledWith(good)
  })

  it("flush tries again once when the close listener's own save fails", async () => {
    const win = fakeWindow()
    const save = vi.fn().mockRejectedValueOnce(new Error('locked')).mockResolvedValue(undefined)
    const t = trackWindowState(win, save)
    win.emit('move')
    win.emit('close', { defaultPrevented: false })
    win.destroyed = true
    await expect(t.flush()).resolves.toBeUndefined()
    expect(save).toHaveBeenCalledTimes(2)
  })

  it('flush retries only once when the retry fails too', async () => {
    const win = fakeWindow()
    const save = vi.fn(async () => {
      throw new Error('locked')
    })
    const t = trackWindowState(win, save)
    win.emit('move')
    win.emit('close', { defaultPrevented: false })
    win.destroyed = true
    await expect(t.flush()).resolves.toBeUndefined()
    expect(save).toHaveBeenCalledTimes(2)
  })

  it('flush saves nothing when nothing changed', async () => {
    const win = fakeWindow()
    const save = vi.fn(async () => undefined)
    const t = trackWindowState(win, save, 500, good)
    win.emit('close', { defaultPrevented: false })
    win.destroyed = true
    await t.flush()
    expect(save).not.toHaveBeenCalled()
  })

  it('saves a move that was followed by a minimize before the timer fired', async () => {
    for (const how of ['close', 'flush'] as const) {
      const win = fakeWindow()
      const save = vi.fn(async () => undefined)
      const t = trackWindowState(win, save)
      win.bounds.x = 400
      win.emit('move')
      win.minimized = true
      win.bounds = { x: -32000, y: -32000, width: 160, height: 28 }
      if (how === 'close') win.emit('close', { defaultPrevented: false })
      else await t.flush()
      expect(save, how).toHaveBeenCalledTimes(1)
      expect(save).toHaveBeenCalledWith({ ...good, x: 400 })
    }
  })

  it('saves the moved bounds when the timer fires after a minimize', async () => {
    const win = fakeWindow()
    const save = vi.fn(async () => undefined)
    trackWindowState(win, save)
    win.bounds.x = 400
    win.emit('move')
    win.minimized = true
    await vi.advanceTimersByTimeAsync(600)
    expect(save).toHaveBeenCalledWith({ ...good, x: 400 })
  })

  it('writes nothing while the window still matches the initial state', async () => {
    const win = fakeWindow()
    const save = vi.fn(async () => undefined)
    const t = trackWindowState(win, save, 500, good)
    win.emit('resize')
    win.emit('move')
    await vi.advanceTimersByTimeAsync(600)
    win.emit('close', { defaultPrevented: false })
    await t.flush()
    expect(save).not.toHaveBeenCalled()
  })

  it('saves once when the window differs from the initial state', async () => {
    const win = fakeWindow()
    const save = vi.fn(async () => undefined)
    const t = trackWindowState(win, save, 500, { ...good, x: 0 })
    win.emit('move')
    await vi.advanceTimersByTimeAsync(600)
    win.emit('close', { defaultPrevented: false })
    await t.flush()
    expect(save).toHaveBeenCalledTimes(1)
  })

  it('flush resolves even when save rejects, and when nothing is waiting', async () => {
    const win = fakeWindow()
    const save = vi.fn(async () => {
      throw new Error('disk full')
    })
    const t = trackWindowState(win, save)
    await expect(t.flush()).resolves.toBeUndefined()
    win.emit('move')
    await expect(t.flush()).resolves.toBeUndefined()
    expect(save).toHaveBeenCalledTimes(2) // the failed save gets its one retry
  })
})

describe('quitAfterFlush', () => {
  beforeEach(() => vi.useFakeTimers())
  afterEach(() => vi.useRealTimers())

  const event = () => ({ preventDefault: vi.fn() })
  const ticks = async (): Promise<void> => {
    for (let i = 0; i < 20; i++) await Promise.resolve()
  }

  it('exits from a new task, never from the promise callbacks of the handler', async () => {
    const exit = vi.fn()
    const e = event()
    quitAfterFlush(async () => undefined, exit)(e)
    expect(e.preventDefault).toHaveBeenCalledTimes(1)
    await ticks() // every promise callback has run; the immediate has not
    expect(exit).not.toHaveBeenCalled()
    await vi.advanceTimersToNextTimerAsync()
    expect(exit).toHaveBeenCalledTimes(1)
  })

  it('exits after the limit when flush never resolves, not before', async () => {
    const exit = vi.fn()
    quitAfterFlush(() => new Promise(() => undefined), exit, 2000)(event())
    await vi.advanceTimersByTimeAsync(1999)
    expect(exit).not.toHaveBeenCalled()
    await vi.advanceTimersByTimeAsync(2)
    expect(exit).toHaveBeenCalledTimes(1)
  })

  it('exits when flush rejects or throws', async () => {
    const rejecting = vi.fn()
    quitAfterFlush(() => Promise.reject(new Error('x')), rejecting)(event())
    const throwing = vi.fn()
    quitAfterFlush(() => {
      throw new Error('x')
    }, throwing)(event())
    await vi.advanceTimersByTimeAsync(10)
    expect(rejecting).toHaveBeenCalledTimes(1)
    expect(throwing).toHaveBeenCalledTimes(1)
  })

  it('holds further events during the wait, exits once, and lets a later event through', async () => {
    const exit = vi.fn()
    const listener = quitAfterFlush(() => new Promise((r) => setTimeout(r, 100)), exit)
    const first = event()
    const second = event()
    const third = event()
    listener(first)
    listener(second)
    listener(third)
    for (const e of [first, second, third]) expect(e.preventDefault).toHaveBeenCalledTimes(1)
    await vi.advanceTimersByTimeAsync(200)
    expect(exit).toHaveBeenCalledTimes(1)
    const after = event()
    listener(after)
    expect(after.preventDefault).not.toHaveBeenCalled()
    await vi.advanceTimersByTimeAsync(5000)
    expect(exit).toHaveBeenCalledTimes(1)
  })
})
