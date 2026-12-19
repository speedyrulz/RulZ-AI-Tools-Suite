import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { HEADLESS_LIMIT_MS, HEADLESS_QUIT_DELAY_MS, LaunchRequests, type LaunchRequestDeps } from '../src/main/launchRequests'

interface Fake {
  deps: LaunchRequestDeps
  calls: string[]
  /** Settles the start of `id` that is waiting (see `hold`). */
  settle(id: string, error?: Error): void
  hold: Set<string>
  windowUp: boolean
  /** The sends that are open, in order: end one, let it fail, or report a problem. */
  sends: Array<{ end: () => void; fail: () => void; refuse: (id: string) => void }>
}

/** Fake launcher: records every call. Starts settle at once unless held; ids starting with "bad" are refused. */
function fake(): Fake {
  const calls: string[] = []
  const waiting = new Map<string, { resolve: () => void; reject: (e: Error) => void }>()
  const f: Fake = {
    calls,
    hold: new Set(),
    windowUp: false,
    sends: [],
    settle(id, error) {
      const w = waiting.get(id)
      waiting.delete(id)
      if (error) w?.reject(error)
      else w?.resolve()
    },
    deps: {
      launch: (id) => {
        calls.push(`launch ${id}`)
        if (f.hold.has(id)) return new Promise((resolve, reject) => waiting.set(id, { resolve, reject }))
        if (id.startsWith('bad')) return Promise.reject(new Error(`${id} refused`))
        return Promise.resolve()
      },
      send: (refuse) => {
        calls.push('send')
        return new Promise((resolve, reject) => {
          f.sends.push({ end: resolve, fail: () => reject(new Error('no folder')), refuse: (id) => refuse({ appId: id, message: 'why' }) })
        })
      },
      openWindow: () => {
        calls.push('openWindow')
        f.windowUp = true
      },
      hasWindow: () => f.windowUp,
      showWindow: () => calls.push('showWindow'),
      sendOpenApp: (r) => calls.push(`sendOpenApp ${r.appId}: ${r.message}`),
      quit: () => calls.push('quit'),
      fail: () => calls.push('fail')
    }
  }
  return f
}

/** Lets the promise callbacks run (fake timers do not hold them). */
async function tick(): Promise<void> {
  for (let i = 0; i < 5; i++) await Promise.resolve()
}

beforeEach(() => vi.useFakeTimers())
afterEach(() => vi.useRealTimers())

describe('a normal start (no flag)', () => {
  it('opens the window and does nothing else', async () => {
    const f = fake()
    const r = new LaunchRequests()
    r.start(f.deps, null)
    await tick()
    await vi.advanceTimersByTimeAsync(HEADLESS_LIMIT_MS * 2)
    expect(f.calls).toEqual(['openWindow'])
    expect(r.state).toBe('window')
    expect(r.takePending()).toEqual([])
  })

  it('a plain open held from before the start brings the window forward', async () => {
    const f = fake()
    const r = new LaunchRequests()
    r.request(null)
    r.start(f.deps, null)
    expect(f.calls).toEqual(['openWindow', 'showWindow'])
  })

  it('a start held from before the start runs through the window', async () => {
    const f = fake()
    const r = new LaunchRequests()
    r.request('app-a')
    expect(f.calls).toEqual([])
    r.start(f.deps, null)
    await tick()
    expect(f.calls).toEqual(['openWindow', 'launch app-a'])
  })
})

describe('first copy started from the jump list', () => {
  it('starts the app without a window and quits after the delay', async () => {
    const f = fake()
    const r = new LaunchRequests()
    r.start(f.deps, 'app-a')
    await tick()
    expect(f.calls).toEqual(['launch app-a'])
    await vi.advanceTimersByTimeAsync(HEADLESS_QUIT_DELAY_MS - 1)
    expect(f.calls).toEqual(['launch app-a'])
    await vi.advanceTimersByTimeAsync(1)
    expect(f.calls).toEqual(['launch app-a', 'quit'])
    expect(r.state).toBe('quitting')
  })

  it('a refused start opens the window with the refusal waiting for the page', async () => {
    const f = fake()
    const r = new LaunchRequests()
    r.start(f.deps, 'bad-a')
    await tick()
    await vi.advanceTimersByTimeAsync(HEADLESS_LIMIT_MS * 2)
    expect(f.calls).toEqual(['launch bad-a', 'openWindow'])
    expect(r.takePending()).toEqual([{ appId: 'bad-a', message: 'bad-a refused' }])
    // Taken once.
    expect(r.takePending()).toEqual([])
  })

  it('a plain open while the start is still under way opens the window; the start settling later does not quit', async () => {
    const f = fake()
    f.hold.add('app-a')
    const r = new LaunchRequests()
    r.start(f.deps, 'app-a')
    await tick()
    r.request(null)
    expect(f.calls).toEqual(['launch app-a', 'openWindow'])
    expect(r.state).toBe('window')
    f.settle('app-a')
    await tick()
    await vi.advanceTimersByTimeAsync(HEADLESS_LIMIT_MS * 2)
    expect(f.calls).toEqual(['launch app-a', 'openWindow'])
    expect(r.state).toBe('window')
  })

  it('keeps every refusal from before the page loaded, in order', async () => {
    const f = fake()
    f.hold.add('bad-b')
    const r = new LaunchRequests()
    r.start(f.deps, 'bad-a')
    await tick()
    r.request('bad-b')
    await tick()
    f.settle('bad-b', new Error('bad-b refused'))
    await tick()
    r.request('bad-c')
    await tick()
    expect(f.calls.filter((c) => c === 'openWindow')).toHaveLength(1)
    expect(f.calls.filter((c) => c.startsWith('sendOpenApp'))).toEqual([])
    expect(r.takePending()).toEqual([
      { appId: 'bad-a', message: 'bad-a refused' },
      { appId: 'bad-b', message: 'bad-b refused' },
      { appId: 'bad-c', message: 'bad-c refused' }
    ])
    expect(r.takePending()).toEqual([])
  })

  it('a plain open during the delay before quitting opens the window', async () => {
    const f = fake()
    const r = new LaunchRequests()
    r.start(f.deps, 'app-a')
    await tick()
    await vi.advanceTimersByTimeAsync(HEADLESS_QUIT_DELAY_MS / 2)
    r.request(null)
    await vi.advanceTimersByTimeAsync(HEADLESS_LIMIT_MS * 2)
    expect(f.calls).toEqual(['launch app-a', 'openWindow'])
  })

  it('two starts both run before the quit', async () => {
    const f = fake()
    f.hold.add('app-a')
    const r = new LaunchRequests()
    r.start(f.deps, 'app-a')
    await tick()
    r.request('app-b')
    await tick()
    // app-b has settled, app-a not yet: no quit.
    await vi.advanceTimersByTimeAsync(HEADLESS_QUIT_DELAY_MS * 3)
    expect(f.calls).toEqual(['launch app-a', 'launch app-b'])
    f.settle('app-a')
    await tick()
    await vi.advanceTimersByTimeAsync(HEADLESS_QUIT_DELAY_MS)
    expect(f.calls).toEqual(['launch app-a', 'launch app-b', 'quit'])
  })

  it('a start during the delay before quitting runs, and the delay starts again', async () => {
    const f = fake()
    const r = new LaunchRequests()
    r.start(f.deps, 'app-a')
    await tick()
    await vi.advanceTimersByTimeAsync(HEADLESS_QUIT_DELAY_MS - 100)
    r.request('app-b')
    await tick()
    await vi.advanceTimersByTimeAsync(HEADLESS_QUIT_DELAY_MS - 1)
    expect(f.calls).toEqual(['launch app-a', 'launch app-b'])
    await vi.advanceTimersByTimeAsync(1)
    expect(f.calls).toEqual(['launch app-a', 'launch app-b', 'quit'])
  })

  it('a start held from before the start runs too', async () => {
    const f = fake()
    const r = new LaunchRequests()
    r.request('app-b')
    r.start(f.deps, 'app-a')
    await tick()
    await vi.advanceTimersByTimeAsync(HEADLESS_QUIT_DELAY_MS)
    expect(f.calls).toEqual(['launch app-a', 'launch app-b', 'quit'])
  })

  it('a start that has not settled in time opens the window; settling later does not quit', async () => {
    const f = fake()
    f.hold.add('app-a')
    const r = new LaunchRequests()
    r.start(f.deps, 'app-a')
    await vi.advanceTimersByTimeAsync(HEADLESS_LIMIT_MS)
    expect(f.calls).toEqual(['launch app-a', 'openWindow'])
    f.settle('app-a')
    await tick()
    await vi.advanceTimersByTimeAsync(HEADLESS_QUIT_DELAY_MS * 2)
    expect(f.calls).toEqual(['launch app-a', 'openWindow'])
  })

  it('a start that throws at once is a refusal', async () => {
    const f = fake()
    f.deps.launch = () => {
      throw new Error('boom')
    }
    const r = new LaunchRequests()
    r.start(f.deps, 'app-a')
    await tick()
    expect(f.calls).toEqual(['openWindow'])
    expect(r.takePending()).toEqual([{ appId: 'app-a', message: 'boom' }])
  })

  it('a quit that throws opens the window', async () => {
    const f = fake()
    f.deps.quit = () => {
      throw new Error('no')
    }
    const r = new LaunchRequests()
    r.start(f.deps, 'app-a')
    await tick()
    await vi.advanceTimersByTimeAsync(HEADLESS_QUIT_DELAY_MS)
    expect(f.calls).toEqual(['launch app-a', 'openWindow'])
  })

  it('a window that cannot be opened fails the start', async () => {
    const f = fake()
    f.deps.openWindow = () => {
      throw new Error('no window')
    }
    const r = new LaunchRequests()
    r.start(f.deps, 'bad-a')
    await tick()
    expect(f.calls).toEqual(['launch bad-a', 'fail'])
  })

  it('requests after the quit began are dropped', async () => {
    const f = fake()
    const r = new LaunchRequests()
    r.start(f.deps, 'app-a')
    await tick()
    await vi.advanceTimersByTimeAsync(HEADLESS_QUIT_DELAY_MS)
    r.request('app-b')
    r.request(null)
    await tick()
    expect(f.calls).toEqual(['launch app-a', 'quit'])
  })
})

describe('second copy into an open window', () => {
  async function windowUp(): Promise<{ f: Fake; r: LaunchRequests }> {
    const f = fake()
    const r = new LaunchRequests()
    r.start(f.deps, null)
    f.calls.length = 0
    return { f, r }
  }

  it('a start leaves the window as it is and never quits', async () => {
    const { f, r } = await windowUp()
    r.request('app-a')
    await tick()
    await vi.advanceTimersByTimeAsync(HEADLESS_LIMIT_MS * 2)
    expect(f.calls).toEqual(['launch app-a'])
  })

  it('a refused start brings the window forward and sends the refusal once the page has loaded', async () => {
    const { f, r } = await windowUp()
    expect(r.takePending()).toEqual([])
    r.request('bad-a')
    await tick()
    expect(f.calls).toEqual(['launch bad-a', 'showWindow', 'sendOpenApp bad-a: bad-a refused'])
  })

  it('a refusal before the page has loaded waits for it', async () => {
    const { f, r } = await windowUp()
    r.request('bad-a')
    await tick()
    expect(f.calls).toEqual(['launch bad-a', 'showWindow'])
    expect(r.takePending()).toEqual([{ appId: 'bad-a', message: 'bad-a refused' }])
  })

  it('a plain open brings the window forward', async () => {
    const { f, r } = await windowUp()
    r.request(null)
    expect(f.calls).toEqual(['showWindow'])
  })

  it('does nothing while the window is gone (the wait at quit)', async () => {
    const { f, r } = await windowUp()
    f.windowUp = false
    r.request('app-a')
    r.request(null)
    await tick()
    expect(f.calls).toEqual([])
  })

  it('a refused start after the window opened from a headless refusal is sent too', async () => {
    const f = fake()
    const r = new LaunchRequests()
    r.start(f.deps, 'bad-a')
    await tick()
    expect(r.takePending()).toEqual([{ appId: 'bad-a', message: 'bad-a refused' }])
    r.request('bad-b')
    await tick()
    expect(f.calls).toEqual(['launch bad-a', 'openWindow', 'launch bad-b', 'showWindow', 'sendOpenApp bad-b: bad-b refused'])
  })
})

describe('resident (started in the tray)', () => {
  function resident(): { f: Fake; r: LaunchRequests; interactive: string[] } {
    const f = fake()
    const interactive: string[] = []
    f.deps.interactive = () => interactive.push('interactive')
    const r = new LaunchRequests()
    r.start(f.deps, null, true)
    return { f, r, interactive }
  }

  it('opens no window, runs the start-up work once and never quits by itself', async () => {
    const { f, r, interactive } = resident()
    await tick()
    await vi.advanceTimersByTimeAsync(HEADLESS_LIMIT_MS * 3)
    expect(f.calls).toEqual([])
    expect(r.state).toBe('resident')
    expect(interactive).toEqual(['interactive'])
  })

  it('a plain open opens the window once; the start-up work does not run again', async () => {
    const { f, r, interactive } = resident()
    r.openFromOutside()
    expect(f.calls).toEqual(['openWindow'])
    expect(r.state).toBe('window')
    r.openFromOutside()
    expect(f.calls).toEqual(['openWindow', 'showWindow'])
    expect(interactive).toEqual(['interactive'])
  })

  it('a start (tray menu, quick box, second copy) starts the app, stays resident and never quits', async () => {
    const { f, r } = resident()
    r.startFromOutside('app-a')
    r.request('app-b')
    await tick()
    await vi.advanceTimersByTimeAsync(HEADLESS_LIMIT_MS * 3)
    expect(f.calls).toEqual(['launch app-a', 'launch app-b'])
    expect(r.state).toBe('resident')
  })

  it('a refusal opens the window with the refusal waiting for the page', async () => {
    const { f, r } = resident()
    r.startFromOutside('bad-a')
    await tick()
    expect(f.calls).toEqual(['launch bad-a', 'openWindow'])
    expect(r.takePending()).toEqual([{ appId: 'bad-a', message: 'bad-a refused' }])
  })

  it("the quick box's open opens the window on that app's page, with no message", () => {
    const { f, r } = resident()
    r.showApp('app-a')
    expect(f.calls).toEqual(['openWindow'])
    expect(r.takePending()).toEqual([{ appId: 'app-a', message: '' }])
  })

  it('a slow start does not open the window (no 10 s limit)', async () => {
    const { f, r } = resident()
    f.hold.add('app-a')
    r.startFromOutside('app-a')
    await vi.advanceTimersByTimeAsync(HEADLESS_LIMIT_MS * 3)
    expect(f.calls).toEqual(['launch app-a'])
  })

  it('requests after the quit went through are dropped (no window opens during the wait at quit)', async () => {
    const { f, r } = resident()
    r.markQuitting()
    r.openFromOutside()
    r.startFromOutside('app-a')
    r.showApp('app-a')
    await tick()
    expect(f.calls).toEqual([])
    expect(r.state).toBe('quitting')
  })

  it('a start from the jump list wins over the tray flag', async () => {
    const f = fake()
    const r = new LaunchRequests()
    r.start(f.deps, 'app-a', true)
    expect(r.state).toBe('headless')
  })
})

describe('starts from the tray and the quick box with the window up', () => {
  it('a start leaves the window as it is (hidden or not); a refusal shows it on that page', async () => {
    const f = fake()
    const interactive: string[] = []
    f.deps.interactive = () => interactive.push('interactive')
    const r = new LaunchRequests()
    r.start(f.deps, null)
    expect(interactive).toEqual(['interactive'])
    r.takePending()
    f.calls.length = 0
    r.startFromOutside('app-a')
    await tick()
    expect(f.calls).toEqual(['launch app-a'])
    r.startFromOutside('bad-a')
    await tick()
    expect(f.calls).toEqual(['launch app-a', 'launch bad-a', 'showWindow', 'sendOpenApp bad-a: bad-a refused'])
    r.showApp('app-b')
    expect(f.calls.slice(-2)).toEqual(['showWindow', 'sendOpenApp app-b: '])
  })

  it('requests are dropped only once the quit went through', async () => {
    const f = fake()
    const r = new LaunchRequests()
    r.start(f.deps, null)
    f.calls.length = 0
    r.startFromOutside('app-a')
    await tick()
    expect(f.calls).toEqual(['launch app-a'])
    r.markQuitting()
    r.startFromOutside('app-b')
    r.openFromOutside()
    await tick()
    expect(f.calls).toEqual(['launch app-a'])
  })

  it('a headless start that opens the window runs the start-up work then, once', async () => {
    const f = fake()
    const interactive: string[] = []
    f.deps.interactive = () => interactive.push('interactive')
    const r = new LaunchRequests()
    r.start(f.deps, 'app-a')
    await tick()
    expect(interactive).toEqual([])
    r.request(null)
    expect(interactive).toEqual(['interactive'])
    r.request(null)
    expect(interactive).toEqual(['interactive'])
  })

  it('a failing start-up step does not stop the window', () => {
    const f = fake()
    f.deps.interactive = () => {
      throw new Error('no tray')
    }
    const r = new LaunchRequests()
    r.start(f.deps, null)
    expect(f.calls).toEqual(['openWindow'])
    expect(r.state).toBe('window')
  })
})

describe('a send (--rulz-send)', () => {
  const SEND = { send: true } as const
  /** A launcher in this mode, its window's page loaded. */
  function at(mode: 'headless' | 'resident' | 'window'): { f: Fake; r: LaunchRequests } {
    const f = fake()
    const r = new LaunchRequests()
    r.start(f.deps, mode === 'headless' ? SEND : null, mode === 'resident')
    if (mode === 'window') r.takePending()
    f.calls.length = 0
    return { f, r }
  }

  it('is held until the launcher is ready', async () => {
    const f = fake()
    const r = new LaunchRequests()
    r.request(SEND)
    await tick()
    expect(f.calls).toEqual([])
    r.start(f.deps, null)
    await tick()
    expect(f.calls).toEqual(['openWindow', 'send'])
  })

  it('that started the launcher opens no window, waits without a limit and then quits', async () => {
    const { f, r } = at('headless')
    await tick()
    expect(f.calls).toEqual(['send'])
    await vi.advanceTimersByTimeAsync(HEADLESS_LIMIT_MS * 100)
    expect(f.calls).toEqual(['send'])
    f.sends[0].end()
    await vi.advanceTimersByTimeAsync(HEADLESS_QUIT_DELAY_MS - 1)
    expect(f.calls).toEqual(['send'])
    await vi.advanceTimersByTimeAsync(1)
    expect(f.calls).toEqual(['send', 'quit'])
    expect(r.state).toBe('quitting')
    r.request(SEND)
    await tick()
    expect(f.calls).toEqual(['send', 'quit'])
  })

  it('that has a problem opens the window on the page, and the launcher stays', async () => {
    const { f, r } = at('headless')
    await tick()
    f.sends[0].refuse('app-a')
    f.sends[0].end()
    await vi.advanceTimersByTimeAsync(HEADLESS_LIMIT_MS)
    expect(f.calls).toEqual(['send', 'openWindow'])
    expect(r.takePending()).toEqual([{ appId: 'app-a', message: 'why' }])
    expect(r.state).toBe('window')
  })

  it('that cannot be read opens the window of a windowless launcher only', async () => {
    const { f } = at('headless')
    await tick()
    f.sends[0].fail()
    await tick()
    expect(f.calls).toEqual(['send', 'openWindow'])
    const t = at('resident')
    t.r.request(SEND)
    await tick()
    t.f.sends[0].fail()
    await tick()
    expect(t.f.calls).toEqual(['send'])
  })

  it('overlaps with app starts and other sends: the quit comes after the last one', async () => {
    const { f, r } = at('headless')
    f.hold.add('app-a')
    r.request('app-a')
    r.request(SEND)
    await tick()
    expect([...f.calls].sort()).toEqual(['launch app-a', 'send', 'send'])
    f.calls.length = 0
    f.sends[0].end()
    f.settle('app-a')
    await vi.advanceTimersByTimeAsync(HEADLESS_LIMIT_MS * 3)
    expect(f.calls).toEqual([])
    f.sends[1].end()
    await vi.advanceTimersByTimeAsync(HEADLESS_QUIT_DELAY_MS - 1)
    // One more, just before the quit.
    r.request(SEND)
    await vi.advanceTimersByTimeAsync(HEADLESS_LIMIT_MS)
    expect(f.calls).toEqual(['send'])
    f.sends[2].end()
    await vi.advanceTimersByTimeAsync(HEADLESS_QUIT_DELAY_MS)
    expect(f.calls).toEqual(['send', 'quit'])
  })

  it('holds the 10 s limit of an app start off while it is open; a start that still hangs then opens the window', async () => {
    const { f, r } = at('headless')
    f.hold.add('app-a')
    f.hold.add('app-b')
    r.request('app-a')
    r.request('app-b')
    await vi.advanceTimersByTimeAsync(HEADLESS_LIMIT_MS * 2)
    expect(f.calls).not.toContain('openWindow')
    f.settle('app-a')
    f.sends[0].end()
    await tick()
    expect(f.calls).toContain('openWindow')
    expect(r.state).toBe('window')
  })

  it('quits as usual when a start that passed its limit meanwhile has settled', async () => {
    const { f, r } = at('headless')
    f.hold.add('app-a')
    r.request('app-a')
    await vi.advanceTimersByTimeAsync(HEADLESS_LIMIT_MS * 2)
    f.settle('app-a')
    await tick()
    f.sends[0].end()
    await vi.advanceTimersByTimeAsync(HEADLESS_QUIT_DELAY_MS)
    expect(f.calls).not.toContain('openWindow')
    expect(f.calls.at(-1)).toBe('quit')
  })

  it('leaves the window alone after a plain open during the question, and the launcher stays', async () => {
    const { f, r } = at('headless')
    await tick()
    r.request(null)
    expect(f.calls).toEqual(['send', 'openWindow'])
    f.sends[0].end()
    await vi.advanceTimersByTimeAsync(HEADLESS_LIMIT_MS)
    expect(f.calls).toEqual(['send', 'openWindow'])
    expect(r.state).toBe('window')
  })

  it('in the tray or with a window leaves the window as it is, and brings it up for a problem', async () => {
    const t = at('resident')
    t.r.request(SEND)
    await tick()
    expect(t.f.calls).toEqual(['send'])
    t.f.sends[0].refuse('app-a')
    expect(t.f.calls).toEqual(['send', 'openWindow'])
    expect(t.r.takePending()).toEqual([{ appId: 'app-a', message: 'why' }])

    const w = at('window')
    w.r.request(SEND)
    await tick()
    w.f.sends[0].refuse('app-a')
    w.f.sends[0].end()
    await vi.advanceTimersByTimeAsync(HEADLESS_LIMIT_MS)
    expect(w.f.calls).toEqual(['send', 'showWindow', 'sendOpenApp app-a: why'])
  })

  it('is dropped once the quit went through, and while the window is gone', async () => {
    const w = at('window')
    w.f.windowUp = false
    w.r.request(SEND)
    w.f.windowUp = true
    w.r.markQuitting()
    w.r.request(SEND)
    await tick()
    expect(w.f.calls).toEqual([])
  })
})

describe('a plain open from a copy started with RULZ_BACKGROUND (quiet)', () => {
  it('does not bring the window forward, and a normal one still does', async () => {
    const f = fake()
    const r = new LaunchRequests()
    r.start(f.deps, null)
    r.request(null, true)
    expect(f.calls).toEqual(['openWindow'])
    r.request(null, false)
    r.request(null)
    expect(f.calls).toEqual(['openWindow', 'showWindow', 'showWindow'])
  })

  it('is held quiet from before the start, and opens no window in the tray', async () => {
    const f = fake()
    const r = new LaunchRequests()
    r.request(null, true)
    r.start(f.deps, null, true)
    expect(f.calls).toEqual([])
    expect(r.state).toBe('resident')
  })

  it('still starts the app it asks for', async () => {
    const f = fake()
    const r = new LaunchRequests()
    r.start(f.deps, null)
    r.request('app-a', true)
    await tick()
    expect(f.calls).toEqual(['openWindow', 'launch app-a'])
  })
})
