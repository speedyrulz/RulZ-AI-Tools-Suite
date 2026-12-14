// check_page's hidden window with a stand-in for Electron: Stop must end the check at once, the time
// limit must end it with a failed report, and whatever it set up must be taken down again.
import type { EventEmitter } from 'node:events'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { formatPageReport, pageCheckFailed } from '../src/main/agent/pageCheck'
// vi.mock below is hoisted above this import, so the module gets the stand-in.
import { checkPageInWindow } from '../src/main/project/pageWindow'

const fake = vi.hoisted(() => ({
  /** What loadURL and executeJavaScript return for the next window. */
  load: (_url: string): Promise<void> => Promise.resolve(),
  script: (): Promise<unknown> => Promise.resolve({ title: 'My app', text: 'Hello', controls: [], visuals: 0 }),
  /** The page's answer to finding a step's control, and to doing the step. */
  collect: (): Promise<unknown> => Promise.resolve({ controls: [], css: { valid: false, items: [] } }),
  act: (): Promise<unknown> => Promise.resolve({ ok: true, notes: [] }),
  clear: (): Promise<void> => Promise.resolve(),
  onReload: (_wc: EventEmitter): void => undefined,
  debuggerFails: false,
  windowThrows: false,
  /** Addresses loadURL was called with. */
  loads: [] as string[],
  windows: [] as { destroyed: boolean }[],
  /** webRequest calls: 'onBeforeRequest:set' (a handler) or 'onBeforeRequest:cleared' (null), and so on. */
  handlers: [] as string[],
  /** DevTools protocol commands sent, and the protocol's message listener. */
  commands: [] as { method: string; params?: unknown }[],
  dbgListener: null as null | ((e: unknown, method: string, params: unknown) => void),
  ses: null as null | EventEmitter
}))

vi.mock('electron', async () => {
  const { EventEmitter } = await import('node:events')
  class WebContents extends EventEmitter {
    debugger = {
      attach: (): void => {
        if (fake.debuggerFails) throw new Error('Another debugger is already attached')
      },
      on: (_event: string, listener: (e: unknown, method: string, params: unknown) => void): void => {
        fake.dbgListener = listener
      },
      sendCommand: async (method: string, params?: unknown): Promise<unknown> => (fake.commands.push({ method, params }), {}),
      isAttached: (): boolean => !fake.debuggerFails,
      detach: (): void => undefined
    }
    setAudioMuted(): void {}
    setWebRTCIPHandlingPolicy(): void {}
    setWindowOpenHandler(): void {}
    isLoading(): boolean {
      return false
    }
    reload(): void {
      fake.onReload(this)
    }
    executeJavaScript(code: string): Promise<unknown> {
      // The snapshot, finding a control and doing a step are the page's answers; nothing else is asked.
      if (code.includes('controls, visuals')) return fake.script()
      if (code.includes('__rulzControls = els')) return fake.collect()
      if (code.includes("'unknown step'")) return fake.act()
      return Promise.resolve(undefined)
    }
  }
  class BrowserWindow {
    webContents = new WebContents()
    destroyed = false
    constructor() {
      if (fake.windowThrows) throw new Error('no window today')
      fake.windows.push(this)
    }
    loadURL(url: string): Promise<void> {
      fake.loads.push(url)
      return fake.load(url)
    }
    isDestroyed(): boolean {
      return this.destroyed
    }
    destroy(): void {
      this.destroyed = true
    }
  }
  const record =
    (name: string) =>
    (...args: unknown[]): void => {
      fake.handlers.push(`${name}:${args.at(-1) === null ? 'cleared' : 'set'}`)
    }
  const ses = Object.assign(new EventEmitter(), {
    clearStorageData: () => fake.clear(),
    clearCache: async () => undefined,
    setPermissionRequestHandler: () => undefined,
    webRequest: { onBeforeRequest: record('onBeforeRequest'), onCompleted: record('onCompleted'), onErrorOccurred: record('onErrorOccurred') }
  })
  fake.ses = ses
  return { BrowserWindow, session: { fromPartition: () => ses } }
})

const target = { url: 'http://localhost:5173/', allowedPrefix: 'http://localhost:5173' }
const never = <T>(): Promise<T> => new Promise<T>(() => undefined)

async function timed<T>(p: Promise<T>): Promise<{ value: T; ms: number }> {
  const t = performance.now()
  const value = await p
  return { value, ms: performance.now() - t }
}

describe('check_page window', () => {
  beforeEach(() => {
    fake.windows.length = 0
    fake.handlers.length = 0
    fake.loads.length = 0
    fake.commands.length = 0
    fake.dbgListener = null
    fake.load = () => Promise.resolve()
    fake.script = () => Promise.resolve({ title: 'My app', text: 'Hello', controls: [], visuals: 0 })
    fake.collect = () => Promise.resolve({ controls: [], css: { valid: false, items: [] } })
    fake.act = () => Promise.resolve({ ok: true, notes: [] })
    fake.clear = () => Promise.resolve()
    fake.onReload = () => undefined
    fake.debuggerFails = false
    fake.windowThrows = false
  })

  const cleared = ['onBeforeRequest:cleared', 'onCompleted:cleared', 'onErrorOccurred:cleared']
  const allTakenDown = (): void => {
    expect(fake.handlers.filter((h) => h.endsWith(':cleared')).sort()).toEqual(cleared.sort())
    expect(fake.ses!.listenerCount('will-download')).toBe(0)
  }

  it('reads the page when nothing stops it', async () => {
    const report = await checkPageInWindow(target, 0, new AbortController().signal)
    expect(report).toMatchObject({ title: 'My app', text: 'Hello' })
    expect(fake.windows[0].destroyed).toBe(true)
  })

  it('stops at once while the page is still loading', async () => {
    // The blank page the window starts with loads; the app's page never does.
    fake.load = (url) => (url === 'about:blank' ? Promise.resolve() : never())
    const stop = new AbortController()
    setTimeout(() => stop.abort(), 50)
    const { value, ms } = await timed(checkPageInWindow(target, 2000, stop.signal))
    expect(ms).toBeLessThan(1000)
    expect(value.crashed).toBeUndefined()
    expect(fake.loads).toEqual(['about:blank', target.url])
    expect(fake.windows[0].destroyed).toBe(true)
  })

  it('stops at once while waiting for the page to answer', async () => {
    fake.script = never
    const stop = new AbortController()
    setTimeout(() => stop.abort(), 50)
    const { value, ms } = await timed(checkPageInWindow(target, 0, stop.signal))
    expect(ms).toBeLessThan(1000)
    expect(value.crashed).toBeUndefined()
    expect(fake.windows[0].destroyed).toBe(true)
  })

  it('stops during the wait before reading the page, without reading it', async () => {
    let asked = false
    fake.script = () => ((asked = true), Promise.resolve({ title: 'x', text: '', controls: [], visuals: 0 }))
    const stop = new AbortController()
    setTimeout(() => stop.abort(), 50)
    const { ms } = await timed(checkPageInWindow(target, 5000, stop.signal))
    expect(ms).toBeLessThan(1000)
    expect(asked).toBe(false)
    expect(fake.windows[0].destroyed).toBe(true)
  })

  it('returns at once when already stopped', async () => {
    fake.load = never
    const stop = new AbortController()
    stop.abort()
    const { ms } = await timed(checkPageInWindow(target, 2000, stop.signal))
    expect(ms).toBeLessThan(500)
    // Nothing was set up at all.
    expect(fake.windows).toEqual([])
    expect(fake.handlers).toEqual([])
  })

  it('removes its request filters and download guard after the check', async () => {
    await checkPageInWindow(target, 0, new AbortController().signal)
    expect(fake.handlers.filter((h) => h.endsWith(':set')).sort()).toEqual(['onBeforeRequest:set', 'onCompleted:set', 'onErrorOccurred:set'])
    allTakenDown()
  })

  it('takes everything down again when setting up the window throws', async () => {
    fake.windowThrows = true
    await expect(checkPageInWindow(target, 0, new AbortController().signal, [{ do: 'wait', seconds: 0 }])).rejects.toThrow('no window today')
    allTakenDown()
  })

  it('stops at once while a step is waiting', async () => {
    const stop = new AbortController()
    setTimeout(() => stop.abort(), 100)
    const { value, ms } = await timed(checkPageInWindow(target, 0, stop.signal, [{ do: 'wait', seconds: 8 }, { do: 'reload' }]))
    expect(ms).toBeLessThan(1500)
    expect(value.steps?.map((s) => s.status)).toEqual(['not run', 'not run'])
    expect(fake.windows[0].destroyed).toBe(true)
    allTakenDown()
  })

  it('runs a wait step and reports what changed after it', async () => {
    let n = 0
    fake.script = () => Promise.resolve({ title: 'Shop', text: n++ === 0 ? 'Cart: 0' : 'Cart: 1', controls: [], visuals: 0 })
    const report = await checkPageInWindow(target, 0, new AbortController().signal, [{ do: 'wait', seconds: 0 }])
    expect(report.steps).toEqual([{ action: { do: 'wait', seconds: 0 }, status: 'done' }])
    expect(report.changes).toEqual({ appeared: ['Cart: 1'], disappeared: ['Cart: 0'] })
    expect(report.text).toBe('Cart: 1')
  })

  describe('the time limit', () => {
    it('fails the step that was running, and the check', async () => {
      const { value, ms } = await timed(checkPageInWindow(target, 0, new AbortController().signal, [{ do: 'wait', seconds: 8 }, { do: 'reload' }], { limitMs: 300 }))
      expect(ms).toBeLessThan(1500)
      expect(value.steps?.map((s) => [s.status, s.error])).toEqual([
        ['failed', 'the check took more than 0.3 seconds, so it was ended'],
        ['not run', undefined]
      ])
      expect(pageCheckFailed(value)).toBe(true)
      allTakenDown()
    })

    it('counts the load, and says so', async () => {
      fake.load = (url) => (url === 'about:blank' ? Promise.resolve() : never())
      const { value, ms } = await timed(checkPageInWindow(target, 0, new AbortController().signal, [], { limitMs: 300 }))
      expect(ms).toBeLessThan(1500)
      expect(value.crashed).toBe('the check took more than 0.3 seconds, so it was ended (the page had not finished loading).')
      expect(pageCheckFailed(value)).toBe(true)
      expect(formatPageReport(value)).toContain('Problem: the check took more than 0.3 seconds')
    })

    it('counts clearing the saved data before the window opens', async () => {
      fake.clear = never
      const { value, ms } = await timed(checkPageInWindow(target, 0, new AbortController().signal, [{ do: 'click', target: 'Go' }], { limitMs: 300 }))
      expect(ms).toBeLessThan(1500)
      expect(value.crashed).toMatch(/^the check took more than 0\.3 seconds/)
      expect(value.steps?.[0].status).toBe('not run')
      expect(pageCheckFailed(value)).toBe(true)
      expect(fake.windows).toEqual([])
    })
  })

  it('fails the step whose reload did not load, and keeps the rest of the report', async () => {
    fake.onReload = (wc) => {
      wc.emit('did-fail-load', {}, -105, 'ERR_NAME_NOT_RESOLVED', target.url, true)
      wc.emit('did-stop-loading')
    }
    const report = await checkPageInWindow(target, 0, new AbortController().signal, [{ do: 'reload' }, { do: 'wait', seconds: 0 }])
    expect(report.loadError).toBeUndefined()
    expect(report.steps?.map((s) => [s.status, s.error])).toEqual([
      ['failed', `the page did not load: ERR_NAME_NOT_RESOLVED (${target.url})`],
      ['not run', undefined]
    ])
    const text = formatPageReport(report)
    expect(text).not.toContain('None of the steps were run')
    expect(text).toContain('Hello')
  })

  it("reports a step's script error as that error, not as a stuck page", async () => {
    fake.collect = () => Promise.resolve({ controls: [{ kind: 'button', shown: 'Go', names: ['Go'], near: '', visible: true }], css: { valid: false, items: [] } })
    fake.act = () => Promise.reject(new Error('el.focus is not a function'))
    const report = await checkPageInWindow(target, 0, new AbortController().signal, [{ do: 'click', target: 'Go' }])
    expect(report.steps?.[0]).toMatchObject({ status: 'failed', error: "the step's script failed in the page: el.focus is not a function" })
  })

  it('does not open the page when pop-ups could reach the screen (no DevTools protocol)', async () => {
    fake.debuggerFails = true
    const withSteps = await checkPageInWindow(target, 0, new AbortController().signal, [{ do: 'click', target: 'Go' }])
    expect(withSteps.crashed).toMatch(/^check_page could not set up its window to answer pop-ups .*Another debugger is already attached/)
    expect(withSteps.steps?.[0].status).toBe('not run')
    expect(fake.loads).toEqual(['about:blank'])
    expect(pageCheckFailed(withSteps)).toBe(true)
    allTakenDown()
    fake.handlers.length = 0
    const look = await checkPageInWindow(target, 0, new AbortController().signal)
    expect(look.crashed).toMatch(/^check_page could not set up its window/)
    allTakenDown()
  })

  it('answers a real pop-up through the DevTools protocol, in any frame', async () => {
    fake.load = async (url) => {
      if (url !== 'about:blank') fake.dbgListener?.({}, 'Page.javascriptDialogOpening', { type: 'prompt', message: 'Your name?', defaultPrompt: 'Sam' })
    }
    const report = await checkPageInWindow(target, 0, new AbortController().signal)
    expect(report.popups).toEqual([{ kind: 'prompt', message: 'Your name?', answer: 'Sam' }])
    expect(fake.commands).toContainEqual({ method: 'Page.handleJavaScriptDialog', params: { accept: true, promptText: 'Sam' } })
    expect(fake.commands.map((c) => c.method).slice(0, 2)).toEqual(['Page.enable', 'Page.addScriptToEvaluateOnNewDocument'])
  })
})
