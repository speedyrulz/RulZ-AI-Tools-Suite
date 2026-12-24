// check_page's hidden window with a stand-in for Electron: Stop must end the check at once, the time
// limit must end it with a failed report, and whatever it set up must be taken down again.
import type { EventEmitter } from 'node:events'
import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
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
  clearCache: (): Promise<void> => Promise.resolve(),
  onReload: (_wc: EventEmitter): void => undefined,
  debuggerFails: false,
  windowThrows: false,
  /** Addresses loadURL was called with. */
  loads: [] as string[],
  windows: [] as { destroyed: boolean }[],
  /** The options each window was made with, and what capturePage gives. */
  windowOptions: [] as Record<string, unknown>[],
  sizes: [] as (string | number)[][],
  capture: (): Promise<unknown> => Promise.reject(new Error('not asked for')),
  /** Each clearCache call: whether a window was open then. */
  cacheClears: [] as boolean[],
  /** webRequest calls: 'onBeforeRequest:set' (a handler) or 'onBeforeRequest:cleared' (null), and so on. */
  handlers: [] as string[],
  /** DevTools protocol commands sent, and the protocol's message listener. */
  commands: [] as { method: string; params?: unknown; sessionId?: string }[],
  dbgListener: null as null | ((e: unknown, method: string, params: unknown) => void),
  ses: null as null | EventEmitter,
  /** Another tool has the window's debugger; how often this check detached one. */
  foreignDebugger: false,
  detaches: 0,
  /** The request filter now on the partition, and whether installing onCompleted throws. */
  beforeRequest: null as null | ((d: unknown, cb: (r: unknown) => void) => void),
  completedThrows: false,
  /** The addresses each request filter was put on for. */
  filterUrls: [] as string[][]
}))

vi.mock('electron', async () => {
  const { EventEmitter } = await import('node:events')
  class WebContents extends EventEmitter {
    attached = false
    debugger = {
      attach: (): void => {
        if (fake.debuggerFails || fake.foreignDebugger) throw new Error('Another debugger is already attached')
        this.attached = true
      },
      on: (_event: string, listener: (e: unknown, method: string, params: unknown) => void): void => {
        fake.dbgListener = listener
      },
      sendCommand: async (method: string, params?: unknown, sessionId?: string): Promise<unknown> => (fake.commands.push({ method, params, ...(sessionId ? { sessionId } : {}) }), {}),
      isAttached: (): boolean => this.attached || fake.foreignDebugger,
      detach: (): void => {
        fake.detaches++
        this.attached = false
      }
    }
    setAudioMuted(): void {}
    setWebRTCIPHandlingPolicy(): void {}
    setWindowOpenHandler(): void {}
    isLoading(): boolean {
      return false
    }
    capturePage(): Promise<unknown> {
      return fake.capture()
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
    constructor(options: Record<string, unknown>) {
      if (fake.windowThrows) throw new Error('no window today')
      fake.windowOptions.push(options)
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
    setMaximumSize(...size: number[]): void {
      fake.sizes.push(['maximum', ...size])
    }
    setContentSize(...size: number[]): void {
      fake.sizes.push(['page', ...size])
    }
  }
  const record =
    (name: string) =>
    (...args: unknown[]): void => {
      const handler = args.at(-1)
      if (name === 'onCompleted' && handler !== null && fake.completedThrows) throw new Error('webRequest is busy')
      fake.handlers.push(`${name}:${handler === null ? 'cleared' : 'set'}`)
      if (name === 'onBeforeRequest') fake.filterUrls.push((args[0] as { urls: string[] }).urls)
      if (name === 'onBeforeRequest') fake.beforeRequest = handler as typeof fake.beforeRequest
    }
  const ses = Object.assign(new EventEmitter(), {
    clearStorageData: () => fake.clear(),
    clearCache: () => {
      fake.cacheClears.push(fake.windows.some((w) => !w.destroyed))
      return fake.clearCache()
    },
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
    fake.windowOptions.length = 0
    fake.sizes.length = 0
    fake.capture = () => Promise.reject(new Error('not asked for'))
    fake.handlers.length = 0
    fake.loads.length = 0
    fake.cacheClears.length = 0
    fake.commands.length = 0
    fake.dbgListener = null
    fake.load = () => Promise.resolve()
    fake.script = () => Promise.resolve({ title: 'My app', text: 'Hello', controls: [], visuals: 0 })
    fake.collect = () => Promise.resolve({ controls: [], css: { valid: false, items: [] } })
    fake.act = () => Promise.resolve({ ok: true, notes: [] })
    fake.clear = () => Promise.resolve()
    fake.clearCache = () => Promise.resolve()
    fake.onReload = () => undefined
    fake.debuggerFails = false
    fake.windowThrows = false
    fake.foreignDebugger = false
    fake.detaches = 0
    fake.beforeRequest = null
    fake.completedThrows = false
    fake.filterUrls.length = 0
  })

  /** What the request filter on the partition says to a request. */
  const verdict = (url: string, method = 'GET', resourceType = 'xhr'): unknown => {
    let answer: unknown
    fake.beforeRequest!({ url, method, resourceType }, (r) => (answer = r))
    return answer
  }
  /** The check's own handlers are gone, and the closed request filter is left in place of its filter. */
  const allTakenDown = (): void => {
    expect(fake.handlers.filter((h) => h.endsWith(':cleared')).sort()).toEqual(['onCompleted:cleared', 'onErrorOccurred:cleared'])
    expect(fake.handlers.filter((h) => h.startsWith('onBeforeRequest')).at(-1)).toBe('onBeforeRequest:set')
    expect(verdict('https://tracker.example/collect', 'POST', 'other')).toEqual({ cancel: true })
    expect(fake.ses!.listenerCount('will-download')).toBe(0)
  }

  /** What capturePage gives: a small picture whose PNG and JPEG say which they are. */
  const captured = (alpha = 255) => ({
    isEmpty: () => false,
    getSize: () => ({ width: 2, height: 1 }),
    toPNG: () => Buffer.from('png'),
    toJPEG: () => Buffer.from('jpeg'),
    toBitmap: () => Buffer.from([1, 2, 3, alpha, 1, 2, 3, alpha])
  })

  it("keeps the agent's window at 1280x800; a size is the page's own, without the frame", async () => {
    await checkPageInWindow(target, 0, undefined, [{ do: 'wait', seconds: 0 }], { screenshot: true })
    expect(fake.windowOptions[0]).toMatchObject({ show: false, width: 1280, height: 800 })
    expect(fake.windowOptions[0]).not.toHaveProperty('useContentSize')
    expect(fake.sizes).toEqual([])
    await checkPageInWindow(target, 0, undefined, [], { size: { width: 390, height: 844 } })
    expect(fake.windowOptions[1]).toMatchObject({ show: false, width: 390, height: 844, useContentSize: true, webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false } })
    // The maximum first: without it Windows cuts the page off at the size of a small screen.
    expect(fake.sizes).toEqual([['maximum', 780, 1688], ['page', 390, 844]])
  })

  it("the agent's screenshot is a PNG when that is small enough, the phone's picture a JPEG (a PNG only with see-through parts)", async () => {
    fake.capture = async () => captured()
    expect((await checkPageInWindow(target, 0, undefined, [], { screenshot: true })).screenshot?.mime).toBe('image/png')
    expect((await checkPageInWindow(target, 0, undefined, [], { screenshot: 'jpeg' })).screenshot).toMatchObject({ mime: 'image/jpeg', bytes: Buffer.from('jpeg') })
    fake.capture = async () => captured(0)
    expect((await checkPageInWindow(target, 0, undefined, [], { screenshot: 'jpeg' })).screenshot?.mime).toBe('image/png')
    expect((await checkPageInWindow(target, 0, undefined)).screenshot).toBeUndefined()
  })

  it("a stopped phone picture waits for a clear still under way; a stopped check of the agent ends at once, as before", async () => {
    let cleared!: () => void
    fake.clear = () => new Promise<void>((r) => (cleared = r))
    const stop = new AbortController()
    let ended = false
    const picture = checkPageInWindow(target, 0, stop.signal, [], { screenshot: 'jpeg' }).then(() => (ended = true))
    stop.abort()
    await new Promise((r) => setTimeout(r, 50))
    expect(ended).toBe(false)
    cleared()
    await picture
    fake.clear = never
    const stopCheck = new AbortController()
    setTimeout(() => stopCheck.abort(), 20)
    const { ms } = await timed(checkPageInWindow(target, 0, stopCheck.signal, [], { screenshot: true }))
    expect(ms).toBeLessThan(1000)
  })

  it('asks which files a pictured page may load, whatever loads them, and keeps the web rules of a normal check', async () => {
    const page = { url: 'file:///C:/app/index.html', allowedPrefix: 'file:///C:/app/' }
    const ask = (url: string, resourceType: string, method = 'GET'): Promise<unknown> => new Promise((resolve) => fake.beforeRequest!({ url, method, resourceType }, resolve))
    const kinds = ['mainFrame', 'subFrame', 'stylesheet', 'script', 'image', 'font', 'object', 'xhr', 'media', 'other']
    let got: Record<string, unknown> = {}
    fake.load = async (url) => {
      if (url === 'about:blank') return
      got = { web: await ask('https://cdn.example/lib.js', 'script'), send: await ask('https://x.example/', 'xhr', 'POST'), frame: await ask('https://x.example/', 'subFrame'), local: await ask('http://localhost:1/pic.png', 'image') }
      for (const k of kinds) got[k] = [await ask('file:///C:/app/ok', k), await ask('file:///C:/app/.env', k), await ask('file:///C:/app/broken', k)]
    }
    const allowFile = async (url: string): Promise<boolean> => {
      if (url.endsWith('broken')) throw new Error('the disk is gone')
      return url.endsWith('ok')
    }
    const web = { web: {}, send: { cancel: true }, frame: { cancel: true }, local: {} }
    const report = await checkPageInWindow(page, 0, undefined, [], { allowFile })
    expect(got).toEqual({ ...web, ...Object.fromEntries(kinds.map((k) => [k, [{}, { cancel: true }, { cancel: true }]])) })
    expect(report.blocked).toContainEqual({ kind: 'request', url: 'file:///C:/app/.env', method: 'GET', step: undefined })
    // ftp is looked at only when files are limited: an ordinary check stays as it was.
    expect(fake.filterUrls).toEqual([expect.arrayContaining(['file:///*', 'file://*/*', 'ftp://*/*']), expect.not.arrayContaining(['ftp://*/*'])])
    fake.filterUrls.length = 0
    await checkPageInWindow(page, 0, undefined)
    for (const urls of fake.filterUrls) expect(urls).toEqual(['http://*/*', 'https://*/*', 'ws://*/*', 'wss://*/*', 'file:///*', 'file://*/*'])
    expect(got).toMatchObject(web)
  })

  it('a file page whose files are limited runs no workers (they load past the filter); every other page is left as it was', async () => {
    const page = { url: 'file:///C:/app/index.html', allowedPrefix: 'file:///C:/app/' }
    const allowFile = async (): Promise<boolean> => true
    const hold = { autoAttach: true, waitForDebuggerOnStart: true, flatten: true }
    fake.load = async (url) => {
      if (url === 'about:blank') return
      for (const type of ['worker', 'shared_worker', 'iframe']) fake.dbgListener?.({}, 'Target.attachedToTarget', { sessionId: `s-${type}`, targetInfo: { type }, waitingForDebugger: true })
    }
    await checkPageInWindow(page, 0, undefined, [], { allowFile })
    expect(fake.commands.filter((c) => /^(Target|Runtime)\./.test(c.method))).toEqual([
      { method: 'Target.setAutoAttach', params: hold },
      { method: 'Target.setAutoAttach', params: hold, sessionId: 's-iframe' },
      { method: 'Runtime.runIfWaitingForDebugger', params: {}, sessionId: 's-iframe' }
    ])
    expect(fake.windowOptions[0]).toMatchObject({ webPreferences: { disableBlinkFeatures: 'SharedWorker' } })
    // A coding practice page too.
    fake.commands.length = 0
    await checkPageInWindow({ ...page, practiceFolder: 'C:\\app' }, 0, undefined)
    expect(fake.commands).toContainEqual({ method: 'Target.setAutoAttach', params: hold })
    expect(fake.windowOptions[1]).toMatchObject({ webPreferences: { disableBlinkFeatures: 'SharedWorker' } })
    fake.load = () => Promise.resolve()
    fake.commands.length = 0
    await checkPageInWindow(target, 0, undefined, [], { allowFile })
    await checkPageInWindow(page, 0, undefined)
    expect(fake.commands.filter((c) => c.method === 'Target.setAutoAttach')).toEqual([])
    for (const o of fake.windowOptions.slice(2)) expect(o.webPreferences).toEqual({ partition: 'check-page', sandbox: true, contextIsolation: true, nodeIntegration: false, backgroundThrottling: false })
  })

  it('reads the page when nothing stops it', async () => {
    const report = await checkPageInWindow(target, 0, new AbortController().signal)
    expect(report).toMatchObject({ title: 'My app', text: 'Hello' })
    expect(fake.windows[0].destroyed).toBe(true)
  })

  it('empties the page cache before the check and again once its window is gone', async () => {
    await checkPageInWindow(target, 0, new AbortController().signal)
    expect(fake.cacheClears).toEqual([false, false])
  })

  it('storage and a cache that both never empty hold up the end of the check only once', async () => {
    const hangAfter = (): Promise<void> => (fake.windows.at(-1)?.destroyed ? never() : Promise.resolve())
    fake.clear = hangAfter
    fake.clearCache = hangAfter
    const { ms } = await timed(checkPageInWindow(target, 0, new AbortController().signal))
    expect(fake.cacheClears).toHaveLength(2)
    expect(ms).toBeGreaterThan(2500)
    expect(ms).toBeLessThan(5500)
    allTakenDown()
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
    // The check's own filter, then the closed one left in its place.
    expect(fake.handlers.filter((h) => h.endsWith(':set')).sort()).toEqual(['onBeforeRequest:set', 'onBeforeRequest:set', 'onCompleted:set', 'onErrorOccurred:set'])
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

  describe('between checks', () => {
    it('leaves a closed request filter: nothing can send to the internet, this computer still answers', async () => {
      await checkPageInWindow(target, 0, new AbortController().signal)
      allTakenDown()
      expect(verdict('https://tracker.example/collect', 'POST', 'other')).toEqual({ cancel: true })
      expect(verdict('https://tracker.example/collect?v=secret', 'GET', 'xhr')).toEqual({ cancel: true })
      expect(verdict('https://tracker.example/b', 'GET', 'ping')).toEqual({ cancel: true })
      expect(verdict('https://tracker.example/r', 'GET', 'cspReport')).toEqual({ cancel: true })
      expect(verdict('wss://tracker.example/socket', 'GET', 'webSocket')).toEqual({ cancel: true })
      expect(verdict('https://cdn.example/pic.png', 'GET', 'image')).toEqual({})
      expect(verdict('http://127.0.0.1:5000/save', 'POST', 'xhr')).toEqual({})
      expect(verdict('http://localhost:5173/api', 'GET', 'xhr')).toEqual({})
    })

    it('does not open the page when the saved data of the last check cannot be cleared', async () => {
      fake.clear = () => Promise.reject(new Error('the disk is busy'))
      const report = await checkPageInWindow(target, 0, new AbortController().signal, [{ do: 'click', target: 'Go' }])
      expect(report.crashed).toBe('check_page could not clear the saved data (and service workers) left by an earlier check (the disk is busy), so it did not open the page.')
      expect(report.steps?.[0].status).toBe('not run')
      expect(fake.windows).toEqual([])
      expect(pageCheckFailed(report)).toBe(true)
    })

    it('does not open the page when clearing takes too long', async () => {
      fake.clear = never
      const report = await checkPageInWindow(target, 0, new AbortController().signal)
      expect(report.crashed).toMatch(/^check_page could not clear the saved data .*\(it took more than 3 seconds\)/)
      expect(fake.windows).toEqual([])
    }, 10_000)
  })

  it('takes down only the request handlers it installed', async () => {
    fake.completedThrows = true
    await expect(checkPageInWindow(target, 0, new AbortController().signal)).rejects.toThrow('webRequest is busy')
    expect(fake.handlers).toEqual(['onBeforeRequest:set', 'onBeforeRequest:set'])
    expect(verdict('https://tracker.example/collect', 'POST', 'other')).toEqual({ cancel: true })
  })

  it('detaches only a debugger it attached itself', async () => {
    await checkPageInWindow(target, 0, new AbortController().signal)
    expect(fake.detaches).toBe(1)
    fake.foreignDebugger = true
    const report = await checkPageInWindow(target, 0, new AbortController().signal)
    expect(report.crashed).toMatch(/^check_page could not set up its window/)
    expect(fake.detaches).toBe(1)
  })

  it("takes a page script that fails with the words 'no answer' for a script error, not a stuck page", async () => {
    fake.collect = () => Promise.resolve({ controls: [{ kind: 'button', shown: 'Go', names: ['Go'], near: '', visible: true }], css: { valid: false, items: [] } })
    fake.act = () => Promise.reject(new Error('no answer'))
    const report = await checkPageInWindow(target, 0, new AbortController().signal, [{ do: 'click', target: 'Go' }])
    expect(report.steps?.[0]).toMatchObject({ status: 'failed', error: "the step's script failed in the page: no answer" })
  })
  it('a coding practice page loads nothing but its own folder\'s files; an ordinary page still loads pictures from this computer', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'rulz-practice-page-'))
    const folder = join(dir, 'task')
    const outside = join(dir, 'outside')
    mkdirSync(folder)
    mkdirSync(outside)
    writeFileSync(join(folder, 'index.html'), 'x')
    writeFileSync(join(outside, 'secret.html'), 'x')
    symlinkSync(outside, join(folder, 'out'), 'junction')
    const ask = (url: string, resourceType: string, method = 'GET'): Promise<unknown> =>
      new Promise((resolve) => fake.beforeRequest!({ url, method, resourceType }, resolve))
    const probe = async (): Promise<Record<string, unknown>> => ({
      frame: await ask('http://127.0.0.1:7860/', 'subFrame'),
      image: await ask('http://localhost:8080/pic.png', 'image'),
      fetchAtLoad: await ask('http://localhost:8080/api', 'xhr'),
      socket: await ask('ws://localhost:8080/', 'webSocket'),
      web: await ask('https://cdn.example/lib.js', 'script'),
      own: await ask(pathToFileURL(join(folder, 'index.html')).href, 'mainFrame'),
      ownMissing: await ask(pathToFileURL(join(folder, 'none.css')).href, 'stylesheet'),
      outsideFile: await ask(pathToFileURL(join(outside, 'secret.html')).href, 'subFrame'),
      throughLink: await ask(pathToFileURL(join(folder, 'out', 'secret.html')).href, 'subFrame')
    })
    let got: Record<string, unknown> = {}
    fake.load = async (url) => {
      if (url !== 'about:blank') got = await probe()
    }
    const page = { url: pathToFileURL(join(folder, 'index.html')).href, allowedPrefix: pathToFileURL(folder).href + '/' }
    const report = await checkPageInWindow({ ...page, practiceFolder: folder }, 0, new AbortController().signal)
    const cancel = { cancel: true }
    expect(got).toEqual({ frame: cancel, image: cancel, fetchAtLoad: cancel, socket: cancel, web: cancel, own: {}, ownMissing: {}, outsideFile: cancel, throughLink: cancel })
    expect(report.blocked?.map((b) => b.url)).toContain('http://127.0.0.1:7860/')
    // The same page as an ordinary check: pictures and loads from this computer still come (frames never did).
    await checkPageInWindow(page, 0, new AbortController().signal)
    expect(got).toMatchObject({ image: {}, fetchAtLoad: {}, web: {}, frame: cancel })
    rmSync(dir, { recursive: true, force: true })
  })
})
