// The preview window with a stand-in for Electron: what needs hardware, a certificate or a taskbar to see for real.
// What pages can and can't do is tested in a real window (tests/e2e/preview-window.e2e.ts).
import { EventEmitter } from 'node:events'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, beforeEach, describe, expect, it, vi } from 'vitest'
// vi.mock below is hoisted above this import, so the module gets the stand-in.
import { PreviewWindow, registerPreviewScheme, type PreviewDeps, type PreviewState } from '../src/main/project/previewWindow'

const fake = vi.hoisted(() => ({
  sessions: new Map<string, { emitter: import('node:events').EventEmitter; handlers: Record<string, (...a: unknown[]) => unknown> }>(),
  windows: [] as { calls: string[]; closes: boolean; destroyed: boolean; options: Electron.BrowserWindowConstructorOptions; webContents: import('node:events').EventEmitter & { answers: boolean; loads: string[] } }[],
  /** The next window's guard with this name throws. */
  breaks: '',
  /** Whether win.close() closes, or the page never answers. */
  closes: true,
  /** Seconds of processor time the page has used. */
  cpu: (): number => 0
}))

vi.mock('electron', async () => {
  const { EventEmitter } = await import('node:events')
  class WebContents extends EventEmitter {
    loads: string[] = []
    answers = true
    openHandler: unknown
    debugger = { attach: (): void => undefined, sendCommand: async (): Promise<void> => undefined }
    navigationHistory = { clear: (): void => undefined }
    mainFrame = { framesInSubtree: [{ osProcessId: 7 }], executeJavaScript: (): Promise<unknown> => (this.answers ? Promise.resolve(1) : new Promise(() => undefined)) }
    loadURL = async (url: string): Promise<void> => void this.loads.push(url)
    setWebRTCIPHandlingPolicy(p: string): void {
      if (fake.breaks === 'webrtc') throw new Error('not here')
      this.policy = p
    }
    policy = ''
    setAudioMuted(): void {}
    setWindowOpenHandler(h: unknown): void {
      if (fake.breaks === 'windows') throw new Error('not here')
      this.openHandler = h
    }
    isCrashed = (): boolean => false
    isDestroyed = (): boolean => false
    forcefullyCrashRenderer(): void {
      this.answers = true
      this.emit('render-process-gone', {}, { reason: 'killed' })
    }
  }
  class BrowserWindow extends EventEmitter {
    webContents = new WebContents()
    calls: string[] = []
    destroyed = false
    closes = fake.closes
    visible = false
    minimized = false
    constructor(readonly options: unknown) {
      super()
      fake.windows.push(this as never)
    }
    loadURL(url: string): Promise<void> {
      this.webContents.loads.push(url)
      setTimeout(() => {
        this.webContents.emit('did-navigate', {}, url, 200)
        this.webContents.emit('did-stop-loading')
      }, 1)
      return Promise.resolve()
    }
    setMenu(): void {}
    getTitle = (): string => ''
    setTitle(): void {}
    isDestroyed = (): boolean => this.destroyed
    isVisible = (): boolean => this.visible
    isMinimized = (): boolean => this.minimized
    show(): void {
      this.calls.push('show')
      this.visible = true
    }
    focus = (): number => this.calls.push('focus')
    restore(): void {
      this.calls.push('restore')
      this.minimized = false
    }
    minimize(): void {
      this.calls.push('minimize')
      this.minimized = true
    }
    close(): void {
      this.calls.push('close')
      this.emit('close', {})
      if (this.closes) setTimeout(() => this.destroy(), 5)
    }
    destroy(): void {
      if (this.destroyed) return
      this.destroyed = true
      this.emit('closed')
    }
  }
  const fromPartition = (name: string): unknown => {
    const handlers: Record<string, (...a: unknown[]) => unknown> = {}
    const emitter = new EventEmitter()
    const set = (key: string) => (...args: unknown[]): void => {
      if (fake.breaks === key) throw new Error('not here')
      handlers[key] = args.at(-1) as never
    }
    fake.sessions.set(name, { emitter, handlers })
    return Object.assign(emitter, {
      webRequest: { onBeforeRequest: set('onBeforeRequest'), onBeforeSendHeaders: set('onBeforeSendHeaders'), onCompleted: set('onCompleted'), onErrorOccurred: set('onErrorOccurred') },
      protocol: { isProtocolHandled: () => false, handle: set('handle'), unhandle: () => undefined },
      setPermissionRequestHandler: set('request'),
      setPermissionCheckHandler: set('check'),
      setDevicePermissionHandler: set('device'),
      setDisplayMediaRequestHandler: set('screen'),
      setBluetoothPairingHandler: set('pairing'),
      setSpellCheckerEnabled: () => undefined,
      clearCache: () => Promise.resolve(),
      flushStorageData: () => undefined
    })
  }
  return { app: { getAppMetrics: () => [{ pid: 7, cpu: { cumulativeCPUUsage: fake.cpu() } }] }, BrowserWindow, session: { fromPartition }, protocol: { registerSchemesAsPrivileged: () => undefined } }
})

const root = mkdtempSync(join(tmpdir(), 'rulz-preview-window-'))
writeFileSync(join(root, 'index.html'), '<h1>x</h1>')
afterAll(() => rmSync(root, { recursive: true, force: true }))

const page = { kind: 'file', rel: 'index.html' } as const
let key = 0
const states: PreviewState[] = []
const make = (deps: Partial<PreviewDeps> = {}): PreviewWindow =>
  new PreviewWindow({ root, projectName: 'Shop', projectKey: `p${++key}`, openExternal: () => undefined, onState: (s) => void states.push(s), background: () => false, ...deps })
const last = (): (typeof fake.windows)[number] => fake.windows.at(-1)!
const ses = (): { emitter: EventEmitter; handlers: Record<string, (...a: unknown[]) => unknown> } => [...fake.sessions.values()].at(-1)!

beforeEach(() => {
  fake.windows.length = 0
  fake.breaks = ''
  fake.closes = true
  fake.cpu = () => 0
  states.length = 0
})

it('opens no file of the project when its address was not registered at the start', async () => {
  await expect(make().open(page)).rejects.toThrow(/could not be opened safely \(its address was not registered/)
  expect(fake.windows).toHaveLength(0)
  registerPreviewScheme()
})

describe('guards', () => {
  it.each(['onBeforeRequest', 'onBeforeSendHeaders', 'handle', 'request', 'check', 'device', 'screen', 'pairing', 'webrtc', 'windows'])('opens no page when "%s" can not be put on', async (name) => {
    fake.breaks = name
    const p = make()
    await expect(p.open(page)).rejects.toThrow('The preview could not be opened safely (not here), so the page was not opened. You can open it in your browser instead.')
    expect(fake.windows.every((w) => w.destroyed && w.webContents.loads.length === 0)).toBe(true)
    expect(p.isOpen).toBe(false)
    // It can still work the next time.
    fake.breaks = ''
    await p.open(page)
    expect(p.isOpen).toBe(true)
    await p.close()
  })

  it('refuses every permission, device and screen', async () => {
    const p = make()
    await p.open(page)
    const { handlers, emitter } = ses()
    const answer = (...args: unknown[]): unknown => {
      const cb = vi.fn()
      handlers.request({}, args[0], cb, { requestingUrl: 'rulz-preview://app/' })
      return cb.mock.calls[0][0]
    }
    for (const name of ['media', 'geolocation', 'notifications', 'midiSysex', 'hid', 'serial', 'usb', 'display-capture', 'clipboard-read', 'fileSystem', 'fullscreen', 'pointerLock', 'openExternal', 'local-network-access', 'something new', 'clipboard-sanitized-write']) {
      expect(answer(name), name).toBe(false)
      expect(handlers.check({}, name, 'rulz-preview://app/', {}), name).toBe(false)
    }
    // A click allows copying to the clipboard, for the app's own page only.
    last().webContents.emit('input-event', {}, { type: 'mouseUp' })
    expect(answer('clipboard-sanitized-write')).toBe(true)
    expect(handlers.check({}, 'clipboard-sanitized-write', 'https://example.com', {})).toBe(false)
    expect(answer('clipboard-read')).toBe(false)

    expect(handlers.device({})).toBe(false)
    const screen = vi.fn()
    handlers.screen({}, screen)
    expect(screen).toHaveBeenCalledWith(null)
    const pairing = vi.fn()
    handlers.pairing({}, pairing)
    expect(pairing).toHaveBeenCalledWith({ confirmed: false })
    for (const [event, args, chosen] of [['select-hid-device', [{}], []], ['select-usb-device', [{}], []], ['select-serial-port', [[], {}], ['']], ['file-system-access-restricted', [{}], ['deny']]] as const) {
      const e = { preventDefault: vi.fn() }
      const cb = vi.fn()
      emitter.emit(event, e, ...args, cb)
      expect(e.preventDefault, event).toHaveBeenCalled()
      expect(cb.mock.calls, event).toEqual([chosen])
    }
    await p.close()
  })

  it('refuses sign-ins, bad certificates, certificates of the owner, and Bluetooth', async () => {
    const p = make()
    await p.open(page)
    const wc = last().webContents
    for (const [event, args, given] of [['login', [{}, {}], []], ['certificate-error', ['u', 'e', {}], [false]], ['select-client-certificate', ['u', [{ subject: 'me' }]], []], ['select-bluetooth-device', [[{ deviceId: '1' }]], ['']]] as const) {
      const e = { preventDefault: vi.fn() }
      const cb = vi.fn()
      wc.emit(event, e, ...args, cb)
      expect(e.preventDefault, event).toHaveBeenCalled()
      expect(cb.mock.calls, event).toEqual([given])
    }
    for (const event of ['will-attach-webview', 'will-prevent-unload', 'content-bounds-updated']) {
      const e = { preventDefault: vi.fn() }
      wc.emit(event, e)
      expect(e.preventDefault, event).toHaveBeenCalled()
    }
    await p.close()
  })

  it('gives a request without its own mark no file once a frame from the internet was there', async () => {
    const p = make()
    await p.open(page)
    const { handlers } = ses()
    const headers = (url: string): Record<string, string> => {
      const cb = vi.fn()
      handlers.onBeforeSendHeaders({ url, requestHeaders: { a: 'b' } }, cb)
      return (cb.mock.calls[0][0] as { requestHeaders: Record<string, string> }).requestHeaders
    }
    const get = async (h: Record<string, string>): Promise<number> => ((await handlers.handle({ url: 'rulz-preview://app/index.html', method: 'HEAD', headers: new Headers(h) })) as Response).status
    const mark = headers('rulz-preview://app/index.html')
    // The mark stays here.
    expect(headers('https://example.com/')).toEqual({ a: 'b' })
    expect([await get(mark), await get({})]).toEqual([200, 200])
    last().webContents.emit('did-start-navigation', { url: 'https://example.com/', isMainFrame: false })
    expect([await get(mark), await get({}), await get({ 'x-rulz-preview': 'x' })]).toEqual([200, 403, 403])
    await p.open(page)
    expect(await get({})).toBe(403)
    await p.close()
    await p.open(page)
    expect(await get({})).toBe(200)
    await p.close()
  })

  it('refuses every request once the window is closed: a worker may still run', async () => {
    const p = make()
    await p.open(page)
    const asks = (url: string): unknown => {
      const cb = vi.fn()
      ses().handlers.onBeforeRequest({ url, resourceType: 'image', initiatorOrigin: 'rulz-preview://app' }, cb)
      return (cb.mock.calls[0][0] as { cancel: boolean }).cancel
    }
    expect(asks('https://example.com/')).toBe(false)
    expect(asks('file:///x')).toBe(true)
    await p.close()
    expect(asks('https://example.com/')).toBe(true)
    expect(asks('rulz-preview://app/index.html')).toBe(true)
    expect(((await ses().handlers.handle({ url: 'rulz-preview://app/index.html', method: 'GET', headers: new Headers() })) as Response).status).toBe(403)
  })
})

describe('the window', () => {
  it('comes to the front when opened, and again when opened again', async () => {
    const p = make()
    await p.open(page)
    expect(last().calls).toEqual(['show', 'focus'])
    ;(last() as unknown as { minimized: boolean }).minimized = true
    await p.open(page)
    expect(fake.windows).toHaveLength(1)
    expect(last().calls).toEqual(['show', 'focus', 'restore', 'show', 'focus'])
    await p.close()
  })

  it('stays on the taskbar in background mode', async () => {
    const p = make({ background: () => true })
    await p.open(page)
    await p.open(page)
    expect(last().calls).toEqual(['minimize'])
    await p.close()
  })

  it('closes a page that never answers, also from its X, and tells it once', async () => {
    fake.closes = false
    for (const how of ['close', 'x']) {
      const p = make()
      await p.open(page)
      const w = last()
      const t = Date.now()
      const done = how === 'x' ? (w.webContents.emit('x'), (w as unknown as EventEmitter).emit('close', {}), new Promise<void>((r) => (w as unknown as EventEmitter).once('closed', () => setImmediate(r)))) : p.close()
      expect(p.isOpen).toBe(false)
      await Promise.all([done, p.close()])
      expect(w.destroyed).toBe(true)
      expect(Date.now() - t).toBeLessThan(2000)
      expect(states.at(-1)).toMatchObject({ open: false, loading: false })
    }
  })

  it('opened for the same project by a new session waits until the old window is gone', async () => {
    const first = make({ projectKey: 'same' })
    await first.open(page)
    const second = make({ projectKey: 'same' })
    await second.open(page)
    expect([first.isOpen, second.isOpen]).toEqual([false, true])
    expect(fake.windows.map((w) => w.destroyed)).toEqual([true, false])
    await second.close()
  })

  it('ends a page that leaves this process no time, but not one that is idle or busy with itself', async () => {
    const block = (ms: number): void => {
      const end = Date.now() + ms
      while (Date.now() < end);
    }
    const starve = async (ms: number): Promise<string | undefined> => {
      const p = make()
      await p.open(page)
      for (let i = 0; i < 3; i++) {
        block(ms)
        await new Promise((r) => setTimeout(r, 0))
      }
      await new Promise((r) => setTimeout(r, 20))
      const { problem } = p.state()
      await p.close()
      return problem
    }
    // This app was busy itself.
    expect(await starve(1300)).toBeUndefined()
    fake.cpu = () => Date.now() / 1000
    expect(await starve(1300)).toMatch(/kept the preview busy without end/)
    // Late, but nothing piles up: a busy computer.
    expect(await starve(500)).toBeUndefined()
    // A game that uses its own process fully.
    const p = make()
    await p.open(page)
    await new Promise((r) => setTimeout(r, 1200))
    expect(p.state().problem).toBeUndefined()
    await p.close()
  })

  it('ends a page that is stuck before it loads another', async () => {
    const p = make()
    await p.open(page)
    last().webContents.answers = false
    await p.open(page)
    expect(last().webContents.answers).toBe(true)
    // Ended by us: not told as a crash.
    expect(p.state().problem).toBeUndefined()
    await p.close()
  })
})
