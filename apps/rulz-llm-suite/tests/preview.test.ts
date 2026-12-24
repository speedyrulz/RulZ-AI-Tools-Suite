/// <reference lib="dom" />
// The preview of HTML and SVG blocks: its rules, the separate process it runs in, the app's side of it, and the button.
// What a page can really reach is not shown here but by preview-electron.test.ts and, in the real app, fixtures/preview-hostile.html.
import { spawnSync } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, relative, sep } from 'node:path'
import { PassThrough } from 'node:stream'
import { createElement, type ComponentType } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { PHONE_ADVENTURE_CHANNELS } from '@shared/adventure'
import { PHONE_GUIDED_CHANNELS } from '@shared/guided'
import { PHONE_WRITING_CHANNELS } from '@shared/phone'
import type { PreviewNews } from '@shared/preview'
import { CHECK_MS, PreviewHost, QUIET_CHECKS, START_CHECKS } from '../src/main/preview/host'
import { folderPrefix, HANG_TICKS, isOnline, LINK_GUARD, MAX_MEMORY_KB, MAX_PAGE_BYTES, mayLoad, packPage, PAGE_HEADERS, PageReader, PREVIEW_FLAG, previewArgs, previewEnv, previewFolderOf, saysBlocked, TICK_MS, WordReader } from '../src/main/preview/policy'

const APP = join(import.meta.dirname, '..')
/** Without the CRLF line endings a Windows checkout has. */
const source = (path: string): string => readFileSync(join(APP, 'src', path), 'utf8').replace(/\r\n/g, '\n')

describe('the rules', () => {
  it('has exactly this policy for the page', () => {
    expect(PAGE_HEADERS).toEqual({
      'content-type': 'text/html; charset=utf-8',
      'content-security-policy':
        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:; media-src data: blob:; connect-src 'none'; worker-src 'none'; frame-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; sandbox allow-scripts",
      'connection-allowlist': '();webrtc=block',
      'x-content-type-options': 'nosniff',
      'referrer-policy': 'no-referrer',
      'cache-control': 'no-store'
    })
  })

  it('loads the page and what is inside it, and nothing else', () => {
    const page = 'rulz-preview://abc/'
    expect(mayLoad(page, 'mainFrame', page)).toBe(true)
    expect(mayLoad('data:image/png;base64,AA', 'image', page)).toBe(true)
    expect(mayLoad('blob:null/1', 'media', page)).toBe(true)
    expect(mayLoad(page, 'subFrame', page)).toBe(false)
    for (const url of ['http://a.test/', 'https://a.test/', 'ws://a.test/', 'wss://a.test/', 'http://127.0.0.1:1234/v1/models', 'http://localhost/', 'http://[::1]/', 'file:///C:/a', 'rulz-preview://other/', 'rulz-preview://abc/x', 'ftp://a.test/', 'about:blank', '']) {
      expect(mayLoad(url, 'mainFrame', page), url).toBe(false)
    }
  })

  it('knows when the page wanted something from the internet', () => {
    for (const url of ['http://a.test/', 'HTTPS://a.test/', 'wss://a.test/']) expect(isOnline(url), url).toBe(true)
    for (const url of ['file:///a', 'rulz-preview://x/', 'data:,a']) expect(isOnline(url), url).toBe(false)
    // As Electron 44.9.3 words it.
    expect(saysBlocked('Loading the script \'https://cdn.test/a.js\' violates the following Content Security Policy directive: "script-src \'unsafe-inline\'". The action has been blocked.')).toBe(true)
    expect(saysBlocked("Creating a worker from 'blob:null/1' violates the following Content Security Policy directive: \"worker-src 'none'\".")).toBe(false)
    expect(saysBlocked('see https://a.test')).toBe(false)
    for (const start of ["Loading the image '", "Loading media from  '", "Connecting to '", "Fetching content from '", "Framing '"]) {
      expect(saysBlocked(`${start}http://a.test/x' violates the following Content Security Policy directive: "x".`), start).toBe(true)
    }
    // Loads nothing.
    expect(saysBlocked("Setting the document's base URI to 'http://a.test/' violates the following Content Security Policy directive: \"base-uri 'none'\". The action has been blocked.")).toBe(false)
  })

  it('also by an address without "https:", but not by one of the page\'s own', () => {
    const page = 'rulz-preview://abc/'
    const says = (url: string): boolean => saysBlocked(`Loading the script '${url}' violates the following Content Security Policy directive: "script-src 'unsafe-inline'".`, page)
    for (const url of ['rulz-preview://cdn.test/x.js', 'https://cdn.test/x.js']) expect([isOnline(url, page), says(url)], url).toEqual([true, true])
    for (const url of ['rulz-preview://abc/x.js', 'data:,x', 'file:///a']) expect([isOnline(url, page), says(url)], url).toEqual([false, false])
  })

  it('reads any console message in no time: a page can write as many as it likes', () => {
    const policy = ' Content Security Policy'
    const loading = "Loading the script 'http://"
    for (const text of ['http://'.repeat(571), 'http://'.repeat(1e5), `${loading}${'http://'.repeat(1e5)}`, "Loading the script '".repeat(1e4), `Loading ${' '.repeat(1e6)}`]) {
      for (const message of [text, text.slice(0, 3900) + policy]) {
        const from = performance.now()
        for (let i = 0; i < 1000; i++) saysBlocked(message, 'rulz-preview://abc/')
        // The expression it had before took 700 ms for the first of these.
        expect(performance.now() - from, message.slice(0, 40)).toBeLessThan(100)
      }
    }
  })

  it('stops a click on a link, but not one inside the page', () => {
    const heard: ((e: unknown) => void)[] = []
    new Function('addEventListener', LINK_GUARD)((_type: string, f: (e: unknown) => void) => heard.push(f))
    const stopped = (href: string | null, tag = 'a'): boolean => {
      let prevented = false
      const link = { matches: (s: string) => s.split(', ').includes(tag), href: href ?? '', getAttribute: (n: string) => (n === 'href' ? href : null) }
      heard[0]({ composedPath: () => [{}, link, {}], preventDefault: () => (prevented = true) })
      return prevented
    }
    expect(heard).toHaveLength(2)
    for (const href of ['https://a.test/', '/about', 'page.html', 'mailto:a@b.test']) expect(stopped(href), href).toBe(true)
    expect(stopped('#part')).toBe(false)
    expect(stopped(null)).toBe(false)
    expect(stopped('https://a.test/', 'button')).toBe(false)
    // The page's own code.
    for (const href of ['javascript:start()', ' JavaScript:void(0)']) expect(stopped(href), href).toBe(false)
    expect(stopped('https://a.test/#javascript:x')).toBe(true)
  })
})

describe('the pipe', () => {
  it('carries one page, in any number of pieces', () => {
    const page = '<p>é 😀</p>'.repeat(50)
    const packed = packPage(page)
    for (const size of [1, 3, 4, 7, packed.length]) {
      const reader = new PageReader()
      const got: string[] = []
      for (let i = 0; i < packed.length; i += size) got.push(reader.push(packed.subarray(i, i + size)) ?? '')
      expect(got.join(''), String(size)).toBe(page)
      expect(() => reader.push(Buffer.from('x'))).toThrow()
    }
    expect(new PageReader().push(packPage(''))).toBe('')
  })

  it('refuses a page that is too long, and more than a page', () => {
    const head = Buffer.alloc(4)
    head.writeUInt32BE(MAX_PAGE_BYTES + 1)
    expect(() => new PageReader().push(head)).toThrow()
    expect(() => new PageReader().push(Buffer.concat([packPage('a'), Buffer.from('b')]))).toThrow()
  })

  it('takes only known words back, and not too many', () => {
    const words = new WordReader()
    expect(words.push(Buffer.from('ready\nali'))).toEqual(['ready'])
    expect(words.push(Buffer.from('ve\nblocked\n'))).toEqual(['alive', 'blocked'])
    for (const bad of ['hello\n', '\n', 'ready \n', '{"open":"calc.exe"}\n', 'a'.repeat(17), 'ready\n'.repeat(WordReader.MAX_WORDS + 1), 'x'.repeat(2000)]) {
      expect(() => new WordReader().push(Buffer.from(bad)), bad.slice(0, 20)).toThrow()
    }
    // The limit is for each stretch of time; a preview sends a sign of life every tick.
    expect(CHECK_MS / TICK_MS).toBeLessThan(WordReader.MAX_WORDS)
    for (let i = 0; i < 5; i++) {
      words.push(Buffer.from('alive\n'.repeat(40)))
      words.tick()
    }
  })
})

describe('how it is started', () => {
  it('has a flag and its own data folder, and the app folder only where Electron needs it', () => {
    expect(previewArgs('/tmp/x')).toEqual([PREVIEW_FLAG, '--user-data-dir=/tmp/x'])
    expect(previewArgs('/tmp/x', '/app')).toEqual(['/app', PREVIEW_FLAG, '--user-data-dir=/tmp/x'])
  })

  it('gets no keys, tokens or settings of the app from the environment', () => {
    const env = { SystemRoot: 'C:\\Windows', TEMP: 'C:\\T', DISPLAY: ':0', RULZ_BACKGROUND: '1', PATH: 'x', OPENROUTER_API_KEY: 'k', HF_TOKEN: 't', HTTPS_PROXY: 'p', NODE_OPTIONS: '-r x', ELECTRON_RUN_AS_NODE: '1', ELECTRON_RENDERER_URL: 'http://localhost:5173', SSLKEYLOGFILE: 'x', TMP: undefined }
    expect(previewEnv(env)).toEqual({ SystemRoot: 'C:\\Windows', TEMP: 'C:\\T', DISPLAY: ':0', RULZ_BACKGROUND: '1' })
  })

  it('knows its own folders by name', () => {
    expect(previewFolderOf(`${folderPrefix(123)}aB3xYz`)).toBe(123)
    for (const name of ['rulz-llm-preview-123', 'rulz-llm-preview-123-aB3xY', 'rulz-llm-preview-123-aB3xYz1', 'rulz-llm-preview-0-aB3xYz', 'x-rulz-llm-preview-123-aB3xYz', 'rulz-llm-suite', '']) expect(previewFolderOf(name), name).toBeNull()
  })
})

describe('the preview process', () => {
  type Request = { url: string; method: string }
  interface Got {
    /** Commands for Chromium's debugger. */
    commands: unknown[][]
    debug: Emitter
    options: Electron.BrowserWindowConstructorOptions
    url: string
    partition: unknown[]
    proxy: unknown
    win: Emitter
    wc: Emitter
    ses: Emitter
    serve: (r: Request) => Response
    filter: (d: { url: string; resourceType: string }, done: (r: { cancel?: boolean }) => void) => void
    ask: (wc: null, permission: string, done: (yes: boolean) => void) => void
    check: () => boolean
    device: () => boolean
    openHandler: () => unknown
  }
  class Emitter extends EventEmitter {
    // As in Electron: true when a listener called preventDefault.
    asks(event: string, ...args: unknown[]): boolean {
      let prevented = false
      this.emit(event, { preventDefault: () => (prevented = true) }, ...args)
      return prevented
    }
  }
  const set = (o: object, more: object): never => Object.assign(o, more) as never

  async function start(broken: { drags?: boolean; rules?: string; feature?: string; proxy?: string; rtc?: string; resolves?: boolean; folder?: string } = {}, args = [PREVIEW_FLAG]) {
    vi.resetModules()
    const log: string[] = []
    const pipe = new PassThrough()
    const sent: string[] = []
    const socket = set(new EventEmitter(), {
      writable: true,
      write: (s: string, done?: () => void) => {
        sent.push(...s.trim().split('\n'))
        done?.()
      }
    }) as EventEmitter
    pipe.on('data', (d) => socket.emit('data', d))
    const switches: Record<string, string> = {}
    let rtc = ''
    let answer: () => Promise<unknown> = async () => 0
    let kb = 1000
    const commands: unknown[][] = []
    const debug = set(new Emitter(), {
      attach: () => log.push('debugger'),
      sendCommand: async (...c: unknown[]) => {
        if (broken.drags) throw new Error('unknown command')
        commands.push(c)
      }
    }) as Emitter
    const wc = set(new Emitter(), {
      debugger: debug,
      setWebRTCIPHandlingPolicy: (p: string) => (rtc = p),
      getWebRTCIPHandlingPolicy: () => broken.rtc ?? rtc,
      setWindowOpenHandler: (f: Got['openHandler']) => (got.openHandler = f),
      executeJavaScriptInIsolatedWorld: () => answer(),
      loadURL: async (url: string) => {
        log.push('load')
        got.url = url
      }
    }) as Emitter
    const ses = set(new Emitter(), {
      protocol: { handle: (_s: string, f: Got['serve']) => (got.serve = f) },
      webRequest: { onBeforeRequest: (f: Got['filter']) => (got.filter = f) },
      setProxy: async (p: unknown) => void (got.proxy = p),
      resolveProxy: async () => broken.proxy ?? 'SOCKS5 127.0.0.1:1',
      resolveHost: async () => {
        if (!broken.resolves) throw new Error('net::ERR_NAME_NOT_RESOLVED')
      },
      setPermissionRequestHandler: (f: Got['ask']) => (got.ask = f),
      setPermissionCheckHandler: (f: Got['check']) => (got.check = f),
      setDevicePermissionHandler: (f: Got['device']) => (got.device = f)
    }) as Emitter
    const got = { wc, ses, debug, commands } as Got
    const app = set(new Emitter(), {
      commandLine: {
        appendSwitch: (k: string, v: string) => {
          log.push(`switch ${k}`)
          switches[k] = v
        },
        getSwitchValue: (k: string) => (k === 'host-resolver-rules' ? broken.rules : k === 'enable-features' ? broken.feature : undefined) ?? switches[k] ?? ''
      },
      enableSandbox: () => log.push('sandbox'),
      disableHardwareAcceleration: () => log.push('no gpu'),
      whenReady: async () => log.push('ready'),
      setAppUserModelId: () => undefined,
      getPath: () => join('/tmp', broken.folder ?? `${folderPrefix(5)}aaaaaa`),
      getAppMetrics: () => [{ memory: { workingSetSize: kb } }, { memory: { workingSetSize: 9e9, privateBytes: 1 } }],
      exit: () => log.push('exit')
    }) as Emitter
    const electron = {
      app,
      BrowserWindow: class extends Emitter {
        webContents = wc
        constructor(o: Electron.BrowserWindowConstructorOptions) {
          super()
          got.options = o
          got.win = this
        }
        show = (): void => void log.push('show')
        minimize = (): void => void log.push('minimize')
      },
      Menu: { setApplicationMenu: () => log.push('no menu') },
      protocol: { registerSchemesAsPrivileged: (s: unknown) => log.push(`scheme ${JSON.stringify(s)}`) },
      session: {
        fromPartition: (...a: unknown[]) => {
          got.partition = a
          return ses
        }
      }
    }
    // Anything else of Electron (ipcMain, shell, dialog, net...) is not there: using it would throw.
    vi.doMock('electron', () => electron)
    vi.doMock('node:net', () => ({
      Socket: class {
        constructor(o: unknown) {
          log.push(`pipe ${JSON.stringify(o)}`)
          return socket
        }
      }
    }))
    const listeners = (['uncaughtException', 'unhandledRejection'] as const).map((e) => [e, process.listeners(e as never)] as const)
    const argv = process.argv
    process.argv = [...argv, ...args]
    const { isPreviewProcess } = await import('../src/main/preview/entry')
    process.argv = argv
    for (const [e, before] of listeners) for (const l of process.listeners(e as never)) if (!before.includes(l as never)) process.removeListener(e, l as never)
    const settle = (ms = 0) => vi.advanceTimersByTimeAsync(ms)
    return { isPreviewProcess, log, sent, socket, switches, got, app, settle, give: async (page: string) => (pipe.write(packPage(page)), await settle()), hang: () => (answer = () => new Promise(() => undefined)), use: (n: number) => (kb = n) }
  }

  beforeEach(() => void vi.useFakeTimers())
  afterEach(() => {
    vi.useRealTimers()
    vi.doUnmock('electron')
    vi.doUnmock('node:net')
    vi.resetModules()
  })

  it('is not what starts without the flag: nothing of Electron is touched then', async () => {
    const t = await start({}, ['--rulz-preview'])
    await t.settle(5000)
    expect(t.isPreviewProcess).toBe(false)
    expect(t.log).toEqual([])
    expect(t.switches).toEqual({})
    expect(t.app.eventNames()).toEqual([])
  })

  it('cuts itself off before Electron is ready', async () => {
    const t = await start()
    await t.settle()
    expect(t.isPreviewProcess).toBe(true)
    expect(t.switches).toEqual({
      'host-resolver-rules': 'MAP * ~NOTFOUND',
      'proxy-server': 'socks5://127.0.0.1:1',
      'proxy-bypass-list': '<-loopback>',
      'enable-features': 'ConnectionAllowlists',
      'disable-features': 'WebRtcHideLocalIpsWithMdns'
    })
    const ready = t.log.indexOf('ready')
    for (const first of ['switch host-resolver-rules', 'sandbox', 'no gpu', 'no menu', 'scheme [{"scheme":"rulz-preview","privileges":{"standard":true}}]']) {
      expect(t.log.indexOf(first), first).toBeGreaterThanOrEqual(0)
      expect(t.log.indexOf(first), first).toBeLessThan(ready)
    }
    // Not stdin, which Electron replaces with an empty one on Windows.
    expect(t.log).toContain('pipe {"fd":3,"readable":true,"writable":true}')
  })

  it('opens the page in a window without any way out', async () => {
    const t = await start()
    await t.give('<p>hi</p>')
    expect(t.sent[0]).toBe('ready')
    expect(t.log.slice(-2)).toEqual(['show', 'load'])
    expect(t.got.partition).toEqual(['rulz-preview', { cache: false }])
    expect(t.got.proxy).toEqual({ mode: 'fixed_servers', proxyRules: 'socks5://127.0.0.1:1', proxyBypassRules: '<-loopback>' })
    expect(t.got.options.title).toBe('Preview (model-written page, no internet)')
    const { session, ...prefs } = t.got.options.webPreferences!
    expect(session).toBe(t.got.ses)
    // No preload among them.
    expect(prefs).toEqual({ sandbox: true, contextIsolation: true, nodeIntegration: false, webgl: false, disableBlinkFeatures: 'WebGPU', disableDialogs: true, spellcheck: false, devTools: false })

    expect(t.got.url).toMatch(/^rulz-preview:\/\/[0-9a-f]{32}\/$/)
    const page = t.got.serve({ url: t.got.url, method: 'GET' })
    expect(await page.text()).toBe('<p>hi</p>')
    for (const [name, value] of Object.entries(PAGE_HEADERS)) expect(page.headers.get(name), name).toBe(value)
    for (const r of [{ url: `${t.got.url}x`, method: 'GET' }, { url: 'rulz-preview://other/', method: 'GET' }, { url: t.got.url, method: 'POST' }]) expect(t.got.serve(r).status).toBe(404)

    const answers: unknown[] = []
    t.got.ask(null, 'media', (yes) => answers.push(yes))
    expect([...answers, t.got.check(), t.got.device(), t.got.openHandler()]).toEqual([false, false, false, { action: 'deny' }])
    for (const event of ['will-frame-navigate', 'will-redirect', 'will-attach-webview', 'content-bounds-updated']) expect(t.got.wc.asks(event), event).toBe(true)
    expect(t.got.win.asks('page-title-updated')).toBe(true)
    expect(t.got.ses.asks('will-download')).toBe(true)
  })

  it('does not open the page when a protection is not read back exactly', async () => {
    for (const broken of [{ rules: '' }, { rules: 'MAP * ~NOTFOUND, EXCLUDE localhost' }, { feature: '' }, { proxy: 'DIRECT' }, { proxy: 'SOCKS5 127.0.0.1:1;DIRECT' }, { rtc: 'default' }, { resolves: true }, { folder: 'rulz-llm-suite' }]) {
      const t = await start(broken)
      await t.give('<p>hi</p>')
      expect(t.sent, JSON.stringify(broken)).toEqual(['refused'])
      expect(t.log.at(-1)).toBe('exit')
      expect(t.log).not.toContain('load')
      expect(t.log).not.toContain('show')
    }
  })

  it('lets nothing be dragged out, and gives the page its mouse back', async () => {
    const t = await start()
    await t.give('x')
    expect(t.got.commands).toEqual([['Input.setInterceptDrags', { enabled: true }]])
    expect(t.log.indexOf('debugger')).toBeLessThan(t.log.indexOf('load'))
    const data = { items: [{ mimeType: 'text/uri-list', data: 'http://a.test/' }] }
    t.got.debug.emit('message', {}, 'Input.dragIntercepted', { data })
    t.got.debug.emit('message', {}, 'Inspector.detached', {})
    expect(t.got.commands.slice(1)).toEqual([['Input.dispatchDragEvent', { type: 'dragCancel', x: 0, y: 0, data }]])
  })

  it('does not open the page when drags cannot be stopped', async () => {
    const t = await start({ drags: true })
    await t.give('x')
    expect(t.sent).toEqual(['refused'])
    expect(t.log.at(-1)).toBe('exit')
    expect(t.log).not.toContain('load')
  })

  it('refuses requests, and says once that the page wanted the internet', async () => {
    const t = await start()
    await t.give('x')
    const cancelled = (url: string, resourceType = 'image'): boolean => {
      let r: { cancel?: boolean } = {}
      t.got.filter({ url, resourceType }, (a) => (r = a))
      return !!r.cancel
    }
    expect(cancelled(t.got.url, 'mainFrame')).toBe(false)
    expect(cancelled('data:,a')).toBe(false)
    expect(cancelled('file:///C:/a')).toBe(true)
    expect(t.sent).not.toContain('blocked')
    expect(cancelled('http://127.0.0.1:1234/v1/models')).toBe(true)
    t.got.wc.emit('console-message', { message: "Loading the image 'https://a.test/' violates the following Content Security Policy directive" })
    expect(t.sent.filter((w) => w === 'blocked')).toHaveLength(1)
  })

  it('ends with the pipe, with its window and when a process of it dies', async () => {
    for (const [word, stop] of [
      ['closed', (t) => t.socket.emit('end')],
      ['closed', (t) => t.socket.emit('error', new Error('EPIPE'))],
      ['closed', (t) => t.got.win.emit('close')],
      ['crashed', (t) => t.got.wc.emit('render-process-gone')],
      ['crashed', (t) => t.app.emit('child-process-gone', {}, { type: 'Utility' })],
      ['hung', (t) => t.got.wc.emit('unresponsive')],
      ['refused', (t) => t.socket.emit('data', Buffer.from('more'))]
    ] as [string, (t: Awaited<ReturnType<typeof start>>) => void][]) {
      const t = await start()
      await t.give('x')
      stop(t)
      expect(t.sent.at(-1), word).toBe(word)
      expect(t.log.at(-1), word).toBe('exit')
    }
  })

  it('ends when the page hangs, without a click, and not when it is slow', async () => {
    const t = await start()
    await t.give('x')
    await t.settle(60_000)
    expect(t.log).not.toContain('exit')
    t.hang()
    await t.settle(TICK_MS * HANG_TICKS)
    expect(t.sent).not.toContain('hung')
    await t.settle(TICK_MS * 2)
    expect(t.sent.filter((w) => w !== 'alive')).toEqual(['ready', 'hung'])
    expect(t.log).toContain('exit')
  })

  it('ends when it takes too much memory', async () => {
    const t = await start()
    await t.give('x')
    t.use(MAX_MEMORY_KB - 1)
    await t.settle(TICK_MS)
    expect(t.sent).not.toContain('memory')
    t.use(MAX_MEMORY_KB)
    await t.settle(TICK_MS)
    expect(t.sent.at(-1)).toBe('memory')
  })

  it('brings the page back when a script tried to leave it, but not over and over', async () => {
    const t = await start()
    await t.give('x')
    const loads = (): number => t.log.filter((l) => l === 'load').length
    t.got.wc.emit('did-fail-load', {}, -33, '', 'http://a.test/', true)
    expect(loads()).toBe(1)
    await t.settle(2001)
    t.got.wc.emit('did-fail-load', {}, -3, '', 'http://a.test/', true)
    t.got.wc.emit('did-fail-load', {}, -33, '', 'http://a.test/', false)
    expect(loads()).toBe(1)
    t.got.wc.emit('did-fail-load', {}, -33, '', 'http://a.test/', true)
    expect(loads()).toBe(2)
  })

  it('ends when the page goes elsewhere at once, and says that it wanted the internet', async () => {
    const t = await start()
    await t.give('x')
    t.got.wc.emit('did-fail-load', {}, -33, '', 'http://a.test/', true)
    expect(t.sent).toEqual(['ready', 'blocked', 'left'])
    expect(t.log.at(-1)).toBe('exit')
    // Later it is shown again, with the same note.
    const later = await start()
    await later.give('x')
    await later.settle(2001)
    later.got.wc.emit('did-fail-load', {}, -33, '', 'http://a.test/', true)
    expect(later.sent.filter((w) => w !== 'alive')).toEqual(['ready', 'blocked'])
  })
})

describe('the app\'s side', () => {
  // Stands in for the preview process: a script that does what its page says.
  const CHILD = `
const { Socket } = require('node:net'), fs = require('node:fs')
const pipe = new Socket({ fd: 3, readable: true, writable: true })
let all = Buffer.alloc(0)
for (const e of ['end', 'close', 'error']) pipe.on(e, () => process.exit(0))
pipe.on('data', (d) => {
  all = Buffer.concat([all, d])
  if (all.length < 4 || all.length < 4 + all.readUInt32BE(0)) return
  const [does, out] = all.toString('utf8', 4).split('|')
  if (out) fs.writeFileSync(out, JSON.stringify({ args: process.argv, env: process.env, bytes: all.length - 4, pid: process.pid}))
  if (does === 'exit') process.exit(1)
  if (does !== 'silent') pipe.write(does.split(',').join('\\n') + '\\n')
})`
  let temp: string
  let news: string[]
  let host: PreviewHost
  const until = async (f: () => boolean): Promise<void> => {
    for (let i = 0; i < 500 && !f(); i++) await new Promise((r) => setTimeout(r, 20))
    expect(f()).toBe(true)
  }
  const folders = (): string[] => readdirSync(temp).filter((n) => previewFolderOf(n) !== null)
  const isRunning = (pid: number): boolean => {
    try {
      process.kill(pid, 0)
      return true
    } catch {
      return false
    }
  }
  const out = (): string => join(temp, 'out.json')
  const seen = (): { args: string[]; env: Record<string, string>; bytes: number; pid: number } => JSON.parse(readFileSync(out(), 'utf8'))

  beforeEach(() => {
    temp = realpathSync(mkdtempSync(join(tmpdir(), 'preview-test-')))
    writeFileSync(join(temp, 'child.js'), CHILD)
    news = []
    host = new PreviewHost({ mainWindow: () => 7, tell: (id, n: PreviewNews) => news.push(`${id} ${n}`), exe: process.execPath, appPath: join(temp, 'child.js'), tempDir: temp, env: { ...process.env, HF_TOKEN: 'secret' } })
  })
  afterEach(() => {
    vi.useRealTimers()
    host.dispose()
    rmSync(temp, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
  })

  it('starts a process, gives it the page over the pipe only, and hears back', async () => {
    const page = `ready,alive,blocked|${out()}|a page é`
    expect(await host.open(7, 'a', page)).toEqual({ ok: true })
    await until(() => news.length === 1)
    expect(news).toEqual(['a blocked'])
    const { args, env, bytes, pid } = seen()
    expect(args.slice(2)).toEqual([PREVIEW_FLAG, `--user-data-dir=${join(temp, folders()[0])}`])
    expect(bytes).toBe(Buffer.byteLength(page))
    expect(JSON.stringify([args, env])).not.toMatch(/secret|a page/)
    expect(isRunning(pid)).toBe(true)
    host.close()
    await until(() => !isRunning(pid) && !folders().length)
    expect(news).toEqual(['a blocked', 'a closed'])
  })

  it('opens one only for the app\'s own window, and a page of at most 2 MB', async () => {
    const no = { ok: false, error: 'The preview could not be opened.' }
    expect(await host.open(8, 'a', 'ready')).toEqual(no)
    expect(await host.open(7, 'a', { toString: () => 'ready' })).toEqual(no)
    expect(await host.open(7, undefined, 'ready')).toEqual(no)
    expect(await new PreviewHost({ mainWindow: () => null, tell: () => undefined, exe: process.execPath, tempDir: temp }).open(7, 'a', 'x')).toEqual(no)
    expect(await host.open(7, 'a', 'é'.repeat(MAX_PAGE_BYTES / 2 + 1))).toEqual({ ok: false, error: 'This page is too big for a preview (over 2 MB).' })
    expect(folders()).toEqual([])
    expect(await host.open(7, 'a', 'ready||'.padEnd(MAX_PAGE_BYTES, 'x'))).toEqual({ ok: true })
  })

  it('replaces the open one', async () => {
    await host.open(7, 'a', `ready|${out()}`)
    const first = seen().pid
    expect(await host.open(7, 'b', 'ready')).toEqual({ ok: true })
    await until(() => !isRunning(first) && folders().length === 1)
    expect(news).toEqual(['a closed'])
    // The first of two quick ones.
    const c = host.open(7, 'c', 'ready')
    expect(await host.open(7, 'd', 'ready')).toEqual({ ok: true })
    // Not an error: another one was asked for.
    expect(await c).toStrictEqual({ ok: false })
  })

  it('says why it did not open, or went away', async () => {
    expect(await host.open(7, 'a', 'refused')).toEqual({ ok: false, error: 'The preview was not opened: its protection could not be confirmed.' })
    expect(await host.open(7, 'a', 'exit')).toEqual({ ok: false, error: 'The preview could not be opened.' })
    for (const word of ['hung', 'memory', 'crashed', 'closed', 'left']) await host.open(7, word, `ready,${word}`)
    await until(() => news.length === 5)
    expect(news).toEqual(['hung hung', 'memory memory', 'crashed crashed', 'closed closed', 'left left'])
    const missing = new PreviewHost({ mainWindow: () => 7, tell: () => undefined, exe: join(temp, 'missing.exe'), tempDir: temp })
    expect(await missing.open(7, 'a', 'x')).toEqual({ ok: false, error: 'The preview could not be opened.' })
    await until(() => !folders().length)
  })

  it('kills one that sends anything but its words', async () => {
    expect(await host.open(7, 'a', `ready,{"channel":"settings:get"}|${out()}`)).toEqual({ ok: false, error: 'The preview could not be opened.' })
    await until(() => !isRunning(seen().pid) && !folders().length)
  })

  it('kills one that gives no sign of life', async () => {
    vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval'] })
    const a = host.open(7, 'a', `silent|${out()}`)
    await until(() => existsSync(out()) && !!readFileSync(out(), 'utf8'))
    vi.advanceTimersByTime(CHECK_MS * (START_CHECKS - 1))
    expect(isRunning(seen().pid)).toBe(true)
    vi.advanceTimersByTime(CHECK_MS)
    expect(await a).toEqual({ ok: false, error: 'The preview could not be opened.' })
    await host.open(7, 'b', `ready|${out()}`)
    vi.advanceTimersByTime(CHECK_MS * (QUIET_CHECKS - 1))
    expect(news).toEqual([])
    vi.advanceTimersByTime(CHECK_MS)
    expect(news).toEqual(['b hung'])
    await until(() => !isRunning(seen().pid))
  })

  it('gives it a pipe that can be read and written at once, also on Windows', async () => {
    const calls: unknown[][] = []
    vi.resetModules()
    vi.doMock('node:child_process', async (original) => ({
      ...(await original<typeof import('node:child_process')>()),
      spawn: (...a: unknown[]) => {
        calls.push(a)
        throw new Error('not here')
      }
    }))
    try {
      const { PreviewHost: Host } = await import('../src/main/preview/host')
      await new Host({ mainWindow: () => 7, tell: () => undefined, exe: 'x', tempDir: temp }).open(7, 'a', 'x')
    } finally {
      vi.doUnmock('node:child_process')
      vi.resetModules()
    }
    // With 'pipe' the preview could not say a word on Windows. This cannot be seen on Linux.
    expect(calls[0][2]).toMatchObject({ stdio: ['ignore', 'ignore', 'ignore', 'overlapped'] })
  })

  it('leaves nothing behind when the app quits', async () => {
    await host.open(7, 'a', `ready|${out()}`)
    host.dispose()
    expect(folders()).toEqual([])
    await until(() => !isRunning(seen().pid))
    expect(await host.open(7, 'b', 'ready')).toMatchObject({ ok: false })
  })

  it('also when its window was closed just before', async () => {
    for (const wait of [false, true]) {
      const h = new PreviewHost({ mainWindow: () => 7, tell: () => undefined, exe: process.execPath, appPath: join(temp, 'child.js'), tempDir: temp })
      await h.open(7, 'a', `ready|${out()}`)
      h.close()
      // Its process is gone, but its folder is still being deleted.
      if (wait) await until(() => !isRunning(seen().pid))
      h.dispose()
      expect(folders()).toEqual([])
    }
  })

  it('deletes only folders of previews whose app is gone', async () => {
    const gone = spawnSync(process.execPath, ['-e', '']).pid
    const keep = [`${folderPrefix(process.pid)}aaaaaa`, `${folderPrefix(process.ppid)}aaaaaa`, `rulz-llm-preview-${gone}`, 'rulz-llm-preview-mine', 'rulz-llm-suite']
    for (const name of [...keep, `${folderPrefix(gone)}aaaaaa`]) mkdirSync(join(temp, name, 'Cache'), { recursive: true })
    writeFileSync(join(temp, `${folderPrefix(gone)}bbbbbb`), 'a file')
    await host.cleanLeftovers()
    expect(readdirSync(temp).sort()).toEqual([...keep, `${folderPrefix(gone)}bbbbbb`, 'child.js'].sort())
  })
})

describe('the app around it', () => {
  const index = source('main/index.ts')
  const files = (dir: string): string[] => readdirSync(dir).flatMap((n) => (statSync(join(dir, n)).isDirectory() ? files(join(dir, n)) : [join(dir, n)]))

  it('branches off before anything else, the lock included', () => {
    expect(/^import .*$/m.exec(index)![0]).toBe("import { isPreviewProcess } from './preview/entry'")
    // What entry.ts loads itself: nothing of the app that does anything.
    const own = (file: string): string[] => [...source(file).matchAll(/^import .* from '(\.[^']+)'/gm)].map((m) => m[1])
    expect(own('main/preview/entry.ts')).toEqual(['./child', './policy'])
    expect(own('main/preview/child.ts')).toEqual(['../backgroundMode', './policy'])
    expect(own('main/preview/policy.ts')).toEqual([])
    expect(own('main/backgroundMode.ts')).toEqual([])
    expect(index).toContain('const isPrimaryInstance = !isPreviewProcess && app.requestSingleInstanceLock(backgroundLockData())\nif (!isPrimaryInstance && !isPreviewProcess) app.quit()\n')
    expect(index).toMatch(/\nif \(isPrimaryInstance\) \{\n {2}main\(\)/)
  })

  it('keeps its own process as it was: only the preview process has these switches', () => {
    const hits = files(join(APP, 'src', 'main'))
      .filter((f) => /appendSwitch|host-resolver-rules|setProxy\(|disableHardwareAcceleration|enableSandbox|registerSchemesAsPrivileged|setSpellChecker|setWebRTCIPHandlingPolicy/.test(readFileSync(f, 'utf8')))
      .map((f) => relative(join(APP, 'src', 'main'), f).split(sep).join('/'))
    expect(hits.sort()).toEqual(['preview/child.ts'])
    // Loaded by the app too, where entry.ts does not call it.
    expect(files(join(APP, 'src', 'main')).filter((f) => /runPreview\(/.test(readFileSync(f, 'utf8'))).map((f) => relative(APP, f).split(sep).join('/')).sort()).toEqual(['src/main/preview/child.ts', 'src/main/preview/entry.ts'])
  })

  it('has no way in for the phone or the API', () => {
    expect([...PHONE_WRITING_CHANNELS, ...PHONE_ADVENTURE_CHANNELS, ...PHONE_GUIDED_CHANNELS].filter((c) => c.startsWith('preview:'))).toEqual([])
    const users = files(join(APP, 'src')).filter((f) => /preview:open/.test(readFileSync(f, 'utf8'))).map((f) => relative(join(APP, 'src'), f).split(sep).join('/'))
    expect(users.sort()).toEqual(['main/index.ts', 'main/preview/host.ts', 'renderer/src/components/chat/Preview.tsx', 'shared/preview.ts'])
    expect(index).toContain("handleFrom('preview:open', (sender, id, page) => preview.open(sender, id, page))")
  })

  it('closes the preview when its window hides or closes, and when it quits', () => {
    expect(index).toContain("mainWindow.on('hide', () => preview.close())")
    expect(index).toContain("mainWindow.on('closed', () => preview.close())")
    expect(index).toMatch(/destroyTray\(\)\n {4}preview\.dispose\(\)/)
  })
})

describe('the Open preview button', () => {
  let Markdown: ComponentType<{ text: string; live?: boolean }>
  let canPreview: (lang: string | undefined, code: string) => boolean
  const page = globalThis as unknown as { window: unknown; localStorage: unknown }
  const before = { window: page.window, localStorage: page.localStorage }
  const html = (text: string, live = false): string => renderToStaticMarkup(createElement(Markdown, { text, live }))
  const block = (lang: string, code: string): string => `Look:\n\n\`\`\`${lang}\n${code}\n\`\`\`\n`
  const SVG = '<svg xmlns="http://www.w3.org/2000/svg"><circle r="4"/></svg>'

  beforeEach(async () => {
    page.window = { rulz: { invoke: async () => undefined, on: () => () => undefined }, addEventListener: () => undefined, matchMedia: () => ({ matches: true, addEventListener: () => undefined }) }
    page.localStorage = { getItem: () => null, setItem: () => undefined, removeItem: () => undefined }
    // Loaded by a computed path: the node tsconfig has no JSX setting, so it cannot type-check a .tsx import.
    const path = '../src/renderer/src/components/chat/'
    ;({ Markdown } = (await import(/* @vite-ignore */ `${path}Markdown.tsx`)) as { Markdown: typeof Markdown })
    ;({ canPreview } = (await import(/* @vite-ignore */ `${path}Preview.tsx`)) as { canPreview: typeof canPreview })
  })
  afterEach(() => void Object.assign(page, before))

  it('is for pages and for drawings, whatever their block is called', () => {
    for (const lang of ['html', 'HTML', 'htm', 'svg']) expect(canPreview(lang, '<p>'), lang).toBe(true)
    for (const code of [SVG, `\n  ${SVG}`, `<?xml version="1.0" encoding="UTF-8"?>\n${SVG}`, '<SVG>', '<svg\nwidth="1">']) {
      for (const lang of ['xml', undefined, '']) expect(canPreview(lang, code), code).toBe(true)
    }
    for (const code of ['<svgx>', '<note/>', `<!-- a --><p>${SVG}`, 'const a = "<svg>"', '']) {
      for (const lang of ['xml', undefined]) expect(canPreview(lang, code), code).toBe(false)
    }
    for (const lang of ['js', 'jsx', 'vue', 'mermaid', 'text']) expect(canPreview(lang, SVG), lang).toBe(false)
  })

  it('is next to Copy on a finished block, which shows its code as text', () => {
    for (const [lang, code] of [['html', '<h1>Hi</h1><script>alert(1)</script>'], ['svg', SVG], ['xml', SVG], ['', SVG]]) {
      const out = html(block(lang, code))
      expect(out, lang).toMatch(/<button[^>]*>.*?Open preview<\/button><button[^>]*>.*?Copy<\/button>/)
      const body = out.slice(out.indexOf('<pre'))
      expect(body, lang).not.toMatch(/<(?:svg|script|h1|img|iframe|circle)/)
    }
    expect(html(block('mermaid', 'flowchart TD\n  A --> B'))).not.toContain('Open preview')
  })

  it('is not there while the reply is written', () => {
    expect(html(block('html', '<p>'), true)).not.toContain('Open preview')
    expect(html('```svg\n<svg><circ', true)).not.toContain('Open preview')
  })

  it('keeps the keyboard focus while the preview opens, but does nothing then', async () => {
    const path = '../src/renderer/src/components/chat/Preview.tsx'
    const { PreviewButton } = (await import(/* @vite-ignore */ path)) as { PreviewButton: (p: { className: string; opening?: boolean; onClick: () => void }) => { props: Record<string, unknown> } }
    const onClick = (): void => undefined
    const opening = PreviewButton({ className: '', opening: true, onClick }).props
    expect([opening['aria-disabled'], opening.disabled, opening.onClick]).toEqual([true, undefined, undefined])
    expect(PreviewButton({ className: '', onClick }).props.onClick).toBe(onClick)
  })

  it('has a note about the internet that a search in the chat leaves out', async () => {
    const path = '../src/renderer/src/components/chat/'
    vi.resetModules()
    vi.doMock('../src/renderer/src/components/chat/Preview', () => ({ canPreview, usePreview: () => ({ offline: true, open: () => undefined }), PreviewButton: () => null }))
    try {
      ;({ Markdown } = (await import(/* @vite-ignore */ `${path}Markdown.tsx`)) as { Markdown: typeof Markdown })
      const attribute = /<div (role="note")[^>]*>This page wanted files from the internet\./.exec(html(block('html', '<p>')))?.[1]
      const { SKIPPED } = (await import(/* @vite-ignore */ `${path}../../lib/highlight.ts`)) as { SKIPPED: string }
      expect(SKIPPED.split(', ')).toContain(`[${attribute}]`)
    } finally {
      vi.doUnmock('../src/renderer/src/components/chat/Preview')
      vi.resetModules()
    }
  })
})
