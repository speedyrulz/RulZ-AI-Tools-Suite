// The preview process: one window with one page a model wrote, which can reach nothing. It gets the page over a pipe, ends when
// that pipe closes, and has no preload, no IPC handlers and nothing of the app.
import { randomBytes } from 'node:crypto'
import { Socket } from 'node:net'
import { basename } from 'node:path'
import { app, BrowserWindow, Menu, protocol, session, type Session, type WebContents } from 'electron'
import { isBackgroundMode } from '../backgroundMode'
import { ALLOWLIST_FEATURE, DEAD_PROXY, DEAD_PROXY_READ, HANG_TICKS, isOnline, LINK_GUARD, MAX_MEMORY_KB, mayLoad, MDNS_FEATURE, PAGE_HEADERS, PageReader, PIPE_FD, PREVIEW_SCHEME, PREVIEW_TITLE, previewFolderOf, type PreviewWord, PROXY_BYPASS, RESOLVER_RULES, saysBlocked, TICK_MS, WEBRTC_POLICY } from './policy'

export function runPreview(): void {
  // Set before Electron is ready: they hold for the whole process and cannot be changed later.
  app.commandLine.appendSwitch('host-resolver-rules', RESOLVER_RULES)
  app.commandLine.appendSwitch('proxy-server', DEAD_PROXY)
  app.commandLine.appendSwitch('proxy-bypass-list', PROXY_BYPASS)
  app.commandLine.appendSwitch('enable-features', ALLOWLIST_FEATURE)
  app.commandLine.appendSwitch('disable-features', MDNS_FEATURE)
  app.enableSandbox()
  // The page's drawing stays out of the GPUs, which hold the models.
  app.disableHardwareAcceleration()
  protocol.registerSchemesAsPrivileged([{ scheme: PREVIEW_SCHEME, privileges: { standard: true } }])
  Menu.setApplicationMenu(null)

  let over = false
  let pipe: Socket | null = null
  const say = (word: PreviewWord): void => void (pipe?.writable && pipe.write(`${word}\n`))
  const end = (word: PreviewWord): void => {
    if (over) return
    over = true
    const exit = (): void => app.exit(0)
    setTimeout(exit, 500)
    if (pipe?.writable) pipe.write(`${word}\n`, exit)
    else exit()
  }
  process.on('uncaughtException', () => end('crashed'))
  process.on('unhandledRejection', () => end('crashed'))
  app.on('window-all-closed', () => end('closed'))
  // Its network process would be started again: not worth finding out with what.
  app.on('child-process-gone', (_e, d) => d.type === 'Utility' && end('crashed'))

  const page = new Promise<string>((resolve) => {
    const reader = new PageReader()
    try {
      pipe = new Socket({ fd: PIPE_FD, readable: true, writable: true })
    } catch {
      // Not started by the app.
      return end('refused')
    }
    pipe.on('data', (chunk: Buffer) => {
      try {
        const text = reader.push(chunk)
        if (text !== null) resolve(text)
      } catch {
        end('refused')
      }
    })
    // The app is gone, or wants this gone.
    for (const gone of ['end', 'close', 'error']) pipe.on(gone, () => end('closed'))
  })

  Promise.all([page, app.whenReady()])
    .then(async ([html]) => {
      if (!over) await open(html, say, end)
    })
    // A protection could not be set.
    .catch(() => end('refused'))
}

async function open(html: string, say: (word: PreviewWord) => void, end: (word: PreviewWord) => void): Promise<void> {
  app.setAppUserModelId('com.rulz.llmsuite')
  const url = `${PREVIEW_SCHEME}://${randomBytes(16).toString('hex')}/`
  let told = false
  const blocked = (): void => {
    if (!told) say('blocked')
    told = true
  }

  // No "persist:": in memory only.
  const ses = session.fromPartition(PREVIEW_SCHEME, { cache: false })
  ses.protocol.handle(PREVIEW_SCHEME, (r) => (r.url === url && r.method === 'GET' ? new Response(html, { headers: PAGE_HEADERS }) : new Response('', { status: 404 })))
  ses.webRequest.onBeforeRequest((d, done) => {
    const cancel = !mayLoad(d.url, d.resourceType, url)
    if (cancel && isOnline(d.url, url)) blocked()
    done({ cancel })
  })
  await ses.setProxy({ mode: 'fixed_servers', proxyRules: DEAD_PROXY, proxyBypassRules: PROXY_BYPASS })
  ses.setPermissionRequestHandler((_wc, _permission, done) => done(false))
  ses.setPermissionCheckHandler(() => false)
  ses.setDevicePermissionHandler(() => false)
  ses.on('will-download', (e) => e.preventDefault())

  const win = new BrowserWindow({
    width: 1000,
    height: 750,
    show: false,
    title: PREVIEW_TITLE,
    backgroundColor: '#ffffff',
    webPreferences: {
      session: ses,
      sandbox: true,
      contextIsolation: true,
      nodeIntegration: false,
      webgl: false,
      disableBlinkFeatures: 'WebGPU',
      disableDialogs: true,
      spellcheck: false,
      devTools: false
    }
  })
  const wc = win.webContents
  wc.setWebRTCIPHandlingPolicy(WEBRTC_POLICY)
  wc.setWindowOpenHandler(() => ({ action: 'deny' }))
  wc.on('will-frame-navigate', (e) => e.preventDefault())
  wc.on('will-redirect', (e) => e.preventDefault())
  wc.on('will-attach-webview', (e) => e.preventDefault())
  // The page cannot move or resize its window.
  wc.on('content-bounds-updated', (e) => e.preventDefault())
  win.on('page-title-updated', (e) => e.preventDefault())
  wc.on('console-message', (e) => {
    if (!told && saysBlocked(e.message, url)) blocked()
  })
  wc.on('render-process-gone', () => end('crashed'))
  wc.on('unresponsive', () => end('hung'))
  // At once: a page that hangs, or that wants to ask something first, has no say in it.
  win.on('close', () => end('closed'))

  await keepDragsIn(wc)
  if (!(await isCutOff(ses, wc))) return end('refused')
  if (isBackgroundMode()) win.minimize()
  else win.show()
  say('ready')
  watch(wc, say, end)
  let loadedAt = 0
  const load = (): void => {
    loadedAt = Date.now()
    void wc.loadURL(url).catch(() => undefined)
  }
  wc.on('dom-ready', () => void beside(wc, LINK_GUARD))
  // The page tried to leave: an empty error page has taken its place. One that does so at once would go on for ever.
  wc.on('did-fail-load', (_e, code, _text, failed, isMainFrame) => {
    if (!isMainFrame || code === ERR_ABORTED) return
    if (isOnline(failed, url)) blocked()
    if (Date.now() - loadedAt > 2000) load()
    else end('left')
  })
  load()
}

/** The page is still there: Electron stopped it, or it changed its mind. */
const ERR_ABORTED = -3

/** Runs code in a world of its own, where the page cannot change what it does. */
const beside = (wc: WebContents, code: string): Promise<unknown> => wc.executeJavaScriptInIsolatedWorld(1, [{ code }]).catch(() => undefined)

/**
 * Nothing can be dragged out of the window, where another program would open the link or take the file. Decided outside the
 * page, for its frames too. The page is told that the drag was cancelled: until then it gets no mouse.
 */
async function keepDragsIn(wc: WebContents): Promise<void> {
  wc.debugger.attach()
  wc.debugger.on('message', (_e, method, params) => {
    if (method === 'Input.dragIntercepted') void wc.debugger.sendCommand('Input.dispatchDragEvent', { type: 'dragCancel', x: 0, y: 0, data: params.data }).catch(() => undefined)
  })
  await wc.debugger.sendCommand('Input.setInterceptDrags', { enabled: true })
}

/** Reads back what keeps the page from the network. */
async function isCutOff(ses: Session, wc: WebContents): Promise<boolean> {
  // Not the app's own data folder.
  if (!previewFolderOf(basename(app.getPath('userData')))) return false
  if (app.commandLine.getSwitchValue('host-resolver-rules') !== RESOLVER_RULES) return false
  if (!app.commandLine.getSwitchValue('enable-features').split(',').includes(ALLOWLIST_FEATURE)) return false
  if (wc.getWebRTCIPHandlingPolicy() !== WEBRTC_POLICY) return false
  for (const url of ['http://127.0.0.1:1234/', 'http://localhost/', 'https://example.com/', 'wss://example.com/']) {
    if ((await ses.resolveProxy(url)) !== DEAD_PROXY_READ) return false
  }
  // Known on this PC without a lookup, unless the rule is at work.
  return ses.resolveHost('localhost').then(() => false, () => true)
}

/** Ends the preview when its page hangs or takes too much memory. Electron's own 'unresponsive' only comes after a click or a key. */
function watch(wc: WebContents, say: (word: PreviewWord) => void, end: (word: PreviewWord) => void): void {
  let waiting = false
  // Ticks, not a clock: after the PC has slept, the page gets its time to answer.
  let unanswered = 0
  setInterval(() => {
    const kb = app.getAppMetrics().reduce((sum, p) => sum + (p.memory.privateBytes ?? p.memory.workingSetSize), 0)
    if (kb > MAX_MEMORY_KB) return end('memory')
    say('alive')
    if (waiting) {
      if (++unanswered >= HANG_TICKS) end('hung')
      return
    }
    waiting = true
    unanswered = 0
    void beside(wc, '0').then(() => {
      waiting = false
    })
  }, TICK_MS)
}
