// The preview: a visible window that shows the page of the open project (a file in it, or its local server), and
// collects the page's errors. The page is written by an AI and may be hostile. previewPolicy.ts has the rules it is held
// to; this file puts them on a session of the project's own before any page is opened. When one can't be put on, no
// page is opened.
import { app as electronApp, BrowserWindow, protocol, session as electronSession } from 'electron'
import { randomUUID } from 'node:crypto'
import { Readable } from 'node:stream'
import type { ReadableStream } from 'node:stream/web'
import type { PointedElement } from '@shared/pointed'
import { isBackgroundMode } from '../backgroundMode'
import { type PickEnd, PointPicker, type PointedPicture } from './pointPicker'
import {
  checkRoot,
  ClickGate,
  externalUrl,
  fileApp,
  fileHeaders,
  findProjectFile,
  formProblem,
  isAppUrl,
  isFrameUrl,
  isStranger,
  mayRequest,
  openFound,
  ownerInput,
  plainLine,
  PileWatch,
  plainText,
  POPUP_PROBLEM,
  PREVIEW_SCHEME,
  PreviewError,
  previewPartition,
  previewTitle,
  ProblemList,
  rangeOf,
  refusedProblem,
  requestProblem,
  scriptProblem,
  serverApp,
  shownUrl,
  STRANGERS_PROBLEM,
  type PreviewApp,
  type PreviewProblem,
  type PreviewTarget,
  UnsafePreviewError
} from './previewPolicy'

export { PreviewError, type PreviewProblem, type PreviewTarget } from './previewPolicy'

/** A window that doesn't close by itself this soon (a stuck page) is taken down. */
const CLOSE_LIMIT_MS = 1_000
/** A page that doesn't answer this soon before it is loaded again is stuck: its process is ended first. */
const ANSWER_LIMIT_MS = 1_000
/** Setting up prompt() takes no longer than this. */
const SETUP_LIMIT_MS = 2_000
/** open() and reload() wait no longer than this for a page to finish loading (it goes on loading). */
const LOAD_WAIT_MS = 10_000
/** Changes are told at most this often: a page can log errors without end. */
const TELL_EVERY_MS = 100
const MAX_DIALOG_TEXT = 4_000
/** A page that makes more happen than this within two seconds is ended: all of it passes through this process. */
const MAX_EVENTS = 10_000
/** The same while it closes: what is still waiting when it is ended has to be worked through before the window goes. */
const MAX_CLOSING_EVENTS = 2_000
/** How often it is checked that this process still gets its turn, how late that may be, and what is much too late. */
const BEAT_MS = 250
const LATE_MS = 150
/** The same while the window closes. */
const CLOSING_BEAT_MS = 50
const VERY_LATE_MS = 1_000
/** This process grows by more than this (bytes) when messages of a page pile up in it. */
const PILE = 30_000_000

/**
 * Parts of the web the page does without (Chromium's names): files and folders of the computer, a window that floats
 * over everything, devices, fonts and the colours on the screen. All of them ask for a permission too, which is refused.
 */
const OFF = 'FileSystemAccessLocal,DocumentPictureInPictureAPI,WebUSB,WebHID,Serial,WebBluetooth,FontAccess,EyeDropperAPI'

export interface PreviewState {
  open: boolean
  loading: boolean
  /** The page shown now: its path in the project or its address. */
  page?: string
  /** A sentence for the owner: the page did not load, crashed or stopped answering. */
  problem?: string
  /** The errors of the page shown now. */
  errors: PreviewProblem[]
}

/** The part of the page the owner clicked, or why there is none: a sentence, or null when they called it off. */
export type PointedPart = { element: PointedElement; picture: PointedPicture | null } | { message: string | null }

const NOT_PICKED: Record<PickEnd, string | null> = {
  cancelled: null,
  timeout: 'I waited two minutes for your click and then stopped. Press Point to try again.',
  navigated: 'The page was loaded again or changed, so I stopped waiting for your click. Press Point to try again.',
  crashed: 'The page crashed, so there was nothing to point at any more. Press F5 in the preview to open it again.',
  closed: 'The preview was closed, so I stopped waiting for your click.',
  failed: "I couldn't read that part of the page. The page may be busy: wait a moment, then press Point again.",
  busy: 'I was still finishing the last Point. Press Point again.'
}
/** How long after a pick a click still counts as the second one of a double click on the part. */
const DOUBLE_CLICK_MS = 600
const STUCK = 'The page stopped answering, so I can\'t point at anything in it. Press F5 in the preview to open it again.'

export interface PreviewDeps {
  /** The project folder. */
  root: string
  projectName: string
  /** Stands for the project and nothing else (its saved id or full path). The page's saved data belongs to it. */
  projectKey: string
  /** Opens a web or mail address in the owner's browser. Only ever gets addresses that externalUrl() let through. */
  openExternal: (url: string) => Promise<void> | void
  /** The window opened, closed, loaded, or its errors changed. */
  onState: (state: PreviewState) => void
  /** RULZ_BACKGROUND: the window must not come to the front. */
  background?: () => boolean
}

let schemeRegistered = false

/**
 * Gives the preview's own address the rights of a normal web address (relative links, saved data). Must run once, before
 * Electron is ready, and Electron takes only one such call: other schemes of the app would have to go in the same one.
 * No fetch and no service workers: a page opened as a file has neither in a browser.
 */
export function registerPreviewScheme(): void {
  protocol.registerSchemesAsPrivileged([{ scheme: PREVIEW_SCHEME, privileges: { standard: true, secure: true, stream: true } }])
  schemeRegistered = true
}

const sleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))
const reasonOf = (e: unknown): string => plainLine(e instanceof Error ? e.message : e, 200) || 'no reason given'

// ------------------------------------------------------------------------------------------------------------- session

/** What the session's guards ask the preview that uses it. */
interface Holder {
  root: string
  app: PreviewApp | null
  /** A frame from the internet has been in the window. */
  strangers: boolean
  close(): Promise<void>
  mayLoad(d: Electron.OnBeforeRequestListenerDetails): boolean
  addProblem(p: Omit<PreviewProblem, 'count'> | null): void
  mayWriteClipboard(url: string): boolean
  /** The page made something happen that is not an event of its window. */
  busy(): void
  onDownload(e: Electron.Event, item: Electron.DownloadItem): void
}

interface Guarded {
  ses: Electron.Session
  /** The preview that uses the session now. Without one every request is refused: a worker can outlive its window. */
  holder: Holder | null
  /** Put on every request that mayLoad() let through, and no page can see it. Older Electron versions sent a worker's requests past it. */
  stamp: string
}

const STAMP_HEADER = 'x-rulz-preview'

/** The guarded session of each project opened since the app started. The guards stay on for good. */
const sessions = new Map<string, Guarded>()

const answer = (status: number, text = ''): Response =>
  new Response(text, { status, headers: { 'Content-Type': 'text/plain; charset=utf-8', 'Content-Security-Policy': "default-src 'none'; sandbox", 'X-Content-Type-Options': 'nosniff', 'Cache-Control': 'no-store' } })

/** Serves one file of the project (see previewPolicy.ts for why pages in the project don't use file: addresses). */
async function serveFile({ holder, stamp }: Guarded, request: Request): Promise<Response> {
  const app = holder?.app
  if (!holder || app?.kind !== 'file') return answer(403)
  // Without the stamp mayLoad() has not seen it, and nothing says who asks.
  if (holder.strangers && request.headers.get(STAMP_HEADER) !== stamp) {
    holder.addProblem(STRANGERS_PROBLEM)
    return answer(403, 'The preview does not open this file.')
  }
  // A form that is sent shows the page it is sent to, as in a browser that has the page open as a file.
  if (!['GET', 'HEAD', 'POST'].includes(request.method)) return answer(405)
  if (request.method === 'POST') holder.addProblem(formProblem(request.url, app))
  try {
    const found = await findProjectFile(holder.root, request.url)
    if (found.kind === 'refused') {
      holder.addProblem(refusedProblem(request.url, app))
      return answer(403, 'The preview does not open this file.')
    }
    if (found.kind === 'missing') {
      holder.addProblem(requestProblem({ url: request.url, status: 404 }, app))
      return answer(404, `There is no "${shownUrl(request.url, app)}" in your project.`)
    }
    const file = await openFound(found.path)
    let body: ReadableStream | null = null
    try {
      const { size } = await file.stat()
      const headers = fileHeaders(found.path)
      const range = rangeOf(request.headers.get('range'), size)
      if (range === 'bad') return new Response(null, { status: 416, headers: { ...headers, 'Content-Range': `bytes */${size}` } })
      const { start, end } = range ?? { start: 0, end: size - 1 }
      headers['Content-Length'] = String(end - start + 1)
      if (range) headers['Content-Range'] = `bytes ${start}-${end}/${size}`
      if (request.method !== 'HEAD' && size > 0) body = Readable.toWeb(file.createReadStream({ start, end })) as ReadableStream
      return new Response(body as unknown as ConstructorParameters<typeof Response>[0], { status: range ? 206 : 200, headers })
    } finally {
      // The stream closes the file itself.
      if (!body) await file.close()
    }
  } catch {
    holder.addProblem(requestProblem({ url: request.url, status: 500 }, app))
    return answer(500)
  }
}

/** The project's session with every guard on it. Throws when one can't be put on; the session is then not used. */
function guardedSession(partition: string): Guarded {
  const known = sessions.get(partition)
  if (known) return known
  const ses = electronSession.fromPartition(partition)
  const g: Guarded = { ses, holder: null, stamp: randomUUID() }

  ses.webRequest.onBeforeRequest((d, callback) => {
    let ok = false
    try {
      ok = !!g.holder?.mayLoad(d)
    } catch {
      // refused
    }
    callback({ cancel: !ok })
  })
  ses.webRequest.onBeforeSendHeaders((d, callback) => callback({ requestHeaders: d.url.startsWith(`${PREVIEW_SCHEME}:`) ? { ...d.requestHeaders, [STAMP_HEADER]: g.stamp } : d.requestHeaders }))
  // A project file's problems are told where it is served, which also sees what workers ask for.
  const fromServer = (r: { url: string; status?: number; error?: string }): void => {
    const app = g.holder?.app
    if (app?.kind === 'server') g.holder!.addProblem(requestProblem(r, app))
  }
  ses.webRequest.onCompleted((d) => fromServer({ url: d.url, status: d.statusCode }))
  ses.webRequest.onErrorOccurred((d) => {
    // The page itself: the window says so (did-fail-load).
    if (d.resourceType !== 'mainFrame') fromServer({ url: d.url, error: d.error })
  })
  if (ses.protocol.isProtocolHandled(PREVIEW_SCHEME)) ses.protocol.unhandle(PREVIEW_SCHEME)
  ses.protocol.handle(PREVIEW_SCHEME, (request) => serveFile(g, request))

  // Camera, microphone, location, notifications, devices, screen, full screen ...: all refused. Only copying to the
  // clipboard right after a click stays, or every "Copy" button would look broken.
  const mayUse = (permission: string, url: string): boolean => {
    g.holder?.busy()
    return permission === 'clipboard-sanitized-write' && !!g.holder?.mayWriteClipboard(url)
  }
  ses.setPermissionRequestHandler((_wc, permission, callback, details) => callback(mayUse(permission, details.requestingUrl)))
  ses.setPermissionCheckHandler((_wc, permission, origin) => mayUse(permission, origin))
  ses.setDevicePermissionHandler(() => false)
  ses.setDisplayMediaRequestHandler((_request, callback) => callback(null))
  ses.setBluetoothPairingHandler((_details, callback) => callback({ confirmed: false }))
  ses.on('select-hid-device', (e, _details, callback) => (e.preventDefault(), callback()))
  ses.on('select-usb-device', (e, _details, callback) => (e.preventDefault(), callback()))
  ses.on('select-serial-port', (e, _ports, _wc, callback) => (e.preventDefault(), callback('')))
  ses.on('file-system-access-restricted', (e, _details, callback) => (e.preventDefault(), callback('deny')))
  ses.on('will-download', (e, item) => (g.holder ? g.holder.onDownload(e, item) : e.preventDefault()))
  // Its word lists would be fetched from the internet.
  ses.setSpellCheckerEnabled(false)

  sessions.set(partition, g)
  return g
}

// -------------------------------------------------------------------------------------------------------------- window

type DialogAnswer = { ok: boolean; text: string }
const NO: DialogAnswer = { ok: false, text: '' }

/** One per open project. */
export class PreviewWindow {
  private win: BrowserWindow | null = null
  private session: Guarded | null = null
  private readonly holder: Holder
  private app: PreviewApp | null = null
  private readonly clicks = new ClickGate()
  private readonly problems = new ProblemList()
  private readonly title: string

  /** Counts open() and close(): one that was overtaken by a later one gives up. */
  private turn = 0
  private closes = 0
  /** Set from the moment the window is closing until it is gone. */
  private closing: { done: Promise<void>; finish: () => void; timer: ReturnType<typeof setTimeout>; beat: ReturnType<typeof setInterval> | null; until: number; cut: boolean } | null = null

  private loading = false
  private problem: string | undefined
  /** The app's page shown now, or the one that failed: what Reload loads. */
  private pageUrl = ''
  /** Our own page with the reason nothing else is shown. */
  private messageUrl: string | null = null
  /** The page the owner asked for has arrived. */
  private arrived = false
  /** Settles the load() that waits. */
  private loadEnded: (() => void) | null = null
  /** We end the page's process ourselves: not a crash to tell about. */
  private ending = false
  private stuck = false

  /** "Point", for the life of the window; null when its protocol could not be attached. */
  private picker: PointPicker | null = null
  /** The button of the click that picked an element is still down: letting go of it is not a click on the page either. */
  private pickedDown = false
  /** A click has picked a part; and until when the page doesn't get the mouse after that. */
  private clicked = false
  private quietUntil = 0
  private kept = false

  /** What the page made happen in the last two seconds. */
  private events = { since: 0, count: 0 }
  /** Checks that the page leaves this process some time. `at` and `cpu`: the last beat, and the page's processor time then. `late`: how things stood at the last beat, when that was late. */
  private beat: { timer: ReturnType<typeof setInterval>; at: number; cpu: number | null; late: { ms: number; cpu: number; memory: number; busy: boolean } | null; pile: PileWatch } | null = null
  /** Why we ended the page, said instead of "crashed". */
  private stoppedFor: string | null = null

  private dialog: BrowserWindow | null = null
  /** Boxes this page has opened, and whether the owner said no more of them. */
  private asked = 0
  private silenced = false
  private saving = false
  private teller: ReturnType<typeof setTimeout> | null = null

  constructor(private readonly deps: PreviewDeps) {
    this.title = previewTitle(deps.projectName)
    this.holder = {
      root: deps.root,
      app: null,
      strangers: false,
      close: () => this.close(),
      mayLoad: (d) => {
        this.holder.busy()
        return this.mayLoad(d)
      },
      addProblem: (p) => p && this.problems.add(p) && this.tell(),
      mayWriteClipboard: (url) => !!this.app && isAppUrl(url, this.app) && this.clicks.recent(),
      busy: () => void (this.win && this.busy(this.win.webContents)),
      onDownload: (e, item) => this.onDownload(e, item)
    }
  }

  get isOpen(): boolean {
    return !!this.win && !this.closing
  }

  state(): PreviewState {
    const open = this.isOpen
    return {
      open,
      loading: open && this.loading,
      ...(open && this.app && this.pageUrl ? { page: shownUrl(this.pageUrl, this.app) } : {}),
      ...(open && this.problem ? { problem: this.problem } : {}),
      errors: this.problems.list()
    }
  }

  /**
   * Shows a page, in the window that is already there or a new one, and brings it forward. Settles when the page has
   * loaded, failed to (state().problem says why) or the window was closed; at the latest after 10 seconds. Throws a
   * plain sentence (PreviewError) when the page may not be opened at all.
   */
  async open(target: PreviewTarget): Promise<void> {
    const closes = this.closes
    await checkRoot(this.deps.root)
    const app = target.kind === 'file' ? await fileApp(this.deps.root, target.rel) : serverApp(target.url)
    if (closes !== this.closes) return
    // Only now: a page that may not be opened must not call off one that is on its way.
    const turn = ++this.turn
    const overtaken = (): boolean => turn !== this.turn
    if (this.closing) await this.closing.done
    if (overtaken()) return

    let g: Guarded
    try {
      if (!schemeRegistered) throw new Error('its address was not registered when the app started')
      g = guardedSession(previewPartition(this.deps.projectKey))
      // The same project opened again while its last preview is still closing: one window at a time uses the session.
      while (g.holder && g.holder !== this.holder) await g.holder.close()
    } catch (e) {
      throw this.unsafe(e)
    }
    if (overtaken()) return

    this.picker?.cancel('navigated')
    this.dismissDialog()
    if (this.win) {
      await this.endStuckPage()
      if (overtaken() || !this.win) return
    }
    this.setApp(app)
    if (!this.win) {
      g.holder = this.holder
      this.session = g
      try {
        this.win = this.create(g)
      } catch (e) {
        g.holder = null
        this.session = null
        this.setApp(null)
        throw this.unsafe(e)
      }
      this.bringForward()
      await this.giveBackPrompt(this.win)
      // Also when overtaken: the later open() uses this window as it is. Closed meanwhile, it may be gone already.
      if (this.win && this.isOpen && !this.win.isDestroyed()) this.addPicker(this.win.webContents)
      if (overtaken() || !this.win) return
    } else this.bringForward()
    // The server's files as they are now, not as they were before the agent changed them.
    if (app.kind === 'server') await Promise.race([g.ses.clearCache().catch(() => undefined), sleep(ANSWER_LIMIT_MS)])
    if (overtaken() || !this.win) return
    await this.load(app.startUrl)
  }

  /** Loads the page again, as it is now. */
  async reload(): Promise<void> {
    const turn = this.turn
    if (!this.isOpen || !this.pageUrl) return
    this.picker?.cancel('navigated')
    this.dismissDialog()
    await this.endStuckPage()
    if (turn !== this.turn || !this.isOpen) return
    if (this.arrived && !this.messageUrl && !this.win!.webContents.isCrashed()) await this.load(this.pageUrl, true)
    else await this.load(this.pageUrl)
  }

  /**
   * Waits for the owner to click a part of the page. Throws a plain sentence when there is nothing to point at now. A
   * second call calls off the first: the app's window may have been loaded again, and lost its answer.
   */
  async point(): Promise<PointedPart> {
    const { win, picker } = this
    if (!win || !this.isOpen) throw new PreviewError('The preview is closed. Open your page again, then press Point.')
    if (this.dialog) throw new PreviewError('The page is asking you something. Answer that in the preview first, then press Point.')
    if (win.webContents.isCrashed()) throw new PreviewError('The page crashed, so there is nothing to point at. Press F5 in the preview to open it again.')
    if (this.stuck) throw new PreviewError(STUCK)
    if (this.loading) throw new PreviewError('The page is still loading. Wait a moment, then press Point again.')
    if (!this.arrived) throw new PreviewError('The page did not load, so there is nothing to point at. Press F5 in the preview to try again.')
    if (!picker) throw new PreviewError("I can't point at parts of this page, because the preview did not start properly. Close the preview, then run your app again.")
    picker.cancel()
    const picked = picker.start()
    this.bringForward()
    // Escape only gets to the page's window when the keyboard is there.
    if (!this.background) win.webContents.focus()
    const r = await picked
    return r.ok ? { element: r.element, picture: r.picture } : { message: r.why === 'failed' && this.stuck ? STUCK : NOT_PICKED[r.why] }
  }

  cancelPoint(): void {
    this.picker?.cancel()
  }

  private addPicker(wc: Electron.WebContents): void {
    if (this.picker || !wc.debugger.isAttached()) return
    this.picker = new PointPicker(wc.debugger, {
      capture: async (rect) => {
        // Nothing is drawn in it.
        if (this.win?.isMinimized()) throw new Error('minimized')
        return wc.capturePage(rect)
      },
      pageName: (url) => (this.app ? shownUrl(url, this.app) : ''),
      onState: (state) => {
        if (state === 'reading') this.clicked = true
        if (state !== 'off') return
        // Whatever the owner did while picking was not meant for the page.
        this.clicks.forget()
        if (this.clicked) this.quietUntil = Date.now() + DOUBLE_CLICK_MS
        this.clicked = false
      }
    })
  }

  /**
   * Many people double-click everything. Once a part is picked the browser no longer takes the clicks, so the second one
   * would press the button that was only meant to be pointed at. The end of the first click goes through: the browser
   * waits for it, and would take the next one for it.
   */
  private keepsFromPage(type: string): boolean {
    if (type === 'mouseDown') this.kept = (this.picking && this.picker!.state !== 'picking') || Date.now() < this.quietUntil
    return this.kept && (type === 'mouseDown' || type === 'mouseUp')
  }

  private get picking(): boolean {
    return !!this.picker && this.picker.state !== 'off'
  }

  /** Closes the window; always, and soon, whatever the page does. Also calls off an open() that is on its way. */
  close(): Promise<void> {
    this.turn++
    this.closes++
    const win = this.win
    if (!win) return Promise.resolve()
    const starting = !this.closing
    const { done } = this.beginClose(win)
    // The page gets a moment to save its work.
    if (starting) win.close()
    return done
  }

  private unsafe(e: unknown): PreviewError {
    return new UnsafePreviewError(`The preview could not be opened safely (${reasonOf(e)}), so the page was not opened. You can open it in your browser instead.`)
  }

  private setApp(app: PreviewApp | null): void {
    this.app = app
    this.holder.app = app
  }

  private get background(): boolean {
    return this.deps.background?.() ?? isBackgroundMode()
  }

  private bringForward(): void {
    const win = this.win!
    if (this.background) {
      // On the taskbar, not in front of the user's work.
      if (!win.isVisible() && !win.isMinimized()) win.minimize()
      return
    }
    if (win.isMinimized()) win.restore()
    win.show()
    win.focus()
  }

  // ------------------------------------------------------------------------------------------------------- telling

  private tell(): void {
    this.teller ??= setTimeout(() => this.tellNow(), TELL_EVERY_MS)
  }

  private tellNow(): void {
    if (this.teller) clearTimeout(this.teller)
    this.teller = null
    try {
      this.deps.onState(this.state())
    } catch {
      // the app's window may already be gone
    }
  }

  /** Says why no page is shown (or what is wrong with it), and shows it in the window when that is empty. */
  private fail(problem: string): void {
    this.problem = problem
    this.tell()
    if (this.arrived || !this.isOpen) return
    this.loadEnded?.()
    const url = messagePage(problem)
    this.messageUrl = url
    // Not from inside the event that told of the failure.
    setImmediate(() => {
      if (this.isOpen && this.messageUrl === url) this.win!.webContents.loadURL(url).catch(() => undefined)
    })
  }

  // ------------------------------------------------------------------------------------------------------- loading

  private async load(url: string, again = false): Promise<void> {
    const win = this.win!
    this.picker?.cancel('navigated')
    this.arrived = false
    this.stuck = false
    this.messageUrl = null
    this.problem = undefined
    this.pageUrl = url
    this.asked = 0
    this.silenced = false
    this.problems.clear()
    this.tell()
    // Not loadURL's own promise: that one also settles when the load before this one ends.
    this.loadEnded?.()
    const ended = new Promise<void>((r) => (this.loadEnded = r))
    if (again) win.webContents.reloadIgnoringCache()
    else win.loadURL(url).catch(() => undefined) // did-fail-load tells what went wrong
    let timer: ReturnType<typeof setTimeout> | undefined
    await Promise.race([ended, new Promise((r) => (timer = setTimeout(r, LOAD_WAIT_MS)))])
    clearTimeout(timer)
  }

  /** A page in an endless loop would also hold up the next one, which gets the same process. */
  private async endStuckPage(): Promise<void> {
    const wc = this.win!.webContents
    if (wc.isCrashed()) return
    const answers = await Promise.race([
      wc.mainFrame.executeJavaScript('1').then(
        () => true,
        () => true
      ),
      sleep(ANSWER_LIMIT_MS).then(() => false)
    ])
    if (answers || !this.win || wc.isDestroyed() || wc.isCrashed()) return
    this.ending = true
    try {
      const gone = new Promise<void>((r) => wc.once('render-process-gone', () => r()))
      this.endProcess(wc)
      await Promise.race([gone, sleep(ANSWER_LIMIT_MS)])
    } finally {
      this.ending = false
    }
  }

  /** Takes a page's process down, also one that is in an endless loop. */
  private endProcess(wc: Electron.WebContents): void {
    try {
      wc.forcefullyCrashRenderer()
    } catch {
      // it may just have ended
    }
  }

  /**
   * A script that logs, moves the window or sets its title in an endless loop would keep this whole app busy with it, and
   * fill its memory (timers wouldn't even run), so the page is ended. While the window closes, the time limit of
   * beginClose() is kept here too, for when its timer does not get its turn.
   */
  private busy(wc: Electron.WebContents): void {
    const now = Date.now()
    if (now - this.events.since > 2_000) this.events = { since: now, count: 0 }
    if (++this.events.count < (this.closing ? MAX_CLOSING_EVENTS : MAX_EVENTS) && !(this.closing && now > this.closing.until)) return
    this.events.count = -Infinity // once is enough
    this.stop(wc)
  }

  private stop(wc: Electron.WebContents): void {
    if (this.closing) return this.cutShort()
    this.stoppedFor = 'The page kept the preview busy without end (with messages or log lines, for example), so the preview stopped it. Press F5 to open it again.'
    this.endProcess(wc)
  }

  /** The page has had its moment to close: its process is ended and the window taken down, once. */
  private cutShort(): void {
    const { win, closing } = this
    if (!win || !closing || closing.cut || win.isDestroyed()) return
    closing.cut = true
    this.endProcess(win.webContents)
    // Not at once: this may run inside an event of that very window. What still waits from the page goes with the window.
    setImmediate(() => {
      if (!win.isDestroyed()) win.destroy()
    })
  }

  /**
   * A page gets a moment to save its work when its window closes, but not one that keeps this process from its turn: then
   * the time limit of beginClose() comes seconds late as well. Late once is enough here, when the page is busy.
   */
  private watchClosing(wc: Electron.WebContents): void {
    const cpu = this.cpuOf(wc)
    if (cpu === null) return
    const from = Date.now()
    const beat = this.beat
    const passed = beat ? from - beat.at : 0
    // It was at it already, or is right now.
    if (beat?.late?.busy) return this.cutShort()
    if (beat && beat.cpu !== null && passed - BEAT_MS > LATE_MS && cpu - beat.cpu >= passed / 2 / 1000) return this.cutShort()
    let at = from
    this.closing!.beat = setInterval(() => {
      if (wc.isDestroyed()) return
      const now = Date.now()
      const ms = now - at - CLOSING_BEAT_MS
      at = now
      if (ms <= LATE_MS) return
      const used = this.cpuOf(wc)
      if (used !== null && used - cpu >= (now - from) / 2 / 1000) this.cutShort()
    }, CLOSING_BEAT_MS)
  }

  /**
   * Not everything a page can send without end is an event (messages between its workers, window.name ...). So the page is
   * also ended when this process gets its turn late twice in a row while the page's own processes are busy, and its
   * memory fills up or it is very late. Late alone may only mean a busy computer. Memory that goes on filling up is enough
   * without that (see PileWatch): where messages are taken in as fast as they come, this process is hardly late.
   */
  private watch(wc: Electron.WebContents): void {
    const timer = setInterval(() => {
      const beat = this.beat
      if (!beat || wc.isDestroyed()) return
      const now = Date.now()
      const passed = now - beat.at
      const ms = passed - BEAT_MS
      const before = beat.late
      const cpu = this.cpuOf(wc)
      const busy = cpu !== null && beat.cpu !== null && cpu - beat.cpu >= passed / 2 / 1000
      beat.at = now
      beat.cpu = cpu
      if (beat.pile.endless(now, process.memoryUsage.rss(), () => cpu)) return this.stop(wc)
      beat.late = cpu === null || ms <= LATE_MS ? null : { ms, cpu, memory: process.memoryUsage.rss(), busy }
      if (!before || !beat.late || beat.late.cpu - before.cpu < passed / 2 / 1000) return
      if (beat.late.memory - before.memory < PILE && Math.min(ms, before.ms) < VERY_LATE_MS) return
      beat.late = null
      this.stop(wc)
    }, BEAT_MS)
    this.beat = { timer, at: Date.now(), cpu: this.cpuOf(wc), late: null, pile: new PileWatch() }
  }

  private endWatch(): void {
    if (this.beat) clearInterval(this.beat.timer)
    this.beat = null
  }

  /** Processor time (seconds) the page's processes have used: its own, and those of its frames from elsewhere. */
  private cpuOf(wc: Electron.WebContents): number | null {
    try {
      const pids = new Set(wc.mainFrame.framesInSubtree.map((f) => f.osProcessId))
      return electronApp.getAppMetrics().reduce((sum, m) => sum + (pids.has(m.pid) ? (m.cpu.cumulativeCPUUsage ?? 0) : 0), 0)
    } catch {
      return null // a frame just went
    }
  }

  /** Counts every event the page causes, also the ones nobody listens to: they all take this process's time. */
  private countEvents(wc: Electron.WebContents): void {
    const emit = wc.emit
    wc.emit = (name: string | symbol, ...args: unknown[]): boolean => {
      // Tens of thousands of these can still wait when a page is ended, and going through them held up the whole app.
      if (this.closing?.cut && (name === 'console-message' || name === '-console-message')) return false
      // The owner's mouse and keys are not the page's doing.
      if (name !== 'input-event' && !(typeof name === 'string' && name.startsWith('before-'))) this.busy(wc)
      return (emit as (name: string | symbol, ...args: unknown[]) => boolean).call(wc, name, ...args)
    }
  }

  private mayLoad(d: Electron.OnBeforeRequestListenerDetails): boolean {
    const app = this.app
    if (!app) return false
    if (d.resourceType === 'mainFrame' && this.messageUrl !== null && d.url === this.messageUrl) return true
    const frames: string[] = []
    try {
      // A frame that moves to a page of the app may have shown something else before: only the frames around it count.
      for (let f = d.resourceType === 'subFrame' ? d.frame?.parent : d.frame; f; f = f.parent) frames.push(f.url)
    } catch {
      return d.initiatorOrigin === app.origin
    }
    const ok = mayRequest({ url: d.url, resourceType: d.resourceType, initiatorOrigin: d.initiatorOrigin, frames, strangers: this.holder.strangers }, app)
    // It may well be a frame of the app itself, so the owner hears why. (A page from the internet has no business here.)
    if (!ok && this.holder.strangers && (d.initiatorOrigin ?? 'null') === 'null' && isAppUrl(d.url, app)) this.holder.addProblem(STRANGERS_PROBLEM)
    return ok
  }

  /** A link that leads out of the app: to the owner's browser after a click, otherwise nowhere. */
  private leave(url: string): void {
    const clean = externalUrl(url)
    if (!clean || !this.clicks.take()) return
    void (async () => this.deps.openExternal(clean))().catch(() => undefined)
  }

  private onDownload(e: Electron.Event, item: Electron.DownloadItem): void {
    // Only what the owner's click started, one per click and one at a time, and always through the system's "Save as" window: Electron
    // shows it for every download that is not given a path.
    if (!this.isOpen || this.saving || this.background || !this.clicks.takeForFile()) return e.preventDefault()
    this.saving = true
    item.once('done', () => (this.saving = false))
    item.setSaveDialogOptions({ title: `Save a file from "${this.title}"` })
  }

  // ------------------------------------------------------------------------------------------------------ window

  private create(g: Guarded): BrowserWindow {
    const win = new BrowserWindow({
      show: false,
      width: 1100,
      height: 780,
      minWidth: 320,
      minHeight: 240,
      title: this.title,
      backgroundColor: '#ffffff',
      fullscreenable: false,
      autoHideMenuBar: true,
      webPreferences: {
        session: g.ses,
        sandbox: true,
        contextIsolation: true,
        nodeIntegration: false,
        nodeIntegrationInWorker: false,
        nodeIntegrationInSubFrames: false,
        webviewTag: false,
        webSecurity: true,
        allowRunningInsecureContent: false,
        navigateOnDragDrop: false,
        safeDialogs: true,
        disableBlinkFeatures: OFF,
        spellcheck: false,
        autoplayPolicy: 'document-user-activation-required'
      }
    })
    try {
      win.setMenu(null)
      this.guard(win)
      this.listen(win)
      return win
    } catch (e) {
      this.endWatch()
      win.destroy()
      throw e
    }
  }

  private guard(win: BrowserWindow): void {
    const wc = win.webContents
    // WebRTC goes past the request filter. This leaves it no direct traffic (UDP), so it doesn't give away the computer's
    // addresses either.
    wc.setWebRTCIPHandlingPolicy('disable_non_proxied_udp')
    if (this.background) wc.setAudioMuted(true)

    wc.setWindowOpenHandler(({ url, postBody }) => {
      if (url === '' || url === 'about:blank') this.holder.addProblem(POPUP_PROBLEM)
      else if (!this.app || !isAppUrl(url, this.app)) this.leave(url)
      else if (!postBody) setImmediate(() => this.isOpen && wc.loadURL(url).catch(() => undefined))
      return { action: 'deny' }
    })
    // Before anything of the frame's page is there. Not undone when the frame goes: a worker of it may take a moment to.
    const meet = (d: { url: string; isMainFrame: boolean }): void => {
      if (!d.isMainFrame && this.app && isStranger(d.url, this.app)) this.holder.strangers = true
    }
    wc.on('did-start-navigation', meet)
    wc.on('did-redirect-navigation', meet)
    wc.on('will-frame-navigate', (e) => {
      if (this.app && (e.isMainFrame ? isAppUrl(e.url, this.app) : isFrameUrl(e.url, this.app))) return
      e.preventDefault()
      if (e.isMainFrame) this.leave(e.url)
    })
    wc.on('will-redirect', (e) => {
      if (this.app && (e.isMainFrame ? isAppUrl(e.url, this.app) : isFrameUrl(e.url, this.app))) return
      e.preventDefault()
      if (e.isMainFrame) this.fail(`Your app sends the preview on to another address (${plainLine(e.url, 100)}), which the preview does not follow. Open the app in your browser for that.`)
    })
    wc.on('will-attach-webview', (e) => e.preventDefault())
    // "Leave site?" never holds up a close, a reload or a move.
    wc.on('will-prevent-unload', (e) => e.preventDefault())
    // A page can't move, resize or cover things with the window.
    wc.on('content-bounds-updated', (e) => e.preventDefault())
    wc.on('login', (e, _details, _auth, callback) => (e.preventDefault(), callback()))
    wc.on('certificate-error', (e, _url, _error, _cert, callback) => (e.preventDefault(), callback(false)))
    // Without this Electron would send the first certificate it finds.
    wc.on('select-client-certificate', (e, _url, _list, callback) => (e.preventDefault(), (callback as (c?: Electron.Certificate) => void)()))
    wc.on('select-bluetooth-device', (e, _devices, callback) => (e.preventDefault(), callback('')))
    wc.on('before-mouse-event', (e, mouse) => {
      if (this.keepsFromPage(mouse.type)) e.preventDefault()
    })
    wc.on('input-event', (_e, input) => {
      if (input.type === 'mouseDown' || input.type === 'touchStart') this.pickedDown = this.picking
      const seen = ownerInput(input)
      // The page must not get a click's rights (a link to the browser, the clipboard) for one that only picked a part of it.
      if (this.picking) return
      if (seen && this.pickedDown && input.type !== 'rawKeyDown' && input.type !== 'keyDown') return
      if (seen) this.clicks.saw(seen)
    })
    this.countEvents(wc)
    this.watch(wc)
    this.takeOverDialogs(wc)
  }

  private listen(win: BrowserWindow): void {
    const wc = win.webContents
    win.on('page-title-updated', (e) => e.preventDefault())
    // The owner's X, the page's own window.close() or the app quitting.
    win.on('close', () => this.beginClose(win))
    win.on('closed', () => this.gone(win))

    wc.on('did-start-loading', () => this.setLoading(true))
    wc.on('did-stop-loading', () => {
      this.setLoading(false)
      if (this.arrived) this.loadEnded?.()
    })
    wc.on('did-start-navigation', (d) => {
      if (!d.isMainFrame || d.isSameDocument || !this.app || !isAppUrl(d.url, this.app)) return
      this.problems.begin()
    })
    wc.on('did-navigate', (_e, url) => {
      if (!this.app || !isAppUrl(url, this.app)) return
      // Going back must not end at our own empty page or message.
      if (!this.arrived) wc.navigationHistory.clear()
      this.arrived = true
      this.messageUrl = null
      this.stuck = false
      this.clicks.forget()
      this.pageUrl = url
      this.problem = undefined
      this.problems.arrive()
      this.tell()
    })
    wc.on('did-navigate-in-page', (_e, url, isMainFrame) => {
      if (!isMainFrame || !this.app || !isAppUrl(url, this.app)) return
      this.pageUrl = url
      this.tell()
    })
    wc.on('did-fail-load', (_e, code, description, _url, isMainFrame) => {
      // -3: the page moved on to another address by itself.
      if (!isMainFrame || code === -3 || this.messageUrl) return
      this.arrived = false
      if (code === -20) return this.fail('The page tried to go somewhere outside your app, so the preview stopped it. Press F5 to go back to your app.')
      if (code === -102) return this.fail("Your app's server is not answering. It may still be starting, or it has stopped. Press F5 to try again.")
      if (code <= -200 && code > -300) return this.fail("Your app's address uses a certificate this computer does not trust, so the preview did not open it.")
      this.fail(`The page could not be loaded (${plainLine(description || `error ${code}`, 80)}). Press F5 to try again.`)
    })
    wc.on('render-process-gone', (_e, d) => {
      this.picker?.cancel('crashed')
      this.dismissDialog()
      if (this.ending || this.closing || d.reason === 'clean-exit') return
      this.arrived = false
      this.fail(this.stoppedFor ?? 'The page crashed. Press F5 to open it again.')
      this.stoppedFor = null
    })
    wc.on('unresponsive', () => {
      // A page that waits for an answer to its own question is not stuck.
      if (this.dialog || this.closing) return
      this.stuck = true
      this.picker?.cancel('failed')
      this.problem = 'The page stopped answering: a script in it may be stuck in an endless loop. Press F5 to open it again, or close the preview.'
      win.setTitle(`${this.title} (not answering)`)
      this.tell()
    })
    const answering = (): void => {
      if (win.isDestroyed()) return
      if (win.getTitle() !== this.title) win.setTitle(this.title)
    }
    wc.on('responsive', () => {
      this.stuck = false
      this.problem = undefined
      answering()
      this.tell()
    })
    wc.on('did-start-navigation', answering)
    wc.on('console-message', (e) => {
      if (e.level !== 'error' || !this.app) return
      let frameUrl: string | undefined
      try {
        frameUrl = e.frame?.url
      } catch {
        // the frame is gone
      }
      const p = scriptProblem({ level: e.level, message: e.message, sourceId: e.sourceId, lineNumber: e.lineNumber, frameUrl }, this.app)
      if (p && this.problems.add(p)) this.tell()
    })
    wc.on('before-input-event', (e, input) => {
      if (input.type !== 'keyDown' || input.alt) return
      const key = input.key.toLowerCase()
      if (key === 'escape' && this.picking) this.picker!.cancel()
      else if (key === 'f5' || (input.control && key === 'r')) void this.reload().catch(() => undefined)
      else if (!input.control) return
      else if (key === '+' || key === '=') wc.setZoomLevel(Math.min(5, wc.getZoomLevel() + 0.5))
      else if (key === '-') wc.setZoomLevel(Math.max(-5, wc.getZoomLevel() - 0.5))
      else if (key === '0') wc.setZoomLevel(0)
      else return
      e.preventDefault()
    })
  }

  private setLoading(loading: boolean): void {
    this.loading = loading
    this.tell()
  }

  /** From here on the window goes, by itself or after a moment by force. */
  private beginClose(win: BrowserWindow): { done: Promise<void> } {
    if (this.closing) return this.closing
    let finish = (): void => undefined
    const done = new Promise<void>((r) => (finish = r))
    const timer = setTimeout(() => this.cutShort(), CLOSE_LIMIT_MS)
    this.closing = { done, finish, timer, beat: null, until: Date.now() + CLOSE_LIMIT_MS, cut: false }
    this.watchClosing(win.webContents)
    // What the page did before says nothing about how it closes.
    this.events = { since: Date.now(), count: 0 }
    this.picker?.cancel('closed')
    this.dismissDialog()
    return this.closing
  }

  /** The window is gone, however that came about. */
  private gone(win: BrowserWindow): void {
    if (this.win !== win) return
    const closing = this.closing
    if (closing) {
      clearTimeout(closing.timer)
      if (closing.beat) clearInterval(closing.beat)
    }
    this.endWatch()
    this.picker?.dispose()
    this.picker = null
    this.pickedDown = this.clicked = this.kept = false
    this.quietUntil = 0
    this.dismissDialog()
    this.win = null
    this.closing = null
    const g = this.session
    this.session = null
    if (g?.holder === this.holder) g.holder = null
    this.setApp(null)
    this.loading = false
    this.saving = false
    this.holder.strangers = false
    this.arrived = false
    this.stuck = false
    this.messageUrl = null
    this.pageUrl = ''
    this.problem = undefined
    // Not for the next page that crashes.
    this.stoppedFor = null
    try {
      // What the page saved, before the app might quit.
      g?.ses.flushStorageData()
    } catch {
      // written later by Chromium itself
    }
    this.loadEnded?.()
    this.loadEnded = null
    this.tellNow()
    closing?.finish()
  }

  // ----------------------------------------------------------------------------------------------- the page's questions

  /**
   * alert, confirm and prompt open a small window of ours. Electron asks through this internal event of its own, whose
   * usual handler always answers prompt() with "cancelled" and has system boxes for the other two; this one can also be
   * closed by us at any time. The page stays blocked until it is answered, as in a browser, and only gets the answer:
   * nothing is added to the page. Should the event be gone in a later Electron, its own boxes stay (without prompt).
   */
  private takeOverDialogs(wc: Electron.WebContents): void {
    const events = wc as unknown as NodeJS.EventEmitter
    if (events.listenerCount('-run-dialog') === 0) return
    events.removeAllListeners('-run-dialog')
    events.on('-run-dialog', (info: { dialogType?: string; messageText?: string; defaultPromptText?: string }, callback: (ok: boolean, text: string) => void) => {
      void this.ask(info)
        .catch(() => NO)
        .then((a) => {
          if (!wc.isDestroyed()) callback(a.ok, a.text)
        })
        .catch(() => undefined)
    })
    events.on('-cancel-dialogs', () => this.dismissDialog())
  }

  /**
   * Electron puts a prompt() that only throws an error over the browser's own in a page's main frame. The browser's own
   * is still there in a new empty frame, so a script that runs before the page's own takes it from one when it is first
   * needed. It is the page's own code from then on, with no more rights than any script in it. Without it (the DevTools
   * protocol did not answer) only prompt() is missing.
   */
  private async giveBackPrompt(win: BrowserWindow): Promise<void> {
    const wc = win.webContents
    const setUp = async (): Promise<void> => {
      // The protocol needs a page.
      await win.loadURL('about:blank')
      wc.debugger.attach('1.3')
      await wc.debugger.sendCommand('Page.enable')
      await wc.debugger.sendCommand('Page.addScriptToEvaluateOnNewDocument', { source: PROMPT_SCRIPT })
    }
    await Promise.race([setUp().catch(() => undefined), sleep(SETUP_LIMIT_MS)])
  }

  private dismissDialog(): void {
    const dialog = this.dialog
    this.dialog = null
    if (dialog && !dialog.isDestroyed()) dialog.destroy()
  }

  private async ask(info: { dialogType?: string; messageText?: string; defaultPromptText?: string }): Promise<DialogAnswer> {
    if (!this.isOpen || this.silenced || this.dialog) return NO
    const kind: DialogQuestion['kind'] = info.dialogType === 'prompt' || info.dialogType === 'confirm' ? info.dialogType : 'alert'
    this.asked++
    const box = new BrowserWindow({
      parent: this.win!,
      modal: true,
      show: false,
      width: 460,
      height: kind === 'prompt' ? 260 : 220,
      minWidth: 320,
      minHeight: 180,
      minimizable: false,
      maximizable: false,
      fullscreenable: false,
      title: this.title,
      // Nothing is kept, and nothing is shared with the page.
      webPreferences: { partition: 'preview-dialog', sandbox: true, contextIsolation: true, nodeIntegration: false, spellcheck: false }
    })
    this.dialog = box
    try {
      box.setMenu(null)
      box.on('page-title-updated', (e) => e.preventDefault())
      box.webContents.setWindowOpenHandler(() => ({ action: 'deny' }))
      box.webContents.on('will-frame-navigate', (e) => e.preventDefault())
      const closed = new Promise<null>((r) => {
        box.once('closed', () => r(null))
        box.webContents.once('render-process-gone', () => r(null))
      })
      const answered = (async () => {
        await box.loadURL(DIALOG_PAGE)
        // Over the page either way, but a page loaded again behind the owner's work must not take them away from it.
        if (this.background || !this.win?.isFocused()) box.showInactive()
        else box.show()
        const question = { kind, message: plainText(info.messageText, MAX_DIALOG_TEXT), value: plainText(info.defaultPromptText, MAX_DIALOG_TEXT), again: this.asked > 1 }
        return (await box.webContents.executeJavaScript(dialogScript(question))) as { ok: boolean; text: string; stop: boolean }
      })()
      answered.catch(() => undefined)
      const a = await Promise.race([answered, closed])
      if (a?.stop) this.silenced = true
      return a ? { ok: a.ok === true, text: kind === 'prompt' && a.ok ? String(a.text) : '' } : NO
    } finally {
      if (this.dialog === box) this.dialog = null
      const hadFocus = !box.isDestroyed() && box.isFocused()
      if (!box.isDestroyed()) box.destroy()
      if (hadFocus && this.isOpen && !this.background) this.win!.focus()
    }
  }
}

// ------------------------------------------------------------------------------------------------------- our own pages

const PROMPT_SCRIPT = `(() => {
  if (window !== top) return
  let own
  window.prompt = function prompt(...args) {
    if (!own) {
      const frame = document.createElement('iframe')
      document.documentElement.append(frame)
      own = frame.contentWindow.prompt
      frame.remove()
    }
    return own.apply(window, args)
  }
})()`

const STYLE = `:root{color-scheme:light dark}*{box-sizing:border-box}html,body{height:100%;margin:0}
body{font:14px/1.5 system-ui,"Segoe UI",sans-serif;background:Canvas;color:CanvasText}`

const page = (style: string, body: string): string =>
  `data:text/html;charset=utf-8,${encodeURIComponent(`<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'"><style>${STYLE}${style}</style>${body}`)}`

/** What the window shows when there is no page to show. */
function messagePage(text: string): string {
  const safe = text.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`)
  return page('body{display:grid;place-items:center;padding:32px}p{max-width:52ch;margin:0;font-size:16px;text-align:center}', `<p>${safe}</p>`)
}

const DIALOG_PAGE = page(
  `form{display:flex;flex-direction:column;gap:10px;height:100%;padding:14px 16px}#who{margin:0;opacity:.7;font-size:12px}
#what{flex:1;margin:0;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere}input[type=text]{width:100%;padding:6px 8px;font:inherit}
label{font-size:12px}.row{display:flex;gap:8px;justify-content:flex-end}button{min-width:84px;padding:5px 12px;font:inherit}[hidden]{display:none!important}`,
  `<form><p id="who"></p><p id="what"></p><input type="text" id="text" hidden><label id="again" hidden><input type="checkbox" id="stop"> Don't let this page ask again</label>
<div class="row"><button type="button" id="cancel" hidden>Cancel</button><button type="submit" id="ok">OK</button></div></form>`
)

interface DialogQuestion {
  kind: 'alert' | 'confirm' | 'prompt'
  message: string
  value: string
  again: boolean
}

/** Fills in our dialog's page and gives back the answer. The page's words only ever become text, never HTML or code. */
const dialogScript = (q: DialogQuestion): string => `((q) => new Promise((resolve) => {
  const at = (id) => document.getElementById(id)
  at('who').textContent = q.kind === 'alert' ? 'The page in the preview says:' : 'The page in the preview asks:'
  at('what').textContent = q.message
  at('cancel').hidden = q.kind === 'alert'
  at('text').hidden = q.kind !== 'prompt'
  at('text').value = q.value
  at('again').hidden = !q.again
  const done = (ok) => resolve({ ok, text: at('text').value, stop: at('stop').checked })
  document.querySelector('form').addEventListener('submit', (e) => { e.preventDefault(); done(true) })
  at('cancel').addEventListener('click', () => done(false))
  addEventListener('keydown', (e) => { if (e.key === 'Escape') done(false) })
  if (q.kind === 'prompt') { at('text').focus(); at('text').select() } else at('ok').focus()
}))(${JSON.stringify(q)})`
