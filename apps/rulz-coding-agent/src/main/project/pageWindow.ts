// Opens a page of the owner's app in a hidden, sandboxed window and collects what check_page reports.
// With steps (check_page's `actions`) it also tries the page out: clicks, types, picks, presses keys,
// waits and reloads in that same window, and says what each step did and what changed.
import { randomBytes } from 'node:crypto'
import { BrowserWindow, session as electronSession } from 'electron'
import { SCREENSHOT_MAX_SIDE } from '../../shared/pdf'
import { encodeRaster } from '../agent/imageProcess'
import { rasterOf } from './nativeImages'
import {
  fileUrlInside,
  isNetworkFileUrl,
  PAGE_ACT_SCRIPT,
  PAGE_COLLECT_SCRIPT,
  PAGE_SNAPSHOT_SCRIPT,
  popupScript,
  resolveTarget,
  textChanges,
  type PageAction,
  type PageBlocked,
  type PageCollected,
  type PageMessage,
  type PagePopup,
  type PageReport,
  type PageStepResult,
  type PageTarget
} from '../agent/pageCheck'

const PARTITION = 'check-page'
const LOAD_TIMEOUT_MS = 20_000
const SNAPSHOT_TIMEOUT_MS = 5_000
/** The whole check, load and steps together. */
const CHECK_LIMIT_MS = 60_000
/** One step's script in the page. */
const STEP_SCRIPT_TIMEOUT_MS = 5_000
/** Pause after each step so the page can react (re-render, start a navigation). */
const SETTLE_MS = 300
/** Longest wait for a page a step moved to (or reloaded) to finish loading. */
const NAVIGATION_TIMEOUT_MS = 10_000
const SETUP_TIMEOUT_MS = 3_000

/** Stop was pressed (or the time limit was reached) while waiting for the page. */
class Stopped extends Error {}

/** A bounded wait ran out of time (its own class, so a page script failing with the same words isn't taken for it). */
class TimedOut extends Error {}

/** Settles with `p`, or rejects with `what` after `ms`, or with Stopped as soon as `signal` fires. */
function bounded<T>(p: Promise<T>, ms: number, what: string, signal?: AbortSignal): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const settle = (): void => {
      clearTimeout(timer)
      signal?.removeEventListener('abort', onAbort)
    }
    const onAbort = (): void => {
      settle()
      reject(new Stopped())
    }
    const timer = setTimeout(() => {
      settle()
      reject(new TimedOut(what))
    }, ms)
    p.then(
      (v) => {
        settle()
        resolve(v)
      },
      (e: unknown) => {
        settle()
        reject(e)
      }
    )
    if (signal?.aborted) onAbort()
    else signal?.addEventListener('abort', onAbort, { once: true })
  })
}

/** Waits `ms`, or less when `signal` fires (at once when it already has). */
function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal?.aborted) return resolve()
    const done = (): void => {
      clearTimeout(t)
      signal?.removeEventListener('abort', done)
      resolve()
    }
    const t = setTimeout(done, ms)
    signal?.addEventListener('abort', done, { once: true })
  })
}

const LOOPBACK = /^(localhost|127(?:\.\d{1,3}){3}|\[::1\])$/i

const isLoopback = (url: string): boolean => {
  try {
    return LOOPBACK.test(new URL(url).hostname)
  } catch {
    return false
  }
}

/** A page on a local server (not a file in the project). */
const onServer = (target: PageTarget): boolean => /^https?:/i.test(target.allowedPrefix)

/**
 * Whether `url` is the app itself (its own server or project folder) or, for a page on a local server,
 * another server on this computer (a front end on one port often talks to its API on another). A page
 * opened from a file may not send to any web address.
 */
function isLocal(url: string, target: PageTarget): boolean {
  if (url.startsWith(target.allowedPrefix)) return true
  return onServer(target) && isLoopback(url)
}

/** Every request check_page's filters look at. */
const FILTER_URLS = { urls: ['http://*/*', 'https://*/*', 'ws://*/*', 'wss://*/*', 'file:///*', 'file://*/*'] }
/** The filter of a page whose files are limited (a coding practice page, a picture for the phone) looks at ftp too. */
const LIMITED_FILTER_URLS = { urls: [...FILTER_URLS.urls, 'ftp://*/*'] }

/** Requests that exist to send something (fetch/XHR, beacons, CSP reports), whatever their method. */
const SENDING_TYPES = new Set(['xhr', 'ping', 'cspReport', 'webSocket'])

/**
 * The request filter left on the check-page partition between checks: once a check is over nothing
 * there needs the internet, so anything that sends (not GET/HEAD, or fetch, beacons, WebSockets) to a
 * host that isn't this computer is cancelled. A service worker that outlived its check can't send out.
 */
function closedFilter(d: Electron.OnBeforeRequestListenerDetails, callback: (r: Electron.CallbackResponse) => void): void {
  const method = (d.method || 'GET').toUpperCase()
  const sends = /^wss?:/i.test(d.url) || SENDING_TYPES.has(d.resourceType) || (method !== 'GET' && method !== 'HEAD')
  callback(sends && !isLoopback(d.url) ? { cancel: true } : {})
}

/** Frames that show the page's own content: blank, inline (data:) or its own blobs. */
const OWN_FRAME = /^(about:|data:|blob:)/i

type StepOutcome = { ok: boolean; error?: string; notes?: string[] }

const ENDLESS = 'the page stopped answering (a script may be stuck in an endless loop)'

/** Why a script in the page failed: a real timeout is a stuck page; anything else is the script's own error. */
const scriptProblem = (e: unknown, what: string): string => {
  const message = e instanceof Error ? e.message : String(e)
  return e instanceof TimedOut ? ENDLESS : `${what}: ${message}`
}

export interface CheckPageOptions {
  /** A shorter time limit for the whole check. */
  limitMs?: number
  /**
   * Take a picture of the page when the steps are over (scaled down to SCREENSHOT_MAX_SIDE). Only check_page for a model that
   * can see pictures asks for it (true: a PNG or a JPEG), and the phone's picture of the app ('jpeg': always a JPEG, unless it
   * has see-through parts).
   */
  screenshot?: boolean | 'jpeg'
  /** The size of the page itself, without the window's frame. Unset (every check of the agent): a window of 1280x800. */
  size?: { width: number; height: number }
  /**
   * Which file: addresses the page, its frames, pictures, styles, scripts and so on may load, the page itself included. For the
   * phone's picture of the app: web requests keep the rules of a normal check. Unset: only files on other computers are refused.
   */
  allowFile?: (url: string) => Promise<boolean>
}

export async function checkPageInWindow(
  target: PageTarget,
  waitMs: number,
  signal?: AbortSignal,
  actions: PageAction[] = [],
  opts: CheckPageOptions = {}
): Promise<PageReport> {
  const limitMs = opts.limitMs ?? CHECK_LIMIT_MS
  const ses = electronSession.fromPartition(PARTITION)
  const report: PageReport = { url: target.url, title: '', messages: [], failedRequests: [], text: '', controls: [], visuals: 0 }

  // Stop ends the check at once; the time limit ends it too, but the report says so.
  const limit = new AbortController()
  const onStop = (): void => limit.abort()
  const stopped = (): boolean => !!signal?.aborted
  let limitTimer: ReturnType<typeof setTimeout> | undefined
  let win: BrowserWindow | undefined
  let wc!: Electron.WebContents
  /** What this check installed, so only that is taken down again. */
  const installed = { beforeRequest: false, completed: false, errorOccurred: false, debugger: false }
  let downloadsHooked = false
  /** The clearing before the page opens: it goes on after a stop that came during it. */
  let clearing: Promise<unknown> = Promise.resolve()
  const preventDownload = (e: Electron.Event): void => e.preventDefault()

  /** The step running now (1-based); 0 while the page loads. */
  let currentStep = 0
  /** The first load of the page is over (it loaded, failed or took too long). */
  let loaded = false
  /** Something that fails the running step from outside its script (a load that failed, WebRTC). */
  let stepProblem: string | undefined
  const seen = new Set<string>()
  const addFailure = (url: string, problem: string): void => {
    if (url.startsWith('devtools:') || url.startsWith('chrome-extension:') || seen.has(url)) return
    seen.add(url)
    report.failedRequests.push({ url, problem })
  }
  const addBlocked = (b: PageBlocked): void => {
    const list = (report.blocked ??= [])
    if (list.length >= 50 || list.some((x) => x.kind === b.kind && x.url === b.url && x.step === b.step)) return
    list.push(b)
  }
  const stepOf = (): number | undefined => (currentStep > 0 ? currentStep : undefined)
  const addPopup = (p: PagePopup): void => {
    const list = (report.popups ??= [])
    // A "Leave site?" question can be seen twice (the unload guard and the DevTools protocol).
    if (p.kind === 'leave' && list.some((x) => x.kind === 'leave' && x.step === p.step)) return
    if (list.length < 50) list.push(p)
  }
  const addMessage = (m: PageMessage): void => {
    // Counted per level: a page that logs warnings all the time must not hide its errors.
    if (report.messages.filter((x) => x.level === m.level).length >= 200) return
    if (currentStep > 0) m.step = currentStep
    report.messages.push(m)
  }

  /** The time limit (not Stop) ended the check: the step that was running fails, or the check itself. */
  const limitReached = (): void => {
    const why = `the check took more than ${limitMs / 1000} seconds, so it was ended`
    const running = currentStep > 0 ? report.steps?.[currentStep - 1] : undefined
    if (running && running.status === 'not run') {
      running.status = 'failed'
      running.error = why
    } else report.crashed ??= `${why}${loaded ? '' : ' (the page had not finished loading)'}.`
  }

  const blockedUrls = new Set<string>()
  /**
   * Data sent to the internet is cancelled: anything but GET/HEAD to another host always; while steps
   * run, also requests that exist to send something (fetch, beacons) whatever their method. Pictures,
   * styles and scripts from the web still load. A WebSocket can send anything once open, so it may only
   * reach this computer, and only from a page on a local server. Frames may only show the app itself.
   */
  const filter = (d: Electron.OnBeforeRequestListenerDetails, callback: (r: Electron.CallbackResponse) => void): void => {
    const url = d.url
    const block = (b: PageBlocked): void => {
      blockedUrls.add(url)
      addBlocked(b)
      callback({ cancel: true })
    }
    if (/^wss?:/i.test(url) || d.resourceType === 'webSocket') {
      if (onServer(target) && isLoopback(url)) return callback({})
      return block({ kind: 'request', url, method: 'WEBSOCKET', step: stepOf() })
    }
    // A coding practice page: nothing but its own folder's files, whatever the method or kind (a frame or picture
    // from a service on this computer could be read off the page or a screenshot).
    if (target.practiceFolder) {
      const kind = d.resourceType === 'subFrame' ? ('frame' as const) : ('request' as const)
      const method = (d.method || 'GET').toUpperCase()
      if (!/^file:/i.test(url)) return block({ kind, url, ...(kind === 'request' ? { method } : {}), step: stepOf() })
      void fileUrlInside(url, target.practiceFolder).then(
        (ok) => (ok ? callback({}) : block({ kind, url, ...(kind === 'request' ? { method } : {}), step: stepOf() })),
        () => block({ kind, url, ...(kind === 'request' ? { method } : {}), step: stepOf() })
      )
      return
    }
    if (opts.allowFile && /^file:/i.test(url)) {
      const refuse = (): void => block(d.resourceType === 'subFrame' ? { kind: 'frame', url, step: stepOf() } : { kind: 'request', url, method: (d.method || 'GET').toUpperCase(), step: stepOf() })
      void opts.allowFile(url).then((ok) => (ok ? callback({}) : refuse()), refuse)
      return
    }
    // A file on another computer (a network share) is never asked for, unless the project itself is there.
    if (!url.startsWith(target.allowedPrefix) && isNetworkFileUrl(url)) {
      return block(d.resourceType === 'subFrame' ? { kind: 'frame', url, step: stepOf() } : { kind: 'request', url, method: (d.method || 'GET').toUpperCase(), step: stepOf() })
    }
    if (d.resourceType === 'subFrame' && !url.startsWith(target.allowedPrefix)) return block({ kind: 'frame', url, step: stepOf() })
    const method = (d.method || 'GET').toUpperCase()
    if (method !== 'GET' && method !== 'HEAD') return isLocal(url, target) ? callback({}) : block({ kind: 'request', url, method, step: stepOf() })
    if (currentStep > 0 && SENDING_TYPES.has(d.resourceType) && !isLocal(url, target)) return block({ kind: 'request', url, method, step: stepOf() })
    callback({})
  }

  const token = `\u0001rulz-popup-${randomBytes(6).toString('hex')}:`
  let navigations = 0
  const navWaiters = new Set<() => void>()

  /**
   * A page opened from a file may not run workers while its files are limited: what a worker loads goes past the request
   * filter (seen in Electron 44: a worker's fetch of a file: address is never asked about), so it could read any file here.
   * Shared workers are switched off in the window (they are not among the page's own targets), the others held as they start.
   */
  const holdWorkers = (!!opts.allowFile || !!target.practiceFolder) && !onServer(target)
  /** Every worker, in the page and its frames, is held at its start and never let go; a frame is let go at once. */
  const HOLD = { autoAttach: true, waitForDebuggerOnStart: true, flatten: true }
  const onAttached = (p: { sessionId?: string; targetInfo?: { type?: string } }): void => {
    if (/worker/i.test(p.targetInfo?.type ?? 'worker')) return
    // A frame in a process of its own may start workers too, so it holds them itself before it goes on.
    wc.debugger
      .sendCommand('Target.setAutoAttach', HOLD, p.sessionId)
      .then(() => wc.debugger.sendCommand('Runtime.runIfWaitingForDebugger', {}, p.sessionId))
      .catch(() => undefined)
  }

  /** A real alert, confirm, prompt or "Leave site?" box (one the page replacements missed) is answered here. */
  const onDebuggerMessage = (_e: Electron.Event, method: string, params: { type?: string; message?: string; defaultPrompt?: string; sessionId?: string; targetInfo?: { type?: string } }): void => {
    if (method === 'Target.attachedToTarget') return onAttached(params)
    // A file field's dialog, which setUpWindow keeps off the screen.
    if (method === 'Page.fileChooserOpened') return addPopup({ kind: 'file', message: '', step: stepOf() })
    if (method !== 'Page.javascriptDialogOpening') return
    const type = params?.type
    const answer = String(params?.defaultPrompt ?? '')
    if (type === 'beforeunload') addPopup({ kind: 'leave', message: '', step: stepOf() })
    else {
      const kind = type === 'confirm' ? 'confirm' : type === 'prompt' ? 'prompt' : 'alert'
      addPopup({ kind, message: String(params?.message ?? ''), answer: kind === 'confirm' ? 'OK' : kind === 'prompt' ? answer : undefined, step: stepOf() })
    }
    wc.debugger.sendCommand('Page.handleJavaScriptDialog', { accept: true, promptText: answer }).catch(() => undefined)
  }

  /** From the page's replacements (popupScript): pop-ups, and the WebRTC and service workers it refused. */
  const onPageNote = (raw: string): void => {
    let p: { kind?: string; message?: unknown; answer?: string }
    try {
      p = JSON.parse(raw) as typeof p
    } catch {
      return // not ours after all
    }
    const message = String(p.message ?? '')
    if (p.kind === 'alert' || p.kind === 'confirm' || p.kind === 'prompt') addPopup({ kind: p.kind, message, answer: p.answer, step: stepOf() })
    else if (p.kind === 'print' || p.kind === 'file') addPopup({ kind: p.kind, message: '', step: stepOf() })
    else if (p.kind === 'webrtc') {
      const why = 'the page tried to open a WebRTC connection (RTCPeerConnection), which check_page refuses: it could send data to the internet past check_page\'s filter'
      addMessage({ level: 'error', message: `check_page: ${why}` })
      if (currentStep > 0) stepProblem ??= why
    } else if (p.kind === 'serviceworker') {
      addMessage({ level: 'warning', message: `check_page refused to register the service worker ${message}: it would keep running after the check` })
    }
  }

  const listen = (): void => {
    wc.on('will-navigate', (e, url) => {
      if (!url.startsWith(target.allowedPrefix)) {
        e.preventDefault()
        addBlocked({ kind: 'link', url, step: stepOf() })
      }
    })
    // A server's redirect (302) to an address outside the app is not followed, in the page or in a frame.
    wc.on('will-redirect', (e) => {
      if (e.url.startsWith(target.allowedPrefix)) return
      e.preventDefault()
      if (!e.isMainFrame) return addBlocked({ kind: 'frame', url: e.url, step: stepOf() })
      addBlocked({ kind: 'redirect', url: e.url, step: stepOf() })
      if (!loaded) report.loadError ??= `the address redirected to ${e.url}, which is outside the app, so check_page did not follow it`
    })
    wc.on('will-frame-navigate', (e) => {
      if (e.isMainFrame || e.url.startsWith(target.allowedPrefix) || OWN_FRAME.test(e.url)) return
      e.preventDefault()
      addBlocked({ kind: 'frame', url: e.url, step: stepOf() })
    })
    // A "Leave site?" guard (beforeunload) would cancel a reload or a move: leave without asking.
    wc.on('will-prevent-unload', (e) => {
      e.preventDefault()
      addPopup({ kind: 'leave', message: '', step: stepOf() })
    })
    wc.on('did-start-navigation', (d) => {
      if (d?.isMainFrame && !d.isSameDocument) for (const w of navWaiters) w()
    })
    wc.on('console-message', (e) => {
      if (typeof e.message === 'string' && e.message.startsWith(token)) return onPageNote(e.message.slice(token.length))
      const level = e.level === 'error' ? 'error' : e.level === 'warning' ? 'warning' : null
      if (!level) return
      // A request this check cancelled is reported once, as blocked.
      if (/ERR_BLOCKED_BY_CLIENT/.test(e.message) && [...blockedUrls].some((u) => e.message.includes(u) || (e.sourceId ?? '') === u)) return
      addMessage({ level, message: e.message, source: e.sourceId || undefined, line: e.lineNumber || undefined })
    })
    wc.on('did-navigate', (_e, url, code) => {
      navigations++
      report.url = url
      if (code > 0) report.status = code
    })
    wc.on('render-process-gone', (_e, d) => {
      report.crashed = `the page crashed (${d.reason}).`
    })
    wc.on('unresponsive', () => {
      report.crashed = 'the page stopped responding (a script may be stuck in an endless loop).'
    })
    wc.on('did-fail-load', (_e, code, description, url, isMainFrame) => {
      // -3 (ABORTED) is the page moving on to another address by itself.
      if (!isMainFrame || code === -3) return
      const what = `${description || `error ${code}`} (${url})`
      if (!loaded) report.loadError = what
      // Later (a step moved or reloaded the page) it fails that step; the rest of the report stays.
      else if (currentStep > 0) stepProblem ??= `the page did not load: ${what}`
      else report.crashed ??= `the page moved to another address, which did not load: ${what}.`
    })
  }

  /**
   * Answers alert, confirm, prompt and "Leave site?" through the DevTools protocol, in every frame, keeps
   * the dialog of a file field off the owner's screen, and
   * runs popupScript before the page's own scripts on every page this window loads. The protocol needs a
   * page loaded first: about:blank. Returns what went wrong, or null.
   */
  const setUpWindow = async (): Promise<string | null> => {
    try {
      await bounded(win!.loadURL('about:blank'), SETUP_TIMEOUT_MS, 'the blank page took too long to load', limit.signal)
      const dbg = wc.debugger
      dbg.attach('1.3')
      installed.debugger = true
      dbg.on('message', onDebuggerMessage)
      await bounded(dbg.sendCommand('Page.enable'), SETUP_TIMEOUT_MS, 'the DevTools protocol did not answer', limit.signal)
      await bounded(dbg.sendCommand('Page.addScriptToEvaluateOnNewDocument', { source: popupScript(token) }), SETUP_TIMEOUT_MS, 'the DevTools protocol did not answer', limit.signal)
      await bounded(dbg.sendCommand('Page.setInterceptFileChooserDialog', { enabled: true }), SETUP_TIMEOUT_MS, 'the DevTools protocol did not answer', limit.signal)
      if (holdWorkers) await bounded(dbg.sendCommand('Target.setAutoAttach', HOLD), SETUP_TIMEOUT_MS, 'the DevTools protocol did not answer', limit.signal)
      return null
    } catch (e) {
      if (e instanceof Stopped) throw e
      return e instanceof Error ? e.message : String(e)
    }
  }

  /** Waits for a page that is loading (a step moved or reloaded it) to finish, within a bound. */
  const waitForLoad = async (ms: number): Promise<void> => {
    if (!wc.isLoading?.()) return
    await bounded(new Promise<void>((resolve) => wc.once('did-stop-loading', () => resolve())), ms, 'slow', limit.signal).catch((e: unknown) => {
      if (e instanceof Stopped) throw e
    })
  }

  /** Runs a script in the page; 'moved' when the page started moving to another address first. */
  const inPage = async <T>(code: string): Promise<T | 'moved'> => {
    let onNav!: () => void
    const moved = new Promise<'moved'>((resolve) => {
      onNav = () => resolve('moved')
      navWaiters.add(onNav)
    })
    try {
      return await Promise.race([bounded(wc.executeJavaScript(code, true) as Promise<T>, STEP_SCRIPT_TIMEOUT_MS, 'no answer', limit.signal), moved])
    } finally {
      navWaiters.delete(onNav)
    }
  }

  const runStep = async (a: PageAction, result: PageStepResult): Promise<StepOutcome> => {
    if (a.do === 'wait') {
      await sleep((a.seconds ?? 1) * 1000, limit.signal)
      if (limit.signal.aborted) throw new Stopped()
      return { ok: true }
    }
    if (a.do === 'reload') {
      const done = new Promise<void>((resolve) => wc.once('did-stop-loading', () => resolve()))
      wc.reload()
      const slow = await bounded(done, LOAD_TIMEOUT_MS, 'slow', limit.signal).then(
        () => false,
        (e: unknown) => {
          if (e instanceof Stopped) throw e
          return true
        }
      )
      if (slow) return { ok: false, error: `the page took more than ${LOAD_TIMEOUT_MS / 1000} seconds to load again` }
      return { ok: true }
    }
    let req: { source: 'control' | 'css' | 'focus'; index: number }
    if (a.do === 'press' && !a.target) req = { source: 'focus', index: 0 }
    else {
      const found = await inPage<PageCollected>(`(${PAGE_COLLECT_SCRIPT})(${JSON.stringify(a.target ?? '')})`)
      if (found === 'moved') return { ok: false, error: 'the page moved to another address before this step could run' }
      const choice = resolveTarget(a.target ?? '', found)
      if ('error' in choice) return { ok: false, error: choice.error }
      result.what = choice.what
      req = { source: choice.source, index: choice.index }
    }
    const done = await inPage<StepOutcome>(`(${PAGE_ACT_SCRIPT})(${JSON.stringify({ ...req, action: a })})`)
    return done === 'moved' ? { ok: true } : done
  }

  /** Reads what the page shows into the report (within the time limit). */
  const snapshot = async (): Promise<void> => {
    try {
      const snap = (await bounded(wc.executeJavaScript(PAGE_SNAPSHOT_SCRIPT, true), SNAPSHOT_TIMEOUT_MS, 'no answer', limit.signal)) as Pick<PageReport, 'title' | 'text' | 'controls' | 'visuals'>
      Object.assign(report, snap)
    } catch (e) {
      if (e instanceof Stopped) throw e
      report.crashed ??= `${scriptProblem(e, 'reading the page failed')}.`
      throw e
    }
  }

  const ignoreSlow = (e: unknown): void => {
    if (e instanceof Stopped) throw e
  }

  /** The picture of the page, scaled down; leaves `screenshotProblem` when there is none. */
  const screenshot = async (): Promise<void> => {
    if (report.loadError || report.crashed) {
      report.screenshotProblem = 'the page did not load'
      return
    }
    if (!win || win.isDestroyed()) return
    try {
      const shot = await bounded(wc.capturePage(), SNAPSHOT_TIMEOUT_MS, 'slow', limit.signal)
      if (shot.isEmpty()) {
        report.screenshotProblem = 'the window had nothing to capture'
        return
      }
      report.screenshot = encodeRaster(rasterOf(shot), { maxSide: SCREENSHOT_MAX_SIDE, lossless: opts.screenshot !== 'jpeg' })
    } catch (e) {
      if (e instanceof Stopped) throw e
      report.screenshotProblem = e instanceof TimedOut ? 'the capture took too long' : 'the capture failed'
    }
  }

  const check = async (): Promise<void> => {
    if (actions.length) report.steps = actions.map((action) => ({ action, status: 'not run' }))
    // A check must not run beside a service worker (or data) the last one may have left.
    // Success is tracked on its own: a failure whose message is empty must still count as a failure.
    const storage = ses.clearStorageData()
    clearing = storage
    const cleared = await bounded(storage, SETUP_TIMEOUT_MS, 'slow', limit.signal).then(
      () => ({ ok: true as const }),
      (e: unknown) => {
        if (e instanceof Stopped) throw e
        const why = e instanceof TimedOut ? `it took more than ${SETUP_TIMEOUT_MS / 1000} seconds` : e instanceof Error ? e.message : String(e ?? '')
        return { ok: false as const, why: why || 'no reason given' }
      }
    )
    if (!cleared.ok) {
      report.crashed = `check_page could not clear the saved data (and service workers) left by an earlier check (${cleared.why}), so it did not open the page.`
      return
    }
    const cache = ses.clearCache()
    clearing = cache
    await bounded(cache, SETUP_TIMEOUT_MS, 'slow', limit.signal).catch(ignoreSlow)
    ses.setPermissionRequestHandler((_wc, _perm, callback) => callback(false))
    ses.on('will-download', preventDownload)
    downloadsHooked = true
    ses.webRequest.onBeforeRequest(target.practiceFolder || opts.allowFile ? LIMITED_FILTER_URLS : FILTER_URLS, filter)
    installed.beforeRequest = true
    ses.webRequest.onCompleted((d) => {
      if (d.statusCode >= 400 && d.resourceType !== 'mainFrame') addFailure(d.url, `status ${d.statusCode}`)
    })
    installed.completed = true
    ses.webRequest.onErrorOccurred((d) => {
      if (blockedUrls.has(d.url)) return
      if (d.error !== 'net::ERR_ABORTED' && d.resourceType !== 'mainFrame') addFailure(d.url, d.error)
    })
    installed.errorOccurred = true

    win = new BrowserWindow({
      show: false,
      width: opts.size?.width ?? 1280,
      height: opts.size?.height ?? 800,
      ...(opts.size ? { useContentSize: true } : {}),
      // paintWhenInitiallyHidden: the window is never shown, but it still paints, so capturePage() has real pixels to return.
      paintWhenInitiallyHidden: true,
      webPreferences: { partition: PARTITION, sandbox: true, contextIsolation: true, nodeIntegration: false, backgroundThrottling: false, ...(holdWorkers ? { disableBlinkFeatures: 'SharedWorker' } : {}) }
    })
    if (opts.size) {
      // Windows cuts a window off at the screen's size (a small laptop's is lower than a phone's page) unless its maximum is larger.
      win.setMaximumSize(opts.size.width * 2, opts.size.height * 2)
      win.setContentSize(opts.size.width, opts.size.height)
    }
    wc = win.webContents
    wc.setAudioMuted(true)
    // WebRTC is refused in the page; this keeps its traffic off direct UDP as well.
    wc.setWebRTCIPHandlingPolicy('disable_non_proxied_udp')
    wc.setWindowOpenHandler((d) => {
      if (d?.url) addBlocked({ kind: 'window', url: d.url, step: stepOf() })
      return { action: 'deny' }
    })

    // Without the DevTools protocol a real pop-up could show on the owner's screen and block the app.
    const problem = await setUpWindow()
    if (problem) {
      report.crashed = `check_page could not set up its window to answer pop-ups (alert, confirm) without showing them (${problem}), so it did not open the page.`
      return
    }
    listen()
    try {
      await bounded(win.loadURL(target.url), LOAD_TIMEOUT_MS, 'slow', limit.signal)
    } catch (e) {
      if (e instanceof Stopped) throw e
      // did-fail-load has the details of a failed page; a timeout is reported here.
      if (e instanceof TimedOut && !report.loadError) report.crashed = `the page took more than ${LOAD_TIMEOUT_MS / 1000} seconds to load.`
    }
    loaded = true
    if (report.loadError) return
    await sleep(waitMs, limit.signal)
    if (limit.signal.aborted) throw new Stopped()

    if (!report.steps) {
      await snapshot().catch(ignoreSlow)
      return
    }
    const steps = report.steps
    try {
      await snapshot()
    } catch (e) {
      ignoreSlow(e)
      return
    }
    const before = report.text
    for (let i = 0; i < steps.length; i++) {
      const result = steps[i]
      currentStep = i + 1
      stepProblem = undefined
      const navBefore = navigations
      let outcome: StepOutcome
      try {
        outcome = await runStep(result.action, result)
        // Let the page react, and finish loading where the step moved it.
        await sleep(SETTLE_MS, limit.signal)
        await waitForLoad(NAVIGATION_TIMEOUT_MS)
        if (limit.signal.aborted) throw new Stopped()
      } catch (e) {
        if (e instanceof Stopped) throw e
        outcome = { ok: false, error: report.crashed ?? scriptProblem(e, 'the step\'s script failed in the page') }
      }
      if (outcome.ok && stepProblem) outcome = { ok: false, error: stepProblem }
      const notes = [...(outcome.notes ?? [])]
      if (navigations > navBefore && result.action.do !== 'reload') notes.push(`the page moved to ${report.url}`)
      if (notes.length) result.notes = notes
      if (!outcome.ok) {
        result.status = 'failed'
        result.error = outcome.error ?? 'unknown problem'
        break
      }
      result.status = 'done'
      if (report.crashed) break
    }
    // The report shows the page as it is after the steps.
    try {
      await snapshot()
      report.changes = textChanges(before, report.text)
    } catch (e) {
      ignoreSlow(e)
    }
  }

  // Everything the check sets up is inside this try, so the finally below always takes it down again.
  try {
    // The time limit and Stop count from the start: clearing storage and setting up the window are inside them.
    limitTimer = setTimeout(() => limit.abort(), limitMs)
    if (signal?.aborted) limit.abort()
    else signal?.addEventListener('abort', onStop, { once: true })
    if (limit.signal.aborted) throw new Stopped()
    await check()
    // After the steps and the last look at the page, while its window still exists. A page that did not load has nothing to show.
    if (opts.screenshot) await screenshot()
  } catch (e) {
    if (!(e instanceof Stopped)) throw e
    // Stop: the session sees the stop itself. The time limit: the report says so.
    if (!stopped()) limitReached()
  } finally {
    clearTimeout(limitTimer)
    signal?.removeEventListener('abort', onStop)
    // Only a debugger this check attached is detached.
    try {
      if (installed.debugger && win && !win.isDestroyed() && wc.debugger.isAttached()) wc.debugger.detach()
    } catch {
      // the window may already be gone
    }
    if (win && !win.isDestroyed()) win.destroy()
    // A service worker outlives the window. The closed filter goes on first, before the storage (and the
    // worker) is cleared, and is never removed, so nothing that survives can send to the internet, not even
    // during the clear.
    // (A check stopped before its own filter went on opened nothing: the earlier closed filter still stands.)
    if (installed.beforeRequest) {
      ses.webRequest.onBeforeRequest(FILTER_URLS, closedFilter)
      // The page's files too: they would stay in memory until the next check, which clears them unread.
      await Promise.all([ses.clearStorageData(), ses.clearCache()].map((p) => bounded(p, SETUP_TIMEOUT_MS, 'slow').catch(() => undefined)))
    } else if (opts.screenshot === 'jpeg') {
      // An agent's check waits for a phone's picture to be gone (pageGate.ts) and starts right after: a clear still going then
      // would take what the check's own page saves.
      await bounded(clearing, SETUP_TIMEOUT_MS, 'slow').catch(() => undefined)
    }
    if (installed.completed) ses.webRequest.onCompleted(null)
    if (installed.errorOccurred) ses.webRequest.onErrorOccurred(null)
    if (downloadsHooked) ses.removeListener('will-download', preventDownload)
  }
  return report
}
