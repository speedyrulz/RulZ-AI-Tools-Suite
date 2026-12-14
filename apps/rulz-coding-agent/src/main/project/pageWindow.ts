// Opens a page of the owner's app in a hidden, sandboxed window and collects what check_page reports.
// With steps (check_page's `actions`) it also tries the page out: clicks, types, picks, presses keys,
// waits and reloads in that same window, and says what each step did and what changed.
import { randomBytes } from 'node:crypto'
import { BrowserWindow, session as electronSession } from 'electron'
import {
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
      reject(new Error(what))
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

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    const t = setTimeout(resolve, ms)
    signal?.addEventListener('abort', () => (clearTimeout(t), resolve()), { once: true })
  })
}

const LOOPBACK = /^(localhost|127(?:\.\d{1,3}){3}|\[::1\])$/i

/**
 * Whether a page may send data (anything but GET/HEAD) to `url`: its own server or project folder, and
 * for a page on a local server, other servers on this computer too (a front end on one port often talks
 * to its API on another). A page opened from a file may not send to any web address.
 */
function maySendTo(url: string, target: PageTarget): boolean {
  if (url.startsWith(target.allowedPrefix)) return true
  if (!/^https?:/i.test(target.allowedPrefix)) return false
  try {
    return LOOPBACK.test(new URL(url).hostname)
  } catch {
    return false
  }
}

type StepOutcome = { ok: boolean; error?: string; notes?: string[] }

export async function checkPageInWindow(target: PageTarget, waitMs: number, signal?: AbortSignal, actions: PageAction[] = []): Promise<PageReport> {
  const ses = electronSession.fromPartition(PARTITION)
  await ses.clearStorageData().catch(() => undefined)
  await ses.clearCache().catch(() => undefined)
  ses.setPermissionRequestHandler((_wc, _perm, callback) => callback(false))
  ses.on('will-download', (e) => e.preventDefault())

  // Stop ends the check at once; the time limit ends it too, but still reports what was done.
  const limit = new AbortController()
  const limitTimer = setTimeout(() => limit.abort(), CHECK_LIMIT_MS)
  const onStop = (): void => limit.abort()
  if (signal?.aborted) limit.abort()
  else signal?.addEventListener('abort', onStop, { once: true })
  const stopped = (): boolean => !!signal?.aborted

  const report: PageReport = { url: target.url, title: '', messages: [], failedRequests: [], text: '', controls: [], visuals: 0 }
  /** The step running now (1-based); 0 while the page loads. */
  let currentStep = 0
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
  const addPopup = (p: PagePopup): void => {
    const list = (report.popups ??= [])
    if (list.length < 50) list.push(p)
  }
  const stepOf = (): number | undefined => (currentStep > 0 ? currentStep : undefined)

  // Data sent to the internet (anything but GET/HEAD to another host) is cancelled; reading stays allowed,
  // so scripts and styles from the web still load.
  const blockedUrls = new Set<string>()
  ses.webRequest.onBeforeRequest({ urls: ['http://*/*', 'https://*/*', 'ws://*/*', 'wss://*/*'] }, (d, callback) => {
    // A WebSocket can send anything once open, so it may only reach this computer.
    if (/^wss?:/i.test(d.url)) {
      let local = false
      try {
        local = LOOPBACK.test(new URL(d.url).hostname)
      } catch {
        local = false
      }
      if (local) return callback({})
      blockedUrls.add(d.url)
      addBlocked({ kind: 'request', url: d.url, method: 'WEBSOCKET', step: stepOf() })
      return callback({ cancel: true })
    }
    const method = (d.method || 'GET').toUpperCase()
    if (method === 'GET' || method === 'HEAD' || maySendTo(d.url, target)) return callback({})
    blockedUrls.add(d.url)
    addBlocked({ kind: 'request', url: d.url, method, step: stepOf() })
    callback({ cancel: true })
  })
  ses.webRequest.onCompleted((d) => {
    if (d.statusCode >= 400 && d.resourceType !== 'mainFrame') addFailure(d.url, `status ${d.statusCode}`)
  })
  ses.webRequest.onErrorOccurred((d) => {
    if (blockedUrls.has(d.url)) return
    if (d.error !== 'net::ERR_ABORTED' && d.resourceType !== 'mainFrame') addFailure(d.url, d.error)
  })

  const win = new BrowserWindow({
    show: false,
    width: 1280,
    height: 800,
    webPreferences: { partition: PARTITION, sandbox: true, contextIsolation: true, nodeIntegration: false, backgroundThrottling: false }
  })
  const wc = win.webContents
  wc.setAudioMuted(true)
  wc.setWindowOpenHandler((d) => {
    if (d?.url) addBlocked({ kind: 'window', url: d.url, step: stepOf() })
    return { action: 'deny' }
  })
  const token = `\u0001rulz-popup-${randomBytes(6).toString('hex')}:`
  let earlyPopups = false
  let navigations = 0
  const navWaiters = new Set<() => void>()

  const listen = (): void => {
    wc.on('will-navigate', (e, url) => {
      if (!url.startsWith(target.allowedPrefix)) {
        e.preventDefault()
        addBlocked({ kind: 'link', url, step: stepOf() })
      }
    })
    wc.on('did-start-navigation', (d) => {
      if (d?.isMainFrame && !d.isSameDocument) for (const w of navWaiters) w()
    })
    wc.on('console-message', (e) => {
      if (typeof e.message === 'string' && e.message.startsWith(token)) {
        try {
          const p = JSON.parse(e.message.slice(token.length)) as PagePopup
          addPopup({ kind: p.kind, message: String(p.message ?? ''), answer: p.answer, step: stepOf() })
        } catch {
          // not ours after all
        }
        return
      }
      const level = e.level === 'error' ? 'error' : e.level === 'warning' ? 'warning' : null
      if (!level || report.messages.length >= 200) return
      // A request this check cancelled is reported once, as blocked.
      if (/ERR_BLOCKED_BY_CLIENT/.test(e.message) && [...blockedUrls].some((u) => e.message.includes(u) || (e.sourceId ?? '') === u)) return
      const m: PageMessage = { level, message: e.message, source: e.sourceId || undefined, line: e.lineNumber || undefined }
      if (currentStep > 0) m.step = currentStep
      report.messages.push(m)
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
      if (isMainFrame && code !== -3) report.loadError = `${description || `error ${code}`} (${url})`
    })
  }

  /**
   * Replaces alert, confirm and prompt before the page's own scripts run, on every page this window
   * loads (through the DevTools protocol, which needs a page loaded first: about:blank).
   */
  const setUpPopups = async (): Promise<void> => {
    try {
      await bounded(win.loadURL('about:blank'), SETUP_TIMEOUT_MS, 'slow', limit.signal)
      const dbg = wc.debugger
      dbg.attach('1.3')
      await bounded(dbg.sendCommand('Page.enable'), SETUP_TIMEOUT_MS, 'slow', limit.signal)
      await bounded(dbg.sendCommand('Page.addScriptToEvaluateOnNewDocument', { source: popupScript(token) }), SETUP_TIMEOUT_MS, 'slow', limit.signal)
      earlyPopups = true
    } catch (e) {
      if (e instanceof Stopped) throw e
    }
  }
  /** Without the DevTools protocol: replace them once the page has loaded (and after every move). */
  const installPopupsLate = async (): Promise<void> => {
    if (earlyPopups) return
    await bounded(wc.executeJavaScript(popupScript(token), true), 2_000, 'no answer', limit.signal).catch((e: unknown) => {
      if (e instanceof Stopped) throw e
    })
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
      return report.loadError ? { ok: false, error: `the page did not load again: ${report.loadError}` } : { ok: true }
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

  const snapshot = async (sig?: AbortSignal): Promise<void> => {
    const snap = (await bounded(wc.executeJavaScript(PAGE_SNAPSHOT_SCRIPT, true), SNAPSHOT_TIMEOUT_MS, 'no answer', sig)) as Pick<PageReport, 'title' | 'text' | 'controls' | 'visuals'>
    Object.assign(report, snap)
  }

  // Stop ends the check at once, whatever it is waiting for (the load, the wait, the page's answer);
  // the window is destroyed below, which also cancels the load. The session sees the stop itself.
  try {
    try {
      await setUpPopups()
      listen()
      await bounded(win.loadURL(target.url), LOAD_TIMEOUT_MS, 'slow', limit.signal)
    } catch (e) {
      if (e instanceof Stopped) return report
      // did-fail-load has the details of a failed page; a timeout is reported here.
      if ((e as Error).message === 'slow' && !report.loadError) report.crashed = `the page took more than ${LOAD_TIMEOUT_MS / 1000} seconds to load.`
    }
    if (report.loadError) {
      if (actions.length) report.steps = actions.map((action) => ({ action, status: 'not run' }))
      return report
    }
    try {
      await installPopupsLate()
      await sleep(waitMs, limit.signal)
      if (limit.signal.aborted) return report
    } catch (e) {
      if (e instanceof Stopped) return report
      throw e
    }

    if (actions.length) {
      const steps: PageStepResult[] = actions.map((action) => ({ action, status: 'not run' }))
      report.steps = steps
      let before = ''
      try {
        await snapshot(limit.signal)
        before = report.text
      } catch (e) {
        if (!(e instanceof Stopped)) report.crashed ??= 'the page stopped responding (a script may be stuck in an endless loop).'
        return report
      }
      for (let i = 0; i < steps.length; i++) {
        const result = steps[i]
        currentStep = i + 1
        const navBefore = navigations
        let outcome: StepOutcome
        try {
          outcome = await runStep(result.action, result)
          // Let the page react, and finish loading where the step moved it.
          await sleep(SETTLE_MS, limit.signal)
          await waitForLoad(NAVIGATION_TIMEOUT_MS)
          if (limit.signal.aborted) throw new Stopped()
        } catch (e) {
          if (stopped()) return report
          if (e instanceof Stopped) {
            result.status = 'failed'
            result.error = `the check reached its ${CHECK_LIMIT_MS / 1000}-second limit`
            break
          }
          outcome = { ok: false, error: report.crashed ?? 'the page stopped answering (a script may be stuck in an endless loop)' }
        }
        const notes = [...(outcome.notes ?? [])]
        if (navigations > navBefore && result.action.do !== 'reload') notes.push(`the page moved to ${report.url}`)
        if (navigations > navBefore) await installPopupsLate().catch(() => undefined)
        if (notes.length) result.notes = notes
        if (!outcome.ok) {
          result.status = 'failed'
          result.error = outcome.error ?? 'unknown problem'
          break
        }
        result.status = 'done'
        if (report.crashed) break
      }
      // The report shows the page as it is after the steps. (Stop still ends this at once.)
      try {
        await snapshot(signal)
        report.changes = textChanges(before, report.text)
      } catch (e) {
        if (e instanceof Stopped) return report
        report.crashed ??= 'the page stopped responding (a script may be stuck in an endless loop).'
      }
      return report
    }

    try {
      await snapshot(limit.signal)
    } catch (e) {
      if (e instanceof Stopped) return report
      report.crashed ??= 'the page stopped responding (a script may be stuck in an endless loop).'
    }
  } finally {
    clearTimeout(limitTimer)
    signal?.removeEventListener('abort', onStop)
    ses.webRequest.onBeforeRequest(null)
    ses.webRequest.onCompleted(null)
    ses.webRequest.onErrorOccurred(null)
    ses.removeAllListeners('will-download')
    try {
      if (wc.debugger?.isAttached()) wc.debugger.detach()
    } catch {
      // the window may already be gone
    }
    if (!win.isDestroyed()) win.destroy()
  }
  return report
}
