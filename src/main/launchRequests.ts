import { isSendData, type OpenAppRequest, type OutsideRequest } from '@shared/launchRequest'

// No runtime import of electron here: what it needs comes in as functions, so tests can load this file.

/** After the last start of a launcher opened only to start apps, it waits this long before it quits (as Launch does). */
export const HEADLESS_QUIT_DELAY_MS = 800
/** A start that has not settled in this time opens the window: a windowless launcher must never be left running. */
export const HEADLESS_LIMIT_MS = 10_000

export interface LaunchRequestDeps {
  /** Starts the app (AppManager.launch); rejects with the message to show when it is refused. */
  launch(id: string): Promise<void>
  /**
   * Sees the waiting Send to requests through (SendTo.run): resolves when nothing of them is open any more, gives each
   * problem to `refuse` as it comes, and rejects when they could not be read.
   */
  send?(refuse: (problem: OpenAppRequest) => void): Promise<void>
  /** Creates the window as a normal start does. Called at most once. */
  openWindow(): void
  /** The window exists and is not destroyed (it is destroyed during the wait at quit). */
  hasWindow(): boolean
  /** Brings the window forward (restore + focus). */
  showWindow(): void
  /** Tells the window to open an app's page and show why its start was refused. */
  sendOpenApp(request: OpenAppRequest): void
  quit(): void
  /** The last resort when even the window could not be opened: say so and exit. */
  fail(error: unknown): void
  log?(error: unknown): void
  /**
   * Called once, when the launcher first becomes one that stays (window or resident mode, not headless): the start-up
   * work (finding installs, the update check), the tray icon and the quick-launch shortcut.
   */
  interactive?(): void
}

type Mode = 'waiting' | 'headless' | 'resident' | 'window' | 'quitting'

function messageOf(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

/**
 * What the launcher does with a start asked for from outside its window: the taskbar's jump list
 * (`--rulz-launch=<id>`, for the first copy and for second copies handing over; null = a plain open), the tray menu
 * and the quick-launch box (startFromOutside, openFromOutside, showApp), and the shortcut of Send to (`--rulz-send`).
 *
 * | Mode     | How it begins                                   | Plain open          | App start                    | Refusal                         | Quits by itself              |
 * | -------- | ----------------------------------------------- | ------------------- | ---------------------------- | ------------------------------- | ---------------------------- |
 * | waiting  | before `start`                                  | held                | held                         | -                               | no                           |
 * | headless | first copy started from the jump list           | opens the window    | starts it, no window         | opens the window on its page    | 800 ms after the last start; |
 * |          |                                                 |                     |                              |                                 | a 10 s start opens the window |
 * | resident | `--rulz-tray` with the tray on and its icon made | opens the window    | starts it, window untouched  | opens the window on its page    | never                        |
 * | window   | a normal start, or any of the above opening it   | brings it forward   | starts it, window untouched  | brings it forward on its page   | never                        |
 * |          |                                                 | (shows a hidden one) |                              | (shows a hidden one)            |                              |
 * | quitting | the headless quit, or the quit that went through | dropped             | dropped                      | dropped                         | -                            |
 *
 * A send (`{ send: true }`) goes the same way: held while waiting, dropped while quitting, and otherwise the question is
 * asked without touching the window; a problem is a refusal. In headless mode it has no 10 s limit (the question and the
 * wait for the app are open then; SendTo limits its other steps), an app start's limit waits until no send is open, and
 * the quit comes 800 ms after the last start and the last send have settled, whichever is later.
 *
 * In window mode a request is also dropped while the window is gone: it is destroyed only during the wait at quit.
 * Starts from here never apply close-on-launch. Requests that come before `start` are held and handled then.
 */
export class LaunchRequests {
  private mode: Mode = 'waiting'
  private deps: LaunchRequestDeps | null = null
  private held: { what: OutsideRequest; quiet: boolean }[] = []
  private madeInteractive = false
  /** Starts and sends of the windowless launcher that have not settled. */
  private running = 0
  /** The sends among them. */
  private sends = 0
  /** Starts among them that passed their limit while a send was open. */
  private overdue = 0
  private quitTimer: ReturnType<typeof setTimeout> | null = null
  private limitTimers = new Set<ReturnType<typeof setTimeout>>()
  private windowOpened = false
  /** Refusals the window has not taken yet, in order (its page pulls them once loaded, see takePending). */
  private pending: OpenAppRequest[] = []
  private rendererReady = false

  /** For tests. */
  get state(): Mode {
    return this.mode
  }

  /**
   * A second copy's request: an app id, null for a plain open, or a look at the Send to requests. `quiet`: the sender
   * was started with RULZ_BACKGROUND (an agent testing the app), so a plain open must not bring a window forward.
   */
  request(what: OutsideRequest, quiet = false): void {
    if (this.mode === 'waiting') {
      this.held.push({ what, quiet })
      return
    }
    this.guard(() => this.handle(what, quiet))
  }

  /** The tray menu or the quick-launch box starts an app: as a second copy's request, in every mode. */
  startFromOutside(id: string): void {
    this.request(id)
  }

  /** The tray icon or its "Open launcher": as a second copy's plain open. */
  openFromOutside(): void {
    this.request(null)
  }

  /** The quick-launch box opens an app's page (one that needs setup, say): the window comes up on it, no message. */
  showApp(id: string): void {
    if (this.mode === 'waiting' || this.mode === 'quitting') return
    this.guard(() => this.refuse({ appId: id, message: '' }))
  }

  /** The quit went through (before-quit was not stopped): every request from now on is dropped. */
  markQuitting(): void {
    this.held = []
    this.mode = 'quitting'
    this.clearQuitTimer()
    for (const t of this.limitTimers) clearTimeout(t)
    this.limitTimers.clear()
  }

  /**
   * Once the launcher is ready: `first` is the app (or the send) this copy was started for, or null for a normal start.
   * `resident`: stay in the tray without a window (only when the caller made the tray icon; ignored with `first`).
   */
  start(deps: LaunchRequestDeps, first: OutsideRequest, resident = false): void {
    if (this.mode !== 'waiting') return
    this.deps = deps
    this.guard(() => {
      if (first) {
        this.mode = 'headless'
        this.handle(first)
      } else if (resident) {
        this.mode = 'resident'
        this.becomeInteractive()
      } else {
        this.toWindow(null)
      }
    })
    const held = this.held
    this.held = []
    for (const { what, quiet } of held) this.guard(() => this.handle(what, quiet))
  }

  /** The window's page asks once it has loaded. Refusals from before then come now, in order; later ones are sent. */
  takePending(): OpenAppRequest[] {
    this.rendererReady = true
    const p = this.pending
    this.pending = []
    return p
  }

  private handle(id: OutsideRequest, quiet = false): void {
    const deps = this.deps!
    // A plain open from a background sender does nothing: no window is raised, shown or opened for it.
    if (quiet && id === null) return
    if (isSendData(id)) {
      if (this.mode === 'headless') this.headlessSend()
      else if (this.mode === 'resident' || (this.mode === 'window' && deps.hasWindow())) {
        void this.sendAll().catch((e: unknown) => this.log(e))
      }
      return
    }
    if (this.mode === 'headless') {
      if (id) this.headlessLaunch(id)
      else this.toWindow(null)
    } else if (this.mode === 'resident') {
      // In the tray without a window: a plain open opens it; a start leaves it closed, a refusal opens it on that page.
      if (!id) this.toWindow(null)
      else this.startKeeping(id)
    } else if (this.mode === 'window') {
      // The window is already destroyed during the wait at quit.
      if (!deps.hasWindow()) return
      if (!id) {
        deps.showWindow()
        return
      }
      this.startKeeping(id)
    }
    // 'quitting': the quit is under way; the request is dropped (the second copy has exited already).
  }

  /** A start that leaves the window as it is (open, hidden or not made), and close-on-launch does not apply. */
  private startKeeping(id: string): void {
    void this.attempt(id).then((refused) => {
      if (refused) this.guard(() => this.refuse(refused))
    })
  }

  /** The start-up work for a launcher that stays, once. Its failure must not stop the window. */
  private becomeInteractive(): void {
    if (this.madeInteractive) return
    this.madeInteractive = true
    try {
      this.deps?.interactive?.()
    } catch (e) {
      this.log(e)
    }
  }

  private log(e: unknown): void {
    try {
      this.deps?.log?.(e)
    } catch {
      // Logging must not matter.
    }
  }

  /** Sees the Send to requests through; each problem opens or brings up the window on its page, as a refused start. */
  private sendAll(): Promise<void> {
    return Promise.resolve().then(() => this.deps!.send?.((problem) => this.guard(() => this.refuse(problem))))
  }

  private headlessSend(): void {
    this.running++
    this.sends++
    this.clearQuitTimer()
    const settled = (open: boolean): void => {
      this.running--
      this.sends--
      this.guard(() => {
        // Nothing could be asked, or an app start that hangs has been waiting for this send: never left without a window.
        if (this.mode === 'headless' && (open || (this.sends === 0 && this.overdue > 0))) this.toWindow(null)
        else this.quitWhenDone()
      })
    }
    void this.sendAll().then(
      () => settled(false),
      (e: unknown) => {
        this.log(e)
        settled(true)
      }
    )
  }

  /** Runs one start. Resolves to null when it started (or was a repeat), else to the refusal. Never rejects. */
  private attempt(id: string): Promise<OpenAppRequest | null> {
    return Promise.resolve()
      .then(() => this.deps!.launch(id))
      .then(
        () => null,
        (e: unknown) => ({ appId: id, message: messageOf(e) })
      )
  }

  private headlessLaunch(id: string): void {
    this.running++
    this.clearQuitTimer()
    let late = false
    const limit = setTimeout(() => {
      this.limitTimers.delete(limit)
      if (this.mode !== 'headless') return
      if (this.sends > 0) {
        late = true
        this.overdue++
      } else this.guard(() => this.toWindow(null))
    }, HEADLESS_LIMIT_MS)
    this.limitTimers.add(limit)
    void this.attempt(id).then((refused) => {
      clearTimeout(limit)
      this.limitTimers.delete(limit)
      if (late) this.overdue--
      this.running--
      this.guard(() => {
        if (refused) this.refuse(refused)
        else this.quitWhenDone()
      })
    })
  }

  private quitWhenDone(): void {
    if (this.mode !== 'headless' || this.running > 0) return
    this.clearQuitTimer()
    this.quitTimer = setTimeout(() => {
      this.quitTimer = null
      if (this.mode !== 'headless' || this.running > 0) return
      this.guard(() => {
        this.mode = 'quitting'
        this.deps!.quit()
      })
    }, HEADLESS_QUIT_DELAY_MS)
  }

  private refuse(r: OpenAppRequest): void {
    if (this.mode === 'quitting') return
    if (!this.windowOpened) {
      this.toWindow(r)
      return
    }
    const deps = this.deps!
    if (!deps.hasWindow()) return
    deps.showWindow()
    if (this.rendererReady) deps.sendOpenApp(r)
    else this.pending.push(r)
  }

  /** Opens the window (once). `r`: the refusal its page shows first. */
  private toWindow(r: OpenAppRequest | null): void {
    if (this.windowOpened) return
    this.mode = 'window'
    this.clearQuitTimer()
    for (const t of this.limitTimers) clearTimeout(t)
    this.limitTimers.clear()
    if (r) this.pending.push(r)
    try {
      this.deps!.openWindow()
      this.windowOpened = true
    } catch (e) {
      this.deps!.fail(e)
      return
    }
    this.becomeInteractive()
  }

  private clearQuitTimer(): void {
    if (this.quitTimer) clearTimeout(this.quitTimer)
    this.quitTimer = null
  }

  /** Anything unexpected opens the window, so the process never holds the single-instance lock without one. */
  private guard(fn: () => void): void {
    try {
      fn()
    } catch (e) {
      this.log(e)
      if (this.deps) this.toWindow(null)
    }
  }
}
