import type { OpenAppRequest } from '@shared/launchRequest'

// No runtime import of electron here: what it needs comes in as functions, so tests can load this file.

/** After the last start of a launcher opened only to start apps, it waits this long before it quits (as Launch does). */
export const HEADLESS_QUIT_DELAY_MS = 800
/** A start that has not settled in this time opens the window: a windowless launcher must never be left running. */
export const HEADLESS_LIMIT_MS = 10_000

export interface LaunchRequestDeps {
  /** Starts the app (AppManager.launch); rejects with the message to show when it is refused. */
  launch(id: string): Promise<void>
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
}

type Mode = 'waiting' | 'headless' | 'window' | 'quitting'

function messageOf(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

/**
 * What the launcher does with a start asked for from the taskbar's jump list (`--rulz-launch=<id>`), for the first
 * copy and for second copies handing over (null = a plain open).
 *
 * - First copy with an app to start: no window. The app starts, and the launcher quits 800 ms after the last start
 *   settled. A refused start (or a plain open from a second copy, or anything unexpected, or a start that takes over
 *   10 s) opens the window instead; a refusal is shown on that app's page.
 * - With the window up: a start leaves the window as it is; a refused one brings it forward on that app's page.
 *   A plain open brings it forward.
 * - Requests that come before `start` are held and handled then.
 */
export class LaunchRequests {
  private mode: Mode = 'waiting'
  private deps: LaunchRequestDeps | null = null
  private held: (string | null)[] = []
  /** Starts of the windowless launcher that have not settled. */
  private running = 0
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

  /** A second copy's request: an app id, or null for a plain open. */
  request(id: string | null): void {
    if (this.mode === 'waiting') {
      this.held.push(id)
      return
    }
    this.guard(() => this.handle(id))
  }

  /** Once the launcher is ready: `firstId` is the app this copy was started for, or null for a normal start. */
  start(deps: LaunchRequestDeps, firstId: string | null): void {
    if (this.mode !== 'waiting') return
    this.deps = deps
    this.guard(() => {
      if (firstId) {
        this.mode = 'headless'
        this.headlessLaunch(firstId)
      } else {
        this.toWindow(null)
      }
    })
    const held = this.held
    this.held = []
    for (const id of held) this.guard(() => this.handle(id))
  }

  /** The window's page asks once it has loaded. Refusals from before then come now, in order; later ones are sent. */
  takePending(): OpenAppRequest[] {
    this.rendererReady = true
    const p = this.pending
    this.pending = []
    return p
  }

  private handle(id: string | null): void {
    const deps = this.deps!
    if (this.mode === 'headless') {
      if (id) this.headlessLaunch(id)
      else this.toWindow(null)
    } else if (this.mode === 'window') {
      // The window is already destroyed during the wait at quit.
      if (!deps.hasWindow()) return
      if (!id) {
        deps.showWindow()
        return
      }
      // Started from the jump list with the window up: the window stays where it is, and close-on-launch does not apply.
      void this.attempt(id).then((refused) => {
        if (refused) this.guard(() => this.refuse(refused))
      })
    }
    // 'quitting': the quit is under way; the request is dropped (the second copy has exited already).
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
    const limit = setTimeout(() => {
      this.limitTimers.delete(limit)
      if (this.mode === 'headless') this.guard(() => this.toWindow(null))
    }, HEADLESS_LIMIT_MS)
    this.limitTimers.add(limit)
    void this.attempt(id).then((refused) => {
      clearTimeout(limit)
      this.limitTimers.delete(limit)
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
    }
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
      try {
        this.deps?.log?.(e)
      } catch {
        // Logging must not stop the rescue.
      }
      if (this.deps) this.toWindow(null)
    }
  }
}
