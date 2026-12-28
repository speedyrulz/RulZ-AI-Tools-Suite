// Tells a window that its folder changed. A watcher that is gone (folder removed, drive pulled) never ends the app.
import type { FolderReader, Since } from './listing'
import { isAtOrInside } from './paths'

export interface WatcherLike {
  close(): void
  on(event: 'error', listener: (e: Error) => void): unknown
}

export interface WatchDeps {
  /** fs.watch of one folder, not of what is below it. Without a name anything may have changed. */
  watch: (folder: string, changed: (event?: string, name?: string | null) => void) => WatcherLike
  /** Tells one window that this folder changed. */
  notify: (owner: number, folder: string) => void
  /** Fails while the folder cannot be reached. Without waiting on the main thread, as opening a watcher does. */
  reach?: (folder: string) => Promise<unknown>
}

const QUIET_MS = 250
/** With changes that never stop the window is told this often. */
const AT_MOST_MS = 1000
const RETRY_MS = 3000
/** With more changed names than this the whole folder is read again. */
const MOST_NAMES = 200

interface Watched {
  folder: string
  watcher: WatcherLike | null
  /** How many operations asked to let go of it. */
  held: number
  quiet?: NodeJS.Timeout
  firstChange?: number
  retry?: NodeJS.Timeout
  /** `reach` has not answered yet. */
  reaching?: boolean
  /** The names that changed since `follow` was last called; null when anything may have. */
  names: Set<string> | null
  /** The rows of that listing. */
  shown: Omit<Since, 'changed'> | null
}

/** One listing of a watched folder. */
export interface Follow {
  /** What need not be read again; null when everything must be read. */
  since: Since | null
  /** Takes the listing, for the next time. */
  shown(listing: Awaited<ReturnType<FolderReader['list']>>): void
}

export class FolderWatchers {
  private readonly windows = new Map<number, Watched>()
  /** The folders that operations are working on now, each with the watchers that wait for it. */
  private readonly released = new Set<{ folder: string; held: [number, Watched][] }>()

  constructor(private readonly deps: WatchDeps) {}

  /** One folder per window; null stops. */
  set(owner: number, folder: string | null): void {
    const old = this.windows.get(owner)
    if (old) {
      this.windows.delete(owner)
      this.letGo(old)
      clearTimeout(old.quiet)
    }
    if (folder === null) return
    const w: Watched = { folder, watcher: null, held: 0, names: null, shown: null }
    this.windows.set(owner, w)
    for (const r of this.released) {
      if (!isAtOrInside(folder, r.folder)) continue
      w.held++
      r.held.push([owner, w])
    }
    this.take(owner, w)
  }

  /** Lets go of every watcher at or below a folder: Windows does not rename a folder in which something is open. */
  release(folder: string): () => void {
    const held = [...this.windows].filter(([, w]) => isAtOrInside(w.folder, folder))
    for (const [, w] of held) {
      w.held++
      this.letGo(w)
    }
    const release = { folder, held }
    this.released.add(release)
    let done = false
    return () => {
      if (done) return
      done = true
      this.released.delete(release)
      for (const [owner, w] of held) {
        w.held--
        if (w.held > 0 || this.windows.get(owner) !== w) continue
        this.take(owner, w)
        this.changed(owner, w) // something may have happened meanwhile
      }
    }
  }

  /** The window is about to read its folder again. Call it before the reading begins: what changes from then on is for the next time. */
  follow(owner: number, folder: string): Follow | null {
    const w = this.windows.get(owner)
    if (!w || w.folder !== folder) return null
    const since = w.names && w.shown ? { ...w.shown, changed: w.names } : null
    const names = w.watcher ? new Set<string>() : null
    const at = Date.now()
    w.names = names
    w.shown = null
    return {
      since,
      shown: (listing) => {
        // not when something unknown happened meanwhile, or another reading has begun
        if (names && w.names === names) w.shown = { folder: listing.path, id: listing.id, rows: new Map(listing.entries.map((e) => [e.name, e])), at }
      }
    }
  }

  private letGo(w: Watched): void {
    clearTimeout(w.retry)
    w.names = null
    w.shown = null
    const watcher = w.watcher
    w.watcher = null
    try {
      watcher?.close()
    } catch {
      /* it is gone already */
    }
  }

  private take(owner: number, w: Watched): void {
    if (w.held > 0 || w.watcher) return
    try {
      const watcher = this.deps.watch(w.folder, (_event, name) => {
        if (w.watcher === watcher) this.changed(owner, w, name)
      })
      w.watcher = watcher
      watcher.on('error', () => {
        if (w.watcher !== watcher) return
        this.letGo(w)
        this.changed(owner, w) // the window lists it again and says that it is gone
        this.retry(owner, w)
      })
    } catch {
      this.retry(owner, w)
    }
  }

  private retry(owner: number, w: Watched): void {
    clearTimeout(w.retry)
    w.retry = setTimeout(() => void this.tryAgain(owner, w), RETRY_MS)
    w.retry.unref?.()
  }

  private async tryAgain(owner: number, w: Watched): Promise<void> {
    const wanted = (): boolean => this.windows.get(owner) === w && w.held === 0 && !w.watcher
    if (!wanted() || w.reaching) return
    if (this.deps.reach) {
      // a server that went away answers only after many seconds, and all windows would stand still for so long
      w.reaching = true
      const there = await this.deps.reach(w.folder).then(
        () => true,
        () => false
      )
      w.reaching = false
      if (!wanted()) return
      if (!there) return this.retry(owner, w)
    }
    this.take(owner, w)
    if (w.watcher) this.changed(owner, w) // it is back
  }

  /** The folder changed before the window began to watch it. */
  missed(owner: number, folder: string): void {
    const w = this.windows.get(owner)
    if (w && w.folder === folder) this.changed(owner, w)
  }

  /** Without a name anything may have changed. */
  private changed(owner: number, w: Watched, name?: string | null): void {
    if (this.windows.get(owner) !== w) return
    if (!name || (w.names && w.names.add(name).size > MOST_NAMES)) w.names = w.shown = null
    const now = Date.now()
    w.firstChange ??= now
    clearTimeout(w.quiet)
    w.quiet = setTimeout(
      () => {
        w.firstChange = undefined
        if (this.windows.get(owner) === w) this.deps.notify(owner, w.folder)
      },
      Math.max(0, Math.min(QUIET_MS, w.firstChange + AT_MOST_MS - now))
    )
    w.quiet.unref?.()
  }
}
