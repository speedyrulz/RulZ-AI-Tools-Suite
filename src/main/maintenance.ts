import { lstat, realpath } from 'node:fs/promises'
import { join } from 'node:path'
import {
  cleanDiskReport,
  cacheFolders,
  JOBS_RUNNING,
  matchLeftover,
  reportText,
  type CheckRow,
  type CleanupContext,
  type CleanupList,
  type CleanupResult,
  type DiskProgress,
  type DiskReport,
  type Install
} from '@shared/maintenance'
import type { AppView } from '@shared/types'
import { CleanupSession } from './cleanup'
import { measureAll } from './diskUse'
import { checkAll, realDeps, type HealthDeps } from './healthCheck'
import { readLocked, writeJson } from './store'

export interface MaintenanceOptions {
  /** The launcher's data folder: the measured sizes are kept in maintenance-disk.json there. */
  userData: string
  views: () => AppView[]
  /** Any install, update, repair or removal is running or about to start. */
  anyBusy: () => boolean
  /** Holds (true) or releases (false) the launcher-wide lock that makes every job start refuse while Clean up works. */
  setLock: (on: boolean) => void
  /** shell.trashItem. */
  trash: (path: string) => Promise<void>
  /** shell.openPath: gives an error text, or '' when it worked. */
  open: (path: string) => Promise<string>
  env: Record<string, string | undefined>
  home: string
  emitRow: (row: CheckRow) => void
  emitProgress: (p: DiskProgress) => void
  /** The PC the checks look at (a test passes a fake one). */
  deps?: HealthDeps
  realpath?: (path: string) => Promise<string>
  now?: () => number
  /** The limit of one look at the disk while the cleanup lock is held. */
  stepMs?: number
  /** Why a running workflow keeps this app as it is (flow.ts `blocks`), or null. Clean up leaves its folders alone. */
  workflowBlocks?: (appId: string) => Promise<string | null>
}

/** The Maintenance page's work in the main process: the health check, the disk use and Clean up. */
export class Maintenance {
  private checking: Promise<CheckRow[]> | null = null
  /** The single-app checks in progress, by app. */
  private checkingOne = new Map<string, Promise<CheckRow>>()
  private measuring: { abort: AbortController; done: Promise<DiskReport | null> } | null = null
  private lastProgress: DiskProgress | null = null
  /** Clean up calls run one after the other. */
  private cleanTail: Promise<unknown> = Promise.resolve()
  private readonly session: CleanupSession

  constructor(private readonly o: MaintenanceOptions) {
    this.session = new CleanupSession({ trash: o.trash, realpath: o.realpath, now: o.now, stepMs: o.stepMs, blocks: o.workflowBlocks })
  }

  private get file(): string {
    return join(this.o.userData, 'maintenance-disk.json')
  }

  /** One check at a time: asking again while it runs shares that run. */
  check(): Promise<CheckRow[]> {
    this.checking ??= checkAll(this.o.views(), this.o.deps ?? realDeps(), this.o.emitRow).finally(() => {
      this.checking = null
    })
    return this.checking
  }

  /**
   * The same checks for one installed app, for its own page. Apart from the check of all apps: no row is sent to the
   * Maintenance page, and neither waits for the other. Asking again while it runs shares that run.
   */
  checkOne(appId: string): Promise<CheckRow> {
    const running = this.checkingOne.get(appId)
    if (running) return running
    const view = this.o.views().find((v) => v.app.id === appId)
    if (!view) return Promise.reject(new Error("The launcher doesn't know that app."))
    if (!view.installed) return Promise.reject(new Error(`${view.app.name} isn't installed.`))
    const run = checkAll([view], this.o.deps ?? realDeps())
      .then(([row]) => row)
      .finally(() => this.checkingOne.delete(appId))
    this.checkingOne.set(appId, run)
    return run
  }

  report(rows: CheckRow[]): string {
    return reportText(Array.isArray(rows) ? rows : [], this.o.home)
  }

  async cachedDisk(): Promise<DiskReport | null> {
    try {
      return cleanDiskReport(JSON.parse(await readLocked(this.file)))
    } catch {
      return null
    }
  }

  /** The saved report's state: none (no file), complete, incomplete, or unknown (a file that can't be read or understood). */
  private async savedState(): Promise<'none' | 'complete' | 'incomplete' | 'unknown'> {
    let text: string
    try {
      text = await readLocked(this.file)
    } catch (e) {
      return (e as NodeJS.ErrnoException)?.code === 'ENOENT' ? 'none' : 'unknown'
    }
    try {
      const saved = cleanDiskReport(JSON.parse(text))
      return !saved ? 'unknown' : saved.incomplete ? 'incomplete' : 'complete'
    } catch {
      return 'unknown'
    }
  }

  diskStatus(): { running: boolean; progress: DiskProgress | null } {
    return { running: !!this.measuring, progress: this.measuring ? this.lastProgress : null }
  }

  /** Measures every install and the shared caches. Resolves with null when cancelled; the result is kept only when it is whole. */
  measureDisk(): Promise<DiskReport | null> {
    if (this.measuring) return this.measuring.done
    const abort = new AbortController()
    const targets = this.o
      .views()
      .filter((v) => v.installed)
      .map((v) => ({ appId: v.app.id, name: v.app.name, dir: v.installed!.dir }))
    this.lastProgress = { files: 0, label: '' }
    const done = measureAll(targets, this.o.env, this.o.home, {
      signal: abort.signal,
      onProgress: (p) => {
        this.lastProgress = p
        this.o.emitProgress(p)
      }
    })
      .then(async (report) => {
        if (report) {
          // A run with unreadable folders has sizes that are too low: it never replaces a complete saved report.
          // A saved report that can't be read counts as a complete one that is not known: it is not replaced either.
          const saved = report.incomplete ? await this.savedState() : 'none'
          if (saved === 'none' || saved === 'incomplete') await writeJson(this.file, report).catch(() => undefined)
        }
        return report
      })
      .finally(() => {
        this.measuring = null
        this.lastProgress = null
      })
    this.measuring = { abort, done }
    return done
  }

  /**
   * For a page that is opened again: the measurement in progress (its result when it ends), else the last saved result.
   * It never starts a measurement. While one runs, its latest progress is sent again so the page can show it.
   */
  attachDisk(): Promise<DiskReport | null> {
    if (this.measuring) {
      if (this.lastProgress) this.o.emitProgress(this.lastProgress)
      return this.measuring.done
    }
    return this.cachedDisk()
  }

  cancelDisk(): void {
    this.measuring?.abort.abort()
  }

  private installs(): Install[] {
    return this.o
      .views()
      .filter((v) => v.installed)
      .map((v) => ({ appId: v.app.id, dir: v.installed!.dir, managed: v.installed!.managed }))
  }

  /**
   * The rule's view of the PC right now: every known install (found ones too) and the real paths behind them. An install
   * whose folder can't be resolved for any reason but "it is not there" fails the whole look: what could lie inside it is
   * not known, so nothing may be moved.
   */
  private async context(): Promise<CleanupContext> {
    const installs = this.installs()
    const real = this.o.realpath ?? realpath
    const realDirs: string[] = []
    for (const i of installs) {
      try {
        realDirs.push(await real(i.dir))
      } catch (e) {
        const code = (e as NodeJS.ErrnoException)?.code
        if (code === 'ENOENT' || code === 'ENOTDIR') continue
        throw new Error("Couldn't check where an installed app's folder really is")
      }
    }
    const pip = cacheFolders(this.o.env, this.o.home).find((c) => c.id === 'pip')!
    return { installs, realDirs, pipCache: pip.path, anyBusy: this.o.anyBusy }
  }

  async cleanupList(): Promise<CleanupList> {
    const names = new Map(this.o.views().map((v) => [v.app.id, v.app.name]))
    return this.session.list(await this.context(), this.o.env, this.o.home, (id) => names.get(id) ?? id)
  }

  /**
   * Moves the chosen items of a confirmed list. Calls run one at a time. With a job running nothing moves; otherwise the
   * launcher-wide lock is taken in the same step as that check and kept until the last move, so no install, update or
   * repair can start in between.
   */
  cleanup(confirmId: string, itemIds: string[]): Promise<CleanupResult> {
    const work = async (): Promise<CleanupResult> => {
      const ids = Array.isArray(itemIds) ? itemIds : []
      if (this.o.anyBusy()) return { moved: [], failed: [], error: JOBS_RUNNING }
      this.o.setLock(true)
      try {
        // The snapshot is taken again before each move (see CleanupSession.run).
        return await this.session.run(typeof confirmId === 'string' ? confirmId : '', ids, () => this.context())
      } finally {
        this.o.setLock(false)
      }
    }
    const next = this.cleanTail.then(work, work)
    this.cleanTail = next.catch(() => undefined)
    return next
  }

  /** Opens a kept ".rulz-old" folder: only the folder of that exact name next to a known install. */
  async openKept(path: string): Promise<void> {
    const left = typeof path === 'string' ? matchLeftover(path, this.installs()) : null
    if (!left || left.kind !== 'old') throw new Error('That is not a folder the launcher keeps during an update.')
    const st = await lstat(path).catch(() => null)
    if (!st || !st.isDirectory() || st.isSymbolicLink()) throw new Error('That folder is not there any more, or is a link.')
    const error = await this.o.open(path)
    if (error) throw new Error(error)
  }
}
