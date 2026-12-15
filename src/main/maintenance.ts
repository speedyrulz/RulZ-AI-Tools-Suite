import { existsSync } from 'node:fs'
import { join } from 'node:path'
import {
  cleanDiskReport,
  cacheFolders,
  reportText,
  type CheckRow,
  type CleanupContext,
  type CleanupItem,
  type CleanupResult,
  type DiskProgress,
  type DiskReport,
  type Install
} from '@shared/maintenance'
import type { AppView } from '@shared/types'
import { listCleanup, runCleanup } from './cleanup'
import { measureAll } from './diskUse'
import { checkAll, realDeps, type HealthDeps } from './healthCheck'
import { readLocked, writeJson } from './store'

export interface MaintenanceOptions {
  /** The launcher's data folder: the measured sizes are kept in maintenance-disk.json there. */
  userData: string
  views: () => AppView[]
  /** An install, update, repair or removal of this app is running or about to start. */
  busy: (appId: string) => boolean
  anyBusy: () => boolean
  /** shell.trashItem. */
  trash: (path: string) => Promise<void>
  env: Record<string, string | undefined>
  home: string
  emitRow: (row: CheckRow) => void
  emitProgress: (p: DiskProgress) => void
  /** The PC the checks look at (a test passes a fake one). */
  deps?: HealthDeps
}

/** The Maintenance page's work in the main process: the health check, the disk use and Clean up. */
export class Maintenance {
  private checking: Promise<CheckRow[]> | null = null
  private measuring: { abort: AbortController; done: Promise<DiskReport | null> } | null = null

  constructor(private readonly o: MaintenanceOptions) {}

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

  /** Measures every install and the shared caches. Resolves with null when cancelled; the result is kept only when it is whole. */
  measureDisk(): Promise<DiskReport | null> {
    if (this.measuring) return this.measuring.done
    const abort = new AbortController()
    const targets = this.o
      .views()
      .filter((v) => v.installed)
      .map((v) => ({ appId: v.app.id, name: v.app.name, dir: v.installed!.dir }))
    const done = measureAll(targets, this.o.env, this.o.home, { signal: abort.signal, onProgress: this.o.emitProgress })
      .then(async (report) => {
        if (report) await writeJson(this.file, report).catch(() => undefined)
        return report
      })
      .finally(() => {
        this.measuring = null
      })
    this.measuring = { abort, done }
    return done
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

  /** The rule's view of the PC right now. */
  private context(): CleanupContext {
    const pip = cacheFolders(this.o.env, this.o.home).find((c) => c.id === 'pip')!
    return {
      installs: this.installs(),
      pipCache: pip.path,
      busy: this.o.busy,
      anyBusy: this.o.anyBusy,
      installPresent: (dir) => existsSync(dir)
    }
  }

  cleanupList(): Promise<CleanupItem[]> {
    const names = new Map(this.o.views().map((v) => [v.app.id, v.app.name]))
    return listCleanup(this.context(), this.o.env, this.o.home, (id) => names.get(id) ?? id)
  }

  cleanup(paths: string[]): Promise<CleanupResult> {
    return runCleanup(Array.isArray(paths) ? paths : [], this.context(), { trash: this.o.trash })
  }
}
