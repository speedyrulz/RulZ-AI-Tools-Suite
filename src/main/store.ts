import { copyFile, mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { cleanAccelerator } from '@shared/accelerator'
import { cleanOrder } from '@shared/arrange'
import { cleanOffList } from '@shared/jobNews'
import { CATALOG } from '@shared/catalog'
import { cleanSeenApps, withSeen } from '@shared/seen'
import type { InstalledInfo, Settings } from '@shared/types'
import { renameRetrying } from './archive'
import { cleanWindowState } from './windowState'

export function defaultSettings(): Settings {
  const local = process.env.LOCALAPPDATA ?? join(process.env.USERPROFILE ?? 'C:\\', 'AppData', 'Local')
  return { installRoot: join(local, 'Programs', 'RulZ AI Tools'), checkUpdatesOnStart: true, liveReadme: true, closeOnLaunch: false }
}

/** JSON.parse, also for a file that an editor saved with a byte order mark (Notepad's "UTF-8 with BOM"). */
function parseJson(text: string): unknown {
  return JSON.parse(text.replace(/^\uFEFF/, ''))
}

async function readJson<T>(path: string, fallback: T): Promise<T> {
  try {
    return parseJson(await readFile(path, 'utf8')) as T
  } catch {
    return fallback
  }
}

/**
 * Reads settings.json. One that exists but is not a JSON object is moved to .damaged, so the next save does not erase it.
 * One that cannot be read (locked by an antivirus or sync tool) gives `locked: true`: the caller must not overwrite it.
 */
async function readSettings(path: string): Promise<{ settings: Partial<Settings>; locked: boolean }> {
  let text: string
  try {
    text = await readLocked(path)
  } catch (e) {
    return { settings: {}, locked: (e as NodeJS.ErrnoException).code !== 'ENOENT' }
  }
  try {
    const parsed = parseJson(text)
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) return { settings: parsed as Partial<Settings>, locked: false }
  } catch {
    // falls through to the damaged-file handling
  }
  try {
    await rename(path, `${path}.damaged`)
  } catch {
    // Not moved aside (another program holds it): the next save would erase it, so nothing is saved until it could be.
    return { settings: {}, locked: true }
  }
  return { settings: {}, locked: false }
}

const writes = new Map<string, Promise<void>>()
let tmpSeq = 0

/**
 * Writes JSON atomically (a temporary file renamed over the old one). Writes to the same file run one after another
 * in call order, each with its own temporary file, so the last call's data is what ends up on disk.
 */
export function writeJson(path: string, data: unknown): Promise<void> {
  const text = JSON.stringify(data, null, 2)
  const next = (writes.get(path) ?? Promise.resolve())
    .catch(() => undefined)
    .then(async () => {
      const tmp = `${path}.${process.pid}.${++tmpSeq}.tmp`
      try {
        await writeFile(tmp, text, 'utf8')
        await renameRetrying(tmp, path)
      } catch (e) {
        await rm(tmp, { force: true }).catch(() => undefined)
        throw e
      }
    })
  writes.set(path, next)
  void next
    .catch(() => undefined)
    .then(() => {
      if (writes.get(path) === next) writes.delete(path)
    })
  return next
}

/** Reads a file, trying a few times when another program holds it open; a missing file fails at once. */
export async function readLocked(path: string): Promise<string> {
  for (let attempt = 1; ; attempt++) {
    try {
      return await readFile(path, 'utf8')
    } catch (e) {
      if (attempt >= 5 || (e as NodeJS.ErrnoException).code === 'ENOENT') throw e
      await new Promise((r) => setTimeout(r, 50 * attempt))
    }
  }
}

/**
 * Reads the list of installed apps. Each launch that reads it keeps a copy (.bak). A damaged file (a save cut short by
 * a power cut, say) is moved aside instead of being overwritten by the next save, and that copy is used instead:
 * forgetting the list would leave every app installed but unknown to the launcher.
 */
export async function readInstalled(path: string): Promise<Record<string, InstalledInfo>> {
  return (await readInstalledState(path)).list
}

/**
 * The list in installed.json.bak; empty when it is missing or damaged too. One that is there but cannot be read now (an
 * antivirus or sync tool holds it) throws: taken for an empty list, it would be saved and then copied over the good backup.
 */
async function readBackup(path: string): Promise<Record<string, InstalledInfo>> {
  let text: string
  try {
    text = await readLocked(path)
  } catch (e) {
    if ((e as NodeJS.ErrnoException).code === 'ENOENT') return {}
    throw new Error(`installed.json.bak can't be read: ${e instanceof Error ? e.message : String(e)}`)
  }
  try {
    const list = parseJson(text)
    if (list && typeof list === 'object' && !Array.isArray(list)) return list as Record<string, InstalledInfo>
  } catch {
    // damaged: as unusable as a missing one
  }
  return {}
}

/** As readInstalled, and says whether the list is the stale .bak used because installed.json could not be read. */
async function readInstalledState(path: string): Promise<{ list: Record<string, InstalledInfo>; fromBackup: boolean }> {
  const backup = `${path}.bak`
  let text: string
  try {
    text = await readLocked(path)
  } catch (e) {
    // Missing next to a backup: an earlier start set the damaged file aside and could not save the restored list.
    if ((e as NodeJS.ErrnoException).code === 'ENOENT') return { list: await readBackup(backup), fromBackup: false }
    // Locked or unreadable (an antivirus or sync tool): not "nothing installed". The backup is only read, never
    // copied over or renamed, so the file that could not be read is left alone for the next launch.
    const saved = await readFile(backup, 'utf8').then(
      (t) => {
        try {
          return parseJson(t)
        } catch {
          return null // a truncated .bak is as unusable as a missing one
        }
      },
      () => null
    )
    if (saved && typeof saved === 'object' && !Array.isArray(saved)) return { list: saved as Record<string, InstalledInfo>, fromBackup: true }
    throw new Error(`installed.json can't be read: ${e instanceof Error ? e.message : String(e)}`)
  }
  try {
    const list = parseJson(text)
    if (!list || typeof list !== 'object' || Array.isArray(list)) throw new Error('not a list of apps')
    await copyFile(path, backup).catch(() => undefined)
    return { list: list as Record<string, InstalledInfo>, fromBackup: false }
  } catch {
    // Read first: when the backup can't be read now, the damaged file stays where it is for the next start.
    const list = await readBackup(backup)
    await rename(path, `${path}.damaged`).catch(() => undefined)
    // Saved at once: nothing may change the list in this run, and the next start would find no installed.json.
    await writeJson(path, list).catch(() => undefined)
    return { list, fromBackup: false }
  }
}

/** Settings and the list of installed apps, kept as JSON in the launcher's data folder. */
export class Store {
  private settings: Settings = defaultSettings()
  private installed: Record<string, InstalledInfo> = {}
  /** Apps whose found install the user removed from the launcher. */
  private detectHidden: string[] = []

  /**
   * "Locked mode": set while settings.json could not be read at startup. The defaults in memory are not what the file
   * holds, so every change is also recorded here, in call order, and replayed on top of the real file once it can be
   * read. Nothing is written before that.
   */
  private settingsOps: Array<(s: Settings) => Partial<Settings>> | null = null

  /** settings.json could not be read at start-up: the settings in memory are defaults, not the owner's. */
  get settingsLocked(): boolean {
    return this.settingsOps !== null
  }
  /** Likewise while the installed list in memory is the stale .bak (installed.json was locked). */
  private installedOps: Array<{ id: string; info: InstalledInfo | null }> | null = null
  /** One chain per file, so only one re-read, rebase or write runs at a time. */
  private settingsChain: Promise<void> = Promise.resolve()
  private installedChain: Promise<void> = Promise.resolve()
  private retryTimer: NodeJS.Timeout | null = null

  constructor(
    private readonly dir: string,
    private readonly retryMs = 10_000,
    /** The apps of the catalog: what a missing list of seen apps is seeded with (a test passes its own). */
    private readonly catalogIds: readonly string[] = CATALOG.map((a) => a.id)
  ) {}

  async init(): Promise<void> {
    await mkdir(this.dir, { recursive: true })
    const read = await readSettings(join(this.dir, 'settings.json'))
    this.settings = { ...defaultSettings(), ...read.settings }
    this.settingsOps = read.locked ? [] : null
    const seeded = this.cleanSettings()
    // Saved at once (unless the file is locked: then the replay does it), so an app that a later version adds to the
    // catalog is recognised as new even if no setting changes in between.
    if (seeded && !read.locked) await this.saveSettings().catch(() => undefined)
    const state = await readInstalledState(join(this.dir, 'installed.json'))
    this.installed = state.list
    this.installedOps = state.fromBackup ? [] : null
    const hidden = await readJson<unknown>(join(this.dir, 'detect-hidden.json'), [])
    this.detectHidden = Array.isArray(hidden) ? hidden.filter((id): id is string => typeof id === 'string') : []
    this.startRetrying()
  }

  /** Stops the retry timer. */
  dispose(): void {
    if (this.retryTimer) clearInterval(this.retryTimer)
    this.retryTimer = null
  }

  /** While a file is in locked mode, tries again now and then, so the changes are saved even if no other change comes. */
  private startRetrying(): void {
    if (this.retryTimer || (!this.settingsOps && !this.installedOps)) return
    let busy = false
    this.retryTimer = setInterval(() => {
      if (!this.settingsOps && !this.installedOps) return this.dispose()
      // A slow disk: the last try is still running, so don't queue another behind it.
      if (busy) return
      busy = true
      void Promise.allSettled([
        this.settingsOps ? this.saveSettings() : null,
        this.installedOps ? this.saveInstalled() : null
      ]).finally(() => (busy = false))
    }, this.retryMs)
    this.retryTimer.unref()
  }

  private saveSettings(): Promise<void> {
    const next = this.settingsChain.catch(() => undefined).then(async () => {
      const file = join(this.dir, 'settings.json')
      const ops = this.settingsOps
      if (ops) {
        const read = await readSettings(file)
        // Still unreadable: the changes stay in memory, and the real file is not overwritten with defaults.
        if (read.locked) return
        this.settings = { ...defaultSettings(), ...read.settings }
        // Cleaned before the changes are replayed: a change to a list the file lacks starts from the seeded list.
        this.cleanSettings()
        for (const op of ops) this.settings = { ...this.settings, ...op(this.settings) }
        this.cleanSettings()
      }
      await writeJson(file, this.settings)
      // Only once written: if the write fails, the retry replays the same changes on the file again.
      if (ops && this.settingsOps === ops) this.settingsOps = null
    })
    this.settingsChain = next
    return next
  }

  private saveInstalled(): Promise<void> {
    const next = this.installedChain.catch(() => undefined).then(async () => {
      const file = join(this.dir, 'installed.json')
      const ops = this.installedOps
      if (ops) {
        const state = await readInstalledState(file).catch(() => null)
        // Still unreadable: the stale .bak copy in memory must not be written over the real file.
        if (!state || state.fromBackup) return
        this.installed = state.list
        for (const { id, info } of ops) {
          if (info) this.installed[id] = info
          else delete this.installed[id]
        }
      }
      await writeJson(file, this.installed)
      // Only once written: if the write fails, the retry replays the same changes on the file again.
      if (ops && this.installedOps === ops) this.installedOps = null
    })
    this.installedChain = next
    return next
  }

  getSettings(): Settings {
    return this.settings
  }

  updateSettings(patch: Partial<Settings>): Promise<Settings> {
    return this.changeSettings(() => patch)
  }

  /** Applies a change to memory at once; `change` gets the settings it is applied to, and is replayed on the real file in locked mode. */
  private async changeSettings(change: (s: Settings) => Partial<Settings>): Promise<Settings> {
    this.settings = { ...this.settings, ...change(this.settings) }
    this.cleanSettings()
    this.settingsOps?.push(change)
    await this.saveSettings()
    return this.settings
  }

  /**
   * installedOrder must be a list of distinct strings; anything else, and an empty list, leaves it unset.
   * windowState must be a usable window state; anything else leaves it unset.
   * theme must be dark or light (anything else is unset: asked again), installRoot a folder (anything else is the default).
   * seenApps must be a usable list of ids (see cleanSeenApps); anything else is replaced by every app in the catalog.
   * trayMode and startWithWindows, when present, must be booleans (anything else is off); startWithWindows is off
   * whenever trayMode is not on. quickLaunchKey, when present, must be a usable key combination (anything else is
   * none: null). Absent ones stay absent. warnIdleRentals, warnVastMoney, keepAwakeWhileBusy and jobNotifications must be
   * booleans; anything else leaves them unset (on; warnVastMoney then follows warnIdleRentals). jobNotificationsOff keeps only the ids of apps that write job notes, each once; nothing left leaves it unset.
   * Returns true when seenApps was seeded.
   */
  private cleanSettings(): boolean {
    const s = this.settings
    if ('theme' in s && s.theme !== 'dark' && s.theme !== 'light') delete s.theme
    if (typeof s.installRoot !== 'string' || !s.installRoot.trim()) s.installRoot = defaultSettings().installRoot
    if ('trayMode' in s && typeof s.trayMode !== 'boolean') s.trayMode = false
    if ('startWithWindows' in s && (typeof s.startWithWindows !== 'boolean' || s.trayMode !== true)) s.startWithWindows = false
    if ('warnIdleRentals' in s && typeof s.warnIdleRentals !== 'boolean') delete s.warnIdleRentals
    if ('warnVastMoney' in s && typeof s.warnVastMoney !== 'boolean') delete s.warnVastMoney
    if ('keepAwakeWhileBusy' in s && typeof s.keepAwakeWhileBusy !== 'boolean') delete s.keepAwakeWhileBusy
    if ('quickLaunchKey' in s) s.quickLaunchKey = cleanAccelerator(s.quickLaunchKey)
    if ('jobNotifications' in s && typeof s.jobNotifications !== 'boolean') delete s.jobNotifications
    if ('workflowsPreview' in s && typeof s.workflowsPreview !== 'boolean') delete s.workflowsPreview
    const off = cleanOffList(s.jobNotificationsOff)
    if (off) s.jobNotificationsOff = off
    else delete s.jobNotificationsOff
    const order = cleanOrder(this.settings.installedOrder)
    if (order) this.settings.installedOrder = order
    else delete this.settings.installedOrder
    const win = cleanWindowState(this.settings.windowState)
    if (win) this.settings.windowState = win
    else delete this.settings.windowState
    const seen = cleanSeenApps(this.settings.seenApps, this.catalogIds)
    this.settings.seenApps = seen.list
    return seen.seeded
  }

  /**
   * Adds an app to the seen ones (nothing is removed, nothing is added twice). The change is worked out from the
   * settings it is applied to, so two marks in a row both land, also when they are replayed on the real file.
   */
  markSeen(id: string): Promise<void> {
    // Not in locked mode: the list in memory is the seeded one, the file's may lack the app.
    if (!this.settingsOps && this.settings.seenApps?.includes(id)) return Promise.resolve()
    return this.changeSettings((s) => ({ seenApps: [...withSeen(s.seenApps ?? [], [id])] })).then(() => undefined)
  }

  /** Turns one launch option of an app on or off. Other apps' options and this app's others are kept. */
  setLaunchOption(appId: string, optionId: string, on: boolean): Promise<Settings> {
    return this.changeSettings((s) => {
      const all = s.launchOptions ?? {}
      const current = Array.isArray(all[appId]) ? all[appId].filter((o) => o !== optionId) : []
      return { launchOptions: { ...all, [appId]: on ? [...current, optionId] : current } }
    })
  }

  getInstalled(id: string): InstalledInfo | null {
    return this.installed[id] ?? null
  }

  async setInstalled(id: string, info: InstalledInfo | null): Promise<void> {
    // An app that is installed, by any route, is not new any more. Started before anything is awaited, so the views
    // built after this call agree, and the installed list below is still changed in call order.
    const seen = info ? this.markSeen(id).catch(() => undefined) : null
    if (info) this.installed[id] = info
    else delete this.installed[id]
    this.installedOps?.push({ id, info })
    await this.saveInstalled()
    await seen
  }

  /** Small cached JSON (GitHub answers) kept next to the settings. */
  loadCache<T>(name: string, fallback: T): Promise<T> {
    return readJson(join(this.dir, name), fallback)
  }

  saveCache(name: string, data: unknown): Promise<void> {
    return writeJson(join(this.dir, name), data)
  }

  isDetectHidden(id: string): boolean {
    return this.detectHidden.includes(id)
  }

  async setDetectHidden(id: string, hidden: boolean): Promise<void> {
    if (hidden === this.isDetectHidden(id)) return
    this.detectHidden = hidden ? [...this.detectHidden, id] : this.detectHidden.filter((x) => x !== id)
    await writeJson(join(this.dir, 'detect-hidden.json'), this.detectHidden)
  }
}
