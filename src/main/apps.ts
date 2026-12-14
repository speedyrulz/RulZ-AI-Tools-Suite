import type { ChildProcess } from 'node:child_process'
import { existsSync, readdirSync } from 'node:fs'
import { copyFile, mkdir, readdir, readFile, rm, stat } from 'node:fs/promises'
import { basename, dirname, join, relative, resolve, sep } from 'node:path'
import { shell } from 'electron'
import { CATALOG, findApp, launchEnv, SUITE_REPO } from '@shared/catalog'
import { requirementRefLabel } from '@shared/requirements'
import { isNewApp } from '@shared/seen'
import { cleanMore, cleanNotes, cleanNotesFor, firstNoteLine, moreFromTags, notesForInstalled, pickReleaseNotes } from '@shared/releaseNotes'
import { chooseVersions, filesOnlyInInstalled, heldAfterInstall, installedRelease, sourceTagFor, sourceTagPrefix, VERSIONS_LISTED } from '@shared/versions'
import type { LogLine } from '@shared/ipc'
import type {
  AppView,
  CatalogApp,
  ExtraComponent,
  InstalledInfo,
  InstallOptions,
  JobState,
  LatestInfo,
  ReadmeDoc,
  RequirementId,
  ShortcutOptions,
  StopInfo,
  StopResult,
  VersionList,
  VersionOffer
} from '@shared/types'
import {
  exists,
  extractZip,
  findFile,
  flattenSingleFolder,
  installFolder,
  listFiles,
  overlay,
  removeListedFiles,
  renameRetrying,
  stagingDir,
  swapInto
} from './archive'
import { CatalogCache } from './catalogCache'
import { download, publishedSha256 } from './download'
import { gitRollback, gitUpdate, type GitTools } from './gitVersions'
import {
  appReleases,
  branchSha,
  commitsSince,
  compareVersions,
  dropSharedLists,
  etagSnapshot,
  findAsset,
  GitHubError,
  headCommit,
  isNewer,
  latestRelease,
  loadEtags,
  matchingTags,
  recentReleases,
  releaseVersion,
  sourceArchiveUrl,
  type EtagEntry,
  type Release
} from './github'
import {
  assignProcesses,
  browserUrl,
  busyFromStatus,
  checkConfirm,
  chooseBrowserPort,
  CLOSE_WAIT_MS,
  descendantsOf,
  excludeSelf,
  foldersAround,
  insideDir,
  leftAlone,
  portFromProcesses,
  portFromSettings,
  newcomers,
  programNames,
  remainingOf,
  sameProcess,
  RUNNING_EVERY_MS,
  statusPageAnswers,
  stopKind,
  stopTargets,
  targetDirs,
  targetUsable,
  type ActItem,
  type ActMode,
  type ActOutcome,
  type BrowserPort,
  type ConfirmRecord,
  type Install,
  type ProcInfo,
  type RunTarget,
  type StatusAnswer
} from '@shared/running'
import {
  actOnProcesses,
  capture,
  launchDetached,
  listenerOwners,
  listProcessesIn,
  powershell,
  processAlive,
  programsRunningFrom,
  psString,
  realPathOf,
  runCommand,
  statusPage,
  tcpConnects
} from './process'
import { ensureRequirements, requirementLabel } from './requirements'
import { createShortcut, foreignShortcutPaths, removeShortcut, shortcutPaths } from './shortcuts'
import type { Store } from './store'

const LOG_LIMIT = 3000
/** A log is cut back to LOG_LIMIT lines once it is this many longer, not on every line (each cut moves every line). */
const LOG_SLACK = 500
const LATEST_TTL_MS = 30 * 60_000
/** A forced check this soon after the last one finished reuses its answers (GitHub allows 60 requests an hour). */
const FORCED_CHECK_GAP_MS = 60_000
/** GitHub is asked about newer READMEs and screenshots at most this often, unless the user asks for a check. */
const CATALOG_TTL_MS = 30 * 60_000
/** ...or this often while files from the last check are still to be fetched. */
const CATALOG_RETRY_MS = 5 * 60_000
/** Log lines are sent to the window in batches: a pip install can print hundreds a second. */
const LOG_FLUSH_MS = 100
/** Leftover partial downloads (kept so a retry can resume) are deleted after this long. */
const PART_MAX_AGE_MS = 7 * 24 * 3600_000
/**
 * Any other file in the downloads folder is left over (a finished download is deleted when its job ends, so only a
 * crash leaves one; launcher setups from before the updater deleted them) and is deleted after this long.
 */
const LEFTOVER_MAX_AGE_MS = 3600_000
/** How long quitting waits for cancelled jobs to stop their programs. */
const CANCEL_WAIT_MS = 15_000
/**
 * A start of an app this soon after its last start is dropped: a second Enter or a double-click on Launch, before
 * the app's window has come up, would open it twice. Later starts go through (some apps bring their window forward).
 */
export const LAUNCH_REPEAT_MS = 3000
/**
 * A starter that ends with code 0 within this time of its start has handed the app over (tray apps do). Long, because
 * a first run may install dependencies in the console before it hands over. An ordinary app that simply exits 0 late
 * costs one look at the programs running from its folder, which finds none and clears the badge at once.
 */
export const HANDOFF_WITHIN_MS = 15 * 60_000
/** How often an app that was handed over is looked for, until nothing runs from its folder. */
export const FOLLOW_EVERY_MS = 5000

/** How long the releases behind "Other versions" are kept; opening the list again within this shows the same rows. */
const VERSIONS_TTL_MS = 5 * 60_000

/** What "Other versions" needs from GitHub for one app. */
interface VersionData {
  /** The tags were only looked at up to a budget: older releases may exist that are not in `releases`. */
  truncated: boolean
  releases: Release[]
  /** Source apps: tag name -> commit of each source tag; null for the other apps. */
  sourceTags: Map<string, string> | null
}

/** The release the user chose to install in place of the latest one (see installVersion). */
interface PickedVersion {
  release: Release
  /** "v4.110.0" */
  version: string
  /** Source apps: the tag on the app's branch that holds this release's files, and the commit it names. */
  srcTag: string | null
  srcSha: string | null
  /** The install is held afterwards. */
  hold: boolean
}

/** The last GitHub answers per app, with when each was fetched. Older launchers wrote `at` + bare entries. */
interface LatestCache {
  at?: number
  /** LATEST_FORMAT of the launcher that saved it; an older one saved entries without release notes. */
  v?: number
  entries: Record<string, LatestInfo | { info: LatestInfo; at: number }>
}

/**
 * Saved answers of other formats are shown as they are but count as old (at 0), so the first check asks GitHub again and
 * the release notes come with it.
 */
const LATEST_FORMAT = 2

/** The asset that lists the SHA-256 of a release's other files. */
const SUMS_ASSET = '^SHA256SUMS$'
const SETUP_CWD = process.env.SystemRoot ?? 'C:\\Windows'
const IMAGE_EXT = /\.(png|jpe?g|webp|gif)$/i
// electron-builder's NSIS setups now and then crash at startup inside their System.dll plugin
// (0xC0000005, before doing anything); running them again works.
const ACCESS_VIOLATION = 0xc0000005

interface JobContext {
  appId: string
  signal: AbortSignal
  set: (patch: Partial<JobState>) => void
  log: (line: string) => void
  /** Downloads of this job, deleted when it ends. */
  files: string[]
}

interface LatestEntry {
  info: LatestInfo | null
  error: string | null
  release: Release | null
  /** When `info` was fetched (0 when it's unknown or the fetch failed). */
  at?: number
}

/**
 * The entry to keep after a fetch: a failed one (rate limit, offline) keeps the versions known before, with the
 * error for display, and stays due for another try.
 */
export function mergeLatest(prev: LatestEntry | undefined, next: LatestEntry): LatestEntry {
  if (next.info || !prev?.info) return next
  return { info: prev.info, error: next.error, release: prev.release, at: prev.at ?? 0 }
}

/** Reads the latest-versions cache, either format. */
export function readLatestCache(cache: LatestCache | null): Map<string, LatestEntry> {
  const out = new Map<string, LatestEntry>()
  if (!cache?.entries) return out
  for (const [id, e] of Object.entries(cache.entries)) {
    // A hand-edited or damaged file may hold anything: only objects are entries.
    if (!e || typeof e !== 'object' || Array.isArray(e)) continue
    const entry = 'info' in e ? e : { info: e, at: cache.at ?? 0 }
    const current = cache.v === LATEST_FORMAT
    // An entry without a version string would make every version comparison throw.
    if (entry.info && typeof entry.info === 'object' && typeof entry.info.version === 'string') {
      // Notes are read like the other saved fields: anything malformed is dropped.
      const { notes, moreNotes, notesFor, ...rest } = entry.info
      const info: LatestInfo = { ...rest }
      const clean = cleanNotes(notes)
      if (clean) {
        info.notes = clean
        const f = cleanNotesFor(notesFor)
        if (f !== undefined) info.notesFor = f
        const more = cleanMore(moreNotes)
        if (more) info.moreNotes = more
      }
      out.set(id, { info, error: null, release: null, at: current ? (entry.at ?? 0) : 0 })
    }
  }
  return out
}

/**
 * What the running-apps feature needs from the PC (looking at programs, closing them, asking a port). Tests give it
 * fakes; the launcher uses the real ones from process.ts.
 */
export interface ProcessTools {
  /**
   * The programs running from inside any of the folders; null when they can't be listed. With `detail` also which of
   * them show a window, and the programs they started outside the folders (flagged `outside`).
   */
  list(dirs: string[], detail?: boolean): Promise<ProcInfo[] | null>
  /**
   * Ends programs or asks them to close, one round: each only if the process with that id still has the program file
   * and start time it was listed with, and on that same process object (never a bare taskkill by id). Null when the
   * round could not be made at all.
   */
  act(items: ActItem[]): Promise<ActOutcome[] | null>
  /** The real path of a file or folder (links followed); null when it can't be resolved. */
  realpath(path: string): string | null
  /** The ids of the programs listening on a port of this PC (null: not readable, or nothing listens). */
  listeners(port: number): Promise<number[] | null>
  /** Something listens on this PC's port (a TCP connect; no request is made). */
  connects(port: number): Promise<boolean>
  /** What GET /_rulz/status answers on this PC's port; null when nothing answers. */
  status(port: number): Promise<StatusAnswer | null>
  /** A program with this id exists now. */
  alive(pid: number): boolean
  /** The text of settings.json in a folder under %APPDATA% (null when it isn't there). */
  readSettings(dirName: string): Promise<string | null>
  sleep(ms: number): Promise<void>
}

const realTools: ProcessTools = {
  list: listProcessesIn,
  act: actOnProcesses,
  realpath: realPathOf,
  listeners: listenerOwners,
  connects: (port) => tcpConnects(port),
  status: statusPage,
  alive: processAlive,
  readSettings: async (dirName) => {
    const base = process.env.APPDATA
    if (!base || /[\\/]/.test(dirName)) return null
    return readFile(join(base, dirName, 'settings.json'), 'utf8').catch(() => null)
  },
  sleep: (ms) => new Promise((resolve) => setTimeout(resolve, ms))
}

/** What the last look at the PC found of one app. */
/** What a listing after a Stop shows: the planned programs still running, the app's programs now, and ones the plan did not hold. */
interface Look {
  left: ProcInfo[]
  own: ProcInfo[]
  raw: ProcInfo[]
  fresh: ProcInfo[]
}

interface FoundApp {
  /** The page of a browser app that answered on its port (always 127.0.0.1); null otherwise. */
  browserUrl: string | null
  /** The port it was asked on, and whether it came from the command line (so a connection was proof enough). */
  port: number | null
  fromCommandLine: boolean
  /** The install folder it was found for: an app installed anew somewhere else is another install. */
  dir: string
}

/** Open in browser needs a listing no older than this. */
const OPEN_LISTING_MAX_AGE_MS = 10_000

export interface AppManagerOptions {
  store: Store
  catalogDir: string
  /** Where newer READMEs and screenshots from GitHub are kept; without it only the bundled catalog is shown. */
  catalogCacheDir?: string
  /** The launcher's version: a cache written by another version starts over. */
  launcherVersion?: string
  downloadsDir: string
  iconsDir: string
  emitApps: (apps: AppView[]) => void
  emitJob: (job: JobState) => void
  /** Log lines in order, batched (every 100 ms at most, and before each job update). */
  emitLog: (lines: LogLine[]) => void
  /** The record of when each app was last started (usage.ts). Left out, nothing is recorded and no app has a time. */
  usage?: { lastUsed(id: string): number | null; record(id: string): Promise<boolean | void>; clear(): Promise<void> }
  /** How programs are looked at, closed and asked (tests only). */
  procs?: ProcessTools
}

function expandEnv(path: string): string {
  return path.replace(/%([^%]+)%/g, (whole, name: string) => process.env[name] ?? whole)
}

/** "Receiving objects:  40% (11/27)" → "Receiving objects:", for collapsing progress counters into one line. */
function progressKey(line: string): string | null {
  return /^(.{3,60}?:)\s+\d{1,3}% /.exec(`${line} `)?.[1] ?? null
}

/**
 * Waits (checking twice a second) until `done` is true or `ms` have passed. A cancelled job stops waiting at once:
 * quitting gives jobs only a few seconds to stop.
 */
async function waitUntil(done: () => boolean, ms: number, signal: AbortSignal): Promise<void> {
  for (let waited = 0; waited < ms && !done(); waited += 500) {
    if (signal.aborted) throw new Error('Cancelled')
    await new Promise((r) => setTimeout(r, 500))
  }
  if (signal.aborted) throw new Error('Cancelled')
}

/** Stops a job whose Cancel was clicked; the job runner ends it as cancelled. */
function throwIfCancelled(signal: AbortSignal): void {
  if (signal.aborted) throw new Error('Cancelled')
}

/** As throwIfCancelled, first removing the extracted copy a cancelled install would leave behind. */
async function dropStagedIfCancelled(signal: AbortSignal, staged: string): Promise<void> {
  if (signal.aborted) await rm(staged, { recursive: true, force: true }).catch(() => undefined)
  throwIfCancelled(signal)
}

/** Runs an NSIS setup or uninstaller silently, retrying the occasional startup crash. */
async function runSetupProgram(run: string[], ctx: JobContext): Promise<number> {
  let code = 0
  for (let attempt = 1; attempt <= 3; attempt++) {
    code = await runCommand(run, { cwd: SETUP_CWD, signal: ctx.signal, gui: true })
    if ((code | 0) !== (ACCESS_VIOLATION | 0)) break
    ctx.log(`The setup program crashed while starting (attempt ${attempt} of 3).`)
  }
  return code
}

/** The install can't go on until these are installed by hand. */
class MissingRequirementsError extends Error {
  /** `labels` name what is needed, in the app's terms ("Python 3.11+"). */
  constructor(
    readonly missing: RequirementId[],
    labels: string[]
  ) {
    super(
      `${labels.join(' and ')} ${missing.length > 1 ? 'are' : 'is'} needed first. ` +
        'Follow the install steps, then try again.'
    )
  }
}

function errorText(e: unknown): string {
  if (e instanceof GitHubError && e.status === 404) return "This app isn't published on GitHub yet."
  return e instanceof Error ? e.message : String(e)
}

/**
 * The first usable entry in findUninstallEntry's output: one JSON object per line, with the install location (l),
 * uninstall command (u) and version (v). Pure, for tests.
 */
export function parseUninstallEntries(out: string | null): { location: string; version: string | null } | null {
  for (const line of out?.split(/\r?\n/) ?? []) {
    let e: { l?: unknown; u?: unknown; v?: unknown }
    try {
      e = JSON.parse(line) as typeof e
    } catch {
      continue
    }
    const text = (v: unknown): string => (typeof v === 'string' ? v.trim() : '')
    // electron-builder leaves InstallLocation empty here; the uninstaller sits in the install folder.
    const uninstaller = /^"?([^"]+\.exe)/i.exec(text(e.u))?.[1]
    const location = text(e.l) || (uninstaller ? dirname(uninstaller) : null)
    if (location) return { location, version: text(e.v) || null }
  }
  return null
}

/** Finds an app installed by its own setup program in the Windows "Installed apps" list. */
async function findUninstallEntry(displayName: string): Promise<{ location: string; version: string | null } | null> {
  // One PowerShell call reads both lists, the per-user one first (it wins when both have the app). Its output is
  // UTF-8: reg.exe's would garble an install path under C:\Users\José.
  const out = await powershell(
    "Get-ItemProperty 'HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\*', " +
      "'HKLM:\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\*' -ErrorAction SilentlyContinue | " +
      `Where-Object { $_.DisplayName -eq ${psString(displayName)} } | ` +
      'ForEach-Object { ConvertTo-Json -Compress @{ l = [string]$_.InstallLocation; u = [string]$_.UninstallString; v = [string]$_.DisplayVersion } }'
  )
  return parseUninstallEntries(out)
}

/** Installs, updates, launches and removes the apps in the catalog. */
export class AppManager {
  private latest = new Map<string, LatestEntry>()
  private jobs = new Map<string, { state: JobState; abort: AbortController; done: Promise<void> }>()
  private logs = new Map<string, string[]>()
  private running = new Map<string, ChildProcess>()
  /**
   * Apps whose starter ended with code 0 soon after the start (a hand-off to a tray program) and that still run from
   * their folder. Counted as running like `running`, but there is no ChildProcess to give.
   */
  private followed = new Set<string>()
  /**
   * Apps found running from their folder by the last look (pollRunning), however they were started. Kept current every
   * RUNNING_EVERY_MS while the launcher's window is showing (setWatching).
   */
  private found = new Map<string, FoundApp>()
  private watching = false
  private pollTimer: ReturnType<typeof setTimeout> | null = null
  /** The look in progress: calls made meanwhile share it, so two never run at once. */
  private pollRun: Promise<void> | null = null
  /** When the latest successful look began (`performance.now()`): an answer older than a hand-off proves nothing about it. */
  private pollStartedAt = -1
  /** Counts the ends of the stops of each app: a look that began before the latest end saw the app as it was. */
  private stopGen = new Map<string, number>()
  /** The latest stop of each app: another Stop of the same app waits for it. */
  private stopRuns = new Map<string, Promise<unknown>>()
  /** What each app's Stop question showed (the programs, whether it was busy, when): a Stop goes ahead only on a recent one. */
  private confirms = new Map<string, ConfirmRecord>()
  /** Stops whose outcome was not known: the programs they were about, to check again. */
  private pending = new Map<string, { scope: ProcInfo[]; others: ProcInfo[]; outside: ProcInfo[] }>()
  /** The window has told the manager whether it shows (setWatching was called): hidden then means no timers. */
  private watchSet = false
  /** Followed apps whose look-up waits for the window to show again, and the ones whose look is running now. */
  private followPaused = new Set<string>()
  private followBusy = new Set<string>()
  private followLooks = new Map<string, () => void>()
  /** When each followed app was last handed over. */
  private handoffAt = new Map<string, number>()
  private readonly tools: ProcessTools
  /** The 5 s look-up of each followed app: its pending timer, or null while a look is in progress. One per app. */
  private followLoops = new Map<string, ReturnType<typeof setTimeout> | null>()
  /** Counts the hand-offs of each followed app: a look whose answer predates the latest one proves nothing about it. */
  private followGen = new Map<string, number>()
  /** When each app was last started (`performance.now()`), to drop a repeat right after it. */
  private startedAt = new Map<string, number>()
  /** The screenshots shipped with the launcher, by app. */
  private screenshots = new Map<string, string[]>()
  private catalog: CatalogCache | null
  /** Finding installs made outside the launcher (searches the registry); done once, after the window is up. */
  private detected: Promise<void> = Promise.resolve()
  private pendingLogs: LogLine[] = []
  private logTimer: ReturnType<typeof setTimeout> | null = null
  /** The GitHub check in progress, shared by calls made while it runs. */
  private refreshing: { force: boolean; done: Promise<void> } | null = null
  /** When the last forced check finished successfully. */
  private lastForcedAt = 0
  /** Set once quitting has begun: no new jobs. */
  private closing = false
  /** Apps between the first check of an action and its job's start (the checks wait for PowerShell, say). */
  private preparing = new Set<string>()
  /** The folders that running installs fill, by app. */
  private installDirs = new Map<string, string>()

  constructor(private readonly o: AppManagerOptions) {
    this.tools = o.procs ?? realTools
    this.catalog =
      o.catalogCacheDir && o.launcherVersion
        ? new CatalogCache({
            repo: SUITE_REPO,
            branch: 'main',
            bundledDir: o.catalogDir,
            cacheDir: o.catalogCacheDir,
            launcherVersion: o.launcherVersion,
            appIds: CATALOG.map((a) => a.id)
          })
        : null
  }

  /** Newer READMEs and screenshots from GitHub are used (the setting is on, and there is a cache). */
  private get liveCatalog(): CatalogCache | null {
    return this.o.store.getSettings().liveReadme ? this.catalog : null
  }

  /** Quick: everything the first window needs. The slower search for outside installs runs afterwards. */
  async init(): Promise<void> {
    for (const app of CATALOG) {
      const dir = join(this.o.catalogDir, app.id, 'screenshots')
      const files = existsSync(dir) ? readdirSync(dir).filter((f) => IMAGE_EXT.test(f)).sort() : []
      this.screenshots.set(app.id, files.map((f) => `rulz://catalog/${app.id}/screenshots/${encodeURIComponent(f)}`))
    }
    await this.catalog?.load()
    // The last GitHub answers, so cards have versions at once and repeated launches don't use up the API's
    // 60 requests an hour; with their ETags, asking again is a short answer while nothing changed (still a request).
    const cache = await this.o.store.loadCache<LatestCache | null>('latest-cache.json', null)
    for (const [id, entry] of readLatestCache(cache)) this.latest.set(id, entry)
    loadEtags(await this.o.store.loadCache<Record<string, EtagEntry> | null>('github-etags.json', null))
    void this.cleanDownloads()
  }

  /** Looks for installs made outside the launcher; the window shows them when found. */
  detectInstalls(): Promise<void> {
    this.detected = this.reconcileInstalls(true)
      .catch(() => undefined)
      .then(() => this.changed())
    return this.detected
  }

  private async cleanDownloads(): Promise<void> {
    const dir = this.o.downloadsDir
    for (const name of await readdir(dir).catch(() => [] as string[])) {
      const file = join(dir, name)
      const s = await stat(file).catch(() => null)
      if (!s?.isFile()) continue
      const maxAge = /\.part(\.json)?$/.test(name) ? PART_MAX_AGE_MS : LEFTOVER_MAX_AGE_MS
      if (Date.now() - s.mtimeMs > maxAge) await rm(file, { force: true }).catch(() => undefined)
    }
  }

  // ---------- Views ----------

  views(): AppView[] {
    return CATALOG.map((app) => this.view(app))
  }

  private view(app: CatalogApp): AppView {
    const installed = this.o.store.getInstalled(app.id)
    const latest = this.latest.get(app.id)
    // The check itself still runs for a held app, so its page can say what is available; the lists only count updates
    // that are offered, so `updateAvailable` stays false while the app is held.
    const held = !!installed?.managed && installed.held === true
    const newer = this.updateAvailable(app, installed, latest?.info ?? null)
    return {
      app,
      icon: this.iconUrl(app.id),
      screenshots: this.screenshotUrls(app.id),
      installed,
      // Kept rather than forgotten: a drive that isn't connected, or a folder moved for a moment, comes back.
      missing: !!installed && !installed.needsSetup && !existsSync(installed.launchPath),
      // Notes picked for another installed version (it changed since the last check) are left out until the next check.
      latest: latest?.info ? notesForInstalled(latest.info, installed?.version ?? null) : null,
      latestError: latest?.error ?? null,
      updateAvailable: newer && !held,
      held,
      newerAvailable: newer,
      running: this.isRunning(app.id) || this.foundNow(app.id) !== null,
      browserUrl: this.foundNow(app.id)?.browserUrl ?? null,
      job: this.jobs.get(app.id)?.state ?? null,
      isNew: isNewApp(!!installed, app.id, this.o.store.getSettings().seenApps),
      lastUsed: this.o.usage?.lastUsed(app.id) ?? null
    }
  }

  /** Started by the launcher and not closed, or handed over to a program that still runs from the app's folder. */
  private isRunning(id: string): boolean {
    return this.running.has(id) || this.followed.has(id)
  }

  /**
   * Keeps an app counted as running after its starter handed over and exited. Looks at the programs running from its
   * folder every FOLLOW_EVERY_MS (one look at a time, started when the last one ends), until none runs, the app is
   * uninstalled or the launcher quits.
   */
  private follow(appId: string, dir: string): void {
    this.followed.add(appId)
    this.followGen.set(appId, (this.followGen.get(appId) ?? 0) + 1)
    this.handoffAt.set(appId, performance.now())
    // A second start while followed adds nothing but the new generation: the loop of the first one goes on.
    if (this.followLoops.has(appId) || this.closing) return
    this.followLoops.set(appId, null)
    const look = async (): Promise<void> => {
      let running = false
      const gen = this.followGen.get(appId)
      this.followBusy.add(appId)
      try {
        if (this.watching) {
          // The look for all apps keeps `found` current; only one that began before this hand-off is not enough.
          if (this.pollStartedAt < (this.handoffAt.get(appId) ?? 0)) await this.pollFresh()
          running = this.foundNow(appId) !== null
        } else {
          running = (await programsRunningFrom(this.o.store.getInstalled(appId)?.dir ?? dir)).length > 0
        }
      } catch {
        // A list that can't be read counts as nothing running, as programsRunningFrom itself does.
      } finally {
        this.followBusy.delete(appId)
      }
      // Stopped meanwhile (uninstalled, quitting): nothing more to do, and nothing to send.
      if (!this.followLoops.has(appId)) return
      // An empty list from a look that began before the latest hand-off says nothing about the new copy: look again.
      const stale = !running && gen !== this.followGen.get(appId)
      if ((!running && !stale) || this.closing || !this.o.store.getInstalled(appId)) {
        this.stopFollowing(appId)
        this.changed()
        return
      }
      // The window is hidden: no timer runs; the look resumes when it shows again (setWatching).
      if (this.suspended()) {
        this.followPaused.add(appId)
        this.followLoops.set(appId, null)
        return
      }
      const timer = setTimeout(() => void look(), FOLLOW_EVERY_MS)
      timer.unref?.()
      this.followLoops.set(appId, timer)
    }
    this.followLooks.set(appId, () => void look())
    void look()
  }

  /** Stops following one app, or all of them. Nothing is sent: the caller does that when the views change. */
  private stopFollowing(appId?: string): void {
    for (const id of appId ? [appId] : [...this.followLoops.keys()]) {
      const timer = this.followLoops.get(id)
      if (timer) clearTimeout(timer)
      this.followLoops.delete(id)
      this.followGen.delete(id)
      this.handoffAt.delete(id)
      this.followed.delete(id)
      this.followPaused.delete(id)
      this.followBusy.delete(id)
      this.followLooks.delete(id)
    }
  }

  private isNewNow(id: string): boolean {
    return isNewApp(!!this.o.store.getInstalled(id), id, this.o.store.getSettings().seenApps)
  }

  /** The user opened the app's page: it is not New any more. */
  async markSeen(id: string): Promise<void> {
    if (!findApp(id)) return
    const was = this.isNewNow(id)
    await this.o.store.markSeen(id)
    // The views are sent again only when this changed what a card shows.
    if (was !== this.isNewNow(id)) this.changed()
  }

  private updateAvailable(app: CatalogApp, installed: InstalledInfo | null, latest: LatestInfo | null): boolean {
    if (!installed?.managed || !installed.version || !latest) return false
    if (app.install.kind === 'source') return latest.version !== installed.version
    return isNewer(latest.version, installed.version)
  }

  private changed(): void {
    this.o.emitApps(this.views())
  }

  // ---------- Catalog files (README, screenshots, icon) ----------

  /** The app's screenshots: GitHub's list once known, with each file's hash in the URL so a new picture isn't cached. */
  private screenshotUrls(appId: string): string[] {
    const live = this.liveCatalog?.screenshots(appId)
    if (!live) return this.screenshots.get(appId) ?? []
    return live.map((s) => `rulz://catalog/${appId}/screenshots/${encodeURIComponent(s.name)}?v=${s.sha.slice(0, 12)}`)
  }

  private iconUrl(appId: string): string {
    const sha = this.liveCatalog?.entry(`${appId}/icon.png`)?.sha
    return `rulz://catalog/${appId}/icon.png${sha ? `?v=${sha.slice(0, 12)}` : ''}`
  }

  /** The file behind a rulz://catalog/ path: a newer copy from GitHub when there is one, else the bundled file. */
  catalogFile(rel: string): string | null {
    if (this.catalog) return this.catalog.file(rel, !!this.liveCatalog)
    const file = resolve(this.o.catalogDir, rel)
    return file.startsWith(resolve(this.o.catalogDir) + sep) ? file : null
  }

  /**
   * Asks GitHub for newer READMEs, README images, screenshots and icons (one API request; the files themselves come
   * from raw.githubusercontent.com, which has no hourly limit) and keeps them. Unless `force`, a check from the last
   * 30 minutes is enough. Off when the "latest README" setting is.
   */
  async syncCatalog(force: boolean): Promise<void> {
    const cache = this.liveCatalog
    const ttl = cache?.hasFailures() ? CATALOG_RETRY_MS : CATALOG_TTL_MS
    if (!cache || (!force && Date.now() - cache.checkedAt() < ttl)) return
    try {
      const r = await cache.sync()
      await this.o.store.saveCache('github-etags.json', etagSnapshot()).catch(() => undefined)
      if (r.changed) this.changed()
    } catch {
      // Offline or rate-limited: the files known so far stay, and the next check tries again.
    }
  }

  defaultDir(appId: string): string {
    const app = this.app(appId)
    return join(this.o.store.getSettings().installRoot, app.folderName)
  }

  getLog(appId: string): string[] {
    return (this.logs.get(appId) ?? []).slice(-LOG_LIMIT)
  }

  private app(appId: string): CatalogApp {
    const app = findApp(appId)
    if (!app) throw new Error(`Unknown app: ${appId}`)
    return app
  }

  /**
   * Picks up apps installed outside the launcher. Records whose files are gone are kept (the view marks them
   * missing) instead of being forgotten with their shortcuts left behind. `registry` also searches Windows'
   * installed-apps list, which is slow, so only the startup check does it.
   */
  private async reconcileInstalls(registry: boolean): Promise<void> {
    await Promise.all(
      CATALOG.map(async (app) => {
        // A found install whose files are gone may have moved: look for it again.
        const known = this.o.store.getInstalled(app.id)
        const lost = !!known && !known.managed && !existsSync(known.launchPath)
        if ((known && !lost) || this.o.store.isDetectHidden(app.id)) return

        let launchPath: string | null = null
        let version: string | null = null
        for (const p of app.detect ?? []) {
          if (existsSync(expandEnv(p))) {
            launchPath = expandEnv(p)
            break
          }
        }
        if (!launchPath && registry && app.install.kind === 'installer') {
          const entry = await findUninstallEntry(app.install.uninstallName)
          const exe = entry && join(entry.location, app.launch.target)
          if (exe && existsSync(exe)) {
            launchPath = exe
            version = entry.version ? `v${entry.version}` : null
          }
        }
        // An install started (or still in its checks) while this looked doesn't get replaced.
        if (launchPath && this.o.store.getInstalled(app.id) === known && !this.busy(app.id)) {
          await this.o.store.setInstalled(app.id, this.externalInfo(app, launchPath, version))
        }
      })
    )
  }

  private externalInfo(app: CatalogApp, launchPath: string, version: string | null): InstalledInfo {
    // A path ending in the catalog's launch target (e.g. bin\App.exe) has its install folder above that.
    const target = app.launch.target.toLowerCase()
    const matches = launchPath.toLowerCase().endsWith(`\\${target}`)
    return {
      dir: matches ? launchPath.slice(0, launchPath.length - target.length - 1) : dirname(launchPath),
      launchPath,
      launchArgs: matches ? (app.launch.args ?? []) : [],
      version,
      method: 'external',
      managed: false,
      installedAt: new Date().toISOString(),
      shortcuts: { desktop: null, startMenu: null },
      components: [],
      needsSetup: false
    }
  }

  // ---------- GitHub ----------

  /**
   * Asks GitHub for the newest versions; unless `force`, answers from the last 30 minutes are reused. A call made while
   * a check runs shares it (the startup check and a click on Refresh), except that a forced one asks again after an
   * unforced one, which may have reused answers.
   */
  refreshLatest(force = true): Promise<void> {
    const running = this.refreshing
    if (running && (running.force || !force)) return running.done
    const done = (running?.done ?? Promise.resolve()).catch(() => undefined).then(() => this.checkLatest(force))
    const entry = { force, done }
    this.refreshing = entry
    void done
      .catch(() => undefined)
      .then(() => {
        if (this.refreshing === entry) this.refreshing = null
      })
    return done
  }

  private async checkLatest(asked: boolean): Promise<void> {
    // A forced check costs about ten of GitHub's 60 requests an hour: one right after another reuses its answers.
    const force = asked && Date.now() - this.lastForcedAt >= FORCED_CHECK_GAP_MS
    // Asked for: the release pages and branch heads the apps share are fetched again, not taken from the last minute.
    if (force) dropSharedLists()
    // Newer READMEs and screenshots, alongside the version checks.
    const catalog = this.syncCatalog(force)
    // Cheap: only the catalog's known program paths (the registry search ran at startup).
    await this.reconcileInstalls(false)
    const now = Date.now()
    // Each app on its own: one that failed (or isn't published) doesn't make the others' answers stale.
    const due = CATALOG.filter((a) => {
      const e = this.latest.get(a.id)
      return force || !e?.info || !e.at || now - e.at >= LATEST_TTL_MS
    })
    let failed = false
    if (due.length) {
      await Promise.all(
        due.map(async (app) => {
          const prev = this.latest.get(app.id)
          const entry = mergeLatest(prev, await this.fetchLatest(app, prev))
          // An app not on GitHub yet always has an error; that is no reason to ask again.
          if (entry.error && app.repo) failed = true
          this.latest.set(app.id, entry)
        })
      )
      await this.saveLatestCache()
    }
    await this.relabelInstalled()
    await catalog
    // Only a check whose answers all came back counts: after a failed one (offline, rate limit) a retry asks again.
    if (force && !failed) this.lastForcedAt = Date.now()
    this.changed()
  }

  /**
   * A source install keeps the label its commit had when it was installed. Installed between a merge and its version
   * tag, that is "v3.42.0 + 1 commit" while the same commit is now "v3.43.0": the app page then shows an older
   * installed version next to the latest and no Update button (rightly: it is the same commit). Takes the newer label.
   */
  private async relabelInstalled(): Promise<void> {
    for (const app of CATALOG) {
      if (app.install.kind !== 'source') continue
      const installed = this.o.store.getInstalled(app.id)
      const info = this.latest.get(app.id)?.info
      if (!installed?.managed || !installed.version || !info || info.version !== installed.version) continue
      if (installed.versionLabel === info.label || info.label === info.version) continue
      await this.o.store.setInstalled(app.id, { ...installed, versionLabel: info.label }).catch(() => undefined)
    }
  }

  /** After a settings change: turning the GitHub README setting on or off changes which files are shown. */
  settingsChanged(): void {
    this.changed()
    void this.syncCatalog(false)
  }

  private async saveLatestCache(): Promise<void> {
    const entries: LatestCache['entries'] = {}
    for (const [id, e] of this.latest) if (e.info) entries[id] = { info: e.info, at: e.at ?? 0 }
    await this.o.store.saveCache('latest-cache.json', { v: LATEST_FORMAT, entries } satisfies LatestCache).catch(() => undefined)
    await this.o.store.saveCache('github-etags.json', etagSnapshot()).catch(() => undefined)
  }

  private async fetchLatest(app: CatalogApp, prev?: LatestEntry): Promise<LatestEntry> {
    if (!app.repo) return { info: null, error: "This app isn't published on GitHub yet.", release: null }
    try {
      if (app.install.kind === 'source') {
        // Source installs follow the app's branch; the label names the latest release when there is one, plus the
        // app's commits since (counted on main, where the branch is split from).
        const repo = app.repo
        const old = prev?.info
        // One shared request names every source app's branch head; the commit itself (for its date) is only asked
        // for when the head moved.
        const head = async (): Promise<{ sha: string; date: string | null }> => {
          const sha = await branchSha(repo, app.branch).catch(() => null)
          if (sha && old?.version === sha) return { sha, date: old.date }
          return headCommit(repo, app.branch)
        }
        const [c, release] = await Promise.all([head(), latestRelease(repo, app.tagPrefix)])
        const tag = release && releaseVersion(release.tag, app.tagPrefix)
        // The count only changes with the app's branch, so an unchanged head keeps the label it had.
        const same = !!tag && old?.version === c.sha && (old.label === tag || old.label.startsWith(`${tag} + `))
        let label = `${app.branch} @ ${c.sha.slice(0, 7)}`
        if (same && old) label = old.label
        else {
          const ahead =
            release?.date ? await commitsSince(app.repo, 'main', app.path, release.date).catch(() => null) : null
          if (tag && ahead === 0) label = tag
          else if (tag && ahead) label = `${tag} + ${ahead} commit${ahead === 1 ? '' : 's'}`
        }
        return {
          info: {
            version: c.sha,
            label,
            date: c.date,
            downloadSize: null,
            url: `https://github.com/${app.repo}/commits/${app.branch}`
          },
          error: null,
          release: null,
          at: Date.now()
        }
      }
      // A release whose files are still uploading (or failed to) is passed over for the one before it.
      const pattern = app.install.asset
      const release = await latestRelease(app.repo, app.tagPrefix, (r) => !!findAsset(r, pattern))
      if (!release) return { info: null, error: 'No release with a Windows download has been published yet.', release: null }
      const version = releaseVersion(release.tag, app.tagPrefix)
      // The releases the update brings, from the pages already read (nothing more is asked of GitHub).
      const installedVersion = this.o.store.getInstalled(app.id)?.version ?? null
      const picked = pickReleaseNotes(
        release.found ?? [{ tag: release.tag, notes: release.notes }],
        app.tagPrefix,
        installedVersion,
        release.tag,
        compareVersions
      )
      const notes = picked.notes
      // Found by tag: no list was read, so only the newest has notes, and the other tags are counted for "and N more".
      const more = release.found ? picked.more : notes.length ? moreFromTags(release.tags ?? [], app.tagPrefix, installedVersion, release.tag, compareVersions) : 0
      return {
        info: {
          version,
          label: version,
          date: release.date,
          downloadSize: findAsset(release, pattern)?.size ?? null,
          url: release.htmlUrl,
          ...(notes.length ? { notes, notesFor: installedVersion ?? '', ...(more ? { moreNotes: more } : {}) } : {})
        },
        error: null,
        release,
        at: Date.now()
      }
    } catch (e) {
      return { info: null, error: errorText(e), release: null }
    }
  }

  async readme(appId: string, live: boolean): Promise<ReadmeDoc> {
    const app = this.app(appId)
    const linkBase = app.repo ? `https://github.com/${app.repo}/blob/main/${app.path}/` : null
    // The catalog copy, newer from GitHub when one was fetched (syncCatalog); its images are kept the same way.
    const cache = live ? this.liveCatalog : null
    const file = this.catalogFile(`${appId}/README.md`) ?? join(this.o.catalogDir, appId, 'README.md')
    const markdown = await readFile(file, 'utf8').catch(() => `# ${app.name}\n\n${app.description}`)
    const source = cache?.readmeFromGitHub(appId) ? 'github' : 'bundled'
    // Each image's hash goes in its URL, so one replaced since it was last shown isn't taken from Chromium's cache.
    const assetVersions: Record<string, string> = {}
    for (const [path, e] of cache?.entries(`${appId}/repo/`) ?? []) assetVersions[path] = e.sha.slice(0, 12)
    return { markdown, assetBase: `rulz://catalog/${appId}/repo/`, linkBase, source, assetVersions }
  }

  // ---------- Jobs ----------

  /** Sends the log lines gathered since the last batch. */
  private flushLogs(): void {
    if (this.logTimer) clearTimeout(this.logTimer)
    this.logTimer = null
    if (!this.pendingLogs.length) return
    const lines = this.pendingLogs
    this.pendingLogs = []
    this.o.emitLog(lines)
  }

  private queueLog(line: LogLine): void {
    const last = this.pendingLogs.at(-1)
    // A progress counter moving on within one batch only needs its newest value sent.
    if (line.replace && last && last.appId === line.appId) this.pendingLogs[this.pendingLogs.length - 1] = { ...line, replace: last.replace }
    else this.pendingLogs.push(line)
    this.logTimer ??= setTimeout(() => this.flushLogs(), LOG_FLUSH_MS)
  }

  private startJob(appId: string, action: JobState['action'], work: (ctx: JobContext) => Promise<void>): void {
    if (this.closing) throw new Error('The launcher is closing.')
    if (this.jobs.has(appId)) throw new Error('This app is already being installed or updated.')
    const abort = new AbortController()
    let finished!: () => void
    const done = new Promise<void>((resolve) => (finished = resolve))
    const job = { state: { appId, action, phase: 'resolving', label: 'Starting…', progress: null } as JobState, abort, done }
    const log: string[] = []
    this.jobs.set(appId, job)
    this.logs.set(appId, log)

    const ctx: JobContext = {
      appId,
      files: [],
      signal: abort.signal,
      set: (patch) => {
        job.state = { ...job.state, ...patch }
        // Lines logged before a state change arrive before it.
        this.flushLogs()
        this.o.emitJob(job.state)
      },
      log: (line) => {
        const key = progressKey(line)
        const replace = !!key && log.length > 0 && progressKey(log[log.length - 1]) === key
        if (replace) log[log.length - 1] = line
        else log.push(line)
        if (log.length > LOG_LIMIT + LOG_SLACK) log.splice(0, log.length - LOG_LIMIT)
        this.queueLog({ appId, line, replace })
      }
    }
    this.changed()
    void work(ctx)
      .then(
        () => ctx.set({ phase: 'done', label: 'Done', progress: 1 }),
        (e) => {
          const cancelled = abort.signal.aborted
          ctx.log(cancelled ? 'Cancelled.' : `Error: ${errorText(e)}`)
          ctx.set({
            phase: cancelled ? 'cancelled' : 'error',
            label: cancelled ? 'Cancelled' : 'Failed',
            error: cancelled ? undefined : errorText(e),
            progress: null,
            hasLog: log.length > 1,
            missing: e instanceof MissingRequirementsError ? e.missing : undefined
          })
        }
      )
      .finally(() => {
        this.jobs.delete(appId)
        // The requirement checks aren't dropped here: a winget install drops them itself, and checking again after
        // every job (uninstalls too) would start six programs for nothing.
        this.changed()
        for (const f of ctx.files) void rm(f, { force: true }).catch(() => undefined)
        finished()
      })
  }

  /**
   * Marks the app busy from an action's first check until its job starts. Those checks wait (for PowerShell, say), and
   * a second click, or Uninstall clicked during an update's checks, must not pass them on the record the first saw.
   * Call the returned function once the job has started (or the checks failed).
   */
  private reserve(appId: string): () => void {
    if (this.closing) throw new Error('The launcher is closing.')
    if (this.jobs.has(appId) || this.preparing.has(appId)) throw new Error('This app is already being installed or updated.')
    this.preparing.add(appId)
    return () => this.preparing.delete(appId)
  }

  /** True while the app has a job, or one is about to start. */
  private busy(appId: string): boolean {
    return this.jobs.has(appId) || this.preparing.has(appId)
  }

  /**
   * The name of an app whose folder overlaps `dir` (the same folder, one inside it, or one around it): a running
   * install that will fill it, or a launcher-made install. Its update would replace the folder, and its uninstall would
   * recycle it, with the other app inside.
   */
  private dirInUse(appId: string, dir: string): string | null {
    const a = dir.toLowerCase().replace(/[\\/]+$/, '')
    const overlaps = (other: string): boolean => {
      const b = other.toLowerCase().replace(/[\\/]+$/, '')
      return a === b || a.startsWith(`${b}\\`) || b.startsWith(`${a}\\`)
    }
    for (const [id, other] of this.installDirs) if (id !== appId && overlaps(other)) return findApp(id)?.name ?? id
    for (const app of CATALOG) {
      const info = this.o.store.getInstalled(app.id)
      if (app.id !== appId && info?.managed && overlaps(info.dir)) return app.name
    }
    return null
  }

  /**
   * Refuses to replace or recycle an app's folder while another installed app lives inside it (an install made
   * before overlapping folders were refused): a portable app's update deletes the old folder, and an uninstall moves
   * all of it to the Recycle Bin.
   */
  private assertNothingInside(app: CatalogApp, dir: string, what: string): void {
    const root = `${dir.toLowerCase().replace(/[\\/]+$/, '')}\\`
    // An install whose folder is already gone (deleted by hand) has nothing left to lose.
    const inside = CATALOG.filter((a) => {
      const other = a.id === app.id ? undefined : this.o.store.getInstalled(a.id)
      return !!other && other.dir.toLowerCase().startsWith(root) && existsSync(other.dir)
    })
    if (!inside.length) return
    const names = inside.map((a) => a.name).join(' and ')
    const many = inside.length > 1
    throw new Error(
      `${names} ${many ? 'are' : 'is'} installed inside ${app.name}'s folder, and ${what} would take ${many ? 'them' : 'it'} ` +
        `too. Uninstall or move ${many ? 'them' : 'it'} first.`
    )
  }

  cancel(appId: string): void {
    this.jobs.get(appId)?.abort.abort()
  }

  /** Cancels every running job and waits (up to a limit) for their programs to stop. Called when quitting. */
  async cancelAll(): Promise<void> {
    // The window stays usable while this waits; an install started now would be cut off by the quit.
    this.closing = true
    this.stopFollowing()
    this.setWatching(false)
    const running = [...this.jobs.values()]
    for (const job of running) job.abort.abort()
    await Promise.race([
      Promise.all(running.map((j) => j.done)),
      new Promise((r) => setTimeout(r, CANCEL_WAIT_MS))
    ])
    this.flushLogs()
  }

  /** Names of the apps with a running job, or one about to start, for the quit question and the self-update. */
  activeJobNames(): string[] {
    return [...new Set([...this.jobs.keys(), ...this.preparing])].map((id) => findApp(id)?.name ?? id)
  }

  private async fetchFile(
    ctx: JobContext,
    url: string,
    name: string,
    size: number | null,
    label: string,
    sha256: string | null = null
  ): Promise<string> {
    // Named after the app too: two apps installing at once can fetch the same file (both have a llama.cpp option),
    // and must not share one .part file.
    const file = join(this.o.downloadsDir, `${ctx.appId}-${name}`)
    ctx.files.push(file)
    ctx.log(`Downloading ${url}`)
    if (sha256) ctx.log(`Expecting SHA-256 ${sha256}`)
    ctx.set({ phase: 'downloading', label, progress: size ? 0 : null, bytes: 0, total: size ?? undefined })
    await download(url, file, {
      signal: ctx.signal,
      expectedSize: size,
      sha256,
      onProgress: (p) =>
        ctx.set({ progress: p.total ? p.bytes / p.total : null, bytes: p.bytes, total: p.total ?? undefined, speed: p.speed })
    })
    if (sha256) ctx.log('Checksum verified.')
    ctx.set({ speed: undefined })
    return file
  }

  /** The SHA-256 the release publishes for `asset` (null for releases made before SHA256SUMS was added). */
  private async releaseSha256(ctx: JobContext, release: Release, asset: Release['assets'][number]): Promise<string | null> {
    const sums = findAsset(release, SUMS_ASSET)
    const hash = await publishedSha256(sums?.url, asset.name, ctx.signal)
    if (!hash) ctx.log(sums ? `Warning: SHA256SUMS doesn't list ${asset.name}; it can't be verified.` : 'This release has no checksums to verify against.')
    return hash
  }

  private async requireRelease(app: CatalogApp, pattern: string): Promise<{ release: Release; asset: Release['assets'][number] }> {
    let entry = this.latest.get(app.id)
    if (!entry?.release) {
      entry = mergeLatest(entry, await this.fetchLatest(app, entry))
      this.latest.set(app.id, entry)
    }
    if (!entry.release) throw new Error(entry.error ?? 'No release found.')
    return this.assetOf(entry.release, pattern)
  }

  private assetOf(release: Release, pattern: string): { release: Release; asset: Release['assets'][number] } {
    const asset = findAsset(release, pattern)
    if (!asset) throw new Error(`The ${release.name} release has no Windows download.`)
    return { release, asset }
  }

  // ---------- Install / update ----------

  async install(appId: string, options: InstallOptions): Promise<void> {
    const app = this.app(appId)
    const release = this.reserve(appId)
    try {
      await this.detected
      if (this.o.store.getInstalled(appId)) throw new Error(`${app.name} is already installed.`)
      const opts: InstallOptions = { ...options, dir: await installFolder(options.dir) }
      if (this.o.store.getInstalled(appId)) throw new Error(`${app.name} is already installed.`)
      const clash = this.dirInUse(appId, opts.dir)
      if (clash) throw new Error(`Choose another folder: ${opts.dir} overlaps the folder of ${clash}.`)
      // Claimed at once, before anything else waits: another install's check may run in the meantime.
      this.installDirs.set(appId, opts.dir)
      try {
        await this.o.store.setDetectHidden(appId, false)
        // The release seen at the last check may be half an hour old, or seen before its files were uploaded.
        this.forgetRelease(appId)
        this.startJob(appId, 'install', async (ctx) => {
          try {
            await this.runInstall(ctx, app, opts, null)
          } catch (e) {
            // The folder was empty before, so anything in it now came from this attempt.
            if (!this.o.store.getInstalled(appId)) {
              await rm(opts.dir, { recursive: true, force: true }).catch(() => undefined)
              await rm(stagingDir(opts.dir), { recursive: true, force: true }).catch(() => undefined)
            }
            throw e
          } finally {
            this.installDirs.delete(appId)
          }
        })
      } catch (e) {
        this.installDirs.delete(appId)
        throw e
      }
    } finally {
      release()
    }
  }

  /**
   * The install record an action checked, if it is still the current one after the checks' waiting: an uninstall
   * or another window may have changed it meanwhile.
   */
  private unchanged(app: CatalogApp, info: InstalledInfo): void {
    if (this.o.store.getInstalled(app.id) !== info) throw new Error(`${app.name} changed meanwhile. Try again.`)
  }

  async update(appId: string): Promise<void> {
    const app = this.app(appId)
    const release = this.reserve(appId)
    try {
      const info = this.o.store.getInstalled(appId)
      if (!info?.managed) throw new Error(`${app.name} wasn't installed by the launcher, so it can't update it.`)
      // Also stops Reinstall (a release app's repair is an update) from quietly undoing a chosen older version.
      if (info.held) {
        throw new Error(`${app.name} is held at ${info.versionLabel ?? info.version ?? 'its version'}. Release the hold first to update or reinstall it.`)
      }
      await this.assertNotRunning(app, info, 'update')
      this.unchanged(app, info)
      // A portable app's update replaces the whole folder, and a setup program's update runs the old uninstaller,
      // which empties it (electron-builder's NSIS RMDir /r); git and the source archive only add to it.
      if (app.install.kind !== 'source') this.assertNothingInside(app, info.dir, 'updating it replaces that folder and')
      this.startUpdate(app, info)
    } finally {
      release()
    }
  }

  /** What an update (or an install of another version) puts back: the shortcuts and optional parts the install has. */
  private updateOptions(info: InstalledInfo): InstallOptions {
    // An install whose setup never finished still owes the shortcuts and optional parts it was started with.
    const p = info.pending
    return {
      dir: info.dir,
      desktopShortcut: p?.desktop ?? !!info.shortcuts.desktop,
      startMenuShortcut: p?.startMenu ?? !!info.shortcuts.startMenu,
      components: p?.components ?? [],
      launchAfter: false,
      installPrerequisites: true
    }
  }

  private startUpdate(app: CatalogApp, info: InstalledInfo): void {
    const appId = app.id
    const opts = this.updateOptions(info)
    this.forgetRelease(appId)
    this.startJob(appId, 'update', (ctx) => this.runInstall(ctx, app, opts, info))
  }

  // ---------- Other versions, Hold ----------

  /** The releases and source tags behind an app's "Other versions" list, kept for a few minutes. */
  private versionLists = new Map<string, { at: number; data: Promise<VersionData> }>()

  private versionData(app: CatalogApp): Promise<VersionData> {
    const hit = this.versionLists.get(app.id)
    if (hit && Date.now() - hit.at < VERSIONS_TTL_MS) return hit.data
    const data = this.fetchVersionData(app)
    this.versionLists.set(app.id, { at: Date.now(), data })
    // A failure is not kept: opening the list again asks again.
    data.catch(() => {
      if (this.versionLists.get(app.id)?.data === data) this.versionLists.delete(app.id)
    })
    return data
  }

  private async fetchVersionData(app: CatalogApp): Promise<VersionData> {
    if (!app.repo) throw new Error("This app isn't published on GitHub yet.")
    const spec = app.install
    // A release whose files are still uploading (or failed to) isn't offered, as for the latest version.
    const accept = spec.kind === 'source' ? () => true : (r: Release): boolean => !!findAsset(r, spec.asset)
    // One request for all of them: the source tags of every release of the app.
    const sourceTags = spec.kind === 'source' ? await matchingTags(app.repo, sourceTagPrefix(app.tagPrefix) ?? 'none') : null
    // A source release without a source tag can't be installed, so it doesn't count towards the ten the tag lookup is after.
    const usable = (r: Release): boolean => !sourceTags || sourceTags.has(sourceTagFor(app.tagPrefix, r.tag) ?? '')
    const { releases, truncated } = await appReleases(app.repo, app.tagPrefix, accept, 40, usable)
    return { releases, sourceTags, truncated }
  }

  private offers(app: CatalogApp, info: InstalledInfo, data: VersionData, limit?: number): VersionOffer[] {
    return chooseVersions({
      releases: data.releases.map((r) => ({ tag: r.tag, date: r.date, notes: r.notes })),
      prefix: app.tagPrefix,
      installed: installedRelease(app.install.kind === 'source', info),
      sourceTags: data.sourceTags,
      compare: compareVersions,
      line: firstNoteLine,
      limit
    })
  }

  /** The "Other versions" list: up to 10 releases, newest first, fetched when the user opens it. */
  async versions(appId: string): Promise<VersionList> {
    const app = this.app(appId)
    const info = this.o.store.getInstalled(appId)
    if (!info?.managed) throw new Error(`${app.name} wasn't installed by the launcher, so it can't change its version.`)
    try {
      const data = await this.versionData(app)
      const rows = this.offers(app, info, data)
      // Short of ten rows with older releases not looked up: say so, instead of looking complete.
      return { rows, truncated: data.truncated && rows.length < VERSIONS_LISTED }
    } catch (e) {
      throw new Error(errorText(e))
    }
  }

  /**
   * Installs one release of the app, older or newer than the installed one, through the same job as an update. Any
   * release but the newest turns Hold on, so the next check doesn't offer to undo the choice.
   */
  async installVersion(appId: string, tag: string): Promise<void> {
    const app = this.app(appId)
    const release = this.reserve(appId)
    try {
      const info = this.o.store.getInstalled(appId)
      if (!info?.managed) throw new Error(`${app.name} wasn't installed by the launcher, so it can't change its version.`)
      const data = await this.versionData(app)
      const offer = this.offers(app, info, data, Number.MAX_SAFE_INTEGER).find((o) => o.tag === tag)
      const rel = data.releases.find((r) => r.tag === tag)
      if (!offer || !rel) throw new Error('That version is not in the list any more. Open Other versions again.')
      if (offer.installed) throw new Error(`${app.name} ${offer.version} is already installed.`)
      const srcTag = sourceTagFor(app.tagPrefix, tag)
      const picked: PickedVersion = {
        release: rel,
        version: offer.version,
        srcTag: app.install.kind === 'source' ? srcTag : null,
        srcSha: srcTag ? (data.sourceTags?.get(srcTag) ?? null) : null,
        hold: heldAfterInstall(info.held, offer.newest)
      }
      if (app.install.kind === 'source' && (!picked.srcTag || !picked.srcSha)) {
        throw new Error(`${offer.version} can't be installed: it has no source tag.`)
      }
      await this.assertNotRunning(app, info, 'install another version')
      this.unchanged(app, info)
      if (app.install.kind !== 'source') this.assertNothingInside(app, info.dir, 'installing another version replaces that folder and')
      const opts = this.updateOptions(info)
      this.startJob(appId, 'install-version', (ctx) => this.runInstall(ctx, app, opts, info, picked))
    } finally {
      release()
    }
  }

  /** Holds the app at its version, or releases the hold. Not while a job runs: it would write the record back as it was. */
  async setHold(appId: string, held: boolean): Promise<void> {
    const app = this.app(appId)
    const info = this.o.store.getInstalled(appId)
    if (!info?.managed) throw new Error(`${app.name} wasn't installed by the launcher, so it can't hold it.`)
    if (this.busy(appId)) throw new Error(`Wait for ${app.name} to finish installing, updating or uninstalling.`)
    const release = this.reserve(appId)
    try {
      const now = this.o.store.getInstalled(appId)
      if (!now?.managed || (now.held === true) === held) return
      const { held: _was, ...rest } = now
      await this.o.store.setInstalled(appId, held ? { ...rest, held: true } : rest)
    } finally {
      release()
    }
    this.changed()
  }

  /** The next install or update looks up the newest release again (the version shown stays until then). */
  private forgetRelease(appId: string): void {
    const known = this.latest.get(appId)
    if (known) this.latest.set(appId, { ...known, release: null })
  }

  /** Runs the setup steps again (after a failed or cancelled setup), or reinstalls the release. */
  async repair(appId: string): Promise<void> {
    const app = this.app(appId)
    if (app.install.kind !== 'source') return this.update(appId)
    const release = this.reserve(appId)
    try {
      const info = this.o.store.getInstalled(appId)
      if (!info?.managed) throw new Error(`${app.name} wasn't installed by the launcher.`)
      await this.assertNotRunning(app, info, 'repair')
      this.unchanged(app, info)
      this.startJob(appId, 'repair', async (ctx) => {
        await this.ensurePrerequisites(ctx, app)
        await this.runSetupSteps(ctx, app, info)
        const launchPath = await this.resolveLaunch(app, info.dir)
        const p = info.pending
        if (!p) return this.o.store.setInstalled(appId, { ...info, launchPath, needsSetup: false })
        // The install whose setup this finishes was started with optional parts and shortcuts: they come now.
        const opts: InstallOptions = {
          dir: info.dir,
          desktopShortcut: p.desktop,
          startMenuShortcut: p.startMenu,
          components: p.components,
          launchAfter: false,
          installPrerequisites: false
        }
        await this.finishInstall(ctx, app, opts, info, launchPath, info.version, info.method, { versionLabel: info.versionLabel })
      })
    } finally {
      release()
    }
  }

  /**
   * Refuses to change an app's folder while a program runs from it, also one the launcher didn't start (it forgets
   * them when it closes on launch). Setup would fail half-way: `python -m venv` can't replace a running python.exe.
   */
  private async assertNotRunning(app: CatalogApp, info: InstalledInfo, then: string): Promise<void> {
    if (this.isRunning(app.id)) throw new Error(`Close ${app.name} first, then ${then}.`)
    if (!existsSync(info.dir)) return
    const programs = await programsRunningFrom(info.dir)
    if (programs.length) {
      throw new Error(`${app.name} is still running (${programs.join(', ')} from its folder). Close it first, then ${then}.`)
    }
  }

  /** Installs missing prerequisites with winget; stops the job if any are still missing. */
  private async ensurePrerequisites(ctx: JobContext, app: CatalogApp): Promise<void> {
    ctx.set({ phase: 'prerequisites', label: 'Checking prerequisites…', progress: null })
    const missing = await ensureRequirements(
      app.requirements,
      ctx.log,
      (label) => ctx.set({ label: `Installing ${label}…` }),
      ctx.signal
    )
    if (missing.length) {
      const labels = missing.map((id) => {
        const ref = app.requirements.find((r) => r.id === id)
        return ref ? requirementRefLabel(ref) : requirementLabel(id)
      })
      throw new MissingRequirementsError(missing, labels)
    }
  }

  /** `picked`: install that release (Other versions) instead of the latest one. */
  private async runInstall(
    ctx: JobContext,
    app: CatalogApp,
    opts: InstallOptions,
    prev: InstalledInfo | null,
    picked: PickedVersion | null = null
  ): Promise<void> {
    const dir = opts.dir
    if (opts.installPrerequisites) await this.ensurePrerequisites(ctx, app)
    const spec = app.install
    let version: string | null = null
    let method: InstalledInfo['method']
    let launchPath: string

    if (spec.kind === 'zip') {
      ctx.set({ phase: 'resolving', label: picked ? `Installing ${picked.version}…` : 'Finding the latest release…' })
      const { release, asset } = picked ? this.assetOf(picked.release, spec.asset) : await this.requireRelease(app, spec.asset)
      version = releaseVersion(release.tag, app.tagPrefix)
      const sha256 = await this.releaseSha256(ctx, release, asset)
      const zip = await this.fetchFile(ctx, asset.url, asset.name, asset.size, `Downloading ${version}`, sha256)
      const staged = stagingDir(dir)
      await rm(staged, { recursive: true, force: true })
      ctx.set({ phase: 'extracting', label: 'Extracting…', progress: 0 })
      await extractZip(zip, staged, (f) => ctx.set({ progress: f }))
      await flattenSingleFolder(staged)
      const rel = relative(staged, await this.resolveLaunch(app, staged))
      // Extracting can't be stopped, so a Cancel clicked meanwhile is honoured here, before the old files are replaced.
      await dropStagedIfCancelled(ctx.signal, staged)
      ctx.set({ phase: 'installing', label: 'Installing…', progress: null })
      await mkdir(dirname(dir), { recursive: true })
      await swapInto(staged, dir)
      await rm(zip, { force: true })
      launchPath = join(dir, rel)
      method = 'zip'
    } else if (spec.kind === 'installer') {
      ctx.set({ phase: 'resolving', label: picked ? `Installing ${picked.version}…` : 'Finding the latest release…' })
      const { release, asset } = picked ? this.assetOf(picked.release, spec.asset) : await this.requireRelease(app, spec.asset)
      version = releaseVersion(release.tag, app.tagPrefix)
      const sha256 = await this.releaseSha256(ctx, release, asset)
      const setup = await this.fetchFile(ctx, asset.url, asset.name, asset.size, `Downloading ${version}`, sha256)
      ctx.set({ phase: 'installing', label: 'Running the setup program…', progress: null })
      ctx.log(`> ${basename(setup)} /S /currentuser /D="${dir}"`)
      // The same setup run as for an update. Running an older release's setup over a newer install (a rollback) has not
      // been tried: electron-builder's NSIS setup may or may not accept a downgrade, and the exit code says if not.
      const code = await runSetupProgram([setup, '/S', '/currentuser', `/D="${dir}"`], ctx)
      if (code !== 0) throw new Error(`The setup program exited with code ${code}.`)
      launchPath = join(dir, app.launch.target)
      await waitUntil(() => existsSync(launchPath), 30_000, ctx.signal)
      if (!existsSync(launchPath)) throw new Error(`Setup finished, but ${launchPath} wasn't created.`)
      // The setup program makes its own shortcuts; the launcher's options decide which ones exist.
      for (const lnk of foreignShortcutPaths(spec.shortcutName)) await removeShortcut(lnk)
      await rm(setup, { force: true })
      method = 'installer'
    } else {
      const fetched = picked ? await this.fetchSourceVersion(ctx, app, dir, prev, picked) : await this.fetchSource(ctx, app, dir, prev)
      version = fetched.version
      method = fetched.method
      // Saved before setup, so a failed setup can be repaired instead of leaving an unknown folder behind.
      const partial: InstalledInfo = {
        dir,
        launchPath: join(dir, app.launch.target),
        launchArgs: app.launch.args ?? [],
        version,
        method,
        managed: true,
        installedAt: prev?.installedAt ?? new Date().toISOString(),
        shortcuts: prev?.shortcuts ?? { desktop: null, startMenu: null },
        components: prev?.components ?? [],
        needsSetup: true,
        // What the rest of this install would add, for Repair to finish if the setup stops here.
        pending: { desktop: opts.desktopShortcut, startMenu: opts.startMenuShortcut, components: opts.components },
        ...(picked ? { versionLabel: picked.version } : {}),
        ...((picked ? picked.hold : prev?.held) ? { held: true } : {})
      }
      await this.o.store.setInstalled(app.id, partial)
      await this.runSetupSteps(ctx, app, partial)
      launchPath = await this.resolveLaunch(app, dir)
    }
    await this.finishInstall(ctx, app, opts, prev, launchPath, version, method, picked ? { versionLabel: picked.version, hold: picked.hold } : undefined)
  }

  /** What follows once the files are in place: optional parts, shortcuts, the install record, then launching it. */
  private async finishInstall(
    ctx: JobContext,
    app: CatalogApp,
    opts: InstallOptions,
    prev: InstalledInfo | null,
    launchPath: string,
    version: string | null,
    method: InstalledInfo['method'],
    /** `versionLabel`: how to show a commit's version (a rollback is "v4.110.0"). `hold`: the install is held; unset keeps what `prev` had. */
    extra?: { versionLabel?: string; hold?: boolean }
  ): Promise<void> {
    const dir = opts.dir
    const components = [...(prev?.components ?? [])]
    for (const c of app.components ?? []) {
      if (!opts.components.includes(c.id)) continue
      await this.installComponent(ctx, c, dir)
      if (!components.includes(c.id)) components.push(c.id)
    }

    const info: InstalledInfo = {
      dir,
      launchPath,
      launchArgs: app.launch.args ?? [],
      version,
      method,
      managed: true,
      installedAt: prev?.installedAt ?? new Date().toISOString(),
      shortcuts: prev?.shortcuts ?? { desktop: null, startMenu: null },
      components,
      needsSetup: false,
      ...(extra?.versionLabel ? { versionLabel: extra.versionLabel } : {}),
      ...((extra?.hold ?? prev?.held) ? { held: true } : {})
    }
    ctx.set({ phase: 'shortcuts', label: 'Creating shortcuts…', progress: null })
    // A shortcut that can't be made isn't worth undoing the install for.
    info.shortcuts = await this.applyShortcuts(
      app,
      info,
      { desktop: opts.desktopShortcut, startMenu: opts.startMenuShortcut },
      (e) => ctx.log(`Warning: ${errorText(e)}`)
    )
    await this.o.store.setInstalled(app.id, info)
    ctx.log(`Installed ${app.name} ${version ?? ''} in ${dir}`)
    // A commit's label ("v1.2.0 + 3 commits") comes with the newest version's details. A release's label is its tag,
    // and the release was just looked up, so asking GitHub again would only use up requests.
    if (app.install.kind === 'source') {
      const latest = mergeLatest(this.latest.get(app.id), await this.fetchLatest(app, this.latest.get(app.id)))
      this.latest.set(app.id, latest)
      if (latest.info && latest.info.version === version && latest.info.label !== version) {
        await this.o.store.setInstalled(app.id, { ...info, versionLabel: latest.info.label })
      }
    }
    if (opts.launchAfter) await this.launch(app.id, true).catch((e) => ctx.log(`Couldn't start it: ${errorText(e)}`))
  }

  /** Gets the repository: git clone/pull when git is available, otherwise the source archive. */
  private async fetchSource(
    ctx: JobContext,
    app: CatalogApp,
    dir: string,
    prev: InstalledInfo | null
  ): Promise<{ version: string; method: 'git' | 'archive' }> {
    if (!app.repo) throw new Error("This app isn't published on GitHub yet.")
    const hasGit = !!(await capture('git', ['--version']))
    const gitDir = existsSync(join(dir, '.git'))

    if (hasGit && (prev ? gitDir : true)) {
      const url = `https://github.com/${app.repo}.git`
      if (prev) {
        ctx.set({ phase: 'downloading', label: 'Pulling the latest changes…', progress: null })
        await gitUpdate(this.gitTools(ctx, dir), dir, url, app.branch, sourceTagPrefix(app.tagPrefix) ?? `${app.id}-src-v`)
      } else {
        ctx.set({ phase: 'downloading', label: 'Cloning the repository…', progress: null })
        await mkdir(dir, { recursive: true })
        ctx.log(`> git clone --depth 1 --branch ${app.branch} ${url}`)
        const code = await runCommand(['git', 'clone', '--progress', '--depth', '1', '--branch', app.branch, url, '.'], {
          cwd: dir,
          signal: ctx.signal,
          onLine: ctx.log
        })
        if (code !== 0) throw new Error('git clone failed. See the log for details.')
      }
      const sha = await capture('git', ['-C', dir, 'rev-parse', 'HEAD'])
      return { version: sha ?? 'unknown', method: 'git' }
    }

    ctx.set({ phase: 'resolving', label: 'Finding the latest version…' })
    const commit = await headCommit(app.repo, app.branch)
    const zip = await this.fetchFile(
      ctx,
      sourceArchiveUrl(app.repo, commit.sha),
      `${app.id}-${commit.sha.slice(0, 7)}.zip`,
      null,
      `Downloading ${app.branch} @ ${commit.sha.slice(0, 7)}`
    )
    await this.unpackSource(ctx, dir, zip, prev)
    return { version: commit.sha, method: 'archive' }
  }

  /** Puts a downloaded source archive in the install folder: over the old files for an update, as the folder for a new install. */
  private async unpackSource(ctx: JobContext, dir: string, zip: string, prev: InstalledInfo | null, installedZip?: string): Promise<void> {
    const staged = stagingDir(dir)
    await rm(staged, { recursive: true, force: true })
    ctx.set({ phase: 'extracting', label: 'Extracting…', progress: 0 })
    await extractZip(zip, staged, (f) => ctx.set({ progress: f }))
    await flattenSingleFolder(staged)
    // As for a zip: a Cancel during extraction stops before the installed files are touched.
    await dropStagedIfCancelled(ctx.signal, staged)
    // A rollback: the files the installed version has and the chosen one lacks (added since) are found before anything is
    // changed. The installed archive stays unpacked until they are removed: a file is deleted only if it still equals its copy there.
    const old = `${staged}-installed`
    let stale: string[] = []
    try {
      if (installedZip) {
        await rm(old, { recursive: true, force: true })
        try {
          await extractZip(installedZip, old)
          await flattenSingleFolder(old)
          stale = filesOnlyInInstalled(await listFiles(old), await listFiles(staged))
        } catch (e) {
          await rm(staged, { recursive: true, force: true }).catch(() => undefined)
          throw e
        }
        await dropStagedIfCancelled(ctx.signal, staged)
      }
      ctx.set({ phase: 'installing', label: 'Copying files…', progress: null })
      if (prev) {
        // Keep what the app made in its folder (venv, models, outputs); replace the source files. Local edits to the app's
        // own files are overwritten, as in any update.
        await overlay(staged, dir)
        await rm(staged, { recursive: true, force: true })
        if (stale.length) {
          ctx.log(`Removing the files that the installed version added (${stale.length} listed); any that changed since or sit behind a link are kept.`)
          await removeListedFiles(dir, stale, { reference: old, log: ctx.log })
        }
      } else {
        await mkdir(dirname(dir), { recursive: true })
        await rm(dir, { recursive: true, force: true }) // empty (checked before the install started)
        await renameRetrying(staged, dir)
      }
    } finally {
      await rm(old, { recursive: true, force: true }).catch(() => undefined)
    }
    await rm(zip, { force: true })
  }

  /** The commands of a git install, run in its folder with their output in the job's log. */
  private gitTools(ctx: JobContext, dir: string): GitTools {
    return {
      run: (step) => {
        ctx.log(`> ${step.join(' ')}`)
        return runCommand(step, { cwd: dir, signal: ctx.signal, onLine: ctx.log })
      },
      capture: (args) => capture('git', ['-C', dir, ...args], 30_000),
      log: ctx.log
    }
  }

  /**
   * Puts an installed source app at one release (Other versions). That release's files are on the app's branch under its
   * source tag (sourceTagFor), not under the release tag: with git the folder moves to the tag, without it the tag's
   * archive goes over the files as an update's does. Setup runs again afterwards (runInstall), so the venv follows.
   */
  private async fetchSourceVersion(
    ctx: JobContext,
    app: CatalogApp,
    dir: string,
    prev: InstalledInfo | null,
    picked: PickedVersion
  ): Promise<{ version: string; method: 'git' | 'archive' }> {
    if (!app.repo || !picked.srcTag || !picked.srcSha || !prev) throw new Error(`${picked.version} can't be installed: it has no source tag.`)
    if ((await capture('git', ['--version'])) && existsSync(join(dir, '.git'))) {
      ctx.set({ phase: 'downloading', label: `Installing ${picked.version}…`, progress: null })
      await gitRollback(this.gitTools(ctx, dir), dir, `https://github.com/${app.repo}.git`, picked.srcTag, app.branch)
      const sha = await capture('git', ['-C', dir, 'rev-parse', 'HEAD'])
      return { version: sha ?? picked.srcSha, method: 'git' }
    }
    // Without git the folder holds the installed commit's files. Files added after the chosen release would stay behind,
    // so the installed commit's archive is fetched too, to know which files to remove. Both are downloaded before
    // anything is changed; without the installed commit the job stops here.
    const installedSha = /^[0-9a-f]{40}$/i.test(prev.version ?? '') ? prev.version! : null
    if (!installedSha) {
      throw new Error(`The installed ${app.name} has no commit recorded, so the launcher can't tell which files to remove. Install git, or use Repair or Update first.`)
    }
    let installedZip: string
    try {
      installedZip = await this.fetchFile(ctx, sourceArchiveUrl(app.repo, installedSha), `${app.id}-${installedSha.slice(0, 7)}.zip`, null, 'Downloading the installed version')
    } catch (e) {
      if (ctx.signal.aborted) throw e
      throw new Error(`Couldn't download the installed version (${errorText(e)}), so nothing was changed.`)
    }
    const zip = await this.fetchFile(ctx, sourceArchiveUrl(app.repo, picked.srcTag), `${app.id}-${picked.srcTag}.zip`, null, `Downloading ${picked.version}`)
    await this.unpackSource(ctx, dir, zip, prev, installedZip)
    await rm(installedZip, { force: true })
    return { version: picked.srcSha, method: 'archive' }
  }

  private async runSetupSteps(ctx: JobContext, app: CatalogApp, info: InstalledInfo): Promise<void> {
    if (app.install.kind !== 'source') return
    for (const step of app.install.setup) {
      ctx.set({ phase: 'setup', label: `${step.label}…`, progress: null })
      ctx.log(`> ${step.run.join(' ')}`)
      const code = await runCommand(step.run, { cwd: info.dir, signal: ctx.signal, onLine: ctx.log })
      if (code !== 0) throw new Error(`${step.label} failed (exit code ${code}). See the log for details.`)
    }
  }

  private async installComponent(ctx: JobContext, c: ExtraComponent, dir: string): Promise<void> {
    ctx.set({ phase: 'resolving', label: `Finding ${c.label}…`, progress: null })
    const releases = await recentReleases(c.repo, 15)
    const release = releases.find((r) => c.assets.every((p) => findAsset(r, p)))
    if (!release) throw new Error(`No recent ${c.repo} release has the ${c.label} downloads.`)
    for (const pattern of c.assets) {
      const asset = findAsset(release, pattern)!
      const zip = await this.fetchFile(ctx, asset.url, asset.name, asset.size, `Downloading ${c.label} ${release.tag}`)
      ctx.set({ phase: 'extracting', label: `Extracting ${asset.name}…`, progress: 0 })
      // Extracting goes straight into the app's folder, so a Cancel that came before it must stop it from starting.
      throwIfCancelled(ctx.signal)
      await extractZip(zip, join(dir, c.dest), (f) => ctx.set({ progress: f }))
      await rm(zip, { force: true })
    }
  }

  /** The program to launch: the catalog path, or the same file name found in a subfolder. */
  private async resolveLaunch(app: CatalogApp, dir: string): Promise<string> {
    const direct = join(dir, app.launch.target)
    if (await exists(direct)) return direct
    const found = await findFile(dir, basename(app.launch.target))
    if (found) return found
    throw new Error(`${app.launch.target} wasn't found in ${dir}.`)
  }

  // ---------- Shortcuts ----------

  private async shortcutIcon(app: CatalogApp, info: InstalledInfo): Promise<string | undefined> {
    if (app.launch.icon && existsSync(join(info.dir, app.launch.icon))) return join(info.dir, app.launch.icon)
    if (/\.exe$/i.test(info.launchPath) && !/pythonw?\.exe$/i.test(info.launchPath)) return info.launchPath
    // Batch files and scripts have no icon of their own; use a copy of the catalog icon.
    const src = join(this.o.catalogDir, app.id, 'icon.ico')
    if (!existsSync(src)) return undefined
    const dest = join(this.o.iconsDir, `${app.id}.ico`)
    try {
      await mkdir(this.o.iconsDir, { recursive: true })
      await copyFile(src, dest)
      return dest
    } catch {
      // A shortcut without its icon still works; failing here would fail an install whose files are already in place.
      return existsSync(dest) ? dest : undefined
    }
  }

  private async applyShortcuts(
    app: CatalogApp,
    info: InstalledInfo,
    opts: ShortcutOptions,
    onError?: (e: unknown) => void
  ): Promise<InstalledInfo['shortcuts']> {
    const paths = shortcutPaths(app.name)
    const target = {
      target: info.launchPath,
      args: info.launchArgs,
      cwd: info.dir,
      icon: await this.shortcutIcon(app, info),
      description: app.tagline
    }
    const result: InstalledInfo['shortcuts'] = { desktop: null, startMenu: null }
    for (const where of ['desktop', 'startMenu'] as const) {
      if (opts[where]) {
        try {
          await createShortcut(paths[where], target)
          result[where] = paths[where]
          // An app that was renamed in the catalog leaves its old shortcut under the old name.
          const old = info.shortcuts[where]
          // Best effort: a leftover that can't be removed must not lose track of the new shortcut.
          if (old && old.toLowerCase() !== paths[where].toLowerCase()) await removeShortcut(old).catch(() => undefined)
        } catch (e) {
          if (!onError) throw e
          onError(e)
        }
      } else {
        await removeShortcut(info.shortcuts[where])
      }
    }
    return result
  }

  async setShortcuts(appId: string, opts: ShortcutOptions): Promise<void> {
    const app = this.app(appId)
    const info = this.o.store.getInstalled(appId)
    if (!info) throw new Error(`${app.name} isn't installed.`)
    // A running job writes the shortcuts it started with when it ends, which would undo this change.
    if (this.busy(appId)) throw new Error(`Wait for ${app.name} to finish installing, updating or uninstalling.`)
    // Held while the shortcuts are made, so an uninstall can't start and then have its record written back.
    const release = this.reserve(appId)
    try {
      const shortcuts = await this.applyShortcuts(app, info, opts)
      await this.o.store.setInstalled(appId, { ...info, shortcuts })
    } finally {
      release()
    }
    this.changed()
  }

  // ---------- Launch / remove ----------

  /**
   * Starts the app. `fromJob` is an install starting the app it has just finished. A start within LAUNCH_REPEAT_MS
   * of the app's last one does nothing (and reports no error): it is a second Enter or a double-click.
   */
  async launch(appId: string, fromJob = false): Promise<void> {
    const app = this.app(appId)
    const info = this.o.store.getInstalled(appId)
    if (!info) throw new Error(`${app.name} isn't installed.`)
    // Its files may be half replaced or on their way to the Recycle Bin, and a running copy would stop the job.
    if (!fromJob && this.busy(appId)) throw new Error(`Wait for ${app.name} to finish installing, updating or uninstalling.`)
    if (info.needsSetup) throw new Error(`${app.name}'s setup didn't finish. Use Repair to run it again.`)
    if (!existsSync(info.launchPath)) throw new Error(`${info.launchPath} is missing. Reinstall ${app.name}.`)
    // A clock that never goes back: a corrected system time must not hold an app back.
    const now = performance.now()
    const last = this.startedAt.get(appId)
    if (last !== undefined && now - last < LAUNCH_REPEAT_MS) return
    const child = launchDetached(
      info.launchPath,
      info.launchArgs,
      info.dir,
      launchEnv(app, this.o.store.getSettings().launchOptions?.[appId])
    )
    // From the check above to here nothing waits, so two starts sent together can't both get through.
    this.startedAt.set(appId, now)
    // Counted as running at once: an update checking in the moment before Windows reports the start must see it.
    this.running.set(appId, child)
    const forget = (): void => {
      if (this.running.get(appId) === child) this.running.delete(appId)
    }
    child.once('exit', (code) => {
      // A starter that hands the app over (a tray program) ends with 0 within moments: the app counts as running
      // until nothing runs from its folder. Marked before the old entry goes, so the badge doesn't flicker.
      const handedOver = code === 0 && performance.now() - now < HANDOFF_WITHIN_MS && !this.closing
      if (handedOver) this.follow(appId, info.dir)
      forget()
      this.changed()
    })
    try {
      await new Promise<void>((resolve, reject) => {
        child.once('spawn', resolve)
        child.once('error', (e) => reject(new Error(`Couldn't start ${app.name}: ${e.message}`)))
      })
    } catch (e) {
      forget()
      // A start that failed doesn't count: trying again at once must work, and show the error again. (An app that
      // started and then closed still counts: a starter that hands over and exits is the usual case.)
      if (this.startedAt.get(appId) === now) this.startedAt.delete(appId)
      throw e
    }
    // Before the views go out, so they already carry the new time. The write is not waited for: a start never fails on it.
    const written = this.o.usage?.record(appId)
    this.changed()
    // A record that could not be read when the launcher started may be readable by now: the write then brings the
    // older starts back, and the views go out once more so that they carry those times too.
    void written?.then(
      (recovered) => {
        if (recovered === true) this.changed()
      },
      () => undefined
    )
  }

  /** Forgets when each app was last started and sends the views again, also when the file could not be written. */
  async clearUsage(): Promise<void> {
    try {
      await this.o.usage?.clear()
    } finally {
      // Memory is empty by now whatever happened to the file.
      this.changed()
    }
  }

  /** True while any app is being installed, updated or removed, or about to be. */
  hasActiveJobs(): boolean {
    return this.jobs.size > 0 || this.preparing.size > 0
  }

  async uninstall(appId: string): Promise<void> {
    const app = this.app(appId)
    const release = this.reserve(appId)
    try {
      const info = this.o.store.getInstalled(appId)
      if (!info) throw new Error(`${app.name} isn't installed.`)
      if (info.managed) await this.assertNotRunning(app, info, 'uninstall it')
      this.unchanged(app, info)
      // Checked last, after the waiting: an app may have been located inside the folder meanwhile.
      if (info.managed) this.assertNothingInside(app, info.dir, 'uninstalling it recycles that folder and')
      this.startUninstall(app, info)
    } finally {
      release()
    }
  }

  private startUninstall(app: CatalogApp, info: InstalledInfo): void {
    const appId = app.id
    this.startJob(appId, 'uninstall', async (ctx) => {
      ctx.set({ phase: 'removing', label: 'Removing…' })
      if (info.managed) {
        if (app.install.kind === 'installer') {
          const uninstaller = join(info.dir, `Uninstall ${app.install.uninstallName}.exe`)
          if (existsSync(uninstaller)) {
            ctx.set({ label: 'Running the uninstaller…' })
            ctx.log(`> ${basename(uninstaller)} /S /currentuser`)
            const code = await runSetupProgram([uninstaller, '/S', '/currentuser'], ctx)
            // Its leftovers are recycled below either way; the code says why Windows may still list the app.
            if (code !== 0) ctx.log(`Warning: the uninstaller exited with code ${code}.`)
            // NSIS uninstallers copy themselves to %TEMP% and return at once; wait for the files to go.
            await waitUntil(() => !existsSync(info.launchPath), 60_000, ctx.signal)
          }
        }
        if (existsSync(info.dir)) {
          if (ctx.signal.aborted) throw new Error('Cancelled')
          ctx.set({ label: 'Moving the files to the Recycle Bin…' })
          ctx.log(`Recycling ${info.dir}`)
          try {
            await shell.trashItem(info.dir)
          } catch (e) {
            // A folder on a network drive (or one Windows won't recycle) never goes; deleting it by hand is the way
            // out, and Uninstall then only removes the shortcuts and the record.
            throw new Error(
              `Couldn't move ${info.dir} to the Recycle Bin: ${errorText(e)}. Close the app and try again, or delete ` +
                'the folder yourself and click Uninstall again.'
            )
          }
        }
      }
      // Only once the files are gone: when they can't be removed, the app stays as it was, shortcuts included.
      ctx.set({ label: 'Removing shortcuts…' })
      await removeShortcut(info.shortcuts.desktop)
      await removeShortcut(info.shortcuts.startMenu)
      await this.o.store.setInstalled(appId, null)
      this.stopFollowing(appId)
      // Removing a found install only forgets it; don't find it again on the next refresh.
      if (!info.managed) await this.o.store.setDetectHidden(appId, true)
    })
  }

  /** Registers a program the user picked as this app's install. */
  async locate(appId: string, file: string): Promise<void> {
    const app = this.app(appId)
    if (!existsSync(file)) throw new Error(`${file} doesn't exist.`)
    if (!/\.(exe|bat|cmd)$/i.test(file)) throw new Error('Pick the program file (.exe or .bat).')
    // An install that is running would replace this record when it ends.
    if (this.busy(appId)) throw new Error(`Wait for ${app.name} to finish installing.`)
    const release = this.reserve(appId)
    try {
      await this.o.store.setDetectHidden(appId, false)
      await this.o.store.setInstalled(appId, this.externalInfo(app, file, null))
    } finally {
      release()
    }
    this.changed()
  }

  // ---------- Running apps, Open in browser and Stop ----------

  /**
   * Every installed app's folder, in every spelling (as recorded, and its real path behind a link or junction), whether
   * or not the app can be recognised by its programs: what runs under a folder nested inside another app's belongs to
   * the nested one, and two apps in one folder cannot be told apart.
   */
  private installs(): Install[] {
    const list: Install[] = []
    for (const app of CATALOG) {
      const dir = this.o.store.getInstalled(app.id)?.dir
      if (!dir) continue
      const real = this.tools.realpath(dir)
      list.push({ id: app.id, dirs: real && real.toLowerCase() !== dir.toLowerCase() ? [dir, real] : [dir] })
    }
    return list
  }

  /**
   * The installed apps that can be looked for among the running programs. A launcher-installed app is found by its
   * folder, which must lie at least two levels below a drive; an install made outside the launcher only by its own
   * program file (an .exe) and what that started inside its folder.
   */
  private runTargets(): RunTarget[] {
    const list: RunTarget[] = []
    for (const app of CATALOG) {
      const t = this.targetOf(app.id)
      if (t && targetUsable(t)) list.push(t)
    }
    return list
  }

  private targetOf(id: string): RunTarget | null {
    const info = this.o.store.getInstalled(id)
    if (!info?.dir) return null
    const exe = /\.exe$/i.test(info.launchPath) ? info.launchPath : null
    const real = this.tools.realpath(info.dir)
    const realExe = exe ? this.tools.realpath(exe) : null
    return {
      id,
      dir: info.dir,
      managed: info.managed,
      exe,
      aliases: real && real.toLowerCase() !== info.dir.toLowerCase() ? [real] : [],
      exeAliases: exe && realExe && realExe.toLowerCase() !== exe.toLowerCase() ? [realExe] : [],
      canonical: real
    }
  }

  /** The launcher's window is showing (true) or hidden, minimized or closed (false): the looks run only while it shows. */
  setWatching(on: boolean): void {
    this.watchSet = true
    const changed = on !== this.watching
    this.watching = on
    if (!on) {
      if (this.pollTimer) clearTimeout(this.pollTimer)
      this.pollTimer = null
      // The look-ups of apps that were handed over wait too, until the window shows again.
      for (const [id, timer] of this.followLoops) {
        if (!timer) continue
        clearTimeout(timer)
        this.followLoops.set(id, null)
        this.followPaused.add(id)
      }
      return
    }
    if (!changed || this.closing) return
    void this.watchTick()
    for (const id of [...this.followPaused]) {
      this.followPaused.delete(id)
      if (!this.followBusy.has(id)) this.followLooks.get(id)?.()
    }
  }

  /** The window is hidden: no timer of the launcher looks at the PC. (Before the window has said anything, nothing is held back.) */
  private suspended(): boolean {
    return this.watchSet && !this.watching
  }

  private async watchTick(): Promise<void> {
    if (this.pollTimer) clearTimeout(this.pollTimer)
    this.pollTimer = null
    await this.pollRunning().catch(() => undefined)
    // The window may have been hidden and shown again during the look: one timer at most.
    if (this.watching && !this.closing && !this.pollTimer) {
      this.pollTimer = setTimeout(() => void this.watchTick(), RUNNING_EVERY_MS)
      this.pollTimer.unref?.()
    }
  }

  /**
   * Looks at what runs from the apps' folders now, once for all apps. Calls made during a look share it. A look that a
   * Stop overtook (the stop of an app ended while it ran) is made once more in the same turn.
   */
  pollRunning(): Promise<void> {
    if (this.pollRun) return this.pollRun
    const run: Promise<void> = (async () => {
      if (await this.lookForRunning()) await this.lookForRunning()
    })().finally(() => {
      if (this.pollRun === run) this.pollRun = null
    })
    this.pollRun = run
    return run
  }

  /** A look that begins after this call: the one in progress (which may predate what the caller knows) is waited for first. */
  private async pollFresh(): Promise<void> {
    if (this.pollRun) await this.pollRun.catch(() => undefined)
    await this.pollRunning()
  }

  /** A listing without the launcher's own programs (itself and what it started, except the apps it launched on purpose). */
  private withoutSelf(procs: ProcInfo[]): ProcInfo[] {
    const keep = [...this.running.values()].map((c) => c.pid).filter((pid): pid is number => typeof pid === 'number')
    return excludeSelf(procs, { pid: process.pid, exe: process.execPath, keep })
  }

  /** The apps' own programs from a listing (see assignProcesses). */
  private ownPrograms(procs: ProcInfo[], targets: RunTarget[]): Map<string, ProcInfo[]> {
    return assignProcesses(
      this.withoutSelf(procs).filter((p) => !p.outside),
      targets,
      this.installs()
    )
  }

  /**
   * The port a running browser app listens on: from the command line of its tray program (or its recognised server),
   * else its saved setting, else the default. Only the first is certain, and only when it is unambiguous.
   */
  private async browserPort(app: CatalogApp, procs: ProcInfo[]): Promise<BrowserPort> {
    const web = app.webui!
    const fromCommandLine = portFromProcesses(procs, web.entry, this.rootsFor(app.id))
    if (fromCommandLine) return { port: fromCommandLine, fromCommandLine: true }
    const saved = web.settingsDir ? portFromSettings(await this.tools.readSettings(web.settingsDir)) : null
    return { port: chooseBrowserPort(null, saved, web.port), fromCommandLine: false }
  }

  /** Does the page answer, as proof of the app's own: a port from a command line only has to accept a connection. */
  private async pageUp(port: number, fromCommandLine: boolean): Promise<boolean> {
    return fromCommandLine ? await this.tools.connects(port) : statusPageAnswers(await this.tools.status(port))
  }

  /** What the last look found of an app, as long as it is for the install that is there now. */
  private foundNow(id: string): FoundApp | null {
    const f = this.found.get(id)
    return f && f.dir === this.o.store.getInstalled(id)?.dir ? f : null
  }

  /**
   * One look at what runs from the apps' folders. Resolves true when a Stop ended meanwhile: what the look saw of that
   * app is dropped, and the caller looks again.
   */
  private async lookForRunning(): Promise<boolean> {
    const startedAt = performance.now()
    const gens = new Map(this.stopGen)
    const targets = this.runTargets()
    const next = new Map<string, FoundApp>()
    if (targets.length) {
      const procs = await this.tools.list(targets.flatMap(targetDirs))
      if (!procs) {
        // A list that can't be read says nothing about what runs (what was known stays), but its page addresses are
        // not to be trusted any more.
        let cleared = false
        for (const [id, f] of this.found) {
          if (!f.browserUrl) continue
          this.found.set(id, { ...f, browserUrl: null })
          cleared = true
        }
        if (cleared) this.changed()
        return false
      }
      await Promise.all(
        [...this.ownPrograms(procs, targets)].map(async ([id, list]) => {
          const app = findApp(id)
          const dir = this.o.store.getInstalled(id)?.dir ?? ''
          const found: FoundApp = { browserUrl: null, port: null, fromCommandLine: false, dir }
          if (app?.webui) {
            const { port, fromCommandLine } = await this.browserPort(app, list)
            // A port named on the app's command line is its own: a connection is enough. A saved, default or ambiguous
            // one may be another program's: only the app's status page proves it is the app.
            found.port = port
            found.fromCommandLine = fromCommandLine
            if (await this.pageUp(port, fromCommandLine)) found.browserUrl = browserUrl(port)
          }
          next.set(id, found)
        })
      )
    }
    this.pollStartedAt = startedAt
    // An app stopped since this look began: the look saw it as it was.
    let overtaken = false
    for (const [id, gen] of this.stopGen) {
      if (gen === (gens.get(id) ?? 0)) continue
      overtaken = true
      next.delete(id)
    }
    const same =
      next.size === this.found.size &&
      [...next].every(([id, f]) => this.found.get(id)?.browserUrl === f.browserUrl && this.found.get(id)?.dir === f.dir)
    this.found = next
    if (!same) this.changed()
    return overtaken
  }

  /**
   * The page of a running browser app, in the user's browser. Only this PC's address is ever opened, and only after the
   * app is seen running (by a listing no older than 10 seconds) and its page is checked again just now.
   */
  async openInBrowser(appId: string): Promise<void> {
    const app = this.app(appId)
    if (!this.foundNow(appId)?.browserUrl) throw new Error(`${app.name}'s page isn't answering.`)
    if (this.pollStartedAt < 0 || performance.now() - this.pollStartedAt > OPEN_LISTING_MAX_AGE_MS) await this.pollFresh()
    const f = this.foundNow(appId)
    if (!f?.browserUrl || f.port === null || !(await this.pageUp(f.port, f.fromCommandLine))) {
      throw new Error(`${app.name}'s page isn't answering any more.`)
    }
    if (!/^http:\/\/127\.0\.0\.1:\d+\/$/.test(f.browserUrl)) throw new Error(`${app.name}'s page isn't answering.`)
    // Whatever answers must be the app's own program: the one that listens on the port is one of its recognised programs
    // (an id from the listener table, an identity from the same listing).
    if (!(await this.ownsListener(app, f.port))) throw new Error(`${app.name}'s page isn't answering any more.`)
    await shell.openExternal(f.browserUrl)
  }

  /** Every spelling of an install's folder (as recorded, its aliases and its real path). */
  private rootsOf(t: RunTarget): string[] {
    return [...new Set([...targetDirs(t), ...(t.canonical ? [t.canonical] : [])])]
  }

  private rootsFor(id: string): string[] {
    const t = this.targetOf(id)
    return t ? this.rootsOf(t) : []
  }

  /** Does one of the app's own programs (found by a listing made now) listen on the port? Only asked on a click. */
  private async ownsListener(app: CatalogApp, port: number): Promise<boolean> {
    try {
      const owners = await this.tools.listeners(port)
      if (!owners?.length) return false
      const target = this.stopTarget(app)
      const l = await this.programsOf(app, target, true)
      const mine = [...l.own, ...descendantsOf(l.own, l.outside)]
      return owners.some((pid) => mine.some((p) => p.pid === pid && !!p.created))
    } catch {
      return false
    }
  }

  /** The installed app as a Stop sees it, or the plain reason it can't be stopped from here. */
  private stopTarget(app: CatalogApp): RunTarget {
    const t = this.targetOf(app.id)
    if (!t) throw new Error(`${app.name} isn't installed.`)
    if (!targetUsable(t)) {
      throw new Error(`${app.name}'s folder is a whole drive or sits directly on one, so its programs can't be told from the rest. Close it yourself.`)
    }
    if (!t.managed && !t.exe) {
      throw new Error(`${app.name} was added by hand and starts from a batch file, so its programs can't be told from the rest. Close it yourself.`)
    }
    if (!t.canonical) throw new Error(`Can't tell where ${app.name}'s folder really is, so its programs can't be told from the rest. Close it yourself.`)
    if (foldersAround(t, this.installs()).shared) {
      throw new Error(`${app.name} shares its folder with another app (shared folder), so their programs can't be told apart. Close it yourself.`)
    }
    return t
  }

  /**
   * The programs of the app, looked at now (with `detail`: their windows, and what they started outside the folder,
   * which is never stopped). `raw` is everything the listing found in the apps' folders: a program is "still running"
   * when its exact identity is in it, whoever it belongs to now. Throws when the programs can't be listed.
   */
  private async programsOf(
    app: CatalogApp,
    target: RunTarget,
    detail = true
  ): Promise<{ own: ProcInfo[]; outside: ProcInfo[]; raw: ProcInfo[] }> {
    const targets = this.runTargets()
    if (!targets.some((t) => t.id === app.id)) targets.push(target)
    const procs = await this.tools.list(targets.flatMap(targetDirs), detail)
    if (!procs) throw new Error("Couldn't read which programs are running. Try again in a moment.")
    const mine = this.withoutSelf(procs)
    const own = assignProcesses(
      mine.filter((p) => !p.outside),
      targets,
      this.installs()
    ).get(app.id) ?? []
    return { own, outside: descendantsOf(own, mine.filter((p) => p.outside)), raw: procs.filter((p) => !p.outside) }
  }

  /** What the Stop question says about the app's programs, with the record of what was shown (kept for stop()). */
  private async describe(app: CatalogApp, own: ProcInfo[]): Promise<{ info: StopInfo; scope: ProcInfo[]; others: ProcInfo[]; record: ConfirmRecord }> {
    const kind = stopKind(app)
    const plan = stopTargets(kind, own, false, app.webui?.entry, this.rootsFor(app.id))
    let busy: string | null = null
    let statusUnknown = false
    if (kind === 'browser' && plan.scope.length) {
      const { port } = await this.browserPort(app, own)
      const said = busyFromStatus(await this.tools.status(port))
      busy = said.busy
      statusUnknown = said.unknown
    }
    const info: StopInfo = {
      kind,
      programs: programNames(plan.scope),
      others: programNames(plan.others),
      busy,
      statusUnknown,
      canClose: plan.canClose
    }
    return { info, scope: plan.scope, others: plan.others, record: { at: performance.now(), ids: plan.scope, busy, closeTried: false } }
  }

  /** What the Stop question needs: what runs, and for a browser app whether it is busy with something. */
  async stopInfo(appId: string): Promise<StopInfo> {
    const app = this.app(appId)
    const target = this.stopTarget(app)
    const { own } = await this.programsOf(app, target)
    const d = await this.describe(app, own)
    // A Stop goes ahead only on the strength of this question, as it was answered.
    this.confirms.set(appId, d.record)
    return d.info
  }

  /**
   * Stops the app. A browser app has the programs of its stop (its tray and what that started in the folder, or its
   * recognised server and what that started; other programs of the folder are left alone) ended one by one. A window
   * app is asked to close, as its close button does, through the programs that own a window, and waited for up to
   * CLOSE_WAIT_MS in all; `force` then ends what is left. Every program is acted on by identity (id, program file and
   * start time, checked on the process itself): never taskkill /T, never a program that is not the one found, and
   * nothing that resolves outside the app's folder. What the app started outside its folder is left running and named.
   * It goes ahead only on the strength of a Stop question answered in the last two minutes (see checkConfirm);
   * otherwise the result carries `needsConfirm` with the facts to ask again. One stop of an app at a time.
   */
  async stop(appId: string, force = false): Promise<StopResult> {
    const app = this.app(appId)
    this.stopTarget(app)
    const earlier = this.stopRuns.get(appId)
    const run = (earlier ? earlier.catch(() => undefined) : Promise.resolve()).then(() => this.stopNow(app, force))
    const tail = run.catch(() => undefined).finally(() => {
      if (this.stopRuns.get(appId) === tail) this.stopRuns.delete(appId)
    })
    this.stopRuns.set(appId, tail)
    return run
  }

  private async stopNow(app: CatalogApp, force: boolean): Promise<StopResult> {
    const target = this.stopTarget(app)
    const kind = stopKind(app)
    const first = await this.programsOf(app, target)
    const d = await this.describe(app, first.own)
    const none: StopResult = { stopped: true, remaining: [], canForce: false, leftRunning: [] }
    if (!d.scope.length && !d.others.length) {
      this.confirms.delete(app.id)
      this.afterStop(app.id, 0)
      return none
    }
    // A browser app whose server cannot be recognised: nothing is ended on a guess.
    if (!d.scope.length) {
      return { ...none, stopped: false, remaining: programNames(d.others) }
    }
    const verdict = checkConfirm(this.confirms.get(app.id), performance.now(), {
      scope: d.scope,
      busy: d.info.busy,
      force,
      kind,
      canClose: d.info.canClose
    })
    if (verdict !== 'ok') {
      this.confirms.set(app.id, d.record)
      return { ...none, stopped: false, needsConfirm: d.info }
    }
    const record = this.confirms.get(app.id)!
    // No window to ask: there is no clean close; Force stop is the way, and the dialog asks for it.
    if (kind === 'window' && !force && !d.info.canClose) {
      return { ...none, stopped: false, remaining: programNames(d.scope), canForce: true }
    }

    const dirs = this.rootsOf(target)
    const plan = stopTargets(kind, first.own, force, app.webui?.entry, dirs)
    // Only programs whose real file lies inside the app's real folder are acted on; the others are left alone and named.
    const real = target.canonical!
    const inRoot = (p: ProcInfo): boolean => {
      const rp = this.tools.realpath(p.path)
      return !!rp && insideDir(rp, real)
    }
    const refused = plan.scope.filter((p) => !inRoot(p))
    // What is verified afterwards is everything the stop is about, the refused programs too: while one runs, it is not stopped.
    const scope = plan.scope
    const items = (list: ProcInfo[], mode: ActMode): ActItem[] =>
      list.filter(inRoot).map((p) => ({ pid: p.pid, path: p.path, created: p.created, mode }))

    // The programs of the stop that a listing made after acting still shows, by exact identity (not by ownership now),
    // and the recognised programs of the app in it that the plan did not hold (it started again).
    const look = async (): Promise<Look | null> => {
      try {
        const l = await this.programsOf(app, target, false)
        const now = stopTargets(kind, l.own, false, app.webui?.entry, dirs).scope
        return { left: remainingOf(scope, l.raw), own: l.own, raw: l.raw, fresh: newcomers(now, scope) }
      } catch {
        return null
      }
    }
    const actable = (l: Look): ProcInfo[] => l.left.filter(inRoot)
    const skipped = new Set<string>()
    const acted = async (list: ProcInfo[], mode: ActMode): Promise<void> => {
      const outcomes = (await this.tools.act(items(list, mode))) ?? list.map((p) => ({ pid: p.pid, status: 'error' as const }))
      for (const o of outcomes) {
        const p = list.find((x) => x.pid === o.pid)
        if (p && leftAlone(o.status) && !(mode === 'close' && o.status === 'nowindow')) skipped.add(programNames([p])[0])
      }
    }

    let last: Look | null = null
    let tried = false
    // Nothing to ask (every window owner resolves outside the folder): only Force stop can end it.
    if (!force && kind === 'window' && !items(plan.close, 'close').length) {
      return { ...none, stopped: false, remaining: programNames(scope), canForce: true, ...(refused.length ? { skipped: programNames(refused) } : {}) }
    }
    if (plan.close.length) {
      // One deadline for the whole clean close: the request, the waiting and the listings.
      const deadline = performance.now() + CLOSE_WAIT_MS
      record.closeTried = true
      await acted(plan.close, 'close')
      tried = true
      for (;;) {
        const wait = Math.min(1000, deadline - performance.now())
        if (wait > 0) await this.tools.sleep(wait)
        last = await look()
        if (!last || !actable(last).length || performance.now() >= deadline) break
      }
    } else {
      await acted(plan.kill, 'kill')
      // Programs take a moment to go: looked at up to three times.
      for (let n = 0; n < 3; n++) {
        await this.tools.sleep(n === 0 ? 300 : 1000)
        last = await look()
        if (!last || !actable(last).length) break
      }
    }
    for (const p of refused) skipped.add(programNames([p])[0])
    return this.finish(app, record, d.info, { scope, others: d.others, refused, outside: first.outside, skipped: [...skipped], tried }, last)
  }

  /** Makes the result of a stop from the listing made after it (null: it could not be made, so the outcome is not known). */
  private finish(
    app: CatalogApp,
    record: ConfirmRecord,
    info: StopInfo,
    ctx: { scope: ProcInfo[]; others: ProcInfo[]; refused: ProcInfo[]; outside: ProcInfo[]; skipped: string[]; tried: boolean },
    last: Look | null
  ): StopResult {
    const skipped = ctx.skipped
    if (!last) {
      // Not known whether they closed: the app stays shown as running, and the planned programs are kept to check again.
      this.pending.set(app.id, { scope: ctx.scope, others: ctx.others.concat(ctx.refused), outside: ctx.outside })
      this.afterStop(app.id, null)
      return { stopped: false, remaining: [], canForce: false, leftRunning: [], unknown: true, ...(skipped.length ? { skipped } : {}) }
    }
    this.pending.delete(app.id)
    this.afterStop(app.id, last.own.length)
    const still = remainingOf(ctx.others, last.raw)
    const leftRunning = programNames([...still, ...ctx.outside.filter((p) => this.tools.alive(p.pid))])
    // The app started again meanwhile (something recognised that the plan did not hold): it runs, and acting on the new
    // programs needs a fresh question.
    if (last.fresh.length) {
      this.confirms.delete(app.id)
      return { stopped: false, remaining: programNames(last.fresh), canForce: false, leftRunning, restarted: true, ...(skipped.length ? { skipped } : {}) }
    }
    const stopped = last.left.length === 0
    if (stopped) this.confirms.delete(app.id)
    else {
      // The question stays good for the programs that are left, and a Force stop may now follow a clean close.
      this.confirms.set(app.id, { at: performance.now(), ids: last.left, busy: record.busy, closeTried: record.closeTried })
    }
    return {
      stopped,
      remaining: programNames(last.left),
      // A Force stop is of use only when a program is left that may be acted on.
      canForce: info.kind === 'window' && ctx.tried && !stopped && info.canClose && last.left.some((p) => !ctx.refused.some((r) => sameProcess(r, p))),
      leftRunning,
      ...(skipped.length ? { skipped } : {})
    }
  }

  /**
   * Looks again after a stop whose outcome was not known: are the programs it was about still running? Without a stop to
   * check it reports what runs from the app's folder.
   */
  async stopCheck(appId: string): Promise<StopResult> {
    const app = this.app(appId)
    const target = this.stopTarget(app)
    let l: Awaited<ReturnType<AppManager['programsOf']>>
    try {
      l = await this.programsOf(app, target, false)
    } catch {
      // Still not possible to look: still not known.
      return { stopped: false, remaining: [], canForce: false, leftRunning: [], unknown: true }
    }
    const pending = this.pending.get(appId)
    const planned = pending?.scope ?? l.own
    const left = remainingOf(planned, l.raw)
    this.pending.delete(appId)
    this.afterStop(appId, l.own.length)
    if (!left.length) this.confirms.delete(appId)
    const still = pending ? remainingOf(pending.others, l.raw) : []
    return {
      stopped: left.length === 0,
      remaining: programNames(left),
      canForce: false,
      leftRunning: programNames([...still, ...(pending?.outside ?? []).filter((p) => this.tools.alive(p.pid))])
    }
  }

  /** Forgets that the app runs when nothing of it is left (`left` null: not known), and tells the window. */
  private afterStop(appId: string, left: number | null): void {
    // A look that began before this point saw the app as it was: it is discarded and made again.
    this.stopGen.set(appId, (this.stopGen.get(appId) ?? 0) + 1)
    if (left === 0) {
      this.found.delete(appId)
      this.stopFollowing(appId)
    }
    this.changed()
  }

  async openFolder(appId: string): Promise<void> {
    const info = this.o.store.getInstalled(appId)
    if (!info) throw new Error("It isn't installed.")
    const err = await shell.openPath(info.dir)
    if (err) throw new Error(err)
  }
}
