import type { ChildProcess } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import { existsSync, readdirSync } from 'node:fs'
import { copyFile, mkdir, readdir, readFile, rm, stat } from 'node:fs/promises'
import { basename, dirname, join, relative, resolve, sep } from 'node:path'
import { shell } from 'electron'
import { CATALOG, findApp, launchEnv, SUITE_REPO } from '@shared/catalog'
import { refsForInstalled, requirementRefLabel } from '@shared/requirements'
import { isNewApp } from '@shared/seen'
import { receivesKind } from '@shared/sendTo'
import { cleanMore, cleanNotes, cleanNotesFor, firstNoteLine, moreFromTags, notesForInstalled, pickReleaseNotes } from '@shared/releaseNotes'
import { driveOf } from '@shared/maintenance'
import { spaceWarnings, type SpaceNeed, type SpaceWarning } from '@shared/space'
import { leftClosed, undecided, type GrantFacts, type UpdateAllState, type UpdateAllSummary } from '@shared/updateAll'
import {
  askAgainText,
  byHand,
  fleetWarning,
  countRoots,
  FREE_WAIT_MS,
  isSetupCommand,
  missedOutcome,
  needsTick,
  notClosedText,
  OPEN_WAIT_MS,
  outsideTray,
  REOPEN_POLL_MS,
  reopenOutcome,
  TICK_FIRST,
  trayPortOf,
  whyNotClose,
  type CloseFacts,
  type FilesState,
  type ReopenEnd,
  type ReopenInfo,
  type ReopenOutcome
} from '@shared/updateReopen'
import { chooseVersions, filesOnlyInInstalled, findHeld, heldAfterInstall, heldTag, installedRelease, listedTag, sourceTagFor, sourceTagPrefix, updatable, VERSIONS_LISTED, type HeldAsk, type HeldVersion } from '@shared/versions'
import type { LogLine } from '@shared/ipc'
import type {
  AppWork,
  AppView,
  CatalogApp,
  ClosedEarly,
  ExtraComponent,
  InstalledInfo,
  InstallOptions,
  InstallSpec,
  JobState,
  LatestInfo,
  ReadmeDoc,
  RequirementId,
  SendKind,
  ShortcutOptions,
  StopInfo,
  StopResult,
  VersionList,
  VersionOffer
} from '@shared/types'
import type { BusyTarget, WorkAnswer } from './busyWatch'
import {
  backupDir,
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
import { isFresh } from './fresh'
import { gitApply, gitPrepare, gitRollback, gitUntouched, gitUpdate, refuseDetachedHead, refuseLocalChanges, type GitPlan, type GitTools } from './gitVersions'
import {
  appReleases,
  releaseByTag,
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
  CLOSE_WAIT_MS,
  CONFIRM_TTL_MS,
  excludeSelf,
  foldersAround,
  insideDir,
  isEarlyFailure,
  leftAlone,
  newcomers,
  portFromSettings,
  programNames,
  remainingOf,
  RUNNING_EVERY_MS,
  sameFile,
  sameProcess,
  statusPageAnswers,
  stopKind,
  targetDirs,
  targetUsable,
  TRAY_POLL_MS,
  TRAY_WAIT_MS,
  trayNames,
  trayPortCandidates,
  trayPresent,
  windowPlan,
  windowStopClass,
  type ActItem,
  type ActMode,
  type ActOutcome,
  type ConfirmRecord,
  type Install,
  type ProcInfo,
  type RunTarget,
  type StatusAnswer,
  type TrayNames,
  type TraySignal,
  type TrayState,
  type WindowPlan
} from '@shared/running'
import {
  actOnProcesses,
  capture,
  keepListing,
  launchDetached,
  listEveryProcess,
  listProcessesIn,
  pidAlive,
  powershell,
  probeTrays,
  programsRunningFrom,
  psString,
  runCommand,
  signalTray,
  statusPage,
  workPage,
  type NamedProc
} from './process'
import { Reach, type Look } from './reach'
import { ensureRequirements, missingRequirements, requirementLabel, venvVersion } from './requirements'
import { createShortcut, foreignShortcutPaths, removeShortcut, shortcutPaths } from './shortcuts'
import type { Store } from './store'
import { UpdateAll, type BatchJob, type TakeGrant, type UpdateAllDeps } from './updateAll'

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
/** How often leftover downloads are looked for while the launcher runs (it may stay in the tray for weeks). */
const CLEAN_DOWNLOADS_EVERY_MS = 6 * 3600_000
/** How long the start of the launcher waits for the first look at the installed apps' files. */
export const FIRST_LOOK_MS = 100
/** How often a clean Stop asks whether the app's programs are gone, before the listing that decides (a PowerShell run). */
const CLOSE_POLL_MS = 100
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

/** An app that ended with an error is looked for this much later, in case it left another program of its own running. */
export const EARLY_CHECK_AFTER_MS = 3000

/** How long the releases behind "Other versions" are kept; opening the list again within this shows the same rows. */
const VERSIONS_TTL_MS = 5 * 60_000

/** What "Other versions" needs from GitHub for one app. */
interface VersionData {
  /** The tags were only looked at up to a budget: older releases may exist that are not in `releases`. */
  truncated: boolean
  /** Every release of the app is in `releases`. */
  complete: boolean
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
  /** LATEST_FORMAT of the launcher that saved it; an older one saved entries without release notes (up to 2: without those of source apps). */
  v?: number
  entries: Record<string, LatestInfo | { info: LatestInfo; at: number }>
}

/**
 * Saved answers of other formats are shown as they are but count as old (at 0), so the first check asks GitHub again and
 * the release notes come with it.
 */
const LATEST_FORMAT = 3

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
  /** True once the job is over: what answers late says nothing any more. */
  ended: boolean
  /** The files are all in place, or the job has failed: a Cancel changes nothing any more. */
  final?: boolean
}

/** What an update that opens the app again looked up while the app was still open, and uses once it is closed. */
type ReopenPlan =
  | { kind: 'release'; release: Release; asset: Release['assets'][number]; sha256: string | null }
  | { kind: 'git'; git: GitPlan }
  | { kind: 'archive'; commit: string }

/** One "Update it and open it again" job. */
interface ReopenRun {
  /** The question it runs on. Null in Update all until right before the close. */
  confirmId: string | null
  /** Part of Update all: uses up the owner's answer for this app (see UpdateAll). Null for a job of its own. */
  take: TakeGrant | null
  plan: ReopenPlan | null
  /** How it stands, and in the end how it ended. */
  end: ReopenEnd
  /** The launcher's start of the app after the update. */
  start: OwnStart | null
}

/** What the owner's answer in Update all is about, from a look at the open app. */
function grantFacts(info: InstalledInfo, look: { now: { port: number | null }; portChange: ReopenInfo['port']; tray: ProcInfo[] }): GrantFacts {
  const { dir, launchPath, version } = info
  return { dir, launchPath, version, port: look.now.port, portChange: look.portChange, tray: look.tray }
}

/** A job that was just started. Its last state can be read here also when it is over and gone. */
interface StartedJob {
  done: Promise<void>
  state: () => JobState
}

/** What became of one start of an app (see AppManager.startApp). */
interface OwnStart {
  /** False: nothing was started, the app's last start was only moments ago. */
  started: boolean
  /** How the started program ended; null while it runs. */
  exit: { code: number | null } | null
  /** For a start by a reopen job: it ended early with an error while the job was still looking, and this tells it. */
  early: (() => void) | null
  /** The job is over: an early end from now on is told at once. */
  over: boolean
}

/** What is kept on disk while an app is closed for its update: how far its files were, by app. */
type ReopenMarks = Record<string, FilesState>
const MARKS_FILE = 'reopen.json'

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

/**
 * The notes of the releases after `from` up to `release`, from the answers already read (nothing more is asked of
 * GitHub), as the fields of LatestInfo; none when no release has a line. `installed` is the installed version they are
 * kept for: the same as `from` for release apps, the commit for source installs.
 */
function updateNotes(
  release: Release,
  prefix: string,
  from: string | null,
  installed: string | null
): Pick<LatestInfo, 'notes' | 'notesFor' | 'moreNotes'> {
  const { notes, more } = pickReleaseNotes(release.found ?? [{ tag: release.tag, notes: release.notes }], prefix, from, release.tag, compareVersions)
  if (!notes.length) return {}
  // Found by tag: no list was read, so only the newest has notes, and the other tags are counted for "and N more".
  const moreNotes = release.found ? more : moreFromTags(release.tags ?? [], prefix, from, release.tag, compareVersions)
  return { notes, notesFor: installed ?? '', ...(moreNotes ? { moreNotes } : {}) }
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
 * What the running-apps feature needs from the PC (looking at programs, closing them, asking a tray and a port). Tests
 * give it fakes; the launcher uses the real ones from process.ts.
 */
export interface ProcessTools {
  /** The programs running from inside any of the folders; null when they can't be listed. With `detail` also which of them show a window. */
  list(dirs: string[], detail?: boolean): Promise<ProcInfo[] | null>
  /**
   * Ends programs or asks them to close, one round: each only if the process with that id still has the program file
   * and start time it was listed with, and on that same process object (never a bare taskkill by id). Null when the
   * round could not be made at all.
   */
  act(items: ActItem[]): Promise<ActOutcome[] | null>
  /**
   * The real path of a file or folder (links followed); null when it can't be resolved, or the drive did not answer in
   * time. (The launcher's own asks the disk through Reach, so a network share that is off cannot hold it up.)
   */
  realpath(path: string): string | null | Promise<string | null>
  /** Looks for trays by their named mutex and quit event, in one run; null when it could not be told. */
  trays(names: TrayNames[]): Promise<TrayState[] | null>
  /** Sets one quit event of a tray whose mutex opens. */
  signal(mutex: string, event: string): Promise<TraySignal>
  /** What GET /_rulz/status answers on this PC's port; null when nothing answers. */
  status(port: number): Promise<StatusAnswer | null>
  /** The same asked about running work (busyWatch.ts), telling a refused connection from no answer. Left out: no answer. */
  work?(port: number): Promise<WorkAnswer>
  /** The text of settings.json in a folder under %APPDATA% (null when it isn't there). */
  readSettings(dirName: string): Promise<string | null>
  sleep(ms: number): Promise<void>
  /**
   * Whether any process has this id, asked without starting a program. Only a hint for when to look (ids are used again).
   * Left out, a clean Stop waits its full second before it looks.
   */
  alive?(pid: number): boolean
  /**
   * Every process of the PC with its file name; null when they can't be listed. Left out, nothing is known of them, and an
   * update that would have to know refuses to close the app.
   */
  all?(): Promise<NamedProc[] | null>
  /** Whether listings will come often (the window can be seen): the tools may keep a program open for them. */
  keep?(on: boolean): void
}

/** The real tools, but for the real path, which depends on the manager's Reach. */
const realTools: Omit<ProcessTools, 'realpath'> = {
  list: listProcessesIn,
  act: actOnProcesses,
  trays: probeTrays,
  signal: signalTray,
  status: statusPage,
  work: workPage,
  readSettings: async (dirName) => {
    const base = process.env.APPDATA
    if (!base || /[\\/]/.test(dirName)) return null
    return readFile(join(base, dirName, 'settings.json'), 'utf8').catch(() => null)
  },
  sleep: (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
  alive: pidAlive,
  all: listEveryProcess,
  keep: keepListing
}

/** What the last look at the PC found of one app. */
interface FoundApp {
  /** The page of a browser app whose tray's mutex opened and whose status page answered (always 127.0.0.1); null otherwise. */
  browserUrl: string | null
  /** The port its tray was found on (browser apps). */
  port: number | null
  /** The install folder it was found for: an app installed anew somewhere else is another install. */
  dir: string
}

/** How long a found tray is believed without probing for it again. */
const TRAY_MEMO_MS = 60_000

/** What a real probe found for a browser app, and what it was found for: when any of it changes, the app is probed again. */
interface TrayMemo {
  /** Its own programs by pid and start time (see programsKey). */
  programs: string
  dir: string
  /** The candidate ports it was asked on, in order. */
  ports: number[]
  /** The port whose mutex opened. */
  port: number
  /** performance.now() of the probe. */
  at: number
}

/** The programs as a set by pid and start time; null when one has no start time (a pid alone can be a later program). */
function programsKey(list: ProcInfo[]): string | null {
  if (list.some((p) => !p.created)) return null
  return list.map((p) => `${p.pid}@${p.created}`).sort().join('|')
}

function sameList(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i])
}

/** A window app's stop whose outcome is still to be told: what it worked on, so Check again can look for exactly that. */
interface WindowPending {
  kind: 'window'
  targets: ProcInfo[]
  /** Targets whose real file lies outside the app's real folder: never acted on. */
  refused: ProcInfo[]
  /** A clean close was tried (a Force stop may follow). */
  tried: boolean
  skipped: string[]
  /** The Stop question it went ahead on (kept up to date for a Force stop that follows); null for a Check again without one. */
  confirmId: string | null
}

/** A stop whose outcome was not known: a browser app's tray (by its port), or a window app's programs. */
type PendingStop = { kind: 'browser'; port: number } | WindowPending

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
  /** A drive is short of space for an update that has just started. */
  emitSpace?: (warnings: SpaceWarning[]) => void
  /** The record of when each app was last started (usage.ts). Left out, nothing is recorded and no app has a time. */
  usage?: { lastUsed(id: string): number | null; record(id: string): Promise<boolean | void>; clear(): Promise<void> }
  /** Why a running workflow keeps this app from being changed, or null (flow.ts). Left out, nothing does. */
  workflowBlocks?: (appId: string) => Promise<string | null>
  /** An app closed right after starting and nothing of it runs. `background`: the start was a coding agent's Send to. */
  onClosedEarly?: (appId: string, info: ClosedEarly, background: boolean) => void
  /** How an update that opens the app again ended: one message, after the job. */
  emitReopened?: (outcome: ReopenOutcome) => void
  /** An Update all of the main process began or ended (then with its summary: one message for all of its apps). */
  emitUpdateAll?: (state: UpdateAllState, news: UpdateAllSummary | null) => void
  /** How programs are looked at, closed and asked (tests only). */
  procs?: ProcessTools
  /** Told each status answer the look at the running apps reads from a tray's port. */
  onStatus?: (id: string, port: number, answer: StatusAnswer | null) => void
  /** How the disk is asked about an installed app's files (tests give one with fake file calls). */
  reach?: Reach
}

/** The real path of a path that was asked for (see AppManager.realPaths); null for any other, so what was not resolved is never trusted. */
type RealOf = (path: string) => string | null

/** Nothing resolved: for the parts of a decision that do not depend on a real path. */
const NO_REAL: RealOf = () => null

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
async function waitUntil(done: () => boolean | Promise<boolean>, ms: number, signal: AbortSignal): Promise<void> {
  for (let waited = 0; waited < ms && !(await done()); waited += 500) {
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

/**
 * An update that failed: removes the unpacked copy, which would keep a full drive full for the next app of Update all.
 * Not when the old version could not be put back in its folder either (swapInto): then this is the only whole new one.
 */
async function dropStagedOfFailure(staged: string, dir: string): Promise<void> {
  if (!(await exists(dir)) && (await exists(backupDir(dir)))) return
  // (on Windows a file that was just written may still be held for a moment)
  await rm(staged, { recursive: true, force: true, maxRetries: 3 }).catch(() => undefined)
}

/**
 * Deletes a download that was used. An antivirus scan may hold it for a moment: that must not fail an install whose files
 * are in place (a failed first install is deleted). What stays is deleted when the job ends, or by cleanDownloads.
 */
async function dropFile(file: string): Promise<void> {
  await rm(file, { force: true }).catch(() => undefined)
}

/** Runs an NSIS setup or uninstaller silently, retrying the occasional startup crash. `before` runs before each try and may refuse it. */
async function runSetupProgram(run: string[], ctx: JobContext, before?: () => Promise<void>): Promise<number> {
  let code = 0
  for (let attempt = 1; attempt <= 3; attempt++) {
    if (before) await before()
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
export function parseUninstallEntries(
  out: string | null,
  /** Display names in order of preference: an entry under an earlier name wins. Without it, the first usable entry does. */
  names?: string[]
): { location: string; version: string | null } | null {
  const found: { name: string; location: string; version: string | null }[] = []
  for (const line of out?.split(/\r?\n/) ?? []) {
    let e: { n?: unknown; l?: unknown; u?: unknown; v?: unknown }
    try {
      e = JSON.parse(line) as typeof e
    } catch {
      continue
    }
    const text = (v: unknown): string => (typeof v === 'string' ? v.trim() : '')
    // electron-builder leaves InstallLocation empty here; the uninstaller sits in the install folder.
    const uninstaller = /^"?([^"]+\.exe)/i.exec(text(e.u))?.[1]
    const location = text(e.l) || (uninstaller ? dirname(uninstaller) : null)
    if (!location) continue
    if (!names) return { location, version: text(e.v) || null }
    found.push({ name: text(e.n).toLowerCase(), location, version: text(e.v) || null })
  }
  for (const name of names ?? []) {
    const hit = found.find((f) => f.name === name.toLowerCase())
    if (hit) return { location: hit.location, version: hit.version }
  }
  return null
}

/** The names an installer app can be listed under in Windows' installed apps: the current one first, then the former ones. */
export function uninstallListNames(spec: Extract<InstallSpec, { kind: 'installer' }>): string[] {
  return [spec.uninstallName, ...(spec.formerNames ?? [])]
}

/** The names the app's setup makes shortcuts under: the current one, and the former ones an older setup uses. */
export function setupShortcutNames(spec: Extract<InstallSpec, { kind: 'installer' }>): string[] {
  return [spec.shortcutName, ...(spec.formerNames ?? [])]
}

/**
 * The file name of the app's uninstaller. electron-builder names it after the program file, which is the catalog's
 * uninstallName for every app except one that was renamed (formerNames): there the program file kept its old name.
 */
export function uninstallerFileName(app: CatalogApp): string {
  const spec = app.install
  if (spec.kind !== 'installer') throw new Error(`${app.id} isn't installed by a setup program.`)
  const program = spec.formerNames?.length ? basename(app.launch.target.replace(/\\/g, '/'), '.exe') : spec.uninstallName
  return `Uninstall ${program}.exe`
}

/**
 * Searches the Windows "Installed apps" list for entries under any of these display names (those of several apps at
 * once: one PowerShell run, not one per app). Its output is read by parseUninstallEntries, once per app.
 */
async function findUninstallEntries(displayNames: string[]): Promise<string | null> {
  // One PowerShell call reads both lists, the per-user one first (it wins when both have the app). Its output is
  // UTF-8: reg.exe's would garble an install path under C:\Users\José.
  return powershell(
    "Get-ItemProperty 'HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\*', " +
      "'HKLM:\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\*' -ErrorAction SilentlyContinue | " +
      `Where-Object { @(${displayNames.map(psString).join(', ')}) -contains $_.DisplayName } | ` +
      'ForEach-Object { ConvertTo-Json -Compress @{ n = [string]$_.DisplayName; l = [string]$_.InstallLocation; u = [string]$_.UninstallString; v = [string]$_.DisplayVersion } }'
  )
}

/** Installs, updates, launches and removes the apps in the catalog. */
const LOCKED_MESSAGES = {
  cleanup: 'The launcher is moving leftover folders to the Recycle Bin: try again in a moment.',
  settings: 'The launcher is restoring settings: try again in a moment.'
}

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
  /** What each browser app last said it is working on (busyWatch.ts). */
  private work = new Map<string, AppWork>()
  /**
   * What the last real tray probe found for a browser app, so a look where nothing changed does not start a second
   * PowerShell for it (see lookForRunning). Only a probe that found the tray is kept.
   */
  private trayMemo = new Map<string, TrayMemo>()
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
  /**
   * What each Stop question showed (the programs or the tray's port, when), per app and by the question's id: a Stop goes
   * ahead only on the recent record of its own question.
   */
  private confirms = new Map<string, Map<string, ConfirmRecord>>()
  /** Stops whose outcome was not known: the programs they were about, to check again. */
  private pending = new Map<string, PendingStop>()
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
  /** Apps that closed right after starting, with when that was told (`performance.now()`). */
  private closedEarly = new Map<string, ClosedEarly & { at: number }>()
  /** Counts what makes a notice (or a check for one still waiting) out of date: a new start, a job, a Stop, a dismissal. */
  private closedGen = new Map<string, number>()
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
  /** Aborted at the same moment, for what waits. */
  private readonly quit = new AbortController()
  /** Apps closed (or asked to close) for an update that has not started them again yet. */
  private reopening = new Set<string>()
  /** The same on disk, for a launcher that ends meanwhile; `missed` are the ones the last run left (see missedReopens). */
  private marks: ReopenMarks = {}
  private missed: ReopenMarks = {}
  private marksWrite: Promise<void> = Promise.resolve()
  /** Apps between the first check of an action and its job's start (the checks wait for PowerShell, say). */
  private preparing = new Set<string>()
  /** The folders that running installs fill, by app. */
  private installDirs = new Map<string, string>()

  /** Every question about an installed app's files goes through this (a drive or share that is off must not hold the launcher up). */
  private readonly reach: Reach
  /** What the last look found at each installed app's program file, by its path. A path not looked at yet counts as there. */
  private seen = new Map<string, Look>()
  /** The look at the installs in progress, and whether another was asked for while it ran. */
  private lookRun: Promise<void> | null = null
  private lookDirty = false
  /** Update all while an app with an update is open. */
  readonly updateAll: UpdateAll

  constructor(private readonly o: AppManagerOptions) {
    this.reach = o.reach ?? new Reach()
    this.tools = o.procs ?? { ...realTools, realpath: (p) => this.reach.real(p) }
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
    this.updateAll = new UpdateAll(this.updateAllDeps())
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
    const missed = await this.o.store.loadCache<ReopenMarks | null>(MARKS_FILE, null)
    this.missed = missed && typeof missed === 'object' && !Array.isArray(missed) ? missed : {}
    void this.cleanDownloads()
    this.cleanTimer ??= setInterval(() => void this.cleanDownloads(), CLEAN_DOWNLOADS_EVERY_MS)
    this.cleanTimer.unref?.()
    // The first window shows "Files missing" from this look. The window waits for it, so it gets only a moment (a drive
    // that answers takes a few ms): what a slow or dead drive says later comes with the views lookOnce sends.
    let timer: ReturnType<typeof setTimeout> | undefined
    await Promise.race([
      this.lookAtInstalls().catch(() => undefined),
      new Promise<void>((resolve) => {
        timer = setTimeout(resolve, FIRST_LOOK_MS)
        timer.unref?.()
      })
    ])
    clearTimeout(timer)
  }

  /**
   * Looks at the program file of every installed app (each drive or share answers within a limit, see reach.ts) and keeps
   * what it found for the views' `missing`: a path that is gone or does not answer shows "Files missing", and comes back
   * when the drive does. Looks asked for while one runs share it, and one asked for after a change gets another look.
   * Sends the views again when a card's `missing` changed. Never throws.
   */
  lookAtInstalls(): Promise<void> {
    if (this.lookRun) {
      this.lookDirty = true
      return this.lookRun
    }
    const run: Promise<void> = (async () => {
      do {
        this.lookDirty = false
        await this.lookOnce().catch(() => undefined)
      } while (this.lookDirty && !this.closing)
    })().finally(() => {
      if (this.lookRun === run) this.lookRun = null
    })
    this.lookRun = run
    return run
  }

  private async lookOnce(): Promise<void> {
    if (this.closing) return
    const missingOf = (): Map<string, boolean> => new Map(CATALOG.map((a) => [a.id, this.isMissing(this.o.store.getInstalled(a.id))]))
    const before = missingOf()
    const paths = new Set<string>()
    for (const app of CATALOG) {
      const info = this.o.store.getInstalled(app.id)
      if (info && !info.needsSetup) paths.add(info.launchPath)
    }
    const found = new Map<string, Look>()
    await Promise.all([...paths].map(async (p) => found.set(p, await this.reach.look(p))))
    // Only what is installed now is kept: a path of an app that was removed meanwhile is forgotten.
    const now = new Set<string>()
    for (const app of CATALOG) {
      const info = this.o.store.getInstalled(app.id)
      if (info) now.add(info.launchPath)
    }
    this.seen = new Map([...found].filter(([p]) => now.has(p)))
    const after = missingOf()
    if ([...after].some(([id, m]) => m !== before.get(id))) this.o.emitApps(this.views())
  }

  /** The last look found the program file gone or not answering. Not looked at yet: not missing. */
  private isMissing(installed: InstalledInfo | null): boolean {
    if (!installed || installed.needsSetup) return false
    const look = this.seen.get(installed.launchPath)
    return look === 'gone' || look === 'silent'
  }

  /** Looks for installs made outside the launcher; the window shows them when found. */
  detectInstalls(): Promise<void> {
    this.detected = this.reconcileInstalls(true)
      .catch(() => undefined)
      .then(() => this.changed())
    return this.detected
  }

  private cleanTimer: ReturnType<typeof setInterval> | null = null

  /** Deletes old leftovers of downloads. Never while an app is being installed or updated: the job may use such a file. */
  private async cleanDownloads(): Promise<void> {
    const dir = this.o.downloadsDir
    for (const name of await readdir(dir).catch(() => [] as string[])) {
      const file = join(dir, name)
      const s = await stat(file).catch(() => null)
      if (!s?.isFile()) continue
      const maxAge = /\.part(\.json)?$/.test(name) ? PART_MAX_AGE_MS : LEFTOVER_MAX_AGE_MS
      // (asked for each file: a job may have started meanwhile)
      if (this.closing || this.hasActiveJobs()) return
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
    const running = this.isRunning(app.id) || this.foundNow(app.id) !== null
    return {
      app,
      icon: this.iconUrl(app.id),
      screenshots: this.screenshotUrls(app.id),
      installed,
      // Kept rather than forgotten: a drive that isn't connected, or a folder moved for a moment, comes back.
      // (From the last look at the disk, which is never waited for here: see lookAtInstalls.)
      missing: this.isMissing(installed),
      // Notes picked for another installed version (it changed since the last check) are left out until the next check.
      latest: latest?.info ? notesForInstalled(latest.info, installed?.version ?? null) : null,
      latestError: latest?.error ?? null,
      updateAvailable: newer && !held,
      held,
      newerAvailable: newer,
      running,
      work: running ? (this.work.get(app.id) ?? null) : null,
      browserUrl: this.foundNow(app.id)?.browserUrl ?? null,
      job: this.jobs.get(app.id)?.state ?? null,
      isNew: isNewApp(!!installed, app.id, this.o.store.getSettings().seenApps),
      lastUsed: this.o.usage?.lastUsed(app.id) ?? null,
      closedEarly: this.closedEarlyOf(app.id)
    }
  }

  /**
   * The ports to ask about running work: every installed browser app's found port, saved port and default. Confirmed is
   * the port its tray was found on, or, with none found, any of them while the launcher counts the app as running. One
   * entry per port; no programs are listed for this.
   */
  async workTargets(): Promise<BusyTarget[]> {
    const byPort = new Map<number, BusyTarget>()
    for (const app of CATALOG) {
      if (!app.webui) continue
      const installed = this.o.store.getInstalled(app.id)
      if (!installed || this.isMissing(installed)) continue
      const found = this.foundNow(app.id)?.port ?? null
      for (const port of await this.trayPorts(app, [], found === null ? [] : [found])) {
        const confirmed = found === null ? this.isRunning(app.id) : port === found
        const prior = byPort.get(port)
        if (!prior || (confirmed && !prior.confirmed)) byPort.set(port, { id: app.id, port, confirmed })
      }
    }
    return [...byPort.values()]
  }

  askWork(port: number): Promise<WorkAnswer> {
    return this.tools.work?.(port) ?? Promise.resolve('silent')
  }

  setWork(id: string, work: AppWork | null): void {
    const before = this.work.get(id) ?? null
    if (before?.state === work?.state && (before?.state !== 'busy' || work?.state !== 'busy' || before.what === work.what)) return
    if (work) this.work.set(id, work)
    else this.work.delete(id)
    this.changed()
  }

  /** The notice for an app's card and page: none while the app counts as running or is not installed. */
  private closedEarlyOf(id: string): ClosedEarly | null {
    const notice = this.closedEarly.get(id)
    if (!notice || !this.o.store.getInstalled(id) || this.isRunning(id) || this.foundNow(id)) return null
    return { code: notice.code, seconds: notice.seconds }
  }

  /** Drops the notice and any check still waiting for one. Nothing is sent. True when there was a notice. */
  private clearClosedEarly(appId: string): boolean {
    this.closedGen.set(appId, (this.closedGen.get(appId) ?? 0) + 1)
    return this.closedEarly.delete(appId)
  }

  dismissClosedEarly(appId: string): void {
    if (this.clearClosedEarly(appId)) this.changed()
  }

  /**
   * After a start that ended with an error: tells it, unless anything since makes it beside the point (a newer start, a
   * job, a Stop, quitting) or the app turns out to run. `gen` and `stops` are the counts as they were at the start.
   */
  private async noteClosedEarly(appId: string, info: ClosedEarly, gen: number, stops: number, background: boolean): Promise<void> {
    const stands = (): boolean =>
      this.closedGen.get(appId) === gen &&
      !this.closing &&
      !this.stopRuns.has(appId) &&
      (this.stopGen.get(appId) ?? 0) === stops &&
      !this.busy(appId)
    if (!stands()) return
    await this.tools.sleep(EARLY_CHECK_AFTER_MS)
    if (!stands()) return
    // Only a definite "no" counts: a program that can't be looked for may well be the app, still running.
    const runs = await this.runsNow(appId)
    if (runs !== false || !stands()) return
    // This look is newer than the last one for all apps, which may have seen the program before it ended.
    this.found.delete(appId)
    this.closedEarly.set(appId, { ...info, at: performance.now() })
    this.changed()
    this.o.onClosedEarly?.(appId, info, background)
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

  /** Sends the views at once, then looks at the disk: the views go out again only if a card's `missing` changed. */
  private changed(): void {
    this.o.emitApps(this.views())
    void this.lookAtInstalls()
  }

  /** The sentence for an app whose drive or network share did not answer. */
  private silentText(app: CatalogApp, path: string): string {
    return `The drive or network share with ${app.name} doesn't answer (${path}). Connect it, then try again.`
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
    if (!cache || (!force && isFresh(cache.checkedAt(), ttl))) return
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
    const checked = await Promise.all(
      CATALOG.map(async (app) => {
        // A found install whose files are gone may have moved: look for it again. One whose drive does not answer has
        // not moved (a server that is off must not make the launcher forget where the app is).
        const known = this.o.store.getInstalled(app.id)
        const lost = !!known && !known.managed && (await this.reach.look(known.launchPath)) === 'gone'
        if ((known && !lost) || this.o.store.isDetectHidden(app.id)) return null
        let launchPath: string | null = null
        for (const p of app.detect ?? []) {
          if ((await this.reach.look(expandEnv(p))) === 'there') {
            launchPath = expandEnv(p)
            break
          }
        }
        return { app, known, launchPath }
      })
    )
    const todo: { app: CatalogApp; known: InstalledInfo | null; launchPath: string | null }[] = checked.filter((t) => t !== null)
    // The apps that need the registry get one search for all of them (none when no app needs it).
    const names = todo.flatMap((t) => (!t.launchPath && registry && t.app.install.kind === 'installer' ? uninstallListNames(t.app.install) : []))
    const found = names.length ? await findUninstallEntries([...new Set(names)]) : null
    await Promise.all(
      todo.map(async ({ app, known, launchPath: detected }) => {
        let launchPath = detected
        let version: string | null = null
        if (!launchPath && registry && app.install.kind === 'installer') {
          const entry = parseUninstallEntries(found, uninstallListNames(app.install))
          const exe = entry && join(entry.location, app.launch.target)
          if (exe && (await this.reach.look(exe)) === 'there') {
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
    const force = asked && !isFresh(this.lastForcedAt, FORCED_CHECK_GAP_MS)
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
      return force || !e?.info || !e.at || !isFresh(e.at, LATEST_TTL_MS, now)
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
        // Picked from the release the installed commit was built from, but kept for that commit. When that release isn't
        // known there are no notes: the newest release may already be in the copy.
        const installed = this.o.store.getInstalled(app.id)
        const base = installedRelease(true, installed).base
        return {
          info: {
            version: c.sha,
            label,
            date: c.date,
            downloadSize: null,
            url: `https://github.com/${app.repo}/commits/${app.branch}`,
            ...(release && base ? updateNotes(release, app.tagPrefix, base, installed?.version ?? null) : {})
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
      const installedVersion = this.o.store.getInstalled(app.id)?.version ?? null
      return {
        info: {
          version,
          label: version,
          date: release.date,
          downloadSize: findAsset(release, pattern)?.size ?? null,
          url: release.htmlUrl,
          ...updateNotes(release, app.tagPrefix, installedVersion, installedVersion)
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

  private startJob(appId: string, action: JobState['action'], work: (ctx: JobContext) => Promise<void>, extra: Pick<JobState, 'reopen' | 'batch'> = {}): StartedJob {
    if (this.closing) throw new Error('The launcher is closing.')
    if (this.locked) throw new Error(LOCKED_MESSAGES[this.locked])
    if (this.jobs.has(appId)) throw new Error('This app is already being installed or updated.')
    const abort = new AbortController()
    let finished!: () => void
    const done = new Promise<void>((resolve) => (finished = resolve))
    const job = { state: { appId, action, phase: 'resolving', label: 'Starting…', progress: null, ...extra } as JobState, abort, done }
    const log: string[] = []
    this.jobs.set(appId, job)
    this.logs.set(appId, log)
    this.clearClosedEarly(appId)

    const ctx: JobContext = {
      appId,
      files: [],
      ended: false,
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
        () => {
          ctx.ended = true
          ctx.set({ phase: 'done', label: 'Done', progress: 1 })
        },
        (e) => {
          ctx.ended = true
          const cancelled = abort.signal.aborted && !ctx.final
          ctx.log(cancelled ? 'Cancelled.' : `Error: ${errorText(e)}`)
          ctx.set({
            phase: cancelled ? 'cancelled' : 'error',
            label: cancelled ? 'Cancelled' : 'Failed',
            error: cancelled ? undefined : errorText(e),
            progress: null,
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
    return { done, state: () => job.state }
  }

  /**
   * Marks the app busy from an action's first check until its job starts. Those checks wait (for PowerShell, say), and
   * a second click, or Uninstall clicked during an update's checks, must not pass them on the record the first saw.
   * Call the returned function once the job has started (or the checks failed).
   */
  private reserve(appId: string): () => void {
    if (this.closing) throw new Error('The launcher is closing.')
    if (this.locked) throw new Error(LOCKED_MESSAGES[this.locked])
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

  /** Stops an action on files that sit on a drive or share that does not answer (a user's action may ask past the back-off). */
  private async assertAnswers(app: CatalogApp, path: string): Promise<void> {
    if ((await this.reach.look(path, true)) === 'silent') throw new Error(this.silentText(app, path))
  }

  /**
   * Looks at the folder of every other installed app that lies inside `dir`, for assertNothingInside. Made first, so that
   * the check itself can be made on the current records without waiting. Kept per record, not per folder: an app installed
   * into the same folder while the looks ran is another record, which was not looked at.
   */
  private async looksInside(app: CatalogApp, dir: string): Promise<Map<InstalledInfo, Look>> {
    const root = `${dir.toLowerCase().replace(/[\\/]+$/, '')}\\`
    const records: InstalledInfo[] = []
    for (const a of CATALOG) {
      const other = a.id === app.id ? undefined : this.o.store.getInstalled(a.id)
      if (other && other.dir.toLowerCase().startsWith(root)) records.push(other)
    }
    const looks = new Map<InstalledInfo, Look>()
    await Promise.all(records.map(async (r) => looks.set(r, await this.reach.look(r.dir, true))))
    return looks
  }

  /**
   * Refuses to replace or recycle an app's folder while another installed app lives inside it (an install made
   * before overlapping folders were refused): a portable app's update deletes the old folder, and an uninstall moves
   * all of it to the Recycle Bin.
   */
  private assertNothingInside(app: CatalogApp, dir: string, what: string, looks: Map<InstalledInfo, Look>): void {
    const root = `${dir.toLowerCase().replace(/[\\/]+$/, '')}\\`
    // An install whose folder is already gone (deleted by hand) has nothing left to lose. One whose drive did not answer,
    // or that was not looked at (it was installed there while the looks ran), may still hold files: that counts as inside.
    const inside = CATALOG.filter((a) => {
      const other = a.id === app.id ? undefined : this.o.store.getInstalled(a.id)
      return !!other && other.dir.toLowerCase().startsWith(root) && looks.get(other) !== 'gone'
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
    this.updateAll.cancel(appId)
    this.jobs.get(appId)?.abort.abort()
  }

  /** Cancels every running job and waits (up to a limit) for their programs to stop. Called when quitting. */
  async cancelAll(): Promise<void> {
    // The window stays usable while this waits; an install started now would be cut off by the quit.
    this.closing = true
    this.quit.abort()
    this.updateAll.quit()
    if (this.cleanTimer) clearInterval(this.cleanTimer)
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

  /** Of those, the ones that are closed for their update and will not be opened again when the launcher quits now. */
  closedJobNames(): string[] {
    return [...this.reopening].map((id) => findApp(id)?.name ?? id)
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

  // ---------- Free space ----------

  /**
   * Which drives are short of space for these apps: with `dir`, an install into that folder; without, an update of the
   * installed one. The items come from the page, so anything malformed is dropped. Never throws.
   */
  async space(items: { appId: string; dir?: string }[]): Promise<SpaceWarning[]> {
    try {
      if (!Array.isArray(items) || items.length > 100) return []
      const needs: SpaceNeed[] = []
      for (const item of items as unknown[]) {
        const { appId, dir } = (item ?? {}) as { appId?: unknown; dir?: unknown }
        if (typeof appId !== 'string' || (dir !== undefined && (typeof dir !== 'string' || dir.length > 1000))) continue
        const app = findApp(appId)
        const info = this.o.store.getInstalled(appId)
        // The folder as an install would read it (installFolder): Explorer's "Copy as path" puts quotes around it.
        const at = dir !== undefined ? dir.trim().replace(/^"(.*)"$/, '$1') : info?.managed ? info.dir : undefined
        if (!app || at === undefined) continue
        const downloadSize = this.latest.get(appId)?.info?.downloadSize ?? null
        needs.push({ appId, name: app.name, kind: app.install.kind, update: dir === undefined, dir: at, downloadSize })
      }
      if (!needs.length) return []
      // One question per drive. A place without a drive letter is not asked.
      const paths = new Map<string, string>()
      for (const path of [this.o.downloadsDir, ...needs.map((n) => n.dir)]) {
        const drive = driveOf(path)
        if (drive && !paths.has(drive)) paths.set(drive, path)
      }
      const free = new Map<string, number | null>()
      await Promise.all([...paths].map(async ([drive, path]) => free.set(drive, await this.reach.free(path, true))))
      return spaceWarnings(needs, this.o.downloadsDir, free)
    } catch (e) {
      console.warn('Free space not checked:', errorText(e))
      return []
    }
  }

  /**
   * Says in the job's log when a drive is short, and for an update tells the window too (before an install the dialog
   * has said it). Not waited for: the job neither waits for a slow drive nor fails because of this.
   */
  private warnAboutSpace(ctx: JobContext, app: CatalogApp, opts: InstallOptions, prev: InstalledInfo | null): void {
    void this.space([prev ? { appId: app.id } : { appId: app.id, dir: opts.dir }])
      .then((all) => {
        const warnings = all.filter((w) => w.level !== 'unknown')
        if (ctx.ended || ctx.signal.aborted || !warnings.length) return
        ctx.log(`Warning: ${warnings.map((w) => w.text).join(' ')}`)
        if (prev) this.o.emitSpace?.(warnings)
      })
      .catch((e) => console.warn('Free space warning not shown:', errorText(e)))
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
            this.warnAboutSpace(ctx, app, opts, null)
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
    await this.updateApp(appId, true)
  }

  /** `checkSpace` is off for a release app's repair, which is this update run again, and for Update all, whose dialog has said it. */
  private async updateApp(appId: string, checkSpace: boolean, batch = false): Promise<StartedJob> {
    const app = this.app(appId)
    const release = this.reserve(appId)
    try {
      const { info, looks } = await this.checkUpdate(app, false)
      this.assertStillUpdatable(app, info, looks)
      return this.startUpdate(app, info, checkSpace, batch)
    } finally {
      release()
    }
  }

  /**
   * The checks of an update that wait. assertStillUpdatable follows directly before anything is changed. `mayRun`: the
   * app may still be open, for a caller that closes it afterwards; that caller has to call assertNotRunning itself then.
   */
  private async checkUpdate(app: CatalogApp, mayRun: boolean): Promise<{ info: InstalledInfo; looks: Map<InstalledInfo, Look> }> {
    const info = this.o.store.getInstalled(app.id)
    if (!info?.managed) throw new Error(`${app.name} wasn't installed by the launcher, so it can't update it.`)
    // Also stops Reinstall (a release app's repair is an update) from quietly undoing a chosen older version.
    if (info.held) {
      throw new Error(`${app.name} is held at ${info.versionLabel ?? info.version ?? 'its version'}. Release the hold first to update or reinstall it.`)
    }
    await this.assertAnswers(app, info.dir)
    await this.assertNoWorkflow(app.id)
    if (!mayRun) await this.assertNotRunning(app, info, 'update')
    // Looked at before the check, which then needs no waiting.
    const looks = app.install.kind !== 'source' ? await this.looksInside(app, info.dir) : new Map<InstalledInfo, Look>()
    return { info, looks }
  }

  /** The checks of an update on the current records. Not async: nothing can change between them and the update's start. */
  private assertStillUpdatable(app: CatalogApp, info: InstalledInfo, looks: Map<InstalledInfo, Look>): void {
    this.unchanged(app, info)
    // A portable app's update replaces the whole folder, and a setup program's update runs the old uninstaller,
    // which empties it (electron-builder's NSIS RMDir /r); git and the source archive only add to it.
    if (app.install.kind !== 'source') this.assertNothingInside(app, info.dir, 'updating it replaces that folder and', looks)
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

  private startUpdate(app: CatalogApp, info: InstalledInfo, checkSpace: boolean, batch: boolean): StartedJob {
    const appId = app.id
    const opts = this.updateOptions(info)
    this.forgetRelease(appId)
    const work = (ctx: JobContext): Promise<void> => {
      if (checkSpace) this.warnAboutSpace(ctx, app, opts, info)
      return this.runInstall(ctx, app, opts, info)
    }
    return this.startJob(appId, 'update', work, batch ? { batch } : {})
  }

  // ---------- Update and open again ----------

  /**
   * What the question "Update it and open it again?" needs, or the plain reason why it can't be done from here. Closes and
   * changes nothing. Everything that can be told without the network is checked first; the question itself comes last, so
   * the user has its full two minutes.
   */
  async reopenInfo(appId: string): Promise<ReopenInfo> {
    const app = this.app(appId)
    const base: ReopenInfo = { refusal: null, notRunning: false, stop: null, tick: needsTick(app), downloadSize: null, port: null, space: [] }
    try {
      await this.assertReopenable(app, true)
      const space = (await this.space([{ appId }])).filter((w) => w.level !== 'unknown').map((w) => w.text)
      const now = await this.lookBeforeClose(app)
      if (now.facts.runs === false) return { ...base, notRunning: true }
      const refusal = whyNotClose(app.name, now.facts)
      if (refusal) return { ...base, refusal }
      return { ...base, stop: now.ask(), downloadSize: this.latest.get(appId)?.info?.downloadSize ?? null, port: now.portChange, space }
    } catch (e) {
      return { ...base, refusal: errorText(e) }
    }
  }

  /** The checks of that question but the look at the app itself: they need no network, and throw the reason. `fresh`: asks the requirements anew. */
  private async assertReopenable(app: CatalogApp, fresh: boolean): Promise<InstalledInfo> {
    if (this.locked) throw new Error(LOCKED_MESSAGES[this.locked])
    if (this.busy(app.id)) throw new Error('This app is already being installed or updated.')
    const info = await this.checkReopen(app)
    if (!this.updateAvailable(app, info, this.latest.get(app.id)?.info ?? null)) throw new Error(this.nothingNewer(app))
    await this.assertPrerequisites(app, info, fresh)
    await this.assertGitReady(app, info)
    return info
  }

  /** The checks of an update for an app that may be open. */
  private async checkReopen(app: CatalogApp): Promise<InstalledInfo> {
    this.assertNoStop(app)
    const { info, looks } = await this.checkUpdate(app, true)
    this.assertStillUpdatable(app, info, looks)
    if (info.needsSetup) throw new Error(`${app.name}'s setup didn't finish. Click Finish setup first.`)
    return info
  }

  /**
   * Closes the running app, updates it and starts it again, as one job, on the strength of the question `confirmId` of
   * reopenInfo (good for two minutes and for one job). `saved`: the user ticked "I saved my work". The app is only ever
   * asked to close, never forced.
   */
  async updateReopen(appId: string, confirmId: string | null, saved: boolean): Promise<void> {
    const app = this.app(appId)
    const release = this.reserve(appId)
    try {
      const rec = this.recordOf(appId, confirmId)
      // A question of the Stop dialog said nothing of an update: it is not good for one.
      if (!confirmId || !rec?.reopen || performance.now() - rec.at > CONFIRM_TTL_MS) throw new Error(askAgainText(app.name))
      if (needsTick(app) && !saved) throw new Error(TICK_FIRST)
      this.startReopen(app, await this.checkReopen(app), confirmId, null)
    } finally {
      release()
    }
  }

  /** The job itself, for updateReopen and for a ticked app of Update all. */
  private startReopen(app: CatalogApp, info: InstalledInfo, confirmId: string | null, take: TakeGrant | null): BatchJob {
    const run: ReopenRun = {
      confirmId,
      take,
      plan: null,
      end: { update: 'failed', reason: null, files: 'untouched', needsSetup: false, asked: false, app: 'open', openError: null },
      start: null
    }
    const job = this.startJob(app.id, 'update', (ctx) => this.runReopen(ctx, app, info, run), { reopen: true, ...(take ? { batch: true } : {}) })
    const ended = job.done.then(() => {
      this.reopenEnded(app, run)
      return { state: job.state(), end: run.end }
    })
    return { ended }
  }

  /** The job of updateReopen. Whatever happens after the close, the app is started again unless its files are in doubt. */
  private async runReopen(ctx: JobContext, app: CatalogApp, info: InstalledInfo, run: ReopenRun): Promise<void> {
    const { end } = run
    try {
      ctx.set({ phase: 'resolving', label: 'Checking the update…', progress: null })
      run.plan = await this.planUpdate(ctx, app, info)
      await this.closeForUpdate(ctx, app, info, run)
      const now = await this.stillSame(app, info)
      throwIfCancelled(ctx.signal)
      // The prerequisites were there while the app was open; nothing is installed now that it waits.
      await this.runInstall(ctx, app, { ...this.updateOptions(now), installPrerequisites: false }, now, null, run)
      end.update = 'done'
      await this.openAgain(ctx, app, run)
    } catch (e) {
      end.update = ctx.signal.aborted && !ctx.final ? 'cancelled' : 'failed'
      end.reason = errorText(e)
      end.needsSetup = !!this.o.store.getInstalled(app.id)?.needsSetup
      // Cancel is too late from here on: it must not turn the failure into "cancelled" while the app is opened again.
      if (end.update === 'failed') ctx.final = true
      await this.openAgain(ctx, app, run)
      throw e
    } finally {
      await this.settleMark(app, run)
    }
  }

  /**
   * The app runs again, or the message of this job tells what became of it: nothing is kept on disk. Only a quit that leaves
   * it closed keeps the mark, for the next start of the launcher to tell (see missedReopens). In Update all the message
   * comes later, so the mark of an app that is left closed, or may still close by itself, stays until its summary was
   * seen (see UpdateAll.seen).
   */
  private settleMark(app: CatalogApp, { end, take }: ReopenRun): Promise<void> {
    const keep = take ? leftClosed(end) || undecided(end) : this.closing && (end.app === 'closed' || end.app === 'unknown')
    return this.mark(app.id, keep ? end.files : null)
  }

  /** After the job, however it ended: nothing of it stays behind, and its one message goes out. */
  private reopenEnded(app: CatalogApp, run: ReopenRun): void {
    const { end, start } = run
    // Also after a close that failed: windowOutcome renews the record for a Force stop, which this job never makes.
    this.forget(app.id, run.confirmId)
    this.reopening.delete(app.id)
    if (start) {
      // From here on its early end is told as for any start; one that came after the job had seen it running is told now.
      start.over = true
      if (end.app !== 'not-opened') start.early?.()
    }
    if (this.closing) return
    // The programs of a setup may have been seen in the folder: the Running dot must not outlive them.
    if (this.watching) void this.pollFresh().catch(() => undefined)
    // In Update all the one summary says it. A Fleet app that is left closed is told at once as well: the rest of the queue
    // may take long, and rented machines bill meanwhile.
    if (!run.take || (leftClosed(end) && fleetWarning(app))) this.o.emitReopened?.(reopenOutcome(app, end))
  }

  // ----- Update all (see updateAll.ts) -----

  private updateAllDeps(): UpdateAllDeps {
    return {
      candidates: () => this.views().filter((v) => updatable(v) && !this.busy(v.app.id)).map((v) => ({ app: v.app, size: v.latest?.downloadSize ?? null })),
      runs: (ids) => this.runsForUpdate(ids),
      look: async (app, fresh) => {
        try {
          const info = await this.assertReopenable(app, fresh)
          const now = await this.lookBeforeClose(app)
          if (now.facts.runs === false) return { notRunning: true }
          const refusal = whyNotClose(app.name, now.facts)
          return refusal ? { refusal } : { facts: grantFacts(info, now) }
        } catch (e) {
          return { refusal: errorText(e) }
        }
      },
      space: async (ids) => (await this.space(ids.map((appId) => ({ appId })))).filter((w) => w.level !== 'unknown').map((w) => w.text),
      offered: (id) => {
        const view = this.view(this.app(id))
        if (updatable(view)) return true
        if (!view.installed) return 'It was uninstalled meanwhile.'
        if (view.held) return 'It was held at its version meanwhile.'
        if (view.installed.needsSetup) return "Its setup didn't finish. Click Finish setup on its page."
        return null
      },
      plain: async (id) => {
        const job = await this.updateApp(id, false, true)
        return { ended: job.done.then(() => ({ state: job.state(), end: null })) }
      },
      reopen: async (id, take) => {
        const app = this.app(id)
        const release = this.reserve(id)
        try {
          return this.startReopen(app, await this.checkReopen(app), null, take)
        } finally {
          release()
        }
      },
      abort: (id) => this.jobs.get(id)?.abort.abort(),
      blocked: () => (this.locked ? LOCKED_MESSAGES[this.locked] : null),
      keep: (id, end) => this.mark(id, end.files),
      // A job of its own that has begun since keeps its own mark.
      release: (id) => void (this.busy(id) || this.mark(id, null)),
      emit: (state, news) => this.o.emitUpdateAll?.(state, news),
      now: () => ({ mono: performance.now(), wall: Date.now() }),
      errorText
    }
  }

  /**
   * runsNowAll for apps about to be updated. An app that it can't tell about because of where it lies (right on a drive,
   * say) is told by its folder alone, as its update does: nothing runs from there, or it can't be told.
   */
  private async runsForUpdate(ids: string[]): Promise<Map<string, boolean | null>> {
    const runs = await this.runsNowAll(ids)
    const unclear = ids.flatMap((id) => {
      const dir = runs.get(id) === null ? this.o.store.getInstalled(id)?.dir : undefined
      return dir ? [{ id, dir }] : []
    })
    if (!unclear.length) return runs
    const procs = await this.tools.list(unclear.map((u) => u.dir)).catch(() => null)
    for (const { id, dir } of unclear) if (procs && !procs.some((p) => insideDir(p.path, dir))) runs.set(id, false)
    return runs
  }

  /** Apps that the launcher closed for an update and never started again, because it ended itself meanwhile. Each is told once. */
  async missedReopens(): Promise<ReopenOutcome[]> {
    const missed = this.missed
    this.missed = {}
    const out: ReopenOutcome[] = []
    for (const [id, files] of Object.entries(missed)) {
      const app = findApp(id)
      const info = app && this.o.store.getInstalled(id)
      // Running by now, or at work here: there is nothing left to tell.
      if (!app || !info || this.busy(id) || (await this.runsNow(id).catch(() => null)) === true) continue
      out.push(missedOutcome(app, { files, needsSetup: info.needsSetup }))
    }
    if (Object.keys(missed).length) await this.saveMarks()
    return out
  }

  /** Keeps on disk that the app is closed for its update (null: not any more). Never fails or holds up a job for long. */
  private mark(appId: string, files: FilesState | null): Promise<void> {
    // What the last run left of this app is out of date with a new update of it.
    if (appId in this.missed) {
      const { [appId]: _old, ...others } = this.missed
      this.missed = others
    } else if (files === null && !(appId in this.marks)) return this.marksWrite
    const { [appId]: _was, ...rest } = this.marks
    this.marks = files === null ? rest : { ...rest, [appId]: files }
    return this.saveMarks()
  }

  private saveMarks(): Promise<void> {
    const write = this.marksWrite.then(() => this.o.store.saveCache(MARKS_FILE, { ...this.missed, ...this.marks })).catch(() => undefined)
    this.marksWrite = write
    return write
  }

  // ----- before the close -----

  private nothingNewer(app: CatalogApp): string {
    return `There is no newer version of ${app.name} than the one you have.`
  }

  private assertNoStop(app: CatalogApp): void {
    if (this.stopRuns.has(app.id)) throw new Error(`${app.name} is being stopped. Try again when that is over.`)
  }

  /** Only checked: installing Python, say, could replace the one the open app runs on. */
  private async assertPrerequisites(app: CatalogApp, info: InstalledInfo, fresh: boolean): Promise<void> {
    const refs = refsForInstalled(app.requirements, (folder) => venvVersion(join(info.dir, folder)))
    const missing = await missingRequirements(refs, fresh)
    if (!missing.length) return
    const labels = missing.map((id) => {
      const ref = app.requirements.find((r) => r.id === id)
      return ref ? requirementRefLabel(ref) : requirementLabel(id)
    })
    throw new Error(`${labels.join(' and ')} ${missing.length > 1 ? 'are' : 'is'} needed first. ${byHand(app.name)}`)
  }

  /** A git install's folder is one an update can move; only looked at, without the network. */
  private async assertGitReady(app: CatalogApp, info: InstalledInfo): Promise<void> {
    if (app.install.kind !== 'source' || !(await this.followsGit(info))) return
    await this.assertGitAnswers(app)
    const t = this.gitTools({ appId: app.id, log: () => undefined, signal: this.quit.signal }, info.dir)
    await this.orByHand(app, async () => {
      await refuseDetachedHead(t, info.dir, app.branch)
      await refuseLocalChanges(t, info.dir)
    })
  }

  /** Without git the plain update would go on with the source archive: that is a change to decide with the app closed. */
  private async assertGitAnswers(app: CatalogApp): Promise<void> {
    if (!(await capture('git', ['--version']))) throw new Error(`Git didn't answer, and ${app.name} was installed with it. ${byHand(app.name)}`)
  }

  /** git's own update may accept what is refused here, so the refusal names the way by hand. */
  private async orByHand<T>(app: CatalogApp, look: () => Promise<T>): Promise<T> {
    try {
      return await look()
    } catch (e) {
      if (e instanceof Error && e.message !== 'Cancelled') throw new Error(`${e.message} Or close ${app.name} yourself, then click Update.`)
      throw e
    }
  }

  /** Looks everything up that the update needs and that could fail, while the app is still open. */
  private async planUpdate(ctx: JobContext, app: CatalogApp, info: InstalledInfo): Promise<ReopenPlan> {
    await this.assertPrerequisites(app, info, false)
    const spec = app.install
    this.forgetRelease(app.id)
    if (spec.kind !== 'source') {
      const { release, asset } = await this.requireRelease(app, spec.asset)
      if (!isNewer(releaseVersion(release.tag, app.tagPrefix), info.version)) throw new Error(this.nothingNewer(app))
      return { kind: 'release', release, asset, sha256: await this.releaseSha256(ctx, release, asset) }
    }
    if (!app.repo) throw new Error("This app isn't published on GitHub yet.")
    // For the label of the new version, asked now so that the app does not stay closed for it. Never throws.
    this.latest.set(app.id, mergeLatest(this.latest.get(app.id), await this.fetchLatest(app, this.latest.get(app.id))))
    if (info.method !== 'archive' && (await this.reach.look(join(info.dir, '.git'), true)) === 'silent') throw new Error(this.silentText(app, info.dir))
    if (await this.followsGit(info)) {
      await this.assertGitAnswers(app)
      const url = `https://github.com/${app.repo}.git`
      const git = await this.orByHand(app, () => gitPrepare(this.gitTools(ctx, info.dir), info.dir, url, app.branch, sourceTagPrefix(app.tagPrefix) ?? `${app.id}-src-v`))
      if (git.commit === git.head) throw new Error(`The files of ${app.name} are at the newest version already. ${byHand(app.name)}`)
      return { kind: 'git', git }
    }
    const { sha } = await headCommit(app.repo, app.branch)
    if (sha === info.version) throw new Error(this.nothingNewer(app))
    return { kind: 'archive', commit: sha }
  }

  /**
   * Everything that runs from the app's folder, whoever it belongs to: also a program of an app nested inside it and one
   * the launcher itself runs there (runsNow leaves those out). Null when it can't be told, which never counts as nothing.
   */
  private async programsInside(app: CatalogApp): Promise<ProcInfo[] | null> {
    const real = await this.realPaths(this.installPaths())
    const target = this.targetOf(app.id, real)
    if (!target || !targetUsable(target) || foldersAround(target, this.installs(real)).shared) return null
    const procs = await this.tools.list(targetDirs(target)).catch(() => null)
    return procs && this.insideOf(target, procs)
  }

  private insideOf(target: RunTarget, procs: ProcInfo[]): ProcInfo[] {
    return procs.filter((p) => targetDirs(target).some((d) => insideDir(p.path, d)))
  }

  /**
   * Whether the app's folder is in use: false only when both the running part's listing and the one of assertNotRunning find
   * nothing there. The first can say that it failed, which the second takes for "nothing runs"; that is null here.
   * `followed` is not asked: it only repeats an older listing.
   */
  private async folderInUse(app: CatalogApp): Promise<boolean | null> {
    const inside = await this.programsInside(app)
    // (a .bat's starter is cmd.exe, which is not in the folder)
    if (this.running.has(app.id)) return true
    if (!inside) return null
    if (inside.length) return true
    const dir = this.o.store.getInstalled(app.id)?.dir
    return dir ? (await programsRunningFrom(dir)).length > 0 : null
  }

  /** Whether another program with the app's file name runs: the setup program ends every one of them, in any folder. */
  private async sameNameRuns(app: CatalogApp, own: ProcInfo[]): Promise<boolean | null> {
    if (app.install.kind !== 'installer') return false
    const rows = (await this.tools.all?.().catch(() => null)) ?? null
    const name = (app.launch.target.split(/[\\/]/).pop() ?? '').toLowerCase()
    return rows && rows.some((r) => r.name.toLowerCase() === name && !own.some((p) => p.pid === r.pid))
  }

  /** What stands for or against closing the app now, and the question to ask when nothing is against it. */
  private async lookBeforeClose(app: CatalogApp): Promise<{
    facts: CloseFacts
    /** What checkConfirm compares the question with. */
    now: Parameters<typeof checkConfirm>[2]
    portChange: ReopenInfo['port']
    /** Browser apps: the programs that are its tray. */
    tray: ProcInfo[]
    ask: () => StopInfo
  }> {
    const none: CloseFacts = { kind: stopKind(app), runs: null, left: [], tray: 'none', busy: null, statusUnknown: false, copies: 0, canClose: false, sameName: false }
    if (stopKind(app) === 'window') {
      const d = await this.describeWindow(app)
      const { targets, canClose } = d.plan
      const inside = this.insideOf(d.target, d.raw)
      const facts: CloseFacts = {
        ...none,
        runs: this.running.has(app.id) || inside.length > 0,
        left: programNames(inside.filter((p) => !targets.some((t) => t.pid === p.pid))),
        copies: countRoots(targets),
        canClose,
        sameName: targets.length ? await this.sameNameRuns(app, targets) : false
      }
      // The launcher never forces an app closed for an update: the question does not even offer it.
      const info: StopInfo = { ...d.info, canForce: false }
      return { facts, now: { kind: 'window', targets, port: null, force: false, canClose }, portChange: null, tray: [], ask: () => this.askWindow(app.id, { info, plan: d.plan }, true) }
    }
    const inside = await this.programsInside(app)
    const facts: CloseFacts = { ...none, runs: inside && (this.running.has(app.id) || inside.length > 0) }
    const ports = await this.trayPorts(app, inside ?? [], this.knownTrayPorts(app.id))
    const states = await this.tools.trays(ports.map((p) => trayNames(app.webui!.trayName, p)))
    const up = ports.filter((_, i) => trayPresent(states?.[i]))
    const port = up.length === 1 ? up[0] : null
    if (!states || states.includes('error')) facts.tray = 'unknown'
    else if (up.length > 1) facts.tray = 'many'
    else if (port !== null) {
      // The tray is known by name and port only: a copy in another folder has the same. Ours runs from this folder.
      const rows = (await this.tools.all?.().catch(() => null)) ?? null
      const outside = inside && rows && outsideTray(inside, port, rows)
      if (!inside || !rows) facts.tray = 'unknown'
      else if (!outside) facts.tray = 'foreign'
      else {
        facts.tray = states[ports.indexOf(port)] === 'old' ? 'old' : 'ready'
        facts.left = programNames(outside)
      }
    }
    if (facts.tray === 'ready' && port !== null) {
      const said = busyFromStatus(await this.tools.status(port))
      facts.busy = said.busy
      facts.statusUnknown = said.unknown
    }
    const [next] = await this.trayPorts(app, [])
    const info: StopInfo = {
      kind: 'browser',
      programs: programNames(inside ?? []),
      others: [],
      busy: facts.busy,
      statusUnknown: facts.statusUnknown,
      canClose: false,
      canForce: false,
      tray: facts.tray === 'ready' ? 'ready' : 'none',
      confirmId: null
    }
    return {
      facts,
      now: { kind: 'browser', targets: [], port, force: false, canClose: false },
      portChange: port !== null && next !== port ? { now: port, next } : null,
      tray: port === null ? [] : (inside ?? []).filter((p) => trayPortOf(p.cmd) === port),
      ask: () => this.askBrowser(app.id, { info, port }, true)
    }
  }

  // ----- the close -----

  /** Waits between two looks. */
  private pause(): Promise<void> {
    return this.tools.sleep(REOPEN_POLL_MS)
  }

  /** The result of `p`, or null as soon as the launcher quits. */
  private untilQuit<T>(p: Promise<T>): Promise<T | null> {
    return new Promise((resolve, reject) => {
      if (this.quit.signal.aborted) return resolve(null)
      this.quit.signal.addEventListener('abort', () => resolve(null), { once: true })
      p.then(resolve, reject)
    })
  }

  /**
   * Looks at the folder until nothing runs from it, for FREE_WAIT_MS at most: programs end a moment after the tray or the
   * window has gone. With `firstAnswer` the first look that says anything is enough. The last look counts.
   */
  private async waitForFolder(app: CatalogApp, firstAnswer = false): Promise<boolean | null> {
    const deadline = performance.now() + FREE_WAIT_MS
    for (;;) {
      const used = await this.folderInUse(app)
      if (used === false || (firstAnswer && used !== null) || this.closing || performance.now() >= deadline) return used
      await this.pause()
    }
  }

  /**
   * Asks the app to close, on the user's question, and returns once nothing runs from its folder. Throws in every other
   * case, with `run.end.app` saying what is known of the app. What stop() answers is not trusted alone: a fresh look
   * decides, also after stop() threw. In Update all an app that does not run by now is only updated (`end.app` 'away').
   */
  private async closeForUpdate(ctx: JobContext, app: CatalogApp, info: InstalledInfo, run: ReopenRun): Promise<void> {
    const { id, name } = app
    const { end } = run
    throwIfCancelled(ctx.signal)
    await this.stillSame(app, info)
    this.assertNoStop(app)
    // Asked again now, last: a job may have started in the app since the question.
    const look = await this.lookBeforeClose(app)
    const { facts, now } = look
    if (run.take && facts.runs === false) {
      end.app = 'away'
      ctx.log(`${name} is not running.`)
      return
    }
    const refusal = facts.runs === false ? askAgainText(name) : whyNotClose(name, facts)
    if (refusal) throw new Error(refusal)
    await this.mark(id, 'untouched')
    throwIfCancelled(ctx.signal)
    if (run.take) {
      // The owner's answer is up to 60 minutes old: it only counts for the app exactly as it was shown (see grantHolds),
      // and is used up here. The close itself goes through a question of its own like any other, used at once.
      const no = run.take(grantFacts(info, look))
      if (no) throw new Error(no)
      run.confirmId = look.ask().confirmId
    }
    const rec = this.recordOf(id, run.confirmId)
    if (!rec?.reopen || checkConfirm(rec, performance.now(), now) !== 'ok') throw new Error(askAgainText(name))

    ctx.set({ phase: 'closing', label: `Closing ${name}…`, progress: null })
    ctx.log(`Asking ${name} to close.`)
    this.reopening.add(id)
    end.asked = true
    // A stop can't be taken back: Cancel waits for its end, and then the app is started again if it closed.
    const onCancel = (): void => ctx.set({ label: `Cancelling, waiting for ${name}…` })
    ctx.signal.addEventListener('abort', onCancel, { once: true })
    let result: StopResult | null = null
    let stopError: string | null = null
    try {
      const stopped = await this.untilQuit(
        this.stop(id, false, run.confirmId).then(
          (r) => ({ r }),
          (e: unknown) => {
            stopError = errorText(e)
            ctx.log(stopError)
            return { r: null }
          }
        )
      )
      if (!stopped) {
        // Quitting does not wait up to a minute for the app. Whether it closes is not known.
        end.app = 'unknown'
        throw new Error('Cancelled')
      }
      result = stopped.r
    } finally {
      ctx.signal.removeEventListener('abort', onCancel)
    }
    if (result?.needsConfirm) {
      // Nothing was asked of the app. That new question was never shown to the user, so it is not good for anything.
      this.forget(id, result.needsConfirm.confirmId)
      end.asked = false
      throw new Error(askAgainText(name))
    }

    const said = result?.stopped === true
    const used = await this.waitForFolder(app, !said)
    if (used === false) {
      end.app = 'closed'
      ctx.log(`${name} has closed.`)
      this.afterStop(id, 0)
      throwIfCancelled(ctx.signal)
      return
    }
    if (used === null) {
      end.app = said ? 'closed' : 'unknown'
      throw new Error(`Couldn't check whether anything still runs from ${name}'s folder`)
    }
    if (said && (await this.appIsUp(app)) !== true) {
      // The app itself has closed; something else holds its folder.
      end.app = 'closed'
      const names = programNames((await this.programsInside(app)) ?? [])
      throw new Error(`A program still runs from ${name}'s folder${names.length ? ` (${names.join(', ')})` : ''}`)
    }
    throw new Error(stopError ? `${stopError} ${name} is still running.` : notClosedText(app, result))
  }

  /**
   * The app's current record, if the update still fits it. A new label is no change (relabelInstalled may write one during
   * the job); another folder, program file or version is. The apps nested inside the folder are looked at again.
   */
  private async stillSame(app: CatalogApp, info: InstalledInfo): Promise<InstalledInfo> {
    const looks = app.install.kind !== 'source' ? await this.looksInside(app, info.dir) : new Map<InstalledInfo, Look>()
    const now = this.o.store.getInstalled(app.id)
    if (!now?.managed || now.held || now.needsSetup || now.dir !== info.dir || now.launchPath !== info.launchPath || now.version !== info.version) {
      throw new Error(`${app.name} changed meanwhile. Try again.`)
    }
    this.assertStillUpdatable(app, now, looks)
    return now
  }

  // ----- the files -----

  /**
   * The last thing before the app's files are changed: it must still be closed (the download took minutes, and a shortcut
   * starts it any time). `staged`: the unpacked new version, removed when the update stops here.
   */
  private async beforeChange(ctx: JobContext, app: CatalogApp, run: ReopenRun, staged?: string): Promise<void> {
    try {
      // (an app that was not closed by this job is not one to tell of at the next start)
      if (run.end.app !== 'away') await this.mark(app.id, 'changing')
      const used = await this.folderInUse(app)
      if (used) throw new Error(`${app.name} was started again while it was being updated`)
      if (used === null) throw new Error(`Couldn't check whether anything runs from ${app.name}'s folder`)
      const twin = await this.sameNameRuns(app, [])
      if (twin) throw new Error(`Another copy of ${app.name} was started, and the setup program would end it`)
      if (twin === null) throw new Error(`Couldn't check whether another copy of ${app.name} is open`)
      throwIfCancelled(ctx.signal)
    } catch (e) {
      if (staged) await rm(staged, { recursive: true, force: true }).catch(() => undefined)
      throw e
    }
    run.end.files = 'changing'
  }

  /** The new version is there as a whole: from now on Cancel is too late, and the app is opened. */
  private filesComplete(ctx: JobContext, run: ReopenRun): void {
    run.end.files = 'complete'
    ctx.final = true
  }

  // ----- the start -----

  /**
   * The app itself runs, not only something from its folder: for a browser app its tray (a first start installs parts
   * before there is one), for an .exe that program file, for another .bat a program that is not an installer of parts.
   */
  private async appIsUp(app: CatalogApp): Promise<boolean | null> {
    const inside = await this.programsInside(app)
    if (!inside) return null
    if (stopKind(app) === 'browser') {
      const ports = [...new Set(inside.map((p) => trayPortOf(p.cmd)).filter((p): p is number => p !== null))]
      if (!ports.length) return false
      const states = await this.tools.trays(ports.map((p) => trayNames(app.webui!.trayName, p)))
      if (states?.some(trayPresent)) return true
      return !states || states.includes('error') ? null : false
    }
    const launch = this.o.store.getInstalled(app.id)?.launchPath ?? ''
    if (!/\.exe$/i.test(launch)) return inside.some((p) => !isSetupCommand(p.cmd))
    const real = await this.realFor(inside)
    const realLaunch = real(launch)
    return inside.some((p) => {
      const rp = real(p.path)
      return sameFile(p.path, launch) || (!!rp && !!realLaunch && sameFile(rp, realLaunch))
    })
  }

  /**
   * Starts the app again after the job closed it, and watches whether it comes up. Not when it never closed, when its
   * files may be half changed, or when the launcher quits. Never throws: what happened is in `run.end`.
   */
  private async openAgain(ctx: JobContext, app: CatalogApp, run: ReopenRun): Promise<void> {
    const { end } = run
    if (end.app !== 'closed' || end.files === 'changing' || end.needsSetup || this.closing) return
    ctx.set({ phase: 'opening', label: `Opening ${app.name}…`, progress: null })
    try {
      // A copy started while the old one's server still answers would only show that one's page, and end.
      if ((await this.waitForFolder(app)) === true && (await this.appIsUp(app)) === true) {
        end.app = 'again'
        return
      }
      // A start within moments of the last one is dropped without a word: that time is waited out first.
      for (let n = 0; n < 2 && !run.start?.started; n++) {
        const left = this.ownStart(app.id).repeatLeft
        if (left > 0) await this.tools.sleep(left)
        // (from here to the start nothing gives a quit that has begun a chance to be missed: startApp waits only for the disk)
        if (this.closing) return
        run.start = await this.startApp(app.id, true, false, true)
      }
      if (!run.start?.started) {
        const up = await this.appIsUp(app)
        end.app = up ? 'again' : 'not-opened'
        end.openError = 'it was started only a moment before'
        return
      }
      this.reopening.delete(app.id)
      void this.mark(app.id, null)
      ctx.log(`Started ${app.name}.`)
      await this.watchStart(app, run, run.start)
    } catch (e) {
      end.app = 'not-opened'
      end.openError = errorText(e)
    } finally {
      if (end.app === 'not-opened') ctx.log(`Couldn't open ${app.name}: ${end.openError}`)
    }
  }

  /** Looks for the app after its start: up, ended with an error, or neither within OPEN_WAIT_MS (still starting). */
  private async watchStart(app: CatalogApp, run: ReopenRun, start: OwnStart): Promise<void> {
    const { end } = run
    end.app = 'starting'
    const isExe = /\.exe$/i.test(this.o.store.getInstalled(app.id)?.launchPath ?? '')
    const deadline = performance.now() + OPEN_WAIT_MS
    while (!this.closing) {
      await this.pause()
      // The program that was started is the app itself, and it runs: no need to look for it.
      if (isExe && !start.exit) {
        end.app = 'opened'
        return
      }
      const up = await this.appIsUp(app)
      if (up) {
        end.app = 'opened'
        return
      }
      const late = performance.now() >= deadline
      if (start.exit && up === false) {
        const { code } = start.exit
        // A starter that ended well may have handed over to a program that is not up yet: that one gets its time.
        if ((code !== 0 && code !== null) || late) {
          if ((await this.folderInUse(app)) === false) {
            end.app = 'not-opened'
            end.openError = code ? `it ended with an error right after starting (exit code ${code})` : 'it closed again right after starting'
            return
          }
        }
      }
      if (late) return
    }
  }

  // ---------- Other versions, Hold ----------

  /** The releases and source tags behind an app's "Other versions" list, kept for a few minutes. */
  private versionLists = new Map<string, { at: number; data: Promise<VersionData> }>()

  private versionData(app: CatalogApp): Promise<VersionData> {
    const hit = this.versionLists.get(app.id)
    if (hit && isFresh(hit.at, VERSIONS_TTL_MS)) return hit.data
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
    const accept = this.installable(app)
    // One request for all of them: the source tags of every release of the app.
    const sourceTags = spec.kind === 'source' ? await matchingTags(app.repo, sourceTagPrefix(app.tagPrefix) ?? 'none') : null
    // A source release without a source tag can't be installed, so it doesn't count towards the ten the tag lookup is after.
    const usable = (r: Release): boolean => !sourceTags || sourceTags.has(sourceTagFor(app.tagPrefix, r.tag) ?? '')
    const { releases, truncated, complete } = await appReleases(app.repo, app.tagPrefix, accept, 40, usable)
    return { releases, sourceTags, truncated, complete }
  }

  /** A release whose files are still uploading (or failed to) isn't offered, as for the latest version. */
  private installable(app: CatalogApp): (r: Release) => boolean {
    const spec = app.install
    return spec.kind === 'source' ? () => true : (r) => !!findAsset(r, spec.asset)
  }

  /** The list with one release more, asked for by its tag: a backup's held version can be older than the list goes back. */
  private async withRelease(app: CatalogApp, data: VersionData, tag: string | null): Promise<VersionData> {
    if (!tag || !app.repo || data.complete || !listedTag(app.tagPrefix, tag) || data.releases.some((r) => r.tag === tag)) return data
    const release = await releaseByTag(app.repo, tag)
    return release && this.installable(app)(release) ? { ...data, releases: [...data.releases, release] } : data
  }

  private offers(app: CatalogApp, info: Pick<InstalledInfo, 'version' | 'versionLabel'>, data: VersionData, limit?: number): VersionOffer[] {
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
   * For a backup's held apps, installed or not: whether the saved version can still be installed. Only reads. The items
   * come from the page, so anything malformed is dropped. Never throws: a list that can't be read is 'unknown'.
   */
  async heldVersions(asks: HeldAsk[]): Promise<HeldVersion[]> {
    if (!Array.isArray(asks) || asks.length > 200) return []
    const text = (v: unknown): string | undefined => (typeof v === 'string' && v.length <= 60 ? v : undefined)
    const wanted = new Map<CatalogApp, HeldAsk>()
    for (const item of asks as unknown[]) {
      const { appId, version, label } = (item ?? {}) as { appId?: unknown; version?: unknown; label?: unknown }
      const app = typeof appId === 'string' ? findApp(appId) : undefined
      if (app) wanted.set(app, { appId: app.id, version: text(version) ?? null, label: text(label) })
    }
    return Promise.all(
      [...wanted].map(async ([app, saved]): Promise<HeldVersion> => {
        try {
          const listed = await this.versionData(app)
          const source = app.install.kind === 'source'
          const data = await this.withRelease(app, listed, heldTag(source, saved, app.tagPrefix, listed.sourceTags))
          const offers = this.offers(app, { version: saved.version, versionLabel: saved.label }, data, Number.MAX_SAFE_INTEGER)
          const match = findHeld({
            source,
            saved,
            offers,
            sourceTags: data.sourceTags,
            prefix: app.tagPrefix,
            truncated: !data.complete,
            latest: this.latest.get(app.id)?.info ?? null,
            compare: compareVersions
          })
          return { appId: app.id, ...match }
        } catch (e) {
          console.warn('Held version not looked up:', errorText(e))
          return { appId: app.id, found: 'unknown' }
        }
      })
    )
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
      const data = await this.withRelease(app, await this.versionData(app), typeof tag === 'string' ? tag : null)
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
      await this.assertAnswers(app, info.dir)
      await this.assertNoWorkflow(appId)
      await this.assertNotRunning(app, info, 'install another version')
      const looks = app.install.kind !== 'source' ? await this.looksInside(app, info.dir) : new Map<InstalledInfo, Look>()
      this.unchanged(app, info)
      if (app.install.kind !== 'source') this.assertNothingInside(app, info.dir, 'installing another version replaces that folder and', looks)
      const opts = this.updateOptions(info)
      this.startJob(appId, 'install-version', (ctx) => {
        this.warnAboutSpace(ctx, app, opts, info)
        return this.runInstall(ctx, app, opts, info, picked)
      })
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
    if (app.install.kind !== 'source') return void (await this.updateApp(appId, false))
    const release = this.reserve(appId)
    try {
      const info = this.o.store.getInstalled(appId)
      if (!info?.managed) throw new Error(`${app.name} wasn't installed by the launcher.`)
      await this.assertNoWorkflow(appId)
      // The setup steps run in the folder: without it they fail with "spawn cmd.exe ENOENT".
      const there = await this.reach.look(info.dir, true)
      if (there === 'silent') throw new Error(this.silentText(app, info.dir))
      if (there === 'gone') {
        throw new Error(`${app.name}'s folder ${info.dir} is missing. If it is on another drive, connect that drive. If it is gone, uninstall ${app.name} here and install it again.`)
      }
      await this.assertNotRunning(app, info, 'repair')
      this.unchanged(app, info)
      this.startJob(appId, 'repair', async (ctx) => {
        await this.ensurePrerequisites(ctx, app, info)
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
    // A folder that is gone has nothing running from it. One that does not answer may: the list of programs comes from
    // Windows, not from the share, so it is still asked.
    if ((await this.reach.look(info.dir, true)) === 'gone') return
    const programs = await programsRunningFrom(info.dir)
    if (programs.length) {
      throw new Error(`${app.name} is still running (${programs.join(', ')} from its folder). Close it first, then ${then}.`)
    }
  }

  /**
   * Refuses to change an app that a running workflow uses. Asked after reserve(): a workflow that starts meanwhile looks
   * at isBusy, so the two can't both go ahead.
   */
  private async assertNoWorkflow(appId: string): Promise<void> {
    const reason = await this.o.workflowBlocks?.(appId)
    if (reason) throw new Error(reason)
  }

  /** Installs missing prerequisites with winget; stops the job if any are still missing. `prev`: the install that is updated. */
  private async ensurePrerequisites(ctx: JobContext, app: CatalogApp, prev: InstalledInfo | null): Promise<void> {
    ctx.set({ phase: 'prerequisites', label: 'Checking prerequisites…', progress: null })
    const missing = await ensureRequirements(
      prev ? refsForInstalled(app.requirements, (folder) => venvVersion(join(prev.dir, folder))) : app.requirements,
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

  /**
   * `picked`: install that release (Other versions) instead of the latest one. `run`: an update that opens the app again
   * uses what it looked up before the close, looks at the PC once more directly before it changes files, and keeps track
   * of how far they are (ReopenEnd.files).
   */
  private async runInstall(
    ctx: JobContext,
    app: CatalogApp,
    opts: InstallOptions,
    prev: InstalledInfo | null,
    picked: PickedVersion | null = null,
    run: ReopenRun | null = null
  ): Promise<void> {
    const known = run?.plan?.kind === 'release' ? run.plan : null
    const dir = opts.dir
    if (opts.installPrerequisites) await this.ensurePrerequisites(ctx, app, prev)
    const spec = app.install
    let version: string | null = null
    let method: InstalledInfo['method']
    let launchPath: string

    if (spec.kind === 'zip') {
      ctx.set({ phase: 'resolving', label: picked ? `Installing ${picked.version}…` : 'Finding the latest release…' })
      const { release, asset } = picked ? this.assetOf(picked.release, spec.asset) : (known ?? (await this.requireRelease(app, spec.asset)))
      version = releaseVersion(release.tag, app.tagPrefix)
      const sha256 = known ? known.sha256 : await this.releaseSha256(ctx, release, asset)
      const zip = await this.fetchFile(ctx, asset.url, asset.name, asset.size, `Downloading ${version}`, sha256)
      const staged = stagingDir(dir)
      await rm(staged, { recursive: true, force: true })
      ctx.set({ phase: 'extracting', label: 'Extracting…', progress: 0 })
      let rel: string
      try {
        await extractZip(zip, staged, (f) => ctx.set({ progress: f }))
        await flattenSingleFolder(staged)
        rel = relative(staged, await this.resolveLaunch(app, staged))
        // Extracting can't be stopped, so a Cancel clicked meanwhile is honoured here, before the old files are replaced.
        await dropStagedIfCancelled(ctx.signal, staged)
        ctx.set({ phase: 'installing', label: 'Installing…', progress: null })
        await mkdir(dirname(dir), { recursive: true })
        if (run) await this.beforeChange(ctx, app, run, staged)
        try {
          await swapInto(staged, dir)
        } catch (e) {
          // The swap undoes itself where it can: with the program file there, the folder is the old version, whole.
          if (run && prev && (await this.reach.look(prev.launchPath, true)) === 'there') run.end.files = 'untouched'
          throw e
        }
      } catch (e) {
        await dropStagedOfFailure(staged, dir)
        throw e
      }
      if (run) this.filesComplete(ctx, run)
      await dropFile(zip)
      launchPath = join(dir, rel)
      method = 'zip'
    } else if (spec.kind === 'installer') {
      ctx.set({ phase: 'resolving', label: picked ? `Installing ${picked.version}…` : 'Finding the latest release…' })
      const { release, asset } = picked ? this.assetOf(picked.release, spec.asset) : (known ?? (await this.requireRelease(app, spec.asset)))
      version = releaseVersion(release.tag, app.tagPrefix)
      const sha256 = known ? known.sha256 : await this.releaseSha256(ctx, release, asset)
      const setup = await this.fetchFile(ctx, asset.url, asset.name, asset.size, `Downloading ${version}`, sha256)
      ctx.set({ phase: 'installing', label: 'Running the setup program…', progress: null })
      ctx.log(`> ${basename(setup)} /S /currentuser /D="${dir}"`)
      // The same setup run as for an update. Running an older release's setup over a newer install (a rollback) has not
      // been tried: electron-builder's NSIS setup may or may not accept a downgrade, and the exit code says if not.
      const code = await runSetupProgram([setup, '/S', '/currentuser', `/D="${dir}"`], ctx, run ? () => this.beforeChange(ctx, app, run) : undefined)
      if (code !== 0) throw new Error(`The setup program exited with code ${code}.`)
      launchPath = join(dir, app.launch.target)
      await waitUntil(async () => (await this.reach.look(launchPath, true)) === 'there', 30_000, ctx.signal)
      const created = await this.reach.look(launchPath, true)
      if (created === 'silent') throw new Error(this.silentText(app, launchPath))
      if (created === 'gone') throw new Error(`Setup finished, but ${launchPath} wasn't created.`)
      if (run) this.filesComplete(ctx, run)
      // The setup program makes its own shortcuts; the launcher's options decide which ones exist.
      for (const name of setupShortcutNames(spec)) {
        for (const lnk of foreignShortcutPaths(name)) {
          // The app is installed by now: a shortcut another program holds open isn't worth undoing that for.
          await removeShortcut(lnk).catch((e) => ctx.log(`Warning: couldn't remove ${lnk}: ${errorText(e)}`))
        }
      }
      await dropFile(setup)
      method = 'installer'
    } else {
      const fetched = picked ? await this.fetchSourceVersion(ctx, app, dir, prev, picked) : await this.fetchSource(ctx, app, dir, prev, run)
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
    await this.finishInstall(ctx, app, opts, prev, launchPath, version, method, picked ? { versionLabel: picked.version, hold: picked.hold } : undefined, run)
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
    extra?: { versionLabel?: string; hold?: boolean },
    run: ReopenRun | null = null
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
    if (run) this.filesComplete(ctx, run)
    ctx.log(`Installed ${app.name} ${version ?? ''} in ${dir}`)
    // A commit's label ("v1.2.0 + 3 commits") comes with the newest version's details. A release's label is its tag,
    // and the release was just looked up, so asking GitHub again would only use up requests.
    if (app.install.kind === 'source') {
      // (Asked before the close when the app is opened again: it does not stay closed for a label.)
      const latest = (run && this.latest.get(app.id)) || mergeLatest(this.latest.get(app.id), await this.fetchLatest(app, this.latest.get(app.id)))
      this.latest.set(app.id, latest)
      if (latest.info && latest.info.version === version && latest.info.label !== version) {
        await this.o.store.setInstalled(app.id, { ...info, versionLabel: latest.info.label })
      }
    }
    if (opts.launchAfter) await this.launch(app.id, true).catch((e) => ctx.log(`Couldn't start it: ${errorText(e)}`))
  }

  /**
   * The install's files are the ones its .git folder says. Not after an update from the source archive (git was missing, or
   * did not answer in time): that wrote newer files over the clone, which git takes for local changes and refuses to
   * update. Such an install stays with archives.
   */
  private async followsGit(info: InstalledInfo): Promise<boolean> {
    return info.method !== 'archive' && (await this.reach.look(join(info.dir, '.git'), true)) === 'there'
  }

  /** Gets the repository: git clone/pull when git is available, otherwise the source archive. */
  private async fetchSource(
    ctx: JobContext,
    app: CatalogApp,
    dir: string,
    prev: InstalledInfo | null,
    run: ReopenRun | null = null
  ): Promise<{ version: string; method: 'git' | 'archive' }> {
    if (!app.repo) throw new Error("This app isn't published on GitHub yet.")
    if (run?.plan?.kind === 'git') {
      const { git } = run.plan
      const t = this.gitTools(ctx, dir)
      ctx.set({ phase: 'installing', label: 'Updating the files…', progress: null })
      // Once more: the app may have written one of them while it closed. Nothing is changed yet, so it is opened again.
      await refuseLocalChanges(t, dir)
      await this.beforeChange(ctx, app, run)
      try {
        await gitApply(t, dir, app.branch, git)
      } catch (e) {
        if (await gitUntouched(t, git)) run.end.files = 'untouched'
        throw e
      }
      return { version: git.commit, method: 'git' }
    }
    // The way was chosen while the app was open: a git that answers slowly now must not change it.
    const planned = run?.plan?.kind === 'archive' ? run.plan.commit : null
    const hasGit = !planned && !!(await capture('git', ['--version']))
    if (hasGit && (prev ? await this.followsGit(prev) : true)) {
      const url = `https://github.com/${app.repo}.git`
      if (prev) {
        ctx.set({ phase: 'downloading', label: 'Pulling the latest changes…', progress: null })
        await gitUpdate(this.gitTools(ctx, dir), dir, url, app.branch, sourceTagPrefix(app.tagPrefix) ?? `${app.id}-src-v`)
      } else {
        ctx.set({ phase: 'downloading', label: 'Cloning the repository…', progress: null })
        await mkdir(dir, { recursive: true })
        ctx.log(`> git clone --depth 1 --branch ${app.branch} ${url}`)
        await this.assertAnswers(app, dir)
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
    const commit = planned ? { sha: planned } : await headCommit(app.repo, app.branch)
    const zip = await this.fetchFile(
      ctx,
      sourceArchiveUrl(app.repo, commit.sha),
      `${app.id}-${commit.sha.slice(0, 7)}.zip`,
      null,
      `Downloading ${app.branch} @ ${commit.sha.slice(0, 7)}`
    )
    await this.unpackSource(ctx, dir, zip, prev, undefined, run ? () => this.beforeChange(ctx, app, run, stagingDir(dir)) : undefined)
    return { version: commit.sha, method: 'archive' }
  }

  /**
   * Puts a downloaded source archive in the install folder: over the old files for an update, as the folder for a new
   * install. `before` runs directly before the installed files are changed and may refuse it.
   */
  private async unpackSource(ctx: JobContext, dir: string, zip: string, prev: InstalledInfo | null, installedZip?: string, before?: () => Promise<void>): Promise<void> {
    const staged = stagingDir(dir)
    await rm(staged, { recursive: true, force: true })
    ctx.set({ phase: 'extracting', label: 'Extracting…', progress: 0 })
    // A rollback: the files the installed version has and the chosen one lacks (added since) are found before anything is
    // changed. The installed archive stays unpacked until they are removed: a file is deleted only if it still equals its copy there.
    const old = `${staged}-installed`
    let stale: string[] = []
    try {
      await extractZip(zip, staged, (f) => ctx.set({ progress: f }))
      await flattenSingleFolder(staged)
      // As for a zip: a Cancel during extraction stops before the installed files are touched.
      await dropStagedIfCancelled(ctx.signal, staged)
      if (installedZip) {
        await rm(old, { recursive: true, force: true })
        await extractZip(installedZip, old)
        await flattenSingleFolder(old)
        stale = filesOnlyInInstalled(await listFiles(old), await listFiles(staged))
        await dropStagedIfCancelled(ctx.signal, staged)
      }
      ctx.set({ phase: 'installing', label: 'Copying files…', progress: null })
      if (prev) {
        // Keep what the app made in its folder (venv, models, outputs); replace the source files. Local edits to the app's
        // own files are overwritten, as in any update.
        if (before) await before()
        try {
          await overlay(staged, dir)
        } catch (e) {
          // Some files are new and some old. To git these would be local changes, and it would refuse every later update:
          // recorded as an archive install, the same update can simply be done again.
          if (prev.method !== 'archive') await this.o.store.setInstalled(ctx.appId, { ...prev, method: 'archive' }).catch(() => undefined)
          const { name } = this.app(ctx.appId)
          throw new Error(`Only some of ${name}'s files were replaced (${errorText(e)}). Do the same again before you use ${name}.`)
        }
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
    } catch (e) {
      await dropStagedOfFailure(staged, dir)
      throw e
    } finally {
      await rm(old, { recursive: true, force: true }).catch(() => undefined)
    }
    await dropFile(zip)
  }

  /** The commands of a git install, run in its folder with their output in the job's log. */
  private gitTools(ctx: Pick<JobContext, 'appId' | 'log' | 'signal'>, dir: string): GitTools {
    return {
      run: async (step) => {
        ctx.log(`> ${step.join(' ')}`)
        await this.assertAnswers(this.app(ctx.appId), dir)
        return runCommand(step, { cwd: dir, signal: ctx.signal, onLine: ctx.log })
      },
      // Only stdout: a warning on stderr (a config file git can't read) must not pass for "local changes".
      capture: (args) => capture('git', ['-C', dir, ...args], 30_000, undefined, true),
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
    if ((await capture('git', ['--version'])) && (await this.followsGit(prev))) {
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
    await dropFile(installedZip)
    return { version: picked.srcSha, method: 'archive' }
  }

  private async runSetupSteps(ctx: JobContext, app: CatalogApp, info: InstalledInfo): Promise<void> {
    if (app.install.kind !== 'source') return
    for (const step of app.install.setup) {
      ctx.set({ phase: 'setup', label: `${step.label}…`, progress: null })
      ctx.log(`> ${step.run.join(' ')}`)
      // Starting a program in a folder that does not answer would hold the whole launcher up.
      await this.assertAnswers(app, info.dir)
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
      await dropFile(zip)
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
    if (app.launch.icon && (await this.reach.look(join(info.dir, app.launch.icon), true)) === 'there') return join(info.dir, app.launch.icon)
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
          // The one from before is still there: kept on record, so the next update and Uninstall know of it.
          result[where] = info.shortcuts[where]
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
   * of the app's last one does nothing (and reports no error): it is a second Enter or a double-click. `background`: a
   * Send to from an app a coding agent is testing, so the app gets RULZ_BACKGROUND and opens minimized, without focus.
   */
  async launch(appId: string, fromJob = false, background = false): Promise<void> {
    await this.startApp(appId, fromJob, background)
  }

  /**
   * launch(), with what became of the start. `reopen`: the start of a job that updated the app and watches it itself, so an
   * early end with an error is that job's to tell while it runs.
   */
  private async startApp(appId: string, fromJob: boolean, background: boolean, reopen = false): Promise<OwnStart> {
    const start: OwnStart = { started: false, exit: null, early: null, over: !reopen }
    const app = this.app(appId)
    const first = this.o.store.getInstalled(appId)
    if (!first) throw new Error(`${app.name} isn't installed.`)
    // Its files may be half replaced or on their way to the Recycle Bin, and a running copy would stop the job.
    if (!fromJob && this.busy(appId)) throw new Error(`Wait for ${app.name} to finish installing, updating or uninstalling.`)
    if (this.held.has(appId)) throw new Error(`The launcher is restoring ${app.name}'s settings: start it again in a moment.`)
    if (first.needsSetup) throw new Error(`${app.name}'s setup didn't finish. Use Repair to run it again.`)
    const there = await this.reach.look(first.launchPath, true)
    if (there === 'silent') throw new Error(this.silentText(app, first.launchPath))
    if (there === 'gone') throw new Error(`${first.launchPath} is missing. Reinstall ${app.name}.`)
    // The look waited: what was checked above may have changed meanwhile (a job, a settings restore, an uninstall).
    if (!fromJob && this.busy(appId)) throw new Error(`Wait for ${app.name} to finish installing, updating or uninstalling.`)
    if (this.held.has(appId)) throw new Error(`The launcher is restoring ${app.name}'s settings: start it again in a moment.`)
    // The record read again: another one for the same program file (a label change, say) is fine, a different file is not.
    const info = this.o.store.getInstalled(appId)
    if (!info) throw new Error(`${app.name} isn't installed.`)
    if (info.launchPath !== first.launchPath || info.needsSetup) throw new Error(`${app.name} changed meanwhile. Try again.`)
    // From here to the start nothing waits, so two starts sent together can't both get through (see below).
    // A clock that never goes back: a corrected system time must not hold an app back.
    const now = performance.now()
    const last = this.startedAt.get(appId)
    if (last !== undefined && now - last < LAUNCH_REPEAT_MS) return start
    start.started = true
    const child = launchDetached(
      info.launchPath,
      info.launchArgs,
      info.dir,
      background
        ? { ...launchEnv(app, this.o.store.getSettings().launchOptions?.[appId]), RULZ_BACKGROUND: '1' }
        : launchEnv(app, this.o.store.getSettings().launchOptions?.[appId])
    )
    // Only now: a start that could not even be tried (it threw above) leaves an earlier notice as it was.
    const hadNotice = this.clearClosedEarly(appId)
    const gen = this.closedGen.get(appId)!
    const stops = this.stopGen.get(appId) ?? 0
    // From the check above to here nothing waits, so two starts sent together can't both get through.
    this.startedAt.set(appId, now)
    // Counted as running at once: an update checking in the moment before Windows reports the start must see it.
    this.running.set(appId, child)
    const forget = (): void => {
      if (this.running.get(appId) === child) this.running.delete(appId)
    }
    child.once('exit', (code) => {
      start.exit = { code }
      // A starter that hands the app over (a tray program) ends with 0 within moments: the app counts as running
      // until nothing runs from its folder. Marked before the old entry goes, so the badge doesn't flicker.
      const handedOver = code === 0 && performance.now() - now < HANDOFF_WITHIN_MS && !this.closing
      if (handedOver) this.follow(appId, info.dir)
      forget()
      this.changed()
      const ms = performance.now() - now
      if (code !== null && isEarlyFailure({ code, ms })) {
        const info = { code, seconds: Math.max(1, Math.round(ms / 1000)) }
        // Not waited for, and never a failure of anything: at worst there is no notice.
        const tell = (): void => void this.noteClosedEarly(appId, info, gen, stops, background).catch(() => undefined)
        if (start.over) tell()
        else start.early = tell
      }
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
      // The notice of an earlier start went when this one was tried: the card has to hear of it.
      if (hadNotice) this.changed()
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
    return start
  }

  // ---------- Send to (see sendTo.ts) ----------

  /** Why the app cannot be sent something of this kind now (a sentence for its page), or null when it can. */
  async receiveProblem(appId: string, kind: SendKind): Promise<string | null> {
    const app = this.app(appId)
    const info = this.o.store.getInstalled(appId)
    if (!info) return `${app.name} isn't installed. Install it, then send again.`
    if (this.busy(appId)) return `Wait for ${app.name} to finish installing, updating or uninstalling, then send again.`
    if (info.needsSetup) return `${app.name}'s setup didn't finish. Use Repair to run it again.`
    // Not existsSync or a plain stat: a drive that does not answer would stop the launcher or hold a file thread, and the
    // caller has a time limit. A look gives up after a few seconds.
    const there = await this.reach.look(info.launchPath, true)
    if (there === 'silent') return `The drive or network share with ${app.name} doesn't answer (${info.launchPath}). Connect it, then send again.`
    if (there === 'gone') return `${info.launchPath} is missing. Reinstall ${app.name}.`
    // Only a version that can receive has this file (a source install's version is a commit, which does not tell).
    let data: unknown = null
    if (app.receives) {
      try {
        data = JSON.parse(await readFile(join(info.dir, app.receives.file), 'utf8'))
      } catch {
        // Not there (an older version) or not readable.
      }
    }
    return receivesKind(data, kind) ? null : `Update ${app.name} first, then send again.`
  }

  /**
   * The launcher's own last start of the app: how long ago it was (ms), whether what it started still runs, and how long
   * another start would still be dropped as a repeat (see launch). All null, false and 0 without one.
   */
  ownStart(appId: string): { ago: number | null; alive: boolean; repeatLeft: number } {
    const last = this.startedAt.get(appId)
    const ago = last === undefined ? null : performance.now() - last
    return { ago, alive: this.isRunning(appId), repeatLeft: ago === null ? 0 : Math.max(0, LAUNCH_REPEAT_MS - ago) }
  }

  /**
   * Whether the app runs now, whoever started it: one look of its own at its folder (`found` is only kept while the
   * window shows). Null when that can't be told: the programs can't be listed, or the app was located by its .bat file,
   * whose programs are not known to be the app's.
   */
  async runsNow(appId: string): Promise<boolean | null> {
    return (await this.runsNowAll([appId])).get(appId) ?? null
  }

  /** The same for several apps with one look at the PC's programs, which takes a second or more. */
  async runsNowAll(appIds: readonly string[]): Promise<Map<string, boolean | null>> {
    const out = new Map<string, boolean | null>()
    const targets: RunTarget[] = []
    const real = await this.realPaths(this.installPaths())
    for (const id of appIds) {
      const target = this.running.has(id) ? null : this.targetOf(id, real)
      if (!target) out.set(id, this.running.has(id))
      else if (!targetUsable(target) || (!target.managed && !target.exe)) out.set(id, null)
      else targets.push(target)
    }
    if (!targets.length) return out
    const procs = await this.tools.list(targets.flatMap(targetDirs))
    const owned = procs && this.ownPrograms(procs, targets, real)
    // Once: from the real paths of every installed app.
    const installs = this.installs(real)
    for (const t of targets) {
      // Apps in one folder own no program by rule, so "owns none" says nothing there once something runs in it.
      const unclear = !procs || (foldersAround(t, installs).shared && procs.some((p) => targetDirs(t).some((d) => insideDir(p.path, d))))
      out.set(t.id, unclear ? null : (owned!.get(t.id)?.length ?? 0) > 0)
    }
    return out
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

  /** While Maintenance's Clean up moves folders or a settings restore writes files, every install, update, repair and removal is refused. */
  private locked: keyof typeof LOCKED_MESSAGES | null = null

  /** Takes the lock for one kind of work, or gives it back (never another's: whoever asks looks at busyFor first). */
  setLock(kind: keyof typeof LOCKED_MESSAGES, on: boolean): void {
    if (!this.locked || this.locked === kind) this.locked = on ? kind : null
  }

  /** Jobs run, or the other kind of work holds the lock. Its own lock doesn't count: the work asks again while it holds it. */
  busyFor(kind: keyof typeof LOCKED_MESSAGES): boolean {
    return this.hasActiveJobs() || (this.locked !== null && this.locked !== kind)
  }

  /** What Clean up or a settings restore is doing now, as a sentence; null when neither runs. */
  lockText(): string | null {
    return this.locked && LOCKED_MESSAGES[this.locked]
  }

  /** Apps whose settings are being restored: a start meanwhile would read half of them and write its own over the rest. */
  private held: ReadonlySet<string> = new Set()

  holdLaunch(appIds: readonly string[] | null): void {
    this.held = new Set(appIds ?? [])
  }

  /**
   * Clean up or a settings restore is at work, for this app or for all, or a Stop of this app is under way: no workflow may
   * start meanwhile (flow.ts). (A Stop is marked before it asks whether a workflow uses the app: one of the two sees the other.)
   */
  holdsWorkflows(appId: string): boolean {
    return this.locked !== null || this.held.has(appId) || this.stopRuns.has(appId)
  }

  /** True while this app is being installed, updated, repaired or removed, or about to be (the Maintenance page's Clean up waits for it). */
  isBusy(appId: string): boolean {
    return this.busy(appId)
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
      await this.assertNoWorkflow(appId)
      if (info.managed) await this.assertNotRunning(app, info, 'uninstall it')
      // The folders of the apps inside this one are looked at first, so that the check below, which has to be the last
      // thing before the start, can be made on the current records without waiting.
      const looks = info.managed ? await this.looksInside(app, info.dir) : new Map<InstalledInfo, Look>()
      this.unchanged(app, info)
      // Checked last, after the waiting: an app may have been located inside the folder meanwhile.
      if (info.managed) this.assertNothingInside(app, info.dir, 'uninstalling it recycles that folder and', looks)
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
          const uninstaller = join(info.dir, uninstallerFileName(app))
          if ((await this.reach.look(uninstaller, true)) === 'there') {
            ctx.set({ label: 'Running the uninstaller…' })
            ctx.log(`> ${basename(uninstaller)} /S /currentuser`)
            const code = await runSetupProgram([uninstaller, '/S', '/currentuser'], ctx)
            // Its leftovers are recycled below either way; the code says why Windows may still list the app.
            if (code !== 0) ctx.log(`Warning: the uninstaller exited with code ${code}.`)
            // NSIS uninstallers copy themselves to %TEMP% and return at once; wait for the files to go.
            await waitUntil(async () => (await this.reach.look(info.launchPath, true)) !== 'there', 60_000, ctx.signal)
          }
        }
        const folder = await this.reach.look(info.dir, true)
        if (folder === 'silent') {
          // Nothing can be moved from a drive that does not answer; the shortcuts and the record still go.
          ctx.log(`${info.dir} didn't answer (the drive or network share may be off), so its files stay there.`)
        } else if (folder === 'there') {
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
    const there = await this.reach.look(file, true)
    if (there === 'silent') throw new Error(this.silentText(app, file))
    if (there === 'gone') throw new Error(`${file} doesn't exist.`)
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
  private installs(realOf: RealOf): Install[] {
    const list: Install[] = []
    for (const app of CATALOG) {
      const dir = this.o.store.getInstalled(app.id)?.dir
      if (!dir) continue
      const real = realOf(dir)
      list.push({ id: app.id, dirs: real && real.toLowerCase() !== dir.toLowerCase() ? [dir, real] : [dir] })
    }
    return list
  }

  /** The paths whose real path the running-apps code needs: every installed app's folder and program file. */
  private installPaths(): string[] {
    const paths: string[] = []
    for (const app of CATALOG) {
      const info = this.o.store.getInstalled(app.id)
      if (!info?.dir) continue
      paths.push(info.dir)
      if (/\.exe$/i.test(info.launchPath)) paths.push(info.launchPath)
    }
    return paths
  }

  /**
   * The real paths of these (each asked once, together, through Reach: a path on a drive that does not answer is null after a
   * few seconds, and never freezes the launcher). The answer is a lookup, so the decisions made from it stay synchronous
   * and made on one set of answers. A path that was not asked for is null: what is not known is never trusted. Programs
   * the launcher might end or close are asked about again each time, right before they are acted on.
   */
  private async realPaths(paths: Iterable<string>): Promise<RealOf> {
    const got = new Map<string, string | null>()
    await Promise.all(
      [...new Set(paths)].map(async (p) => {
        got.set(p, await Promise.resolve(this.tools.realpath(p)).then((r) => r ?? null, () => null))
      })
    )
    return (p) => got.get(p) ?? null
  }

  /**
   * The installed apps that can be looked for among the running programs. A launcher-installed app is found by its
   * folder, which must lie at least two levels below a drive; an install made outside the launcher only by its own
   * program file (an .exe) and what that started inside its folder.
   */
  private runTargets(real: RealOf): RunTarget[] {
    const list: RunTarget[] = []
    for (const app of CATALOG) {
      const t = this.targetOf(app.id, real)
      if (t && targetUsable(t)) list.push(t)
    }
    return list
  }

  private targetOf(id: string, realOf: RealOf): RunTarget | null {
    const info = this.o.store.getInstalled(id)
    if (!info?.dir) return null
    const exe = /\.exe$/i.test(info.launchPath) ? info.launchPath : null
    const real = realOf(info.dir)
    const realExe = exe ? realOf(exe) : null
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
    if (changed) this.tools.keep?.(on && !this.closing)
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
      // The files of the installed apps are looked at alongside, not waited for: a drive that does not answer must not
      // hold up what the other apps are doing.
      void this.lookAtInstalls()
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
  private ownPrograms(procs: ProcInfo[], targets: RunTarget[], real: RealOf): Map<string, ProcInfo[]> {
    return assignProcesses(this.withoutSelf(procs), targets, this.installs(real))
  }

  /**
   * The ports a browser app's tray may hold its mutex on: every --port of a rulz_tray.py command line among its
   * programs, its saved port setting, the default. Only a mutex that opens makes one of them the app's.
   */
  private async trayPorts(app: CatalogApp, procs: ProcInfo[], extra: number[] = []): Promise<number[]> {
    const web = app.webui!
    const saved = web.settingsDir ? portFromSettings(await this.tools.readSettings(web.settingsDir)) : null
    const ports = trayPortCandidates(
      procs.map((p) => p.cmd),
      saved,
      web.port
    )
    for (const p of extra) if (!ports.includes(p)) ports.push(p)
    return ports
  }

  /**
   * The tray of a browser app, looked for on its candidate ports in one run: the first port whose mutex opens, and
   * whether its quit event is there (`ready`) or not (`old`). `none`: no candidate's mutex opens. `error`: it could
   * not be told (and none was found). `extra`: ports looked at as well (see knownTrayPorts).
   */
  private async findTray(app: CatalogApp, procs: ProcInfo[], extra: number[] = []): Promise<{ port: number; state: 'ready' | 'old' } | 'none' | 'error'> {
    const ports = await this.trayPorts(app, procs, extra)
    const states = await this.tools.trays(ports.map((p) => trayNames(app.webui!.trayName, p)))
    if (!states) return 'error'
    const i = states.findIndex(trayPresent)
    if (i >= 0) return { port: ports[i], state: states[i] as 'ready' | 'old' }
    return states.includes('error') ? 'error' : 'none'
  }

  /** What the last look found of an app, as long as it is for the install that is there now. */
  private foundNow(id: string): FoundApp | null {
    const f = this.found.get(id)
    return f && f.dir === this.o.store.getInstalled(id)?.dir ? f : null
  }

  /**
   * One look at what runs from the apps' folders. A running browser app also has its tray looked for (one PowerShell run
   * for all of them) and, where the tray's mutex opens, its status page asked (GET /_rulz/status, never /): that page
   * answering 200 with a JSON object makes Open in browser show. Resolves true when a Stop ended meanwhile: what the
   * look saw of that app is dropped, and the caller looks again.
   */
  private async lookForRunning(): Promise<boolean> {
    const startedAt = performance.now()
    const gens = new Map(this.stopGen)
    const real = await this.realPaths(this.installPaths())
    const targets = this.runTargets(real)
    const next = new Map<string, FoundApp>()
    if (targets.length) {
      const procs = await this.tools.list(targets.flatMap(targetDirs))
      if (!procs) {
        // A list that can't be read says nothing about what runs (what was known stays), but its page addresses are
        // not to be trusted any more. Nor is what the trays' probes found.
        this.trayMemo.clear()
        let cleared = false
        for (const [id, f] of this.found) {
          if (!f.browserUrl) continue
          this.found.set(id, { ...f, browserUrl: null })
          cleared = true
        }
        if (cleared) this.changed()
        return false
      }
      const owned = this.ownPrograms(procs, targets, real)
      // An app that is not running any more has nothing to remember.
      for (const id of [...this.trayMemo.keys()]) if (!owned.has(id)) this.trayMemo.delete(id)
      const asks: { id: string; port: number; names: TrayNames }[] = []
      // Apps whose tray was found at an earlier look and whose programs, install and ports are still the same: no probe.
      const remembered = new Map<string, TrayMemo>()
      const keys = new Map<string, { programs: string | null; dir: string; ports: number[] }>()
      for (const [id, list] of owned) {
        const dir = this.o.store.getInstalled(id)?.dir ?? ''
        next.set(id, { browserUrl: null, port: null, dir })
        const app = findApp(id)
        if (!app?.webui) continue
        const ports = await this.trayPorts(app, list)
        const programs = programsKey(list)
        keys.set(id, { programs, dir, ports })
        const memo = this.trayMemo.get(id)
        if (memo && programs !== null && memo.programs === programs && memo.dir === dir && sameList(memo.ports, ports) && performance.now() - memo.at < TRAY_MEMO_MS) {
          remembered.set(id, memo)
          continue
        }
        for (const port of ports) asks.push({ id, port, names: trayNames(app.webui.trayName, port) })
      }
      const states = asks.length ? await this.tools.trays(asks.map((a) => a.names)) : []
      const probedAt = performance.now()
      await Promise.all(
        [...next].map(async ([id, found]) => {
          const memo = remembered.get(id)
          const i = memo ? -1 : asks.findIndex((a, k) => a.id === id && trayPresent(states?.[k]))
          if (!memo && i < 0) {
            // A probe that failed or found no tray is never remembered.
            this.trayMemo.delete(id)
            return
          }
          const port = memo ? memo.port : asks[i].port
          found.port = port
          const answer = await this.tools.status(port)
          this.o.onStatus?.(id, port, answer)
          if (statusPageAnswers(answer)) {
            found.browserUrl = browserUrl(port)
            const key = keys.get(id)
            if (!memo && key?.programs != null) this.trayMemo.set(id, { ...key, programs: key.programs, port, at: probedAt })
          } else {
            // The page does not answer: the next look probes again.
            this.trayMemo.delete(id)
          }
        })
      )
    } else {
      this.trayMemo.clear()
    }
    this.pollStartedAt = startedAt
    // An app stopped since this look began: the look saw it as it was.
    let overtaken = false
    for (const [id, gen] of this.stopGen) {
      if (gen === (gens.get(id) ?? 0)) continue
      overtaken = true
      next.delete(id)
      this.trayMemo.delete(id)
    }
    // Seen running by a look made since the app was told as closed: the notice is over for good.
    for (const id of next.keys()) {
      const notice = this.closedEarly.get(id)
      if (notice && startedAt >= notice.at) this.clearClosedEarly(id)
    }
    const same =
      next.size === this.found.size &&
      [...next].every(([id, f]) => this.found.get(id)?.browserUrl === f.browserUrl && this.found.get(id)?.dir === f.dir)
    this.found = next
    if (!same) this.changed()
    return overtaken
  }

  /**
   * The page of a running browser app, in the user's browser. Shown when its tray's mutex opened and its status page
   * answered at the last look; both are checked again now, and only http://127.0.0.1:<port>/ is opened.
   */
  async openInBrowser(appId: string): Promise<void> {
    const app = this.app(appId)
    const f = this.foundNow(appId)
    if (!app.webui || !f?.browserUrl || f.port === null) throw new Error(`${app.name}'s page isn't answering.`)
    const port = f.port
    const [state] = (await this.tools.trays([trayNames(app.webui.trayName, port)])) ?? ['error' as const]
    if (!trayPresent(state) || !statusPageAnswers(await this.tools.status(port))) {
      throw new Error(`${app.name}'s page isn't answering any more.`)
    }
    await shell.openExternal(browserUrl(port))
  }

  /** The installed window app as a Stop sees it, or the plain reason it can't be stopped from here. */
  private async stopTarget(app: CatalogApp): Promise<RunTarget> {
    const real = await this.realPaths(this.installPaths())
    const t = this.targetOf(app.id, real)
    if (!t) throw new Error(`${app.name} isn't installed.`)
    if (!targetUsable(t)) {
      throw new Error(`${app.name}'s folder is a whole drive or sits directly on one, so its programs can't be told from the rest. Close it yourself.`)
    }
    if (!t.managed && !t.exe) {
      throw new Error(`${app.name} was added by hand and starts from a batch file, so its programs can't be told from the rest. Close it yourself.`)
    }
    if (!t.canonical) throw new Error(`Can't tell where ${app.name}'s folder really is, so its programs can't be told from the rest. Close it yourself.`)
    if (foldersAround(t, this.installs(real)).shared) {
      throw new Error(`${app.name} shares its folder with another app (shared folder), so their programs can't be told apart. Close it yourself.`)
    }
    return t
  }

  /**
   * How a window app's programs are picked, and whether a Force stop is possible. An app that is its own .exe (by the
   * catalog's launch target) is exactly the processes of its install's launch program file, compared by real path; any
   * other app (a .bat, pythonw.exe) only by owning a window in its folder, which allows a polite close and nothing more.
   * An install made by hand never gets a Force stop.
   */
  private windowMode(app: CatalogApp, real: RealOf): { match: ((p: ProcInfo) => boolean) | null; force: boolean } {
    const info = this.o.store.getInstalled(app.id)
    const cls = windowStopClass(app, !!info?.managed)
    const launch = info?.launchPath ?? ''
    if (!cls.exe || !/\.exe$/i.test(launch)) return { match: null, force: false }
    const realExe = real(launch)
    const match = (p: ProcInfo): boolean => {
      const rp = real(p.path)
      return !!realExe && !!rp && sameFile(rp, realExe)
    }
    return { match, force: cls.force }
  }

  /**
   * The programs of the app, looked at now (with their windows): `own` as the Running dot counts them, and `raw`,
   * everything the listing found in the apps' folders (a program is "still running" when its exact identity is in it,
   * whoever it belongs to now). Throws when the programs can't be listed.
   */
  private async programsOf(app: CatalogApp, target: RunTarget): Promise<{ own: ProcInfo[]; raw: ProcInfo[] }> {
    const real = await this.realPaths(this.installPaths())
    const targets = this.runTargets(real)
    if (!targets.some((t) => t.id === app.id)) targets.push(target)
    const procs = await this.tools.list(targets.flatMap(targetDirs), true)
    if (!procs) throw new Error("Couldn't read which programs are running. Try again in a moment.")
    const own = assignProcesses(this.withoutSelf(procs), targets, this.installs(real)).get(app.id) ?? []
    return { own, raw: procs }
  }

  /** The real paths of the installed apps' own files and of these programs. */
  private realFor(programs: ProcInfo[]): Promise<RealOf> {
    return this.realPaths([...this.installPaths(), ...programs.map((p) => p.path)])
  }

  /** A browser app's programs, only to show them and to read its tray's --port: null when they can't be listed. */
  private async browserPrograms(app: CatalogApp): Promise<ProcInfo[] | null> {
    const real = await this.realPaths(this.installPaths())
    const t = this.targetOf(app.id, real)
    if (!t || !targetUsable(t)) return []
    const targets = this.runTargets(real)
    if (!targets.some((x) => x.id === app.id)) targets.push(t)
    const procs = await this.tools.list(targets.flatMap(targetDirs)).catch(() => null)
    return procs ? (this.ownPrograms(procs, targets, real).get(app.id) ?? []) : null
  }

  /**
   * The ports a browser app's tray is known to be on: those of its open Stop questions, of a stop still being checked,
   * and of the last look. They are always looked at too, so a listing that fails can't hide the tray.
   */
  private knownTrayPorts(appId: string): number[] {
    const ports: number[] = []
    for (const r of this.confirms.get(appId)?.values() ?? []) if (r.kind === 'browser' && r.port !== null) ports.push(r.port)
    const p = this.pending.get(appId)
    if (p?.kind === 'browser') ports.push(p.port)
    const f = this.foundNow(appId)
    if (f?.port != null) ports.push(f.port)
    return ports
  }

  /**
   * The Stop question of a browser app: its tray (`state`) and the port it was found on. Whether a job runs is only
   * information: the tray asks the user itself before it ends one. Throws when it can't be told whether the tray runs.
   */
  private async describeBrowser(app: CatalogApp): Promise<{ info: StopInfo; port: number | null }> {
    const own = await this.browserPrograms(app)
    const tray = await this.findTray(app, own ?? [], this.knownTrayPorts(app.id))
    // Without a listing the tray's --port is not known: "not found" could be a tray on another port.
    if (tray === 'error' || (tray === 'none' && own === null)) {
      throw new Error(`Couldn't check whether ${app.name} runs under its tray icon. Try again in a moment.`)
    }
    const base: StopInfo = {
      kind: 'browser',
      programs: programNames(own ?? []),
      others: [],
      busy: null,
      statusUnknown: false,
      canClose: false,
      canForce: false,
      confirmId: null
    }
    if (tray === 'none') return { info: { ...base, tray: 'none' }, port: null }
    if (tray.state === 'old') return { info: { ...base, tray: 'old' }, port: tray.port }
    const said = busyFromStatus(await this.tools.status(tray.port))
    return { info: { ...base, tray: 'ready', busy: said.busy, statusUnknown: said.unknown }, port: tray.port }
  }

  /** The question of a browser app as it is asked: a tray that can be asked to quit gets a record of its own. */
  private askBrowser(appId: string, d: { info: StopInfo; port: number | null }, reopen = false): StopInfo {
    if (d.info.tray !== 'ready' || d.port === null) return d.info
    return { ...d.info, confirmId: this.remember(appId, { kind: 'browser', ids: [], port: d.port, closeTried: false, reopen }) }
  }

  /** The Stop question of a window app, with its plan. */
  private async describeWindow(app: CatalogApp): Promise<{ info: StopInfo; plan: WindowPlan; target: RunTarget; own: ProcInfo[]; raw: ProcInfo[] }> {
    const target = await this.stopTarget(app)
    const { own, raw } = await this.programsOf(app, target)
    // The programs' real paths are asked after the listing, for these programs.
    const mode = this.windowMode(app, await this.realFor(own))
    const plan = windowPlan(own, mode.match)
    const info: StopInfo = {
      kind: 'window',
      programs: programNames(plan.targets),
      others: programNames(plan.others),
      busy: null,
      statusUnknown: false,
      canClose: plan.canClose,
      canForce: mode.force,
      confirmId: null
    }
    return { info, plan, target, own, raw }
  }

  /** The question of a window app as it is asked: with programs to stop, it gets a record of its own. */
  private askWindow(appId: string, d: { info: StopInfo; plan: WindowPlan }, reopen = false): StopInfo {
    if (!d.plan.targets.length) return d.info
    return { ...d.info, confirmId: this.remember(appId, { kind: 'window', ids: d.plan.targets, port: null, closeTried: false, reopen }) }
  }

  /** Keeps the record of a question just asked (the app's expired ones are dropped) and returns its id. */
  private remember(appId: string, rec: Omit<ConfirmRecord, 'id' | 'at'>): string {
    const now = performance.now()
    const list = this.confirms.get(appId) ?? new Map<string, ConfirmRecord>()
    for (const [id, r] of list) if (now - r.at > CONFIRM_TTL_MS || now < r.at) list.delete(id)
    const id = randomUUID()
    list.set(id, { ...rec, id, at: now })
    this.confirms.set(appId, list)
    return id
  }

  private recordOf(appId: string, id: string | null): ConfirmRecord | undefined {
    return id ? this.confirms.get(appId)?.get(id) : undefined
  }

  private forget(appId: string, id: string | null): void {
    if (!id) return
    const list = this.confirms.get(appId)
    list?.delete(id)
    if (list && !list.size) this.confirms.delete(appId)
  }

  /** What the Stop question needs: what runs, and for a browser app its tray and whether a job runs. */
  async stopInfo(appId: string): Promise<StopInfo> {
    const app = this.app(appId)
    // (said at once: the stop itself is refused below as well)
    await this.assertNoWorkflow(appId)
    if (stopKind(app) === 'browser') return this.askBrowser(appId, await this.describeBrowser(app))
    return this.askWindow(appId, await this.describeWindow(app))
  }

  /**
   * Stops the app, only on the strength of the Stop question `confirmId` (see StopInfo), answered in the last two minutes
   * (see checkConfirm); otherwise the result carries `needsConfirm` with the facts, and a new id, to ask again. One stop
   * of an app at a time.
   *
   * A browser app's own tray is asked to quit through its one quit event (it checks whether a job runs and asks the user
   * itself), then waited for up to TRAY_WAIT_MS: it has stopped when its mutex no longer opens. The launcher ends nothing
   * of a browser app.
   *
   * A window app is asked to close, as its close button does, through its targets (see windowMode) and waited for up to
   * CLOSE_WAIT_MS in all. `force` (only for a launcher-installed app that is its own .exe, after a clean close was tried)
   * ends the processes of exactly that program file. Every program is acted on by identity (id, program file and start
   * time, checked on the process itself), and only if its real file lies inside the app's real folder. The app's other
   * programs are never acted on; those still running are named.
   */
  async stop(appId: string, force = false, confirmId: string | null = null): Promise<StopResult> {
    const app = this.app(appId)
    const earlier = this.stopRuns.get(appId)
    // Registered below in this same turn (before anything waits): holdsWorkflows must see a Stop that has begun.
    const run = (earlier ? earlier.catch(() => undefined) : Promise.resolve())
      // A window app that can't be stopped from here says why first (this waits for the real paths of its folder).
      .then(() => (stopKind(app) === 'window' ? this.stopTarget(app).then(() => undefined) : undefined))
      // A workflow's step runs the app's own programs: they are never stopped from here. Asked right before the stop.
      .then(() => this.assertNoWorkflow(appId))
      .then(() => this.stopNow(app, force, confirmId))
    const tail = run.catch(() => undefined).finally(() => {
      if (this.stopRuns.get(appId) === tail) this.stopRuns.delete(appId)
    })
    this.stopRuns.set(appId, tail)
    this.dismissClosedEarly(appId)
    return run
  }

  private stopNow(app: CatalogApp, force: boolean, confirmId: string | null): Promise<StopResult> {
    return stopKind(app) === 'browser' ? this.stopBrowser(app, confirmId) : this.stopWindow(app, force, confirmId)
  }

  private async stopBrowser(app: CatalogApp, confirmId: string | null): Promise<StopResult> {
    const none: StopResult = { stopped: true, remaining: [], canForce: false, leftRunning: [] }
    const rec = this.recordOf(app.id, confirmId)
    const ok =
      !!rec &&
      rec.kind === 'browser' &&
      rec.port !== null &&
      checkConfirm(rec, performance.now(), { kind: 'browser', targets: [], port: rec.port, force: false, canClose: false }) === 'ok'
    if (!rec || !ok || rec.port === null) {
      this.forget(app.id, rec?.id ?? null)
      const d = await this.describeBrowser(app)
      if (d.info.tray === 'old') return { ...none, stopped: false, oldTray: true }
      return { ...none, stopped: false, needsConfirm: this.askBrowser(app.id, d) }
    }
    // The tray the question was about, on its port, looked at directly (not through a listing).
    const port = rec.port
    const names = trayNames(app.webui!.trayName, port)
    const [state] = (await this.tools.trays([names])) ?? ['error' as const]
    // Nothing was asked of it yet: the question stays good for another try.
    if (state === 'error') throw new Error(`Couldn't check whether ${app.name} runs under its tray icon. Try again in a moment.`)
    this.forget(app.id, rec.id)
    if (state === 'old') return { ...none, stopped: false, oldTray: true }
    if (state === 'gone') {
      // The tray asked about has ended since the question. One on another port now is another tray: a new question.
      const d = await this.describeBrowser(app).catch(() => null)
      // A failed look can't tell whether a tray runs on another port now: never report stopped from it.
      if (!d) throw new Error(`Couldn't check whether ${app.name} still runs. Try again in a moment.`)
      if (d.info.tray !== 'none') return { ...none, stopped: false, needsConfirm: this.askBrowser(app.id, d) }
      this.afterStop(app.id, 0)
      return none
    }
    const sent = await this.tools.signal(names.mutex, names.quitAsk)
    if (sent === 'old') return { ...none, stopped: false, oldTray: true }
    if (sent === 'gone') {
      this.afterStop(app.id, 0)
      return none
    }
    if (sent === 'error') return this.trayUnknown(app.id, port)
    return this.trayOutcome(app, port, await this.waitForTray(names))
  }

  /** Looks at the tray's mutex every TRAY_POLL_MS until it no longer opens or TRAY_WAIT_MS have passed; the last state seen. */
  private async waitForTray(names: TrayNames): Promise<TrayState> {
    const deadline = performance.now() + TRAY_WAIT_MS
    let state: TrayState = 'error'
    for (;;) {
      await this.tools.sleep(Math.max(0, Math.min(TRAY_POLL_MS, deadline - performance.now())))
      state = (await this.tools.trays([names]))?.[0] ?? 'error'
      if (state === 'gone' || performance.now() >= deadline) return state
    }
  }

  /**
   * The result from what a successful look at the tray's mutex on `port` says now: gone (stopped), there (still
   * stopping, or waiting for an answer on its own question: Check again) or not known (Check again).
   */
  private trayOutcome(app: CatalogApp, port: number, state: TrayState): StopResult {
    if (state === 'gone') {
      this.pending.delete(app.id)
      this.afterStop(app.id, 0)
      return { stopped: true, remaining: [], canForce: false, leftRunning: [] }
    }
    if (state === 'error') return this.trayUnknown(app.id, port)
    this.pending.set(app.id, { kind: 'browser', port })
    this.afterStop(app.id, null)
    return { stopped: false, remaining: [], canForce: false, leftRunning: [], stillStopping: true }
  }

  private trayUnknown(appId: string, port: number): StopResult {
    this.pending.set(appId, { kind: 'browser', port })
    this.afterStop(appId, null)
    return { stopped: false, remaining: [], canForce: false, leftRunning: [], unknown: true }
  }

  private async stopWindow(app: CatalogApp, force: boolean, confirmId: string | null): Promise<StopResult> {
    const none: StopResult = { stopped: true, remaining: [], canForce: false, leftRunning: [] }
    // Whether a Force stop is possible does not depend on any real path.
    const canForce = this.windowMode(app, NO_REAL).force
    if (force && !canForce) throw new Error(`${app.name} can't be forced to stop from here. Close it yourself.`)
    const d = await this.describeWindow(app)
    const { plan, target } = d
    const rec = this.recordOf(app.id, confirmId)
    if (!plan.targets.length) {
      this.forget(app.id, rec?.id ?? null)
      if (!d.own.length) {
        this.afterStop(app.id, 0)
        return none
      }
      // Programs of the app run, but none can be asked: nothing is done.
      return { ...none, stopped: false, leftRunning: programNames(plan.others) }
    }
    const verdict = checkConfirm(rec, performance.now(), { kind: 'window', targets: plan.targets, port: null, force, canClose: plan.canClose })
    if (verdict !== 'ok' || !rec) {
      this.forget(app.id, rec?.id ?? null)
      return { ...none, stopped: false, needsConfirm: this.askWindow(app.id, d) }
    }
    // No window to ask: there is no clean close; Force stop is the way where it is possible.
    if (!force && !plan.canClose) return { ...none, stopped: false, remaining: programNames(plan.targets), canForce }

    // Only programs whose real file lies inside the app's real folder are acted on; the others are left alone and named.
    // A program whose real path is not known (null: it can't be resolved, or its drive did not answer) is never acted on.
    // The real paths are asked right before each use, never kept from an earlier question: a program that was replaced by
    // a link to another place since must not be taken for the one that was listed.
    const real = target.canonical!
    const insideOf =
      (r: RealOf) =>
      (p: ProcInfo): boolean => {
        // The app's folder too: a link that points elsewhere by now, or can't be resolved, makes nothing of it certain.
        const folder = r(target.dir)
        const rp = r(p.path)
        return !!folder && sameFile(folder, real) && !!rp && insideDir(rp, real)
      }
    const folderAnd = (programs: ProcInfo[]): Promise<RealOf> => this.realPaths([target.dir, ...programs.map((p) => p.path)])
    let inRoot = insideOf(await folderAnd(plan.targets))
    const refused = plan.targets.filter((p) => !inRoot(p))
    const items = (list: ProcInfo[], how: ActMode): ActItem[] =>
      list.filter(inRoot).map((p) => ({ pid: p.pid, path: p.path, created: p.created, mode: how }))
    const skipped = new Set<string>(programNames(refused))
    const acted = async (list: ProcInfo[], how: ActMode): Promise<void> => {
      // Asked again now; from here to the act call nothing waits.
      inRoot = insideOf(await folderAnd(list))
      const sent = items(list, how)
      const outcomes = (await this.tools.act(sent)) ?? sent.map((i) => ({ pid: i.pid, status: 'error' as const }))
      for (const o of outcomes) {
        const p = list.find((x) => x.pid === o.pid)
        if (p && leftAlone(o.status) && !(how === 'close' && o.status === 'nowindow')) skipped.add(programNames([p])[0])
      }
    }
    const look = async (): Promise<{ own: ProcInfo[]; raw: ProcInfo[] } | null> => this.programsOf(app, target).catch(() => null)
    // Whether a planned program that lies inside the folder is still in a listing (its real path asked again each time).
    const stillInside = async (raw: ProcInfo[]): Promise<boolean> => {
      const left = remainingOf(plan.targets, raw)
      inRoot = insideOf(await folderAnd(left))
      return left.some(inRoot)
    }
    const owners = plan.targets.filter((p) => p.window)
    let last: { own: ProcInfo[]; raw: ProcInfo[] } | null = null
    if (!force) {
      // Nothing to ask (every window owner resolves outside the folder).
      if (!items(owners, 'close').length) {
        return { ...none, stopped: false, remaining: programNames(plan.targets), canForce, skipped: [...skipped] }
      }
      // One deadline for the whole clean close: the request, the waiting and the listings.
      const deadline = performance.now() + CLOSE_WAIT_MS
      rec.closeTried = true
      await acted(owners, 'close')
      for (;;) {
        const wait = Math.min(1000, deadline - performance.now())
        if (wait > 0) await this.sleepWhileAlive(d.own, wait)
        last = await look()
        if (!last || !(await stillInside(last.raw)) || performance.now() >= deadline) break
      }
    } else {
      await acted(plan.targets, 'kill')
      // Programs take a moment to go: looked at up to three times.
      for (let n = 0; n < 3; n++) {
        await this.tools.sleep(n === 0 ? 300 : 1000)
        last = await look()
        if (!last || !(await stillInside(last.raw))) break
      }
    }
    const pending: WindowPending = {
      kind: 'window',
      targets: plan.targets,
      refused,
      tried: rec.closeTried,
      skipped: [...skipped],
      confirmId: rec.id
    }
    if (!last) {
      // Not known whether they closed: the app stays shown as running, and the planned programs are kept to check again.
      this.pending.set(app.id, pending)
      this.afterStop(app.id, null)
      return { stopped: false, remaining: [], canForce: false, leftRunning: [], unknown: true, ...(skipped.size ? { skipped: [...skipped] } : {}) }
    }
    return this.windowOutcome(app, pending, last)
  }

  /**
   * Waits up to `ms`, less when none of the programs' ids is in use any more. All of the app's programs, not only the ones
   * asked to close: a helper that ends a little later must not be in the listing that follows. That listing decides; this
   * only says when to make it.
   */
  private async sleepWhileAlive(programs: ProcInfo[], ms: number): Promise<void> {
    const alive = this.tools.alive
    if (!alive) return this.tools.sleep(ms)
    for (let left = ms; left > 0 && programs.some((p) => alive(p.pid)); left -= CLOSE_POLL_MS) {
      await this.tools.sleep(Math.min(CLOSE_POLL_MS, left))
    }
  }

  /**
   * The result of a window app's stop from a listing made after it: the same for the stop itself and for Check again.
   * Something the app now runs that the plan did not hold, of the kind the stop works on, means it started again. The
   * stop's own question record is kept up to date (for a Force stop that follows), or dropped when it is over.
   */
  private async windowOutcome(app: CatalogApp, p: WindowPending, last: { own: ProcInfo[]; raw: ProcInfo[] }): Promise<StopResult> {
    // The real paths come first; everything after is decided on them without waiting.
    const mode = this.windowMode(app, await this.realFor(last.own))
    this.pending.delete(app.id)
    this.afterStop(app.id, last.own.length)
    const now = windowPlan(last.own, mode.match)
    const fresh = newcomers(now.targets, p.targets)
    const left = remainingOf(p.targets, last.raw)
    const freshIds = new Set(fresh.map((x) => x.pid))
    const leftRunning = programNames(now.others.filter((x) => !freshIds.has(x.pid)))
    const skipped = p.skipped.length ? { skipped: p.skipped } : {}
    if (fresh.length) {
      this.forget(app.id, p.confirmId)
      return { stopped: false, remaining: programNames(fresh), canForce: false, leftRunning, restarted: true, ...skipped }
    }
    const stopped = left.length === 0
    if (stopped) this.forget(app.id, p.confirmId)
    else if (p.confirmId) {
      const list = this.confirms.get(app.id) ?? new Map<string, ConfirmRecord>()
      list.set(p.confirmId, { id: p.confirmId, at: performance.now(), kind: 'window', ids: left, port: null, closeTried: p.tried })
      this.confirms.set(app.id, list)
    }
    return {
      stopped,
      remaining: programNames(left),
      // A Force stop is of use only when a program is left that may be acted on, after a clean close was tried.
      canForce: mode.force && p.tried && !stopped && !!p.confirmId && left.some((x) => !p.refused.some((r) => sameProcess(r, x))),
      leftRunning,
      ...skipped
    }
  }

  /**
   * Looks again after a stop whose outcome was not known, or that was still going (or, without one, at what runs now):
   * for a browser app whether its tray's mutex still opens on the port it was asked on, for a window app whether the
   * planned programs still run, with the same restarted check as the stop itself. Never says stopped from a look that
   * failed.
   */
  async stopCheck(appId: string): Promise<StopResult> {
    const app = this.app(appId)
    const unknown: StopResult = { stopped: false, remaining: [], canForce: false, leftRunning: [], unknown: true }
    const pending = this.pending.get(appId)
    if (stopKind(app) === 'browser') {
      if (pending?.kind === 'browser') {
        const [state] = (await this.tools.trays([trayNames(app.webui!.trayName, pending.port)])) ?? ['error' as const]
        return this.trayOutcome(app, pending.port, state)
      }
      const own = await this.browserPrograms(app)
      const tray = await this.findTray(app, own ?? [], this.knownTrayPorts(appId))
      if (tray === 'error' || (tray === 'none' && own === null)) return unknown
      if (tray === 'none') {
        this.afterStop(appId, 0)
        return { stopped: true, remaining: [], canForce: false, leftRunning: [] }
      }
      return this.trayOutcome(app, tray.port, tray.state)
    }
    const target = await this.stopTarget(app)
    let last: { own: ProcInfo[]; raw: ProcInfo[] }
    try {
      last = await this.programsOf(app, target)
    } catch {
      // Still not possible to look: still not known.
      return unknown
    }
    const planned: WindowPending =
      pending?.kind === 'window'
        ? pending
        : { kind: 'window', targets: windowPlan(last.own, this.windowMode(app, await this.realFor(last.own)).match).targets, refused: [], tried: false, skipped: [], confirmId: null }
    return this.windowOutcome(app, planned, last)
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
