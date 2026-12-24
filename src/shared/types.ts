// ---------- Catalog (what the launcher knows about each app) ----------

export type RequirementId = 'python' | 'ffmpeg' | 'git' | 'nvidia' | 'dotnet-fx'

/** A command run in the install folder. A .bat/.cmd runs through cmd.exe; a relative path resolves in the folder. */
export interface SetupStep {
  label: string
  run: string[]
}

/** How an app is installed. Asset patterns are regular expressions matched against release asset names. */
export type InstallSpec =
  /** A portable zip attached to the latest GitHub release. */
  | { kind: 'zip'; asset: string }
  /**
   * An NSIS setup .exe attached to the latest GitHub release, run silently. `formerNames` are the names its setup used
   * before a rename (for the installed-apps entry and the shortcuts): an older install, or an older version picked in
   * "Other versions", still carries them.
   */
  | { kind: 'installer'; asset: string; uninstallName: string; shortcutName: string; formerNames?: string[] }
  /** The repository itself (git clone, or the source archive without git), then the setup steps. */
  | { kind: 'source'; setup: SetupStep[] }

export interface LaunchSpec {
  /** Program to start, relative to the install folder. */
  target: string
  args?: string[]
  /** Icon for shortcuts, relative to the install folder. Defaults to the target's own icon (or the catalog icon). */
  icon?: string
  /** Switches on the app's page that change how the Launch button starts it. Shortcuts don't use them. */
  options?: LaunchOption[]
}

/** A launch switch: while it's on, the Launch button starts the app with these environment variables. */
export interface LaunchOption {
  id: string
  label: string
  hint?: string
  env: Record<string, string>
}

/** An optional download added to the install folder, e.g. a llama.cpp build. */
export interface ExtraComponent {
  id: string
  label: string
  description: string
  sizeHint?: string
  default: boolean
  /** The newest release of this repository (pre-releases included) that has every asset. */
  repo: string
  assets: string[]
  /** Folder (relative to the install folder) the zips are extracted into. */
  dest: string
}

export interface RequirementRef {
  id: RequirementId
  optional?: boolean
  note?: string
  /** The oldest version the app works with ("3.11"), when it needs more than the check itself asks for. Python only. */
  minVersion?: string
  /** The folder of the app's Python environment, when its setup keeps one that is there: an update then uses that Python. */
  keepsVenv?: string
  /** The app's setup also finds a Python through the `py` launcher, not only the one on PATH. */
  viaPy?: boolean
}

/** Another app of the suite that this app works together with: one row of the "Works with" box on this app's page. */
export interface WorksWith {
  /** The other app's catalog id. */
  id: string
  /** The row's one line: what the other app does together with this one. */
  why: string
  /** This app cannot do its job without the other one. */
  needed?: boolean
}

/** What "Send to" hands from one app to another (docs/send-to-contract.md). */
export type SendKind = 'folder' | 'pictures' | 'lora'

export interface CatalogApp {
  id: string
  name: string
  tagline: string
  description: string
  category: string
  /** GitHub "owner/name" (the suite repository), or null while the app is not published. */
  repo: string | null
  /** The app's folder in the repository, e.g. apps/RulzTrainer. */
  path: string
  /** Its release tags are this plus the version, e.g. image-organizer-v1.2.0. */
  tagPrefix: string
  /** The branch a source install clones: its folder split out to the branch root (app/<id>). Otherwise main. */
  branch: string
  install: InstallSpec
  launch: LaunchSpec
  requirements: RequirementRef[]
  components?: ExtraComponent[]
  /** Folder created under the install root. */
  folderName: string
  /** Program paths of an install made outside the launcher (environment variables allowed). */
  detect?: string[]
  /** Things to know before installing (download size, first-run behaviour). */
  notes?: string[]
  /** Companion Android app shown as a download QR code on this app's page. */
  phoneApp?: PhoneAppId
  /** The rows of this app's "Works with" box: each app lists the links of its own page. */
  worksWith?: WorksWith[]
  highlights: string[]
  /** Extra words the search finds the app by (short names, other words for what it does), in lower case. Not shown anywhere. */
  keywords?: string[]
  /**
   * A browser app: it runs a small web server on this PC and opens its page in the browser. `port` is the default;
   * `settingsDir` is the folder under %APPDATA% whose settings.json may hold another one (`port`). `trayName` is the
   * --name its start file gives rulz_tray.py: the tray's mutex and quit event are named after it (see running.ts).
   */
  webui?: { port: number; settingsDir?: string; trayName: string }
  /** Loads models on this PC's graphics card: the GPU panel lists it while it runs, and its page warns when the card is busy. */
  gpuHeavy?: boolean
  /** Its own setup installs PyTorch into the Python environment: Check all apps warns when none is found. */
  needsTorch?: boolean
  /** Works for a long time on one job (training, a render, a transfer): a forced stop can lose the current step. */
  longJob?: boolean
  /**
   * Other apps can send something to this one. `file` (relative to the install folder) is there in the versions that can
   * receive, and lists the kinds that version takes; `kinds` is what the suite sends it.
   */
  receives?: { file: string; kinds: SendKind[] }
  /**
   * The app can do steps of a workflow without its window (docs/job-contract.md): `python` (relative to the install
   * folder) runs `-m <module>`. `file` is there in the versions that can, and lists the kinds that version takes.
   */
  jobs?: { file: string; module: string; python: string; kinds: string[] }
}

// ---------- Runtime state ----------

export type InstallMethod = 'zip' | 'installer' | 'git' | 'archive' | 'external'

export interface InstalledInfo {
  dir: string
  /** Absolute path of the program that Launch starts. */
  launchPath: string
  launchArgs: string[]
  /** Release tag or commit SHA; null when unknown (found or located installs). */
  version: string | null
  /** How to show the version when it isn't the tag itself, e.g. "v1.0.0 + 3 commits" for a commit SHA. */
  versionLabel?: string
  method: InstallMethod
  /** True when the launcher installed it (and may update or remove the files). */
  managed: boolean
  installedAt: string
  shortcuts: { desktop: string | null; startMenu: string | null }
  components: string[]
  /** The files are in place but a setup step failed or was cancelled; Repair runs the steps again. */
  needsSetup: boolean
  /**
   * The user holds the app at this version: updates are not offered for it (the Updates list, the tray count, Update
   * all). Absent when not held, and in records saved by older launchers. Cleared when the app is uninstalled.
   */
  held?: boolean
  /**
   * While needsSetup: the shortcuts and optional parts the install was started with, which come after the setup.
   * Repair adds them once the setup has run.
   */
  pending?: { desktop: boolean; startMenu: boolean; components: string[] }
}

export interface LatestInfo {
  version: string
  label: string
  date: string | null
  downloadSize: number | null
  url: string | null
  /**
   * One line per release from the one after the installed version to the newest, newest first, at most five (see
   * releaseNotes.ts). A source install counts from the release its commit was built from, and has none when that isn't
   * known. Omitted when no release has any notes, and in entries saved by older launchers.
   */
  notes?: { version: string; line: string }[]
  /** How many more releases than `notes` lists lie between the installed version and the newest. */
  moreNotes?: number
  /** The installed version (`''` for none; the commit of a source install) the notes were picked for; they are shown only while it is still installed. */
  notesFor?: string
}

export type JobPhase =
  | 'prerequisites'
  | 'resolving'
  | 'downloading'
  | 'extracting'
  | 'installing'
  | 'setup'
  | 'shortcuts'
  | 'removing'
  /** Only in an update that opens the app again (JobState.reopen). */
  | 'closing'
  | 'opening'
  | 'done'
  | 'error'
  | 'cancelled'

export interface JobState {
  appId: string
  action: 'install' | 'update' | 'uninstall' | 'repair' | 'install-version'
  phase: JobPhase
  label: string
  /** 0..1, or null when the step has no measurable progress. */
  progress: number | null
  bytes?: number
  total?: number
  /** Bytes per second while downloading. */
  speed?: number
  error?: string
  /** Set on failure when the setup log has the details. */
  hasLog?: boolean
  /** Required prerequisites that are still missing (the install stopped; they need installing by hand). */
  missing?: RequirementId[]
  /** An update that closes the running app and opens it again: how it ended comes as one message ('apps:reopened'). */
  reopen?: boolean
  /** Part of an Update all that the main process runs: its one summary tells how it ended ('apps:updateAllState'). */
  batch?: boolean
}

/**
 * What a running browser app says it is working on. 'none': it reports no job (some runs are not reported, so this does
 * not prove it is idle). 'unknown': no readable answer.
 */
export type AppWork = { state: 'busy'; what: string } | { state: 'none' } | { state: 'unknown' }

export interface AppView {
  app: CatalogApp
  icon: string
  screenshots: string[]
  installed: InstalledInfo | null
  /** Installed, but its program file isn't there (moved, deleted, or on a drive that isn't connected). */
  missing: boolean
  latest: LatestInfo | null
  latestError: string | null
  /** A newer version than the installed one is offered. Never true while the app is held (see `held`). */
  updateAvailable: boolean
  /** Installed by the launcher and held at its version (InstalledInfo.held). Absent reads as false. */
  held?: boolean
  /** The latest version is newer than the installed one, held or not: the page shows "<latest> available" for a held app. */
  newerAvailable?: boolean
  /** Started by the launcher, or running from the install folder whoever started it (see AppManager.pollRunning). */
  running: boolean
  /** A browser app that is running and answers on its port: the page to open (always on 127.0.0.1). Absent reads as null. */
  browserUrl?: string | null
  /** Only while a browser app runs; null or absent: not known yet. */
  work?: AppWork | null
  job: JobState | null
  /** New to the catalog: not installed, and not yet opened or installed by the user (see seen.ts). */
  isNew: boolean
  /** When the launcher last started the app (Date.now() of a start that got as far as running); null when never. */
  lastUsed: number | null
  /** The launcher's last start ended with an error right away (see isEarlyFailure); kept in memory only. Absent reads as null. */
  closedEarly?: ClosedEarly | null
}

/** How an app that closed right after starting ended: its exit code, and how long it had run. */
export interface ClosedEarly {
  code: number
  seconds: number
}

/** One row of an app's "Other versions" list: a release the user may install. */
export interface VersionOffer {
  /** The release tag ("rulz-trainer-v4.110.0"), which Install this version sends back. */
  tag: string
  /** "v4.110.0" */
  version: string
  date: string | null
  /** The first line of the release's notes, plain text; '' when it has none. */
  line: string
  /** This is the version that is installed now. */
  installed: boolean
  /** The newest release of the app. */
  newest: boolean
  /** Compared with the installed version. 'unknown' when the installed version isn't one of the releases. */
  direction: 'older' | 'newer' | 'same' | 'unknown'
}

/** The "Other versions" list: the rows, and whether older releases may exist that could not be looked up. */
export interface VersionList {
  rows: VersionOffer[]
  truncated: boolean
}

export interface RequirementStatus {
  id: RequirementId
  label: string
  ok: boolean
  detail: string
  /** The version found ("3.12.4"), where an app may need a newer one (Python). */
  version?: string
  /** The newest Python the `py` launcher finds, which need not be the one on PATH. */
  pyVersion?: string
  /** winget can install it (whether or not it is missing: an app may need a newer Python than the one found). */
  canInstall: boolean
  helpUrl: string
}

export interface InstallOptions {
  dir: string
  desktopShortcut: boolean
  startMenuShortcut: boolean
  components: string[]
  launchAfter: boolean
  /** Install missing required prerequisites (Python, FFmpeg…) with winget first. */
  installPrerequisites: boolean
}

/** What the Stop question needs to know before it is asked. */
export interface StopInfo {
  /** A browser app's tray is asked to quit; a window app is asked to close. */
  kind: 'browser' | 'window'
  /**
   * Window apps: the programs the stop works on (their names); empty: nothing to stop. Browser apps: the programs
   * running from its folder, only shown.
   */
  programs: string[]
  /** Window apps: other programs of the app that a stop leaves alone (named when they still run). */
  others: string[]
  /** A browser app that says work is going on ("Training"); null when it is idle or does not say. */
  busy: string | null
  /** The status of a browser app could not be read: it may be busy without saying so. */
  statusUnknown: boolean
  /** Window apps: a program of the stop has a window to ask to close. */
  canClose: boolean
  /** Window apps: a Force stop is possible (a launcher-installed app that is its own .exe). */
  canForce: boolean
  /** Browser apps: its tray can be asked to quit (`ready`), is too old for that (`old`), or was not found (`none`). */
  tray?: 'ready' | 'old' | 'none'
  /**
   * The id of this question, to pass back with the Stop it leads to (null: there is nothing to stop from here). A Stop
   * goes ahead only on this question's own record: another question asked meanwhile does not change it.
   */
  confirmId: string | null
}

/**
 * How a Stop ended. `remaining` names the programs of the stop still running. `unknown`: the check afterwards could not
 * be made, so it is not known whether they closed (the app stays shown as running).
 */
export interface StopResult {
  stopped: boolean
  remaining: string[]
  /** Window apps: a forced stop may help (the clean close did not end it in time). */
  canForce: boolean
  /** Programs of the app that a stop does not end and that are still running (not part of the stop). */
  leftRunning: string[]
  /** Browser apps: the tray has no quit event (an older version of the app, or it couldn't set it up). */
  oldTray?: boolean
  /**
   * Browser apps: the tray was asked to quit and its mutex is still there after the wait: it is still stopping, or
   * waiting for an answer on its own question. Not a failure: Check again.
   */
  stillStopping?: boolean
  /** The check afterwards could not be made: whether the programs closed is not known. Check again. */
  unknown?: boolean
  /** The app started again while it was stopped: it runs, and the new programs need a fresh question. */
  restarted?: boolean
  /** Programs that were left alone because their identity could not be checked (or they were another program by then). */
  skipped?: string[]
  /** The stop did not go ahead: the question has to be asked again, with these facts. */
  needsConfirm?: StopInfo
}

/** One graphics card, from nvidia-smi. A number is null where nvidia-smi says [N/A]. */
export interface GpuInfo {
  index: number
  name: string
  usedMb: number | null
  totalMb: number | null
  /** Load in percent. */
  load: number | null
}

/** The GPU panel's data: the cards, or why there are none. */
export interface GpuStatus {
  gpus: GpuInfo[]
  error: string | null
}

export interface ShortcutOptions {
  desktop: boolean
  startMenu: boolean
}

export interface ReadmeDoc {
  markdown: string
  /** Base URL for relative image paths. */
  assetBase: string
  /** A version per image path below assetBase ("docs/shot.png"), added to its URL as ?v= so a replaced image shows. */
  assetVersions?: Record<string, string>
  /** Base URL for relative links, or null when they can't be opened. */
  linkBase: string | null
  source: 'github' | 'bundled'
}

/** A newer release of the launcher itself. */
export interface SelfUpdate {
  version: string
  tag: string
  size: number
  url: string
  notesUrl: string
  /** The release's SHA256SUMS asset, when it has one (the download is checked against it). */
  sumsUrl?: string | null
  /** The setup's file name, as listed in SHA256SUMS. */
  assetName?: string
}

export type PhoneAppId = 'coding-agent-android' | 'writer-android' | 'studio-android' | 'comfyui-android-remote'

/** The newest Android companion app release with an APK, for the launcher's download QR code. */
export interface PhoneApp {
  /** "v0.5.0" */
  version: string
  tag: string
  /** Direct download link of the APK (what the QR code holds). */
  url: string
  size: number
  date: string | null
  releaseUrl: string
}

export type ThemeName = 'dark' | 'light'

/** Where the launcher's window was when it was last used. The bounds are the normal ones, not the maximized ones. */
export interface WindowState {
  x: number
  y: number
  width: number
  height: number
  maximized: boolean
}

/** How the installed apps are ordered on the home page. */
export type InstalledSort = 'order' | 'recent' | 'name'

export interface Settings {
  /** Unset until the user picks one on first launch (the UI is dark until then). */
  theme?: ThemeName
  /** Apps install into <installRoot>\<folderName> unless another folder is picked. */
  installRoot: string
  checkUpdatesOnStart: boolean
  /** Show the README from GitHub (falls back to the copy shipped with the launcher). */
  liveReadme: boolean
  /** Quit the launcher after it starts an app. */
  closeOnLaunch: boolean
  /** An update the user chose "Skip" for. */
  skippedUpdate?: string
  /** How the home page lists the apps: cards with a screenshot (the default) or one compact row each. */
  homeView?: 'grid' | 'tiles' | 'list'
  /** How the installed apps are ordered on the home page. Unset or anything unknown reads as 'order'. */
  installedSort?: InstalledSort
  /** App ids in the order the user dragged the installed tiles into; installed apps not listed follow in catalog order. */
  installedOrder?: string[]
  /** The launch options turned on, per app id (LaunchSpec.options). */
  launchOptions?: Record<string, string[]>
  /** The window's last size and place, used at start while it is still on a screen. Written by the main process only. */
  windowState?: WindowState
  /** Ids of the apps the user has seen (opened the page of, or installed). An app not listed and not installed is New. Only grows; kept by the main process. */
  seenApps?: string[]
  /** Closing the window hides it; the launcher stays in the tray with a menu. Unset reads as off. */
  trayMode?: boolean
  /** Starts the launcher in the tray at sign-in (a login item). Only while trayMode is on. */
  startWithWindows?: boolean
  /** A Windows notification when a vast.ai instance looks idle (only while trayMode is on); undefined = on. */
  warnIdleRentals?: boolean
  /**
   * A Windows notification when the vast.ai credit runs low, and when a rental is still billed after its job ended
   * (only while trayMode is on). Undefined follows warnIdleRentals (see moneyWarningOn in rentals.ts).
   */
  warnVastMoney?: boolean
  /** Keeps Windows from going to sleep by itself while an app reports a job. Unset: on. */
  keepAwakeWhileBusy?: boolean
  /** A Windows notification and a news item when a long job ends in an app; undefined = on. */
  jobNotifications?: boolean
  /** Ids of the apps (shared/jobNews JOB_APPS) whose jobs are not announced. Absent: none is muted. */
  jobNotificationsOff?: string[]
  /** The global shortcut that opens the quick-launch box (an Electron accelerator, see accelerator.ts), or null. */
  quickLaunchKey?: string | null
  /** "Workflows (preview)": the top bar shows the Workflows button. Unset reads as off. */
  workflowsPreview?: boolean
}
