// Single source of truth for IPC channels between the renderer and the main process.
import type { JobNewsState, TestNoticeAnswer } from './jobNews'
import type { OpenAppRequest } from './launchRequest'
import type { CheckRow, CleanupList, CleanupResult, DiskProgress, DiskReport } from './maintenance'
import type { DestroyAsk, DestroyResult, RentalsAnswer, RentalsState } from './rentals'
import type { BackupAnswer, PreviewAnswer, RestoreChoice, RestorePreview, RestoreResult, UndoResult, UndoView } from './settingsBackup'
import type { SpaceWarning } from './space'
import type { UpdateAllPlan, UpdateAllState } from './updateAll'
import type { ReopenInfo, ReopenOutcome } from './updateReopen'
import type { HeldAsk, HeldVersion } from './versions'
import type {
  AppView,
  InstallOptions,
  JobState,
  PhoneApp,
  PhoneAppId,
  ReadmeDoc,
  SelfUpdate,
  RequirementId,
  RequirementStatus,
  Settings,
  ShortcutOptions,
  GpuStatus,
  StopInfo,
  StopResult,
  ThemeName,
  VersionList
} from './types'

export interface AppInfo {
  version: string
  userData: string
  platform: string
}

/** The optional GitHub token in Settings. The token itself never comes to the window. */
export interface GitHubTokenStatus {
  /** A token is saved on this PC. */
  saved: boolean
  /** GitHub answered 401 to it: the launcher is working without it. */
  rejected: boolean
  /** The saved token couldn't be read (damaged, or saved under another Windows account or on another PC). */
  unreadable: boolean
  /** Just saved without a check: GitHub couldn't be reached. */
  unchecked?: boolean
}

/** The launcher's GitHub request limit, from Check in Settings (main's GitHubLimit). */
export type GitHubLimitStatus = {
  /** The answer came to the token (false without one, or when GitHub rejected it). */
  authenticated: boolean
  /** The token's account; null without a token, or when GitHub didn't say. */
  login: string | null
  limit: number
  remaining: number
  /** When the hour's count starts again (epoch ms). */
  resetAt: number
}

/** The keys in Settings' Keys section (saved as the plain files the apps read; see main's keys.ts). */
export type KeyName = 'hf' | 'vast' | 'civitai'

/** Where a key comes from, never its value. */
export interface KeyStatus {
  set: boolean
  /** The environment (which wins), the saved file, the old vast.ai file (~/.vast_api_key), or nowhere. */
  from: 'env' | 'saved' | 'old' | null
  /** The variable it comes from, when `from` is 'env'. */
  envName?: string
  /** "Hugging Face token: saved on this PC" and the like. */
  line: string
  /** Something that may make an app use another key (vast.ai: a key file under XDG_CONFIG_HOME). */
  warning?: string
}

export type KeysStatus = Record<KeyName, KeyStatus>

/** A save's or removal's answer; the message never holds the key. */
export type KeyResult = { ok: true; message: string } | { ok: false; message: string }

export interface LogLine {
  appId: string
  line: string
  /** Replaces the previous line (a progress counter moving on, e.g. "Receiving objects: 40%"). */
  replace?: boolean
}

/** Request/response channels (ipcRenderer.invoke ↔ ipcMain.handle). */
export interface IpcInvoke {
  'app:info': () => AppInfo
  'settings:get': () => Settings
  'settings:update': (patch: Partial<Settings>) => Settings
  /** Turns one of an app's launch options on or off (merged in main, so quick toggles don't undo each other). */
  'settings:launchOption': (appId: string, optionId: string, on: boolean) => Settings
  /** Forgets when each app was last started (the Recently used order and the "last used" lines). */
  'usage:clear': () => void
  /** Starts from the taskbar's jump list refused before the page loaded, in order: given once, then empty. */
  'startup:pending': () => OpenAppRequest[]
  'dialog:pickFolder': (opts: { title?: string; defaultPath?: string }) => string | null
  'shell:openExternal': (url: string) => void
  /** Opens the Workflows window, or brings it forward. */
  'workflows:open': () => void
  /** Whether a GitHub token is saved and working (never the token itself). */
  'github:tokenStatus': () => GitHubTokenStatus
  /** Checks the token with GitHub and saves it encrypted; null removes the saved one. Throws when it can't be used. */
  'github:setToken': (token: string | null) => GitHubTokenStatus
  /** Asks GitHub how many requests the launcher has left this hour, and whose token it uses. */
  'github:test': () => GitHubLimitStatus
  /** Where the Hugging Face, vast.ai and Civitai keys come from (never their values). */
  'keys:status': () => KeysStatus
  /** Saves a typed key in the file the apps read. Never throws; the answer never holds the key. */
  'keys:save': (name: KeyName, value: string) => KeyResult
  /** Removes the saved key file (refused when the key comes from the environment). Never throws. */
  'keys:clear': (name: KeyName) => KeyResult

  'apps:list': () => AppView[]
  /** Checks GitHub for the latest versions again. */
  'apps:refresh': () => AppView[]
  /** The user opened the app's page: it is no longer New. */
  'apps:markSeen': (appId: string) => void
  'apps:readme': (appId: string) => ReadmeDoc
  'apps:defaultDir': (appId: string) => string
  'apps:install': (appId: string, opts: InstallOptions) => void
  'apps:update': (appId: string) => void
  /** What "Update it and open it again?" needs: the question with its id, or why it can't be done. Looks at the PC (a few seconds); closes nothing. */
  'apps:reopenInfo': (appId: string) => ReopenInfo
  /** Closes the running app, updates it and starts it again, as one job, on the question `confirmId`. `saved`: the tick was set. */
  'apps:updateReopen': (appId: string, confirmId: string, saved: boolean) => void
  /** The launcher ended last time while an app was closed for its update: told once. */
  'apps:reopenMissed': () => ReopenOutcome[]
  /** Which apps with an update are open, and what Update all would do with each. Looks at the PC (a second or more); closes nothing. */
  'apps:updateAllInfo': () => UpdateAllPlan
  /** The user's answer to that plan's dialog, good once: updates its apps one at a time in the main process, the ticked open ones closed and opened again. */
  'apps:updateAll': (planId: string, ticked: string[]) => void
  /** Whether such an Update all runs, and the summaries the user has not closed yet (also after a reload of the page). */
  'apps:updateAllState': () => UpdateAllState
  /** The window showed this summary to somebody; `closed`: it is gone again. */
  'apps:updateAllSeen': (summaryId: string, closed: boolean) => void
  /** Drives short of space: with `dir` for an install into that folder, without for an update. Never throws. */
  'apps:space': (items: { appId: string; dir?: string }[]) => SpaceWarning[]
  'apps:repair': (appId: string) => void
  /** The app's "Other versions": up to 10 releases, newest first. Asks GitHub when called (the page's list is opened). Throws a plain error text. */
  'apps:versions': (appId: string) => VersionList
  /** For a backup's held apps, installed or not: whether the saved version can still be installed. Only reads. Never throws. */
  'apps:heldVersions': (items: HeldAsk[]) => HeldVersion[]
  /** Installs one release (a tag from 'apps:versions') through the update job; any but the newest turns Hold on. */
  'apps:installVersion': (appId: string, tag: string) => void
  /** Holds the app at its version (no updates offered), or releases the hold. */
  'apps:setHold': (appId: string, held: boolean) => void
  'apps:cancel': (appId: string) => void
  /** `stay`: the launcher stays open also with "close on launch" on. */
  'apps:launch': (appId: string, stay?: boolean) => void
  /** Takes away the notice that the app closed right after starting. */
  'apps:dismissClosed': (appId: string) => void
  /** Removes the app; files go to the Recycle Bin. For installs the launcher didn't make, only forgets them. */
  'apps:uninstall': (appId: string) => void
  /** Asks for the app's program file and registers it as installed. Returns false if cancelled. */
  'apps:locate': (appId: string) => boolean
  'apps:setShortcuts': (appId: string, opts: ShortcutOptions) => void
  'apps:openFolder': (appId: string) => void
  /** Opens a running browser app's page (127.0.0.1 only) in the user's browser. Throws when its port isn't answering. */
  'apps:openBrowser': (appId: string) => void
  /** What the Stop question needs: the app's programs, and whether a browser app says it is busy. Looks at the PC (a few seconds). */
  'apps:stopInfo': (appId: string) => StopInfo
  /** Stops the app (see AppManager.stop); `force` ends a window app that did not close. Resolves when it is over. */
  'apps:stop': (appId: string, force: boolean, confirmId: string | null) => StopResult
  /** Looks again at the programs of a stop whose outcome was not known (see StopResult.unknown). */
  'apps:stopCheck': (appId: string) => StopResult
  /** nvidia-smi's cards for the GPU panel and the launch note. Never throws: a missing tool is in `error`. */
  'gpu:status': () => GpuStatus
  'apps:log': (appId: string) => string[]

  /** The newest Android app release with an APK (null when there is none or GitHub was never reached). */
  'phone:latest': (id: PhoneAppId) => PhoneApp | null

  /** `reloadPath` re-reads PATH first, to find programs installed since the launcher started. */
  /** `force` skips the 30-minute cache. */
  'self:check': (force?: boolean) => SelfUpdate | null
  'self:install': (update: SelfUpdate) => void
  'requirements:check': (reloadPath?: boolean) => RequirementStatus[]
  /** Installs a requirement with winget; resolves when winget exits. */
  'requirements:install': (id: RequirementId) => RequirementStatus[]

  /** The quick-launch box starts an app (never with close-on-launch) and hides. */
  'quick:launch': (appId: string) => void
  /** The quick-launch box opens the launcher on an app's page and hides. */
  'quick:open': (appId: string) => void
  'quick:hide': () => void
  /** The box's height in px (the window follows it). */
  'quick:resize': (height: number) => void
  /** Why the saved quick-launch shortcut is not working (registering it failed at start-up), or null. */
  'quick:status': () => { error: string | null }

  /** Maintenance page: checks every installed app (each row also comes as 'maintenance:row' when it is ready). Asking again while it runs shares that run. */
  'maintenance:check': () => CheckRow[]
  /** The same checks for one installed app, with no 'maintenance:row'. Throws a plain error text for any other app. */
  'maintenance:checkOne': (appId: string) => CheckRow
  /** The plain-text report of those rows for the clipboard, with the home folder written as %USERPROFILE%. */
  'maintenance:report': (rows: CheckRow[]) => string
  /** The sizes measured last time, or null when they never were. */
  'maintenance:diskCached': () => DiskReport | null
  /** Measures the installs and the shared caches (progress comes as 'maintenance:diskProgress'). Null when cancelled. */
  'maintenance:diskMeasure': () => DiskReport | null
  'maintenance:diskCancel': () => void
  /** Whether a measurement is running, and how far it has got (the page asks when it opens). */
  'maintenance:diskStatus': () => { running: boolean; progress: DiskProgress | null }
  /** For a page opened again: the running measurement's result when it ends, else the last saved result. Never starts a measurement. */
  'maintenance:diskAttach': () => DiskReport | null
  /** The folders Clean up would move to the Recycle Bin now, with sizes, and a confirmation id that names this list. */
  'maintenance:cleanupList': () => CleanupList
  /** Moves the chosen items of that list (once, within 10 minutes), each after a new look at the rule and at the folder itself. */
  'maintenance:cleanup': (confirmId: string, itemIds: string[]) => CleanupResult
  /** Opens a kept ".rulz-old" folder in Explorer. Only those folders. */
  'maintenance:openFolder': (path: string) => void

  /** Asks where to save, then writes the settings of the installed apps to one file (never a key). Never throws: a failure is in the answer. */
  'settingsBackup:save': () => BackupAnswer
  /** Asks for a backup file, reads and checks it, and says what a restore would do, with a single-use confirm id. Never throws. */
  'settingsBackup:open': () => PreviewAnswer
  /** Restores the ticked apps of that file (once, within 10 minutes). Never throws: what went wrong is in the result. */
  'settingsBackup:restore': (confirmId: string, choices: RestoreChoice[]) => RestoreResult
  /** The last restore that can still be undone, or null. */
  'settingsBackup:undoView': () => UndoView | null
  /** Puts the last restore back, app by app; a setting changed since is kept. `closedByOwner`: apps the launcher can't tell about that the owner closed. */
  'settingsBackup:undo': (confirmId: string, closedByOwner: string[]) => UndoResult
  /** Looks again at which apps run, for the same confirm id. Null when the confirm id is old. */
  'settingsBackup:check': (confirmId: string) => RestorePreview | null
  /**
   * A new preview, with a new confirm id, of the file read for `backupId` (after its apps were installed, or when a preview
   * has run out). The confirm ids before it stay invalid. Null when another file was opened or the preview was closed.
   */
  'settingsBackup:again': (backupId: string) => RestorePreview | null
  /** Forgets the file read for `backupId`, and its confirm id. */
  'settingsBackup:close': (backupId: string) => void

  /** The launcher's page says whether other windows cover it completely: the look at the running programs waits meanwhile. */
  'window:covered': (covered: boolean) => void

  /** Reads the list now (joins a read that is under way). Never throws: what went wrong is in the state. */
  'rentals:refresh': () => RentalsState
  /** The Rentals page was opened (reads now, then every 5 minutes) or left. */
  'rentals:watch': (open: boolean) => RentalsState
  /** Reads one instance again and gives what the Destroy question shows, with a single-use confirm id. */
  'rentals:prepareDestroy': (id: number) => RentalsAnswer<DestroyAsk>
  /** Destroys the instance of that confirm id, if it is still the same one. One request, never repeated. Never throws. */
  'rentals:destroy': (confirmId: string) => DestroyResult
  /** Adds the machine of this instance to the shared ignored list, or takes it off. Never throws. */
  'rentals:setIgnored': (id: number, ignored: boolean) => RentalsAnswer<RentalsState>
  /** True once when a rentals notification was clicked before the window could show the page. */
  'rentals:takeOpen': () => boolean

  /** The news list of finished jobs as it is now. */
  'jobnews:state': () => JobNewsState
  /** The list was opened: every item counts as read. */
  'jobnews:markRead': () => JobNewsState
  /** Empties the list (the jobs that were shown do not come back). */
  'jobnews:clear': () => JobNewsState
  /** Shows one Windows notification as a test. Never throws: when Windows can't show it, the answer says so. */
  'jobnews:test': () => TestNoticeAnswer
  /** True once when a notification about several jobs was clicked before the window could show the list. */
  'jobnews:takeOpenPanel': () => boolean
}

/** Push channels (webContents.send → ipcRenderer.on). */
export interface IpcEvents {
  'rentals:changed': RentalsState
  /** A notification about rentals was clicked: show the Rentals page. */
  'rentals:open': true
  'jobnews:changed': JobNewsState
  /** A notification about several jobs was clicked: show the news list. */
  'jobnews:openPanel': true
  'self:progress': number
  'apps:changed': AppView[]
  'job:update': JobState
  /** How an update that opens the app again ended: its one message, sent after the job. */
  'apps:reopened': ReopenOutcome
  /** An Update all of the main process began or ended, or a summary was closed. */
  'apps:updateAllState': UpdateAllState
  /** A drive is short of space for an update that has just started. */
  'apps:spaceWarning': SpaceWarning[]
  /** Lines in order, sent in batches. */
  'job:log': LogLine[]
  /** A start from the taskbar's jump list was refused: open that app's page and show why. */
  'launcher:openApp': OpenAppRequest
  /** The quick-launch box is being shown: start again from an empty search (sent to the box only). */
  'quick:shown': { theme: ThemeName }
  /** One app's row of the running health check. */
  'maintenance:row': CheckRow
  /** The running disk measurement: entries counted so far and what is being counted. */
  'maintenance:diskProgress': DiskProgress
}

export type InvokeChannel = keyof IpcInvoke
export type EventChannel = keyof IpcEvents

export interface RulzApi {
  invoke<K extends InvokeChannel>(
    channel: K,
    ...args: Parameters<IpcInvoke[K]>
  ): Promise<Awaited<ReturnType<IpcInvoke[K]>>>
  on<K extends EventChannel>(channel: K, listener: (payload: IpcEvents[K]) => void): () => void
}
