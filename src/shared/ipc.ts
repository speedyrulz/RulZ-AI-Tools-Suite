// Single source of truth for IPC channels between the renderer and the main process.
import type { OpenAppRequest } from './launchRequest'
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
  ThemeName
} from './types'

export interface AppInfo {
  version: string
  userData: string
  platform: string
}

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

  'apps:list': () => AppView[]
  /** Checks GitHub for the latest versions again. */
  'apps:refresh': () => AppView[]
  /** The user opened the app's page: it is no longer New. */
  'apps:markSeen': (appId: string) => void
  'apps:readme': (appId: string) => ReadmeDoc
  'apps:defaultDir': (appId: string) => string
  'apps:install': (appId: string, opts: InstallOptions) => void
  'apps:update': (appId: string) => void
  'apps:repair': (appId: string) => void
  'apps:cancel': (appId: string) => void
  'apps:launch': (appId: string) => void
  /** Removes the app; files go to the Recycle Bin. For installs the launcher didn't make, only forgets them. */
  'apps:uninstall': (appId: string) => void
  /** Asks for the app's program file and registers it as installed. Returns false if cancelled. */
  'apps:locate': (appId: string) => boolean
  'apps:setShortcuts': (appId: string, opts: ShortcutOptions) => void
  'apps:openFolder': (appId: string) => void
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
}

/** Push channels (webContents.send → ipcRenderer.on). */
export interface IpcEvents {
  'self:progress': number
  'apps:changed': AppView[]
  'job:update': JobState
  /** Lines in order, sent in batches. */
  'job:log': LogLine[]
  /** A start from the taskbar's jump list was refused: open that app's page and show why. */
  'launcher:openApp': OpenAppRequest
  /** The quick-launch box is being shown: start again from an empty search (sent to the box only). */
  'quick:shown': { theme: ThemeName }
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
