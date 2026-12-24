// Back up and restore settings: the shapes shared by the field table (settingsSpec.ts), the engine (main/settingsBackup.ts)
// and the Maintenance page. The design and its rules are in docs/settings-backup.md.
//
// The table names every field that may travel. What it does not name is never saved and never restored, in either
// direction: a new setting of an app is left out until somebody adds it here on purpose.

// ---------- The field table ----------

/** What a value must look like. The same check runs when saving and when restoring; a value that fails it does not travel. */
export type FieldKind =
  | { t: 'bool' }
  | { t: 'int'; min: number; max: number }
  | { t: 'num'; min: number; max: number }
  | { t: 'enum'; values: readonly (string | number)[] }
  /** Free text. Control characters are refused; line breaks only with `lines`, and never in an ini or registry store. */
  | { t: 'text'; max: number; lines?: boolean; /** A path of a Windows program: one that only makes sense in Linux is refused. */ notLinux?: true }
  /** A folder or file on a drive letter (never a network or device path). It must exist on this PC to be restored. */
  | { t: 'path'; of: 'folder' | 'file' }
  /** An absolute path inside WSL ("/home/..."). Not looked up. */
  | { t: 'wslPath' }
  /**
   * An http(s) address without user name, password, query or fragment. One of this PC (127.0.0.1, localhost, [::1]) is
   * restored like any field; any other is a 'confirm' row whatever the field's own class says. `lines`: one per line.
   */
  | { t: 'url'; lines?: boolean; max?: number }
  | { t: 'list'; of: FieldKind; max: number }

/** auto: restored with the app. confirm: shown with its current and new value, and only restored when ticked. */
export type FieldClass = 'auto' | 'confirm'

export interface FieldSpec {
  path: readonly string[]
  kind: FieldKind
  cls: FieldClass
  /** Plain words for the restore page and the left-out list ("Phone access", "Port"). */
  label: string
  /** For a confirm row: what ticking it can do, when that is not obvious. */
  warn?: string
  /** Only offered while this field of the live file holds a non-empty text (a server open to the network needs its key). */
  needs?: { path: readonly string[]; why: string }
  /** The empty text is a valid value (it means "use the default"). */
  emptyOk?: boolean
  /** null is a valid value. */
  nullOk?: boolean
  /**
   * 'confirm' fields of one store with the same group make sense only together (a graphics card's number and name): they are
   * shown as one row with this text as its label, and restored all or not at all.
   */
  group?: string
}

/** Entries with the same fields: an object used as a map, or a list of objects. */
export interface CollectionSpec {
  /** [] when the whole file is the collection. */
  path: readonly string[]
  shape: 'map' | 'list'
  label: string
  maxItems: number
  /** A map's keys: checked like any text (length, control characters, looks like a key). */
  keyMax?: number
  /** A list's natural key: the fields that make two entries the same one on any PC (never a random id). */
  match?: readonly (readonly string[])[]
  fields: readonly FieldSpec[]
  /** An entry without a valid value for each of these is left out whole. */
  required: readonly (readonly string[])[]
  /** What happens to an entry the live file does not have. 'confirm' offers each new entry as one row. */
  onNew: 'add' | 'confirm' | 'skip'
  /** Values a new entry needs besides its own fields, so that the app accepts it. */
  newDefaults?: Readonly<Record<string, unknown>>
  /**
   * A folder field: an entry is not added when its folder is, lies in, or holds the folder of an entry already there (or the folder
   * in one of the `noOverlapWith` fields of the store), because the app refuses such a list.
   */
  noOverlap?: readonly string[]
  noOverlapWith?: readonly (readonly string[])[]
  /** A new entry gets a fresh id here. */
  newId?: { path: readonly string[]; form: 'uuid' | 'hex32' | 'hex8' }
}

/** Where a file is. `env`: the app's own override variable, which wins when set and not blank. */
export interface FilePlace {
  base: 'appData' | 'localAppData' | 'home' | 'install'
  rel: string
  env?: { name: string; is: 'dir' | 'file'; rel?: string }
}

export interface StoreSpec {
  id: string
  /** Plain words ("Settings", "Presets"). */
  label: string
  /** ini: plain key=value lines without sections. qtini: the same under [General]. registry: values of one HKCU key. */
  format: 'json' | 'ini' | 'qtini' | 'registry'
  place?: FilePlace
  /** registry: the key below HKEY_CURRENT_USER. */
  key?: string
  /** No file yet: 'startOnce' leaves the app alone and says to start it once; 'create' only where that is proven safe. */
  missing: 'startOnce' | 'create'
  /** A sibling (".bak") that, present without its main file, means the app is in recovery: leave it alone. */
  recoverySibling?: string
  fields: readonly FieldSpec[]
  collections?: readonly CollectionSpec[]
  /** Fields of this store that hold secrets ('*' = every key or entry). Their values are only used to check the export. */
  secrets: readonly (readonly string[])[]
}

export interface AppSpec {
  appId: string
  stores: readonly StoreSpec[]
  /** One plain sentence: what of this app is not in a backup. */
  notIncluded: string
}

// ---------- The backup file ----------

export const BACKUP_FORMAT = 'rulz-settings-backup'
export const BACKUP_VERSION = 1
export const BACKUP_MAX_BYTES = 5 * 1024 * 1024

export interface BackupStore {
  /** Field path joined with '/' (each part escaped as in JSON Pointer: ~0 and ~1) to its value. */
  fields: Record<string, unknown>
  /** Collection path (same form, '' for the whole file) to its entries. */
  collections?: Record<string, { key?: string; fields: Record<string, unknown> }[]>
}

export interface BackupApp {
  id: string
  /** The version as the launcher shows it; null when not known. */
  version: string | null
  stores: Record<string, BackupStore>
}

/**
 * An installed app, as noted in a backup, which the apps missing on a PC are installed from. It says nothing about where
 * the app is: no folder, program, arguments, date or shortcut file.
 */
export interface BackupInstall {
  id: string
  /** InstalledInfo.version: a release tag or a commit; null when not known. */
  version: string | null
  /** InstalledInfo.versionLabel, when there is one. */
  label?: string
  /** False for an app that was found or added by hand. */
  managed: boolean
  held?: true
  components: string[]
  shortcuts: { desktop: boolean; startMenu: boolean }
}

export interface BackupFile {
  format: typeof BACKUP_FORMAT
  version: number
  createdAt: string
  launcher: string
  apps: BackupApp[]
  /** Absent in files of older launchers, which also ignore it. */
  installs?: BackupInstall[]
}

// ---------- What the page gets ----------

export interface SavedApp {
  appId: string
  name: string
  fields: number
  /** Labels of values that were there but could not go in (an address with a password in it, a text that looks like a key). */
  leftOut: string[]
  /** Why nothing of this app was saved (its file can't be read, it was never started), else null. */
  problem: string | null
}

export type BackupAnswer = { ok: true; file: string; apps: SavedApp[]; installs: number } | { ok: false; cancelled: boolean; message: string }

/** One 'confirm' row: shown with both values, not ticked. */
export interface ConfirmRow {
  id: string
  label: string
  current: string
  next: string
  /** Changes whenever the current value does, also in a part that is not shown. */
  mark: string
  warn?: string
}

export type RestoreState =
  | 'ready'
  /** Running now: close it first. */
  | 'running'
  /** The launcher can't tell whether it runs: needs the owner's own "I closed it". */
  | 'cantTell'
  | 'notInstalled'
  | 'unknownApp'
  /** See `reason`: never started (also in `neverStarted`), its file is damaged or a link, ... */
  | 'blocked'
  /** Everything in the backup is already set like that. */
  | 'same'

export interface RestoreAppView {
  appId: string
  name: string
  state: RestoreState
  reason: string | null
  /** 'blocked' only because it has not made its settings yet: starting it once, then closing it, helps. */
  neverStarted: boolean
  backupVersion: string | null
  installedVersion: string | null
  /** The backup comes from a newer version than the installed one: needs an extra yes. */
  newer: boolean
  /** The versions can't be compared. */
  versionUnknown: boolean
  /** How many settings change without a question. */
  changes: number
  rows: ConfirmRow[]
  /** Plain lines: what of the backup is not used for this app, and why. */
  skipped: string[]
}

export interface RestorePreview {
  confirmId: string
  /** Names the file that was read, for a new preview of it. It allows no restore. */
  backupId: string
  fileName: string
  createdAt: string | null
  launcher: string | null
  apps: RestoreAppView[]
  /** The file's list of installed apps, cleaned: only apps of this launcher. */
  installs: BackupInstall[]
  /** Ids in that list that this launcher does not know. They are named, never installed. */
  unknownInstalls: string[]
}

export type PreviewAnswer = { ok: true; preview: RestorePreview } | { ok: false; cancelled: boolean; message: string }

export interface RestoreChoice {
  appId: string
  /** The confirm rows that were ticked. */
  rows: string[]
  /** The extra yes for a newer version. */
  newerOk: boolean
  /** The owner's "I closed it" for an app whose state can't be told. */
  closedByOwner: boolean
}

export interface RestoredApp {
  appId: string
  name: string
  ok: boolean
  changed: number
  /** Why nothing, or not everything, was done; else null. */
  message: string | null
}

export interface RestoreResult {
  apps: RestoredApp[]
  /** Nothing was started at all (jobs running, the confirm id is old): why. */
  error: string | null
  /** The confirm id was old or had run out: a new preview of the file is needed. */
  ranOut?: true
}

/** The last restore that can still be undone. */
export interface UndoView {
  confirmId: string
  restoredAt: string
  apps: { appId: string; name: string; state: RestoreState; reason: string | null; changes: number }[]
}

export interface UndoResult {
  apps: (RestoredApp & { /** Labels of settings changed since the restore, which were kept. */ kept: string[] })[]
  error: string | null
}
