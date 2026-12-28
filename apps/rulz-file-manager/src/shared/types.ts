// The interface between the window (renderer) and the main process. docs/design.md explains the behaviour behind it.

export type ThemeName = 'dark' | 'light'
export type ViewMode = 'details' | 'icons'
export type SortKey = 'name' | 'modified' | 'type' | 'size'

export interface Settings {
  theme: ThemeName
  /** For folders that are not in `folderViews`. */
  view: ViewMode
  /** The view last used in a folder, by its path in lower case; the one changed last is last. Changed with `setFolderView`. */
  folderViews: Readonly<Record<string, ViewMode>>
  /** The longest side of a picture in the icons view, in CSS px: one of ICON_SIZES. */
  iconSize: number
  sortKey: SortKey
  sortDescending: boolean
  showHidden: boolean
  showExtensions: boolean
  /** Page size in percent (the guide's page-size setting). */
  zoom: 80 | 90 | 100 | 110 | 125
  /** Folders pinned to the sidebar, in order. Changed with `pin`, so that two windows do not undo each other. */
  pinned: readonly string[]
}

/** What the size slider offers: 64 to 384 in steps of 16. */
export const ICON_STEP = 16
export const ICON_SIZES: readonly number[] = Array.from({ length: 21 }, (_, i) => 64 + i * ICON_STEP)

export const DEFAULT_SETTINGS: Settings = {
  theme: 'dark',
  view: 'details',
  folderViews: {},
  iconSize: 144,
  sortKey: 'name',
  sortDescending: false,
  showHidden: false,
  showExtensions: true,
  zoom: 90,
  pinned: []
}

export interface Entry {
  name: string
  /** Absolute Windows path. */
  path: string
  isFolder: boolean
  /** A symbolic link or a junction. `isFolder` says what it points to. */
  isLink: boolean
  hidden: boolean
  /** Bytes; null for a folder or when it could not be read. */
  size: number | null
  /** Milliseconds since 1970; null when it could not be read. */
  modified: number | null
}

export interface Listing {
  path: string
  /** null at the top of a drive or a network share. */
  parent: string | null
  entries: Entry[]
  /** The folder's own modified time right before it was read, for `watch`. */
  modified?: number
}

export const PIN_LIMIT = 100
/** So many folders keep their view; the one changed longest ago is forgotten first. */
export const FOLDER_VIEW_LIMIT = 2000

export function viewOf(settings: Settings, folder: string | null): ViewMode {
  return (folder === null ? undefined : settings.folderViews[folder.toLowerCase()]) ?? settings.view
}

export type PlaceId = 'home' | 'desktop' | 'downloads' | 'documents' | 'pictures' | 'music' | 'videos'
export interface Place {
  id: PlaceId
  label: string
  path: string
}

export interface Drive {
  /** Such as "C:\\". */
  path: string
  /** The volume's own name, or a plain word such as "Local disk". */
  label: string
  kind: 'fixed' | 'removable' | 'network' | 'cd' | 'other'
  /** null when the drive is not ready. */
  total: number | null
  free: number | null
}

/** Every call answers with a Result: a failure is a sentence for the user, never a thrown error. */
export type Result<T> = { ok: true; value: T } | { ok: false; error: string }

export type ConflictChoice = 'keep-both' | 'skip' | 'replace'

export interface PasteConflict {
  name: string
  /** True when the source, the existing thing or both are folders: "Replace" then keeps both. */
  isFolder: boolean
  /** The name is free in the target, but several of the sources have it. */
  severalSources?: true
}

export interface PasteCheck {
  /** Ties the answer to the question it was given for. */
  id: number
  mode: 'copy' | 'move'
  /** Full paths, from the Windows clipboard or a drop. */
  sources: string[]
  target: string
  /** Names that already exist in `target` or that several sources have (never the case of copying a thing into its own folder). */
  conflicts: PasteConflict[]
}

export interface Problem {
  path: string
  reason: string
}

export interface OperationResult {
  /** Paths of the things that now exist because of this operation (top level only), to select them. */
  created: string[]
  problems: Problem[]
  cancelled: boolean
}

export interface OperationProgress {
  id: string
  kind: 'copy' | 'move' | 'recycle'
  target: string | null
  /** The name of the file being worked on. */
  current: string
  doneFiles: number
  totalFiles: number
  doneBytes: number
  /** null while the files are still being counted. */
  totalBytes: number | null
}

export interface GitPullResult {
  /** The name of the repo's top folder. */
  name: string
  /** How many commits came in; null when that is not known. */
  commits: number | null
}

export interface SearchBatch {
  id: string
  entries: Entry[]
  finished: boolean
  /** The search stopped at SEARCH_LIMIT results. */
  limited: boolean
  /** Folders that could not be read. */
  skippedFolders: number
}

export const SEARCH_LIMIT = 5000

export interface FileManagerApi {
  version: string
  /** The folder this window was opened with, or the user's home folder. */
  startFolder(): Promise<string>
  getSettings(): Promise<Settings>
  setSettings(change: Partial<Settings>): Promise<Settings>

  places(): Promise<Place[]>
  /** `spaceOnly`: the list may be up to a minute old, and only the free space of the PC's own drives is looked up. */
  drives(spaceOnly?: boolean): Promise<Drive[]>

  /**
   * Lists a folder. Accepts what a user types in the address bar: quotes, %USERPROFILE%, "D:", "/" as "\\".
   * `follow`: asked because of onFolderChanged. The answer is the whole list all the same, but files that did not change are
   * not read again.
   */
  list(path: string, follow?: boolean): Promise<Result<Listing>>
  /**
   * Watches one folder for this window (null stops). A change calls onFolderChanged with the folder's path, and so does one
   * since `modified` (from the listing that is shown).
   */
  watch(path: string | null, modified?: number): Promise<void>
  onFolderChanged(listener: (path: string) => void): () => void

  /** Opens a file with its Windows program. For a shortcut to a folder it answers with that folder instead. */
  open(path: string): Promise<Result<{ folder: string | null }>>
  showInExplorer(path: string): Promise<void>
  newWindow(path: string): Promise<void>

  /** A PNG or JPEG data URL, or null when Windows has no preview for the file. */
  thumbnail(path: string, size: number, modified: number | null): Promise<string | null>

  /** Makes "New folder", "New folder (2)", … and answers with its path. */
  newFolder(parent: string): Promise<Result<string>>
  /** Never replaces anything: an existing name is an error. Answers with the new path. */
  rename(path: string, newName: string): Promise<Result<string>>

  /** Puts files on the Windows clipboard, so that Windows File Explorer can paste them too. */
  clipboardSet(mode: 'copy' | 'move', paths: string[]): Promise<Result<null>>
  /** The paths on the clipboard as text. */
  copyPathText(paths: string[]): Promise<void>
  /** Looks at the Windows clipboard; value null means there are no files on it. */
  pasteCheck(target: string): Promise<Result<PasteCheck | null>>
  /** The full path of a dropped file; empty when it is not a file on this PC, such as a picture dragged from a web page. */
  pathOf(file: File): string
  /** As pasteCheck, for files dropped on `target`: always a copy. What is in `target` already, and `target` itself, is left out. */
  dropCheck(paths: string[], target: string): Promise<Result<PasteCheck>>
  /** Runs what pasteCheck or dropCheck answered. `choice` is used for its conflicts only. */
  paste(check: PasteCheck, choice: ConflictChoice): Promise<Result<OperationResult>>
  /** Moves to the Recycle Bin. Something that cannot go there stays where it is and is reported as a problem. */
  recycle(paths: string[]): Promise<Result<OperationResult>>
  cancelOperation(id: string): Promise<void>
  /** What did not work in an operation whose own window is closed. */
  onProblems(listener: (problems: Problem[]) => void): () => void
  onProgress(listener: (progress: OperationProgress | null) => void): () => void

  /** Starts a search by name in a folder and its subfolders, and ends this window's earlier one. */
  searchStart(id: string, folder: string, query: string): Promise<void>
  searchStop(): Promise<void>
  onSearch(listener: (batch: SearchBatch) => void): () => void

  /** Pins a folder to the sidebar, or takes the pin away (the folder itself is not touched). */
  pin(folder: string, on: boolean): Promise<Result<null>>
  /** The pinned folders changed, in this window or another. */
  onPins(listener: (pinned: string[]) => void): () => void

  /** Hands these files to a drag of Windows, for other apps: they can copy or link them, never move them. The pressed one is first. */
  dragOut(paths: string[]): Promise<Result<null>>
  /** The button was let go: a drag that has not started yet does not start. */
  dragCancel(): Promise<void>
  /** Remembers the view of one folder. */
  setFolderView(folder: string, view: ViewMode): Promise<Result<null>>
  /** A folder's view changed, in this window or another: all of them. */
  onFolderViews(listener: (views: Record<string, ViewMode>) => void): () => void

  /** Is this folder in a Git repo? */
  gitRepo(folder: string): Promise<boolean>
  /** Pulls the repo that the folder is in, only when it can fast-forward. The error's first line is ours, the rest Git's. */
  gitPull(folder: string): Promise<Result<GitPullResult>>

  openHelp(): Promise<void>
}

declare global {
  interface Window {
    files: FileManagerApi
  }
}
