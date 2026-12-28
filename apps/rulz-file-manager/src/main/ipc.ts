// Everything behind window.files. The arguments come from the window, so each is checked here before it reaches a module.
import { PIN_LIMIT, type ConflictChoice, type Drive, type Listing, type OperationProgress, type OperationResult, type PasteCheck, type Place, type Problem, type Result, type Settings } from '@shared/types'
import { win32 } from 'node:path'
import type { ClipboardFiles, FileClipboard } from './clipboard'
import { reasonFor, Refused, toResult } from './errors'
import type { FileSystem } from './fileSystem'
import type { Git } from './git'
import type { FolderReader } from './listing'
import type { OperationQueue } from './operationQueue'
import type { Engine, Reporter } from './operations'
import { fullPath, isNetworkPath, isShellSafe, sameText } from './paths'
import type { Searches } from './search'
import { movePins, moveViews, withView, type SettingsStore } from './settings'
import type { Thumbnails } from './thumbnails'
import type { FolderWatchers } from './watch'
import { isSameFolder } from './sameFile'

export interface IpcDeps {
  fs: FileSystem
  reader: FolderReader
  engine: Engine
  queue: OperationQueue
  clipboard: FileClipboard
  watchers: FolderWatchers
  searches: Searches
  thumbnails: Thumbnails
  git: Git
  settings: SettingsStore
  settingsChanged: (settings: Settings) => void
  /** Tells every window. */
  pinsChanged: (pinned: readonly string[]) => void
  viewsChanged: (views: Settings['folderViews']) => void
  /** What did not work in an operation whose window is closed: another window shows it. */
  problemsLeft: (problems: Problem[]) => void
  places: () => Place[]
  drives: (spaceOnly: boolean) => Promise<Drive[]>
  /** The folder a window was opened with. */
  startFolder: (windowId: number) => string
  newWindow: (folder: string) => void
  /** shell.openPath: an empty text when it worked. */
  openPath: (path: string) => Promise<string>
  /** What a .lnk file points to, or null. */
  shortcutTarget: (path: string) => string | null
  showInExplorer: (path: string) => void
  /** Ends when the files were dropped or let go. `wanted` is false once the mouse button is up. */
  startDrag: (windowId: number, paths: string[], wanted: () => boolean) => Promise<void>
  writeText: (text: string) => void
  openHelp: () => Promise<void>
}

export type Handler = (windowId: number, ...args: unknown[]) => unknown

function oneText(v: unknown, max = 32_000): string {
  if (typeof v !== 'string' || v.length > max) throw new Refused('This call is not valid.')
  return v
}

function onePath(v: unknown): string {
  const path = typeof v === 'string' ? fullPath(v) : null
  if (!path) throw new Refused('This is not a full path.')
  return path
}

function manyPaths(v: unknown): string[] {
  if (!Array.isArray(v) || v.length === 0) throw new Refused('Nothing is selected.')
  if (v.length > 100_000) throw new Refused('Too many things are selected.')
  return v.map(onePath)
}

function shellPath(v: unknown): string {
  const path = onePath(v)
  if (!isShellSafe(path)) throw new Refused('Windows cannot open something whose name ends with a dot or a space, or has a name that Windows keeps for itself.')
  return path
}

const CHOICES: readonly unknown[] = ['keep-both', 'skip', 'replace'] satisfies ConflictChoice[]

interface Checked {
  check: PasteCheck
  /** null for a drop. */
  clipboard: ClipboardFiles | null
}

export interface Handlers {
  calls: Record<string, Handler>
  /** The window is closed. */
  forget: (windowId: number) => void
}

export function createHandlers(d: IpcDeps): Handlers {
  /** What pasteCheck or dropCheck last answered to each window: a paste works from this, never from what the window sends. */
  const checked = new Map<number, Checked[]>()
  let lastCheck = 0
  /** Windows that are closed. An operation goes on without its window while another one is open. */
  const closed = new Set<number>()

  async function run(windowId: number, kind: OperationProgress['kind'], target: string | null, work: (report: Reporter) => Promise<OperationResult>): Promise<OperationResult> {
    const tell = (problems: Problem[]): void => {
      if (closed.has(windowId) && problems.length > 0) d.problemsLeft(problems)
    }
    try {
      const result = await d.queue.run(windowId, kind, target, work)
      tell(result.problems)
      return result
    } catch (e) {
      tell([{ path: target ?? '', reason: reasonFor(e) }])
      throw e
    }
  }

  /** A paste and a drop can be asked about at the same time: neither takes the other's place. */
  function remember(windowId: number, one: Checked): PasteCheck {
    checked.set(windowId, [...(checked.get(windowId) ?? []), one].slice(-10))
    return structuredClone(one.check)
  }

  async function pasteCheck(windowId: number, given: unknown): Promise<PasteCheck | null> {
    const target = await d.reader.folder(onePath(given))
    const clipboard = await d.clipboard.read()
    if (!clipboard) return null
    const sources = clipboard.paths.map((p) => fullPath(p)).filter((p): p is string => p !== null)
    const check: PasteCheck = { id: ++lastCheck, mode: clipboard.mode, sources, target, conflicts: await d.engine.conflicts(sources, target) }
    return remember(windowId, { check, clipboard })
  }

  async function dropCheck(windowId: number, given: unknown, folder: unknown): Promise<PasteCheck> {
    const dropped = manyPaths(given)
    const target = await d.reader.folder(onePath(folder))
    // let go over the folder they came from, as after a slip of the mouse: no second copies
    const there = new Map<string, boolean>()
    for (const folder of new Set(dropped.map((p) => win32.dirname(p)))) {
      // also by another name of the same folder, such as a mapped drive
      there.set(folder, sameText(folder, target) || (await isSameFolder(d.fs, folder, target).catch(() => false)))
    }
    const sources = dropped.filter((p) => !sameText(p, target) && !there.get(win32.dirname(p)))
    const check: PasteCheck = { id: ++lastCheck, mode: 'copy', sources, target, conflicts: await d.engine.conflicts(sources, target) }
    return remember(windowId, { check, clipboard: null })
  }

  async function paste(windowId: number, given: unknown, choice: unknown): Promise<OperationResult> {
    if (!CHOICES.includes(choice)) throw new Refused('This call is not valid.')
    const g = given as Partial<PasteCheck> | null
    const all = checked.get(windowId) ?? []
    const known = all.find((c) => c.check.id === g?.id)
    checked.set(windowId, all.filter((c) => c !== known)) // one paste per question
    const same =
      known &&
      g &&
      g.mode === known.check.mode &&
      g.target === known.check.target &&
      Array.isArray(g.sources) &&
      g.sources.length === known.check.sources.length &&
      g.sources.every((s, i) => s === known.check.sources[i])
    if (!known || !same) throw new Refused('This question is no longer open. Please paste or drop once more.')

    const { mode, sources, target, conflicts } = known.check
    const plan = { mode, sources, target, conflicts: conflicts.map((c) => c.name), choice: choice as ConflictChoice }
    const result = await run(windowId, mode, target, (report) => d.engine.transfer(plan, report))
    const everything = !result.cancelled && result.problems.length === 0 && !(choice === 'skip' && conflicts.length > 0)
    if (mode === 'move' && everything && known.clipboard) {
      void d.clipboard.clearIfSame(known.clipboard).catch((e) => console.error('RulZ File Manager: the clipboard could not be emptied:', e))
    }
    return result
  }

  async function open(given: unknown): Promise<{ folder: string | null }> {
    const path = onePath(given)
    if ((await d.fs.stat(path)).isDirectory()) return { folder: path }
    shellPath(path)
    if (win32.extname(path).toLowerCase() === '.lnk') {
      const to = d.shortcutTarget(path)
      if (to) {
        try {
          return { folder: await d.reader.folder(to) }
        } catch {
          /* a shortcut to a file, or to nothing: Windows opens it, or says what is wrong */
        }
      }
    }
    const failure = await d.openPath(path)
    if (failure) throw new Refused('Windows could not open this file. There may be no program for this kind of file.')
    return { folder: null }
  }

  async function list(windowId: number, path: string, again: boolean): Promise<Listing> {
    // also for a list that is read whole (F5): the next change builds on what it finds, not on something older
    const follow = d.watchers.follow(windowId, path)
    const listing = await d.reader.list(path, again ? follow?.since : null)
    // a server may keep a change to itself: a network folder, also one with a drive letter, is always read whole
    if (follow && !isNetworkPath(await d.fs.realpath(listing.path).catch(() => '\\\\'))) follow.shown(listing)
    return listing
  }

  async function watch(windowId: number, given: unknown, modified: unknown): Promise<void> {
    const folder = given === null ? null : onePath(given)
    d.watchers.set(windowId, folder)
    if (folder === null || typeof modified !== 'number') return
    try {
      if (Number((await d.fs.stat(folder)).mtimeMs) !== modified) d.watchers.missed(windowId, folder)
    } catch {
      /* the watcher itself notices that it is gone */
    }
  }

  function setPins(pinned: readonly string[]): void {
    d.pinsChanged(d.settings.set({ pinned }).pinned)
  }

  function setViews(folderViews: Settings['folderViews']): void {
    d.viewsChanged(d.settings.set({ folderViews }).folderViews)
  }

  function setFolderView(given: unknown, view: unknown): null {
    const folder = onePath(given)
    if (view !== 'details' && view !== 'icons') throw new Refused('This call is not valid.')
    setViews(withView(d.settings.get().folderViews, folder, view))
    return null
  }

  function mustBeSaved(): void {
    if (!d.settings.saved()) throw new Refused('This works until you close the app, but it could not be saved.')
  }

  async function pin(given: unknown, on: unknown): Promise<null> {
    const path = onePath(given)
    const others = d.settings.get().pinned.filter((p) => !sameText(p, path))
    if (on !== true) {
      setPins(others)
      mustBeSaved()
      return null
    }
    const folder = await d.reader.folder(path)
    const now = d.settings.get().pinned
    if (now.some((p) => sameText(p, folder))) return null
    if (now.length >= PIN_LIMIT) throw new Refused(`You can pin up to ${PIN_LIMIT} folders.`)
    setPins([...now, folder])
    mustBeSaved()
    return null
  }

  async function rename(given: unknown, name: unknown): Promise<string> {
    const path = onePath(given)
    const to = await d.engine.rename(path, oneText(name))
    const pinned = d.settings.get().pinned
    const next = movePins(pinned, path, to)
    if (next !== pinned) setPins(next)
    const views = d.settings.get().folderViews
    const nextViews = moveViews(views, path, to)
    if (nextViews !== views) setViews(nextViews)
    return to
  }

  let dragging = false
  let letGo = false

  async function dragOut(windowId: number, given: unknown): Promise<null> {
    const paths = manyPaths(given)
    if (!paths.every(isShellSafe)) throw new Refused('Other apps cannot take something whose name ends with a dot or a space, or has a name that Windows keeps for itself.')
    if (dragging) return null
    dragging = true
    letGo = false
    try {
      await d.startDrag(windowId, paths, () => !letGo)
    } finally {
      dragging = false
    }
    return null
  }

  const result =
    <T>(work: (windowId: number, ...args: unknown[]) => Promise<T>) =>
    (windowId: number, ...args: unknown[]): Promise<Result<T>> =>
      toResult(() => work(windowId, ...args))

  const calls: Record<string, Handler> = {
    startFolder: (windowId) => d.startFolder(windowId),
    getSettings: () => d.settings.get(),
    setSettings: (_w, change) => {
      const next = d.settings.set(change)
      d.settingsChanged(next)
      return next
    },
    places: () => d.places(),
    drives: (_w, spaceOnly) => d.drives(spaceOnly === true),
    list: result(async (windowId, path, follow) => list(windowId, oneText(path), follow === true)),
    watch,
    open: result((_w, path) => open(path)),
    showInExplorer: (_w, path) => d.showInExplorer(shellPath(path)),
    newWindow: async (_w, path) => d.newWindow(await d.reader.folder(onePath(path))),
    thumbnail: (_w, path, size, modified) => {
      if (typeof size !== 'number' || !Number.isFinite(size)) throw new Refused('This call is not valid.')
      return d.thumbnails.get(onePath(path), size, typeof modified === 'number' ? modified : null)
    },
    newFolder: result((_w, parent) => d.engine.newFolder(onePath(parent))),
    rename: result((_w, path, name) => rename(path, name)),
    pin: result((_w, folder, on) => pin(folder, on)),
    dragOut: result(dragOut),
    dragCancel: () => {
      letGo = true
    },
    setFolderView: result(async (_w, folder, view) => setFolderView(folder, view)),
    clipboardSet: result(async (_w, mode, paths) => {
      if (mode !== 'copy' && mode !== 'move') throw new Refused('This call is not valid.')
      await d.clipboard.write({ mode, paths: manyPaths(paths) })
      return null
    }),
    copyPathText: (_w, paths) => d.writeText(manyPaths(paths).join('\r\n')),
    pasteCheck: result(pasteCheck),
    dropCheck: result(dropCheck),
    paste: result(paste),
    recycle: result((windowId, paths) => {
      const list = manyPaths(paths)
      return run(windowId, 'recycle', null, (report) => d.engine.recycle(list, report))
    }),
    cancelOperation: (windowId, id) => d.queue.cancel(windowId, oneText(id, 100)),
    searchStart: (windowId, id, folder, query) => d.searches.start(windowId, oneText(id, 100), onePath(folder), oneText(query, 1000)),
    searchStop: (windowId) => d.searches.stop(windowId),
    gitRepo: async (_w, folder) => (await d.git.root(onePath(folder))) !== null,
    gitPull: result((_w, folder) => d.git.pull(onePath(folder))),
    openHelp: () => d.openHelp()
  }
  return {
    calls,
    forget: (windowId) => {
      closed.add(windowId)
      checked.delete(windowId)
      d.watchers.set(windowId, null)
      d.searches.stop(windowId)
    }
  }
}

/** Minimal slice of Electron's ipcMain, so tests can pass a fake. */
export interface IpcMainLike {
  handle(channel: string, listener: (event: unknown, ...args: unknown[]) => unknown): void
}

/** `windowOf(event)` is the id of the window whose own page made the call, or null: then it is refused. */
export function registerIpc(ipcMain: IpcMainLike, calls: Record<string, Handler>, windowOf: (event: unknown) => number | null): void {
  for (const [name, fn] of Object.entries(calls)) {
    ipcMain.handle(`files:${name}`, (event, ...args) => {
      const windowId = windowOf(event)
      if (windowId === null) throw new Error('This call did not come from the app window.')
      return fn(windowId, ...args)
    })
  }
}
