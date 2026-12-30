// The window's state and everything it does with files, with no React in it. Components read `getState()` and call
// the methods; the actions list (actions.ts) calls the same methods through `Commands`.
import type {
  ConflictChoice, Drive, Entry, FileManagerApi, GitPullResult, OperationProgress, OperationResult, PasteCheck, Place, Problem, Result, SearchBatch, Settings
} from '@shared/types'
import { DEFAULT_SETTINGS, viewOf, type ViewMode } from '@shared/types'
import { actionForKey, actionById, isEnabled, oneFolder, type ActionContext, type Commands, type KeyLike } from './actions'
import { baseName, dirName, samePath } from './breadcrumbs'
import { displayName, formatCount, splitName } from './format'
import * as H from './history'
import * as S from './selection'
import { filterHidden, sortEntries } from './sort'

export interface DialogButton {
  id: string
  label: string
  kind: 'primary' | 'danger' | 'secondary' | 'ghost'
  autofocus?: boolean
}

export interface DialogModel {
  title: string
  paragraphs?: string[]
  list?: { primary: string; secondary?: string }[]
  more?: string
  buttons: DialogButton[]
  /** The button that Escape and a click outside press. */
  cancelId: string
}

export interface ToastModel {
  id: number
  text: string
  tone: 'info' | 'error'
}

export interface MenuModel {
  kind: 'item' | 'folder'
  /** Window coordinates (client pixels). */
  x: number
  y: number
}

export interface SearchState {
  id: string
  folder: string
  query: string
  entries: Entry[]
  finished: boolean
  limited: boolean
  skipped: number
}

export interface RenameState {
  path: string
  /** A save is under way: blur and Enter do nothing meanwhile. */
  busy: boolean
  error: string | null
  /** Changes when the field must take the focus again. */
  nonce: number
}

export type FocusTarget = 'list' | 'search' | 'address'

export interface FMState {
  ready: boolean
  settings: Settings
  places: Place[]
  drives: Drive[]
  folder: string | null
  parent: string | null
  /** The listing as the main process gave it. */
  entries: Entry[]
  /** What the list shows: the folder's or the search's entries, without hidden ones unless asked, sorted. */
  rows: Entry[]
  keys: string[]
  loading: boolean
  error: { path: string; message: string } | null
  history: H.History
  sel: S.Selection
  search: SearchState | null
  /** The folder the open menu asked about, and whether it is in a Git repo. */
  git: { folder: string; repo: boolean } | null
  /** The folder that files are being dragged over. */
  dropOn: string | null
  /** Folders in which a Git pull runs. */
  pulling: readonly string[]
  queryText: string
  /** Paths that were cut: shown faded until pasted or replaced. */
  cut: ReadonlySet<string>
  renaming: RenameState | null
  toasts: ToastModel[]
  dialog: DialogModel | null
  /** Changes with every box, so that the next one of a queue opens as a new box and takes the focus. */
  dialogNonce: number
  menu: MenuModel | null
  settingsOpen: boolean
  progress: OperationProgress | null
  scrollRequest: { top: number; nonce: number }
  focusRequest: { target: FocusTarget; nonce: number }
  addressEditing: boolean
  /** Text for the screen-reader live region. */
  announce: string
}

export const LOADING_DELAY_MS = 200
/** The longest rest between two listings of a folder that keeps changing. */
export const MOST_REST_MS = 10_000
export const SEARCH_DELAY_MS = 300
export const SEARCH_FLUSH_MS = 100
export const OPEN_ASK_ABOVE = 10
/** The main process refuses a longer one. */
export const MAX_QUERY = 1000
const REPEATABLE = new Set(['back', 'forward', 'up'])
/** The actions that keys may still run while a message covers the list: none that works on what can't be seen. */
const BEHIND_ERROR = new Set(['back', 'forward', 'up', 'refresh', 'find', 'address', 'new-window'])
const INVALID_NAME = /[\\/:*?"<>|]/

function plural(n: number, one: string, many: string): string {
  return `${n.toLocaleString()} ${n === 1 ? one : many}`
}

export interface NavOptions {
  mode?: 'push' | 'back' | 'forward' | 'replace'
  select?: string[]
  /** The place in the history that Back or Forward goes to. */
  to?: number
}

export class FileManagerStore {
  private state: FMState
  private listeners = new Set<() => void>()
  private navToken = 0
  private refreshSeq = 0
  /** What a refresh was asked to select or rename. A newer refresh that overtakes it does it instead. */
  private wanted: { select?: string[]; rename?: string } | null = null
  private liveScroll = 0
  private loadingTimer: ReturnType<typeof setTimeout> | null = null
  private changedTimer: ReturnType<typeof setTimeout> | null = null
  /** The listings that follow the changes in the open folder; `again`: something changed since the last one began. */
  private following: { again: boolean } | null = null
  /** How the folder in the error note was asked for. */
  private failed: NavOptions = {}
  private searchSeq = 0
  private searchTimer: ReturnType<typeof setTimeout> | null = null
  private flushTimer: ReturnType<typeof setTimeout> | null = null
  private pendingBatch: Entry[] = []
  private pendingMeta: Pick<SearchState, 'finished' | 'limited' | 'skipped'> | null = null
  private dialogQueue: { model: DialogModel; resolve: (id: string) => void }[] = []
  private dialogResolve: ((id: string) => void) | null = null
  private toastSeq = 0
  private typeState: S.TypeAhead = { text: '', at: 0 }
  private byPath = new Map<string, Entry>()
  private unsubscribers: (() => void)[] = []

  constructor(private readonly api: FileManagerApi, private readonly clock: () => number = () => Date.now()) {
    this.state = {
      ready: false, dropOn: null, settings: { ...DEFAULT_SETTINGS }, places: [], drives: [], folder: null, parent: null, entries: [], rows: [], keys: [],
      loading: false, error: null, history: H.startHistory(''), sel: S.emptySelection, search: null, git: null, pulling: [], queryText: '', cut: new Set(),
      renaming: null, toasts: [], dialog: null, dialogNonce: 0, menu: null, settingsOpen: false, progress: null, scrollRequest: { top: 0, nonce: 0 },
      focusRequest: { target: 'list', nonce: 0 }, addressEditing: false, announce: ''
    }
  }

  // ---------- plumbing ----------

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  getState = (): FMState => this.state

  private set(patch: Partial<FMState>): void {
    const prev = this.state
    let next: FMState = { ...prev, ...patch }
    const rowsChanged =
      patch.entries !== undefined || patch.search !== undefined || (patch.settings !== undefined && this.sortOrFilterChanged(prev.settings, next.settings))
    if (rowsChanged) {
      const source = next.search ? next.search.entries : next.entries
      const rows = sortEntries(filterHidden(source, next.settings.showHidden), next.settings.sortKey, next.settings.sortDescending)
      const keys = rows.map((r) => r.path)
      this.byPath = new Map(rows.map((r) => [r.path, r]))
      next = { ...next, rows, keys, sel: S.reconcile(next.sel, this.byPath) }
      if (next.renaming && !this.byPath.has(next.renaming.path)) {
        // what was being renamed is gone: without its field the keys belong to the list again
        next = { ...next, renaming: null, focusRequest: { target: 'list', nonce: next.focusRequest.nonce + 1 } }
      }
    } else if (patch.sel !== undefined) {
      next = { ...next, sel: S.reconcile(next.sel, this.byPath) }
    }
    this.state = next
    for (const l of [...this.listeners]) l()
  }

  private sortOrFilterChanged(a: Settings, b: Settings): boolean {
    return a.sortKey !== b.sortKey || a.sortDescending !== b.sortDescending || a.showHidden !== b.showHidden
  }

  /** What is selected, as entries. */
  selectedEntries(): Entry[] {
    const out: Entry[] = []
    for (const p of this.state.sel.selected) {
      const e = this.byPath.get(p)
      if (e) out.push(e)
    }
    return out
  }

  actionContext(): ActionContext {
    const s = this.state
    const selection = this.selectedEntries()
    const pull = oneFolder(selection, s.folder)
    const there = pull === null || s.places.some((p) => samePath(p.path, pull)) || s.drives.some((d) => samePath(d.path, pull))
    const pinned = s.settings.pinned.some((p) => samePath(p, pull))
    return {
      pinned: pinned ? true : there ? null : false,
      canPull: pull !== null && s.git?.folder === pull && s.git.repo && !s.pulling.includes(pull),
      pullNote: pull === null ? undefined : s.pulling.includes(pull) ? 'Pulling now' : s.git?.folder === pull && !s.git.repo ? 'Not a Git repo' : undefined,
      selection, folder: s.folder, searching: s.search !== null, canBack: H.canBack(s.history),
      canForward: H.canForward(s.history), canUp: s.parent !== null, view: viewOf(s.settings, s.folder), sortKey: s.settings.sortKey,
      sortDescending: s.settings.sortDescending, commands: this.commands
    }
  }

  // ---------- start ----------

  /** Loads what the window needs before its first paint, then opens the first folder. */
  async boot(): Promise<void> {
    // before the settings are asked for: another window may pin something meanwhile
    let pins: readonly string[] | null = null
    let views: Settings['folderViews'] | null = null
    this.unsubscribers.push(
      this.api.onFolderViews((folderViews) => {
        views = folderViews
        this.set({ settings: { ...this.state.settings, folderViews } })
      }),
      this.api.onPins((pinned) => {
        pins = pinned
        this.set({ settings: { ...this.state.settings, pinned } })
      })
    )
    const [settings, start, places] = await Promise.all([this.api.getSettings(), this.api.startFolder(), this.api.places()])
    this.set({ settings: { ...settings, pinned: pins ?? settings.pinned, folderViews: views ?? settings.folderViews }, places, ready: true })
    void this.refreshDrives() // a network drive that does not answer must not hold up the window
    this.unsubscribers.push(
      this.api.onFolderChanged((p) => this.folderChanged(p)),
      this.api.onProgress((p) => this.set({ progress: p })),
      this.api.onProblems((problems) => void this.showProblems(problems)),
      this.api.onSearch((b) => this.searchBatch(b))
    )
    void this.navigate(start, { mode: 'replace' })
  }

  dispose(): void {
    for (const u of this.unsubscribers) u()
    this.unsubscribers = []
  }

  /** `spaceOnly`: most likely only the free space has changed. */
  async refreshDrives(spaceOnly = false): Promise<void> {
    try {
      const drives = await this.api.drives(spaceOnly)
      this.set({ drives })
    } catch {
      /* the drives that were shown stay */
    }
  }

  // ---------- messages ----------

  toast(text: string, tone: 'info' | 'error' = 'info'): void {
    const id = ++this.toastSeq
    // the toasts' own live region says it, errors too; the announce line or a role on the toast would say it twice
    this.set({ toasts: [...this.state.toasts.slice(-3), { id, text, tone }] })
    setTimeout(() => this.dismissToast(id), tone === 'error' ? 9000 : 5000)
  }

  dismissToast(id: number): void {
    if (this.state.toasts.some((t) => t.id === id)) this.set({ toasts: this.state.toasts.filter((t) => t.id !== id) })
  }

  /** Shows a box and answers with the id of the button pressed. Boxes wait for each other. */
  ask(model: DialogModel): Promise<string> {
    return new Promise((resolve) => {
      this.dialogQueue.push({ model, resolve })
      if (!this.state.dialog) this.nextDialog()
    })
  }

  private nextDialog(): void {
    const next = this.dialogQueue.shift()
    this.dialogResolve = next?.resolve ?? null
    this.set({ dialog: next?.model ?? null, dialogNonce: this.state.dialogNonce + 1, menu: null })
  }

  answerDialog(id: string): void {
    const resolve = this.dialogResolve
    this.dialogResolve = null
    resolve?.(id)
    this.nextDialog()
    this.requestFocus('list')
  }

  openSettings(open: boolean): void {
    this.set({ settingsOpen: open, menu: null }) // closing gives the focus back to what opened it (useModal)
  }

  requestFocus(target: FocusTarget): void {
    this.set({ focusRequest: { target, nonce: this.state.focusRequest.nonce + 1 } })
  }

  /** The view of the open folder, remembered for it alone. */
  async setView(view: ViewMode): Promise<void> {
    const { folder, settings } = this.state
    if (folder === null) return
    this.set({ settings: { ...settings, folderViews: { ...settings.folderViews, [folder.toLowerCase()]: view } } })
    const r = await this.api.setFolderView(folder, view)
    if (!r.ok) this.toast(r.error, 'error')
  }

  private settingsTurn = 0

  async setSettings(change: Partial<Settings>): Promise<void> {
    this.set({ settings: { ...this.state.settings, ...change } })
    const turn = ++this.settingsTurn
    const saved = await this.api.setSettings(change)
    if (turn !== this.settingsTurn) return // changed again meanwhile (a slider being dragged): this answer is old
    this.set({ settings: { ...saved, pinned: this.state.settings.pinned, folderViews: this.state.settings.folderViews } }) // these two have their own messages
  }

  // ---------- going to folders ----------

  async navigate(path: string, o: NavOptions = {}): Promise<void> {
    const token = ++this.navToken
    this.wanted = null
    this.stopSearch(false)
    if (this.loadingTimer) clearTimeout(this.loadingTimer)
    this.loadingTimer = setTimeout(() => {
      if (token === this.navToken) this.set({ loading: true })
    }, LOADING_DELAY_MS)
    const result = await this.api.list(path)
    if (token !== this.navToken) return // an older answer: a newer navigation has begun
    if (this.loadingTimer) clearTimeout(this.loadingTimer)
    if (!result.ok) {
      this.failed = o
      if (this.following) this.following.again = true // this navigation made it throw its answer away
      this.set({ loading: false, error: { path, message: result.error } })
      return
    }
    this.failed = {}
    this.following = null
    this.stopSearch(false) // one that was typed while the folder was loading
    const listing = result.value
    const s = this.state
    const mode = o.mode ?? 'push'
    let history: H.History
    let restore: H.HistoryEntry | null = null
    if (s.folder === null || mode === 'replace') {
      history = s.folder === null ? H.startHistory(listing.path) : H.rename(s.history, listing.path)
    } else {
      const remembered = H.remember(s.history, { scrollTop: this.liveScroll, selected: [...s.sel.selected], focus: s.sel.focus })
      if (mode === 'back' || mode === 'forward') {
        history = H.rename(o.to !== undefined ? H.goTo(remembered, o.to) : mode === 'back' ? H.back(remembered) : H.forward(remembered), listing.path)
        restore = H.currentEntry(history)
      } else {
        history = H.push(remembered, listing.path)
      }
    }
    let sel = S.emptySelection
    let top = 0
    if (restore) {
      sel = { selected: new Set(restore.selected), anchor: restore.selected[0] ?? null, focus: restore.focus }
      top = restore.scrollTop
    } else if (o.select && o.select.length > 0) {
      sel = S.selectMany(o.select)
    }
    this.liveScroll = top
    this.set({
      folder: listing.path, parent: listing.parent, entries: listing.entries, error: null, loading: false, history, sel, queryText: '',
      renaming: null, addressEditing: false, menu: null, scrollRequest: { top, nonce: s.scrollRequest.nonce + 1 }
    })
    const shown = this.state.rows.length
    this.set({ announce: `${baseName(listing.path)}, ${formatCount(shown)}` })
    void this.api.watch(listing.path, listing.modified)
  }

  back(): void {
    this.step('back', -1)
  }

  forward(): void {
    this.step('forward', 1)
  }

  private step(mode: 'back' | 'forward', by: number): void {
    const h = this.state.history
    // a folder on the way that could not be opened (deleted, a drive that is off) must not block the ones behind it
    const past = this.failed.mode === mode && this.failed.to !== undefined ? this.failed.to + by : h.index + by
    const to = h.entries[past] ? past : h.index + by
    const t = h.entries[to]
    if (t) void this.navigate(t.path, { mode, to })
  }

  up(): void {
    const { parent, folder } = this.state
    if (parent !== null && folder !== null) void this.navigate(parent, { select: [folder] })
  }

  /** The list reports where it is scrolled, so Back can return there. */
  reportScroll(top: number): void {
    this.liveScroll = top
  }

  dismissError(): void {
    const s = this.state
    if (s.folder !== null) {
      // the open folder itself is gone: its old list must not come back
      if (s.error && samePath(s.error.path, s.folder)) void this.leave(s.folder)
      else this.set({ error: null, loading: false })
      return
    }
    this.set({ error: null })
    void this.navigate(this.homePath())
  }

  private homePath(): string {
    return this.state.places[0]?.path ?? 'C:\\'
  }

  /** Goes to the nearest folder above that can still be opened, else home. The message stays until then. */
  private async leave(folder: string): Promise<void> {
    const token = this.navToken
    let path = dirName(folder)
    while (path !== null && !(await this.api.list(path)).ok) path = dirName(path)
    if (token === this.navToken) await this.navigate(path ?? this.homePath())
  }

  retryError(): void {
    const e = this.state.error
    if (e) void this.navigate(e.path, this.state.folder === null ? { mode: 'replace' } : this.failed)
  }

  setAddressEditing(on: boolean): void {
    if (this.state.addressEditing !== on) this.set({ addressEditing: on })
  }

  /** Updates the listing without moving anything: selection and scroll stay. `follow`: only because Windows told about a change. */
  async refresh(o: { select?: string[]; rename?: string; follow?: boolean } = {}): Promise<void> {
    const folder = this.state.folder
    if (folder === null) return
    if (o.select || o.rename) this.wanted = o
    const seq = ++this.refreshSeq
    const nav = this.navToken
    const result = await this.api.list(folder, o.follow === true)
    if (seq !== this.refreshSeq || nav !== this.navToken || !samePath(this.state.folder, folder)) return
    const want = this.wanted ?? {}
    this.wanted = null
    if (!result.ok) {
      this.failed = {}
      this.set({ error: { path: folder, message: result.error } })
      return
    }
    const { error } = this.state
    // a note about another folder stays until it is answered
    const patch: Partial<FMState> = { entries: result.value.entries, parent: result.value.parent, error: error && !samePath(error.path, folder) ? error : null }
    const here = new Set(want.select ? result.value.entries.map((e) => e.path) : [])
    const select = (want.select ?? []).filter((p) => here.has(p))
    if (select.length > 0) patch.sel = S.selectMany(select)
    this.set(patch)
    if (want.rename && this.byPath.has(want.rename)) this.set({ renaming: { path: want.rename, busy: false, error: null, nonce: 1 } })
    this.set({ announce: formatCount(this.state.rows.length) })
  }

  private folderChanged(path: string): void {
    if (!samePath(path, this.state.folder)) return
    if (this.changedTimer) clearTimeout(this.changedTimer)
    this.changedTimer = setTimeout(() => {
      if (this.following) this.following.again = true
      else void this.follow()
    }, 200)
  }

  /**
   * One listing at a time, and a rest as long as it took. In a slow folder that keeps changing, a new one for every change would
   * throw away each answer before it is shown, and all of them together would leave nothing of the drive to a copy.
   */
  private async follow(): Promise<void> {
    const me = { again: true }
    this.following = me
    try {
      while (me.again && this.following === me) {
        me.again = false
        const from = this.clock()
        await this.refresh({ follow: true })
        const rest = Math.min(Math.max(this.clock() - from, 0), MOST_REST_MS)
        await new Promise((r) => setTimeout(r, rest))
      }
    } finally {
      if (this.following === me) this.following = null
    }
  }

  // ---------- selection ----------

  clickItem(path: string, mods: S.Mods): void {
    this.set({ sel: S.click(this.state.sel, this.state.keys, path, mods), menu: null })
  }

  /** A drag starts on this item: the selection goes along when the item is part of it, else the item alone. */
  async dragOut(path: string): Promise<void> {
    const { sel, keys } = this.state
    const others = sel.selected.has(path) ? keys.filter((k) => k !== path && sel.selected.has(k)) : []
    const r = await this.api.dragOut([path, ...others])
    if (!r.ok) this.toast(r.error, 'error')
  }

  dragCancel(): void {
    void this.api.dragCancel()
  }

  clearSelection(): void {
    if (this.state.sel.selected.size > 0 || this.state.sel.focus !== null) this.set({ sel: S.emptySelection })
  }

  moveFocus(key: S.NavKey, o: S.NavOptions): void {
    this.set({ sel: S.navigate(this.state.sel, this.state.keys, key, o) })
  }

  toggleFocused(): void {
    this.set({ sel: S.toggleFocus(this.state.sel) })
  }

  selectAll(): void {
    this.set({ sel: S.selectAll(this.state.keys) })
  }

  typeAhead(ch: string): void {
    const s = this.state
    const names = s.rows.map((r) => displayName(r, s.settings.showExtensions))
    const at = s.sel.focus !== null ? s.keys.indexOf(s.sel.focus) : -1
    const r = S.typeAhead(this.typeState, ch, this.clock(), names, at)
    this.typeState = r.state
    const target = r.index >= 0 ? s.keys[r.index] : undefined
    if (target !== undefined) this.set({ sel: S.only(target) })
  }

  // ---------- menus ----------

  contextOnItem(path: string, x: number, y: number): void {
    const s = this.state
    const sel = s.sel.selected.has(path) ? { ...s.sel, focus: path } : S.only(path)
    this.set({ sel, menu: { kind: 'item', x, y } })
    void this.lookForGit()
  }

  contextOnEmpty(x: number, y: number): void {
    this.set({ sel: S.emptySelection, menu: { kind: 'folder', x, y } })
    void this.lookForGit()
  }

  /** Shift+F10 or the Menu key: the menu of what the keyboard is on, placed by the list. */
  contextFromKeyboard(x: number, y: number): void {
    if (this.state.sel.selected.size > 0) this.set({ menu: { kind: 'item', x, y } })
    else this.set({ menu: { kind: 'folder', x, y } })
    void this.lookForGit()
  }

  /** The menu opens at once; Git pull in it lights up when the answer says that the folder is in a repo. */
  private async lookForGit(): Promise<void> {
    const folder = oneFolder(this.selectedEntries(), this.state.folder)
    if (folder === null) return
    this.set({ git: null }) // an earlier answer may be out of date
    const repo = await this.api.gitRepo(folder).catch(() => false)
    if (oneFolder(this.selectedEntries(), this.state.folder) === folder) this.set({ git: { folder, repo } })
  }

  closeMenu(): void {
    if (this.state.menu) this.set({ menu: null })
  }

  runAction(id: string): void {
    const a = actionById(id)
    const c = this.actionContext()
    this.set({ menu: null })
    if (a && isEnabled(a, c)) a.run(c)
  }

  /** A key press anywhere in the window. True when an action ran (the caller then prevents the default). */
  handleKey(e: KeyLike): boolean {
    const a = actionForKey(e, this.actionContext())
    if (!a || (this.state.error && !BEHIND_ERROR.has(a.id))) return false
    // a key held down moves through folders, but never pastes, opens or creates again and again
    if (e.repeat && !REPEATABLE.has(a.id)) return true
    a.run(this.actionContext())
    return true
  }

  /** Escape outside a field: closes the message about a folder that could not be opened, else ends a search. */
  handleEscape(): boolean {
    if (this.state.error && this.state.folder !== null) {
      this.dismissError()
      this.requestFocus('list')
      return true
    }
    if (this.state.search || this.state.queryText !== '') {
      this.endSearch(true)
      return true
    }
    return false
  }

  // ---------- the commands ----------

  readonly commands: Commands = {
    back: () => this.back(),
    forward: () => this.forward(),
    up: () => this.up(),
    refresh: () => {
      const { error, folder } = this.state
      if (error && folder !== null && !samePath(error.path, folder)) this.set({ error: null })
      void this.refresh()
    },
    open: () => void this.openSelected(),
    openContaining: () => this.openContaining(),
    newFolder: () => void this.newFolder(),
    cut: () => void this.clipboard('move'),
    copy: () => void this.clipboard('copy'),
    paste: () => void this.paste(),
    rename: () => this.startRename(),
    remove: () => void this.remove(),
    selectAll: () => this.selectAll(),
    copyPath: () => void this.copyPath(),
    showInExplorer: () => void this.showInExplorer(),
    newWindow: () => {
      if (this.state.folder) void this.api.newWindow(this.state.folder)
    },
    gitPull: () => void this.gitPull(),
    pin: (on) => {
      const folder = oneFolder(this.selectedEntries(), this.state.folder)
      if (folder !== null) void this.pin(folder, on)
    },
    focusSearch: () => this.requestFocus('search'),
    focusAddress: () => this.set({ addressEditing: true }),
    sortBy: (key) => {
      const s = this.state.settings
      void this.setSettings(s.sortKey === key ? { sortDescending: !s.sortDescending } : { sortKey: key, sortDescending: false })
    },
    setView: (view) => void this.setView(view)
  }

  async openSelected(): Promise<void> {
    const items = this.selectedEntries()
    if (items.length === 0) return
    if (items.length === 1 && items[0]?.isFolder) {
      void this.navigate(items[0].path)
      return
    }
    if (items.length > OPEN_ASK_ABOVE) {
      const answer = await this.ask({
        title: `Open ${items.length} items?`,
        paragraphs: [`Each one opens in its own program, which can slow your PC down.`],
        buttons: [{ id: 'cancel', label: 'Cancel', kind: 'secondary' }, { id: 'open', label: `Open ${items.length} items`, kind: 'primary', autofocus: true }],
        cancelId: 'cancel'
      })
      if (answer !== 'open') return
    }
    for (const item of items) {
      const r = await this.api.open(item.path)
      if (!r.ok) {
        this.toast(r.error, 'error')
        return
      }
      if (r.value.folder) {
        void this.navigate(r.value.folder)
        return
      }
    }
  }

  openContaining(): void {
    const item = this.selectedEntries()[0]
    const dir = item ? dirName(item.path) : null
    if (item && dir) void this.navigate(dir, { select: [item.path] })
  }

  private async clipboard(mode: 'copy' | 'move'): Promise<void> {
    const paths = this.selectedEntries().map((e) => e.path)
    if (paths.length === 0) return
    const r = await this.api.clipboardSet(mode, paths)
    if (!r.ok) {
      this.toast(r.error, 'error')
      return
    }
    this.set({ cut: mode === 'move' ? new Set(paths) : new Set() })
    this.toast(mode === 'move' ? `${plural(paths.length, 'item', 'items')} ready to move. Open the folder and paste.` : `${plural(paths.length, 'item', 'items')} copied.`)
  }

  async newFolder(): Promise<void> {
    const folder = this.state.folder
    if (folder === null) return
    if (this.state.search) this.stopSearch(true)
    const r = await this.api.newFolder(folder)
    if (!r.ok) {
      this.toast(r.error, 'error')
      return
    }
    await this.refresh({ select: [r.value], rename: r.value })
  }

  async paste(): Promise<void> {
    const target = this.state.folder
    if (target === null) return
    const checked = await this.api.pasteCheck(target)
    if (!checked.ok) {
      this.toast(checked.error, 'error')
      return
    }
    const check = checked.value
    if (check === null || check.sources.length === 0) {
      this.toast('There are no files to paste. Copy or cut something first.')
      return
    }
    if (check.mode === 'move' && check.sources.every((p) => samePath(dirName(p), check.target))) {
      this.toast('Those items are already in this folder.')
      return
    }
    const choice = await this.choiceFor(check)
    if (choice === null) return
    const result = await this.api.paste(check, choice)
    // what was skipped is still where it was
    // (of several with the same name the first one is moved, and the others are in the list of problems)
    const skipped = new Set(choice === 'skip' ? check.conflicts.filter((c) => !c.severalSources).map((c) => c.name.toLowerCase()) : [])
    const moved = check.mode === 'move' ? check.sources.filter((p) => !skipped.has(baseName(p).toLowerCase())) : []
    await this.finish(result, { gone: moved, select: true, clearCut: check.mode === 'move' })
  }

  /** Files were let go over `target`. They are copied, whatever they came from: the originals stay. */
  async drop(files: readonly File[], target: string): Promise<void> {
    const paths = files.map((f) => this.api.pathOf(f)).filter((p) => p !== '')
    if (paths.length < files.length || paths.length === 0) {
      this.toast(paths.length === 0 ? 'That is not a file on this PC, so it cannot be copied here.' : 'Some of it is not a file on this PC and was left out.', 'error')
      if (paths.length === 0) return
    }
    const checked = await this.api.dropCheck(paths, target)
    if (!checked.ok) {
      this.toast(checked.error, 'error')
      return
    }
    const check = checked.value
    if (check.sources.length === 0) {
      this.toast('Those items are already in this folder.')
      return
    }
    const choice = await this.choiceFor(check)
    if (choice === null) return
    const result = await this.api.paste(check, choice)
    const here = samePath(check.target, this.state.folder)
    if (!here && result.ok && result.value.created.length > 0) {
      this.toast(`${plural(result.value.created.length, 'item', 'items')} copied to ${baseName(check.target) || check.target}.`)
    }
    await this.finish(result, { gone: [], select: here, clearCut: false })
  }

  /** The folder under a drag, to mark it. */
  dropOver(target: string | null): void {
    if (this.state.dropOn !== target) this.set({ dropOn: target })
  }

  private async choiceFor(check: PasteCheck): Promise<ConflictChoice | null> {
    return check.conflicts.length > 0 ? this.askConflict(check) : 'keep-both'
  }

  private async askConflict(check: PasteCheck): Promise<ConflictChoice | null> {
    const names = check.conflicts.map((c) => c.name)
    const shown = names.slice(0, 8)
    const more = names.length - shown.length
    const several = check.conflicts.filter((c) => c.severalSources).length
    const taken = names.length - several
    const same = 'have the same name. Keep both gives them numbers, such as “Name (2)”. Otherwise only the first one goes there.'
    const answer = await this.ask({
      title: taken === 0 ? 'Several items have the same name' : names.length === 1 ? 'This name is already taken' : `${names.length} names are already taken`,
      paragraphs: taken === 0 ? [`Some of the items for ${check.target} ${same}`] : [
        `${check.target} already has ${taken === 1 ? 'an item' : 'items'} with the same ${taken === 1 ? 'name' : 'names'}.`,
        ...(several > 0 ? [`Also, some of the new items ${same}`] : []),
        'Replace puts the old files in the Recycle Bin, so you can get them back. Folders are never merged: with Replace, a folder is kept as a copy named “Name (2)”.'
      ],
      list: shown.map((n) => ({ primary: n })),
      more: more > 0 ? `and ${more.toLocaleString()} more` : undefined,
      buttons: [
        { id: 'cancel', label: 'Cancel', kind: 'ghost' },
        { id: 'skip', label: 'Skip', kind: 'secondary' },
        ...(taken > 0 ? [{ id: 'replace', label: 'Replace', kind: 'secondary' } as const] : []),
        { id: 'keep-both', label: 'Keep both', kind: 'primary', autofocus: true }
      ],
      cancelId: 'cancel'
    })
    return answer === 'replace' || answer === 'skip' || answer === 'keep-both' ? answer : null
  }

  async remove(): Promise<void> {
    // The paths are taken now: what is selected when the person confirms does not change what is deleted.
    const paths = this.selectedEntries().map((e) => e.path)
    if (paths.length === 0) return
    const only = paths.length === 1 ? baseName(paths[0] as string) : null
    const answer = await this.ask({
      title: only ? `Delete “${only}”?` : `Delete ${paths.length.toLocaleString()} items?`,
      paragraphs: [`${only ? 'It goes' : 'They go'} to the Recycle Bin. You can put ${only ? 'it' : 'them'} back from there.`],
      buttons: [{ id: 'cancel', label: 'Cancel', kind: 'secondary' }, { id: 'delete', label: 'Delete', kind: 'danger', autofocus: true }],
      cancelId: 'cancel'
    })
    if (answer !== 'delete') return
    const result = await this.api.recycle(paths)
    await this.finish(result, { gone: paths, select: false, clearCut: false })
  }

  /** After a copy, a move or a delete: refresh, select the result, list what failed. */
  private async finish(result: Result<OperationResult>, o: { gone: string[]; select: boolean; clearCut: boolean }): Promise<void> {
    if (!result.ok) {
      this.toast(result.error, 'error')
      return
    }
    const v = result.value
    const failed = new Set(v.problems.map((p) => p.path.toLowerCase()))
    const goneNow = o.gone.filter((p) => !failed.has(p.toLowerCase()))
    if (this.state.search) {
      // after Cancel it is not known which ones are gone, so the search looks again
      if (v.cancelled && o.gone.length > 0) this.startSearch()
      else this.removeFromSearch(goneNow)
    }
    if (o.clearCut && !v.cancelled) this.set({ cut: new Set() })
    await this.refresh(o.select && v.created.length > 0 ? { select: v.created } : {})
    void this.refreshDrives()
    if (v.cancelled) this.toast('Cancelled. What was already done stays done.')
    if (v.problems.length > 0) await this.showProblems(v.problems)
  }

  private removeFromSearch(paths: string[]): void {
    const search = this.state.search
    if (!search || paths.length === 0) return
    const gone = new Set(paths.map((p) => p.toLowerCase()))
    const goneFolders = paths.map((p) => `${p.toLowerCase()}\\`)
    const entries = search.entries.filter((e) => {
      const k = e.path.toLowerCase()
      return !gone.has(k) && !goneFolders.some((f) => k.startsWith(f))
    })
    this.set({ search: { ...search, entries } })
  }

  async showProblems(problems: Problem[]): Promise<void> {
    const shown = problems.slice(0, 100)
    await this.ask({
      title: problems.length === 1 ? 'One thing did not work' : `${problems.length.toLocaleString()} things did not work`,
      paragraphs: [problems.length === 1 ? 'What happened is under its name:' : 'What happened to each of these is under its name:'],
      list: shown.map((p) => ({ primary: p.path, secondary: p.reason })),
      more: problems.length > shown.length ? `and ${(problems.length - shown.length).toLocaleString()} more` : undefined,
      buttons: [{ id: 'ok', label: 'OK', kind: 'primary', autofocus: true }],
      cancelId: 'ok'
    })
  }

  cancelOperation(): void {
    const p = this.state.progress
    if (p) void this.api.cancelOperation(p.id)
  }

  async copyPath(): Promise<void> {
    const items = this.selectedEntries()
    const paths = items.length > 0 ? items.map((e) => e.path) : this.state.folder ? [this.state.folder] : []
    if (paths.length === 0) return
    await this.api.copyPathText(paths)
    this.toast(paths.length === 1 ? 'Path copied.' : `${paths.length.toLocaleString()} paths copied.`)
  }

  async showInExplorer(): Promise<void> {
    const first = this.selectedEntries()[0]
    const path = first?.path ?? this.state.folder
    if (path) await this.api.showInExplorer(path)
  }

  // ---------- the sidebar's pinned folders ----------

  async pin(folder: string, on: boolean): Promise<void> {
    const r = await this.api.pin(folder, on)
    if (!r.ok) this.toast(r.error, 'error')
    if (!on) this.requestFocus('list') // the button that had the focus may be gone
  }

  async openWindow(folder: string): Promise<void> {
    try {
      await this.api.newWindow(folder)
    } catch {
      this.toast('That folder could not be opened. It may have been moved, renamed or deleted.', 'error')
    }
  }

  // ---------- Git ----------

  async gitPull(): Promise<void> {
    const folder = oneFolder(this.selectedEntries(), this.state.folder)
    if (folder === null || this.state.pulling.includes(folder)) return
    this.set({ pulling: [...this.state.pulling, folder] })
    const r = await this.api.gitPull(folder).catch((): Result<GitPullResult> => ({ ok: false, error: 'Git could not pull.' }))
    this.set({ pulling: this.state.pulling.filter((f) => f !== folder) })
    void this.refresh()
    if (r.ok) {
      const { name, commits } = r.value
      this.toast(commits === null ? `${name}: pulled.` : commits === 0 ? `${name} was already up to date.` : `${name}: pulled ${plural(commits, 'new commit', 'new commits')}.`)
      return
    }
    const [reason = '', ...said] = r.error.split('\n')
    await this.ask({
      title: `Git pull did not work in “${baseName(folder)}”`,
      paragraphs: said.length > 0 ? [reason, 'Git said:'] : [reason],
      list: said.length > 0 ? said.map((line) => ({ primary: line })) : undefined,
      buttons: [{ id: 'ok', label: 'OK', kind: 'primary', autofocus: true }],
      cancelId: 'ok'
    })
  }

  // ---------- renaming ----------

  startRename(): void {
    const items = this.selectedEntries()
    if (items.length !== 1 || !items[0]) return
    this.set({ renaming: { path: items[0].path, busy: false, error: null, nonce: 1 }, menu: null })
  }

  cancelRename(): void {
    if (!this.state.renaming) return
    this.set({ renaming: null })
    this.requestFocus('list')
  }

  /** Saves the name typed in the field. Safe to call twice (Enter, then the blur that follows). */
  async commitRename(newName: string): Promise<void> {
    const r = this.state.renaming
    if (!r || r.busy) return
    const entry = this.byPath.get(r.path)
    if (!entry) {
      this.set({ renaming: null })
      return
    }
    const name = newName.trim()
    // untouched, also when the name begins with a space, which would be cut off
    if (name === entry.name || newName === entry.name) {
      this.cancelRename()
      return
    }
    const fail = (error: string): void => this.set({ renaming: { ...r, busy: false, error, nonce: r.nonce + 1 } })
    if (name === '') return fail('A name cannot be empty.')
    if (INVALID_NAME.test(name)) return fail('A name cannot have any of these: \\ / : * ? " < > |')
    if (/[. ]$/.test(name)) return fail('A name cannot end with a dot or a space.')
    this.set({ renaming: { ...r, busy: true, error: null } })
    const oldExt = splitName(entry.name, entry.isFolder).ext.toLowerCase()
    const newExt = splitName(name, entry.isFolder).ext.toLowerCase()
    if (!entry.isFolder && oldExt !== newExt) {
      const answer = await this.ask({
        title: 'Change the file name extension?',
        paragraphs: ['If you change the extension, the file may stop opening in its program.'],
        buttons: [{ id: 'keep', label: 'Keep editing', kind: 'secondary' }, { id: 'change', label: 'Change it', kind: 'primary', autofocus: true }],
        cancelId: 'keep'
      })
      if (answer !== 'change') {
        const cur = this.state.renaming
        if (cur) this.set({ renaming: { ...cur, busy: false, nonce: cur.nonce + 1 } })
        return
      }
    }
    const result = await this.api.rename(r.path, name)
    if (!result.ok) {
      const cur = this.state.renaming
      if (cur) this.set({ renaming: { ...cur, busy: false, error: result.error, nonce: cur.nonce + 1 } })
      else this.toast(result.error, 'error')
      return
    }
    this.set({ history: H.moved(this.state.history, r.path, result.value) })
    const search = this.state.search
    if (search) {
      const inside = `${r.path}\\`
      const entries = search.entries.map((e) => {
        if (e.path === r.path) return { ...e, name, path: result.value }
        return e.path.startsWith(inside) ? { ...e, path: `${result.value}\\${e.path.slice(inside.length)}` } : e
      })
      this.set({ search: { ...search, entries }, renaming: null, sel: S.only(result.value) })
    } else {
      this.set({ renaming: null })
      await this.refresh({ select: [result.value] })
    }
    this.requestFocus('list')
  }

  // ---------- search ----------

  setQueryText(text: string): void {
    this.set({ queryText: text })
    if (this.searchTimer) clearTimeout(this.searchTimer)
    if (text.trim() === '') {
      if (this.state.search) this.stopSearch(true)
      return
    }
    this.searchTimer = setTimeout(() => this.startSearch(), SEARCH_DELAY_MS)
  }

  submitSearch(): void {
    if (this.searchTimer) clearTimeout(this.searchTimer)
    if (this.state.queryText.trim() !== '') this.startSearch()
  }

  private startSearch(): void {
    const folder = this.state.folder
    const query = this.state.queryText.trim().slice(0, MAX_QUERY)
    if (folder === null || query === '') return
    const id = `s${++this.searchSeq}`
    this.pendingBatch = []
    this.pendingMeta = null
    this.set({ search: { id, folder, query, entries: [], finished: false, limited: false, skipped: 0 }, renaming: null, announce: `Searching for ${query}` })
    this.api.searchStart(id, folder, query).catch(() => {
      const search = this.state.search
      if (search?.id !== id) return
      this.set({ search: { ...search, finished: true } })
      this.toast('The search could not be started.', 'error')
    })
  }

  private searchBatch(b: SearchBatch): void {
    const search = this.state.search
    if (!search || b.id !== search.id) return // another search's answer
    this.pendingBatch.push(...b.entries)
    this.pendingMeta = { finished: b.finished, limited: b.limited, skipped: b.skippedFolders }
    if (b.finished) this.flushSearch()
    else if (!this.flushTimer) this.flushTimer = setTimeout(() => this.flushSearch(), SEARCH_FLUSH_MS)
  }

  private flushSearch(): void {
    if (this.flushTimer) clearTimeout(this.flushTimer)
    this.flushTimer = null
    const search = this.state.search
    if (!search) return
    const meta = this.pendingMeta ?? { finished: search.finished, limited: search.limited, skipped: search.skipped }
    const entries = this.pendingBatch.length > 0 ? search.entries.concat(this.pendingBatch) : search.entries
    this.pendingBatch = []
    this.pendingMeta = null
    this.set({ search: { ...search, ...meta, entries } })
    if (meta.finished) {
      const n = this.state.rows.length
      this.set({ announce: n === 0 ? (entries.length > 0 ? 'Only hidden items match' : 'No results') : `${n.toLocaleString()} ${n === 1 ? 'result' : 'results'}` })
    }
  }

  /** Esc or the X in the field: back to the folder. */
  endSearch(focusList: boolean): void {
    this.stopSearch(true)
    if (focusList) this.requestFocus('list')
  }

  private stopSearch(clearText: boolean): void {
    if (this.searchTimer) clearTimeout(this.searchTimer)
    if (this.flushTimer) clearTimeout(this.flushTimer)
    this.searchTimer = null
    this.flushTimer = null
    this.pendingBatch = []
    this.pendingMeta = null
    const had = this.state.search !== null
    if (had) void this.api.searchStop()
    if (had || clearText) this.set({ search: null, queryText: clearText ? '' : this.state.queryText })
  }

  /** The path shown for a row in the Folder column. */
  folderOf(entry: Entry): string {
    return dirName(entry.path) ?? entry.path
  }
}
