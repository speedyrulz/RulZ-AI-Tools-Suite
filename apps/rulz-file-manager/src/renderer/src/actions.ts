// Every command of the window is one entry here: its name, icon, key, where it shows, when it applies and what it does.
// The toolbar, the right-click menu and the keyboard all read this list, so a new RulZ function is one more entry.
import type { LucideIcon } from 'lucide-react'
import {
  ArrowLeft, ArrowRight, ArrowUp, ArrowUpDown, ClipboardPaste, Copy, ExternalLink, FolderInput, FolderOpen,
  FolderPlus, GitBranch, Image as ImageIcon, LayoutList, Link, ListChecks, Pencil, Pin, PinOff, RefreshCw, Scissors, Search, SquareArrowOutUpRight, Trash2
} from 'lucide-react'
import type { Entry, SortKey, ViewMode } from '@shared/types'

/** What an action can do. The window's controller implements it. */
export interface Commands {
  back(): void
  forward(): void
  up(): void
  refresh(): void
  open(): void
  openContaining(): void
  newFolder(): void
  cut(): void
  copy(): void
  paste(): void
  rename(): void
  remove(): void
  selectAll(): void
  copyPath(): void
  showInExplorer(): void
  newWindow(): void
  gitPull(): void
  pin(on: boolean): void
  focusSearch(): void
  focusAddress(): void
  sortBy(key: SortKey): void
  setView(view: ViewMode): void
}

/** What an action may look at. */
export interface ActionContext {
  readonly selection: readonly Entry[]
  readonly folder: string | null
  readonly searching: boolean
  readonly canBack: boolean
  readonly canForward: boolean
  readonly canUp: boolean
  readonly view: ViewMode
  readonly sortKey: SortKey
  readonly sortDescending: boolean
  /** Is the folder pinned to the sidebar? null when it cannot be: it is there already, or it is not one folder. */
  readonly pinned: boolean | null
  /** The folder that Git pull would work in is in a Git repo, and no pull runs there. */
  readonly canPull: boolean
  /** Why Git pull cannot run there, once that is known. */
  readonly pullNote?: string
  readonly commands: Commands
}

export type ActionGroup = 'navigate' | 'new' | 'clipboard' | 'edit' | 'open' | 'path' | 'sort' | 'view' | 'find' | 'git'
export type Surface = 'nav' | 'main' | 'sort' | 'view' | 'item-menu' | 'folder-menu'

export interface Action {
  id: string
  label: string
  /** A shorter name for narrow buttons (the label is still the tooltip). */
  short?: string
  icon: LucideIcon
  /** Key combinations, as "Ctrl+Shift+N". The first one is shown. */
  keys: readonly string[]
  group: ActionGroup
  danger?: boolean
  surfaces: readonly Surface[]
  /** Does it apply now? An action that does not apply is not offered. */
  when(c: ActionContext): boolean
  /** An action that applies but cannot run yet is shown dimmed. */
  enabled?(c: ActionContext): boolean
  /** A few words in the menu beside the name, such as why it is dimmed. */
  note?(c: ActionContext): string | undefined
  /** For a choice among several (sort key, view): is this one the current one? */
  checked?(c: ActionContext): boolean
  run(c: ActionContext): void
}

const always = (): boolean => true
const hasSelection = (c: ActionContext): boolean => c.selection.length > 0
const hasFolder = (c: ActionContext): boolean => c.folder !== null

/** Git pull and Pin work on the one selected folder, or in the open one when nothing is selected. */
export function oneFolder(selection: readonly Entry[], folder: string | null): string | null {
  if (selection.length === 0) return folder
  const only = selection.length === 1 ? selection[0] : undefined
  return only?.isFolder ? only.path : null
}

const SORT_LABELS: Record<SortKey, string> = { name: 'Name', modified: 'Date modified', type: 'Type', size: 'Size' }
const SORT_ICON: Record<SortKey, LucideIcon> = { name: ArrowUpDown, modified: ArrowUpDown, type: ArrowUpDown, size: ArrowUpDown }

function sortAction(key: SortKey): Action {
  return {
    id: `sort-${key}`, label: SORT_LABELS[key], icon: SORT_ICON[key], keys: [], group: 'sort', surfaces: ['sort', 'folder-menu'],
    when: always, checked: (c) => c.sortKey === key, run: (c) => c.commands.sortBy(key)
  }
}

export const ACTIONS: readonly Action[] = [
  { id: 'back', label: 'Back', icon: ArrowLeft, keys: ['Alt+ArrowLeft', 'Backspace'], group: 'navigate', surfaces: ['nav'], when: always, enabled: (c) => c.canBack, run: (c) => c.commands.back() },
  { id: 'forward', label: 'Forward', icon: ArrowRight, keys: ['Alt+ArrowRight'], group: 'navigate', surfaces: ['nav'], when: always, enabled: (c) => c.canForward, run: (c) => c.commands.forward() },
  { id: 'up', label: 'Up to the folder above', icon: ArrowUp, keys: ['Alt+ArrowUp'], group: 'navigate', surfaces: ['nav'], when: always, enabled: (c) => c.canUp, run: (c) => c.commands.up() },
  { id: 'refresh', label: 'Refresh', icon: RefreshCw, keys: ['F5', 'Ctrl+R'], group: 'navigate', surfaces: ['nav', 'folder-menu'], when: hasFolder, run: (c) => c.commands.refresh() },

  { id: 'open', label: 'Open', icon: FolderOpen, keys: ['Enter'], group: 'open', surfaces: ['item-menu'], when: hasSelection, run: (c) => c.commands.open() },
  {
    id: 'open-containing', label: 'Open the folder it is in', icon: FolderInput, keys: [], group: 'open', surfaces: ['item-menu'],
    when: (c) => c.searching && c.selection.length === 1, run: (c) => c.commands.openContaining()
  },

  { id: 'new-folder', label: 'New folder', icon: FolderPlus, keys: ['Ctrl+Shift+N'], group: 'new', surfaces: ['main', 'folder-menu'], when: hasFolder, run: (c) => c.commands.newFolder() },
  { id: 'cut', label: 'Cut', icon: Scissors, keys: ['Ctrl+X'], group: 'clipboard', surfaces: ['main', 'item-menu'], when: always, enabled: hasSelection, run: (c) => c.commands.cut() },
  { id: 'copy', label: 'Copy', icon: Copy, keys: ['Ctrl+C'], group: 'clipboard', surfaces: ['main', 'item-menu'], when: always, enabled: hasSelection, run: (c) => c.commands.copy() },
  { id: 'paste', label: 'Paste', icon: ClipboardPaste, keys: ['Ctrl+V'], group: 'clipboard', surfaces: ['main', 'folder-menu'], when: always, enabled: hasFolder, run: (c) => c.commands.paste() },
  { id: 'rename', label: 'Rename', icon: Pencil, keys: ['F2'], group: 'edit', surfaces: ['main', 'item-menu'], when: always, enabled: (c) => c.selection.length === 1, run: (c) => c.commands.rename() },
  { id: 'delete', label: 'Delete', icon: Trash2, keys: ['Delete'], group: 'edit', danger: true, surfaces: ['main', 'item-menu'], when: always, enabled: hasSelection, run: (c) => c.commands.remove() },
  { id: 'select-all', label: 'Select all', icon: ListChecks, keys: ['Ctrl+A'], group: 'edit', surfaces: [], when: always, run: (c) => c.commands.selectAll() },

  { id: 'copy-path', label: 'Copy path', icon: Link, keys: ['Ctrl+Shift+C'], group: 'path', surfaces: ['item-menu', 'folder-menu'], when: always, enabled: (c) => c.selection.length > 0 || c.folder !== null, run: (c) => c.commands.copyPath() },
  {
    id: 'show-in-explorer', label: 'Show in Windows File Explorer', icon: ExternalLink, keys: [], group: 'path', surfaces: ['item-menu', 'folder-menu'], when: always,
    enabled: (c) => c.selection.length > 0 || c.folder !== null, run: (c) => c.commands.showInExplorer()
  },
  { id: 'pin', label: 'Pin to sidebar', icon: Pin, keys: [], group: 'path', surfaces: ['item-menu', 'folder-menu'], when: (c) => c.pinned === false, run: (c) => c.commands.pin(true) },
  { id: 'unpin', label: 'Unpin from sidebar', icon: PinOff, keys: [], group: 'path', surfaces: ['item-menu', 'folder-menu'], when: (c) => c.pinned === true, run: (c) => c.commands.pin(false) },
  {
    id: 'git-pull', label: 'Git pull', icon: GitBranch, keys: [], group: 'git', surfaces: ['item-menu', 'folder-menu'],
    when: (c) => oneFolder(c.selection, c.folder) !== null, enabled: (c) => c.canPull, note: (c) => c.pullNote, run: (c) => c.commands.gitPull()
  },
  { id: 'new-window', label: 'New window', icon: SquareArrowOutUpRight, keys: ['Ctrl+N'], group: 'new', surfaces: [], when: hasFolder, run: (c) => c.commands.newWindow() },
  { id: 'find', label: 'Search in this folder', icon: Search, keys: ['Ctrl+F', 'F3'], group: 'find', surfaces: [], when: hasFolder, run: (c) => c.commands.focusSearch() },
  { id: 'address', label: 'Edit the address', icon: Link, keys: ['Ctrl+L', 'Alt+D'], group: 'find', surfaces: [], when: always, run: (c) => c.commands.focusAddress() },

  sortAction('name'), sortAction('modified'), sortAction('type'), sortAction('size'),
  { id: 'view-details', label: 'Details', icon: LayoutList, keys: ['Ctrl+Shift+6'], group: 'view', surfaces: ['view'], when: always, checked: (c) => c.view === 'details', run: (c) => c.commands.setView('details') },
  { id: 'view-icons', label: 'Icons', icon: ImageIcon, keys: ['Ctrl+Shift+2'], group: 'view', surfaces: ['view'], when: always, checked: (c) => c.view === 'icons', run: (c) => c.commands.setView('icons') }
]

export function actionById(id: string): Action | undefined {
  return ACTIONS.find((a) => a.id === id)
}

/** The actions for one place, in order, that apply now. */
export function actionsFor(surface: Surface, c: ActionContext): Action[] {
  return ACTIONS.filter((a) => a.surfaces.includes(surface) && a.when(c))
}

export function isEnabled(a: Action, c: ActionContext): boolean {
  return a.when(c) && (a.enabled?.(c) ?? true)
}

/** The key text shown beside a command ("Ctrl+Shift+N"). */
export function keyText(a: Action): string {
  return a.keys[0] ?? ''
}

export interface KeyLike {
  key: string
  ctrlKey: boolean
  shiftKey: boolean
  altKey: boolean
  metaKey: boolean
  /** The physical key: with Shift held, the 6 key says '^' or something else, depending on the keyboard. */
  code?: string
  /** The key is held down. */
  repeat?: boolean
}

/** Does this key event match a spec such as "Ctrl+Shift+N"? The modifiers must match exactly. */
export function matchKey(spec: string, e: KeyLike): boolean {
  const parts = spec.split('+')
  const key = parts[parts.length - 1] as string
  const mods = new Set(parts.slice(0, -1))
  if (mods.has('Ctrl') !== e.ctrlKey || mods.has('Shift') !== e.shiftKey || mods.has('Alt') !== e.altKey || e.metaKey) return false
  if (/^\d$/.test(key) && e.code === `Digit${key}`) return true
  return e.key.length === 1 ? e.key.toLowerCase() === key.toLowerCase() : e.key === key
}

/** The action a key press runs, if it applies and can run now. */
export function actionForKey(e: KeyLike, c: ActionContext): Action | null {
  for (const a of ACTIONS) {
    if (a.keys.some((k) => matchKey(k, e)) && isEnabled(a, c)) return a
  }
  return null
}


