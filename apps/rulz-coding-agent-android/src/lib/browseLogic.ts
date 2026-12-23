import { create } from 'zustand'
import type { ProjectFileContent, ProjectFileEntry, ProjectFileListing } from '../shared/types'
import { formatBytes } from './format'

export const BLOCKED_MESSAGE = "This file may hold keys or passwords, so it isn't shown on the phone."
export const SKIPPED_MESSAGE = "Installed or generated files aren't shown."
export const TRUNCATED_MESSAGE = 'Only the first 2000 items are shown.'
export const BINARY_MESSAGE = 'Not a text file.'
/** The file view shows at most this many lines (a 1 MB file of newlines would be a million). */
export const MAX_SHOWN_LINES = 5000
export const LINES_CUT_MESSAGE = `Showing the first ${MAX_SHOWN_LINES} lines.`

/**
 * The first `max` lines of `text` and how many lines that is (a last line without a line break counts). A line break is
 * "\r\n", "\n" or a lone "\r" (HTML shows each as one). Scans only as far as it needs: the rest is never split.
 */
export function limitLines(text: string, max = MAX_SHOWN_LINES): { text: string; lines: number; cut: boolean } {
  if (text === '') return { text, lines: 0, cut: false }
  // `end`: where the text after the last line break found so far starts.
  let end = 0
  let n = 0
  for (let i = 0; i < text.length && n < max; i++) {
    const c = text.charCodeAt(i)
    if (c === 13) {
      if (text.charCodeAt(i + 1) === 10) i++
    } else if (c !== 10) continue
    n++
    end = i + 1
  }
  // Fewer than `max` breaks: the rest is the last line (or nothing, after a final break).
  if (n < max) return { text, lines: end < text.length ? n + 1 : n, cut: false }
  // `max` lines read; anything after the last break is more.
  if (end >= text.length) return { text, lines: max, cut: false }
  return { text: text.slice(0, end), lines: max, cut: true }
}

/** "src/lib" + "a.ts" = "src/lib/a.ts" ("" is the project folder). */
export const joinPath = (dir: string, name: string): string => (dir ? `${dir}/${name}` : name)

/** The folder above `dir` ("" for the project folder, and for the project folder itself). */
export function parentDir(dir: string): string {
  const i = dir.lastIndexOf('/')
  return i < 0 ? '' : dir.slice(0, i)
}

export interface Crumb {
  label: string
  /** The folder this crumb goes to. */
  dir: string
}

/** The path as taps: the project folder first, then each folder inside it. */
export function crumbs(dir: string, rootLabel: string): Crumb[] {
  const out: Crumb[] = [{ label: rootLabel, dir: '' }]
  let acc = ''
  for (const part of dir.split('/').filter(Boolean)) {
    acc = joinPath(acc, part)
    out.push({ label: part, dir: acc })
  }
  return out
}

/** Folders first, then files; each by name, ignoring case. */
export function sortEntries(entries: ProjectFileEntry[]): ProjectFileEntry[] {
  return [...entries].sort((a, b) => {
    if (a.kind !== b.kind) return a.kind === 'folder' ? -1 : 1
    const x = a.name.toLowerCase()
    const y = b.name.toLowerCase()
    return x < y ? -1 : x > y ? 1 : a.name < b.name ? -1 : a.name > b.name ? 1 : 0
  })
}

/** What a tap on an entry does: go into a folder, read a file, or say why not. */
export type EntryTap = { action: 'enter'; dir: string } | { action: 'read'; path: string } | { action: 'say'; message: string }

export function tapEntry(dir: string, e: ProjectFileEntry): EntryTap {
  if (e.blocked) return { action: 'say', message: BLOCKED_MESSAGE }
  if (e.kind === 'folder') return e.skipped ? { action: 'say', message: SKIPPED_MESSAGE } : { action: 'enter', dir: joinPath(dir, e.name) }
  return { action: 'read', path: joinPath(dir, e.name) }
}

/** The sentence for a file that is not shown as text, or null for text. */
export function contentMessage(c: ProjectFileContent): string | null {
  switch (c.kind) {
    case 'text':
      return null
    case 'binary':
      return BINARY_MESSAGE
    case 'tooLarge':
      return `Too large to show on the phone (over 1 MB). This file is ${formatBytes(c.size)}.`
    case 'blocked':
      return BLOCKED_MESSAGE
  }
}

/** The highlight.js language for a file name, or undefined (the viewer then shows plain text). */
export function languageOf(path: string): string | undefined {
  const name = path.slice(path.lastIndexOf('/') + 1).toLowerCase()
  if (name === 'dockerfile') return 'dockerfile'
  if (name === 'makefile') return 'makefile'
  const dot = name.lastIndexOf('.')
  if (dot <= 0) return undefined
  const ext = name.slice(dot + 1)
  const map: Record<string, string> = { mjs: 'javascript', cjs: 'javascript', jsx: 'javascript', tsx: 'typescript', htm: 'xml', html: 'xml', svg: 'xml', vue: 'xml', yml: 'yaml', md: 'markdown', sh: 'bash', ps1: 'powershell', kt: 'kotlin', rs: 'rust', py: 'python', rb: 'ruby', cs: 'csharp', h: 'c', hpp: 'cpp', cc: 'cpp', gradle: 'groovy', toml: 'ini', cfg: 'ini' }
  return map[ext] ?? ext
}

// ---------- store ----------

export interface BrowseScope {
  computer: string
  project: string
}

export type FileView =
  | { path: string; state: 'loading' }
  | { path: string; state: 'error'; error: string }
  | { path: string; state: 'ready'; content: ProjectFileContent }

export interface BrowseDeps {
  list: (project: string, dir: string) => Promise<ProjectFileListing>
  read: (project: string, path: string) => Promise<ProjectFileContent>
  /** An older computer answers a channel it does not have with this. */
  isUnknown: (e: unknown) => boolean
  /** The link is down or slow: says nothing about whether the computer knows the channel. */
  isConnection: (e: unknown) => boolean
  message: (e: unknown) => string
}

export interface BrowseState {
  scope: BrowseScope | null
  /** Per computer: does it know files:list? Missing until asked. */
  supported: Record<string, boolean>
  dir: string
  listing: ProjectFileListing | null
  loading: boolean
  error: string
  file: FileView | null
  setScope: (scope: BrowseScope | null) => void
  /** Asks the computer once whether it knows the channel. */
  probe: (scope: BrowseScope) => Promise<void>
  go: (dir: string) => Promise<void>
  /** Loads the current folder again (Try again). */
  reload: () => Promise<void>
  /** Brings what is showing up to date (the agent may have changed it): the folder, and the open file without closing it. */
  refresh: () => Promise<void>
  openFile: (path: string) => Promise<void>
  retryFile: () => Promise<void>
  closeFile: () => void
  /** The Android back button: closes the file, else goes up a folder. False when there is nothing to go back to. */
  back: () => boolean
}

/** The file showing is this text already. */
const sameText = (file: FileView | null, path: string, content: ProjectFileContent): boolean =>
  file?.state === 'ready' && file.path === path && file.content.kind === 'text' && content.kind === 'text' && file.content.size === content.size && file.content.text === content.text

const keyOf = (s: BrowseScope | null): string => (s ? `${s.computer}\n${s.project}` : '')

export function createBrowseStore(deps: BrowseDeps) {
  // Bumped by anything that makes older answers stale: a new scope, a new folder.
  let listEpoch = 0
  let fileEpoch = 0
  return create<BrowseState>((set, get) => {
    const load = async (dir: string): Promise<void> => {
      const scope = get().scope
      if (!scope) return
      const epoch = ++listEpoch
      const key = keyOf(scope)
      // Another folder: the old entries go at once, so a tap can't join the new folder with an old entry's name.
      set((s) => ({ dir, loading: true, error: '', ...(s.dir !== dir ? { listing: null } : {}) }))
      try {
        const listing = await deps.list(scope.project, dir)
        if (epoch !== listEpoch || keyOf(get().scope) !== key) return
        set((s) => ({ listing: { ...listing, entries: sortEntries(listing.entries) }, loading: false, error: '', supported: { ...s.supported, [scope.computer]: true } }))
      } catch (e) {
        if (epoch !== listEpoch || keyOf(get().scope) !== key) return
        if (deps.isUnknown(e)) set((s) => ({ supported: { ...s.supported, [scope.computer]: false }, loading: false, listing: null, error: '' }))
        // The link dropped while refreshing a folder that is showing: its list stays (it is read again once connected).
        else if (deps.isConnection(e) && get().listing) set({ loading: false })
        else set({ loading: false, listing: null, error: deps.message(e) })
      }
    }
    /** `quiet`: the file is showing already and stays so until the answer. */
    const read = async (path: string, quiet = false): Promise<void> => {
      const scope = get().scope
      if (!scope) return
      const epoch = ++fileEpoch
      const key = keyOf(scope)
      if (!quiet) set({ file: { path, state: 'loading' } })
      try {
        const content = await deps.read(scope.project, path)
        if (epoch !== fileEpoch || keyOf(get().scope) !== key) return
        // Read again and nothing changed: the text on screen stays the one in memory, not a second copy next to it.
        if (quiet && sameText(get().file, path, content)) return
        set({ file: { path, state: 'ready', content } })
      } catch (e) {
        if (epoch !== fileEpoch || keyOf(get().scope) !== key) return
        if (quiet && deps.isConnection(e)) return
        set({ file: { path, state: 'error', error: deps.message(e) } })
      }
    }
    return {
      scope: null,
      supported: {},
      dir: '',
      listing: null,
      loading: false,
      error: '',
      file: null,

      setScope: (scope) => {
        if (keyOf(scope) === keyOf(get().scope)) return
        listEpoch++
        fileEpoch++
        set({ scope, dir: '', listing: null, loading: false, error: '', file: null })
      },

      probe: async (scope) => {
        if (get().supported[scope.computer] === true) return
        try {
          const listing = await deps.list(scope.project, '')
          set((s) => ({ supported: { ...s.supported, [scope.computer]: true } }))
          // The answer is the project folder's list: keep it when that is what is showing and nothing newer is under way.
          const s = get()
          if (keyOf(s.scope) === keyOf(scope) && s.dir === '' && !s.loading && !s.listing) set({ listing: { ...listing, entries: sortEntries(listing.entries) }, error: '' })
        } catch (e) {
          if (deps.isUnknown(e)) set((s) => ({ supported: { ...s.supported, [scope.computer]: false } }))
          else if (!deps.isConnection(e)) set((s) => ({ supported: { ...s.supported, [scope.computer]: true } }))
        }
      },

      go: async (dir) => {
        fileEpoch++
        set({ file: null })
        await load(dir)
      },
      reload: () => load(get().dir),
      refresh: async () => {
        const { dir, file, loading } = get()
        await Promise.all([loading ? undefined : load(dir), file?.state === 'ready' ? read(file.path, true) : undefined])
      },
      openFile: (path) => read(path),
      retryFile: async () => {
        const f = get().file
        if (f) await read(f.path)
      },
      closeFile: () => {
        fileEpoch++
        set({ file: null })
      },
      back: () => {
        const s = get()
        if (s.file) {
          get().closeFile()
          return true
        }
        if (s.dir) {
          void load(parentDir(s.dir))
          return true
        }
        return false
      }
    }
  })
}
