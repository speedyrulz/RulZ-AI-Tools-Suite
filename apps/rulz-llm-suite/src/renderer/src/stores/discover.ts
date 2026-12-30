// Discover page state: the search, the selected repository's choices with their fit verdicts, and the download list.
// Downloads live in main; this store only mirrors the list that arrives as discover:changed events.
import { create } from 'zustand'
import { toast } from 'sonner'
import {
  choicesOf,
  type DiscoverDownload,
  type DiscoverFormat,
  type DiscoverRepo,
  type DiscoverRepoFiles,
  type DiscoverSort,
  type DiscoverVerdict
} from '@shared/discover'
import { errorMessage, invoke, on } from '../lib/api'
import { once } from '../lib/once'

/** Key of a verdict in `verdicts`. */
export const verdictKey = (repo: string, revision: string, choiceId: string): string => `${repo}@${revision}:${choiceId}`

export type VerdictEntry = { status: 'loading' } | { status: 'ready'; verdict: DiscoverVerdict } | { status: 'error'; error: string }

/** The download entries that are not finished (waiting, running, paused, verifying, failed). */
export const isActiveDownload = (d: Pick<DiscoverDownload, 'state'>): boolean => d.state !== 'done' && d.state !== 'cancelled'

const SUMMARY_WORDS: [string, DiscoverDownload['state'][]][] = [
  ['running', ['downloading', 'verifying']],
  ['paused', ['paused']],
  ['failed', ['failed']],
  ['queued', ['queued']]
]

/** "2 running, 1 paused": the unfinished downloads by what each is doing. */
export const downloadSummary = (downloads: Pick<DiscoverDownload, 'state'>[]): string =>
  SUMMARY_WORDS.map(([word, states]) => [downloads.filter((d) => states.includes(d.state)).length, word])
    .filter(([n]) => n)
    .map(([n, word]) => `${n} ${word}`)
    .join(', ')

interface DiscoverStore {
  // Search
  query: string
  /** GGUF files or Basalt packs: what is searched for, and which files of the selected repository are shown. */
  format: DiscoverFormat
  sort: DiscoverSort
  repos: DiscoverRepo[]
  nextCursor: string | null
  searching: boolean
  searchError: string | null
  /** True once a search has finished (so an empty list can say "nothing found"). */
  searched: boolean

  // The selected repository
  selected: string | null
  files: DiscoverRepoFiles | null
  filesLoading: boolean
  filesError: string | null
  /** By verdictKey(repo, revision, choiceId). */
  verdicts: Record<string, VerdictEntry>

  // Downloads, in queue order
  downloads: DiscoverDownload[]

  init: () => Promise<void>
  setQuery: (query: string) => void
  setSort: (sort: DiscoverSort) => void
  /** Changes the format and, once a search ran, searches again: the list on screen is of the other format. */
  setFormat: (format: DiscoverFormat) => void
  /** Runs the search from the first page; with `more` adds the next page to the list. */
  search: (more?: boolean) => Promise<void>
  selectRepo: (repo: string | null) => Promise<void>
  /** Rates one choice of the selected repository (the answer is cached in `verdicts`; `again` rates it anew). */
  loadVerdict: (choiceId: string, again?: boolean) => Promise<void>
  download: (choiceId: string, extras?: string[]) => Promise<boolean>
  pause: (id: string) => Promise<void>
  resume: (id: string) => Promise<void>
  cancel: (id: string) => Promise<void>
  clearFinished: () => Promise<void>
}

/** Replies that arrive after the user searched or selected something else are dropped. */
let searchSeq = 0
/** The search the list on screen came from; its page marker belongs to it, not to text typed since. */
let listed: { query: string; sort: DiscoverSort; format?: DiscoverFormat } = { query: '', sort: 'downloads' }
let selectSeq = 0

export const useDiscover = create<DiscoverStore>((set, get) => ({
  query: '',
  format: 'gguf',
  sort: 'downloads',
  repos: [],
  nextCursor: null,
  searching: false,
  searchError: null,
  searched: false,

  selected: null,
  files: null,
  filesLoading: false,
  filesError: null,
  verdicts: {},

  downloads: [],

  init: once(async () => {
    // Nothing here may stop the window from starting.
    try {
      on('discover:changed', (downloads) => set({ downloads }))
      set({ downloads: await invoke('discover:downloads') })
    } catch (e) {
      toast.error(`Could not read the download list: ${errorMessage(e)}`)
    }
  }),

  setQuery: (query) => set({ query }),
  setSort: (sort) => set({ sort }),

  setFormat: (format) => {
    const { format: before, files, searched, searching } = get()
    if (format === before) return
    set({ format })
    // The selected repository stays open only when it has files of this format too.
    if (!files || !choicesOf(files, format).length) void get().selectRepo(null)
    if (searched || searching) void get().search()
  },

  search: async (more = false) => {
    const { nextCursor } = get()
    if (more && !nextCursor) return
    if (!more) listed = { query: get().query, sort: get().sort, ...(get().format === 'basalt' ? { format: 'basalt' } : {}) }
    const seq = ++searchSeq
    set({ searching: true, searchError: null, ...(more ? {} : { repos: [], nextCursor: null }) })
    try {
      const res = await invoke('discover:search', { ...listed, cursor: more ? nextCursor : null })
      if (seq !== searchSeq) return
      set((s) => ({ repos: more ? [...s.repos, ...res.repos.filter((r) => !s.repos.some((o) => o.id === r.id))] : res.repos, nextCursor: res.nextCursor, searching: false, searched: true }))
    } catch (e) {
      if (seq !== searchSeq) return
      set({ searching: false, searched: true, searchError: errorMessage(e) })
    }
  },

  selectRepo: async (repo) => {
    const seq = ++selectSeq
    if (!repo) {
      set({ selected: null, files: null, filesLoading: false, filesError: null })
      return
    }
    set({ selected: repo, files: null, filesLoading: true, filesError: null })
    try {
      const files = await invoke('discover:repo', repo)
      if (seq !== selectSeq) return
      set({ files, filesLoading: false })
    } catch (e) {
      if (seq !== selectSeq) return
      set({ filesLoading: false, filesError: errorMessage(e) })
    }
  },

  loadVerdict: async (choiceId, again = false) => {
    const { files } = get()
    if (!files) return
    const key = verdictKey(files.repo, files.revision, choiceId)
    const have = get().verdicts[key]
    if (have && !again && have.status !== 'error') return
    set((s) => ({ verdicts: { ...s.verdicts, [key]: { status: 'loading' } } }))
    try {
      const verdict = await invoke('discover:verdict', { repo: files.repo, revision: files.revision, choiceId })
      set((s) => ({ verdicts: { ...s.verdicts, [key]: { status: 'ready', verdict } } }))
    } catch (e) {
      set((s) => ({ verdicts: { ...s.verdicts, [key]: { status: 'error', error: errorMessage(e) } } }))
    }
  },

  download: async (choiceId, extras = []) => {
    const { files } = get()
    if (!files) return false
    try {
      const queued = await invoke('discover:download', { repo: files.repo, revision: files.revision, choiceId, extras })
      // The event with the whole list follows; this keeps the page right if it comes late.
      set((s) => ({ downloads: [...s.downloads.filter((d) => !queued.some((q) => q.id === d.id)), ...queued] }))
      return true
    } catch (e) {
      toast.error(errorMessage(e))
      return false
    }
  },

  pause: (id) => run(() => invoke('discover:pause', id)),
  resume: (id) => run(() => invoke('discover:resume', id)),
  cancel: (id) => run(() => invoke('discover:cancel', id)),
  clearFinished: () => run(() => invoke('discover:clear'))
}))

async function run(action: () => Promise<unknown>): Promise<void> {
  try {
    await action()
  } catch (e) {
    toast.error(errorMessage(e))
  }
}
