import type { LibraryItem } from '@shared/types'
import { create } from 'zustand'
import { api } from '../lib/api'
import { EMPTY_FILTERS, PAGE_SIZE, exclusiveKinds, filtersToQuery, nextSelection, type GalleryFilters } from '../lib/gallery'
import { guard, notifyError, notifyInfo } from '../lib/notify'
import { useApp } from './app'

interface GalleryState {
  filters: GalleryFilters
  items: LibraryItem[]
  total: number
  loading: boolean
  tags: string[]
  selected: string[]
  anchor: string | null
  detailId: string | null
  /** The open picture; kept here so it survives a filter change. */
  detail: LibraryItem | null

  load: () => Promise<void>
  reload: () => Promise<void>
  loadMore: () => Promise<void>
  setFilters: (patch: Partial<GalleryFilters>) => void
  clearFilters: () => void
  /** Shows the pictures of one test (and its grid): the Gallery page with that filter. */
  showTest: (testId: string) => void
  loadTags: () => Promise<void>
  click: (id: string, mods: { ctrl: boolean; shift: boolean }) => void
  clearSelection: () => void
  openDetail: (id: string) => Promise<void>
  closeDetail: () => void
  step: (delta: number) => void
  setRating: (id: string, rating: number) => Promise<void>
  setTags: (id: string, tags: string[]) => Promise<void>
  /** Adds one tag to the picture's newest known tags; calls for one picture run one after the other. */
  addTag: (id: string, tag: string) => Promise<void>
  /** Removes one tag from the picture's newest known tags; calls for one picture run one after the other. */
  removeTag: (id: string, tag: string) => Promise<void>
  trash: (ids: string[]) => Promise<number>
  onLibraryAdded: (items: LibraryItem[]) => void
}

let requestToken = 0
let filterTimer: ReturnType<typeof setTimeout> | undefined
let addedTimer: ReturnType<typeof setTimeout> | undefined
/** A filter change is waiting on its debounce: loadMore must not page with the new filters and the old list. */
let filterPending = false
/** Tag edits, one chain per picture, and the tags the last answer gave while a chain is busy. */
const tagChains = new Map<string, { tail: Promise<void>; busy: number; tags?: string[] }>()

export const useGallery = create<GalleryState>()((set, get) => {
  const replaceItem = (item: LibraryItem): void =>
    set((s) => ({
      items: s.items.map((i) => (i.id === item.id ? item : i)),
      detail: s.detail?.id === item.id ? item : s.detail
    }))

  /** Runs a tag edit after the picture's earlier ones, on the newest tags known: the last answer, else the store. */
  const editTags = (id: string, change: (tags: string[]) => string[] | null): Promise<void> => {
    const chain = tagChains.get(id) ?? { tail: Promise.resolve(), busy: 0 }
    tagChains.set(id, chain)
    chain.busy++
    const run = async (): Promise<void> => {
      const s = get()
      const known = chain.tags ?? s.items.find((i) => i.id === id)?.tags ?? (s.detail?.id === id ? s.detail.tags : undefined)
      const base = known ?? (await guard(() => api().library.get(id)))?.tags
      if (!base) return
      const next = change(base)
      if (!next) return
      const item = await guard(() => api().library.setTags(id, next))
      if (!item) return
      chain.tags = item.tags
      replaceItem(item)
      await get().loadTags()
    }
    chain.tail = chain.tail.then(run, run).finally(() => {
      if (--chain.busy === 0 && tagChains.get(id) === chain) tagChains.delete(id)
    })
    return chain.tail
  }

  return {
    filters: { ...EMPTY_FILTERS },
    items: [],
    total: 0,
    loading: false,
    tags: [],
    selected: [],
    anchor: null,
    detailId: null,
    detail: null,

    load: async () => {
      filterPending = false
      const token = ++requestToken
      set({ loading: true })
      const page = await guard(() => api().library.query(filtersToQuery(get().filters, 0, PAGE_SIZE)))
      // A newer request owns `loading` and clears it when it finishes.
      if (token !== requestToken) return
      set({ loading: false })
      if (page) set({ items: page.items, total: page.total })
    },

    // Reloads what is on screen (at least one page), after something was added elsewhere.
    reload: async () => {
      const token = ++requestToken
      const limit = Math.max(PAGE_SIZE, Math.ceil(get().items.length / PAGE_SIZE) * PAGE_SIZE)
      const page = await guard(() => api().library.query(filtersToQuery(get().filters, 0, limit)))
      if (token !== requestToken) return
      // It superseded whatever load or loadMore was running, so it clears their `loading` too.
      set({ loading: false })
      if (!page) return
      set({ items: page.items, total: page.total })
    },

    loadMore: async () => {
      const s = get()
      if (s.loading || filterPending || s.items.length >= s.total) return
      const token = requestToken
      set({ loading: true })
      const page = await guard(() => api().library.query(filtersToQuery(s.filters, s.items.length, PAGE_SIZE)))
      if (token !== requestToken) return
      set({ loading: false })
      if (!page) return
      const have = new Set(get().items.map((i) => i.id))
      set({ items: [...get().items, ...page.items.filter((i) => !have.has(i.id))], total: page.total })
    },

    setFilters: (patch) => {
      set({ filters: exclusiveKinds(get().filters, patch), selected: [], anchor: null })
      // Whatever page is in flight was asked with the old filters: drop its answer.
      requestToken++
      filterPending = true
      clearTimeout(filterTimer)
      filterTimer = setTimeout(() => void get().load(), 250)
    },
    clearFilters: () => {
      set({ filters: { ...EMPTY_FILTERS }, selected: [], anchor: null })
      clearTimeout(filterTimer)
      void get().load()
    },

    showTest: (testId) => {
      set({ filters: { ...EMPTY_FILTERS, testId }, selected: [], anchor: null, detailId: null, detail: null })
      useApp.getState().setPage('gallery')
      void get().load()
    },

    loadTags: async () => {
      const tags = await guard(() => api().library.tags())
      if (tags) set({ tags })
    },

    click: (id, mods) => {
      const s = get()
      if (!mods.ctrl && !mods.shift) {
        void get().openDetail(id)
        return
      }
      const next = nextSelection(
        s.items.map((i) => i.id),
        s.selected,
        s.anchor,
        id,
        mods
      )
      set(next)
    },
    clearSelection: () => set({ selected: [], anchor: null }),

    openDetail: async (id) => {
      set({ detailId: id })
      const known = get().items.find((i) => i.id === id)
      if (known) set({ detail: known })
      const fresh = await guard(() => api().library.get(id))
      if (get().detailId !== id) return
      if (fresh) set({ detail: fresh })
      else if (!known) {
        set({ detailId: null, detail: null })
        notifyError(new Error('That picture is not in the library any more'))
      }
    },
    closeDetail: () => set({ detailId: null, detail: null }),
    step: (delta) => {
      const { items, detailId } = get()
      const i = items.findIndex((x) => x.id === detailId)
      const next = items[i + delta]
      if (i >= 0 && next) void get().openDetail(next.id)
    },

    setRating: async (id, rating) => {
      const item = await guard(() => api().library.setRating(id, rating))
      if (item) replaceItem(item)
    },
    setTags: async (id, tags) => {
      const item = await guard(() => api().library.setTags(id, tags))
      if (!item) return
      replaceItem(item)
      await get().loadTags()
    },

    addTag: (id, tag) => editTags(id, (tags) => (tag && !tags.includes(tag) ? [...tags, tag] : null)),
    removeTag: (id, tag) => editTags(id, (tags) => (tags.includes(tag) ? tags.filter((x) => x !== tag) : null)),

    // Returns how many pictures went to the Recycle Bin.
    trash: async (ids) => {
      const res = await guard(() => api().library.trash(ids))
      if (!res) return 0
      const gone = new Set(res.trashed)
      set((s) => ({
        items: s.items.filter((i) => !gone.has(i.id)),
        total: Math.max(0, s.total - gone.size),
        selected: s.selected.filter((x) => !gone.has(x)),
        ...(s.detailId && gone.has(s.detailId) ? { detailId: null, detail: null } : {})
      }))
      if (res.failed.length) notifyError(new Error(`${res.failed.length} could not be moved: ${res.failed[0].error}`))
      else notifyInfo(`${res.trashed.length === 1 ? 'Picture' : `${res.trashed.length} pictures`} moved to the Recycle Bin`)
      return res.trashed.length
    },

    onLibraryAdded: () => {
      // Only when the Gallery is the page in view; otherwise the next visit loads fresh.
      if (useApp.getState().page !== 'gallery') return
      clearTimeout(addedTimer)
      addedTimer = setTimeout(() => void get().reload(), 400)
    }
  }
})

/** For tests. */
export function resetGalleryModule(): void {
  clearTimeout(filterTimer)
  clearTimeout(addedTimer)
  filterPending = false
  tagChains.clear()
  requestToken++
}
