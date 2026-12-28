import { create, type StoreApi, type UseBoundStore } from 'zustand'
import type { PhoneItem } from '@shared/phone'
import { EMPTY_FILTERS, filtersToQuery, mergeItems, takesNewItem, type GalleryFilters } from '../lib/gallery'
import { link } from '../lib/remote'

// The Gallery tab's list: pages from phone.query, newest first by default, with new pictures added at the top as the
// computer files them (the libraryAdded event). One store per list: the Gallery tab, and the picker for a start frame.

export interface GalleryState {
  filters: GalleryFilters
  items: PhoneItem[]
  total: number
  loading: boolean
  /** All pages are in. */
  done: boolean
  error: string
  setFilters: (patch: Partial<GalleryFilters>) => void
  /** Starts again from the first page. */
  reload: () => Promise<void>
  /** Reads the list again after a reconnection. It keeps as many pictures as are loaded, and changes in one step. */
  refresh: () => Promise<void>
  loadMore: () => Promise<void>
  /** loadMore for the end of the list coming into view: after a failure it waits for the tap on "Tap to try again". */
  loadAhead: () => Promise<void>
  added: (items: PhoneItem[]) => void
  replace: (item: PhoneItem) => void
  clear: () => void
}

export type GalleryStore = UseBoundStore<StoreApi<GalleryState>>

const message = (e: unknown): string => (e instanceof Error ? e.message : String(e))

export function makeGalleryStore(initial: Partial<GalleryFilters> = {}): GalleryStore {
  /** Only the newest request may set the list: a slow answer for old filters is dropped. */
  let ticket = 0
  let searchTimer: ReturnType<typeof setTimeout> | undefined
  return create<GalleryState>()((set, get) => ({
    filters: { ...EMPTY_FILTERS, ...initial },
    items: [],
    total: 0,
    loading: false,
    done: false,
    error: '',

    setFilters: (patch) => {
      set({ filters: { ...get().filters, ...patch } })
      clearTimeout(searchTimer)
      // Typing waits a moment; the other filters apply at once.
      searchTimer = setTimeout(() => void get().reload(), patch.text !== undefined ? 400 : 0)
    },

    reload: async () => {
      const mine = ++ticket
      set({ loading: true, error: '' })
      try {
        const page = await link.invoke('phone.query', filtersToQuery(get().filters, 0))
        if (mine !== ticket) return
        set({ items: mergeItems([], page.items, 'end'), total: page.total, done: page.items.length < 1 || page.items.length >= page.total, loading: false })
      } catch (e) {
        if (mine === ticket) set({ loading: false, error: message(e) })
      }
    },

    refresh: async () => {
      const mine = ++ticket
      const { filters, items: before, total: totalBefore } = get()
      const known = new Set(before.map((i) => i.id))
      set({ loading: true, error: '' })
      try {
        let items: PhoneItem[] = []
        let total = 0
        for (let offset = 0; ; ) {
          const page = await link.invoke('phone.query', filtersToQuery(filters, offset))
          if (mine !== ticket) return
          items = mergeItems(items, page.items, 'end')
          total = page.total
          offset += page.items.length
          if (page.items.length === 0 || offset >= total || offset >= before.length) break
          // Usually the only change is new pictures on top. The rest of the list is then still right, and is not read
          // again: that would be many requests over mobile data.
          const fresh = items.filter((i) => !known.has(i.id)).length
          if (filters.sort === 'newest' && fresh < items.length && total === totalBefore + fresh) {
            const read = new Set(items.map((i) => i.id))
            items = [...items, ...get().items.filter((i) => known.has(i.id) && !read.has(i.id))]
            break
          }
        }
        // New pictures the computer pushed while the pages were read.
        const pushed = get().items.filter((i) => !known.has(i.id) && !items.some((x) => x.id === i.id))
        set({ items: [...pushed, ...items], total: Math.max(total, items.length + pushed.length), done: items.length === 0 || items.length >= total, loading: false })
      } catch (e) {
        if (mine === ticket) set({ loading: false, error: message(e) })
      }
    },

    loadAhead: async () => {
      if (!get().error) await get().loadMore()
    },

    loadMore: async () => {
      const s = get()
      if (s.loading || s.done) return
      const mine = ++ticket
      set({ loading: true, error: '' })
      try {
        const page = await link.invoke('phone.query', filtersToQuery(s.filters, s.items.length))
        if (mine !== ticket) return
        const items = mergeItems(get().items, page.items, 'end')
        set({ items, total: page.total, done: page.items.length === 0 || items.length >= page.total, loading: false })
      } catch (e) {
        if (mine === ticket) set({ loading: false, error: message(e) })
      }
    },

    added: (incoming) => {
      const s = get()
      const fresh = incoming.filter((i) => takesNewItem(s.filters, i) && !s.items.some((x) => x.id === i.id))
      if (fresh.length === 0) return
      set({ items: mergeItems(s.items, fresh, 'top'), total: s.total + fresh.length })
    },

    replace: (item) => set({ items: get().items.map((i) => (i.id === item.id ? item : i)) }),

    clear: () => {
      ticket++
      clearTimeout(searchTimer)
      set({ items: [], total: 0, loading: false, done: false, error: '' })
    }
  }))
}

export const useGallery = makeGalleryStore()
/** The list the start-frame picker shows: pictures only. */
export const usePicker = makeGalleryStore({ kind: 'image' })


