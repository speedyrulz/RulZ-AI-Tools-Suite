import type { WindowItem, WindowPage } from '@shared/ipc'
import { create } from 'zustand'
import { api } from '../lib/api'
import { EMPTY_FILTERS, PAGE_SIZE, exclusiveKinds, filtersToQuery, nextSelection, pictures, type GalleryFilters } from '../lib/gallery'
import { errorMessage, guard, notifyError, notifyInfo } from '../lib/notify'
import { sameData } from '../lib/sameData'
import { useApp } from './app'

interface GalleryState {
  filters: GalleryFilters
  items: WindowItem[]
  total: number
  loading: boolean
  tags: string[]
  selected: string[]
  anchor: string | null
  detailId: string | null
  /** The open picture; kept here so it survives a filter change. */
  detail: WindowItem | null
  /** The result to go back to, while its original is open: that one is often not in the list, so there is no other way back. */
  backTo: string | null
  /** The picture whose delete is waiting for a yes, from the detail view. */
  confirmDelete: string | null
  /** "Do not ask again": for as long as this window is open, never saved. */
  skipDeleteConfirm: boolean
  /** A rating or tag change over the selection is running. */
  bulkBusy: boolean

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
  /** Puts one picture into the selection or takes it out. */
  toggleSelected: (id: string) => void
  /** Shows the pictures queued together with this one. */
  showBatch: (batchId: string) => void
  openDetail: (id: string) => Promise<void>
  /** Opens what the open picture was made from, with a way back. */
  openOriginal: (sourceId: string) => Promise<void>
  closeDetail: () => void
  /** The picture before or after the open one; after the last loaded one the next page is read first. */
  step: (delta: number) => Promise<void>
  /** Delete from the detail view: asks, unless told not to for this window. */
  requestDelete: (id: string) => Promise<void>
  answerDelete: (id: string, dontAskAgain: boolean) => Promise<void>
  cancelDelete: () => void
  /** Recycles the picture and opens the one after it (the one before at the end; closes when none is left). */
  trashAndNext: (id: string) => Promise<void>
  rateMany: (ids: string[], rating: number) => Promise<void>
  tagMany: (ids: string[], tag: string, mode: 'add' | 'remove') => Promise<void>
  setRating: (id: string, rating: number) => Promise<void>
  setTags: (id: string, tags: string[]) => Promise<void>
  /** Adds one tag to the picture's newest known tags; calls for one picture run one after the other. */
  addTag: (id: string, tag: string) => Promise<void>
  /** Removes one tag from the picture's newest known tags; calls for one picture run one after the other. */
  removeTag: (id: string, tag: string) => Promise<void>
  trash: (ids: string[]) => Promise<number>
  onLibraryAdded: (items: WindowItem[]) => void
}

let requestToken = 0
let filterTimer: ReturnType<typeof setTimeout> | undefined
let addedTimer: ReturnType<typeof setTimeout> | undefined
/** A filter change is waiting on its debounce: loadMore must not page with the new filters and the old list. */
let filterPending = false
/** A rating or tag changed since the list was read from the start: its order or its members may be out of date. */
let changed = false
/** The list being read from the start (load, reload): a step at its end waits for it, or it would find nothing to read. */
let reading: Promise<unknown> | null = null
/** The page being fetched, so that a second caller waits for it instead of asking twice. */
let more: { token: number; done: Promise<void> } | null = null
let stepping = false
let trashing = false
/** The most one query may ask for (parseLibraryQuery in the main process). */
const MAX_QUERY = 2000

/** The first `want` pictures of the list, in as many queries as the limit needs. */
async function queryFirst(filters: GalleryFilters, want: number): Promise<WindowPage> {
  const found = new Map<string, WindowItem>()
  let offset = 0
  let total = 0
  do {
    const page = await api().library.query(filtersToQuery(filters, offset, Math.min(MAX_QUERY, want - offset)))
    total = page.total
    if (page.items.length === 0) break
    offset += page.items.length
    for (const i of page.items) found.set(i.id, i)
  } while (offset < Math.min(want, total))
  return { items: [...found.values()], total }
}

/** Whether a changed rating or tag can move or drop pictures of the list, which makes paging by offset skip or repeat some. */
const orderMayHaveMoved = (f: GalleryFilters): boolean => changed && (f.sort === 'rating' || f.minRating > 0 || f.tag !== '')

/** How often a running bulk edit puts its answers into the list. */
const BULK_SHOW_MS = 250
/** The answers of a running bulk edit that are not in the list yet: one list change per picture would draw the whole page
 *  thousands of times. null when no bulk edit runs. */
let held: Map<string, WindowItem> | null = null

/** Tag edits, one chain per picture, and the tags the last answer gave while a chain is busy. */
const tagChains = new Map<string, { tail: Promise<void>; busy: number; tags?: string[] }>()

export const useGallery = create<GalleryState>()((set, get) => {
  const replaceItems = (byId: Map<string, WindowItem>): void =>
    set((s) => ({
      items: s.items.map((i) => byId.get(i.id) ?? i),
      detail: (s.detail && byId.get(s.detail.id)) ?? s.detail
    }))
  const replaceItem = (item: WindowItem): void => {
    // This is the newest answer: an older one that still waits must not overwrite it.
    held?.delete(item.id)
    replaceItems(new Map([[item.id, item]]))
  }
  const showHeld = (): void => {
    if (!held?.size) return
    const byId = held
    held = new Map()
    replaceItems(byId)
  }

  /** Reads the list from the start again, keeping at least `want` pictures. */
  const reread = async (want: number): Promise<WindowPage | undefined> => {
    const was = changed
    changed = false
    const request = guard(() => queryFirst(get().filters, want))
    reading = request
    const page = await request
    if (reading === request) reading = null
    if (!page) changed ||= was
    return page
  }

  /** Runs a tag edit after the picture's earlier ones, on the newest tags known: the last answer, else the store.
   *  A bulk edit gets the error thrown to it, and reads the tag list once when all are done. */
  const editTags = (id: string, change: (tags: string[]) => string[] | null, bulk = false): Promise<void> => {
    const chain = tagChains.get(id) ?? { tail: Promise.resolve(), busy: 0 }
    tagChains.set(id, chain)
    chain.busy++
    const run = async (): Promise<void> => {
      const s = get()
      const known = chain.tags ?? held?.get(id)?.tags ?? s.items.find((i) => i.id === id)?.tags ?? (s.detail?.id === id ? s.detail.tags : undefined)
      const base = known ?? (await api().library.get(id))?.tags
      if (!base) {
        if (bulk) throw new Error('That picture is not in the library any more')
        return
      }
      const next = change(base)
      if (!next) return
      const item = await api().library.setTags(id, next)
      changed = true
      chain.tags = item.tags
      if (bulk && held) held.set(id, item)
      else replaceItem(item)
      if (!bulk) await get().loadTags()
    }
    const result = chain.tail.then(run)
    chain.tail = result.catch(bulk ? () => undefined : notifyError).finally(() => {
      if (--chain.busy === 0 && tagChains.get(id) === chain) tagChains.delete(id)
    })
    return bulk ? result : chain.tail
  }

  /** One after the other, then one line saying how many worked. */
  const overSelection = async (ids: string[], done: (n: number) => string, one: (id: string) => Promise<void>): Promise<boolean> => {
    if (get().bulkBusy || ids.length === 0) return false
    set({ bulkBusy: true })
    let ok = 0
    let failed = 0
    let first = ''
    held = new Map()
    let shown = Date.now()
    for (const id of ids) {
      try {
        await one(id)
        ok++
      } catch (e) {
        failed++
        first ||= errorMessage(e)
      }
      if (Math.abs(Date.now() - shown) >= BULK_SHOW_MS) {
        showHeld()
        shown = Date.now()
      }
    }
    showHeld()
    held = null
    set({ bulkBusy: false })
    if (failed) notifyError(new Error(`${done(ok)}, ${failed} failed: ${first}`))
    else notifyInfo(done(ok))
    return true
  }

  /** Moves pictures to the Recycle Bin and takes them off the list. `after` picks what the detail shows if it was open on one. */
  const recycle = async (ids: string[], after: () => string | null) => {
    const res = await guard(() => api().library.trash(ids))
    if (!res) return null
    const gone = new Set(res.trashed)
    const s = get()
    const open = s.detailId !== null && gone.has(s.detailId)
    const nextId = open ? after() : null
    set({
      items: s.items.filter((i) => !gone.has(i.id)),
      total: Math.max(0, s.total - gone.size),
      selected: s.selected.filter((x) => !gone.has(x)),
      // In one step: closing and opening again would flash the window.
      ...(open ? { detailId: nextId, detail: s.items.find((i) => i.id === nextId) ?? null, backTo: null } : {})
    })
    if (res.failed.length) notifyError(new Error(`${res.failed.length} could not be moved: ${res.failed[0].error}`))
    // It may be off the loaded list, and it is read anew in any case.
    if (nextId) void get().openDetail(nextId)
    return res
  }

  /** Reads the next page, after whatever is being read now. */
  const readOn = async (): Promise<void> => {
    // One turn more than the read itself: load and reload put the list in place right after it.
    while (reading) {
      await reading
      await new Promise((r) => setTimeout(r, 0))
    }
    await get().loadMore()
  }

  /** The first picture after `id` that was not on the list before the last page was read. */
  const firstNew = (before: Set<string>, id: string): string | undefined => {
    const list = get().items
    return list.slice(list.findIndex((i) => i.id === id) + 1).find((i) => !before.has(i.id))?.id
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
    backTo: null,
    confirmDelete: null,
    skipDeleteConfirm: false,
    bulkBusy: false,

    load: async () => {
      filterPending = false
      const token = ++requestToken
      set({ loading: true })
      const page = await reread(PAGE_SIZE)
      // A newer request owns `loading` and clears it when it finishes.
      if (token !== requestToken) return
      set({ loading: false })
      if (page) set({ items: page.items, total: page.total })
    },

    // Reloads what is on screen (at least one page), after something was added elsewhere.
    reload: async () => {
      const token = ++requestToken
      const limit = Math.max(PAGE_SIZE, Math.ceil(get().items.length / PAGE_SIZE) * PAGE_SIZE)
      const page = await reread(limit)
      if (token !== requestToken) return
      // It superseded whatever load or loadMore was running, so it clears their `loading` too.
      set({ loading: false })
      if (!page) return
      // Every picture of the answer is a new object. One that did not change keeps the object it had, so its tile is not
      // drawn again.
      const had = new Map(get().items.map((i) => [i.id, i]))
      const items = page.items.map((i) => {
        const old = had.get(i.id)
        return old && sameData(old, i) ? old : i
      })
      set({ items, total: page.total })
    },

    loadMore: () => {
      // A page already on its way is the answer to this call too.
      if (more && more.token === requestToken) return more.done
      const s = get()
      if (s.loading || filterPending || s.items.length >= s.total) return Promise.resolve()
      const token = requestToken
      set({ loading: true })
      const run = async (): Promise<void> => {
        const moved = orderMayHaveMoved(s.filters)
        const page = moved
          ? await reread(s.items.length + PAGE_SIZE)
          : await guard(() => api().library.query(filtersToQuery(s.filters, s.items.length, PAGE_SIZE)))
        if (token !== requestToken) return
        set({ loading: false })
        if (!page) return
        const have = new Set(get().items.map((i) => i.id))
        const fresh = page.items.filter((i) => !have.has(i.id))
        // Read from the start, the pictures already shown stay first (with their new values), so stepping on never repeats one.
        const shown = moved ? page.items.filter((i) => have.has(i.id)) : get().items
        set({ items: [...shown, ...fresh], total: page.total })
      }
      const request = { token, done: Promise.resolve() }
      more = request
      request.done = run().finally(() => {
        if (more === request) more = null
      })
      return request.done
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
      set({ filters: { ...EMPTY_FILTERS, testId }, selected: [], anchor: null, detailId: null, detail: null, backTo: null, confirmDelete: null })
      useApp.getState().setPage('gallery')
      void get().load()
    },

    showBatch: (batchId) => {
      set({ filters: { ...EMPTY_FILTERS, batchId }, selected: [], anchor: null, detailId: null, detail: null, backTo: null, confirmDelete: null })
      clearTimeout(filterTimer)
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
    toggleSelected: (id) => {
      const s = get()
      set(
        nextSelection(
          s.items.map((i) => i.id),
          s.selected,
          s.anchor,
          id,
          { ctrl: true, shift: false }
        )
      )
    },

    openOriginal: async (sourceId) => {
      const from = get().detailId
      const opened = get().openDetail(sourceId)
      set({ backTo: from })
      await opened
    },
    openDetail: async (id) => {
      set({ detailId: id, backTo: null })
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
    closeDetail: () => set({ detailId: null, detail: null, backTo: null, confirmDelete: null }),
    step: async (delta) => {
      const { items, total, detailId } = get()
      const i = items.findIndex((x) => x.id === detailId)
      if (i < 0 || !detailId || stepping || trashing) return
      const next = items[i + delta]
      if (next) {
        void get().openDetail(next.id)
        return
      }
      if (delta <= 0 || items.length >= total) return
      stepping = true
      try {
        const before = new Set(items.map((x) => x.id))
        await readOn()
        const found = firstNew(before, detailId)
        if (found && get().detailId === detailId) void get().openDetail(found)
      } finally {
        stepping = false
      }
    },

    requestDelete: async (id) => {
      if (get().skipDeleteConfirm) await get().trashAndNext(id)
      else set({ confirmDelete: id })
    },
    answerDelete: async (id, dontAskAgain) => {
      set({ confirmDelete: null, ...(dontAskAgain ? { skipDeleteConfirm: true } : {}) })
      await get().trashAndNext(id)
    },
    cancelDelete: () => set({ confirmDelete: null }),
    trashAndNext: async (id) => {
      if (trashing) return
      trashing = true
      try {
        // The neighbour is found before the picture leaves the list; at the end of a page that means reading the next one.
        const { items, total } = get()
        const i = items.findIndex((x) => x.id === id)
        let next = i >= 0 ? items[i + 1]?.id : undefined
        if (i >= 0 && !next && items.length < total) {
          const before = new Set(items.map((x) => x.id))
          await readOn()
          next = firstNew(before, id)
        }
        // An original that was opened from its result goes back there.
        const prev = i > 0 ? items[i - 1].id : (get().backTo ?? undefined)
        // No note per picture: the next one on screen says it.
        await recycle([id], () => next ?? prev ?? null)
      } finally {
        trashing = false
      }
    },

    setRating: async (id, rating) => {
      const item = await guard(() => api().library.setRating(id, rating))
      if (!item) return
      changed = true
      replaceItem(item)
    },
    setTags: async (id, tags) => {
      const item = await guard(() => api().library.setTags(id, tags))
      if (!item) return
      changed = true
      replaceItem(item)
      await get().loadTags()
    },

    addTag: (id, tag) => editTags(id, (tags) => (tag && !tags.includes(tag) ? [...tags, tag] : null)),
    removeTag: (id, tag) => editTags(id, (tags) => (tags.includes(tag) ? tags.filter((x) => x !== tag) : null)),

    rateMany: async (ids, rating) => {
      await overSelection(
        ids,
        (n) => (rating ? `Rated ${pictures(n)} ${rating} ${rating === 1 ? 'star' : 'stars'}` : `Cleared the rating of ${pictures(n)}`),
        async (id) => {
          const item = await api().library.setRating(id, rating)
          changed = true
          held?.set(id, item)
        }
      )
    },
    tagMany: async (ids, tag, mode) => {
      const t = tag.trim()
      if (!t) return
      const change = (tags: string[]): string[] | null =>
        mode === 'add' ? (tags.includes(t) ? null : [...tags, t]) : tags.includes(t) ? tags.filter((x) => x !== t) : null
      const ran = await overSelection(
        ids,
        (n) => (mode === 'add' ? `Added the tag "${t}" to ${pictures(n)}` : `Removed the tag "${t}" from ${pictures(n)}`),
        (id) => editTags(id, change, true)
      )
      if (ran) await get().loadTags()
    },

    // Returns how many pictures went to the Recycle Bin.
    trash: async (ids) => {
      const res = await recycle(ids, () => null)
      if (!res) return 0
      if (!res.failed.length) notifyInfo(`${res.trashed.length === 1 ? 'Picture' : `${res.trashed.length} pictures`} moved to the Recycle Bin`)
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
  changed = false
  held = null
  more = null
  reading = null
  stepping = false
  trashing = false
  tagChains.clear()
  requestToken++
}
