import { create } from 'zustand'
import { toast } from 'sonner'
import type { LikenessJobState, LikenessStatus, LikenessView } from '@shared/likeness'
import { errText, invoke } from '../lib/api'

interface LikenessStore {
  /** null until the first answer. */
  status: LikenessStatus | null
  views: Record<string, LikenessView>
  /** The running run, or the last one that ended (null before any). */
  job: LikenessJobState | null
  /** A call that starts or stops a run is on its way. */
  calling: boolean
  loadStatus: () => Promise<void>
  load: (gridId: string) => Promise<void>
  pickPhotos: () => Promise<void>
  download: () => Promise<void>
  start: (gridId: string) => Promise<void>
  cancel: () => Promise<boolean>
  /** Subscribes to the run's events and asks for the running one (the page may have been left and opened again). */
  init: () => () => void
}

/** The order of load requests, per grid: an older answer never replaces a newer one. */
const loadSeq = new Map<string, number>()

export const useLikeness = create<LikenessStore>((set, get) => {
  const run = async (call: () => Promise<LikenessJobState | null>): Promise<boolean> => {
    set({ calling: true })
    try {
      const job = await call()
      if (job) set({ job })
      return true
    } catch (e) {
      toast.error(errText(e))
      return false
    } finally {
      set({ calling: false })
    }
  }
  return {
    status: null,
    views: {},
    job: null,
    calling: false,

    loadStatus: async () => {
      try {
        set({ status: await invoke('likeness:status') })
      } catch (e) {
        set({ status: { scorer: { state: 'unavailable', reason: errText(e) }, photos: get().status?.photos ?? [] } })
      }
    },

    load: async (gridId) => {
      const seq = (loadSeq.get(gridId) ?? 0) + 1
      loadSeq.set(gridId, seq)
      try {
        const view = await invoke('likeness:view', gridId)
        if (loadSeq.get(gridId) === seq) set({ views: { ...get().views, [gridId]: view } })
      } catch {
        /* the grid may be gone; nothing to show */
      }
    },

    pickPhotos: async () => {
      try {
        const photos = await invoke('likeness:pickPhotos')
        const status = get().status
        if (status) set({ status: { ...status, photos } })
        else await get().loadStatus()
        // Whether saved scores were made with these photos.
        await Promise.all(Object.keys(get().views).map((id) => get().load(id)))
      } catch (e) {
        toast.error(errText(e))
      }
    },

    download: async () => {
      await run(() => invoke('likeness:download'))
    },
    start: async (gridId) => {
      // Photos moved since the page was opened are named now.
      if (await run(() => invoke('likeness:start', gridId))) return
      await get().loadStatus()
    },
    cancel: () => run(() => invoke('likeness:cancel')),

    init: () => {
      const off = window.rulz.on('likeness:job', (job) => {
        set({ job })
        if (job.status === 'running') return
        if (job.gridId) void get().load(job.gridId)
        else void get().loadStatus()
      })
      void invoke('likeness:state')
        .then((job) => job && set({ job }))
        .catch(() => undefined)
      return off
    }
  }
})
