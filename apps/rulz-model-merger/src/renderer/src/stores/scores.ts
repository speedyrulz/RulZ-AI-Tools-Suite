import { create } from 'zustand'
import { toast } from 'sonner'
import type { GridScores, ScoreJobState, ScoreReference } from '@shared/scores'
import { errText, invoke } from '../lib/api'
import { useGrid } from './grid'
import { referenceKey } from '@shared/scores'
import { NO_REFERENCE, type Measure, type ReferenceChoice } from '../lib/scores'

interface ScoresStore {
  /** Saved scores by grid id (replaced as a whole, so a selector gets the same object until something changes). */
  byGrid: Record<string, GridScores>
  /** What each grid is compared with on screen ('none', 'col:3', 'pureA'). */
  chosen: Record<string, ReferenceChoice>
  measure: Measure
  /** The running job, or the last one that ended (null before any). */
  job: ScoreJobState | null
  /** A start or cancel call is on its way. */
  calling: boolean
  load: (gridId: string) => Promise<void>
  /** Forgets everything kept for a grid (it was deleted). */
  forget: (gridId: string) => void
  choose: (gridId: string, choice: ReferenceChoice) => void
  setMeasure: (m: Measure) => void
  start: (gridId: string, reference: ScoreReference, rerender: boolean) => Promise<void>
  cancel: (gridId: string) => Promise<boolean>
  /** Subscribes to the job's events and asks for the running job (the page may have been reloaded). */
  init: () => () => void
}

/** The order of load requests, per grid: an older answer for a grid never replaces a newer one for it. */
const loadSeq = new Map<string, number>()

export const useScores = create<ScoresStore>((set, get) => ({
  byGrid: {},
  chosen: {},
  measure: 'ssim',
  job: null,
  calling: false,

  load: async (gridId) => {
    const seq = (loadSeq.get(gridId) ?? 0) + 1
    loadSeq.set(gridId, seq)
    try {
      const scores = await invoke('grid:scores', gridId)
      // An older answer does not replace a newer one (nor bring back a grid that was forgotten meanwhile).
      if (loadSeq.get(gridId) === seq) set({ byGrid: { ...get().byGrid, [gridId]: scores } })
    } catch {
      /* the grid may be gone; nothing to show */
    }
  },

  forget: (gridId) => {
    loadSeq.delete(gridId)
    const { [gridId]: _s, ...byGrid } = get().byGrid
    const { [gridId]: _c, ...chosen } = get().chosen
    set({ byGrid, chosen })
  },

  choose: (gridId, choice) => set({ chosen: { ...get().chosen, [gridId]: choice || NO_REFERENCE } }),
  setMeasure: (measure) => set({ measure }),

  start: async (gridId, reference, rerender) => {
    set({ calling: true })
    try {
      const job = await invoke('grid:scoreStart', gridId, reference, rerender)
      set({ job })
    } catch (e) {
      toast.error(errText(e))
    } finally {
      set({ calling: false })
    }
  },

  cancel: async (gridId) => {
    set({ calling: true })
    try {
      const job = await invoke('grid:scoreCancel', gridId)
      if (job) set({ job })
      return true
    } catch (e) {
      toast.error(errText(e))
      return false
    } finally {
      set({ calling: false })
    }
  },

  init: () => {
    const off = window.rulz.on('grid:score', (job) => {
      const before = get().job
      set({ job })
      // A job that ended changed the saved scores (also a cancelled one: the kept images may differ).
      if (job.status !== 'running') void get().load(job.gridId)
      // The new Model A alone images replaced the old ones: the old scores are gone from disk, so from the page at once.
      else if (before && before.gridId === job.gridId && before.status === 'running' && before.phase === 'rendering' && job.phase === 'scoring') {
        const { [job.gridId]: _s, ...byGrid } = get().byGrid
        set({ byGrid })
        void get().load(job.gridId)
      }
    })
    // A grid that was deleted: nothing of it is kept.
    const offGrids = useGrid.subscribe((s, prev) => {
      if (s.grids === prev.grids) return
      const ids = new Set(s.grids.map((g) => g.id))
      const { byGrid, chosen } = get()
      for (const id of new Set([...Object.keys(byGrid), ...Object.keys(chosen)])) if (!ids.has(id) && prev.grids.some((g) => g.id === id)) get().forget(id)
    })
    void invoke('grid:scoreState')
      .then((job) => {
        if (!job) return
        set({ job })
        // A page opened (or reloaded) while a job runs: with no choice made for that grid, its job's reference is shown.
        if (job.status === 'running' && !get().chosen[job.gridId]) get().choose(job.gridId, referenceKey(job.reference))
      })
      .catch(() => undefined)
    return () => {
      off()
      offGrids()
    }
  }
}))
