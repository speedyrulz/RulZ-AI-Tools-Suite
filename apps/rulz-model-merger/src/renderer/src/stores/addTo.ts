import { create } from 'zustand'
import { GRID_START_CANCELLED, type GridJob } from '@shared/grid'
import type { GridAddPlan } from '@shared/gridAdd'
import { NOTHING_TYPED, addStartReason, changesOf, draftOf, draftProblem, isChanged, type AddDraft, type AddTyped } from '../lib/addTo'
import { errText, invoke } from '../lib/api'
import { keepTicks } from '../lib/finish'
import { upsertGrid } from '../lib/grid'
import { useApp } from './app'
import { useGrid } from './grid'
import { starsSaved } from './results'

/** So that several quick changes are one check. */
const CHECK_DELAY_MS = 400

interface AddToStore {
  /** The sweep the dialog is about, as it was when it was opened; null: the dialog is closed. */
  job: GridJob | null
  draft: AddDraft
  typed: AddTyped
  /** The answer for this very draft; null while there is none. */
  plan: GridAddPlan | null
  checking: boolean
  starting: boolean
  /** Why the check or the start failed, or null. */
  error: string | null
  /** Codes of the points the user agreed to. */
  ticks: string[]
  /** The yes to a big sweep. */
  big: boolean
  open: (job: GridJob) => void
  close: () => void
  edit: (patch: Partial<AddDraft>) => void
  type: (patch: Partial<AddTyped>) => void
  /** Back to the lists of the sweep, and nothing typed. */
  undo: () => void
  /** Asks the main process how many images are copied and made, and what is in the way. */
  check: () => Promise<void>
  tick: (code: string, on: boolean) => void
  setBig: (on: boolean) => void
  start: () => Promise<void>
}

const EMPTY: AddDraft = { values: [], files: [], valuesY: [], prompts: [], seeds: [] }
const CLOSED = { job: null, draft: EMPTY, typed: NOTHING_TYPED, plan: null, checking: false, error: null, ticks: [], big: false }

/** The newest check wins; a change or closing the dialog makes every answer that is on its way an old one. */
let seq = 0
let timer: ReturnType<typeof setTimeout> | undefined

export const useAddTo = create<AddToStore>((set, get) => ({
  ...CLOSED,
  starting: false,

  open: (job) => {
    if (get().starting) return
    seq++
    clearTimeout(timer)
    set({ ...CLOSED, job, draft: draftOf(job) })
    // The lists to choose files from.
    if (job.request.axis.kind === 'loraFile') void useApp.getState().refreshCapabilities()
    if (job.request.axis.kind === 'modelFile') void useGrid.getState().loadAvailableModels()
  },

  close: () => {
    // While it starts, the answer decides: the sweep may run already.
    if (get().starting) return
    seq++
    clearTimeout(timer)
    set(CLOSED)
  },

  edit: (patch) => {
    const { job, draft, starting } = get()
    if (!job || starting) return
    const next = { ...draft, ...patch }
    seq++
    clearTimeout(timer)
    const ask = isChanged(job, next) && draftProblem(job, next) === null
    // A yes to a big sweep was for the number of images that was shown.
    set({ draft: next, plan: null, error: null, big: false, checking: ask })
    if (ask) timer = setTimeout(() => void get().check(), CHECK_DELAY_MS)
  },

  type: (patch) => set({ typed: { ...get().typed, ...patch } }),

  undo: () => {
    const { job, starting } = get()
    if (!job || starting) return
    get().edit(draftOf(job))
    set({ typed: NOTHING_TYPED })
  },

  check: async () => {
    const { job, draft } = get()
    if (!job) return
    clearTimeout(timer)
    const mine = ++seq
    set({ checking: true, error: null })
    try {
      const plan = await invoke('grid:addPlan', job.id, changesOf(job, draft))
      if (mine === seq) set({ plan, checking: false, ticks: keepTicks(get().ticks, plan) })
    } catch (e) {
      if (mine === seq) set({ plan: null, checking: false, error: errText(e) })
    }
  },

  tick: (code, on) => set({ ticks: on ? [...get().ticks.filter((t) => t !== code), code] : get().ticks.filter((t) => t !== code) }),
  setBig: (big) => set({ big }),

  start: async () => {
    const s = get()
    const { job, draft, ticks } = s
    const { grids, starting: busy } = useGrid.getState()
    if (!job || addStartReason({ ...s, job, grids, busy }) !== null) return
    set({ starting: true, error: null })
    // As a normal start: no other one goes in beside it.
    useGrid.setState({ starting: true })
    try {
      await starsSaved()
      const made = await invoke('grid:addTo', job.id, changesOf(job, draft), ticks)
      useGrid.setState({ grids: upsertGrid(useGrid.getState().grids, made) })
      useGrid.getState().select(made.id)
      set({ starting: false })
      get().close()
      useApp.getState().setPage('sweep')
    } catch (e) {
      set({ starting: false })
      const why = errText(e)
      if (why === GRID_START_CANCELLED) return
      // What is in the way now is asked again; the reason is shown when that does not say it.
      await get().check()
      const now = get()
      if (now.job?.id === job.id && !now.error && !now.plan?.blocks.length) set({ error: why })
    } finally {
      useGrid.setState({ starting: false })
    }
  }
}))
