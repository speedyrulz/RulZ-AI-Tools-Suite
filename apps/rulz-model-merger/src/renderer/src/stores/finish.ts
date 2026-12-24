import { create } from 'zustand'
import type { GridJob } from '@shared/grid'
import type { GridFinishPlan } from '@shared/gridFinish'
import { errText, invoke } from '../lib/api'
import { keepTicks } from '../lib/finish'
import { upsertGrid } from '../lib/grid'
import { useApp } from './app'
import { useGrid } from './grid'
import { starsSaved } from './results'

interface FinishStore {
  /** The sweep the dialog is about, as it was when it was opened; null: the dialog is closed. */
  job: GridJob | null
  plan: GridFinishPlan | null
  checking: boolean
  starting: boolean
  /** Why the check or the start failed, or null. */
  error: string | null
  /** Codes of the points the user agreed to. */
  ticks: string[]
  open: (job: GridJob) => void
  close: () => void
  /** Asks the main process again what is missing and what is in the way. */
  check: () => Promise<void>
  tick: (code: string, on: boolean) => void
  /** Starts the missing images and shows them on the Sweep page. */
  finish: () => Promise<void>
}

/** The newest check wins; closing the dialog makes every answer that is on its way an old one. */
let seq = 0

export const useFinish = create<FinishStore>((set, get) => ({
  job: null,
  plan: null,
  checking: false,
  starting: false,
  error: null,
  ticks: [],

  open: (job) => {
    if (get().starting) return
    set({ job, plan: null, error: null, ticks: [] })
    void get().check()
  },

  close: () => {
    // While it starts, the answer decides: the sweep may run already.
    if (get().starting) return
    seq++
    set({ job: null, plan: null, checking: false, error: null, ticks: [] })
  },

  check: async () => {
    const id = get().job?.id
    if (!id) return
    const mine = ++seq
    set({ checking: true, error: null })
    try {
      const plan = await invoke('grid:finishPlan', id)
      if (mine === seq) set({ plan, checking: false, ticks: keepTicks(get().ticks, plan) })
    } catch (e) {
      if (mine === seq) set({ plan: null, checking: false, error: errText(e) })
    }
  },

  tick: (code, on) => set({ ticks: on ? [...get().ticks.filter((t) => t !== code), code] : get().ticks.filter((t) => t !== code) }),

  finish: async () => {
    const { job: shown, starting, ticks } = get()
    if (!shown || starting) return
    set({ starting: true, error: null })
    try {
      await starsSaved()
      const job = await invoke('grid:finish', shown.id, ticks)
      useGrid.setState({ grids: upsertGrid(useGrid.getState().grids, job) })
      useGrid.getState().select(job.id)
      set({ starting: false })
      get().close()
      useApp.getState().setPage('sweep')
    } catch (e) {
      // What is in the way now is asked again; the reason is shown when that does not say it.
      set({ starting: false })
      await get().check()
      const s = get()
      if (s.job?.id === shown.id && !s.error && !s.plan?.blocks.length) set({ error: errText(e) })
    }
  }
}))
