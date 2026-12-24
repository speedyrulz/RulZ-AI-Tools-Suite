import { create } from 'zustand'
import type { GridCellRef, GridJob } from '@shared/grid'
import { zoomRequest } from '@shared/zoom'
import { errText, invoke } from '../lib/api'
import { upsertGrid } from '../lib/grid'
import { useApp } from './app'
import { useGrid } from './grid'

interface ZoomStore {
  /** The sweep and cell the dialog is about, as they were when it was opened; null: the dialog is closed. */
  job: GridJob | null
  cell: GridCellRef | null
  keepY: boolean
  allRows: boolean
  /** The files of the old sweep are known to have changed since. */
  filesChanged: boolean
  starting: boolean
  /** Why the start failed, or null. */
  error: string | null
  open: (job: GridJob, cell: GridCellRef) => void
  close: () => void
  setKeepY: (on: boolean) => void
  setAllRows: (on: boolean) => void
  /** Starts the zoomed sweep and shows it on the Sweep page. The Merge page and the Sweep form stay as they are. */
  start: () => Promise<void>
}

/** An answer about files that arrives for an earlier dialog is dropped. */
let seq = 0

export const useZoom = create<ZoomStore>((set, get) => ({
  job: null,
  cell: null,
  keepY: false,
  allRows: false,
  filesChanged: false,
  starting: false,
  error: null,

  open: (job, cell) => {
    if (get().starting) return
    const mine = ++seq
    set({ job, cell: { col: cell.col, row: cell.row }, keepY: false, allRows: false, filesChanged: false, error: null })
    // A hint that nothing waits for.
    void invoke('grid:filesChanged', job.id).then(
      (changed) => {
        if (mine === seq) set({ filesChanged: changed === true })
      },
      () => undefined
    )
  },

  close: () => {
    // While it starts, the answer decides: the sweep may run already.
    if (get().starting) return
    seq++
    set({ job: null, cell: null, filesChanged: false, error: null })
  },

  setKeepY: (keepY) => set({ keepY, error: null }),
  setAllRows: (allRows) => set({ allRows, error: null }),

  start: async () => {
    const { job, cell, keepY, allRows, starting } = get()
    if (!job || !cell || starting || useGrid.getState().starting) return
    const zoom = zoomRequest(job.request, cell, { keepY, allRows })
    if (zoom.problem !== null) return
    set({ starting: true, error: null })
    // As a normal start: no other one goes in beside it.
    useGrid.setState({ starting: true })
    try {
      const made = await invoke('grid:zoom', job.id, zoom.changes)
      useGrid.setState({ grids: upsertGrid(useGrid.getState().grids, made) })
      useGrid.getState().select(made.id)
      set({ starting: false })
      get().close()
      useApp.getState().setPage('sweep')
    } catch (e) {
      set({ starting: false, error: errText(e) })
    } finally {
      useGrid.setState({ starting: false })
    }
  }
}))
