import { create } from 'zustand'
import { toast } from 'sonner'
import type { HistoryEntry } from '@shared/history'
import { errText, invoke } from '../lib/api'
import { combineJobIsActive, combineStartReason } from '../lib/combine'
import { extractJobIsActive, extractStartReason } from '../lib/extract'
import { buildBlockState, gridBlockReason } from '../lib/grid'
import { entryId, mergeStartReason, onlyFavouritesChanged, rerunBlockReason, snapshotChanged, snapshotOf, sortEntries, type HistoryFilter } from '../lib/history'
import { loraMergeBlockReason } from '../lib/loraMerge'
import { useApp, type Page } from './app'
import { useCombine } from './combine'
import { useDiff } from './diffmap'
import { useExtract } from './extract'
import { useGrid } from './grid'
import { useLoraMerge } from './loraMerge'
import { useMerge } from './merge'
import { blockState, useQuant } from './quant'
import { useMeasure } from './quantMeasure'
import { useMix } from './quantMix'
import { useVerify } from './quantVerify'
import { measureJobIsActive } from '../lib/quantMeasure'
import { verifyJobIsActive } from '../lib/quantVerify'
import { quantBlockReason } from '../lib/quant'

interface HistoryStore {
  entries: HistoryEntry[]
  /** True once the first list has arrived. */
  loaded: boolean
  /** Why the last read of the history failed, or null. */
  error: string | null
  filter: HistoryFilter
  query: string
  setFilter: (f: HistoryFilter) => void
  setQuery: (q: string) => void
  refresh: () => Promise<void>
  /** Fills the entry's page with its recipe and opens that page. Resolves true when nothing needed was missing. */
  reopen: (e: HistoryEntry) => Promise<boolean>
  /** Reopen, then press that page's start through its store (so the store's and the main process's checks apply). */
  rerun: (e: HistoryEntry) => Promise<void>
  /** Merge, LoRA merge, extract, combine and quantize entries only (the saved file stays). */
  remove: (e: HistoryEntry) => Promise<void>
  openInResults: (gridId: string) => Promise<void>
  init: () => () => void
}

let refreshSeq = 0
let refreshTimer: number | undefined
const REFRESH_DELAY_MS = 300

function connected(): boolean {
  const s = useApp.getState().status
  return !!s?.reachable && (s.own || s.sharedQueueAccepted)
}

/** Resolves when the store's source-file check is not running (at once if it is not), or after `ms`. */
function settled(store: {
  getState: () => { checking: boolean }
  subscribe: (l: (s: { checking: boolean }) => void) => () => void
}, ms = 60000): Promise<void> {
  if (!store.getState().checking) return Promise.resolve()
  return new Promise((resolve) => {
    const done = (): void => {
      window.clearTimeout(timer)
      off()
      resolve()
    }
    const off = store.subscribe((s) => {
      if (!s.checking) done()
    })
    const timer = window.setTimeout(done, ms)
  })
}

const CHANGED_TEXT = 'Re-run stopped: the recipe was changed.'

/** What the LoRA merge form holds (compared before Re-run starts). */
function loraForm(l: ReturnType<typeof useLoraMerge.getState>): unknown {
  return { rows: l.rows, mode: l.mode, rank: l.rank, dtype: l.dtype, outputName: l.outputName }
}

/** What the Extract form holds (compared before Re-run starts). */
function extractForm(x: ReturnType<typeof useExtract.getState>): unknown {
  return { recipe: x.recipe }
}

/** What the Combine form holds (compared before Re-run starts). */
function combineForm(c: ReturnType<typeof useCombine.getState>): unknown {
  return { recipe: c.recipe }
}

/** What the Quantize form holds (compared before Re-run starts). */
function quantForm(): unknown {
  const { source, format, outputName } = useQuant.getState()
  return { source, format, outputName }
}

/** What the Sweep form and the Merge recipe hold (compared before Re-run starts a grid). */
function gridForm(): Record<string, unknown> {
  const g = useGrid.getState()
  return {
    recipe: useMerge.getState().recipe,
    axisKey: g.axisKey,
    valuesText: g.valuesText,
    models: g.models,
    loraFiles: g.loraFiles,
    loraFileStrength: g.loraFileStrength,
    blockKeys: g.blockKeys,
    axisYKey: g.axisYKey,
    valuesTextY: g.valuesTextY,
    blockKeysY: g.blockKeysY,
    rowKind: g.rowKind,
    prompts: g.prompts,
    seed: g.seed,
    seeds: g.seeds,
    template: g.template?.path ?? null,
    twoGpus: g.twoGpus,
    twoReferences: g.twoReferences,
    twoSecond: g.twoSecond
  }
}

function openPage(p: Page): void {
  useApp.getState().setPage(p)
}

export const useHistory = create<HistoryStore>((set, get) => ({
  entries: [],
  loaded: false,
  error: null,
  filter: 'all',
  query: '',

  setFilter: (filter) => set({ filter }),
  setQuery: (query) => set({ query }),

  refresh: async () => {
    const seq = ++refreshSeq
    try {
      const list = await invoke('history:list')
      if (seq === refreshSeq) set({ entries: sortEntries(list), loaded: true, error: null })
    } catch (e) {
      // The page shows it, with a button to try again; what was read before stays on it.
      if (seq === refreshSeq) set({ error: errText(e) })
    }
  },

  reopen: async (e) => {
    if (e.kind === 'merge') {
      useMerge.getState().replaceRecipe(e.job.recipe)
      openPage('merge')
      return true
    }
    if (e.kind === 'loraMerge') {
      useLoraMerge.getState().replaceRecipe(e.job.recipe)
      openPage('loras')
      return true
    }
    if (e.kind === 'extract') {
      useExtract.getState().replaceRecipe(e.job.recipe)
      openPage('merge')
      return true
    }
    if (e.kind === 'combine') {
      useCombine.getState().replaceRecipe(e.job.recipe)
      openPage('merge')
      return true
    }
    if (e.kind === 'quantize') {
      if (e.job.recipe.format === 'mix') {
        // A mix build has no quick recipe to fill: open the Mixes section on its report and mix.
        useQuant.getState().setSection('mixes')
        openPage('quantize')
        if (e.job.mix) await useMix.getState().openMix(e.job.mix.reportId, e.job.mix.mixId)
        return true
      }
      useQuant.getState().setSection('quick')
      useQuant.getState().replaceRecipe(e.job.recipe)
      openPage('quantize')
      return true
    }
    if (e.kind === 'quantMeasure') {
      await useMeasure.getState().replaceRequest(e.job.request)
      return true
    }
    if (e.kind === 'quantVerify') {
      await useVerify.getState().replaceRequest(e.job.request)
      return true
    }
    openPage('sweep')
    return useGrid.getState().loadRequest(e.job.request)
  },

  rerun: async (e) => {
    const blocked = rerunBlockReason(e, {
      connected: connected(),
      merges: useMerge.getState().jobs,
      loraMerges: useLoraMerge.getState().jobs,
      extracts: useExtract.getState().jobs,
      combines: useCombine.getState().jobs,
      quantizes: useQuant.getState().jobs,
      measures: useMeasure.getState().jobs,
      verifies: useVerify.getState().jobs
    })
    if (blocked) {
      toast.error(blocked)
      return
    }
    if (e.kind === 'quantMeasure') {
      await useMeasure.getState().rerun(e.job.request)
      return
    }
    if (e.kind === 'quantVerify') {
      await useVerify.getState().rerun(e.job.request)
      return
    }
    const reopening = get().reopen(e)
    // A sweep's form is filled at once, but its workflow file loads after that: an edit made meanwhile counts too.
    const filled = e.kind === 'grid' ? snapshotOf({ ...gridForm(), template: null }) : ''
    const ok = await reopening
    if (e.kind === 'quantize') {
      const snap = snapshotOf(quantForm())
      await useQuant.getState().ensureReady()
      if (snapshotChanged(snap, quantForm())) {
        toast.error(CHANGED_TEXT)
        return
      }
      const reason = quantBlockReason({ ...blockState(useQuant.getState()), measureBusy: useMeasure.getState().jobs.some((j) => measureJobIsActive(j.status)), verifyBusy: useVerify.getState().jobs.some((j) => verifyJobIsActive(j.status)), lpipsBusy: useQuant.getState().lpipsInstalling })
      if (reason) {
        toast.error(`Re-run did not start: ${reason}`)
        return
      }
      await useQuant.getState().start()
      return
    }
    if (e.kind === 'merge') {
      const snap = snapshotOf(useMerge.getState().recipe)
      // The page runs its source-file check when the recipe changes; wait for it, then apply the button's own conditions.
      await settled(useMerge)
      const m = useMerge.getState()
      if (snapshotChanged(snap, m.recipe)) {
        toast.error(CHANGED_TEXT)
        return
      }
      const reason = mergeStartReason({
        recipe: m.recipe,
        connected: connected(),
        nodes: useApp.getState().capabilities?.nodes ?? null,
        jobs: m.jobs,
        check: m.check,
        checking: m.checking,
        checkError: m.checkError,
        starting: m.starting
      })
      if (reason) {
        toast.error(`Re-run did not start: ${reason}`)
        return
      }
      await m.start()
      return
    }
    if (e.kind === 'extract') {
      const snap = snapshotOf(extractForm(useExtract.getState()))
      // The page checks the two files when the recipe changes; wait for it, then apply the button's own conditions.
      await settled(useExtract)
      const x = useExtract.getState()
      if (snapshotChanged(snap, extractForm(x))) {
        toast.error(CHANGED_TEXT)
        return
      }
      const reason = extractStartReason({
        recipe: x.recipe,
        jobs: x.jobs,
        check: x.check,
        checkKey: x.checkKey,
        checking: x.checking,
        checkError: x.checkError,
        starting: x.starting,
        combineRunning: useCombine.getState().jobs.some((j) => combineJobIsActive(j.status))
      })
      if (reason) {
        toast.error(`Re-run did not start: ${reason}`)
        return
      }
      await x.start()
      return
    }
    if (e.kind === 'combine') {
      const snap = snapshotOf(combineForm(useCombine.getState()))
      // The page checks the files when the recipe changes; wait for it, then apply the button's own conditions.
      await settled(useCombine)
      const c = useCombine.getState()
      if (snapshotChanged(snap, combineForm(c))) {
        toast.error(CHANGED_TEXT)
        return
      }
      const reason = combineStartReason({
        recipe: c.recipe,
        jobs: c.jobs,
        otherRunning: useExtract.getState().jobs.some((j) => extractJobIsActive(j.status)) ? 'extract' : useDiff.getState().job?.status === 'running' ? 'compare' : null,
        check: c.check,
        checkKey: c.checkKey,
        checking: c.checking,
        checkError: c.checkError,
        starting: c.starting
      })
      if (reason) {
        toast.error(`Re-run did not start: ${reason}`)
        return
      }
      await c.start()
      return
    }
    if (e.kind === 'loraMerge') {
      const snap = snapshotOf(loraForm(useLoraMerge.getState()))
      await settled(useLoraMerge)
      const l = useLoraMerge.getState()
      if (snapshotChanged(snap, loraForm(l))) {
        toast.error(CHANGED_TEXT)
        return
      }
      const reason = loraMergeBlockReason({
        rows: l.rows,
        check: l.check,
        checking: l.checking,
        checkError: l.checkError,
        jobs: l.jobs,
        starting: l.starting,
        outputName: l.outputName,
        mode: l.mode
      })
      if (reason) {
        toast.error(`Re-run did not start: ${reason}`)
        return
      }
      await l.start()
      return
    }
    if (!ok) return // the workflow could not be loaded; a toast said so
    if (snapshotChanged(filled, { ...gridForm(), template: null })) {
      toast.error(CHANGED_TEXT)
      return
    }
    // What the form holds now is what the user asked to run again. Take it before waiting: an edit made while the Merge page
    // checks the files, or a block node or fixed block values the check replaces, then stops the Re-run.
    const snap = snapshotOf(gridForm())
    // The Merge page checks the files after Reopen and that tells which blocks the model has: wait for it.
    await settled(useMerge)
    await useGrid.getState().loadList()
    // A sweep on two cards is checked again now. Its ticks were not carried over, so a warning stops the Re-run here.
    if (useGrid.getState().twoGpus) await useGrid.getState().checkTwoNow()
    if (snapshotChanged(snap, gridForm())) {
      toast.error(CHANGED_TEXT)
      return
    }
    const g = useGrid.getState()
    const m = useMerge.getState()
    const reason = gridBlockReason(buildBlockState(connected(), g, m.recipe, m.check))
    if (reason) {
      toast.error(reason)
      return
    }
    await g.start()
  },

  remove: async (e) => {
    if (e.kind === 'grid') return
    const id = entryId(e)
    try {
      await invoke('history:remove', e.kind, e.job.id)
    } catch (err) {
      // Keep the row: it is still in the history on disk.
      toast.error(errText(err))
      return
    }
    set({ entries: get().entries.filter((x) => entryId(x) !== id) })
  },

  openInResults: async (gridId) => {
    await useGrid.getState().loadList()
    useGrid.getState().select(gridId)
    openPage('results')
  },

  init: () => {
    const schedule = (): void => {
      window.clearTimeout(refreshTimer)
      refreshTimer = window.setTimeout(() => {
        // Only the History page shows the entries, and it reads them again each time it opens.
        if (useApp.getState().page === 'history') void get().refresh()
      }, REFRESH_DELAY_MS)
    }
    const offChanged = window.rulz.on('history:changed', schedule)
    // A grid reaching a final status is a new history entry. Starring cells only changes favourites: not worth a rescan.
    const offGrid = window.rulz.on('grid:job', (job) => {
      if (job.status === 'running') return
      const known = get().entries.find((x) => x.kind === 'grid' && x.job.id === job.id)
      if (known && known.kind === 'grid' && onlyFavouritesChanged(known.job, job)) return
      schedule()
    })
    return () => {
      window.clearTimeout(refreshTimer)
      offChanged()
      offGrid()
    }
  }
}))
