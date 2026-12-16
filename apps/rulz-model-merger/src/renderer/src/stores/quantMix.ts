import { create } from 'zustand'
import { toast } from 'sonner'
import type { QuantFormat, QuantMix, QuantOptimizerSettings, QuantReport, QuantReportMeta } from '@shared/quant'
import { DEFAULT_OPTIMIZER_SETTINGS, computeAssignments, computeEstimates, type MixAssignment, type MixEstimate } from '@shared/quantOptimizer'
import { call, errText, invoke } from '../lib/api'
import { engineBlockReason, quantJobIsActive, upsertQuantJob } from '../lib/quant'
import { measureJobIsActive } from '../lib/quantMeasure'
import {
  DEFAULT_LAYER_FILTER,
  MIX_MAX,
  clampSettings,
  copyMixName,
  defaultMixOutputName,
  messageOf,
  mixBuildReason,
  mixQueueReason,
  mixDirty,
  mixNameError,
  nextMixName,
  nextPin,
  validPins,
  withDefaultTarget,
  withPin,
  type LayerFilter,
  type LayerSort
} from '../lib/quantMix'
import { useApp } from './app'
import { useMeasure } from './quantMeasure'
import { useQuant } from './quant'
import { useQueue } from './queue'
import { useVerify } from './quantVerify'
import { verifyJobIsActive } from '../lib/quantVerify'

export const SAVE_DELAY_MS = 600

export type HeatMode = 'format' | 'sensitivity'
export type SaveState = 'idle' | 'saving' | 'saved' | 'error'

export interface MixComputed {
  assignment: MixAssignment
  estimate: MixEstimate
}

interface MixStore {
  reports: QuantReportMeta[]
  reportsLoading: boolean
  reportsError: string | null
  reportId: string | null
  meta: QuantReportMeta | null
  report: QuantReport | null
  detailLoading: boolean
  detailError: string | null
  /** The saved mixes of the open report. */
  mixes: QuantMix[]
  /** The settings the controls show. */
  settings: QuantOptimizerSettings
  /** The saved mix the settings came from (null = a new, unsaved one). */
  loadedMixId: string | null
  computed: MixComputed | null
  computeError: string | null
  heat: HeatMode
  layerFilter: LayerFilter
  layerSort: LayerSort
  saveState: SaveState
  saveError: string | null
  /** Output names typed per mix id (until typed, the default follows the mix name). */
  outputNames: Record<string, string>
  building: boolean
  /** An error text from setting the report's source (shown beside the picker). */
  sourceError: string | null
  settingSource: boolean
  loadReports: () => Promise<void>
  /** Mix edits that could not be saved are in the way of opening another report: the report asked for and the save error.
   *  The page asks whether to switch anyway; null when nothing is waiting. */
  switchBlock: { id: string | null; error: string } | null
  /** Opens a report (null closes it). Resolves when its detail is loaded. Edits that could not be saved block the switch
   *  (see switchBlock) unless `force` is set. */
  selectReport: (id: string | null, force?: boolean) => Promise<void>
  /** The user chose to switch anyway: the unsaved edits are dropped. */
  confirmSwitch: () => Promise<void>
  /** The user chose to stay on the open report. */
  cancelSwitch: () => void
  importReport: () => Promise<void>
  deleteReport: (id: string) => Promise<void>
  setReportSource: (source: string) => Promise<void>
  /** Changes the working settings; recomputes on the next animation frame. */
  patchSettings: (patch: Partial<QuantOptimizerSettings>) => void
  setMode: (mode: QuantOptimizerSettings['mode']) => void
  /** Cycles the pin of a layer through "none" and its allowed formats. */
  cyclePin: (layerName: string) => void
  setPin: (layerName: string, format: QuantFormat | undefined) => void
  releasePins: () => void
  recomputeNow: () => void
  setHeat: (h: HeatMode) => void
  setLayerFilter: (patch: Partial<LayerFilter>) => void
  setLayerSort: (s: LayerSort) => void
  /** Adds the working settings as a new mix. Returns the mix, or null when it could not be added. */
  saveAsMix: (name?: string) => QuantMix | null
  updateMix: (id: string) => void
  loadMix: (id: string) => void
  renameMix: (id: string, name: string) => string | null
  duplicateMix: (id: string) => void
  deleteMix: (id: string) => void
  setOutputName: (mixId: string, name: string) => void
  outputNameFor: (mixId: string) => string
  buildReason: (mixId: string) => string | null
  build: (mixId: string) => Promise<void>
  /** Why "Add to queue" is off for this mix (the form's reasons only: running work does not matter), or null. */
  queueReason: (mixId: string) => string | null
  /** Puts a build of this saved mix in the queue. The mixes are saved first, as for Build. Resolves true when it was added. */
  addToQueue: (mixId: string) => Promise<boolean>
  exportRecipe: (mixId: string) => Promise<void>
  /** History > Reopen of a mix build: opens the Mixes section on that report and mix. */
  openMix: (reportId: string, mixId: string) => Promise<void>
  /** Saves the mixes now (also what the debounce calls). */
  flushSave: () => Promise<void>
  init: () => () => void
}

let reportsSeq = 0
let detailSeq = 0
let frame: number | undefined
let saveTimer: number | undefined
/** The save that is out now, if any. */
let inflight: Promise<void> | null = null
/** Bumped on every edit of the mixes; a save answer is only adopted when no edit came after it was sent. */
let revision = 0
/** True while there are edits the main process has not got yet. */
let pendingSave = false

/** Runs `fn` once, on the next animation frame or after 50 ms, whichever comes first (a window that paints no frames,
 *  such as a hidden or minimised one, still gets its numbers). Returns a handle for cancelFrame. */
let frameSeq = 0
const frameHandles = new Map<number, { raf?: number; timer: number }>()
function raf(fn: () => void): number {
  const id = ++frameSeq
  const w = window as unknown as { requestAnimationFrame?: (cb: () => void) => number }
  const run = (): void => {
    if (!frameHandles.has(id)) return
    cancelFrame(id)
    fn()
  }
  frameHandles.set(id, { raf: w.requestAnimationFrame ? w.requestAnimationFrame(run) : undefined, timer: window.setTimeout(run, w.requestAnimationFrame ? 50 : 16) })
  return id
}

function cancelFrame(id: number | undefined): void {
  if (id === undefined) return
  const h = frameHandles.get(id)
  if (!h) return
  frameHandles.delete(id)
  window.clearTimeout(h.timer)
  const w = window as unknown as { cancelAnimationFrame?: (id: number) => void }
  if (h.raf !== undefined && w.cancelAnimationFrame) w.cancelAnimationFrame(h.raf)
}

function uid(): string {
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`
}

export const useMix = create<MixStore>((set, get) => ({
  reports: [],
  reportsLoading: false,
  reportsError: null,
  reportId: null,
  meta: null,
  report: null,
  detailLoading: false,
  detailError: null,
  mixes: [],
  settings: { ...DEFAULT_OPTIMIZER_SETTINGS, pins: {} },
  loadedMixId: null,
  computed: null,
  computeError: null,
  heat: 'format',
  layerFilter: DEFAULT_LAYER_FILTER,
  layerSort: 'name',
  saveState: 'idle',
  saveError: null,
  outputNames: {},
  building: false,
  sourceError: null,
  settingSource: false,
  switchBlock: null,

  loadReports: async () => {
    const seq = ++reportsSeq
    set({ reportsLoading: true, reportsError: null })
    try {
      const reports = await invoke('quant:reports')
      if (seq !== reportsSeq) return
      set({ reports, reportsLoading: false })
      // The open report may be gone (deleted elsewhere), or changed (its source set).
      const id = get().reportId
      if (id && !reports.some((r) => r.id === id)) await get().selectReport(null, true)
    } catch (e) {
      if (seq !== reportsSeq) return
      set({ reportsLoading: false, reportsError: errText(e) })
    }
  },

  selectReport: async (id, force = false) => {
    const seq = ++detailSeq
    // Wait for a save that is out and for edits not sent yet.
    await get().flushSave()
    // Edits that could not be saved are not dropped without asking.
    if (!force && pendingSave && get().saveState === 'error' && get().reportId) {
      if (seq === detailSeq) detailSeq--
      set({ switchBlock: { id, error: get().saveError ?? 'unknown error' } })
      return
    }
    set({ switchBlock: null })
    pendingSave = false
    window.clearTimeout(saveTimer)
    cancelFrame(frame)
    if (!id) {
      set({ reportId: null, meta: null, report: null, mixes: [], computed: null, computeError: null, detailError: null, detailLoading: false, loadedMixId: null, saveState: 'idle', sourceError: null })
      return
    }
    set({ reportId: id, meta: null, report: null, mixes: [], computed: null, computeError: null, detailError: null, detailLoading: true, loadedMixId: null, saveState: 'idle', sourceError: null })
    try {
      const d = await invoke('quant:report', id)
      if (seq !== detailSeq) return
      const settings = withDefaultTarget({ ...DEFAULT_OPTIMIZER_SETTINGS, pins: {} }, d.report)
      set({ meta: d.meta, report: d.report, mixes: d.mixes, detailLoading: false, settings, loadedMixId: null })
      get().recomputeNow()
    } catch (e) {
      if (seq !== detailSeq) return
      set({ detailLoading: false, detailError: errText(e) })
    }
  },

  confirmSwitch: async () => {
    const block = get().switchBlock
    set({ switchBlock: null })
    if (block) await get().selectReport(block.id, true)
  },

  cancelSwitch: () => set({ switchBlock: null }),

  importReport: async () => {
    try {
      const meta = await invoke('quant:importReport')
      if (!meta) return
      await get().loadReports()
      await get().selectReport(meta.id)
    } catch (e) {
      toast.error(errText(e))
    }
  },

  deleteReport: async (id) => {
    try {
      await invoke('quant:deleteReport', id)
    } catch (e) {
      toast.error(errText(e))
      return
    }
    if (get().reportId === id) {
      window.clearTimeout(saveTimer)
      await get().selectReport(null, true)
    }
    await get().loadReports()
  },

  setReportSource: async (source) => {
    const id = get().reportId
    if (!id || get().settingSource) return
    set({ settingSource: true, sourceError: null })
    try {
      const meta = await invoke('quant:setReportSource', id, source)
      if (get().reportId === id) set({ meta })
      set({ reports: get().reports.map((r) => (r.id === id ? meta : r)) })
    } catch (e) {
      set({ sourceError: errText(e) })
    } finally {
      set({ settingSource: false })
    }
  },

  patchSettings: (patch) => {
    const report = get().report
    let next = clampSettings({ ...get().settings, ...patch })
    if (report) next = withDefaultTarget(next, report)
    set({ settings: next })
    cancelFrame(frame)
    frame = raf(() => get().recomputeNow())
  },

  setMode: (mode) => get().patchSettings({ mode }),

  cyclePin: (name) => {
    const report = get().report
    const layer = report?.layers.find((l) => l.name === name)
    if (!layer) return
    const pins = get().settings.pins
    get().patchSettings({ pins: withPin(pins, name, nextPin(layer, pins[name])) })
  },

  setPin: (name, format) => get().patchSettings({ pins: withPin(get().settings.pins, name, format) }),

  releasePins: () => get().patchSettings({ pins: {} }),

  recomputeNow: () => {
    cancelFrame(frame)
    frame = undefined
    const { report, settings } = get()
    if (!report) {
      set({ computed: null, computeError: null })
      return
    }
    try {
      const assignment = computeAssignments(report, settings)
      const estimate = computeEstimates(report, assignment.assignments)
      set({ computed: { assignment, estimate }, computeError: null })
    } catch (e) {
      set({ computed: null, computeError: messageOf(e) })
    }
  },

  setHeat: (heat) => set({ heat }),
  setLayerFilter: (patch) => set({ layerFilter: { ...get().layerFilter, ...patch } }),
  setLayerSort: (layerSort) => set({ layerSort }),

  saveAsMix: (name) => {
    const { mixes, report } = get()
    if (!report) return null
    if (mixes.length >= MIX_MAX) {
      toast.error(`A report keeps at most ${MIX_MAX} mixes.`)
      return null
    }
    const finalName = (name ?? nextMixName(mixes)).trim()
    const err = mixNameError(finalName, mixes)
    if (err) {
      toast.error(err)
      return null
    }
    const now = Date.now()
    const mix: QuantMix = { id: uid(), name: finalName, settings: cloneSettings(get().settings), createdAt: now, updatedAt: now }
    set({ mixes: [...mixes, mix], loadedMixId: mix.id })
    scheduleSave()
    return mix
  },

  updateMix: (id) => {
    const mixes = get().mixes
    if (!mixes.some((m) => m.id === id)) return
    const now = Date.now()
    set({ mixes: mixes.map((m) => (m.id === id ? { ...m, settings: cloneSettings(get().settings), updatedAt: now } : m)) })
    scheduleSave()
  },

  loadMix: (id) => {
    const { mixes, report } = get()
    const mix = mixes.find((m) => m.id === id)
    if (!mix || !report) return
    // A saved pin that no longer fits the report is dropped, not carried along.
    const settings = withDefaultTarget(clampSettings({ ...mix.settings, pins: validPins(report, mix.settings.pins) }), report)
    set({ settings, loadedMixId: id })
    get().recomputeNow()
  },

  renameMix: (id, name) => {
    const mixes = get().mixes
    const err = mixNameError(name, mixes, id)
    if (err) return err
    set({ mixes: mixes.map((m) => (m.id === id ? { ...m, name: name.trim(), updatedAt: Date.now() } : m)) })
    scheduleSave()
    return null
  },

  duplicateMix: (id) => {
    const { mixes } = get()
    const src = mixes.find((m) => m.id === id)
    if (!src) return
    if (mixes.length >= MIX_MAX) {
      toast.error(`A report keeps at most ${MIX_MAX} mixes.`)
      return
    }
    const now = Date.now()
    const copy: QuantMix = { id: uid(), name: copyMixName(src.name, mixes), settings: cloneSettings(src.settings), createdAt: now, updatedAt: now }
    set({ mixes: [...mixes, copy] })
    scheduleSave()
  },

  deleteMix: (id) => {
    set({ mixes: get().mixes.filter((m) => m.id !== id), loadedMixId: get().loadedMixId === id ? null : get().loadedMixId })
    scheduleSave()
  },

  setOutputName: (mixId, name) => set({ outputNames: { ...get().outputNames, [mixId]: name } }),

  outputNameFor: (mixId) => {
    const typed = get().outputNames[mixId]
    if (typed !== undefined) return typed
    const mix = get().mixes.find((m) => m.id === mixId)
    const source = get().meta?.source
    return mix && source ? defaultMixOutputName(source, mix.name) : ''
  },

  buildReason: (mixId) => {
    const q = useQuant.getState()
    if (q.lpipsInstalling) return 'lpips is being installed.'
    return mixBuildReason({
      source: get().meta?.source ?? null,
      mixSaved: get().mixes.some((m) => m.id === mixId),
      dirty: get().loadedMixId === mixId && workingDirty(get()),
      busy: q.jobs.some((j) => quantJobIsActive(j.status)) || useMeasure.getState().jobs.some((j) => measureJobIsActive(j.status)) || useVerify.getState().jobs.some((j) => verifyJobIsActive(j.status)),
      starting: get().building,
      outputName: get().outputNameFor(mixId),
      engine: engineBlockReason(q)
    })
  },

  queueReason: (mixId) =>
    mixQueueReason({
      source: get().meta?.source ?? null,
      mixSaved: get().mixes.some((m) => m.id === mixId),
      dirty: get().loadedMixId === mixId && workingDirty(get()),
      busy: false,
      starting: false,
      outputName: get().outputNameFor(mixId),
      engine: engineBlockReason(useQuant.getState())
    }),

  addToQueue: async (mixId) => {
    const reportId = get().reportId
    const reason = get().queueReason(mixId)
    if (reason || !reportId) {
      if (reason) toast.error(reason)
      return false
    }
    // The main process builds from the mixes it has stored: make sure it has the latest.
    await get().flushSave()
    if (get().saveState === 'error') {
      toast.error(`The mixes could not be saved: ${get().saveError ?? 'unknown error'}. Nothing was queued.`)
      return false
    }
    return useQueue.getState().add({ kind: 'quantMix', recipe: { reportId, mixId, outputName: get().outputNameFor(mixId).trim() } })
  },

  build: async (mixId) => {
    if (get().building) return
    const reportId = get().reportId
    const reason = get().buildReason(mixId)
    if (reason || !reportId) {
      if (reason) toast.error(reason)
      return
    }
    set({ building: true })
    try {
      // The main process builds from the mixes it has stored: make sure it has the latest.
      await get().flushSave()
      if (get().saveState === 'error') {
        toast.error(`The mixes could not be saved: ${get().saveError ?? 'unknown error'}. Nothing was built.`)
        return
      }
      const job = await invoke('quant:buildMix', { reportId, mixId, outputName: get().outputNameFor(mixId).trim() })
      useQuant.setState({ jobs: upsertQuantJob(useQuant.getState().jobs, job) })
    } catch (e) {
      toast.error(errText(e))
    } finally {
      set({ building: false })
    }
  },

  exportRecipe: async (mixId) => {
    const reportId = get().reportId
    if (!reportId) return
    await get().flushSave()
    if (get().saveState === 'error') {
      toast.error(`The mixes could not be saved: ${get().saveError ?? 'unknown error'}. Nothing was exported.`)
      return
    }
    const path = await call('quant:exportRecipe', reportId, mixId)
    if (path) toast.success(`Recipe saved to ${path}`)
  },

  openMix: async (reportId, mixId) => {
    useQuant.getState().setSection('mixes')
    useApp.getState().setPage('quantize')
    if (get().reportId !== reportId) await get().selectReport(reportId)
    if (get().mixes.some((m) => m.id === mixId)) get().loadMix(mixId)
  },

  flushSave: () => {
    window.clearTimeout(saveTimer)
    saveTimer = undefined
    // A save is out: wait for it, then send whatever was edited meanwhile.
    if (inflight) return inflight.then(() => get().flushSave())
    if (!pendingSave) return Promise.resolve()
    const run = (async () => {
      const reportId = get().reportId
      if (!reportId) {
        pendingSave = false
        return
      }
      while (pendingSave) {
        pendingSave = false
        const rev = revision
        set({ saveState: 'saving', saveError: null })
        try {
          const kept = await invoke('quant:saveMixes', reportId, get().mixes)
          if (get().reportId !== reportId) return
          // The main process may have trimmed or renamed; adopt what it kept (ids are stable), unless the user edited since.
          if (rev === revision) set({ mixes: kept, saveState: 'saved' })
        } catch (e) {
          pendingSave = true
          set({ saveState: 'error', saveError: errText(e) })
          return
        }
      }
    })()
    inflight = run.finally(() => {
      inflight = null
    })
    return inflight
  },

  init: () => {
    const off = window.rulz.on('quant:reportsChanged', () => void get().loadReports())
    // Unsaved mix edits (waiting for the save delay, a failed save, or edits made while a save is out) cannot be awaited
    // while the page unloads, and the unload is never cancelled (a reload or close must go on). They are handed to the main
    // process with a synchronous call; it answers at once and writes after any save already sent, and waits for the write
    // on quit. A save that is out with no newer edits behind it needs nothing: the main process finishes it.
    const onUnload = (): void => {
      if (!pendingSave) return
      window.clearTimeout(saveTimer)
      saveTimer = undefined
      const reportId = get().reportId
      if (!reportId) return
      pendingSave = false
      try {
        window.rulz.saveMixesOnUnload(reportId, get().mixes)
      } catch {
        // The window is going: nothing more can be done here.
      }
    }
    window.addEventListener?.('beforeunload', onUnload)
    return () => {
      off()
      window.removeEventListener?.('beforeunload', onUnload)
      window.clearTimeout(saveTimer)
    }
  }
}))

function scheduleSave(): void {
  pendingSave = true
  revision++
  useMix.setState({ saveState: 'saving', saveError: null })
  window.clearTimeout(saveTimer)
  saveTimer = window.setTimeout(() => void useMix.getState().flushSave(), SAVE_DELAY_MS)
}

function cloneSettings(s: QuantOptimizerSettings): QuantOptimizerSettings {
  return { ...s, pins: { ...s.pins } }
}

/** True when the working settings differ from the loaded mix. */
export function workingDirty(s: Pick<MixStore, 'settings' | 'mixes' | 'loadedMixId'>): boolean {
  const mix = s.mixes.find((m) => m.id === s.loadedMixId)
  return mixDirty(s.settings, mix)
}
