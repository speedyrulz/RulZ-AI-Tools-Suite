import { create } from 'zustand'
import { toast } from 'sonner'
import { DEFAULT_EXTRACT_RECIPE, type ExtractCheck, type ExtractJob, type ExtractRecipe } from '@shared/extract'
import type { MergeJob } from '@shared/merge'
import { call, errText, invoke } from '../lib/api'
import { fileSavedInModels } from '../lib/capabilities'
import { extractFromMergeState, extractKey, suggestExtractName, upsertExtractJob, validExtractRank, type MergePageMode } from '../lib/extract'
import { refreshModelLists, useApp } from './app'
import { useQueue } from './queue'
import { useLoraMerge } from './loraMerge'

interface ExtractStore {
  /** Which half of the Merge page shows. Kept for the session. */
  mode: MergePageMode
  recipe: ExtractRecipe
  /** True once the user typed an output name; until then it follows B and the rank. */
  nameTouched: boolean
  /** Model names of the chosen kind, read from disk (extract:models). */
  models: string[]
  modelsLoading: boolean
  modelsError: string | null
  check: ExtractCheck | null
  /** extractKey of the recipe the check on screen was made for. */
  checkKey: string | null
  checking: boolean
  checkError: string | null
  jobs: ExtractJob[]
  starting: boolean
  setMode: (mode: MergePageMode) => void
  /** Changes the recipe; a change to kind, A or B clears the check, and these and the rank ask again after a short pause. */
  setRecipe: (patch: Partial<ExtractRecipe>) => void
  /** Fills the form from a saved recipe (History > Reopen) and shows the Extract half; the output name is kept as saved. */
  replaceRecipe: (recipe: ExtractRecipe) => void
  /** A = the merge's model A, B = its saved file in the models folder. False when the file is not there (yet). */
  fillFromMerge: (job: MergeJob) => boolean
  loadModels: () => Promise<void>
  runCheck: () => void
  start: () => Promise<void>
  /** Puts the form's job in the queue (the same recipe the start button sends). Resolves true when it was added. */
  addToQueue: () => Promise<boolean>
  /** Resolves true when the main process answered (the job is cancelling), false when it refused. */
  cancel: (id: string) => Promise<boolean>
  init: () => () => void
}

let checkSeq = 0
let modelsSeq = 0
let checkTimer: number | undefined

export const useExtract = create<ExtractStore>((set, get) => ({
  mode: 'merge',
  recipe: { ...DEFAULT_EXTRACT_RECIPE },
  nameTouched: false,
  models: [],
  modelsLoading: false,
  modelsError: null,
  check: null,
  checkKey: null,
  checking: false,
  checkError: null,
  jobs: [],
  starting: false,

  setMode: (mode) => set({ mode }),

  setRecipe: (patch) => {
    const before = get().recipe
    let next: ExtractRecipe = { ...before, ...patch }
    const kindChanged = !!patch.kind && patch.kind !== before.kind
    // Another kind has other files.
    if (kindChanged) next = { ...next, a: '', b: '' }
    let touched = get().nameTouched
    if (patch.outputName !== undefined) touched = patch.outputName.trim() !== ''
    else if (!touched && (before.b !== next.b || before.rank !== next.rank || kindChanged)) next = { ...next, outputName: suggestExtractName(next) }
    set({ recipe: next, nameTouched: touched })
    if (kindChanged) {
      // The old list belongs to the other kind: an answer for it must not be shown.
      modelsSeq++
      set({ models: [], modelsError: null })
      void get().loadModels()
    }
    const sourcesChanged = kindChanged || before.a !== next.a || before.b !== next.b
    if (sourcesChanged) {
      // A new question makes the shown answer stale.
      set({ check: null, checkKey: null, checkError: null })
      get().runCheck()
    } else if (before.rank !== next.rank) {
      // Only the size estimate depends on the rank: the answer stays on screen until the new one comes.
      get().runCheck()
    }
  },

  replaceRecipe: (recipe) => {
    const kindChanged = recipe.kind !== get().recipe.kind
    set({ mode: 'extract', recipe: { ...recipe }, nameTouched: true, check: null, checkKey: null, checkError: null })
    if (kindChanged) {
      modelsSeq++
      set({ models: [], modelsError: null })
    }
    void get().loadModels()
    get().runCheck()
  },

  fillFromMerge: (job) => {
    const st = extractFromMergeState(job)
    if (!st.show || st.disabled || !st.recipe) return false
    const kindChanged = st.recipe.kind !== get().recipe.kind
    const recipe: ExtractRecipe = { ...get().recipe, ...st.recipe }
    set({ mode: 'extract', recipe: { ...recipe, outputName: suggestExtractName(recipe) }, nameTouched: false, check: null, checkKey: null, checkError: null })
    if (kindChanged) {
      modelsSeq++
      set({ models: [], modelsError: null })
    }
    // The saved file was only just moved into the models folder: read the list again so the page lists it.
    void get().loadModels()
    get().runCheck()
    useApp.getState().setPage('merge')
    return true
  },

  loadModels: async () => {
    const seq = ++modelsSeq
    const kind = get().recipe.kind
    set({ modelsLoading: true, modelsError: null })
    try {
      const models = await invoke('extract:models', kind)
      if (seq !== modelsSeq) return
      set({ models, modelsLoading: false })
    } catch (e) {
      if (seq !== modelsSeq) return
      set({ models: [], modelsLoading: false, modelsError: errText(e) })
    }
  },

  runCheck: () => {
    window.clearTimeout(checkTimer)
    const seq = ++checkSeq
    const r = get().recipe
    // Two different models and a valid rank make a question; the start button says what is missing otherwise.
    if (!r.a || !r.b || r.a === r.b || !validExtractRank(r.rank)) {
      set({ check: null, checkKey: null, checking: false, checkError: null })
      return
    }
    const key = extractKey(r)
    set({ checking: true, checkError: null })
    checkTimer = window.setTimeout(() => {
      void (async () => {
        try {
          const res = await invoke('extract:inspect', { kind: r.kind, a: r.a, b: r.b, rank: r.rank })
          if (seq !== checkSeq) return
          set({ check: res, checkKey: key, checking: false, checkError: null })
        } catch (e) {
          if (seq !== checkSeq) return
          set({ check: null, checkKey: null, checking: false, checkError: errText(e) })
        }
      })()
    }, 400)
  },

  start: async () => {
    if (get().starting) return
    set({ starting: true })
    try {
      const r = get().recipe
      const job = await invoke('extract:start', { ...r, outputName: r.outputName.trim() })
      set({ jobs: upsertExtractJob(get().jobs, job) })
    } catch (e) {
      toast.error(errText(e))
    } finally {
      set({ starting: false })
    }
  },

  addToQueue: () => {
    const r = get().recipe
    return useQueue.getState().add({ kind: 'extract', recipe: { ...r, outputName: r.outputName.trim() } })
  },

  cancel: async (id) => {
    const job = await call('extract:cancel', id)
    if (job) set({ jobs: upsertExtractJob(get().jobs, job) })
    return !!job
  },

  init: () => {
    const off = window.rulz.on('extract:job', (job) => {
      const prev = get().jobs.find((j) => j.id === job.id)
      set({ jobs: upsertExtractJob(get().jobs, job) })
      // The LoRA is in models/loras now: the Merge page's LoRA pickers and the LoRA merge page's list should show it.
      if (fileSavedInModels(prev, job)) {
        refreshModelLists()
        void useLoraMerge.getState().loadList()
      }
    })
    void (async () => {
      const jobs = await call('extract:jobs')
      if (!jobs) return
      let next = get().jobs
      for (const j of jobs) next = upsertExtractJob(next, j)
      set({ jobs: next })
    })()
    return off
  }
}))
