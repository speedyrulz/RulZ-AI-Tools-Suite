import { create } from 'zustand'
import { toast } from 'sonner'
import { DEFAULT_COMBINE_RECIPE, type CombineCheck, type CombineInspectRequest, type CombineJob, type CombineRecipe, type CombineTune } from '@shared/combine'
import { call, errText, invoke } from '../lib/api'
import { fileSavedInModels } from '../lib/capabilities'
import { combineCanCheck, combineKey, combineSourcesKey, normalizeCombineRecipe, suggestCombineName, upsertCombineJob } from '../lib/combine'
import { carryRowKeys } from '../lib/rowKeys'
import { refreshModelLists } from './app'
import { useExtract } from './extract'
import { useQueue } from './queue'

interface CombineStore {
  recipe: CombineRecipe
  /** True once the user typed an output name; until then it follows the base model and the method. */
  nameTouched: boolean
  /** Model names of the chosen kind, read from disk (extract:models). */
  models: string[]
  modelsLoading: boolean
  modelsError: string | null
  check: CombineCheck | null
  /** combineKey of the recipe the check on screen was made for. */
  checkKey: string | null
  checking: boolean
  checkError: string | null
  jobs: CombineJob[]
  starting: boolean
  /** Changes the recipe; a change to the files clears the check, any change the check depends on asks again after a short pause. */
  setRecipe: (patch: Partial<CombineRecipe>) => void
  /** Changes the list of fine-tunes (add, remove, choose a file, set a weight). */
  patchTunes: (fn: (tunes: CombineTune[]) => CombineTune[]) => void
  /** Fills the form from a saved recipe (History > Reopen) and shows the Combine half; the output name is kept as saved. */
  replaceRecipe: (recipe: CombineRecipe) => void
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

/** What start and the queue send: the form's recipe with the name trimmed. */
function sendable(r: CombineRecipe): CombineRecipe {
  return { ...r, tunes: r.tunes.map((t) => ({ ...t })), outputName: r.outputName.trim() }
}

/** After the recipe changed: new files make a new question; other changes keep the answer on screen until the new one comes. */
function afterRecipeChange(before: CombineRecipe, next: CombineRecipe): void {
  const { runCheck } = useCombine.getState()
  if (combineSourcesKey(before) !== combineSourcesKey(next)) {
    // A new question makes the shown answer stale.
    useCombine.setState({ check: null, checkKey: null, checkError: null })
    runCheck()
  } else if (combineKey(before) !== combineKey(next)) {
    runCheck()
  }
}

export const useCombine = create<CombineStore>((set, get) => ({
  recipe: { ...DEFAULT_COMBINE_RECIPE, tunes: DEFAULT_COMBINE_RECIPE.tunes.map((t) => ({ ...t })) },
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

  setRecipe: (patch) => {
    const before = get().recipe
    let next: CombineRecipe = { ...before, ...patch }
    const kindChanged = !!patch.kind && patch.kind !== before.kind
    // Another kind has other files.
    if (kindChanged) next = { ...next, a: '', tunes: next.tunes.map((t) => ({ ...t, name: '' })) }
    let touched = get().nameTouched
    if (patch.outputName !== undefined) touched = patch.outputName.trim() !== ''
    else if (!touched && (before.a !== next.a || before.method !== next.method || kindChanged)) next = { ...next, outputName: suggestCombineName(next) }
    set({ recipe: next, nameTouched: touched })
    if (kindChanged) {
      // The old list belongs to the other kind: an answer for it must not be shown.
      modelsSeq++
      set({ models: [], modelsError: null })
      void get().loadModels()
    }
    afterRecipeChange(before, next)
  },

  patchTunes: (fn) => {
    const before = get().recipe
    const tunes = fn(before.tunes)
    if (tunes === before.tunes) return
    carryRowKeys(before.tunes, tunes)
    const next = { ...before, tunes }
    set({ recipe: next })
    afterRecipeChange(before, next)
  },

  replaceRecipe: (recipe) => {
    const next = normalizeCombineRecipe(recipe)
    const kindChanged = next.kind !== get().recipe.kind
    set({ recipe: next, nameTouched: true, check: null, checkKey: null, checkError: null })
    useExtract.getState().setMode('combine')
    if (kindChanged) {
      modelsSeq++
      set({ models: [], modelsError: null })
    }
    void get().loadModels()
    get().runCheck()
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
    // A question needs the base model, a fine-tune, no file twice and numbers inside their limits; the start button says what is
    // missing otherwise.
    if (!combineCanCheck(r)) {
      set({ check: null, checkKey: null, checking: false, checkError: null })
      return
    }
    const key = combineKey(r)
    set({ checking: true, checkError: null })
    checkTimer = window.setTimeout(() => {
      void (async () => {
        try {
          const request: CombineInspectRequest = {
            kind: r.kind,
            a: r.a,
            tunes: r.tunes.map((t) => ({ ...t })),
            method: r.method,
            keep: r.keep,
            drop: r.drop,
            seed: r.seed,
            textEncoder: r.textEncoder
          }
          const res = await invoke('combine:inspect', request)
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
      const job = await invoke('combine:start', sendable(get().recipe))
      set({ jobs: upsertCombineJob(get().jobs, job) })
    } catch (e) {
      toast.error(errText(e))
    } finally {
      set({ starting: false })
    }
  },

  addToQueue: () => useQueue.getState().add({ kind: 'combine', recipe: sendable(get().recipe) }),

  cancel: async (id) => {
    const job = await call('combine:cancel', id)
    if (job) set({ jobs: upsertCombineJob(get().jobs, job) })
    return !!job
  },

  init: () => {
    const off = window.rulz.on('combine:job', (job) => {
      const prev = get().jobs.find((j) => j.id === job.id)
      set({ jobs: upsertCombineJob(get().jobs, job) })
      // The model is in models/<diffusion_models|checkpoints>/merged now: the pickers of the Merge page and of this form should list it.
      if (fileSavedInModels(prev, job)) {
        refreshModelLists()
        void get().loadModels()
      }
    })
    void (async () => {
      const jobs = await call('combine:jobs')
      if (!jobs) return
      let next = get().jobs
      for (const j of jobs) next = upsertCombineJob(next, j)
      set({ jobs: next })
    })()
    return off
  }
}))
