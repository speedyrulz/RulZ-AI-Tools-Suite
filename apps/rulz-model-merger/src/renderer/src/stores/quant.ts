import { create } from 'zustand'
import { toast } from 'sonner'
import type { QuantJob, QuantLpipsStatus, QuantProbe, QuantSourceInfo, QuickQuantFormat, QuickQuantRecipe } from '@shared/quant'
import { call, errText, invoke } from '../lib/api'
import { fileSavedInModels } from '../lib/capabilities'
import { appendLog, buildQuantRecipe, defaultOutputName, mergeSnapshot, upsertQuantJob, type QuantBlockState } from '../lib/quant'
import { refreshModelLists, useApp } from './app'
import { useQueue } from './queue'

/** The four parts of the Quantize page. */
export type QuantSection = 'quick' | 'measure' | 'mixes' | 'verify'

/** Job id of the lpips install on quant:log. */
export const LPIPS_LOG_ID = 'lpips-install'
let lpipsSeq = 0

interface QuantStore {
  section: QuantSection
  setSection: (s: QuantSection) => void
  probe: QuantProbe | null
  probing: boolean
  probeError: string | null
  /** Whether lpips is in the ComfyUI Python (null = not read yet or unknown). */
  lpips: QuantLpipsStatus | null
  lpipsInstalling: boolean
  lpipsError: string | null
  models: string[]
  modelsLoading: boolean
  modelsError: string | null
  /** Name relative to diffusion_models, or null. */
  source: string | null
  info: QuantSourceInfo | null
  inspecting: boolean
  inspectError: string | null
  format: QuickQuantFormat
  outputName: string
  /** True once the user typed an output name; until then it follows source and format. */
  nameTouched: boolean
  jobs: QuantJob[]
  starting: boolean
  /** Log text per job id. */
  logs: Record<string, string>
  /** `fresh` (the Check button): the engine's Python is asked now, its last answer is not used. */
  runProbe: (fresh?: boolean) => Promise<void>
  /** The check of a page that opens: a check of the same ComfyUI that still runs is not started again. */
  probeOnOpen: () => Promise<void>
  loadLpips: () => Promise<void>
  /** Runs pip install lpips (the user confirmed it); the pip lines arrive on logs['lpips-install']. */
  installLpips: () => Promise<void>
  loadModels: () => Promise<void>
  setSource: (name: string | null) => void
  inspect: () => Promise<void>
  setFormat: (f: QuickQuantFormat) => void
  setOutputName: (name: string) => void
  /** Another page asks to quantize this file: picks it, opens the Quantize page and reads the file. */
  openWithSource: (name: string) => void
  /** Fills the form from a saved recipe (History > Reopen); the output name is kept as saved. */
  replaceRecipe: (recipe: QuickQuantRecipe) => void
  /** Resolves when the engine check and the source check are not running (starting them when they never ran). */
  ensureReady: () => Promise<void>
  start: () => Promise<void>
  /** Puts the form's job in the queue (the same recipe the start button sends). Resolves true when it was added. */
  addToQueue: () => Promise<boolean>
  /** Resolves true when the main process answered (the job is cancelling), false when it refused. */
  cancel: (id: string) => Promise<boolean>
  init: () => () => void
}

let probeSeq = 0
/** The ComfyUI the newest engine check was started for. */
let probedComfy = ''

/** The settings the engine check depends on. */
function comfyKey(): string {
  const own = useApp.getState().settings?.ownServer
  return JSON.stringify([own?.comfyDir, own?.python, own?.modelsDir])
}
let listSeq = 0
let inspectSeq = 0

/** Resolves when `done()` is true after a store change, or after `ms`. */
function waitUntil(done: () => boolean, ms = 120000): Promise<void> {
  if (done()) return Promise.resolve()
  return new Promise((resolve) => {
    const finish = (): void => {
      window.clearTimeout(timer)
      off()
      resolve()
    }
    const off = useQuant.subscribe(() => {
      if (done()) finish()
    })
    const timer = window.setTimeout(finish, ms)
  })
}

export const blockState = (s: QuantStore): QuantBlockState => ({
  probe: s.probe,
  probing: s.probing,
  probeError: s.probeError,
  source: s.source,
  info: s.info,
  inspecting: s.inspecting,
  inspectError: s.inspectError,
  outputName: s.outputName,
  jobs: s.jobs,
  starting: s.starting
})

export const useQuant = create<QuantStore>((set, get) => ({
  section: 'quick',
  probe: null,
  probing: false,
  probeError: null,
  lpips: null,
  lpipsInstalling: false,
  lpipsError: null,
  models: [],
  modelsLoading: false,
  modelsError: null,
  source: null,
  info: null,
  inspecting: false,
  inspectError: null,
  format: 'int8_convrot',
  outputName: '',
  nameTouched: false,
  jobs: [],
  starting: false,
  logs: {},

  setSection: (section) => set({ section }),

  runProbe: async (fresh = false) => {
    const seq = ++probeSeq
    probedComfy = comfyKey()
    set({ probing: true, probeError: null })
    try {
      const probe = await invoke('quant:probe', fresh)
      if (seq !== probeSeq) return
      set({ probe, probing: false })
      if (probe.ok) void get().loadLpips()
    } catch (e) {
      if (seq !== probeSeq) return
      set({ probe: null, probing: false, probeError: errText(e) })
    }
  },

  probeOnOpen: async () => {
    if (!get().probing || probedComfy !== comfyKey()) await get().runProbe()
  },

  loadLpips: async () => {
    const seq = ++lpipsSeq
    try {
      const status = await invoke('quant:lpipsStatus')
      // The install that is running reports its own new status.
      if (status && seq === lpipsSeq && !get().lpipsInstalling) set({ lpips: status })
    } catch {
      // Not known: the Engine card shows no install button.
    }
  },

  installLpips: async () => {
    if (get().lpipsInstalling) return
    set({ lpipsInstalling: true, lpipsError: null, logs: { ...get().logs, [LPIPS_LOG_ID]: '' } })
    try {
      const status = await invoke('quant:installLpips')
      lpipsSeq++
      set({ lpips: status, lpipsInstalling: false })
      if (status?.installed) {
        toast.success('lpips installed')
        void get().runProbe(true)
      }
    } catch (e) {
      lpipsSeq++
      set({ lpipsInstalling: false, lpipsError: errText(e) })
    }
  },

  loadModels: async () => {
    const seq = ++listSeq
    set({ modelsLoading: true, modelsError: null })
    try {
      const models = await invoke('quant:listModels')
      if (seq !== listSeq) return
      set({ models, modelsLoading: false })
    } catch (e) {
      if (seq !== listSeq) return
      set({ models: [], modelsLoading: false, modelsError: errText(e) })
    }
  },

  setSource: (name) => {
    const { format, nameTouched } = get()
    set({
      source: name,
      info: null,
      inspectError: null,
      outputName: !nameTouched && name ? defaultOutputName(name, format) : get().outputName
    })
    if (name) void get().inspect()
    else {
      inspectSeq++
      set({ inspecting: false })
    }
  },

  inspect: async () => {
    const name = get().source
    const seq = ++inspectSeq
    if (!name) {
      set({ info: null, inspecting: false, inspectError: null })
      return
    }
    set({ inspecting: true, inspectError: null, info: null })
    try {
      const info = await invoke('quant:inspect', name)
      if (seq !== inspectSeq) return
      set({ info, inspecting: false })
    } catch (e) {
      if (seq !== inspectSeq) return
      set({ info: null, inspecting: false, inspectError: errText(e) })
    }
  },

  setFormat: (format) => {
    const { source, nameTouched } = get()
    set({ format, outputName: !nameTouched && source ? defaultOutputName(source, format) : get().outputName })
  },

  setOutputName: (outputName) => {
    set({ outputName, nameTouched: outputName.trim() !== '' })
  },

  openWithSource: (name) => {
    set({ nameTouched: false })
    get().setSource(name)
    useApp.getState().setPage('quantize')
  },

  replaceRecipe: (recipe) => {
    // A mix build has no quick format: the form keeps its own.
    set({ format: recipe.format === 'mix' ? get().format : recipe.format, outputName: recipe.outputName, nameTouched: true, source: recipe.source, info: null, inspectError: null })
    void get().inspect()
  },

  ensureReady: async () => {
    if (!get().probe && !get().probing) void get().runProbe()
    await waitUntil(() => !get().probing && !get().inspecting)
  },

  start: async () => {
    if (get().starting) return
    set({ starting: true })
    try {
      const { source, format, outputName } = get()
      if (!source) return
      const job = await invoke('quant:start', buildQuantRecipe(source, format, outputName))
      set({ jobs: upsertQuantJob(get().jobs, job) })
    } catch (e) {
      toast.error(errText(e))
    } finally {
      set({ starting: false })
    }
  },

  addToQueue: async () => {
    const { source, format, outputName } = get()
    if (!source) return false
    return useQueue.getState().add({ kind: 'quantize', recipe: buildQuantRecipe(source, format, outputName) })
  },

  cancel: async (id) => {
    const job = await call('quant:cancel', id)
    if (job) set({ jobs: upsertQuantJob(get().jobs, job) })
    return !!job
  },

  init: () => {
    // Events that arrive while a log snapshot is fetched, per job (they may already be inside the snapshot).
    const fetching = new Map<string, string>()
    const offJob = window.rulz.on('quant:job', (job) => {
      const prev = get().jobs.find((j) => j.id === job.id)
      set({ jobs: upsertQuantJob(get().jobs, job) })
      // The quantized file is in the models folder: the pickers list it.
      if (fileSavedInModels(prev, job)) refreshModelLists()
    })
    const offLog = window.rulz.on('quant:log', (e) => {
      const live = fetching.get(e.jobId)
      if (live !== undefined) fetching.set(e.jobId, live + e.text)
      const logs = get().logs
      set({ logs: { ...logs, [e.jobId]: appendLog(logs[e.jobId] ?? '', e.text) } })
    })
    void (async () => {
      const jobs = await call('quant:jobs')
      if (!jobs) return
      let next = get().jobs
      for (const j of jobs) next = upsertQuantJob(next, j)
      set({ jobs: next })
      // A page opened after a run started: fill in what was logged before (measurements log here too).
      const measures = (await call('quant:measureJobs')) ?? []
      for (const j of [...jobs, ...measures]) {
        fetching.set(j.id, '')
        const snapshot = await call('quant:log', j.id)
        const live = fetching.get(j.id) ?? ''
        fetching.delete(j.id)
        if (snapshot === undefined) continue
        set({ logs: { ...get().logs, [j.id]: mergeSnapshot(snapshot, live) } })
      }
    })()
    return () => {
      offJob()
      offLog()
    }
  }
}))
