import { create } from 'zustand'
import { toast } from 'sonner'
import type { AllModelLabels, ModelLabel } from '@shared/modelLabels'
import type { AllModeDefaults, AppMode, ModelModeDefaults } from '@shared/modes'
import type { AdapterEntry, HardwareSnapshot, LoadConfig, LoadedInstance, LoadNeedsUnload, LoadUnloadChoice, ModelEntry } from '@shared/types'
import { errorMessage, invoke, on } from '../lib/api'
import { moeCacheToast } from '../lib/engineOptions'
import { saveLastModelId } from '../lib/lastModel'
import { pickActive } from '../lib/activeModel'
import { modesFor } from '../lib/modes'
import { once } from '../lib/once'
import { WBENCH_BUSY, wbenchRunning } from '../lib/wbenchFlag'

interface ModelsState {
  models: ModelEntry[]
  scanned: boolean
  /** LoRA adapter files in the models folder. */
  adapters: AdapterEntry[]
  instances: LoadedInstance[]
  /** Every model's settings per mode. */
  modeDefaults: AllModeDefaults
  /** Names, tags and colours the user gave models. */
  labels: AllModelLabels
  hardware: HardwareSnapshot | null
  /** Model that new chat messages go to. */
  activeModelId: string | null
  init: () => Promise<void>
  rescan: () => Promise<void>
  /**
   * `gateToken`: a job holding the model gate loads its own model (lib/modelLock.ts); without it, refused while the gate is
   * held. `askToUnload`: when the model would only fit in GPU memory after unloading idle models, ask first (the Load and
   * Reload buttons); without it the load goes as it always did. Null after Cancel.
   */
  load: (modelId: string, config: LoadConfig | null, gateToken?: string, askToUnload?: boolean, opts?: LoadCallOptions) => Promise<LoadedInstance | null>
  /** The "Unload X and Y to load Z?" question that is open, if any (UnloadToLoadDialog shows it). */
  unloadPrompt: LoadNeedsUnload | null
  /** Answers the open question. */
  answerUnloadPrompt: (answer: UnloadAnswer) => void
  /** The model's loaded or loading instance whatever its settings, or a new one with its defaults. */
  ensure: (modelId: string, mode?: AppMode, gateToken?: string, opts?: LoadCallOptions) => Promise<LoadedInstance | null>
  /** Reads the mode settings again (after a save); an event that arrives meanwhile is newer and wins. */
  refreshModeDefaults: () => Promise<void>
  /** Saves one model's label; null forgets it. False (after a toast) when it could not be saved. */
  setLabel: (modelId: string, label: ModelLabel | null) => Promise<boolean>
  unload: (instanceId: string) => Promise<void>
  unloadAll: () => Promise<void>
  /** Instances whose GPU cache is being given back or taken again (Free VRAM, Take VRAM back). */
  moeBusy: string[]
  /** Gives the GPU cache of a loaded model back, or takes it again; says in a toast how it went. */
  setMoeCache: (instanceId: string, action: 'release' | 'restore') => Promise<void>
  setActive: (modelId: string) => void
}

/** What a caller can add to a load. */
export interface LoadCallOptions {
  /** A failure is not toasted (the caller shows it; a failure text names the model). */
  quiet?: boolean
  /** Main refuses the load while it would replace an instance something is using (LoadGuard.refuseReloadInUse). */
  refuseReloadInUse?: boolean
  /** `ensure` asks before it unloads idle models to make room, like the Load button. */
  askToUnload?: boolean
  /** Aborting it while the unload question is open (or before) closes the question and does not load. */
  signal?: AbortSignal
}

/** The answer to "Unload X and Y to load Z?". */
export type UnloadAnswer = 'unload' | 'anyway' | 'cancel'

const isNeedsUnload = (r: LoadedInstance | LoadNeedsUnload): r is LoadNeedsUnload => (r as LoadNeedsUnload).needsUnload === true

/** Resolves the open unload question (one at a time: a newer one cancels it). */
let unloadAnswer: ((a: UnloadAnswer) => void) | null = null

/** Counts mode-settings events, so an older answer never replaces a newer event. */
let modeSeq = 0
/** The same for label events. */
let labelSeq = 0

/** The model the newest load from this window is starting (see pickActive). */
let loadingModelId: string | null = null
/** That load's token: an older load of the same model ending (say, cancelled by it) leaves it alone. */
let loadingToken: object | null = null

export const useModels = create<ModelsState>((set, get) => {
  /** Shows the unload question and waits for the answer. */
  const ask = (plan: LoadNeedsUnload, signal?: AbortSignal): Promise<UnloadAnswer> =>
    new Promise((resolve) => {
      unloadAnswer?.('cancel')
      const done = (a: UnloadAnswer): void => {
        signal?.removeEventListener('abort', onAbort)
        resolve(a)
      }
      // An abort closes this question (if it is still the open one) and declines it.
      const onAbort = (): void => {
        if (unloadAnswer === done) {
          unloadAnswer = null
          set({ unloadPrompt: null })
        }
        done('cancel')
      }
      unloadAnswer = done
      set({ unloadPrompt: plan })
      if (signal?.aborted) onAbort()
      else signal?.addEventListener('abort', onAbort, { once: true })
    })

  /**
   * Runs a load of `modelId` and makes it the active model; null (after a toast) if it failed, or after Cancel. With
   * `askFirst` a load that would only fit after unloading idle models asks, then loads again with the answer (asking
   * again when the models changed meanwhile).
   */
  const loadWith = async (
    modelId: string,
    run: (choice?: LoadUnloadChoice) => Promise<LoadedInstance | LoadNeedsUnload>,
    askFirst = false,
    { quiet = false, signal }: LoadCallOptions = {},
    // A job holding the gate loads its own models; those never count as the model the user used last.
    remember = true
  ): Promise<LoadedInstance | null> => {
    set({ activeModelId: modelId })
    const token = {}
    loadingModelId = modelId
    loadingToken = token
    try {
      let choice: LoadUnloadChoice | undefined = askFirst ? { mode: 'ask' } : undefined
      for (;;) {
        if (signal?.aborted) return null
        const r = await run(choice)
        if (!isNeedsUnload(r)) {
          if (remember) saveLastModelId(modelId)
          return r
        }
        if (signal?.aborted) return null
        const answer = await ask(r, signal)
        if (answer === 'cancel') return null
        choice = answer === 'anyway' ? { mode: 'anyway' } : { mode: 'unload', instanceIds: r.unload.map((u) => u.instanceId) }
      }
    } catch (e) {
      const msg = errorMessage(e)
      if (msg !== 'Load cancelled' && !quiet) {
        const [first, ...rest] = msg.split('\n')
        toast.error(first, { description: rest.join('\n') || undefined, duration: 20000 })
      }
      return null
    } finally {
      if (loadingToken === token) {
        loadingModelId = null
        loadingToken = null
        // A failed load leaves no instance; pick the active model again from what is loaded.
        set((s) => ({ activeModelId: pickActive(s.instances, s.activeModelId, loadingModelId) }))
      }
    }
  }

  return {
    models: [],
    scanned: false,
    adapters: [],
    instances: [],
    modeDefaults: {},
    labels: {},
    hardware: null,
    activeModelId: null,

    init: once(async () => {
      on('models:changed', (models) => set({ models, scanned: true }))
      on('adapters:changed', (adapters) => set({ adapters }))
      on('models:modeDefaults', (modeDefaults) => {
        modeSeq++
        set({ modeDefaults })
      })
      on('models:labels', (labels) => {
        labelSeq++
        set({ labels })
      })
      on('instances:changed', (instances) => set({ instances, activeModelId: pickActive(instances, get().activeModelId, loadingModelId) }))
      on('instances:error', (e) => {
        toast.error(`${e.modelName}: ${e.error}`, { description: e.logTail.slice(-4).join('\n'), duration: 15000 })
      })
      on('hardware:update', (hardware) => set({ hardware }))
      // Not awaited: it runs nvidia-smi, which can take seconds, and only the meters and GPU names use it. A hardware:update
      // event that arrived first is as new or newer.
      void invoke('hardware:snapshot').then(
        (hardware) => set((s) => (s.hardware && s.hardware.at >= hardware.at ? s : { hardware })),
        () => undefined
      )
      const [models, instances] = await Promise.all([invoke('models:list'), invoke('instances:list')])
      set((s) => ({ models: s.models.length ? s.models : models, scanned: s.scanned || models.length > 0, instances }))
      // An adapters:changed event that arrived first is newer than this list.
      void invoke('adapters:list').then(
        (adapters) => set((s) => (s.adapters.length ? s : { adapters })),
        () => undefined
      )
      // A models:modeDefaults event that arrived first is newer than this answer; a failure leaves every mode on its fallback.
      void get().refreshModeDefaults()
      // Labels only change how models are shown: without them every model shows its own name.
      const seq = labelSeq
      void invoke('models:labels').then(
        (labels) => seq === labelSeq && set({ labels }),
        () => undefined
      )
      // An empty (or missing) folder scans so fast that its result can arrive before the listener
      // above, leaving "Scanning models…" up for good. Ask for the scan's result directly.
      if (!get().scanned) void get().rescan()
    }),

    rescan: async () => {
      try {
        set({ models: await invoke('models:rescan') })
      } catch (e) {
        toast.error(errorMessage(e))
      } finally {
        set({ scanned: true })
      }
    },

    load: (modelId, config, gateToken, askToUnload, opts) => {
      const guard = opts?.refuseReloadInUse ? { refuseReloadInUse: true } : undefined
      return loadWith(
        modelId,
        (choice) => (guard ? invoke('instances:load', modelId, config, gateToken, choice, guard) : choice ? invoke('instances:load', modelId, config, gateToken, choice) : invoke('instances:load', modelId, config, gateToken)),
        askToUnload,
        opts,
        !gateToken
      )
    },

    // Asks to unload only for a caller that says so: a chat's or a job's own load goes as it always did, with no choice passed.
    ensure: (modelId, mode, gateToken, opts) =>
      loadWith(
        modelId,
        (choice) =>
          opts?.refuseReloadInUse
            ? invoke('instances:ensure', modelId, mode, gateToken, choice, { refuseReloadInUse: true })
            : choice
              ? invoke('instances:ensure', modelId, mode, gateToken, choice)
              : invoke('instances:ensure', modelId, mode, gateToken),
        opts?.askToUnload,
        opts,
        !gateToken
      ),

    unloadPrompt: null,

    answerUnloadPrompt: (answer) => {
      const resolve = unloadAnswer
      unloadAnswer = null
      set({ unloadPrompt: null })
      resolve?.(answer)
    },

    refreshModeDefaults: async () => {
      const seq = modeSeq
      try {
        const all = await invoke('models:modeDefaults')
        if (seq === modeSeq) set({ modeDefaults: all })
      } catch {
        // The settings stay as they were.
      }
    },

    setLabel: async (modelId, label) => {
      try {
        await invoke('models:setLabel', modelId, label)
        return true
      } catch (e) {
        toast.error(`Could not save the label: ${errorMessage(e)}`)
        return false
      }
    },

    unload: async (instanceId) => {
      if (wbenchRunning()) return void toast(WBENCH_BUSY)
      await invoke('instances:unload', instanceId).catch((e) => toast.error(errorMessage(e)))
    },

    unloadAll: async () => {
      if (wbenchRunning()) return void toast(WBENCH_BUSY)
      await invoke('instances:unloadAll').catch((e) => toast.error(errorMessage(e)))
    },

    moeBusy: [],
    setMoeCache: async (instanceId, action) => {
      if (wbenchRunning()) return void toast(WBENCH_BUSY)
      if (get().moeBusy.includes(instanceId)) return
      set({ moeBusy: [...get().moeBusy, instanceId] })
      const name = get().instances.find((i) => i.instanceId === instanceId)?.modelName ?? 'The model'
      try {
        const r = await invoke('instances:moeCache', instanceId, action)
        const t = moeCacheToast(action, name, r)
        if (t.ok) toast.success(t.text)
        else toast.error(t.text)
      } catch (e) {
        toast.error(errorMessage(e))
      } finally {
        set({ moeBusy: get().moeBusy.filter((id) => id !== instanceId) })
      }
    },

    setActive: (activeModelId) => {
      set({ activeModelId })
      saveLastModelId(activeModelId)
    }
  }
})

export function readyInstance(modelId: string | null): LoadedInstance | undefined {
  if (!modelId) return undefined
  return useModels.getState().instances.find((i) => i.modelId === modelId && i.status === 'ready')
}

export function modelById(id: string | null | undefined): ModelEntry | undefined {
  return id ? useModels.getState().models.find((m) => m.id === id) : undefined
}

/** A model's settings in each mode (own-property lookup); for code outside React. */
export function modeDefaultsOf(modelId: string | null | undefined): ModelModeDefaults | undefined {
  return modesFor(useModels.getState().modeDefaults, modelId)
}
