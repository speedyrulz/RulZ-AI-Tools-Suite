import {
  MAX_SEED,
  type BatchRequest,
  type GpuChoice,
  type JobSettings,
  LibraryItem,
  LoraInfo,
  ParamKey,
  RecipeCheck,
  RecipeSummary,
  SeedMode
} from '@shared/types'
import { create } from 'zustand'
import { api } from '../lib/api'
import {
  OFFLINE_NOTE,
  canGenerate,
  clampCount,
  clampStrength,
  defaultValues,
  effectiveGpu,
  entryFromPick,
  findVariant,
  newLoraEntry,
  newSeedRequest,
  planFromItem,
  randomSeed,
  replaceTriggers,
  seedAfterBatch,
  seedForBatch,
  toLoraPicks,
  toggleTrigger,
  variationsRequest,
  visibleParams,
  type LoraEntry
} from '../lib/create'
import { guard, notifyError, notifyInfo } from '../lib/notify'
import { variationSeeds } from '../lib/promptHelper'
import { useApp } from './app'
import { useCatalog } from './catalog'
import { isVideoTask } from '@shared/video'
import { useEdit } from './edit'
import { useVideo } from './video'
import { selectOnlineIds, useServers } from './servers'

type Values = Partial<Record<ParamKey, string | number>>

interface Snapshot {
  variantId: string
  models: Record<string, string>
  values: Values
}

interface CreateState {
  ready: boolean
  recipeId: string
  variantId: string
  models: Record<string, string>
  values: Values
  seed: number
  seedMode: SeedMode
  count: number
  gpu: GpuChoice
  loras: LoraEntry[]
  checks: RecipeCheck[] | null
  submitting: boolean
  /** The batch whose pictures the Create page shows. */
  batchId: string | null
  /** Pictures added lately (any batch); the page filters by batchId. */
  recent: LibraryItem[]
  /** Shown after Use these settings when the card that made the picture is offline. */
  note: string | null
  /** Per recipe, for this session: what was chosen last. */
  memory: Record<string, Snapshot>

  init: () => Promise<void>
  selectRecipe: (id: string) => void
  selectVariant: (id: string) => void
  setModel: (slot: string, file: string) => void
  setValue: (key: ParamKey, value: string | number) => void
  setSize: (width: number, height: number) => void
  setSeed: (seed: number) => void
  rollSeed: () => void
  setSeedMode: (mode: SeedMode) => void
  setCount: (n: number) => void
  setGpu: (gpu: GpuChoice) => void
  addLora: (info: LoraInfo) => void
  removeLora: (file: string) => void
  setStrength: (file: string, strength: number) => void
  toggleTrigger: (file: string, word: string) => void
  setLoraTriggers: (file: string, words: string[]) => Promise<void>
  runCheck: () => Promise<RecipeCheck[] | null>
  scheduleCheck: () => void
  generate: () => Promise<boolean>
  /** M5: one picture per prompt (the prompt helper's variations), as one batch; the other settings stay. */
  generateVariations: (prompts: string[]) => Promise<boolean>
  applyItem: (item: LibraryItem) => void
  sameWithNewSeed: (item: LibraryItem) => Promise<boolean>
  variations: (item: LibraryItem) => Promise<boolean>
  onLibraryAdded: (items: LibraryItem[]) => void
  buildSettings: (seed?: number) => JobSettings | null
  flushSave: () => Promise<void>
}

export function currentRecipe(recipeId: string): RecipeSummary | undefined {
  return useCatalog.getState().recipes.find((r) => r.id === recipeId)
}

let saveTimer: ReturnType<typeof setTimeout> | undefined
let checkTimer: ReturnType<typeof setTimeout> | undefined
/** Only the newest check may set `checks`: an older one (another model file) can answer last. */
let checkTicket = 0
/** What a check is about: recipe, variant and model files. A check answer is good while this is unchanged. */
const choiceKey = (s: { recipeId: string; variantId: string; models: Record<string, string> }): string =>
  JSON.stringify([s.recipeId, s.variantId, Object.entries(s.models).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))])
let hydrated = false
/** A last-settings save is waiting on its 800 ms timer. */
let savePending = false

/** Saves a waiting last-settings change now (window closing). Best effort: the page may go before the answer. */
export function flushPendingSave(): void {
  if (savePending) void useCreate.getState().flushSave()
}

export const useCreate = create<CreateState>()((set, get) => {
  /** Applies a change, then saves it as the last settings and re-checks the servers when asked. */
  const update = (patch: Partial<CreateState>, opts: { check?: boolean } = {}): void => {
    set(patch)
    if (!hydrated) return
    clearTimeout(saveTimer)
    savePending = true
    saveTimer = setTimeout(() => void get().flushSave(), 800)
    if (opts.check) get().scheduleCheck()
  }

  const loadFolders = (recipe: RecipeSummary): void => {
    for (const slot of recipe.modelSlots) void useCatalog.getState().ensureFolder(slot.folder)
  }

  /** Puts a recipe, one of its variants and values in place. */
  const place = (recipe: RecipeSummary, variantId: string, keep?: Partial<Snapshot>): Partial<CreateState> => {
    const variant = findVariant(recipe, variantId)
    const values = { ...defaultValues(recipe, variant), ...keep?.values }
    // Only parameters this variant shows.
    const shown = new Set(visibleParams(recipe, variant).map((p) => p.key))
    for (const k of Object.keys(values) as ParamKey[]) if (!shown.has(k)) delete values[k]
    return {
      recipeId: recipe.id,
      variantId: variant.id,
      models: { ...variant.models, ...keep?.models },
      values,
      checks: null
    }
  }

  return {
    ready: false,
    recipeId: '',
    variantId: '',
    models: {},
    values: {},
    seed: 0,
    seedMode: 'random',
    count: 1,
    gpu: 'both',
    loras: [],
    checks: null,
    submitting: false,
    batchId: null,
    recent: [],
    note: null,
    memory: {},

    init: async () => {
      // The Create page lists only text-to-image recipes; edits belong to the Edit page.
      const recipes = useCatalog.getState().recipes.filter((r) => r.task === 'text-to-image')
      if (recipes.length === 0) {
        set({ ready: true })
        hydrated = true
        return
      }
      const settings = useApp.getState().settings
      const last = settings?.last
      const lastRecipe = last ? recipes.find((r) => r.id === last.recipeId) : undefined
      const recipe = lastRecipe ?? recipes[0]
      const patch: Partial<CreateState> = { seed: randomSeed(), gpu: settings?.defaultGpu ?? 'both' }
      if (last && lastRecipe) {
        const s = last.settings
        const infoByFile = new Map(useCatalog.getState().loras.map((l) => [l.file, l]))
        const { seed, ...rest } = s.values
        Object.assign(
          patch,
          place(recipe, s.variantId, { models: s.models, values: rest }),
          {
            seed: typeof seed === 'number' ? seed : patch.seed,
            seedMode: last.seedMode,
            count: clampCount(last.count),
            gpu: last.gpu,
            loras: s.loras.map((p) => entryFromPick(p, infoByFile.get(p.file)))
          }
        )
      } else {
        Object.assign(patch, place(recipe, recipe.variants[0].id))
      }
      set({ ...patch, ready: true })
      loadFolders(recipe)
      void useCatalog.getState().ensureFolder('loras')
      hydrated = true
      await get().runCheck()
    },

    selectRecipe: (id) => {
      const s = get()
      const recipe = currentRecipe(id)
      if (!recipe || id === s.recipeId) return
      const memory = { ...s.memory, [s.recipeId]: { variantId: s.variantId, models: s.models, values: s.values } }
      const saved = memory[id]
      // The prompt stays when switching; everything else comes from the recipe or what was chosen there before.
      const carry: Values = {}
      if (s.values.prompt !== undefined) carry.prompt = s.values.prompt
      if (s.values.negative !== undefined) carry.negative = s.values.negative
      const patch = saved
        ? place(recipe, saved.variantId, { models: saved.models, values: { ...saved.values, ...carry } })
        : place(recipe, recipe.variants[0].id, { values: carry })
      loadFolders(recipe)
      update({ ...patch, memory }, { check: true })
    },

    selectVariant: (id) => {
      const s = get()
      const recipe = currentRecipe(s.recipeId)
      if (!recipe || id === s.variantId) return
      const carry: Values = {}
      if (s.values.prompt !== undefined) carry.prompt = s.values.prompt
      if (s.values.negative !== undefined) carry.negative = s.values.negative
      if (s.values.width !== undefined) carry.width = s.values.width
      if (s.values.height !== undefined) carry.height = s.values.height
      update(place(recipe, id, { values: carry }), { check: true })
    },

    setModel: (slot, file) => update({ models: { ...get().models, [slot]: file }, checks: null }, { check: true }),
    setValue: (key, value) => update({ values: { ...get().values, [key]: value } }),
    setSize: (width, height) => update({ values: { ...get().values, width, height } }),
    setSeed: (seed) => update({ seed }),
    rollSeed: () => update({ seed: randomSeed() }),
    setSeedMode: (seedMode) => update({ seedMode }),
    setCount: (n) => update({ count: clampCount(n) }),
    setGpu: (gpu) => update({ gpu }),

    addLora: (info) => {
      if (get().loras.some((l) => l.file === info.file)) return
      update({ loras: [...get().loras, newLoraEntry(info)] })
    },
    removeLora: (file) => update({ loras: get().loras.filter((l) => l.file !== file) }),
    setStrength: (file, strength) =>
      update({ loras: get().loras.map((l) => (l.file === file ? { ...l, strength: clampStrength(strength) } : l)) }),
    toggleTrigger: (file, word) =>
      update({ loras: get().loras.map((l) => (l.file === file ? toggleTrigger(l, word) : l)) }),
    setLoraTriggers: async (file, words) => {
      const info = await useCatalog.getState().setTriggers(file, words)
      if (!info) return
      update({ loras: get().loras.map((l) => (l.file === file ? replaceTriggers(l, info.triggers) : l)) })
    },

    runCheck: async () => {
      const s = get()
      const recipe = currentRecipe(s.recipeId)
      if (!recipe) return null
      const ticket = ++checkTicket
      const checks = await guard(() => api().recipes.check(recipe.id, s.variantId, s.models))
      // The choice (recipe, variant or model files) may have changed while the check ran.
      if (!checks || choiceKey(get()) !== choiceKey(s)) return null
      // A newer check (same choice) may be running: only the newest sets `checks`, this answer is still right.
      if (ticket === checkTicket) set({ checks })
      return checks
    },
    scheduleCheck: () => {
      clearTimeout(checkTimer)
      checkTimer = setTimeout(() => void get().runCheck(), 300)
    },

    buildSettings: (seedOverride) => {
      const s = get()
      const recipe = currentRecipe(s.recipeId)
      if (!recipe) return null
      const variant = findVariant(recipe, s.variantId)
      const shown = new Set(visibleParams(recipe, variant).map((p) => p.key))
      const values: Values = {}
      for (const [k, v] of Object.entries(s.values) as [ParamKey, string | number][]) if (shown.has(k)) values[k] = v
      values.seed = seedOverride ?? s.seed
      return {
        recipeId: recipe.id,
        recipeVersion: recipe.version,
        variantId: variant.id,
        values,
        models: { ...s.models },
        loras: toLoraPicks(s.loras)
      }
    },

    generate: async () => {
      const s = get()
      if (s.submitting) return false
      const recipe = currentRecipe(s.recipeId)
      if (!recipe) return false
      set({ submitting: true })
      try {
        const key = choiceKey(get())
        const result = await get().runCheck()
        // null with a changed choice: the check was about something else. Say so instead of doing nothing.
        if (!result && choiceKey(get()) !== key) {
          notifyError(new Error('The model choice changed while it was being checked. Press Generate again.'))
          return false
        }
        const checks = result ?? get().checks
        const online = selectOnlineIds(useServers.getState())
        const gpu = effectiveGpu(get().gpu, online)
        if (!canGenerate(checks, gpu)) {
          notifyError(new Error('No server can run this model right now. See the list under the button.'))
          return false
        }
        const seed = seedForBatch(get().seedMode, get().seed)
        const settings = get().buildSettings(seed)
        if (!settings) return false
        const req: BatchRequest = { settings, count: get().count, seedMode: get().seedMode, gpu }
        const res = await api().queue.submit(req)
        update({ batchId: res.batchId, seed: seedAfterBatch(req.seedMode, seed, req.count), note: null })
        await get().flushSave()
        return true
      } catch (e) {
        notifyError(e)
        return false
      } finally {
        set({ submitting: false })
      }
    },

    generateVariations: async (prompts) => {
      const s = get()
      if (s.submitting || prompts.length === 0) return false
      const recipe = currentRecipe(s.recipeId)
      if (!recipe) return false
      set({ submitting: true })
      try {
        const key = choiceKey(get())
        const result = await get().runCheck()
        // null with a changed choice: the check was about something else. Say so instead of doing nothing.
        if (!result && choiceKey(get()) !== key) {
          notifyError(new Error('The model choice changed while it was being checked. Press Generate again.'))
          return false
        }
        const checks = result ?? get().checks
        const online = selectOnlineIds(useServers.getState())
        const gpu = effectiveGpu(get().gpu, online)
        if (!canGenerate(checks, gpu)) {
          notifyError(new Error('No server can run this model right now. See the list under the button.'))
          return false
        }
        const first = seedForBatch(get().seedMode, get().seed)
        const seeds = variationSeeds(get().seedMode, first, prompts.length, MAX_SEED)
        const jobs: { settings: JobSettings }[] = []
        for (let i = 0; i < prompts.length; i++) {
          const settings = get().buildSettings(seeds[i])
          if (!settings) return false
          settings.values.prompt = prompts[i]
          jobs.push({ settings })
        }
        const res = await api().queue.submitList({ jobs, gpu })
        update({ batchId: res.batchId, seed: seedAfterBatch(get().seedMode, first, prompts.length), note: null })
        await get().flushSave()
        notifyInfo(`Queued ${prompts.length} ${prompts.length === 1 ? 'picture' : 'pictures'}, one for each prompt. They are in the Queue.`)
        return true
      } catch (e) {
        notifyError(e)
        return false
      } finally {
        set({ submitting: false })
      }
    },

    applyItem: (item) => {
      const recipe = currentRecipe(item.settings.recipeId)
      // A video goes back to the Video page.
      if (recipe && isVideoTask(recipe.task)) {
        void useVideo.getState().applyItem(item)
        return
      }
      // An edit (image to image, inpaint, upscale, edit with a prompt) is opened on the Edit page.
      if (recipe && recipe.task !== 'text-to-image') {
        void useEdit.getState().openEditItem(item)
        return
      }
      if (!recipe) {
        notifyError(new Error(`The recipe ${item.settings.recipeId} is not installed any more`))
        return
      }
      const plan = planFromItem(item, selectOnlineIds(useServers.getState()))
      const infoByFile = new Map(useCatalog.getState().loras.map((l) => [l.file, l]))
      const { seed, ...rest } = plan.settings.values
      loadFolders(recipe)
      update(
        {
          ...place(recipe, plan.settings.variantId, { models: plan.settings.models, values: rest }),
          seed: typeof seed === 'number' ? seed : get().seed,
          seedMode: 'fixed',
          count: 1,
          gpu: plan.gpu,
          loras: plan.settings.loras.map((p) => entryFromPick(p, infoByFile.get(p.file))),
          note: plan.serverOffline ? OFFLINE_NOTE : null
        },
        { check: true }
      )
      useApp.getState().setPage('create')
    },

    sameWithNewSeed: async (item) =>
      isVideoTask(currentRecipe(item.settings.recipeId)?.task)
        ? useVideo.getState().sameWithNewSeed(item)
        : submitRequest(newSeedRequest(item, selectOnlineIds(useServers.getState())), 'Queued one picture'),
    variations: async (item) =>
      submitRequest(variationsRequest(item, selectOnlineIds(useServers.getState())), 'Queued 4 variations'),

    onLibraryAdded: (items) => set((s) => ({ recent: [...items, ...s.recent].slice(0, 400) })),

    flushSave: async () => {
      clearTimeout(saveTimer)
      savePending = false
      const s = get()
      const settings = s.buildSettings()
      if (!settings || !hydrated) return
      await useApp.getState().patchSettings({
        last: { recipeId: s.recipeId, settings, count: s.count, seedMode: s.seedMode, gpu: s.gpu }
      })
    }
  }

  async function submitRequest(req: BatchRequest, message: string): Promise<boolean> {
    try {
      const res = await api().queue.submit(req)
      set({ batchId: res.batchId })
      notifyInfo(`${message}. It is in the Queue.`)
      return true
    } catch (e) {
      notifyError(e)
      return false
    }
  }
})

/** Pictures of the batch the Create page is following. */
export function batchResults(recent: LibraryItem[], batchId: string | null): LibraryItem[] {
  if (!batchId) return []
  return recent.filter((i) => i.batchId === batchId).sort((a, b) => a.createdAt - b.createdAt)
}

/** For tests: forget the module's timers and the hydrated flag. */
export function resetCreateModule(): void {
  clearTimeout(saveTimer)
  clearTimeout(checkTimer)
  savePending = false
  hydrated = false
}
