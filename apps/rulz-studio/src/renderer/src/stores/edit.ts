import type { GpuChoice, InputInfo, LibraryItem, LoraInfo, LoraPick, ParamKey, RecipeCheck, RecipeSummary, SeedMode } from '@shared/types'
import { create } from 'zustand'
import { MaskBuffer } from '../components/edit/maskBuffer'
import { maskToPng } from '../components/edit/maskExport'
import { api } from '../lib/api'
import {
  canGenerate,
  clampCount,
  clampStrength,
  defaultValues,
  entryFromPick,
  findVariant,
  newLoraEntry,
  randomSeed,
  replaceTriggers,
  seedAfterBatch,
  seedForBatch,
  toLoraPicks,
  toggleTrigger,
  visibleParams,
  type LoraEntry
} from '../lib/create'
import {
  DEFAULT_UPSCALE_DENOISE,
  DEFAULT_UPSCALE_FACTOR,
  EMPTY_MASK_MESSAGE,
  MASK_BLEND,
  MASK_GROW,
  NO_SOURCE_MESSAGE,
  SOURCE_GONE_MESSAGE,
  buildEditRequest,
  effectiveSecondPass,
  factorFromSizes,
  isEditTab,
  pickRecipe,
  recipeStem,
  recipesForTab,
  visibleTabs,
  type EditSource,
  type EditTab
} from '../lib/edit'
import { guard, notifyError } from '../lib/notify'
import { useApp } from './app'
import { useCatalog } from './catalog'
import { currentCardView, fallbackCard, lostRental, rentalLost } from './cards'
import { selectOnlineIds, useServers } from './servers'
import { useWorkflows } from './workflows'

type Values = Partial<Record<ParamKey, string | number>>

/** Start found the picture or mask changed while it checked or uploaded: nothing was queued. */
export const CHANGED_WHILE_SENDING_MESSAGE = 'The picture or mask changed while it was being sent. Press Start again.'

/** Values the Edit page sets itself (from the source picture and the mask), never carried over from a recipe or item. */
const MANAGED: ParamKey[] = ['image', 'mask', 'width', 'height', 'seed']

type PromptKind = 'scene' | 'instruction'
const kindOf = (tab: EditTab): PromptKind => (tab === 'edit' ? 'instruction' : 'scene')

interface EditState {
  tab: EditTab
  recipeId: string
  variantId: string
  models: Record<string, string>
  values: Values
  seed: number
  seedMode: SeedMode
  count: number
  gpu: GpuChoice
  loras: LoraEntry[]
  upscaleFactor: number
  secondPass: boolean

  source: (EditSource & { itemId: string | null }) | null
  /** The recipe of the gallery picture the source came from: the Edit page starts on the same model flavour. */
  fromRecipeId: string | null
  /** Plain-words problem with the source, shown on the page. */
  sourceNote: string | null
  mask: MaskBuffer | null
  maskPainted: boolean
  /** A stored mask the painter loads when it shows the source (reopening an inpaint). */
  pendingMask: string | null

  checks: RecipeCheck[] | null
  submitting: boolean
  batchId: string | null
  promptMemory: Partial<Record<PromptKind, { prompt?: string | number; negative?: string | number }>>

  /** Picks the recipe of the current tab when none is chosen yet (and after the catalog loads). */
  ensureRecipe: () => void
  setTab: (tab: EditTab) => void
  selectRecipe: (id: string) => void
  selectVariant: (id: string) => void
  setModel: (slot: string, file: string) => void
  setValue: (key: ParamKey, value: string | number) => void
  setSeed: (seed: number) => void
  rollSeed: () => void
  setSeedMode: (mode: SeedMode) => void
  setCount: (n: number) => void
  setGpu: (gpu: GpuChoice) => void
  setUpscaleFactor: (factor: number) => void
  setSecondPass: (on: boolean) => void
  addLora: (info: LoraInfo) => void
  removeLora: (file: string) => void
  setStrength: (file: string, strength: number) => void
  toggleTrigger: (file: string, word: string) => void
  setLoraTriggers: (file: string, words: string[]) => Promise<void>

  setSource: (info: InputInfo, opts?: { itemId?: string | null; fromRecipeId?: string | null }) => void
  clearSource: (note?: string | null) => void
  /** Opens a gallery picture as the source of a tab. */
  openWithItem: (item: LibraryItem, tab: EditTab) => Promise<boolean>
  /** Opens a file dialog for the source. */
  openFile: () => Promise<boolean>
  /** Reopens an edit from the gallery: its recipe, settings and stored input pictures. */
  openEditItem: (item: LibraryItem) => Promise<boolean>
  markMask: () => void

  runCheck: () => Promise<RecipeCheck[] | null>
  scheduleCheck: () => void
  start: () => Promise<boolean>
}

let checkTimer: ReturnType<typeof setTimeout> | undefined
/** Only the newest check may set `checks`: an older one (another model file) can answer last. */
let checkTicket = 0
/** What a check is about: recipe, variant and model files. A check answer is good while this is unchanged. */
const choiceKey = (s: { recipeId: string; variantId: string; models: Record<string, string> }): string =>
  JSON.stringify([s.recipeId, s.variantId, Object.entries(s.models).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))])
let exportMask: (mask: MaskBuffer) => Promise<Uint8Array> = maskToPng

/** For tests: the PNG of a mask is made with a canvas, which the test runner does not have. */
export function setMaskExporter(fn: ((mask: MaskBuffer) => Promise<Uint8Array>) | null): void {
  exportMask = fn ?? maskToPng
}

/** For tests: forget the module's timers. */
export function resetEditModule(): void {
  clearTimeout(checkTimer)
}

export function editRecipe(recipeId: string): RecipeSummary | undefined {
  return useCatalog.getState().recipes.find((r) => r.id === recipeId)
}

/** What a recipe's values start as on this page: its defaults without the keys the page fills itself. */
function startValues(recipe: RecipeSummary, variantId: string, tab: EditTab): Values {
  const variant = findVariant(recipe, variantId)
  const out = defaultValues(recipe, variant)
  for (const k of MANAGED) delete out[k]
  if (recipe.params.some((p) => p.key === 'denoise')) {
    const d = out.denoise
    if (tab === 'upscale' && (d === undefined || d === '')) out.denoise = DEFAULT_UPSCALE_DENOISE
  }
  if (tab === 'inpaint') {
    if (out.maskGrow === undefined || out.maskGrow === '') out.maskGrow = MASK_GROW.default
    if (out.maskBlend === undefined || out.maskBlend === '') out.maskBlend = MASK_BLEND.default
  }
  return out
}

export const useEdit = create<EditState>()((set, get) => {
  const loadFolders = (recipe: RecipeSummary): void => {
    for (const slot of recipe.modelSlots) void useCatalog.getState().ensureFolder(slot.folder)
  }

  /** Puts a recipe in place: its variant (the same variant id when the old recipe was of this family), models and values. */
  const place = (recipe: RecipeSummary, tab: EditTab, keep?: { variantId?: string; models?: Record<string, string>; values?: Values }): Partial<EditState> => {
    const variantId = findVariant(recipe, keep?.variantId ?? '').id
    const variant = findVariant(recipe, variantId)
    const values: Values = { ...startValues(recipe, variantId, tab), ...keep?.values }
    const shown = new Set(visibleParams(recipe, variant).map((p) => p.key))
    for (const k of Object.keys(values) as ParamKey[]) if (!shown.has(k)) delete values[k]
    const slots = new Set(recipe.modelSlots.map((s) => s.slot))
    const kept: Record<string, string> = {}
    for (const [slot, file] of Object.entries(keep?.models ?? {})) if (slots.has(slot)) kept[slot] = file
    loadFolders(recipe)
    return { recipeId: recipe.id, variantId, models: { ...variant.models, ...kept }, values, checks: null }
  }

  /** The recipe a tab should be on, from what is known about the source picture and the current recipe. */
  const chooseRecipe = (tab: EditTab, secondPass: boolean): RecipeSummary | undefined => {
    const recipes = useCatalog.getState().recipes
    const s = get()
    const hintId = s.fromRecipeId ?? (s.recipeId || null)
    const hint = hintId ? { recipeId: hintId, family: recipes.find((r) => r.id === hintId)?.family } : undefined
    return pickRecipe(recipesForTab(recipes, tab, secondPass), hint)
  }

  /** Keeps variant and model choices when the new recipe is of the same family as the one left. */
  const carryChoice = (recipe: RecipeSummary): { variantId?: string; models?: Record<string, string> } => {
    const s = get()
    const old = editRecipe(s.recipeId)
    if (!old || old.family !== recipe.family || !recipe.variants.some((v) => v.id === s.variantId)) return {}
    return { variantId: s.variantId, models: s.models }
  }

  const promptCarry = (): Values => {
    const v = get().values
    const out: Values = {}
    if (v.prompt !== undefined) out.prompt = v.prompt
    if (v.negative !== undefined) out.negative = v.negative
    return out
  }

  const mask = (info: { width: number; height: number }): MaskBuffer => new MaskBuffer(info.width, info.height)

  return {
    tab: 'image-to-image',
    recipeId: '',
    variantId: '',
    models: {},
    values: {},
    seed: randomSeed(),
    seedMode: 'random',
    count: 1,
    gpu: 'both',
    loras: [],
    upscaleFactor: DEFAULT_UPSCALE_FACTOR,
    secondPass: true,
    source: null,
    fromRecipeId: null,
    sourceNote: null,
    mask: null,
    maskPainted: false,
    pendingMask: null,
    checks: null,
    submitting: false,
    batchId: null,
    promptMemory: {},

    ensureRecipe: () => {
      const s = get()
      const recipes = useCatalog.getState().recipes
      if (recipes.length === 0) return
      const current = editRecipe(s.recipeId)
      if (current && current.task === s.tab) return
      const tabs = visibleTabs(recipes)
      const tab = tabs.includes(s.tab) ? s.tab : tabs[0]
      const secondPass = effectiveSecondPass(recipes, s.secondPass)
      const recipe = chooseRecipe(tab, secondPass)
      const gpu = useApp.getState().settings?.defaultGpu
      set({ tab, secondPass, ...(recipe ? place(recipe, tab, { values: promptCarry() }) : { recipeId: '', checks: null }), ...(gpu && s.gpu === 'both' ? { gpu } : {}) })
      if (recipe) get().scheduleCheck()
    },

    setTab: (tab) => {
      const s = get()
      if (tab === s.tab) return
      const recipes = useCatalog.getState().recipes
      const secondPass = effectiveSecondPass(recipes, s.secondPass)
      const memory = { ...s.promptMemory }
      // The prompt of a picture and the prompt of an instruction ("make the shirt blue") are different texts.
      let carry: Values = promptCarry()
      if (kindOf(tab) !== kindOf(s.tab)) {
        memory[kindOf(s.tab)] = { prompt: carry.prompt, negative: carry.negative }
        const saved = memory[kindOf(tab)]
        carry = saved ? { ...(saved.prompt !== undefined ? { prompt: saved.prompt } : {}), ...(saved.negative !== undefined ? { negative: saved.negative } : {}) } : { prompt: '' }
      }
      const recipe = chooseRecipe(tab, secondPass)
      set({
        tab,
        secondPass,
        promptMemory: memory,
        ...(recipe ? place(recipe, tab, { ...carryChoice(recipe), values: carry }) : { recipeId: '', checks: null })
      })
      if (recipe) get().scheduleCheck()
    },

    selectRecipe: (id) => {
      const s = get()
      const recipe = editRecipe(id)
      if (!recipe || id === s.recipeId) return
      set(place(recipe, s.tab, { ...carryChoice(recipe), values: promptCarry() }))
      get().scheduleCheck()
    },

    selectVariant: (id) => {
      const s = get()
      const recipe = editRecipe(s.recipeId)
      if (!recipe || id === s.variantId) return
      set(place(recipe, s.tab, { variantId: id, values: s.values }))
      get().scheduleCheck()
    },

    setModel: (slot, file) => {
      set({ models: { ...get().models, [slot]: file }, checks: null })
      get().scheduleCheck()
    },
    setValue: (key, value) => set({ values: { ...get().values, [key]: value } }),
    setSeed: (seed) => set({ seed }),
    rollSeed: () => set({ seed: randomSeed() }),
    setSeedMode: (seedMode) => set({ seedMode }),
    setCount: (n) => set({ count: clampCount(n) }),
    setGpu: (gpu) => set({ gpu }),
    setUpscaleFactor: (upscaleFactor) => set({ upscaleFactor }),
    setSecondPass: (on) => {
      const s = get()
      const recipes = useCatalog.getState().recipes
      const secondPass = effectiveSecondPass(recipes, on)
      if (secondPass === s.secondPass) return
      set({ secondPass })
      if (s.tab !== 'upscale') return
      const recipe = chooseRecipe('upscale', secondPass)
      if (recipe) {
        set(place(recipe, 'upscale', { ...carryChoice(recipe), values: { ...promptCarry(), ...(s.values.denoise !== undefined ? { denoise: s.values.denoise } : {}) } }))
        get().scheduleCheck()
      }
    },

    addLora: (info) => {
      if (get().loras.some((l) => l.file === info.file)) return
      set({ loras: [...get().loras, newLoraEntry(info)] })
    },
    removeLora: (file) => set({ loras: get().loras.filter((l) => l.file !== file) }),
    setStrength: (file, strength) =>
      set({ loras: get().loras.map((l) => (l.file === file ? { ...l, strength: clampStrength(strength) } : l)) }),
    toggleTrigger: (file, word) => set({ loras: get().loras.map((l) => (l.file === file ? toggleTrigger(l, word) : l)) }),
    setLoraTriggers: async (file, words) => {
      const info = await useCatalog.getState().setTriggers(file, words)
      if (!info) return
      set({ loras: get().loras.map((l) => (l.file === file ? replaceTriggers(l, info.triggers) : l)) })
    },

    setSource: (info, opts = {}) => {
      const same = get().source?.ref === info.ref && get().source?.itemId === (opts.itemId ?? null)
      set({
        source: { ref: info.ref, width: info.width, height: info.height, itemId: opts.itemId ?? null },
        fromRecipeId: opts.fromRecipeId ?? null,
        sourceNote: null,
        pendingMask: null,
        // A new source clears the mask.
        ...(same ? {} : { mask: mask(info), maskPainted: false })
      })
    },

    clearSource: (note = null) => set({ source: null, mask: null, maskPainted: false, pendingMask: null, fromRecipeId: null, sourceNote: note }),

    openWithItem: async (item, tab) => {
      const info = await guard(() => api().inputs.fromItem(item.id))
      if (!info) return false
      const recipes = useCatalog.getState().recipes
      const itemRecipe = recipes.find((r) => r.id === item.settings.recipeId)
      get().setSource(info, { itemId: item.id, fromRecipeId: item.settings.recipeId })
      const secondPass = effectiveSecondPass(recipes, get().secondPass)
      const recipe = pickRecipe(recipesForTab(recipes, tab, secondPass), { recipeId: item.settings.recipeId, family: itemRecipe?.family })
      // The card that made the picture, if it is an own one that answers. A rental is never picked here: it costs money.
      const gpu = selectOnlineIds(useServers.getState()).includes(item.server.id) ? item.server.id : fallbackCard()
      set({ tab, secondPass, gpu, upscaleFactor: DEFAULT_UPSCALE_FACTOR, seed: randomSeed(), seedMode: 'random', count: 1, batchId: null })
      if (recipe) {
        const carry = carryFromItem(recipe, item, itemRecipe, tab)
        const infoByFile = new Map(useCatalog.getState().loras.map((l) => [l.file, l]))
        set({
          ...place(recipe, tab, { variantId: carry.variantId, models: carry.models, values: carry.values }),
          loras: carry.loras.map((p) => entryFromPick(p, infoByFile.get(p.file)))
        })
        get().scheduleCheck()
      } else {
        set({ recipeId: '', checks: null })
      }
      useApp.getState().setPage('edit')
      return true
    },

    openFile: async () => {
      const info = await guard(() => api().inputs.pickFile())
      if (!info) return false
      get().setSource(info)
      get().ensureRecipe()
      return true
    },

    openEditItem: async (item) => {
      if (item.settings.workflow) {
        void useWorkflows.getState().openFromItem(item)
        return false
      }
      const recipes = useCatalog.getState().recipes
      const recipe = recipes.find((r) => r.id === item.settings.recipeId)
      if (!recipe || !isEditTab(recipe.task)) {
        notifyError(new Error(`The recipe ${item.settings.recipeId} is not installed any more`))
        return false
      }
      const tab = recipe.task
      const v = item.settings.values
      const imageRef = typeof v.image === 'string' ? v.image : ''
      const maskRef = typeof v.mask === 'string' ? v.mask : ''
      const [info, maskInfo] = await Promise.all([
        imageRef ? guard(() => api().inputs.info(imageRef)) : Promise.resolve(null),
        maskRef ? guard(() => api().inputs.info(maskRef)) : Promise.resolve(null)
      ])
      const carry = carryFromItem(recipe, item, recipe, tab, true)
      const infoByFile = new Map(useCatalog.getState().loras.map((l) => [l.file, l]))
      const online = selectOnlineIds(useServers.getState())
      const secondPass = effectiveSecondPass(recipes, recipe.family !== 'upscale-model')
      const patch: Partial<EditState> = {
        tab,
        secondPass,
        ...place(recipe, tab, { variantId: carry.variantId, models: carry.models, values: carry.values }),
        loras: carry.loras.map((p) => entryFromPick(p, infoByFile.get(p.file))),
        seed: typeof v.seed === 'number' ? v.seed : randomSeed(),
        seedMode: 'fixed',
        count: 1,
        gpu: online.includes(item.server.id) ? item.server.id : 'both',
        batchId: null,
        fromRecipeId: recipe.id
      }
      set(patch)
      if (info) {
        get().setSource(info, { itemId: item.sourceItemId ?? null, fromRecipeId: recipe.id })
        if (tab === 'upscale') set({ upscaleFactor: factorFromSizes(info.width, Number(v.width ?? 0)) })
        if (tab === 'inpaint' && maskInfo && maskInfo.width === info.width && maskInfo.height === info.height) set({ pendingMask: maskInfo.ref })
      } else {
        get().clearSource(SOURCE_GONE_MESSAGE)
      }
      get().scheduleCheck()
      useApp.getState().setPage('edit')
      return true
    },

    markMask: () => {
      const m = get().mask
      set({ maskPainted: m ? !m.isEmpty() : false })
    },

    runCheck: async () => {
      const s = get()
      const recipe = editRecipe(s.recipeId)
      if (!recipe) return null
      const ticket = ++checkTicket
      const checks = await guard(() => api().recipes.check(recipe.id, s.variantId, s.models))
      if (!checks || choiceKey(get()) !== choiceKey(s)) return null
      if (ticket === checkTicket) set({ checks })
      return checks
    },
    scheduleCheck: () => {
      clearTimeout(checkTimer)
      checkTimer = setTimeout(() => void get().runCheck(), 300)
    },

    start: async () => {
      const s = get()
      if (s.submitting) return false
      const recipe = editRecipe(s.recipeId)
      if (!recipe) return false
      if (!s.source) {
        notifyError(new Error(NO_SOURCE_MESSAGE))
        return false
      }
      if (s.tab === 'inpaint' && (!s.mask || s.mask.isEmpty())) {
        notifyError(new Error(EMPTY_MASK_MESSAGE))
        return false
      }
      // Everything the job is made of is taken now; what changes while we wait must not leak into it.
      const snap = {
        source: s.source,
        mask: s.mask,
        maskVersion: s.mask?.version ?? 0,
        tab: s.tab,
        recipeId: s.recipeId,
        variantId: s.variantId,
        values: { ...s.values },
        models: { ...s.models },
        loras: toLoraPicks(s.loras),
        seed: s.seed,
        seedMode: s.seedMode,
        count: s.count,
        gpu: s.gpu,
        upscaleFactor: s.upscaleFactor,
        secondPass: s.secondPass
      }
      const unchanged = (): boolean => {
        const c = get()
        return c.source?.ref === snap.source.ref && c.source === snap.source && c.tab === snap.tab && c.recipeId === snap.recipeId && c.variantId === snap.variantId && c.mask === snap.mask && (c.mask?.version ?? 0) === snap.maskVersion
      }
      const changedWhileSending = (): false => {
        notifyError(new Error(CHANGED_WHILE_SENDING_MESSAGE))
        return false
      }
      // Fails early (before any upload) when the size cannot be made.
      const early = buildEditRequest({ ...snap, recipe, maskRef: snap.tab === 'inpaint' ? 'input:' + '0'.repeat(64) : null, sourceItemId: snap.source.itemId ?? undefined })
      if (!early.ok) {
        notifyError(new Error(early.message))
        return false
      }
      set({ submitting: true })
      try {
        const key = choiceKey(get())
        const result = await get().runCheck()
        // null with a changed choice: the check was about something else. Say so instead of doing nothing.
        if (!result && choiceKey(get()) !== key) {
          notifyError(new Error('The model choice changed while it was being checked. Press Start again.'))
          return false
        }
        const checks = result ?? get().checks
        if (!unchanged()) return changedWhileSending()
        const view = currentCardView(snap.gpu)
        if (lostRental(snap.gpu, view)) return rentalLost(get().setGpu)
        const gpu = view.effective
        if (!canGenerate(checks, gpu)) {
          notifyError(new Error('No server can run this model right now. See the list under the button.'))
          return false
        }
        let maskRef: string | null = null
        if (snap.tab === 'inpaint' && snap.mask) {
          const info = await api().inputs.add(await exportMask(snap.mask), 'mask')
          maskRef = info.ref
          if (!unchanged()) return changedWhileSending()
        }
        const seed = seedForBatch(snap.seedMode, snap.seed)
        const built = buildEditRequest({ ...snap, recipe, maskRef, seed, gpu, sourceItemId: snap.source.itemId ?? undefined })
        if (!built.ok) {
          notifyError(new Error(built.message))
          return false
        }
        const res = await api().queue.submit(built.request)
        set({ batchId: res.batchId, seed: seedAfterBatch(built.request.seedMode, seed, built.request.count) })
        return true
      } catch (e) {
        notifyError(e)
        return false
      } finally {
        set({ submitting: false })
      }
    }
  }
})

interface Carry {
  variantId?: string
  models: Record<string, string>
  values: Values
  loras: LoraPick[]
}

/**
 * What a gallery picture hands to an edit recipe. Same family: prompt, negative prompt and LoRAs. Same model flavour as
 * well (turbo stays turbo): variant, model files and the other settings. `exact` (reopening an edit) takes everything
 * but the picture, the mask and the size. A prompt that describes a picture is not an instruction, so the Edit with a
 * prompt tab starts empty unless the picture was itself such an edit.
 */
export function carryFromItem(recipe: RecipeSummary, item: LibraryItem, itemRecipe: RecipeSummary | undefined, tab: EditTab, exact = false): Carry {
  const s = item.settings
  const sameFamily = !!itemRecipe && itemRecipe.family === recipe.family
  const sameFlavour = sameFamily && recipeStem(itemRecipe.id) === recipeStem(recipe.id)
  const out: Carry = { models: {}, values: {}, loras: [] }
  if (!sameFamily && !exact) return out
  const shown = new Set(visibleParams(recipe, findVariant(recipe, s.variantId)).map((p) => p.key))
  const textOk = exact || tab !== 'edit'
  if (textOk) {
    if (typeof s.values.prompt === 'string') out.values.prompt = s.values.prompt
    if (typeof s.values.negative === 'string') out.values.negative = s.values.negative
  }
  out.loras = s.loras.map((l) => ({ ...l, triggers: [...l.triggers] }))
  if (exact || sameFlavour) {
    if (recipe.variants.some((v) => v.id === s.variantId)) out.variantId = s.variantId
    const slots = new Set(recipe.modelSlots.map((m) => m.slot))
    for (const [slot, file] of Object.entries(s.models)) if (slots.has(slot)) out.models[slot] = file
    for (const [k, v] of Object.entries(s.values) as [ParamKey, string | number][]) {
      if (MANAGED.includes(k) || k === 'prompt' || k === 'negative') continue
      if (!exact && (k === 'denoise' || k === 'maskGrow' || k === 'maskBlend')) continue
      if (shown.has(k)) out.values[k] = v
    }
  }
  return out
}
