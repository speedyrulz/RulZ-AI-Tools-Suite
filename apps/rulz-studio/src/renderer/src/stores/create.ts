import { LOOK_TEXT_MAX, joinPrompt, type Look } from '@shared/looks'
import type { WindowItem } from '@shared/ipc'
import {
  MAX_SEED,
  type BatchRequest,
  type GpuChoice,
  type JobSettings,
  LoraInfo,
  ParamKey,
  PickMode,
  PromptPattern,
  RecipeCheck,
  RecipeSummary,
  SeedMode
} from '@shared/types'
import { expandOne, expandRandom, groupCount, parsePattern } from '@shared/wildcards'
import { create } from 'zustand'
import { api } from '../lib/api'
import {
  OFFLINE_NOTE,
  canGenerate,
  clampCount,
  clampStrength,
  entryFromPick,
  findVariant,
  newLoraEntry,
  newSeedRequest,
  placeSetup,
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
import { lookNotes, lookSettings, setupKey } from '../lib/looks'
import { guard, notifyError, notifyInfo } from '../lib/notify'
import { variationSeeds } from '../lib/promptHelper'
import { planBatch } from '../lib/wildcards'
import { useApp } from './app'
import { useCatalog } from './catalog'
import { isVideoTask } from '@shared/video'
import { useEdit } from './edit'
import { usePresets } from './presets'
import { useVideo } from './video'
import { currentCardView, lostRental, rentalLost } from './cards'
import { selectOnlineIds, useServers } from './servers'
import { useWorkflows } from './workflows'

type Values = Partial<Record<ParamKey, string | number>>

interface Snapshot {
  variantId: string
  models: Record<string, string>
  values: Values
}

/** What the page held before a look was applied (the prompt is left out: Undo keeps the one that is there then). */
interface LookUndo {
  /** The page's setup key right after the look was applied: Undo is offered only while the page still has it. */
  key: string
  recipeId: string
  variantId: string
  models: Record<string, string>
  values: Values
  loras: LoraEntry[]
  before: string
  after: string
  lookId: string
}

/** What is remembered over restarts besides the last settings. */
interface Extras {
  wildcards: boolean
  pickMode: PickMode
  before: string
  after: string
  lookId: string
}

const EXTRAS_KEY = 'rulz-studio.create-extras'
const EXTRAS_KEYS: (keyof Extras)[] = ['wildcards', 'pickMode', 'before', 'after', 'lookId']

function readExtras(): Extras {
  const none: Extras = { wildcards: false, pickMode: 'random', before: '', after: '', lookId: '' }
  try {
    const raw = typeof localStorage === 'undefined' ? null : localStorage.getItem(EXTRAS_KEY)
    if (!raw) return none
    const v = JSON.parse(raw) as Record<string, unknown>
    if (!v || typeof v !== 'object') return none
    const text = (x: unknown): string => (typeof x === 'string' && x.length <= LOOK_TEXT_MAX ? x : '')
    return {
      wildcards: v.wildcards === true,
      pickMode: v.pickMode === 'every' ? 'every' : 'random',
      before: text(v.before),
      after: text(v.after),
      lookId: typeof v.lookId === 'string' && v.lookId.length <= 120 ? v.lookId : ''
    }
  } catch {
    return none
  }
}

function writeExtras(s: Extras): void {
  try {
    if (typeof localStorage === 'undefined') return
    const out: Extras = { wildcards: s.wildcards, pickMode: s.pickMode, before: s.before, after: s.after, lookId: s.lookId }
    localStorage.setItem(EXTRAS_KEY, JSON.stringify(out))
  } catch {
    // only remembered for this window
  }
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
  recent: WindowItem[]
  /** Shown after Use these settings when the card that made the picture is offline. */
  note: string | null
  /** Per recipe, for this session: what was chosen last. */
  memory: Record<string, Snapshot>
  /** Wildcards: {a|b} and __list__ in the prompt are picked per picture (off: the prompt is sent as it is). */
  wildcards: boolean
  pickMode: PickMode
  /** Text put before and after the prompt (a look's); '' = none. */
  before: string
  after: string
  /** The look the page was last set to; ignored when that look no longer exists. */
  lookId: string
  /** Set by Apply look, for Undo; null when there is nothing to undo. */
  lookUndo: LookUndo | null
  /** What applying the look could not do (besides missing model files, which the lines above Generate name). */
  lookNotes: string[]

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
  applyItem: (item: WindowItem) => void
  /** Use the pattern: like applyItem, then the pattern text, wildcards on and the pick mode, count and seed of the batch. */
  applyPattern: (item: WindowItem) => void
  setWildcards: (on: boolean) => void
  setPickMode: (mode: PickMode) => void
  setBefore: (text: string) => void
  setAfter: (text: string) => void
  /** Puts a look's setup on the page (the prompt, seed, count, card and wildcards switch stay). true when it was applied. */
  applyLook: (look: Look) => Promise<boolean>
  undoLook: () => void
  /** A test column's settings on this page: the prompt, seed, seed mode, count, card, wildcards and the text before and
   *  after stay. false when the recipe is gone or is not a text to image one. */
  applySettings: (settings: JobSettings) => boolean
  /** Saves the page's setup as a look; the page then follows it. The look, or null when it was not saved. */
  saveLookAs: (name: string, before: string, after: string) => Promise<Look | null>
  /** Overwrites the current look with the page's setup, keeping its name and id. */
  updateLook: () => Promise<boolean>
  sameWithNewSeed: (item: WindowItem) => Promise<boolean>
  variations: (item: WindowItem) => Promise<boolean>
  onLibraryAdded: (items: WindowItem[]) => void
  buildSettings: (seed?: number) => JobSettings | null
  flushSave: () => Promise<void>
}

/** The key of what a page state holds (see setupKey): the same key means the same setup, whatever the prompt and seed are.
 *  null before the recipes are loaded. */
export function pageKeyOf(s: Pick<CreateState, 'buildSettings' | 'before' | 'after'>): string | null {
  const settings = s.buildSettings()
  return settings ? setupKey(settings, s.before, s.after) : null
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
/** Only the newest Apply look may set its notes: an older one waits for the LoRA list and can answer last. */
let lookTicket = 0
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
    if (EXTRAS_KEYS.some((k) => k in patch)) writeExtras(get())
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
  const place = (recipe: RecipeSummary, variantId: string, keep?: Partial<Snapshot>): Partial<CreateState> => ({
    ...placeSetup(recipe, variantId, keep),
    checks: null
  })

  /** Use these settings: puts a picture's setup on this page. false when it went elsewhere (a clip, an edit) or cannot be placed.
   *  The prompt is the picture's final one, so wildcards go off and a look's text is cleared: the same picture comes back. */
  const placeItem = (item: WindowItem): boolean => {
    // A picture a workflow made has no recipe: its form is on the Workflows page.
    if (item.settings.workflow) {
      void useWorkflows.getState().openFromItem(item)
      return false
    }
    const recipe = currentRecipe(item.settings.recipeId)
    // A video goes back to the Video page.
    if (recipe && isVideoTask(recipe.task)) {
      void useVideo.getState().applyItem(item)
      return false
    }
    // An edit (image to image, inpaint, upscale, edit with a prompt) is opened on the Edit page.
    if (recipe && recipe.task !== 'text-to-image') {
      void useEdit.getState().openEditItem(item)
      return false
    }
    if (!recipe) {
      notifyError(new Error(`The recipe ${item.settings.recipeId} is not installed any more`))
      return false
    }
    const plan = planFromItem(item, selectOnlineIds(useServers.getState()))
    const infos = infoByFile()
    const { seed, ...rest } = plan.settings.values
    loadFolders(recipe)
    lookTicket++
    update(
      {
        ...place(recipe, plan.settings.variantId, { models: plan.settings.models, values: rest }),
        seed: typeof seed === 'number' ? seed : get().seed,
        seedMode: 'fixed',
        count: 1,
        gpu: plan.gpu,
        loras: plan.settings.loras.map((p) => entryFromPick(p, infos.get(p.file))),
        note: plan.serverOffline ? OFFLINE_NOTE : null,
        wildcards: false,
        before: '',
        after: '',
        lookNotes: []
      },
      { check: true }
    )
    useApp.getState().setPage('create')
    return true
  }

  /** Extras that need no save of the last settings. */
  const setExtras = (patch: Partial<Extras>): void => {
    set(patch)
    writeExtras(get())
  }

  const pageKey = (): string | null => pageKeyOf(get())

  const infoByFile = (): Map<string, LoraInfo> => new Map(useCatalog.getState().loras.map((l) => [l.file, l]))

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
    ...readExtras(),
    lookUndo: null,
    lookNotes: [],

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
        const view = currentCardView(get().gpu)
        if (lostRental(get().gpu, view)) return rentalLost(get().setGpu)
        const gpu = view.effective
        if (!canGenerate(checks, gpu)) {
          notifyError(new Error('No server can run this model right now. See the list under the button.'))
          return false
        }
        const seed = seedForBatch(get().seedMode, get().seed)
        const settings = get().buildSettings(seed)
        if (!settings) return false
        // What the batch is: one joined prompt (wildcards off, or no group in it), or one prompt per picture. A pattern
        // that cannot be used throws here, before anything is queued.
        const now = get()
        const plan = planBatch({
          prompt: String(settings.values.prompt ?? ''),
          before: now.before,
          after: now.after,
          wildcards: now.wildcards,
          pickMode: now.pickMode,
          lists: usePresets.getState().lists,
          seed,
          count: now.count
        })
        if (plan.pattern === undefined) {
          // the prompt as it is on the page, plus a look's text when there is one: with neither it is the same string
          if (plan.prompts[0] !== String(settings.values.prompt ?? '')) settings.values.prompt = plan.prompts[0]
          const req: BatchRequest = { settings, count: now.count, seedMode: now.seedMode, gpu }
          const res = await api().queue.submit(req)
          update({ batchId: res.batchId, seed: seedAfterBatch(req.seedMode, seed, req.count), note: null })
          await get().flushSave()
          return true
        }
        const n = plan.prompts.length
        const seeds = variationSeeds(now.seedMode, seed, n, MAX_SEED)
        const pattern: PromptPattern = { text: plan.pattern, mode: now.pickMode, seed, seedMode: now.seedMode, count: n }
        const jobs: { settings: JobSettings; promptPattern: PromptPattern }[] = []
        for (let i = 0; i < n; i++) {
          const one = get().buildSettings(seeds[i])
          if (!one) return false
          one.values.prompt = plan.prompts[i]
          jobs.push({ settings: one, promptPattern: { ...pattern } })
        }
        const res = await api().queue.submitList({ jobs, gpu })
        update({ batchId: res.batchId, seed: seedAfterBatch(now.seedMode, seed, n), note: null })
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
        const view = currentCardView(get().gpu)
        if (lostRental(get().gpu, view)) return rentalLost(get().setGpu)
        const gpu = view.effective
        if (!canGenerate(checks, gpu)) {
          notifyError(new Error('No server can run this model right now. See the list under the button.'))
          return false
        }
        const first = seedForBatch(get().seedMode, get().seed)
        const seeds = variationSeeds(get().seedMode, first, prompts.length, MAX_SEED)
        const jobs: { settings: JobSettings; promptPattern?: PromptPattern }[] = []
        const now = get()
        const lists = usePresets.getState().lists
        for (let i = 0; i < prompts.length; i++) {
          const settings = get().buildSettings(seeds[i])
          if (!settings) return false
          // a look's text goes around each prompt; with wildcards on, picture i's picks are made here, so no braces reach the model
          let final = joinPrompt(now.before, prompts[i], now.after)
          let promptPattern: PromptPattern | undefined
          if (now.wildcards) {
            const parsed = parsePattern(final, lists)
            if (groupCount(parsed) > 0) {
              const picked = expandOne(parsed, first, i)
              // the pattern is kept only when making the batch again from it gives this picture the same text
              if (expandRandom(parsed, first, prompts.length)[i] === picked) {
                promptPattern = { text: final, mode: 'random', seed: first, seedMode: now.seedMode, count: prompts.length }
              }
              final = picked
            }
          }
          settings.values.prompt = final
          jobs.push({ settings, ...(promptPattern ? { promptPattern } : {}) })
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
      placeItem(item)
    },

    applyPattern: (item) => {
      const p = item.promptPattern
      if (!p) return
      if (!placeItem(item)) return
      update({
        values: { ...get().values, prompt: p.text },
        wildcards: true,
        pickMode: p.mode,
        count: clampCount(p.count),
        seed: p.seed,
        seedMode: p.seedMode === 'increment' ? 'increment' : 'fixed'
      })
    },

    setWildcards: (wildcards) => setExtras({ wildcards }),
    setPickMode: (pickMode) => setExtras({ pickMode }),
    setBefore: (before) => setExtras({ before }),
    setAfter: (after) => setExtras({ after }),

    applyLook: async (look) => {
      const recipe = currentRecipe(look.settings.recipeId)
      if (!recipe || recipe.task !== 'text-to-image') {
        notifyError(new Error(`The recipe of the look "${look.name}" is not installed any more. Nothing was changed.`))
        return false
      }
      const ticket = ++lookTicket
      const s = get()
      const { prompt, ...pageValues } = s.values
      const undo = {
        recipeId: s.recipeId,
        variantId: s.variantId,
        models: { ...s.models },
        values: pageValues,
        loras: structuredClone(s.loras),
        before: s.before,
        after: s.after,
        lookId: s.lookId
      }
      const infos = infoByFile()
      const { seed: _seed, prompt: _prompt, ...lookValues } = look.settings.values
      void _seed
      void _prompt
      loadFolders(recipe)
      update(
        {
          ...place(recipe, look.settings.variantId, { models: look.settings.models, values: { ...lookValues, ...(prompt !== undefined ? { prompt } : {}) } }),
          loras: look.settings.loras.map((p) => entryFromPick(p, infos.get(p.file))),
          before: look.before,
          after: look.after,
          lookId: look.id,
          note: null,
          lookNotes: []
        },
        { check: true }
      )
      const key = pageKey()
      set({ lookUndo: key ? { ...undo, key } : null })
      // What the model-file check does not say: LoRAs the servers do not list, a variant or settings the recipe lost.
      let files: Set<string> | null = null
      if (look.settings.loras.length > 0 && selectOnlineIds(useServers.getState()).length > 0) {
        if (useCatalog.getState().loras.length === 0) await useCatalog.getState().refreshLoras()
        if (ticket !== lookTicket) return true
        const list = useCatalog.getState().loras
        files = list.length > 0 ? new Set(list.map((l) => l.file)) : null
      }
      if (ticket === lookTicket) set({ lookNotes: lookNotes(look, recipe, files) })
      return true
    },

    undoLook: () => {
      const u = get().lookUndo
      if (!u) return
      // Undo is only for a page that still is as the look left it
      if (pageKey() !== u.key) {
        set({ lookUndo: null })
        return
      }
      const recipe = currentRecipe(u.recipeId)
      if (!recipe) {
        notifyError(new Error('The recipe from before is not installed any more. Nothing was changed.'))
        return
      }
      lookTicket++
      const prompt = get().values.prompt
      loadFolders(recipe)
      update(
        {
          ...place(recipe, u.variantId, { models: u.models, values: { ...u.values, ...(prompt !== undefined ? { prompt } : {}) } }),
          loras: structuredClone(u.loras),
          before: u.before,
          after: u.after,
          lookId: u.lookId,
          lookUndo: null,
          lookNotes: []
        },
        { check: true }
      )
    },

    applySettings: (settings) => {
      const recipe = currentRecipe(settings.recipeId)
      if (!recipe || recipe.task !== 'text-to-image') {
        notifyError(new Error('The Create page cannot take these settings. Nothing was changed.'))
        return false
      }
      if (!recipe.variants.some((v) => v.id === settings.variantId)) {
        notifyError(new Error(`The model variant ${settings.variantId} is not in the recipe ${recipe.label} any more. Nothing was changed.`))
        return false
      }
      const infos = infoByFile()
      const { seed: _seed, prompt: _prompt, ...rest } = settings.values
      void _seed
      void _prompt
      const prompt = get().values.prompt
      loadFolders(recipe)
      lookTicket++
      update(
        {
          ...place(recipe, settings.variantId, { models: settings.models, values: { ...rest, ...(prompt !== undefined ? { prompt } : {}) } }),
          loras: settings.loras.map((p) => entryFromPick(p, infos.get(p.file))),
          note: null,
          lookUndo: null,
          lookNotes: []
        },
        { check: true }
      )
      useApp.getState().setPage('create')
      return true
    },

    saveLookAs: async (name, before, after) => {
      const settings = get().buildSettings()
      if (!settings) return null
      const ticket = lookTicket
      const saved = await usePresets.getState().saveLook({ name, settings: lookSettings(settings), before, after })
      if (!saved) return null
      // another look or a picture's settings were put on the page while the file was written: the page is not this look's
      if (ticket !== lookTicket) return saved
      lookTicket++
      setExtras({ before: saved.before, after: saved.after, lookId: saved.id })
      set({ lookUndo: null, lookNotes: [] })
      return saved
    },

    updateLook: async () => {
      const s = get()
      const look = usePresets.getState().looks.find((l) => l.id === s.lookId)
      const settings = s.buildSettings()
      if (!look || !settings) return false
      const ticket = lookTicket
      const saved = await usePresets.getState().saveLook({ id: look.id, name: look.name, settings: lookSettings(settings), before: s.before, after: s.after })
      if (!saved) return false
      // as in saveLookAs: the Undo and notes of a look applied meanwhile stay
      if (ticket !== lookTicket) return true
      lookTicket++
      set({ lookUndo: null, lookNotes: [] })
      return true
    },

    sameWithNewSeed: async (item) =>
      item.settings.workflow
        ? workflowPictureRefused()
        : isVideoTask(currentRecipe(item.settings.recipeId)?.task)
        ? useVideo.getState().sameWithNewSeed(item)
        : submitRequest(newSeedRequest(item, selectOnlineIds(useServers.getState())), 'Queued one picture'),
    variations: async (item) =>
      item.settings.workflow
        ? workflowPictureRefused()
        : submitRequest(variationsRequest(item, selectOnlineIds(useServers.getState())), 'Queued 4 variations'),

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

  /** Nothing here can redo a workflow picture with a new seed: its seeds are fields of its form. */
  function workflowPictureRefused(): boolean {
    notifyError(new Error('A picture made by a workflow is redone from the Workflows page. Use these settings, then press Generate.'))
    return false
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
export function batchResults(recent: WindowItem[], batchId: string | null): WindowItem[] {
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
