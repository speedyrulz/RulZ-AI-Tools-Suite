import { MAX_SEED, type BatchRequest, type GpuChoice, type InputInfo, type JobSettings, type LibraryItem, type LoraInfo, type ParamKey, type RecipeCheck, type RecipeSummary } from '@shared/types'
import { VIDEO_DEFAULT_SECONDS, framesToSeconds, videoFrames } from '@shared/video'
import { create } from 'zustand'
import { api } from '../lib/api'
import {
  canGenerate,
  clampStrength,
  defaultValues,
  entryFromPick,
  findVariant,
  newLoraEntry,
  newSeedRequest,
  randomSeed,
  replaceTriggers,
  toLoraPicks,
  toggleTrigger,
  visibleParams,
  type LoraEntry
} from '../lib/create'
import { guard, notifyError, notifyInfo } from '../lib/notify'
import { variationSeeds } from '../lib/promptHelper'
import { modeOfTask, recipeForMode, type VideoMode, type VideoSeedMode } from '../lib/video'
import { useApp } from './app'
import { useCatalog } from './catalog'
import { currentCardView, lostRental, rentalLost } from './cards'
import { selectOnlineIds, useServers } from './servers'

type Values = Partial<Record<ParamKey, string | number>>

export interface VideoReference {
  ref: string
  width: number
  height: number
  itemId: string | null
}

interface VideoState {
  mode: VideoMode
  prompt: string
  /** What the length input shows; `frames` is the truth that is sent. */
  seconds: number
  frames: number
  width: number
  height: number
  knots: string
  /** The adapter file (the recipe's `adapter` slot); '' = the variant's default. */
  adapter: string
  seedMode: VideoSeedMode
  seed: number
  lastSeed: number | null
  gpu: GpuChoice
  loras: LoraEntry[]
  reference: VideoReference | null
  checks: RecipeCheck[] | null
  submitting: boolean
  batchId: string | null
  note: string | null

  recipe: () => RecipeSummary | undefined
  setMode: (mode: VideoMode) => void
  setPrompt: (text: string) => void
  setSeconds: (s: number) => void
  setSize: (w: number, h: number) => void
  setKnots: (k: string) => void
  setAdapter: (file: string) => void
  setSeedMode: (m: VideoSeedMode) => void
  setSeed: (n: number) => void
  setGpu: (g: GpuChoice) => void
  addLora: (info: LoraInfo) => void
  removeLora: (file: string) => void
  setStrength: (file: string, strength: number) => void
  toggleTrigger: (file: string, word: string) => void
  setLoraTriggers: (file: string, words: string[]) => Promise<void>
  setReference: (info: InputInfo, itemId?: string | null) => void
  pickFile: () => Promise<boolean>
  openWithPicture: (item: LibraryItem) => Promise<boolean>
  runCheck: () => Promise<RecipeCheck[] | null>
  buildSettings: (seed: number) => JobSettings | null
  /** Why Generate is off, or null. */
  blocker: () => string | null
  generate: () => Promise<boolean>
  /** M5: one clip per prompt (the prompt helper's variations), as one batch. */
  generateVariations: (prompts: string[]) => Promise<boolean>
  applyItem: (item: LibraryItem) => Promise<void>
  sameWithNewSeed: (item: LibraryItem) => Promise<boolean>
}

function defaultsOf(recipe: RecipeSummary | undefined): { width: number; height: number; knots: string } {
  if (!recipe) return { width: 1024, height: 576, knots: '' }
  const v = defaultValues(recipe, findVariant(recipe, recipe.variants[0]?.id ?? ''))
  return { width: Number(v.width ?? 1024), height: Number(v.height ?? 576), knots: String(v.knots ?? '') }
}

let checkTicket = 0
/** What a check is about: the mode (its recipe) and the adapter file. An answer is good while this is unchanged. */
const choiceKey = (s: { mode: string; adapter: string }): string => JSON.stringify([s.mode, s.adapter])

export const useVideo =create<VideoState>()((set, get) => ({
  mode: 'text',
  prompt: '',
  seconds: VIDEO_DEFAULT_SECONDS,
  frames: videoFrames(VIDEO_DEFAULT_SECONDS),
  width: 1024,
  height: 576,
  knots: '',
  adapter: '',
  seedMode: 'random',
  seed: 0,
  lastSeed: null,
  gpu: 'both',
  loras: [],
  reference: null,
  checks: null,
  submitting: false,
  batchId: null,
  note: null,

  recipe: () => recipeForMode(useCatalog.getState().recipes, get().mode),

  setMode: (mode) => {
    if (mode === get().mode) return
    const recipe = recipeForMode(useCatalog.getState().recipes, mode)
    const d = defaultsOf(recipe)
    // The prompt, length, size, LoRAs and seed stay; the knots and adapter follow the recipe's own defaults.
    set({ mode, checks: null, knots: d.knots, adapter: '' })
    void useCatalog.getState().ensureFolder('loras')
    void get().runCheck()
  },
  setPrompt: (prompt) => set({ prompt }),
  setSeconds: (seconds) => set({ seconds, frames: videoFrames(seconds) }),
  setSize: (width, height) => set({ width, height }),
  setKnots: (knots) => set({ knots }),
  setAdapter: (adapter) => {
    set({ adapter, checks: null })
    void get().runCheck()
  },
  setSeedMode: (seedMode) => set({ seedMode }),
  setSeed: (seed) => set({ seed }),
  setGpu: (gpu) => set({ gpu }),

  addLora: (info) => {
    if (get().loras.some((l) => l.file === info.file)) return
    set({ loras: [...get().loras, newLoraEntry(info)] })
  },
  removeLora: (file) => set({ loras: get().loras.filter((l) => l.file !== file) }),
  setStrength: (file, strength) => set({ loras: get().loras.map((l) => (l.file === file ? { ...l, strength: clampStrength(strength) } : l)) }),
  toggleTrigger: (file, word) => set({ loras: get().loras.map((l) => (l.file === file ? toggleTrigger(l, word) : l)) }),
  setLoraTriggers: async (file, words) => {
    const info = await useCatalog.getState().setTriggers(file, words)
    if (!info) return
    set({ loras: get().loras.map((l) => (l.file === file ? replaceTriggers(l, info.triggers) : l)) })
  },

  setReference: (info, itemId = null) => set({ reference: { ref: info.ref, width: info.width, height: info.height, itemId } }),
  pickFile: async () => {
    const info = await guard(() => api().inputs.pickFile())
    if (!info) return false
    get().setReference(info)
    return true
  },
  openWithPicture: async (item) => {
    const info = await guard(() => api().inputs.fromItem(item.id))
    if (!info) return false
    get().setReference(info, item.id)
    get().setMode('reference')
    useApp.getState().setPage('video')
    return true
  },

  runCheck: async () => {
    const recipe = get().recipe()
    if (!recipe) return null
    const variant = findVariant(recipe, recipe.variants[0].id)
    const models = { ...variant.models, ...(get().adapter ? { adapter: get().adapter } : {}) }
    const ticket = ++checkTicket
    const key = choiceKey(get())
    const checks = await guard(() => api().recipes.check(recipe.id, variant.id, models))
    // The mode or adapter changed while it ran: the answer is about something else.
    if (!checks || choiceKey(get()) !== key) return null
    // A newer check (same choice) may be running: only the newest sets `checks`, this answer is still right.
    if (ticket === checkTicket) set({ checks })
    return checks
  },

  buildSettings: (seed) => {
    const s = get()
    const recipe = s.recipe()
    if (!recipe) return null
    const variant = findVariant(recipe, recipe.variants[0].id)
    const shown = new Set(visibleParams(recipe, variant).map((p) => p.key))
    const values: Values = { ...defaultValues(recipe, variant) }
    values.prompt = s.prompt
    values.width = s.width
    values.height = s.height
    values.length = s.frames
    if (shown.has('knots')) values.knots = s.knots
    if (recipe.task === 'reference-to-video' && s.reference) values.image = s.reference.ref
    values.seed = seed
    for (const k of Object.keys(values) as ParamKey[]) if (!shown.has(k) && k !== 'seed') delete values[k]
    return {
      recipeId: recipe.id,
      recipeVersion: recipe.version,
      variantId: variant.id,
      values,
      models: { ...variant.models, ...(s.adapter ? { adapter: s.adapter } : {}) },
      loras: toLoraPicks(s.loras)
    }
  },

  blocker: () => {
    const s = get()
    if (!s.recipe()) return 'The video recipes are not installed.'
    if (!s.prompt.trim()) return 'Write a prompt first.'
    if (s.mode === 'reference' && !s.reference) return 'Pick a reference picture first.'
    return null
  },

  generate: async () => {
    const s = get()
    if (s.submitting || s.blocker()) return false
    set({ submitting: true })
    try {
      const key = choiceKey(get())
      const result = await get().runCheck()
      // null with a changed choice: the check was about something else. Say so instead of submitting unchecked.
      if (!result && choiceKey(get()) !== key) {
        notifyError(new Error('The model choice changed while it was being checked. Press Generate again.'))
        return false
      }
      const checks = result ?? get().checks
      // The state may have moved while the check ran: read it fresh from here on.
      if (get().blocker()) return false
      const view = currentCardView(get().gpu)
      if (lostRental(get().gpu, view)) return rentalLost(get().setGpu)
      const gpu = view.effective
      if (!canGenerate(checks, gpu)) {
        notifyError(new Error('No server can run this video right now. See the list under the button.'))
        return false
      }
      const f = get()
      const seed = f.seedMode === 'fixed' ? f.seed : f.seedMode === 'last' ? (f.lastSeed ?? randomSeed()) : randomSeed()
      const settings = get().buildSettings(seed)
      if (!settings) return false
      const req: BatchRequest = { settings, count: 1, seedMode: 'fixed', gpu, ...(f.reference?.itemId && f.mode === 'reference' ? { sourceItemId: f.reference.itemId } : {}) }
      const res = await api().queue.submit(req)
      set({ batchId: res.batchId, lastSeed: seed, note: null })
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
    if (s.submitting || s.blocker() || prompts.length === 0) return false
    set({ submitting: true })
    try {
      const key = choiceKey(get())
      const result = await get().runCheck()
      // null with a changed choice: the check was about something else. Say so instead of submitting unchecked.
      if (!result && choiceKey(get()) !== key) {
        notifyError(new Error('The model choice changed while it was being checked. Press Generate again.'))
        return false
      }
      const checks = result ?? get().checks
      // The state may have moved while the check ran: read it fresh from here on.
      if (get().blocker()) return false
      const view = currentCardView(get().gpu)
      if (lostRental(get().gpu, view)) return rentalLost(get().setGpu)
      const gpu = view.effective
      if (!canGenerate(checks, gpu)) {
        notifyError(new Error('No server can run this video right now. See the list under the button.'))
        return false
      }
      const f = get()
      const first = f.seedMode === 'fixed' ? f.seed : f.seedMode === 'last' ? (f.lastSeed ?? randomSeed()) : randomSeed()
      const seeds = variationSeeds(f.seedMode === 'random' ? 'random' : 'fixed', first, prompts.length, MAX_SEED)
      const jobs: { settings: JobSettings }[] = []
      for (let i = 0; i < prompts.length; i++) {
        const settings = get().buildSettings(seeds[i])
        if (!settings) return false
        settings.values.prompt = prompts[i]
        jobs.push({ settings })
      }
      // like generate(): a clip made from a gallery picture keeps the link to it
      const res = await api().queue.submitList({ jobs, gpu, ...(f.reference?.itemId && f.mode === 'reference' ? { sourceItemId: f.reference.itemId } : {}) })
      set({ batchId: res.batchId, lastSeed: first, note: null })
      notifyInfo(`Queued ${prompts.length} ${prompts.length === 1 ? 'clip' : 'clips'}, one for each prompt. They are in the Queue.`)
      return true
    } catch (e) {
      notifyError(e)
      return false
    } finally {
      set({ submitting: false })
    }
  },

  applyItem: async (item) => {
    const recipes = useCatalog.getState().recipes
    const recipe = recipes.find((r) => r.id === item.settings.recipeId)
    const mode = modeOfTask(recipe?.task)
    if (!recipe || !mode) {
      notifyError(new Error(`The recipe ${item.settings.recipeId} is not installed any more`))
      return
    }
    const v = item.settings.values
    const frames = Number(v.length ?? item.video?.frames ?? 0)
    const imageRef = typeof v.image === 'string' ? v.image : ''
    const info = imageRef ? await guard(() => api().inputs.info(imageRef)) : null
    const infoByFile = new Map(useCatalog.getState().loras.map((l) => [l.file, l]))
    const online = selectOnlineIds(useServers.getState())
    set({
      mode,
      prompt: String(v.prompt ?? ''),
      seconds: frames > 0 ? framesToSeconds(frames) : VIDEO_DEFAULT_SECONDS,
      frames: frames > 0 ? frames : videoFrames(VIDEO_DEFAULT_SECONDS),
      width: Number(v.width ?? get().width),
      height: Number(v.height ?? get().height),
      knots: String(v.knots ?? defaultsOf(recipe).knots),
      adapter: item.settings.models.adapter ?? '',
      seedMode: 'fixed',
      seed: typeof v.seed === 'number' ? v.seed : get().seed,
      loras: item.settings.loras.map((p) => entryFromPick(p, infoByFile.get(p.file))),
      reference: info ? { ref: info.ref, width: info.width, height: info.height, itemId: item.sourceItemId ?? null } : null,
      gpu: online.includes(item.server.id) ? item.server.id : 'both',
      checks: null,
      note: online.includes(item.server.id) ? null : 'The card that made it is offline; another RTX 50 card may give a slightly different clip.'
    })
    void useCatalog.getState().ensureFolder('loras')
    useApp.getState().setPage('video')
    void get().runCheck()
  },

  sameWithNewSeed: async (item) => {
    try {
      const res = await api().queue.submit(newSeedRequest(item, selectOnlineIds(useServers.getState())))
      set({ batchId: res.batchId })
      useApp.getState().setPage('video')
      notifyInfo('Queued one clip. It is in the Queue.')
      return true
    } catch (e) {
      notifyError(e)
      return false
    }
  }
}))

/** For tests and boot: a fresh random seed. */
export function initVideo(): void {
  useVideo.setState({ seed: randomSeed() })
  const recipe = useVideo.getState().recipe()
  const d = defaultsOf(recipe)
  useVideo.setState({ width: d.width, height: d.height, knots: d.knots })
  void useCatalog.getState().ensureFolder('loras')
}
