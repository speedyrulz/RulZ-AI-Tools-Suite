import type { WindowItem } from '@shared/ipc'
import { MAX_SEED, type BatchRequest, type ClipInfo, type GpuChoice, type InputInfo, type JobSettings, type LoraInfo, type ParamKey, type RecipeCheck, type RecipeSummary } from '@shared/types'
import { EXTEND_DEFAULT_FRAMES, EXTEND_MIN_FRAMES, VIDEO_DEFAULT_SECONDS, extendMaxLength, extendProblem, framesToSeconds, videoFrames } from '@shared/video'
import { create } from 'zustand'
import { api } from '../lib/api'
import { upscaleActive } from '../lib/clipUpscale'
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
import { withOwnSource } from '../lib/madeFrom'
import { guard, notifyError, notifyInfo } from '../lib/notify'
import { variationSeeds } from '../lib/promptHelper'
import { clampClips, takeSeeds } from '../lib/takes'
import { defaultExtendLength, modeOfTask, recipeForMode, snapExtendLength, type VideoMode, type VideoSeedMode } from '../lib/video'
import { useApp } from './app'
import { useCatalog } from './catalog'
import { useClipUpscale } from './clipUpscale'
import { currentCardView, lostRental, rentalLost } from './cards'
import { selectOnlineIds, useServers } from './servers'

type Values = Partial<Record<ParamKey, string | number>>

export interface VideoReference {
  ref: string
  width: number
  height: number
  itemId: string | null
}

/** The clip an extension goes on from (stored in the input store; `itemId` is its Gallery item, null when unknown). */
export interface VideoClip {
  ref: string
  width: number
  height: number
  frames: number
  joins: number[]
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
  /** The seed "Same as last" goes on from: the first clip's of the last run. */
  lastSeed: number | null
  /** How many clips Generate makes of these settings, each with its own seed (1..CLIPS_MAX). */
  clips: number
  gpu: GpuChoice
  loras: LoraEntry[]
  reference: VideoReference | null
  /** Extend mode: the clip, and the render length in frames (the new part is `extendFrames` minus the 39 that are cut).
   *  Text and reference mode keep `frames`; extend mode never writes it. */
  clip: VideoClip | null
  extendFrames: number
  /** The size text and reference mode had while extend mode shows the clip's size in width and height; null otherwise. */
  plainSize: { width: number; height: number } | null
  checks: RecipeCheck[] | null
  submitting: boolean
  batchId: string | null
  /** The batch is the prompt helper's variations: its clips are told apart by prompt, not by seed. */
  byPrompt: boolean
  /** The clips of `batchId` as the library has them now, oldest first. */
  batchClips: WindowItem[]
  /** Clips of this batch were filed and none is left: they were deleted. */
  batchGone: boolean
  keeping: boolean
  note: string | null

  recipe: () => RecipeSummary | undefined
  setMode: (mode: VideoMode) => void
  setPrompt: (text: string) => void
  setSeconds: (s: number) => void
  setExtendFrames: (frames: number) => void
  setSize: (w: number, h: number) => void
  setKnots: (k: string) => void
  setAdapter: (file: string) => void
  setSeedMode: (m: VideoSeedMode) => void
  setSeed: (n: number) => void
  setClips: (n: number) => void
  /** Reads the batch's clips from the library again, so deletes made elsewhere are seen. `filed`: clips of it have arrived. */
  loadBatch: (filed?: boolean) => Promise<void>
  /** Moves the other clips of this batch to the Recycle Bin. `others` is what the user was told about. */
  keepOnly: (keepId: string, others: string[]) => Promise<void>
  setGpu: (g: GpuChoice) => void
  addLora: (info: LoraInfo) => void
  removeLora: (file: string) => void
  setStrength: (file: string, strength: number) => void
  toggleTrigger: (file: string, word: string) => void
  setLoraTriggers: (file: string, words: string[]) => Promise<void>
  setReference: (info: InputInfo, itemId?: string | null) => void
  pickFile: () => Promise<boolean>
  openWithPicture: (item: WindowItem) => Promise<boolean>
  /** Gallery "Extend": copies the clip into the input store and opens extend mode with it and the clip's settings. */
  openWithClip: (item: WindowItem) => Promise<boolean>
  runCheck: () => Promise<RecipeCheck[] | null>
  buildSettings: (seed: number) => JobSettings | null
  /** Why Generate is off, or null. */
  blocker: () => string | null
  generate: () => Promise<boolean>
  /** M5: one clip per prompt (the prompt helper's variations), as one batch. */
  generateVariations: (prompts: string[]) => Promise<boolean>
  applyItem: (item: WindowItem) => Promise<void>
  sameWithNewSeed: (item: WindowItem) => Promise<boolean>
}

function defaultsOf(recipe: RecipeSummary | undefined): { width: number; height: number; knots: string } {
  if (!recipe) return { width: 1024, height: 576, knots: '' }
  const v = defaultValues(recipe, findVariant(recipe, recipe.variants[0]?.id ?? ''))
  return { width: Number(v.width ?? 1024), height: Number(v.height ?? 576), knots: String(v.knots ?? '') }
}

/** The size extend mode shows while it has a clip; the plain size is kept in `plainSize` and comes back with the mode. */
function clipSizePatch(s: Pick<VideoState, 'width' | 'height' | 'plainSize'>, size: { width: number; height: number }): Partial<VideoState> {
  return { plainSize: s.plainSize ?? { width: s.width, height: s.height }, width: size.width, height: size.height }
}

/** The render length extend mode sends: what the slider says, within the room the clip leaves under the 60 second limit. */
export function effectiveExtendLength(s: Pick<VideoState, 'clip' | 'extendFrames'>): number {
  if (!s.clip) return s.extendFrames
  const max = extendMaxLength(s.clip.frames)
  return max > 0 ? Math.min(s.extendFrames, max) : s.extendFrames
}

/** The Gallery item a clip is made from: the picture of reference mode, the clip of extend mode. */
function sourceItemOf(s: Pick<VideoState, 'mode' | 'reference' | 'clip'>): string | undefined {
  const id = s.mode === 'reference' ? s.reference?.itemId : s.mode === 'extend' ? s.clip?.itemId : null
  return id ?? undefined
}

const clipOf = (info: ClipInfo, itemId: string | null): VideoClip => ({ ref: info.ref, width: info.width, height: info.height, frames: info.frames, joins: info.joins, itemId })

const CLIP_GONE_NOTE = 'The clip this was extended from is not stored any more. Open a clip in the Gallery and choose Extend.'

/** Counts the moves that make an earlier, slower answer stale (a newer open, Use these settings, or a mode change). */
let openTicket = 0
let checkTicket = 0
let batchTicket = 0
/** A new batch starts with an empty strip. */
const newBatch = (batchId: string, byPrompt = false): Partial<VideoState> => ({ batchId, byPrompt, batchClips: [], batchGone: false })
/** More than a batch of the Video page can hold (8 clips, or the helper's variations). */
const BATCH_QUERY_LIMIT = 64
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
  clips: 1,
  gpu: 'both',
  loras: [],
  reference: null,
  clip: null,
  extendFrames: EXTEND_DEFAULT_FRAMES,
  plainSize: null,
  checks: null,
  submitting: false,
  batchId: null,
  byPrompt: false,
  batchClips: [],
  batchGone: false,
  keeping: false,
  note: null,

  recipe: () => recipeForMode(useCatalog.getState().recipes, get().mode),

  setMode: (mode) => {
    const before = get()
    if (mode === before.mode) return
    // A clip still being copied for the mode before this one is no longer wanted.
    openTicket++
    const recipe = recipeForMode(useCatalog.getState().recipes, mode)
    const d = defaultsOf(recipe)
    // Extend mode shows the clip's size and keeps the length of its own; the size the other modes had comes back.
    let size: Partial<VideoState> = {}
    if (before.mode === 'extend' && before.plainSize) size = { width: before.plainSize.width, height: before.plainSize.height, plainSize: null }
    else if (mode === 'extend' && before.clip) size = clipSizePatch(before, before.clip)
    // The prompt, length, size, LoRAs and seed stay; the knots and adapter follow the recipe's own defaults.
    set({ mode, checks: null, knots: d.knots, adapter: '', ...size })
    void useCatalog.getState().ensureFolder('loras')
    void get().runCheck()
  },
  setPrompt: (prompt) => set({ prompt }),
  setSeconds: (seconds) => set({ seconds, frames: videoFrames(seconds) }),
  setExtendFrames: (frames) => set({ extendFrames: snapExtendLength(get().clip?.frames ?? null, frames) }),
  // Extend mode has no size choice: the clip's size is used.
  setSize: (width, height) => {
    if (get().mode !== 'extend') set({ width, height })
  },
  setKnots: (knots) => set({ knots }),
  setAdapter: (adapter) => {
    set({ adapter, checks: null })
    void get().runCheck()
  },
  setSeedMode: (seedMode) => set({ seedMode }),
  setSeed: (seed) => set({ seed }),
  setGpu: (gpu) => set({ gpu }),
  setClips: (n) => set({ clips: clampClips(n) }),

  loadBatch: async (filed = false) => {
    const batchId = get().batchId
    if (!batchId) return
    const ticket = ++batchTicket
    const page = await guard(() => api().library.query({ batchId, kind: 'video', sort: 'oldest', limit: BATCH_QUERY_LIMIT }))
    if (!page || ticket !== batchTicket || get().batchId !== batchId) return
    // An upscaled clip is no take of its own: its original leads to it.
    const clips = page.items.filter((i) => !i.upscaled)
    set({ batchClips: clips, batchGone: filed && clips.length === 0 })
  },
  keepOnly: async (keepId, others) => {
    const batchId = get().batchId
    if (!batchId || get().keeping) return
    set({ keeping: true })
    try {
      // Read again first: the dialog may have been open while something else was deleted.
      const page = await api().library.query({ batchId, kind: 'video', limit: BATCH_QUERY_LIMIT })
      const there = new Set(page.items.filter((i) => i.batchId === batchId).map((i) => i.id))
      if (!there.has(keepId)) {
        notifyError(new Error('The clip to keep is not in the library any more, so nothing was moved.'))
        return
      }
      const ids = others.filter((id) => id !== keepId && there.has(id))
      if (ids.length === 0) return
      // what goes to the Recycle Bin is not upscaled any more
      for (const u of useClipUpscale.getState().list) if (upscaleActive(u) && ids.includes(u.itemId)) await api().clipUpscale.cancel(u.id)
      const res = await api().library.trash(ids)
      const clips = (n: number): string => `${n} ${n === 1 ? 'clip' : 'clips'}`
      if (res.failed.length > 0) notifyError(new Error(`${clips(res.failed.length)} could not be moved to the Recycle Bin and stayed: ${res.failed[0].error}`))
      else notifyInfo(`${clips(res.trashed.length)} moved to the Recycle Bin.`)
    } catch (e) {
      notifyError(e)
    } finally {
      set({ keeping: false })
      await get().loadBatch()
    }
  },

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
    const ticket = ++openTicket
    const info = await guard(() => api().inputs.fromItem(item.id))
    if (!info) return false
    if (ticket !== openTicket) return false
    get().setReference(info, item.id)
    get().setMode('reference')
    useApp.getState().setPage('video')
    return true
  },
  openWithClip: async (item) => {
    if (!recipeForMode(useCatalog.getState().recipes, 'extend')) {
      notifyError(new Error('The extend recipe is not installed.'))
      return false
    }
    const ticket = ++openTicket
    const info = await guard(() => api().inputs.clipFromItem(item.id))
    if (!info) return false
    // Another open or a mode change came in while the clip was being copied: that is the newer wish.
    if (ticket !== openTicket) return false
    const recipe = recipeForMode(useCatalog.getState().recipes, 'extend')
    if (!recipe) return false
    const v = item.settings.values
    const infoByFile = new Map(useCatalog.getState().loras.map((l) => [l.file, l]))
    set({
      mode: 'extend',
      clip: clipOf(info, item.id),
      ...clipSizePatch(get(), info),
      extendFrames: defaultExtendLength(info.frames, EXTEND_DEFAULT_FRAMES),
      prompt: String(v.prompt ?? ''),
      knots: String(v.knots ?? defaultsOf(recipe).knots),
      adapter: item.settings.models.adapter ?? '',
      seedMode: 'random',
      loras: item.settings.loras.map((p) => entryFromPick(p, infoByFile.get(p.file))),
      checks: null,
      note: null
    })
    void useCatalog.getState().ensureFolder('loras')
    useApp.getState().setPage('video')
    void get().runCheck()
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
    // An extension renders at the clip's size and for its own length.
    if (recipe.task === 'extend-video') {
      values.length = effectiveExtendLength(s)
      if (s.clip) {
        values.clip = s.clip.ref
        values.width = s.clip.width
        values.height = s.clip.height
      }
    }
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
    if (s.mode === 'extend') return s.clip ? extendProblem(s.clip.frames, effectiveExtendLength(s)) : 'Open a clip in the Gallery and choose Extend.'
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
      const sourceItemId = sourceItemOf(f)
      const jobs: { settings: JobSettings }[] = []
      for (const s of takeSeeds(f.seedMode === 'random' ? 'random' : 'count', seed, f.clips)) {
        const settings = get().buildSettings(s)
        if (!settings) return false
        jobs.push({ settings })
      }
      const link = sourceItemId ? { sourceItemId } : {}
      // One clip goes the plain way. Several go as a list with their seeds: a batch of one seed mode cannot hold them.
      const one: BatchRequest = { settings: jobs[0].settings, count: 1, seedMode: 'fixed', gpu, ...link }
      const res = jobs.length === 1 ? await api().queue.submit(one) : await api().queue.submitList({ jobs, gpu, ...link })
      set({ ...newBatch(res.batchId), lastSeed: seed, note: null })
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
      // like generate(): a clip made from a gallery picture or clip keeps the link to it
      const sourceItemId = sourceItemOf(f)
      const res = await api().queue.submitList({ jobs, gpu, ...(sourceItemId ? { sourceItemId } : {}) })
      set({ ...newBatch(res.batchId, true), lastSeed: first, note: null })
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
    const ticket = ++openTicket
    const v = item.settings.values
    const extend = mode === 'extend'
    // An extended clip: `length` is the render length of the extension, never the frames of the finished clip.
    const frames = extend ? 0 : Number(v.length ?? item.video?.frames ?? 0)
    const imageRef = !extend && typeof v.image === 'string' ? v.image : ''
    const info = imageRef ? await guard(() => api().inputs.info(imageRef)) : null
    const clipRef = extend && typeof v.clip === 'string' ? v.clip : ''
    const clipInfo = clipRef ? await guard(() => api().inputs.clipInfo(clipRef)) : null
    const sourceItemId = item.upscaled ? (await withOwnSource(item)).sourceItemId : item.sourceItemId
    // Another Use these settings or Extend came in while the files were looked up: that is the newer wish.
    if (ticket !== openTicket) return
    const infoByFile = new Map(useCatalog.getState().loras.map((l) => [l.file, l]))
    const online = selectOnlineIds(useServers.getState())
    const size = { width: clipInfo?.width ?? Number(v.width ?? get().width), height: clipInfo?.height ?? Number(v.height ?? get().height) }
    const renderLength = Number(v.length)
    const notes = [
      ...(extend && !clipInfo ? [CLIP_GONE_NOTE] : []),
      ...(online.includes(item.server.id) ? [] : ['The card that made it is offline; another RTX 50 card may give a slightly different clip.'])
    ]
    set({
      mode,
      prompt: String(v.prompt ?? ''),
      ...(extend
        ? {
            clip: clipInfo ? clipOf(clipInfo, sourceItemId ?? null) : null,
            extendFrames: Number.isInteger(renderLength) && renderLength >= EXTEND_MIN_FRAMES ? renderLength : EXTEND_DEFAULT_FRAMES,
            ...clipSizePatch(get(), size)
          }
        : {
            seconds: frames > 0 ? framesToSeconds(frames) : VIDEO_DEFAULT_SECONDS,
            frames: frames > 0 ? frames : videoFrames(VIDEO_DEFAULT_SECONDS),
            ...size,
            plainSize: null,
            reference: info ? { ref: info.ref, width: info.width, height: info.height, itemId: sourceItemId ?? null } : null
          }),
      knots: String(v.knots ?? defaultsOf(recipe).knots),
      adapter: item.settings.models.adapter ?? '',
      seedMode: 'fixed',
      seed: typeof v.seed === 'number' ? v.seed : get().seed,
      loras: item.settings.loras.map((p) => entryFromPick(p, infoByFile.get(p.file))),
      gpu: online.includes(item.server.id) ? item.server.id : 'both',
      checks: null,
      note: notes.length > 0 ? notes.join(' ') : null
    })
    void useCatalog.getState().ensureFolder('loras')
    useApp.getState().setPage('video')
    void get().runCheck()
  },

  sameWithNewSeed: async (item) => {
    try {
      // An extension needs its clip in the input store: say so before it is queued and fails on the server.
      const clipRef = typeof item.settings.values.clip === 'string' ? item.settings.values.clip : ''
      if (clipRef && !(await api().inputs.clipInfo(clipRef))) {
        notifyError(new Error(CLIP_GONE_NOTE))
        return false
      }
      const res = await api().queue.submit(newSeedRequest(await withOwnSource(item), selectOnlineIds(useServers.getState())))
      set(newBatch(res.batchId))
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
