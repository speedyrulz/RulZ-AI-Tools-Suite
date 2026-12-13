import type { BatchRequest, GpuChoice, JobSettings, LoraInfo, ParamKey, RecipeSummary, SeedMode } from '@shared/types'
import { MAX_SEED } from '@shared/types'
import { VIDEO_DEFAULT_SECONDS, framesToSeconds, videoFrames } from '@shared/video'
import type { PhoneItem, PhoneServer } from '@shared/phone'
import {
  OFFLINE_NOTE,
  clampCount,
  clampStrength,
  defaultValues,
  effectiveGpu,
  entryFromPick,
  findVariant,
  planFromItem,
  randomSeed,
  seedAfterBatch,
  seedForBatch,
  toLoraPicks,
  visibleParams,
  type LoraEntry
} from './create'
import { modeOfTask, videoDefaults, type VideoMode, type VideoSeedMode } from './video'

// The two forms the phone keeps (Create and Video) and how each becomes the BatchRequest Studio's queue.submit takes.
// Same behaviour as the computer's stores/create.ts and stores/video.ts; the requests must pass src/main/validate.ts.

export type Values = Partial<Record<ParamKey, string | number>>

/** The longest text Studio's parseJobSettings accepts for a value (its MAX_TEXT). */
export const MAX_TEXT = 20_000

// ---------------------------------------------------------------------------------------------
// Create
// ---------------------------------------------------------------------------------------------
export interface CreateForm {
  recipeId: string
  variantId: string
  models: Record<string, string>
  values: Values
  seed: number
  seedMode: SeedMode
  count: number
  gpu: GpuChoice
  loras: LoraEntry[]
}

/** A fresh form for a recipe's first variant. `keep` carries values over (the prompt stays when the recipe changes). */
export function placeRecipe(recipe: RecipeSummary, variantId: string, keep?: { models?: Record<string, string>; values?: Values }): Pick<CreateForm, 'recipeId' | 'variantId' | 'models' | 'values'> {
  const variant = findVariant(recipe, variantId)
  const values = { ...defaultValues(recipe, variant), ...keep?.values }
  // Only parameters this variant shows.
  const shown = new Set(visibleParams(recipe, variant).map((p) => p.key))
  for (const k of Object.keys(values) as ParamKey[]) if (!shown.has(k)) delete values[k]
  return { recipeId: recipe.id, variantId: variant.id, models: { ...variant.models, ...keep?.models }, values }
}

export function initialCreateForm(recipe: RecipeSummary, gpu: GpuChoice, rng?: () => number): CreateForm {
  return { ...placeRecipe(recipe, recipe.variants[0].id), seed: randomSeed(rng), seedMode: 'random', count: 1, gpu, loras: [] }
}

/** Same recipe and variant: only what the recipe shows; the seed goes in last. */
export function buildSettings(recipe: RecipeSummary, form: CreateForm, seed: number): JobSettings {
  const variant = findVariant(recipe, form.variantId)
  const shown = new Set(visibleParams(recipe, variant).map((p) => p.key))
  const values: Values = {}
  for (const [k, v] of Object.entries(form.values) as [ParamKey, string | number][]) if (shown.has(k)) values[k] = v
  values.seed = seed
  return { recipeId: recipe.id, recipeVersion: recipe.version, variantId: variant.id, values, models: { ...form.models }, loras: toLoraPicks(form.loras) }
}

/** Why Start is off, or null. */
export function createBlocker(form: CreateForm): string | null {
  const prompt = form.values.prompt
  if (typeof prompt === 'string' && prompt.length > MAX_TEXT) return `The prompt is too long (at most ${MAX_TEXT} characters).`
  const negative = form.values.negative
  if (typeof negative === 'string' && negative.length > MAX_TEXT) return `The negative prompt is too long (at most ${MAX_TEXT} characters).`
  return null
}

export interface Built {
  req: BatchRequest
  /** What the seed field shows afterwards. */
  nextSeed: number
}

/** The request for Start: a random-mode batch rolls its first seed; counting up moves the field past the seeds used. */
export function buildBatchRequest(recipe: RecipeSummary, form: CreateForm, onlineIds: string[], rng?: () => number): Built {
  const seed = seedForBatch(form.seedMode, form.seed, rng)
  const count = clampCount(form.count)
  const req: BatchRequest = { settings: buildSettings(recipe, form, seed), count, seedMode: form.seedMode, gpu: effectiveGpu(form.gpu, onlineIds) }
  return { req, nextSeed: seedAfterBatch(form.seedMode, seed, count) }
}

/** "Use these settings" on a picture: the form that makes it again (Fixed seed, one picture). */
export function createFormFromItem(item: PhoneItem, recipe: RecipeSummary, loras: LoraInfo[], servers: PhoneServer[], onlineIds: string[], current: CreateForm): { form: CreateForm; note: string | null } {
  const plan = planFromItem(item, servers, onlineIds)
  const infoByFile = new Map(loras.map((l) => [l.file, l]))
  const { seed, ...rest } = plan.settings.values
  return {
    form: {
      ...placeRecipe(recipe, plan.settings.variantId, { models: plan.settings.models, values: rest }),
      seed: typeof seed === 'number' ? seed : current.seed,
      seedMode: 'fixed',
      count: 1,
      gpu: plan.gpu,
      loras: plan.settings.loras.map((p) => entryFromPick(p, infoByFile.get(p.file)))
    },
    note: plan.serverOffline ? OFFLINE_NOTE : null
  }
}

// ---------------------------------------------------------------------------------------------
// Video
// ---------------------------------------------------------------------------------------------
export interface VideoReference {
  ref: string
  width: number
  height: number
  /** The Gallery picture it came from (sent as sourceItemId), or null for a photo from the phone. */
  itemId: string | null
}

export interface VideoForm {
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
}

export function initialVideoForm(recipe: RecipeSummary | undefined, gpu: GpuChoice, rng?: () => number): VideoForm {
  const d = videoDefaults(recipe)
  return {
    mode: modeOfTask(recipe?.task) ?? 'text',
    prompt: '',
    seconds: VIDEO_DEFAULT_SECONDS,
    frames: videoFrames(VIDEO_DEFAULT_SECONDS),
    width: d.width,
    height: d.height,
    knots: d.knots,
    adapter: '',
    seedMode: 'random',
    seed: randomSeed(rng),
    lastSeed: null,
    gpu,
    loras: [],
    reference: null
  }
}

/** Why Start is off, or null. */
export function videoBlocker(form: VideoForm, recipe: RecipeSummary | undefined): string | null {
  if (!recipe) return 'The video recipes are not installed.'
  if (!form.prompt.trim()) return 'Write a prompt first.'
  if (form.prompt.length > MAX_TEXT) return `The prompt is too long (at most ${MAX_TEXT} characters).`
  if (form.mode === 'reference' && !form.reference) return 'Pick a start frame first.'
  return null
}

/** The models a video check or request uses: the variant's, with the adapter the form chose. */
export function videoModels(recipe: RecipeSummary, form: Pick<VideoForm, 'adapter'>): Record<string, string> {
  return { ...findVariant(recipe, recipe.variants[0].id).models, ...(form.adapter ? { adapter: form.adapter } : {}) }
}

export function buildVideoSettings(recipe: RecipeSummary, form: VideoForm, seed: number): JobSettings {
  const variant = findVariant(recipe, recipe.variants[0].id)
  const shown = new Set(visibleParams(recipe, variant).map((p) => p.key))
  const values: Values = { ...defaultValues(recipe, variant) }
  values.prompt = form.prompt
  values.width = form.width
  values.height = form.height
  values.length = form.frames
  if (shown.has('knots')) values.knots = form.knots
  if (recipe.task === 'reference-to-video' && form.reference) values.image = form.reference.ref
  values.seed = seed
  for (const k of Object.keys(values) as ParamKey[]) if (!shown.has(k) && k !== 'seed') delete values[k]
  return { recipeId: recipe.id, recipeVersion: recipe.version, variantId: variant.id, values, models: videoModels(recipe, form), loras: toLoraPicks(form.loras) }
}

/** The seed Start uses: Fixed uses the field, Same as last the last clip's seed (random when there is none). */
export function videoSeed(form: Pick<VideoForm, 'seedMode' | 'seed' | 'lastSeed'>, rng?: () => number): number {
  return form.seedMode === 'fixed' ? form.seed : form.seedMode === 'last' ? (form.lastSeed ?? randomSeed(rng)) : randomSeed(rng)
}

/** One clip per request, as the computer's Video page sends it: seed mode fixed, the seed chosen here. */
export function buildVideoRequest(recipe: RecipeSummary, form: VideoForm, onlineIds: string[], rng?: () => number): { req: BatchRequest; seed: number } {
  const seed = videoSeed(form, rng)
  const req: BatchRequest = {
    settings: buildVideoSettings(recipe, form, seed),
    count: 1,
    seedMode: 'fixed',
    gpu: effectiveGpu(form.gpu, onlineIds),
    ...(form.reference?.itemId && form.mode === 'reference' ? { sourceItemId: form.reference.itemId } : {})
  }
  return { req, seed }
}

/** "Use these settings" on a clip. The start frame is a stored input the phone can neither look up nor show, so it is
 *  kept by its reference only (width and height unknown). */
export function videoFormFromItem(item: PhoneItem, recipe: RecipeSummary, loras: LoraInfo[], servers: PhoneServer[], onlineIds: string[], current: VideoForm): { form: VideoForm; note: string | null } {
  const mode = modeOfTask(recipe.task) ?? 'text'
  const v = item.settings.values
  const frames = Number(v.length ?? item.video?.frames ?? 0)
  const imageRef = typeof v.image === 'string' ? v.image : ''
  const infoByFile = new Map(loras.map((l) => [l.file, l]))
  const plan = planFromItem(item, servers, onlineIds)
  return {
    form: {
      mode,
      prompt: String(v.prompt ?? ''),
      seconds: frames > 0 ? framesToSeconds(frames) : VIDEO_DEFAULT_SECONDS,
      frames: frames > 0 ? frames : videoFrames(VIDEO_DEFAULT_SECONDS),
      width: Number(v.width ?? current.width),
      height: Number(v.height ?? current.height),
      knots: String(v.knots ?? videoDefaults(recipe).knots),
      adapter: item.settings.models.adapter ?? '',
      seedMode: 'fixed',
      seed: typeof v.seed === 'number' ? v.seed : current.seed,
      lastSeed: current.lastSeed,
      gpu: plan.gpu,
      loras: item.settings.loras.map((p) => entryFromPick(p, infoByFile.get(p.file))),
      reference: imageRef ? { ref: imageRef, width: 0, height: 0, itemId: null } : null
    },
    note: plan.serverOffline ? 'The card that made it is offline; another RTX 50 card may give a slightly different clip.' : null
  }
}

/** A seed in a stored form that is not a safe integer (a damaged save) falls back to a new one. */
export function sanitizeSeed(seed: unknown, rng?: () => number): number {
  return typeof seed === 'number' && Number.isSafeInteger(seed) && seed >= 0 && seed <= MAX_SEED ? seed : randomSeed(rng)
}

// ---------------------------------------------------------------------------------------------
// Restoring the forms kept in Preferences (the phone keeps its own last Create and Video forms)
// ---------------------------------------------------------------------------------------------
const isRec = (v: unknown): v is Record<string, unknown> => v !== null && typeof v === 'object' && !Array.isArray(v)

function restoreLoras(v: unknown, loras: LoraInfo[]): LoraEntry[] {
  if (!Array.isArray(v)) return []
  const infoByFile = new Map(loras.map((l) => [l.file, l]))
  const out: LoraEntry[] = []
  for (const e of v.slice(0, 32)) {
    if (!isRec(e) || typeof e.file !== 'string' || !e.file) continue
    const candidates = Array.isArray(e.candidates) ? e.candidates.filter((w): w is string => typeof w === 'string') : []
    const off = Array.isArray(e.off) ? e.off.filter((w): w is string => typeof w === 'string') : []
    // New words the computer knows since are offered (switched on).
    const known = infoByFile.get(e.file)?.triggers ?? []
    const all = [...new Set([...candidates, ...known.filter((w) => !candidates.some((c) => c.toLowerCase() === w.toLowerCase()))])]
    out.push({ file: e.file, strength: clampStrength(typeof e.strength === 'number' ? e.strength : 1), candidates: all, off: off.filter((w) => all.includes(w)) })
  }
  return out
}

/** The saved Create form, checked against the recipes the computer has now; null when it can't be used. */
export function restoreCreateForm(saved: unknown, recipes: RecipeSummary[], loras: LoraInfo[], defaultGpu: GpuChoice, rng?: () => number): CreateForm | null {
  if (!isRec(saved) || typeof saved.recipeId !== 'string') return null
  const recipe = recipes.find((r) => r.id === saved.recipeId && r.task === 'text-to-image')
  if (!recipe) return null
  const variantId = typeof saved.variantId === 'string' ? saved.variantId : recipe.variants[0].id
  const values: Values = {}
  if (isRec(saved.values)) {
    for (const [k, v] of Object.entries(saved.values)) if (typeof v === 'string' || (typeof v === 'number' && Number.isFinite(v))) values[k as ParamKey] = v
  }
  const models: Record<string, string> = {}
  if (isRec(saved.models)) for (const [k, v] of Object.entries(saved.models)) if (typeof v === 'string') models[k] = v
  const seedMode: SeedMode = saved.seedMode === 'fixed' || saved.seedMode === 'increment' ? saved.seedMode : 'random'
  return {
    ...placeRecipe(recipe, variantId, { models, values }),
    seed: sanitizeSeed(saved.seed, rng),
    seedMode,
    count: clampCount(typeof saved.count === 'number' ? saved.count : 1),
    gpu: typeof saved.gpu === 'string' && saved.gpu ? saved.gpu : defaultGpu,
    loras: restoreLoras(saved.loras, loras)
  }
}

/** The saved Video form. A start frame is kept by its reference (the computer keeps the picture). */
export function restoreVideoForm(saved: unknown, recipes: RecipeSummary[], loras: LoraInfo[], defaultGpu: GpuChoice, rng?: () => number): VideoForm {
  const first = recipes.find((r) => modeOfTask(r.task))
  const base = initialVideoForm(first, defaultGpu, rng)
  if (!isRec(saved)) return base
  const wantMode: VideoMode = saved.mode === 'reference' ? 'reference' : 'text'
  const mode = recipes.some((r) => modeOfTask(r.task) === wantMode) ? wantMode : base.mode
  const frames = typeof saved.frames === 'number' && Number.isFinite(saved.frames) ? Math.min(362, Math.max(22, Math.round(saved.frames))) : base.frames
  const ref = isRec(saved.reference) && typeof saved.reference.ref === 'string' && /^input:[0-9a-f]{64}$/.test(saved.reference.ref) ? saved.reference : null
  return {
    ...base,
    mode,
    prompt: typeof saved.prompt === 'string' ? saved.prompt : '',
    seconds: typeof saved.seconds === 'number' && Number.isFinite(saved.seconds) ? saved.seconds : base.seconds,
    frames,
    width: typeof saved.width === 'number' && saved.width > 0 ? saved.width : base.width,
    height: typeof saved.height === 'number' && saved.height > 0 ? saved.height : base.height,
    knots: typeof saved.knots === 'string' ? saved.knots : base.knots,
    adapter: typeof saved.adapter === 'string' ? saved.adapter : '',
    seedMode: saved.seedMode === 'fixed' || saved.seedMode === 'last' ? saved.seedMode : 'random',
    seed: sanitizeSeed(saved.seed, rng),
    lastSeed: typeof saved.lastSeed === 'number' && Number.isSafeInteger(saved.lastSeed) ? saved.lastSeed : null,
    gpu: typeof saved.gpu === 'string' && saved.gpu ? saved.gpu : defaultGpu,
    loras: restoreLoras(saved.loras, loras),
    reference: ref
      ? { ref: ref.ref as string, width: typeof ref.width === 'number' ? ref.width : 0, height: typeof ref.height === 'number' ? ref.height : 0, itemId: typeof ref.itemId === 'string' ? ref.itemId : null }
      : null
  }
}
