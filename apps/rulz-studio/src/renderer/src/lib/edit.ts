import {
  EDIT_MAX_MP,
  EDIT_SIZE_STEP,
  INPUT_MAX_SIDE,
  UPSCALE_MAX_OUTPUT_MP,
  type BatchRequest,
  type Family,
  type GpuChoice,
  type LibraryItem,
  type LoraPick,
  type ParamKey,
  type RecipeSummary,
  type RecipeTask,
  type SeedMode
} from '@shared/types'
import { defaultValues, findVariant, visibleParams } from './create'

// Pure logic of the Edit page: which recipe a tab uses, the render sizes, and the batch request. No DOM, no store.

export type EditTab = 'image-to-image' | 'inpaint' | 'upscale' | 'edit'
export const EDIT_TABS: EditTab[] = ['image-to-image', 'inpaint', 'upscale', 'edit']

export const TAB_LABELS: Record<EditTab, string> = {
  'image-to-image': 'Image to image',
  inpaint: 'Inpaint',
  upscale: 'Upscale',
  edit: 'Edit with a prompt'
}

/** The label of the one red button of each tab. */
export const TAB_ACTIONS: Record<EditTab, string> = {
  'image-to-image': 'Edit',
  inpaint: 'Inpaint',
  upscale: 'Upscale',
  edit: 'Edit'
}

export const EMPTY_MASK_MESSAGE = 'Paint where the picture should change'
export const NO_SOURCE_MESSAGE = 'Open a picture first'
export const SOURCE_GONE_MESSAGE = "The picture this edit started from is no longer in RulZ Render's input folder"

export const MASK_GROW = { min: 0, max: 64, default: 8 }
export const MASK_BLEND = { min: 0, max: 128, default: 32 }
export const DENOISE_FALLBACK = { min: 0.05, max: 1, step: 0.05 }
export const UPSCALE_FACTORS = [1.5, 2, 3, 4]
export const DEFAULT_UPSCALE_FACTOR = 2
export const DEFAULT_UPSCALE_DENOISE = 0.3

/** The family of the recipe that scales with the upscale model alone (no diffusion model, no second pass). */
export const UPSCALE_MODEL_FAMILY = 'upscale-model'

// ---------------------------------------------------------------------------------------------
// Recipes per tab
// ---------------------------------------------------------------------------------------------
export function isTextToImage(recipe: Pick<RecipeSummary, 'task'> | undefined): boolean {
  return !recipe || recipe.task === 'text-to-image'
}

/** Create and Test list only these. */
export function textToImageRecipes(recipes: RecipeSummary[]): RecipeSummary[] {
  return recipes.filter((r) => r.task === 'text-to-image')
}

export function isEditTab(task: RecipeTask): task is EditTab {
  return (EDIT_TABS as string[]).includes(task)
}

export function isUpscaleModelRecipe(recipe: RecipeSummary): boolean {
  return recipe.family === UPSCALE_MODEL_FAMILY
}

/** Recipes of one tab. Upscale: with the second pass on the picture's own model, or the plain upscale-model recipe. */
export function recipesForTab(recipes: RecipeSummary[], tab: EditTab, secondPass = true): RecipeSummary[] {
  const all = recipes.filter((r) => r.task === tab)
  if (tab !== 'upscale') return all
  return all.filter((r) => isUpscaleModelRecipe(r) !== secondPass)
}

/** What the second-pass switch can be: both ways, only on, or only off (the recipes decide). */
export function secondPassChoices(recipes: RecipeSummary[]): { on: boolean; off: boolean } {
  return { on: recipesForTab(recipes, 'upscale', true).length > 0, off: recipesForTab(recipes, 'upscale', false).length > 0 }
}

/** The switch value that can actually be used. */
export function effectiveSecondPass(recipes: RecipeSummary[], wanted: boolean): boolean {
  const c = secondPassChoices(recipes)
  if (wanted && c.on) return true
  if (!wanted && c.off) return false
  return c.on
}

/** The tabs shown: the three that every family can have, and Edit with a prompt only when a recipe for it exists. */
export function visibleTabs(recipes: RecipeSummary[]): EditTab[] {
  return EDIT_TABS.filter((t) => t !== 'edit' || recipes.some((r) => r.task === 'edit'))
}

/** 'qwen21-turbo-t2i' -> 'qwen21-turbo': the part of a recipe id that names the model flavour. */
export function recipeStem(id: string): string {
  return id.replace(/-(t2i|i2i|inpaint|upscale|edit)$/, '')
}

/**
 * The recipe a tab starts on: the same flavour as the source picture's recipe (turbo stays turbo), else the same family,
 * else the first. `from` is the source picture's recipe, when it came from the gallery.
 */
export function pickRecipe(candidates: RecipeSummary[], from?: { recipeId: string; family?: Family }): RecipeSummary | undefined {
  if (candidates.length === 0) return undefined
  if (!from) return candidates[0]
  const stem = recipeStem(from.recipeId)
  return (
    candidates.find((r) => recipeStem(r.id) === stem && (!from.family || r.family === from.family)) ??
    candidates.find((r) => from.family !== undefined && r.family === from.family) ??
    candidates[0]
  )
}

/** The family of a recipe id, when the catalog knows it. */
export function familyOf(recipes: RecipeSummary[], recipeId: string): Family | undefined {
  return recipes.find((r) => r.id === recipeId)?.family
}

// ---------------------------------------------------------------------------------------------
// Sizes
// ---------------------------------------------------------------------------------------------
function floorStep(n: number, step = EDIT_SIZE_STEP): number {
  return Math.max(step, Math.floor(n / step + 1e-9) * step)
}
function ceilStep(n: number, step = EDIT_SIZE_STEP): number {
  return Math.max(step, Math.ceil(n / step - 1e-9) * step)
}

/** The width and height a recipe accepts. */
export interface SizeLimits {
  minW: number
  maxW: number
  minH: number
  maxH: number
}

/** Limits from the recipe's own width and height parameters (nothing hard-coded); a missing parameter has none. */
export function sizeLimits(recipe: Pick<RecipeSummary, 'params'>): SizeLimits {
  const w = recipe.params.find((p) => p.key === 'width')
  const h = recipe.params.find((p) => p.key === 'height')
  return {
    minW: w?.min ?? EDIT_SIZE_STEP,
    maxW: w?.max ?? INPUT_MAX_SIDE,
    minH: h?.min ?? EDIT_SIZE_STEP,
    maxH: h?.max ?? INPUT_MAX_SIDE
  }
}

/**
 * Scales (aspect kept) into the limits, then rounds to the step. null when no size with this aspect fits, e.g. 8192 x 16
 * with a minimum height of 256.
 */
export function clampToLimits(width: number, height: number, lim: SizeLimits): { width: number; height: number } | null {
  let w = width
  let h = height
  if (w > lim.maxW || h > lim.maxH) {
    const k = Math.min(lim.maxW / w, lim.maxH / h)
    w *= k
    h *= k
  }
  if (w < lim.minW || h < lim.minH) {
    const k = Math.max(lim.minW / w, lim.minH / h)
    w *= k
    h *= k
  }
  const fw = Math.max(floorStep(w), ceilStep(lim.minW))
  const fh = Math.max(floorStep(h), ceilStep(lim.minH))
  if (fw > lim.maxW || fh > lim.maxH) return null
  return { width: fw, height: fh }
}

export function tooThinMessage(width: number, height: number): string {
  return `This picture is too long and thin for this recipe (${width} x ${height})`
}
function roundStep(n: number, step = EDIT_SIZE_STEP): number {
  return Math.max(step, Math.round(n / step) * step)
}

/** Source size scaled down (never up) to at most EDIT_MAX_MP megapixels, then each side rounded down to EDIT_SIZE_STEP. */
export function fitEditSize(width: number, height: number, maxMp = EDIT_MAX_MP, lim?: SizeLimits): { width: number; height: number; error?: string } {
  const mp = (width * height) / 1e6
  const scale = mp > maxMp ? Math.sqrt(maxMp / mp) : 1
  if (!lim) return { width: floorStep(width * scale), height: floorStep(height * scale) }
  const fit = clampToLimits(width * scale, height * scale, lim)
  if (!fit) return { width: floorStep(width * scale), height: floorStep(height * scale), error: tooThinMessage(width, height) }
  return fit
}

export interface UpscaleSize {
  width: number
  height: number
  /** true when the plain size (source x factor) was too big and the size was lowered. */
  lowered: boolean
  /** The sentence to show when lowered. */
  message: string | null
  /** Set when the recipe's limits cannot be met with this aspect: the job must not be sent. */
  error?: string
}

/**
 * Source x factor, each side rounded to EDIT_SIZE_STEP. With the second pass the picture is also lowered (aspect kept)
 * to at most UPSCALE_MAX_OUTPUT_MP megapixels; without it only INPUT_MAX_SIDE limits a side.
 */
export function upscaleSize(width: number, height: number, factor: number, secondPass: boolean, lim?: SizeLimits): UpscaleSize {
  const base = upscaleSizeUnlimited(width, height, factor, secondPass)
  if (!lim) return base
  const fit = clampToLimits(base.width, base.height, lim)
  if (!fit) return { ...base, error: tooThinMessage(width, height) }
  if (fit.width === base.width && fit.height === base.height) return base
  const lowered = fit.width < base.width || fit.height < base.height
  return { ...fit, lowered: lowered || base.lowered, message: lowered ? `Lowered to ${fit.width} x ${fit.height} (the recipe takes at most ${lim.maxW} x ${lim.maxH})` : base.message }
}

function upscaleSizeUnlimited(width: number, height: number, factor: number, secondPass: boolean): UpscaleSize {
  const w = roundStep(width * factor)
  const h = roundStep(height * factor)
  if (secondPass) {
    const cap = UPSCALE_MAX_OUTPUT_MP * 1e6
    if (w * h > cap) {
      const scale = Math.sqrt(cap / (w * h))
      const lw = floorStep(w * scale)
      const lh = floorStep(h * scale)
      return { width: lw, height: lh, lowered: true, message: `Lowered to ${lw} x ${lh} (the second pass cannot fit more)` }
    }
  } else if (Math.max(w, h) > INPUT_MAX_SIDE) {
    const scale = INPUT_MAX_SIDE / Math.max(w, h)
    const lw = floorStep(w * scale)
    const lh = floorStep(h * scale)
    return { width: lw, height: lh, lowered: true, message: `Lowered to ${lw} x ${lh} (a side can be at most ${INPUT_MAX_SIDE})` }
  }
  return { width: w, height: h, lowered: false, message: null }
}

// ---------------------------------------------------------------------------------------------
// The batch request
// ---------------------------------------------------------------------------------------------
type Values = Partial<Record<ParamKey, string | number>>

export interface EditSource {
  ref: string
  width: number
  height: number
}

export interface EditInput {
  tab: EditTab
  recipe: RecipeSummary
  variantId: string
  /** Prompt, negative, denoise, maskGrow, maskBlend and the other settings the user can change. */
  values: Values
  models: Record<string, string>
  loras: LoraPick[]
  source: EditSource | null
  /** The stored mask (inpaint). */
  maskRef: string | null
  seed: number
  seedMode: SeedMode
  count: number
  gpu: GpuChoice
  sourceItemId?: string
  upscaleFactor: number
  secondPass: boolean
}

export type EditBuild = { ok: true; request: BatchRequest } | { ok: false; message: string }

/** The width and height a tab renders at, or null when the tab does not set them (inpaint never rescales). */
export function renderSize(
  tab: EditTab,
  source: EditSource,
  factor: number,
  secondPass: boolean,
  recipe?: Pick<RecipeSummary, 'params'>
): { width: number; height: number; error?: string } | null {
  if (tab === 'inpaint') return null
  const lim = recipe ? sizeLimits(recipe) : undefined
  if (tab === 'upscale') return upscaleSize(source.width, source.height, factor, secondPass, lim)
  return fitEditSize(source.width, source.height, EDIT_MAX_MP, lim)
}

/** "Same with a new seed" and "Variations" only make sense for a recipe with a seed (upscale-model has none). */
export function canReseed(recipe: Pick<RecipeSummary, 'params'> | undefined): boolean {
  return !recipe || recipe.params.some((p) => p.key === 'seed')
}

/** Everything the recipe needs, or the plain-words reason it cannot be sent. */
export function buildEditRequest(input: EditInput): EditBuild {
  const { recipe, tab, source } = input
  if (!source) return { ok: false, message: NO_SOURCE_MESSAGE }
  const variant = findVariant(recipe, input.variantId)
  const shown = new Set(visibleParams(recipe, variant).map((p) => p.key))
  if (!shown.has('image')) return { ok: false, message: `The recipe ${recipe.label} does not take a picture` }
  if (tab === 'inpaint') {
    if (!input.maskRef) return { ok: false, message: EMPTY_MASK_MESSAGE }
    if (!shown.has('mask')) return { ok: false, message: `The recipe ${recipe.label} does not take a mask` }
  }

  const values: Values = {}
  for (const [k, v] of Object.entries(input.values) as [ParamKey, string | number][]) {
    if (shown.has(k) && k !== 'image' && k !== 'mask') values[k] = v
  }
  values.image = source.ref
  if (tab === 'inpaint' && input.maskRef) values.mask = input.maskRef
  const size = renderSize(tab, source, input.upscaleFactor, input.secondPass, recipe)
  if (size?.error) return { ok: false, message: size.error }
  if (size) {
    if (shown.has('width')) values.width = size.width
    if (shown.has('height')) values.height = size.height
  }
  if (shown.has('seed')) values.seed = input.seed

  const request: BatchRequest = {
    settings: {
      recipeId: recipe.id,
      recipeVersion: recipe.version,
      variantId: variant.id,
      values,
      models: { ...input.models },
      loras: input.loras.map((l) => ({ ...l, triggers: [...l.triggers] }))
    },
    count: input.count,
    seedMode: input.seedMode,
    gpu: input.gpu
  }
  if (input.sourceItemId) request.sourceItemId = input.sourceItemId
  return { ok: true, request }
}

/** Nearest listed factor to width ratio, for reopening an upscale. */
export function factorFromSizes(sourceWidth: number, outputWidth: number): number {
  if (!(sourceWidth > 0) || !(outputWidth > 0)) return DEFAULT_UPSCALE_FACTOR
  const ratio = outputWidth / sourceWidth
  return UPSCALE_FACTORS.reduce((best, f) => (Math.abs(f - ratio) < Math.abs(best - ratio) ? f : best), UPSCALE_FACTORS[0])
}

// ---------------------------------------------------------------------------------------------
// A recipe put in place, and what a gallery picture hands to it
// ---------------------------------------------------------------------------------------------
/** Values the Edit page sets itself (from the source picture and the mask), never carried over from a recipe or item. */
const MANAGED: ParamKey[] = ['image', 'mask', 'width', 'height', 'seed']

/** What a recipe's values start as on the Edit page: its defaults without the keys the page fills itself. */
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

export interface EditPlacement {
  recipeId: string
  variantId: string
  models: Record<string, string>
  values: Values
}

/** A recipe on a tab: its variant (`keep`'s when the recipe has it), the variant's models and the values, kept ones on top. */
export function placeEdit(recipe: RecipeSummary, tab: EditTab, keep?: { variantId?: string; models?: Record<string, string>; values?: Values }): EditPlacement {
  const variantId = findVariant(recipe, keep?.variantId ?? '').id
  const variant = findVariant(recipe, variantId)
  const values: Values = { ...startValues(recipe, variantId, tab), ...keep?.values }
  const shown = new Set(visibleParams(recipe, variant).map((p) => p.key))
  for (const k of Object.keys(values) as ParamKey[]) if (!shown.has(k)) delete values[k]
  const slots = new Set(recipe.modelSlots.map((s) => s.slot))
  const kept: Record<string, string> = {}
  for (const [slot, file] of Object.entries(keep?.models ?? {})) if (slots.has(slot)) kept[slot] = file
  return { recipeId: recipe.id, variantId, models: { ...variant.models, ...kept }, values }
}

export interface Carry {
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

/** A gallery picture put on a recipe of a tab: the recipe in place with what the picture hands over, and its LoRAs. */
export function itemSetup(recipe: RecipeSummary, item: LibraryItem, itemRecipe: RecipeSummary | undefined, tab: EditTab): EditPlacement & { loras: LoraPick[] } {
  const carry = carryFromItem(recipe, item, itemRecipe, tab)
  return { ...placeEdit(recipe, tab, { variantId: carry.variantId, models: carry.models, values: carry.values }), loras: carry.loras }
}
