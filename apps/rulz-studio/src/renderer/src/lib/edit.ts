import {
  EDIT_MAX_MP,
  EDIT_SIZE_STEP,
  INPUT_MAX_SIDE,
  UPSCALE_MAX_OUTPUT_MP,
  type BatchRequest,
  type Family,
  type GpuChoice,
  type LoraPick,
  type ParamKey,
  type RecipeSummary,
  type RecipeTask,
  type SeedMode
} from '@shared/types'
import { findVariant, visibleParams } from './create'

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
export const SOURCE_GONE_MESSAGE = "The picture this edit started from is no longer in Studio's input folder"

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
  return Math.max(step, Math.floor(n / step) * step)
}
function roundStep(n: number, step = EDIT_SIZE_STEP): number {
  return Math.max(step, Math.round(n / step) * step)
}

/** Source size scaled down (never up) to at most EDIT_MAX_MP megapixels, then each side rounded down to EDIT_SIZE_STEP. */
export function fitEditSize(width: number, height: number, maxMp = EDIT_MAX_MP): { width: number; height: number } {
  const mp = (width * height) / 1e6
  const scale = mp > maxMp ? Math.sqrt(maxMp / mp) : 1
  return { width: floorStep(width * scale), height: floorStep(height * scale) }
}

export interface UpscaleSize {
  width: number
  height: number
  /** true when the plain size (source x factor) was too big and the size was lowered. */
  lowered: boolean
  /** The sentence to show when lowered. */
  message: string | null
}

/**
 * Source x factor, each side rounded to EDIT_SIZE_STEP. With the second pass the picture is also lowered (aspect kept)
 * to at most UPSCALE_MAX_OUTPUT_MP megapixels; without it only INPUT_MAX_SIDE limits a side.
 */
export function upscaleSize(width: number, height: number, factor: number, secondPass: boolean): UpscaleSize {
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
export function renderSize(tab: EditTab, source: EditSource, factor: number, secondPass: boolean): { width: number; height: number } | null {
  if (tab === 'inpaint') return null
  if (tab === 'upscale') return upscaleSize(source.width, source.height, factor, secondPass)
  return fitEditSize(source.width, source.height)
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
  const size = renderSize(tab, source, input.upscaleFactor, input.secondPass)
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
