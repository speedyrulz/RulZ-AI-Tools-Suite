import type { LoraInfo, RecipeSummary } from '@shared/types'
import { isVideoTask, videoFrames, VIDEO_FPS } from '@shared/video'
import { defaultValues, findVariant } from './create'

/** Whether a job is a video. The computer leaves the extend recipe out of the phone's list, so an unknown one goes by its id. */
export const isVideoRecipe = (recipe: Pick<RecipeSummary, 'task'> | undefined, recipeId: string): boolean =>
  recipe ? isVideoTask(recipe.task) : /video/i.test(recipeId)

/** The name of a job's recipe; an extension is started on the computer only, so the phone knows its name itself. */
export const recipeLabelOf = (recipe: Pick<RecipeSummary, 'label'> | undefined, recipeId: string): string =>
  recipe?.label ?? (recipeId === 'minimax-h3-video-extend' ? 'MiniMax H3 video (extend a clip)' : recipeId)

// Pure logic of Studio's Video page (apps/rulz-studio/src/renderer/src/lib/video.ts), copied for the phone.

export type VideoMode = 'text' | 'reference'
export type VideoSeedMode = 'random' | 'fixed' | 'last'

export const VIDEO_MODE_LABELS: Record<VideoMode, string> = { text: 'Text', reference: 'Start frame' }
export const VIDEO_SEED_LABELS: Record<VideoSeedMode, string> = { random: 'Random', fixed: 'Fixed', last: 'Same as last' }

export const VIDEO_FAMILY = 'minimax-h3-video'

/** Sizes offered when the recipe lists none (all multiples of 32). */
export const DEFAULT_VIDEO_SIZES: [number, number][] = [
  [1024, 576],
  [768, 448],
  [576, 1024],
  [640, 640]
]

export function modeOfTask(task: string | undefined): VideoMode | null {
  if (task === 'text-to-video') return 'text'
  if (task === 'reference-to-video') return 'reference'
  return null
}

/** The recipe of a mode, if installed. */
export function recipeForMode(recipes: RecipeSummary[], mode: VideoMode): RecipeSummary | undefined {
  const task = mode === 'text' ? 'text-to-video' : 'reference-to-video'
  return recipes.find((r) => r.task === task)
}

export function videoRecipes(recipes: RecipeSummary[]): RecipeSummary[] {
  return recipes.filter((r) => isVideoTask(r.task))
}

/** Size and knots a video recipe starts with. */
export function videoDefaults(recipe: RecipeSummary | undefined): { width: number; height: number; knots: string } {
  if (!recipe) return { width: 1024, height: 576, knots: '' }
  const v = defaultValues(recipe, findVariant(recipe, recipe.variants[0]?.id ?? ''))
  return { width: Number(v.width ?? 1024), height: Number(v.height ?? 576), knots: String(v.knots ?? '') }
}

/** Files of the recipe's `loras`-folder slots (the Pika adapter): never offered as a LoRA. */
export function adapterFilter(recipe: RecipeSummary | undefined): RegExp | null {
  const slot = recipe?.modelSlots.find((s) => s.folder === 'loras')
  if (!slot) return null
  try {
    return slot.filter ? new RegExp(slot.filter, 'i') : null
  } catch {
    return null
  }
}

/** LoRAs the video recipes accept: the video family only, and never the adapter file. */
export function videoLoras(loras: LoraInfo[], recipe: RecipeSummary | undefined): LoraInfo[] {
  const adapter = adapterFilter(recipe)
  return loras.filter((l) => l.family === VIDEO_FAMILY && !(adapter && adapter.test(l.file)))
}

export function lengthText(seconds: number): string {
  const frames = videoFrames(seconds)
  return `${frames} frames, ${(frames / VIDEO_FPS).toFixed(1)} s`
}

/** Seconds a slider value stands for after the frame rule (the clip is a little longer than asked). */
export function clipSeconds(seconds: number): number {
  return videoFrames(seconds) / VIDEO_FPS
}

/** Seconds as shown in the length input: two decimals at most (display only; the frames are the truth). */
export function shownSeconds(seconds: number): number {
  return Math.round(seconds * 100) / 100
}

// ---------------------------------------------------------------------------------------------
// The start frame from the phone's photos
// ---------------------------------------------------------------------------------------------
/** The hard limit for a start frame picked on the phone, px (the longest side). */
export const START_FRAME_MAX_PX = 2048

/** The longest side the phone scales a photo to: the recipe's largest size, never above START_FRAME_MAX_PX. */
export function startFrameLimit(recipe: Pick<RecipeSummary, 'sizes'> | undefined): number {
  const sides = (recipe?.sizes ?? []).map(([w, h]) => Math.max(w, h)).filter((n) => Number.isFinite(n) && n > 0)
  const largest = sides.length ? Math.max(...sides) : START_FRAME_MAX_PX
  return Math.min(START_FRAME_MAX_PX, largest)
}

/** Scales (width, height) down so the longest side is at most `limit`; never up. Both sides stay at least 1. */
export function fitWithin(width: number, height: number, limit: number): { width: number; height: number } {
  const longest = Math.max(width, height)
  if (longest <= limit) return { width, height }
  const k = limit / longest
  return { width: Math.max(1, Math.round(width * k)), height: Math.max(1, Math.round(height * k)) }
}
