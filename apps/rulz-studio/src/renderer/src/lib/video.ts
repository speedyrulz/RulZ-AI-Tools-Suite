import type { Job, LoraInfo, RecipeSummary } from '@shared/types'
import { VIDEO_FPS, isVideoTask, videoFrames } from '@shared/video'

// Pure logic of the Video page (M4).

export type VideoMode = 'text' | 'reference'
export type VideoSeedMode = 'random' | 'fixed' | 'last'

export const VIDEO_MODE_LABELS: Record<VideoMode, string> = { text: 'Text', reference: 'Reference picture' }
export const VIDEO_SEED_LABELS: Record<VideoSeedMode, string> = { random: 'Random', fixed: 'Fixed', last: 'Same as last' }

export const VIDEO_FAMILY = 'minimax-h3-video'

/** Sizes offered when the recipe lists none (all multiples of 32). */
export const DEFAULT_VIDEO_SIZES: [number, number][] = [
  [1024, 576],
  [768, 448],
  [576, 1024],
  [640, 640]
]

export const VIDEO_RAM_NOTE_BASE_GIB = 40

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

export function formatLeft(seconds: number): string {
  const s = Math.max(1, Math.round(seconds))
  if (s < 90) return `${s} s left`
  const m = Math.round(s / 60)
  return `${m} min left`
}

/**
 * The time-left line of a video job. While sampling it is estimated from the steps done; once the last step is
 * reported the clip is decoded and saved, which is silent for about a minute: "Decoding".
 */
export function videoTimeLeft(job: Job, now: number): string | null {
  if (job.state === 'collecting') return 'Saving'
  if (job.state !== 'running') return null
  const sampling = job.sampling
  const p = job.progress
  if (sampling?.doneAt !== undefined || (p && p.max > 0 && p.value >= p.max)) return 'Decoding'
  if (!sampling || !p || p.max <= 0 || p.value <= 0) return 'Starting'
  // sampling.startedAt is the moment the FIRST progress report came in, i.e. after step 1 had finished. So the time
  // since then covers value - 1 steps, not value (dividing by value read 48 s for a clip that took 284 s). One
  // finished step after the first is the least that gives a speed.
  const done = p.value - 1
  if (done < 1) return 'Estimating'
  const elapsed = (now - sampling.startedAt) / 1000
  if (elapsed <= 0) return 'Estimating'
  const perStep = elapsed / done
  // The clip is then decoded and saved, silent for about a minute (see 'Decoding').
  return formatLeft(perStep * (p.max - p.value) + DECODE_ALLOWANCE_SECONDS)
}

/** About how long decoding and saving a clip take after the last step (estimated; a live run should correct it). */
export const DECODE_ALLOWANCE_SECONDS = 60
