// Pure helpers for "Finish missing images" (no React, no IPC): when it is offered, what the dialog says and when its button works.
import type { GridJob } from '@shared/grid'
import type { GridFinishConfirm, GridFinishPlan } from '@shared/gridFinish'
import type { ScoreEntry } from '@shared/scores'
import { cellAt, durationText, imageKey, medianCellSeconds } from './grid'

export const FINISH_CHECKED_TEXT = 'It uses the settings and the workflow this sweep was started with, not what the Merge and Sweep pages show now.'
export const FINISH_UNCHECKED_TEXT = "The app does not check the files your workflow loads by itself (such as the VAE and the text encoder), the custom nodes, ComfyUI's start options or the graphics card. Use the same ones as before."

/** Images a stopped sweep still lacks: cells that are not done, and done ones whose image could not be read (`failed`: the
 *  marks of the image cache). 0 while it runs. */
export function missingCount(job: GridJob, failed: Record<string, true>): number {
  if (job.status === 'running') return 0
  return job.cells.filter((c) => c.status !== 'done' || !c.file || imageKey(job.id, c.file) in failed).length
}

export const finishLabel = (missing: number): string => `Finish missing images (${missing})`

const images = (n: number): string => `${n} missing ${n === 1 ? 'image' : 'images'}`

/** "This makes the 3 missing images in the same sweep, about 2 min. ..." */
export function finishIntro(job: GridJob, missing: number): string {
  const each = medianCellSeconds(job)
  const time = each === null ? '' : ` That takes about ${durationText(each * missing)}, going by the images it has.`
  return `This makes the ${images(missing)} in the same sweep.${time} The images you have and your stars stay as they are.`
}

/** The ticks that still belong to a point of the plan: a new text has a new code, so an old yes never counts for it. */
export function keepTicks(ticks: string[], plan: { confirms: GridFinishConfirm[] } | null): string[] {
  return ticks.filter((t) => plan?.confirms.some((c) => c.code === t))
}

/** Why Finish cannot be pressed, or null. */
export function finishReason(s: { plan: GridFinishPlan | null; checking: boolean; starting: boolean; ticks: string[] }): string | null {
  if (s.starting) return 'The missing images are being started.'
  if (s.checking) return 'The sweep is being checked.'
  if (!s.plan) return 'The sweep could not be checked.'
  if (s.plan.blocks.length) return 'See above why this cannot be done now.'
  if (s.plan.confirms.some((c) => !s.ticks.includes(c.code))) return 'Tick every box above first.'
  return null
}

/** Cached images of cells that have none any more: their files were gone and are made again under the same names. */
export function lostImageKeys(prev: GridJob | undefined, next: GridJob): string[] {
  if (!prev) return []
  return prev.cells.flatMap((c) => (c.status === 'done' && c.file && cellAt(next, c.col, c.row)?.status !== 'done' ? [imageKey(prev.id, c.file)] : []))
}

/** Said under the scores when images were made after them, or null. */
export function unscoredText(job: GridJob, entry: ScoreEntry | null): string | null {
  if (!entry || !job.cells.some((c) => typeof c.madeAt === 'number' && c.madeAt > entry.createdAt)) return null
  const n = job.cells.filter((c, i) => c.status === 'done' && entry.ssim[i] === null).length
  if (n === 0) return null
  return `${n} ${n === 1 ? 'image has' : 'images have'} no score, because images were made after the scores. Score again to add ${n === 1 ? 'it' : 'them'}.`
}
