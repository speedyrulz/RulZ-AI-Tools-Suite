import type { ClipUpscale, ClipUpscaleState } from '@shared/clipUpscale'
import type { WindowItem } from '@shared/ipc'
import type { ClipUpscaleHow } from '@shared/types'
import type { StateTone } from './jobs'
import { formatLeft } from './video'

// Pure logic of upscaling clips with RulZ Video Upscaler.

export const SIZE_LABELS: Record<ClipUpscaleHow['size'], string> = { fullhd: 'Full HD', '2k': '2K' }
export const SPEED_LABELS: Record<ClipUpscaleHow['speed'], string> = { fast: 'Fast', full: 'Full' }

/** "Full HD, Fast" */
export const howText = (how: ClipUpscaleHow): string => `${SIZE_LABELS[how.size]}, ${SPEED_LABELS[how.speed]}`

/** "1 clip", "3 clips". */
export const clipCount = (n: number): string => `${n} ${n === 1 ? 'clip' : 'clips'}`

export interface ClipSize {
  width: number
  height: number
}

const ASKED: Record<ClipUpscaleHow['size'], ClipSize> = { fullhd: { width: 1920, height: 1088 }, '2k': { width: 2048, height: 1152 } }

/** Python's round(): halves go to the even number. */
function pyRound(value: number): number {
  const floor = Math.floor(value)
  const rest = value - floor
  if (rest !== 0.5) return rest < 0.5 ? floor : floor + 1
  return floor % 2 === 0 ? floor : floor + 1
}

/** The size the upscaled clip gets. Copied from RulZ Video Upscaler (renderSize and madeSize in
 *  apps/rulz-video-upscaler/src/shared/geometry.ts): change it there first. */
export function madeSize(clip: ClipSize, size: ClipUpscaleHow['size']): ClipSize {
  const wanted = ASKED[size]
  const aspect = Math.min(Math.max(clip.width / Math.max(clip.height, 1), 0.25), 4)
  const tall = Math.sqrt((wanted.width * wanted.height) / aspect)
  const width = Math.max(pyRound((tall * aspect) / 64) * 64, 576)
  const height = Math.max(pyRound(tall / 64) * 64, 576)
  const scale = Math.sqrt((height * width) / (clip.height * clip.width))
  return { width: pyRound((clip.width * scale) / 64) * 64, height: pyRound((clip.height * scale) / 64) * 64 }
}

export const UPSCALE_STATE_LABELS: Record<ClipUpscaleState, string> = {
  waiting: 'Waiting',
  running: 'Upscaling',
  done: 'Done',
  failed: 'Failed',
  cancelled: 'Cancelled'
}

export const UPSCALE_STATE_TONES: Record<ClipUpscaleState, StateTone> = {
  waiting: 'warn',
  running: 'accent',
  done: 'ok',
  failed: 'danger',
  cancelled: 'neutral'
}

export const upscaleActive = (u: Pick<ClipUpscale, 'state'>): boolean => u.state === 'waiting' || u.state === 'running'

/** The newest entry of a clip (the list is newest first), one that waits or runs before any other. */
export function entryOf(list: readonly ClipUpscale[], itemId: string): ClipUpscale | undefined {
  const mine = list.filter((u) => u.itemId === itemId)
  return mine.find(upscaleActive) ?? mine[0]
}

/** An upscale can take hours: from two hours on the time left is said in hours and minutes. */
export function upscaleLeft(seconds: number): string {
  const minutes = Math.round(seconds / 60)
  if (minutes < 120) return formatLeft(seconds)
  return `${Math.floor(minutes / 60)} h ${minutes % 60} min left`
}

export interface ClipsToUpscale {
  ready: WindowItem[]
  /** One sentence per reason a clip is left out. */
  leftOut: string[]
}

/** Which of the chosen clips can be added; the main process refuses the whole list for one that was upscaled already. */
export function clipsToUpscale(items: readonly WindowItem[], list: readonly ClipUpscale[]): ClipsToUpscale {
  const busy = new Set(list.filter(upscaleActive).map((u) => u.itemId))
  const clips = items.filter((i) => i.kind === 'video')
  const ready = clips.filter((i) => !i.upscaled && !busy.has(i.id))
  const already = clips.filter((i) => i.upscaled).length
  const waiting = clips.length - ready.length - already
  const leftOut: string[] = []
  if (already) leftOut.push(`${clipCount(already)} left out: upscaled already.`)
  if (waiting) leftOut.push(`${clipCount(waiting)} left out: waiting or running already.`)
  return { ready, leftOut }
}
