// The clips of a video sweep: what the form says about them, fetching one for the window, and playing one or two in step.
import type { GridCellClip, GridCellRef, GridClipInfo, GridJob } from '@shared/grid'
import { cellAt } from './grid'

// ---- the form ----

export const CLIPS_LABEL = 'Keep video clips'
export const CLIPS_HELP = 'Each image also keeps its video, to play in the full size and compare views. The image is still the first frame.'
export const CLIPS_SPACE = 'Clips take disk space: often a few MB each, at most 100 MB for one clip and 2 GB for one sweep.'
/** Why the setting cannot be used on a server reached by URL. */
export const CLIPS_URL = "Clips need the app's own server (Server page). On a server reached by URL each image is only the first frame."

/** What the form says about the frame rate and the sound. */
export function clipFacts(clip: GridClipInfo): string {
  const fps = Math.round(clip.fps * 100) / 100
  const rate = clip.fpsLink
    ? `The frame rate comes from another node of the workflow. When the app cannot read it, the clips play at ${fps} frames per second.`
    : clip.fpsAssumed ? `The workflow does not say its frame rate, so ${fps} frames per second is assumed.` : `${fps} frames per second, from the workflow.`
  return `${rate} ${clip.audio ? "The workflow's sound comes along." : 'The workflow has no sound.'}`
}

// ---- one clip ----

/** The clip of a finished cell, or null. */
export function cellClip(job: GridJob, cell: GridCellRef | null | undefined): GridCellClip | null {
  const data = cell ? cellAt(job, cell.col, cell.row) : undefined
  return data?.status === 'done' && data.clip ? data.clip : null
}

/** Fetches a clip and hands out a blob URL for it. The returned function ends that: the URL is revoked, also one that would
 *  only have come later, and `onEnd` has to forget it: the same clip opened again gets another one. */
export function openClip(fetch: () => Promise<Uint8Array>, onUrl: (url: string) => void, onError: (e: unknown) => void, onEnd?: () => void): () => void {
  let url: string | null = null
  let closed = false
  fetch().then(
    (bytes) => {
      if (closed) return
      url = URL.createObjectURL(new Blob([bytes as Uint8Array<ArrayBuffer>], { type: 'video/mp4' }))
      onUrl(url)
    },
    (e: unknown) => {
      if (!closed) onError(e)
    }
  )
  return () => {
    closed = true
    if (url) URL.revokeObjectURL(url)
    url = null
    onEnd?.()
  }
}

/** What to say about clips that cannot be shown. With two cells it says which one is meant. */
export function clipProblems(clips: Array<{ error: string | null; broken: boolean }>, two: boolean): string[] {
  return clips.flatMap(({ error, broken }, i) => {
    const text = error ?? (broken ? 'This clip cannot be played, so only the image is shown.' : null)
    return text === null ? [] : [two ? `${'AB'[i]}: ${text}` : text]
  })
}

/** The mouse let go of the scrub bar: in the full size view the arrow keys move between the cells again. Who came to the bar with
 *  the keyboard keeps them there. */
export function leaveScrubBar(bar: { closest: (selector: string) => unknown }): void {
  const dialog = bar.closest('[role="dialog"]') as { focus: (o: { preventScroll: boolean }) => void } | null
  dialog?.focus({ preventScroll: true })
}

/** "0:03.4" */
export function clipTime(seconds: number): string {
  const tenths = Math.max(0, Math.floor((Number.isFinite(seconds) ? seconds : 0) * 10 + 1e-6))
  return `${Math.floor(tenths / 600)}:${String(Math.floor((tenths % 600) / 10)).padStart(2, '0')}.${tenths % 10}`
}

// ---- playing ----

/** The part of a <video> the player uses. */
export interface ClipElement {
  currentTime: number
  readonly duration: number
  readonly paused: boolean
  readonly readyState: number
  loop: boolean
  muted: boolean
  play(): Promise<void>
  pause(): void
}

/** How far two clips may be apart, in seconds, before one is moved. Less than two frames; moving one costs a short stutter. */
export const CLIP_DRIFT = 0.07

/** Where a clip has to be put to be in step with the leading one, or null when it is near enough. A shorter one waits at its
 *  end. Around the start of the loop the two times are far apart but the pictures are not. */
export function stepFix(lead: number, leadDuration: number, time: number, duration: number): number | null {
  const want = Math.min(lead, duration)
  const apart = Math.abs(want - time)
  const round = Math.abs(leadDuration - duration) < CLIP_DRIFT ? Math.min(apart, Math.abs(leadDuration - apart)) : apart
  return round > CLIP_DRIFT ? want : null
}

/** One control for one or two clips. The longest one leads and loops; the other follows it. */
export class ClipPlayer {
  private els: ClipElement[] = []
  constructor(/** The user wants them to play. */ public playing: boolean) {}

  /** The clips once the length of each one is known, else none. */
  private known(): ClipElement[] {
    return this.els.every((e) => e.duration > 0) ? this.els : []
  }

  /** The clips on screen now, and which one is heard (null: none). */
  use(els: ClipElement[], heard: ClipElement | null): void {
    this.els = els
    for (const e of els) e.muted = e !== heard
  }

  seek(time: number): void {
    for (const e of this.known()) e.currentTime = Math.max(0, Math.min(time, e.duration))
  }

  /** Called again and again while clips are on screen: starts and stops them together and keeps them in step. Nothing starts
   *  before every clip can. Returns where they are, or null when that is not known yet. */
  tick(): { time: number; duration: number } | null {
    const els = this.known()
    if (els.length === 0) return null
    const lead = els.reduce((a, b) => (b.duration > a.duration ? b : a))
    // One that was just moved has no picture for a moment. It must not be moved again meanwhile.
    const ready = els.every((e) => e.readyState >= 2)
    for (const e of els) {
      const same = lead.duration - e.duration < CLIP_DRIFT
      e.loop = same
      if (e !== lead && ready) {
        const fix = stepFix(lead.currentTime, lead.duration, e.currentTime, e.duration)
        if (fix !== null) e.currentTime = fix
      }
      // A shorter clip that is over stays at its end until the other starts again. It can get there a moment before the leader
      // does, and play() would then show its first frame.
      const over = !same && lead.currentTime >= e.duration
      if (!this.playing || over) {
        if (!e.paused) e.pause()
      } else if (e.paused && ready && (same || e.currentTime < e.duration - CLIP_DRIFT)) void e.play().catch(() => undefined)
    }
    return { time: lead.currentTime, duration: lead.duration }
  }
}
