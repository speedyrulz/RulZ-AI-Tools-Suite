// Finished clips made bigger and sharper by RulZ Video Upscaler, another app of the suite on this PC. Window only: none of
// this is open to the phone.
//
// How it works (src/main/clipUpscale/*):
// - Render talks to the running upscaler over its named pipe (apps/rulz-video-upscaler/docs/commands.md) and starts it
//   minimized when it does not run. It agrees to no license and downloads no model: the person does that in the upscaler.
// - One clip at a time, oldest first. A clip begins once no ComfyUI server of this PC has had anything to do for
//   IDLE_BEFORE_MS, from any program. Render then sends nothing to the servers of this PC until the clip is done, and asks
//   them to unload their models first. Rented cards and other computers go on meanwhile.
// - The result is copied into the library as a clip of its own: same settings and family as the original, `sourceItemId` is
//   the original, `upscaled` says how it was made.
import type { ClipUpscaleHow } from './types'

/** Said where a clip has been upscaled already. */
export const ALREADY_UPSCALED = 'This clip was upscaled already. Open its original to upscale that one again.'
/** At most this many clips may wait or run. */
export const CLIP_UPSCALE_MAX = 200
export const IDLE_BEFORE_MS = 10_000

export const DEFAULT_HOW: ClipUpscaleHow = { size: 'fullhd', speed: 'fast' }

export interface ClipUpscaleSettings extends ClipUpscaleHow {
  /** Every clip the Video page makes from now on is upscaled by itself. Off by default. Not for clips of workflows. */
  auto: boolean
}

export type ClipUpscaleState = 'waiting' | 'running' | 'done' | 'failed' | 'cancelled'

export interface ClipUpscale {
  id: string
  /** The clip in the library. */
  itemId: string
  /** Its prompt, shortened, for the list ('' when there is none). */
  title: string
  how: ClipUpscaleHow
  state: ClipUpscaleState
  /** Began by itself (settings.auto), not by a click. */
  auto: boolean
  addedAt: number
  startedAt?: number
  finishedAt?: number
  /** waiting: what it waits for. running: what the upscaler is doing. One plain sentence or phrase. */
  doing?: string
  /** running: 0..1. */
  progress?: number
  /** running: seconds that are left, when known. */
  left?: number
  /** failed: one plain sentence. */
  error?: string
  /** done: the new clip in the library. */
  resultId?: string
}

/** Whether RulZ Video Upscaler can be used. */
export type UpscalerState = { ok: true } | { ok: false; reason: string }

export interface ClipUpscaleApi {
  /** Looks whether the upscaler is installed and new enough. Starts nothing. */
  state(): Promise<UpscalerState>
  list(): Promise<ClipUpscale[]> // newest first
  /** Adds clips, in this order. A clip that waits or runs already is left out. Throws a plain sentence when the upscaler is missing, an item is
   *  no clip or was upscaled already, or there are too many. Returns how many were added. */
  add(itemIds: string[], how: ClipUpscaleHow): Promise<{ added: number }>
  /** Ends one that waits or runs. What the upscaler finished of it is kept there, so a second try goes on from that. */
  cancel(id: string): Promise<void>
  /** Puts a failed or cancelled one back to waiting. */
  retry(id: string): Promise<void>
  /** Removes done, failed and cancelled ones from the list. */
  clearFinished(): Promise<void>
  getSettings(): Promise<ClipUpscaleSettings>
  setSettings(settings: ClipUpscaleSettings): Promise<ClipUpscaleSettings>
}
