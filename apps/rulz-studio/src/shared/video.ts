// Pure helpers of the video recipes (M4), used by the main process and the renderer.
// MiniMax H3 makes video at 24 frames per second, in lengths of 17 k + 5 frames.

/** Frames per second of every clip (the recipes' CreateVideo node says 24). */
export const VIDEO_FPS = 24
/** Shortest and longest clip the recipes take, in frames (every allowed value is 17 k + 5). */
export const VIDEO_MIN_FRAMES = 22
export const VIDEO_MAX_FRAMES = 362
export const VIDEO_FRAME_STEP = 17
/** Default clip: 5 seconds. */
export const VIDEO_DEFAULT_SECONDS = 5
export const VIDEO_DEFAULT_FRAMES = 124
/** Longest clip the Video page offers, seconds. */
export const VIDEO_MAX_SECONDS = 15
export const VIDEO_MIN_SECONDS = 1

/**
 * The frame count for a length in seconds: the official template's rule,
 * `max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17`, then kept inside 22..362.
 * The modulo is the mathematical one (never negative), as in the template's own language.
 */
export function videoFrames(seconds: number): number {
  const a = Number.isFinite(seconds) ? seconds : VIDEO_DEFAULT_SECONDS
  const base = Math.max(5, Math.round(a * VIDEO_FPS))
  const up = (((5 - (base % VIDEO_FRAME_STEP)) % VIDEO_FRAME_STEP) + VIDEO_FRAME_STEP) % VIDEO_FRAME_STEP
  return Math.min(VIDEO_MAX_FRAMES, Math.max(VIDEO_MIN_FRAMES, base + up))
}

/** The length of a clip of `frames` frames, seconds. */
export function framesToSeconds(frames: number): number {
  return frames / VIDEO_FPS
}

// ---- extending a clip -----------------------------------------------------------------------------------------------
// The model sees the last EXTEND_OVERLAP frames of the clip again and goes on from them; those frames are cut from the
// new part, so a render of `length` frames adds length - EXTEND_OVERLAP frames.

/** Frames of the old clip the model sees again. The recipe's graph holds the same number. */
export const EXTEND_OVERLAP = 39
/** Render lengths of an extension, frames (17 k + 5 like every length). */
export const EXTEND_MIN_FRAMES = 56
export const EXTEND_DEFAULT_FRAMES = 141
/** Shortest clip that can be extended, and the longest clip extending may lead to (60 seconds). */
export const EXTEND_MIN_CLIP_FRAMES = 56
export const EXTEND_MAX_TOTAL_FRAMES = 1440

/** Frames of the extended clip. */
export function extendedFrames(clipFrames: number, length: number): number {
  return clipFrames + length - EXTEND_OVERLAP
}

/** The longest render length that keeps the extended clip within the limit; 0 when none does. */
export function extendMaxLength(clipFrames: number): number {
  const room = EXTEND_MAX_TOTAL_FRAMES - clipFrames + EXTEND_OVERLAP
  if (room < EXTEND_MIN_FRAMES) return 0
  const steps = Math.floor((Math.min(VIDEO_MAX_FRAMES, room) - EXTEND_MIN_FRAMES) / VIDEO_FRAME_STEP)
  return EXTEND_MIN_FRAMES + steps * VIDEO_FRAME_STEP
}

/** Why a clip of `clipFrames` cannot be extended by a render of `length` frames, or null when it can. */
export function extendProblem(clipFrames: number, length?: number): string | null {
  if (!Number.isInteger(clipFrames) || clipFrames < EXTEND_MIN_CLIP_FRAMES) return 'This clip is too short to extend: it needs at least 2.3 seconds.'
  const max = extendMaxLength(clipFrames)
  if (max === 0) return 'There is no room left to extend this clip: 60 seconds is the limit.'
  if (length === undefined) return null
  if (!Number.isInteger(length) || length < EXTEND_MIN_FRAMES || length > VIDEO_MAX_FRAMES || (length - EXTEND_MIN_FRAMES) % VIDEO_FRAME_STEP !== 0) return 'That is not a length the model can make.'
  return length > max ? 'The extended clip would be longer than 60 seconds.' : null
}

/** The recipe tasks that make a video. */
export type VideoTask = 'text-to-video' | 'reference-to-video' | 'extend-video'
export const VIDEO_TASKS: VideoTask[] = ['text-to-video', 'reference-to-video', 'extend-video']

export function isVideoTask(task: string | undefined): task is VideoTask {
  return task === 'text-to-video' || task === 'reference-to-video' || task === 'extend-video'
}

/** Whether a GPU name (as /system_stats gives it, cleaned or not) is an RTX 50 series card. */
export function isRtx50(name: string | undefined): boolean {
  return /RTX\s*50/i.test(name ?? '')
}

const VIDEO_EXT = /\.(mp4|webm)$/i
/** Whether a file path or name is a video the library keeps. */
export function isVideoFile(path: string): boolean {
  return VIDEO_EXT.test(path)
}
