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

/** The recipe tasks that make a video. */
export type VideoTask = 'text-to-video' | 'reference-to-video'
export const VIDEO_TASKS: VideoTask[] = ['text-to-video', 'reference-to-video']

export function isVideoTask(task: string | undefined): task is VideoTask {
  return task === 'text-to-video' || task === 'reference-to-video'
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
