// The engine's own arithmetic, so the window shows exactly what a render will do.
// Same rules as engine/upscaler/refine/{areas,recipes,shots}.py. tests/fixtures/geometry.json checks both sides.
import type { Box, Clock, Project, SizeId } from './types'

export const MIN_SHOT = 17
/** The most frames an HDR render takes (engine/upscaler/job.py). */
export const HDR_LONGEST = 2993
export const MAX_BOXES = 1000
/** The most places of one box, and of all boxes of a project. */
export const MAX_KEYS = 5000
export const MAX_ALL_KEYS = 200_000
export const SIZES: Record<SizeId, { label: string; width: number; height: number }> = {
  fullhd: { label: 'Full HD', width: 1920, height: 1088 },
  '2k': { label: '2K', width: 2048, height: 1152 }
}

/** Python's round(): halves go to the even number. */
export function pyRound(value: number): number {
  const floor = Math.floor(value)
  const rest = value - floor
  if (rest < 0.5) return floor
  if (rest > 0.5) return floor + 1
  return floor % 2 === 0 ? floor : floor + 1
}

const clip = (value: number, low: number, high: number): number => Math.min(Math.max(value, low), high)

export interface Rect {
  x: number
  y: number
  w: number
  h: number
}

/** The 16:9 box inside a w x h picture. size: its width as a share of the picture's width, (cx, cy): its centre. */
export function areaBox(w: number, h: number, cx: number, cy: number, size: number): Rect {
  const evenWidth = Math.floor(w / 2) * 2
  // numpy's clip: the upper limit wins when the picture is narrower than 32
  let boxW = Math.trunc(Math.min(Math.max(pyRound((w * size) / 2) * 2, 32), evenWidth))
  let boxH = pyRound((boxW * 9) / 16 / 2) * 2
  if (boxH > h) {
    boxH = Math.floor(h / 2) * 2
    boxW = Math.floor(Math.trunc((boxH * 16) / 9) / 2) * 2
  }
  return {
    x: Math.trunc(clip(pyRound(cx - boxW / 2), 0, w - boxW)),
    y: Math.trunc(clip(pyRound(cy - boxH / 2), 0, h - boxH)),
    w: boxW,
    h: boxH
  }
}

/** The size asked for: the same number of pixels as the chosen size in the clip's own shape, sides multiples of 64. */
export function renderSize(clipW: number, clipH: number, size: SizeId): { width: number; height: number } {
  const wanted = SIZES[size]
  const aspect = clip(clipW / Math.max(clipH, 1), 0.25, 4)
  const height = Math.sqrt((wanted.width * wanted.height) / aspect)
  return {
    width: Math.max(pyRound((height * aspect) / 64) * 64, 576),
    height: Math.max(pyRound(height / 64) * 64, 576)
  }
}

/** The size the file really gets: WanGP fits the clip into the size asked for and rounds each side to 64 again. */
export function madeSize(clipW: number, clipH: number, size: SizeId): { width: number; height: number } {
  const { width, height } = renderSize(clipW, clipH, size)
  const scale = Math.sqrt((height * width) / (clipH * clipW))
  return { width: pyRound((clipW * scale) / 64) * 64, height: pyRound((clipH * scale) / 64) * 64 }
}

const TAOMATE_SIZES: Record<SizeId, number> = { fullhd: 1920 * 1080, '2k': 2048 * 1152 }

/** The size TaoMate makes (engine/upscaler/refine/taomate.py). It enlarges 2, 3 or 4 times, and the clip is laid at the size that fits that. */
export function taomateSize(clipW: number, clipH: number, size: SizeId): { width: number; height: number; scale: number } {
  const grow = Math.sqrt(TAOMATE_SIZES[size] / Math.max(clipW * clipH, 1))
  const scale = Math.min(4, Math.max(2, Math.ceil(grow - 0.15)))
  const inside = (side: number): number => Math.max(pyRound((side * grow) / scale / 2) * 2, 64)
  return { width: inside(clipW) * scale, height: inside(clipH) * scale, scale }
}

/** Sorted first frames, starting with 0, none closer than MIN_SHOT to the next or to the end. */
export function cleanCuts(cuts: readonly number[], frames: number): number[] {
  const kept = [0]
  for (const cut of [...new Set(cuts.map((c) => Math.trunc(c)))].sort((a, b) => a - b)) {
    const last = kept[kept.length - 1] ?? 0
    if (cut - last >= MIN_SHOT && frames - cut >= MIN_SHOT) kept.push(cut)
  }
  return kept
}

export interface Shot {
  /** First frame. */
  start: number
  /** Frame after the last. */
  end: number
}

export function shotsOf(cuts: readonly number[], frames: number): Shot[] {
  return cuts.map((start, index) => ({ start, end: cuts[index + 1] ?? frames }))
}

/** What `counted` says does not matter here. */
export type Times = Pick<Clock, 'frames' | 'fps' | 'start'>

export const clockOf = ({ frames, fps, start, counted }: Clock): Clock => ({ frames, fps, start, counted })

const sameSpeed = (a: Times, b: Times): boolean => a.fps === b.fps && a.start === b.start
export const sameClock = (a: Times, b: Times): boolean => sameSpeed(a, b) && a.frames === b.frames

/** The frame of another clock that shows what this frame shows. The first one stays the first one. */
export function frameIn(from: Times, to: Times, frame: number): number {
  if (frame <= 0) return 0
  const there = sameSpeed(from, to) || !(from.fps > 0 && to.fps > 0) ? frame : Math.floor((from.start + (frame + 0.5) / from.fps - to.start) * to.fps)
  return clip(there, 0, Math.max(to.frames - 1, 0))
}

/** The index of the last number that is not above this one, in a sorted list; else 0. */
function lastUpTo(sorted: readonly number[], value: number): number {
  let [low, high] = [0, sorted.length - 1]
  while (low < high) {
    const middle = Math.ceil((low + high) / 2)
    if ((sorted[middle] as number) <= value) low = middle
    else high = middle - 1
  }
  return low
}

/** The same cuts, boxes and photos by another clock: every one stays at the picture it was made on, and in its shot. */
export function retime<T extends Pick<Project, 'cuts' | 'skipped' | 'boxes'> & Partial<Pick<Project, 'taomate'>>>(project: T, from: Times, to: Times): T {
  if (sameClock(from, to)) return project
  const rate = to.fps / from.fps
  const cutIn = (cut: number): number =>
    cut <= 0 || sameSpeed(from, to) || !(from.fps > 0 && to.fps > 0) ? cut : Math.max(0, Math.floor(cut * rate + (from.start - to.start) * to.fps + 0.5 * Math.min(rate, 1)))
  const old = project.cuts ?? [0]
  const moved = old.map(cutIn)
  const keyIn = (frame: number): number => {
    const shot = lastUpTo(old, frame)
    return Math.max(0, Math.min(Math.max(frameIn(from, to, frame), moved[shot] ?? 0), (moved[shot + 1] ?? to.frames) - 1, to.frames - 1))
  }
  const cuts = project.cuts && cleanCuts(moved, to.frames)
  const starts = new Set(cuts)
  return {
    ...project,
    cuts,
    skipped: project.skipped.map(cutIn).filter((s) => starts.has(s)),
    boxes: project.boxes.map((b) => ({ ...b, keys: Object.fromEntries(keyFrames(b).map((f) => [String(keyIn(f)), b.keys[String(f)] as [number, number]])) })),
    ...(project.taomate && { taomate: { ...project.taomate, photos: project.taomate.photos.map((p) => ({ ...p, shot: p.shot === null ? null : cutIn(p.shot) })) } })
  }
}

export const keyFrames = (box: Pick<Box, 'keys'>): number[] =>
  Object.keys(box.keys)
    .map(Number)
    .sort((a, b) => a - b)

/** The shot a box belongs to: the one that holds its first key. */
export function shotOfBox(box: Pick<Box, 'keys'>, shots: readonly Shot[]): number {
  const first = keyFrames(box)[0] ?? 0
  const index = shots.findIndex((shot) => first >= shot.start && first < shot.end)
  return index < 0 ? 0 : index
}

/** Where the box's centre is on a frame: its keys inside the shot, joined by straight glides, held outside them. */
export function centreAt(box: Pick<Box, 'keys' | 'moves'>, frame: number, shot: Shot): [number, number] {
  const all = keyFrames(box)
  const inside = all.filter((f) => f >= shot.start && f < shot.end)
  const frames = inside.length > 0 ? inside : all.slice(0, 1)
  const at = (f: number): [number, number] => box.keys[String(f)] ?? [0, 0]
  const first = frames[0] ?? 0
  const last = frames[frames.length - 1] ?? first
  if (!box.moves || frames.length === 1 || frame <= first) return at(first)
  if (frame >= last) return at(last)
  const later = frames.findIndex((f) => f >= frame)
  const a = frames[later - 1] ?? first
  const b = frames[later] ?? last
  const share = (frame - a) / (b - a)
  const [ax, ay] = at(a)
  const [bx, by] = at(b)
  return [ax + (bx - ax) * share, ay + (by - ay) * share]
}
