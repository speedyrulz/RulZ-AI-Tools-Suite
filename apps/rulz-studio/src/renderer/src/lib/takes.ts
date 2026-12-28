import type { WindowItem } from '@shared/ipc'
import type { Job } from '@shared/types'
import { MAX_SEED } from '@shared/types'
import { randomSeed } from './create'
import { isActive } from './jobs'

// Pure logic of video takes: several clips of the same settings with different seeds, shown side by side.

export const CLIPS_MAX = 8

/** A whole number from 1 to CLIPS_MAX. */
export function clampClips(n: number): number {
  return Math.min(CLIPS_MAX, Math.max(1, Math.round(n) || 1))
}

/**
 * One seed per clip. The window picks them: the queue's own seed modes would give every clip the same one.
 * `random`: each its own, never twice. Otherwise they count up from `first`, going on at 0 after MAX_SEED.
 */
export function takeSeeds(mode: 'random' | 'count', first: number, n: number, rng: () => number = Math.random): number[] {
  const out = [first]
  const used = new Set(out)
  for (let i = 1; i < n; i++) {
    let seed: number
    // BigInt: first + i can pass Number.MAX_SAFE_INTEGER, and a double would round it
    if (mode === 'count') seed = Number((BigInt(first) + BigInt(i)) % (BigInt(MAX_SEED) + 1n))
    else {
      seed = randomSeed(rng)
      while (used.has(seed)) seed = seed >= MAX_SEED ? 0 : seed + 1
    }
    used.add(seed)
    out.push(seed)
  }
  return out
}

/** What tells one clip of a batch from the others: its prompt for the helper's variations, else its seed. */
export function takeLabel(values: { seed?: string | number; prompt?: string | number }, byPrompt: boolean): string {
  if (byPrompt) return String(values.prompt ?? '')
  return `Seed ${values.seed ?? 'unknown'}`
}

export type Take =
  | { kind: 'clip'; key: string; label: string; item: WindowItem }
  | { kind: 'failed'; key: string; label: string; state: 'failed' | 'cancelled'; reason: string }

/**
 * The strip of a batch: every clip of it that is in the library, and every job of it that will not make one.
 * A finished job whose clip is not in the library is left out: it was deleted (or is being filed right now).
 */
export function batchTakes(jobs: Job[], clips: WindowItem[], batchId: string, byPrompt: boolean): Take[] {
  const mine = jobs.filter((j) => j.batchId === batchId)
  const indexOf = new Map(mine.map((j) => [j.id, j.index]))
  const takes: { order: number; at: number; take: Take }[] = []
  for (const item of clips) {
    if (item.batchId !== batchId || item.kind !== 'video') continue
    takes.push({ order: indexOf.get(item.jobId) ?? Number.MAX_SAFE_INTEGER, at: item.createdAt, take: { kind: 'clip', key: item.id, label: takeLabel(item.settings.values, byPrompt), item } })
  }
  for (const j of mine) {
    if (j.state !== 'failed' && j.state !== 'cancelled') continue
    const reason = j.error ?? (j.state === 'cancelled' ? 'It was cancelled.' : 'No reason was given.')
    takes.push({ order: j.index, at: j.createdAt, take: { kind: 'failed', key: j.id, label: takeLabel(j.settings.values, byPrompt), state: j.state, reason } })
  }
  return takes.sort((a, b) => a.order - b.order || a.at - b.at).map((t) => t.take)
}

/** True while a clip of the batch can still arrive. */
export function batchRendering(jobs: Job[], batchId: string): boolean {
  return jobs.some((j) => j.batchId === batchId && isActive(j))
}

export interface TimeKey {
  recipeId: string
  variantId: string
  length: number
  width: number
  height: number
  serverId: string
}

/** The middle render time of the clips made with the same recipe, length and size on the same card; null when none. */
export function medianSeconds(items: WindowItem[], key: TimeKey): number | null {
  const times = items
    .filter(
      (i) =>
        i.kind === 'video' &&
        i.server.id === key.serverId &&
        i.settings.recipeId === key.recipeId &&
        i.settings.variantId === key.variantId &&
        Number(i.settings.values.length) === key.length &&
        Number(i.settings.values.width) === key.width &&
        Number(i.settings.values.height) === key.height
    )
    .map((i) => i.timings.execS ?? 0)
    .filter((s) => s > 0)
    .sort((a, b) => a - b)
  if (times.length === 0) return null
  const mid = Math.floor(times.length / 2)
  return times.length % 2 ? times[mid] : (times[mid - 1] + times[mid]) / 2
}

export function estimateText(secondsPerClip: number, clips: number): string {
  const total = secondsPerClip * clips
  const time = total < 90 ? `${Math.max(1, Math.round(total))} s` : `${Math.round(total / 60)} min`
  return `About ${time} for ${clips === 1 ? 'the clip' : `${clips} clips`}, going by earlier clips of this length and size on this card.`
}
