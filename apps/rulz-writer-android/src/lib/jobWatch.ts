import type { AdventureJob } from '@shared/adventure'
import type { GuidedJob, GuidedPlanJob } from '@shared/guided'
import type { GuidedSceneJob } from '@shared/guidedScene'
import type { WritingJob } from '@shared/phone'
import { sameFolder } from './guidedPlan'

// Jobs of every kind the computer runs for this phone, seen as one list: which one keeps the phone awake and which
// one is worth a notification. Kept free of the phone's plugins and the stores, so it can be tested.

export type WatchJob =
  | { kind: 'writing'; job: WritingJob }
  | { kind: 'adventure'; job: AdventureJob }
  | { kind: 'plan'; job: GuidedPlanJob }
  | { kind: 'scene'; job: GuidedSceneJob }
  /** The short wizard help: keeps the phone awake, never notifies. */
  | { kind: 'assist'; job: GuidedJob }

/** gone: the computer no longer knows the job, so how it ended can't be told. */
export type WatchStatus = 'running' | 'done' | 'stopped' | 'error' | 'gone'

export type Watched = WatchJob & {
  /** The computer it runs on. */
  computer: string | null
  status: WatchStatus
  /** Adventure jobs: started on this phone. */
  own: boolean
  /** A job of the chapter check, which says one summary for the whole run instead. */
  silent: boolean
  /** The computer refused to list it after a reconnect: it doesn't keep the phone awake until it is heard of again. */
  unsure: boolean
  /** A Guided job whose project was left since it was last heard of. */
  left: boolean
  /** Ended, and another job is to follow (a chain): nothing is said yet. */
  held: boolean
}

export const statusOf = (w: WatchJob): WatchStatus =>
  w.job.status === 'done' || w.job.status === 'stopped' || w.job.status === 'error' ? w.job.status : 'running'

export const isGuided = (w: WatchJob): boolean => w.kind === 'plan' || w.kind === 'scene' || w.kind === 'assist'

/**
 * Whether a job keeps the phone awake (and the reconnecting quick). `openFolder`: the project that is open on the
 * computer; a Guided job of any other project is never heard of again, so it doesn't count.
 */
export function keepsAwake(w: Watched, computer: string | null, openFolder: string | null): boolean {
  if ((w.status !== 'running' && !w.held) || w.unsure || w.computer !== computer) return false
  if (w.kind === 'adventure') return w.own
  if (w.kind === 'writing') return true
  return openFolder !== null && sameFolder(openFolder, w.job.folder)
}

/** Whether the end of a job is worth telling. */
export function worthTelling(w: Watched): boolean {
  if (w.status === 'running' || w.status === 'stopped' || w.silent || w.kind === 'assist') return false
  return w.kind !== 'adventure' || w.own
}

// ---- What this phone started -------------------------------------------------------------------------------------

/**
 * Adventure events go to every screen, so only the answer to a start says that a job is this phone's. The adventure
 * store says it here.
 */
let started: ((job: AdventureJob) => void) | null = null
export function noteAdventureStarted(job: AdventureJob): void {
  started?.(job)
}
export function onAdventureStarted(fn: (job: AdventureJob) => void): void {
  started = fn
}
