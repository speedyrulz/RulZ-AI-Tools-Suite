import type { PhoneJob } from '@shared/phone'
import { isActive } from './jobs'

// "Batch finished" notifications, worked out on the phone from the job list the computer sends (the `jobs` event and
// phone.jobs). Kept free of the phone's plugins so it can be tested.
//
// What is kept per computer (in Preferences): the batches that had unfinished jobs when the list was last seen
// (`open`), the batches already dealt with (`notified`, so nothing repeats after a restart), and the newest job time
// seen (`stamp`, the computer's own clock). With these, a list read after the phone slept tells which batches finished
// since: those that were open, and those that started and finished entirely while the phone was away (their times
// are newer than `stamp`).

export interface SeenState {
  stamp: number
  open: string[]
  notified: string[]
}

export const MAX_NOTIFIED = 400

export interface BatchInfo {
  batchId: string
  total: number
  done: number
  failed: number
  cancelled: number
  active: number
  video: boolean
  prompt: string
  error?: string
  /** The newest time of any job of the batch (finished, else started, else created). */
  lastStamp: number
}

const stampOf = (j: PhoneJob): number => j.finishedAt ?? j.startedAt ?? j.createdAt

/** The batches in a job list. Jobs of a LoRA test started on the computer are left out: that is a grid, not a batch. */
export function summarizeBatches(jobs: PhoneJob[], isVideoRecipe: (recipeId: string) => boolean): BatchInfo[] {
  const map = new Map<string, BatchInfo>()
  for (const j of jobs) {
    if (j.test) continue
    let b = map.get(j.batchId)
    if (!b) {
      b = { batchId: j.batchId, total: 0, done: 0, failed: 0, cancelled: 0, active: 0, video: isVideoRecipe(j.recipeId), prompt: j.prompt, lastStamp: 0 }
      map.set(j.batchId, b)
    }
    b.total++
    b.lastStamp = Math.max(b.lastStamp, stampOf(j))
    if (isActive(j)) b.active++
    else if (j.state === 'done') b.done++
    else if (j.state === 'failed') {
      b.failed++
      b.error ??= j.error
    } else b.cancelled++
  }
  return [...map.values()]
}

export interface BatchAlert {
  /** Android notification id: from the computer and the batch (see alertId), so batches do not replace each other. */
  id: number
  batchId: string
  title: string
  body: string
}

const ALERT_BASE = 1000
const ALERT_RANGE = 1_000_000

/**
 * A stable Android notification id for a batch on a computer: 1000 to 1,000,999. The same batch always gets the same id
 * (a second announcement replaces the first), and two batches only share one by a 1-in-a-million chance.
 */
export function alertId(computerId: string, batchId: string): number {
  const key = `${computerId}\u0000${batchId}`
  // FNV-1a over the UTF-16 units.
  let h = 0x811c9dc5
  for (let i = 0; i < key.length; i++) h = Math.imul(h ^ key.charCodeAt(i), 0x01000193) >>> 0
  return ALERT_BASE + (h % ALERT_RANGE)
}

const clip = (s: string, n = 140): string => (s.length > n ? `${s.slice(0, n - 1).trimEnd()}…` : s)

/** The notification for a finished batch; null when nothing was made and nothing failed (all cancelled). */
export function alertForBatch(b: BatchInfo, computerId = ''): BatchAlert | null {
  if (b.done === 0 && b.failed === 0) return null
  const noun = b.video ? 'clip' : 'picture'
  const prompt = b.prompt.replace(/\s+/g, ' ').trim()
  const id = alertId(computerId, b.batchId)
  if (b.failed === 0) {
    return { id, batchId: b.batchId, title: `Batch finished: ${b.done} ${noun}${b.done === 1 ? '' : 's'}`, body: clip(prompt || 'Open the app to see it.') }
  }
  const made = b.done > 0 ? `${b.done} ${noun}${b.done === 1 ? '' : 's'} made. ` : ''
  return { id, batchId: b.batchId, title: `Batch finished: ${b.failed} of ${b.total} failed`, body: clip(`${made}${b.error ?? 'Something went wrong on the computer.'}`) }
}

export interface Processed {
  next: SeenState
  alerts: BatchAlert[]
}

export interface ProcessOptions {
  /**
   * This is the first list after a (re)connection (or after the app started). The batches that finished since the
   * computer was last seen are announced even when the app is on screen: the owner did not watch them finish, the phone
   * was asleep, offline or closed. Only batches that finish while the app is connected and on screen stay silent.
   */
  backlog?: boolean
  /** The computer the list is from; goes into the notification ids. */
  computerId?: string
}

/**
 * Compares a job list with what was seen before. `prev` is null the first time a computer is seen: that only sets the
 * baseline (its old batches are not announced). Batches that finished while `appActive` are marked as dealt with
 * without a notification: the owner was looking at the app (unless `opts.backlog`, see there).
 */
export function processJobs(prev: SeenState | null, jobs: PhoneJob[], isVideoRecipe: (recipeId: string) => boolean, appActive: boolean, opts: ProcessOptions = {}): Processed {
  const quiet = appActive && !opts.backlog
  const batches = summarizeBatches(jobs, isVideoRecipe)
  const stamp = batches.reduce((m, b) => Math.max(m, b.lastStamp), prev?.stamp ?? 0)
  const open = batches.filter((b) => b.active > 0).map((b) => b.batchId)
  const finished = batches.filter((b) => b.active === 0)
  if (!prev) return { next: { stamp, open, notified: finished.map((b) => b.batchId).slice(-MAX_NOTIFIED) }, alerts: [] }

  const notified = new Set(prev.notified)
  const wasOpen = new Set(prev.open)
  const alerts: BatchAlert[] = []
  const added: string[] = []
  for (const b of finished) {
    if (notified.has(b.batchId)) continue
    added.push(b.batchId)
    const since = wasOpen.has(b.batchId) || b.lastStamp > prev.stamp
    if (!since || quiet) continue
    const a = alertForBatch(b, opts.computerId)
    if (a) alerts.push(a)
  }
  return { next: { stamp, open, notified: [...prev.notified, ...added].slice(-MAX_NOTIFIED) }, alerts }
}

/** A job list as it arrived: with whether it is the first after a (re)connection, and the computer it came from. */
export interface JobSnapshot {
  jobs: PhoneJob[]
  backlog: boolean
  computerId: string
}

/** A snapshot that replaces an older one waiting keeps the older one's backlog flag (when from the same computer). */
export function mergeSnapshots(older: JobSnapshot, newer: JobSnapshot): JobSnapshot {
  return older.computerId === newer.computerId && older.backlog && !newer.backlog ? { ...newer, backlog: true } : newer
}

export function isSeenState(v: unknown): v is SeenState {
  if (!v || typeof v !== 'object') return false
  const s = v as Record<string, unknown>
  return typeof s.stamp === 'number' && Array.isArray(s.open) && Array.isArray(s.notified)
}
