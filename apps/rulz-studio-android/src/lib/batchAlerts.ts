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
  /** Android notification id: a few slots, so several batches can show at once. */
  id: number
  batchId: string
  title: string
  body: string
}

const ALERT_BASE = 200
const ALERT_SLOTS = 20

function slotOf(batchId: string): number {
  let h = 0
  for (let i = 0; i < batchId.length; i++) h = (h * 31 + batchId.charCodeAt(i)) >>> 0
  return ALERT_BASE + (h % ALERT_SLOTS)
}

const clip = (s: string, n = 140): string => (s.length > n ? `${s.slice(0, n - 1).trimEnd()}…` : s)

/** The notification for a finished batch; null when nothing was made and nothing failed (all cancelled). */
export function alertForBatch(b: BatchInfo): BatchAlert | null {
  if (b.done === 0 && b.failed === 0) return null
  const noun = b.video ? 'clip' : 'picture'
  const prompt = b.prompt.replace(/\s+/g, ' ').trim()
  if (b.failed === 0) {
    return { id: slotOf(b.batchId), batchId: b.batchId, title: `Batch finished: ${b.done} ${noun}${b.done === 1 ? '' : 's'}`, body: clip(prompt || 'Open the app to see it.') }
  }
  const made = b.done > 0 ? `${b.done} ${noun}${b.done === 1 ? '' : 's'} made. ` : ''
  return { id: slotOf(b.batchId), batchId: b.batchId, title: `Batch finished: ${b.failed} of ${b.total} failed`, body: clip(`${made}${b.error ?? 'Something went wrong on the computer.'}`) }
}

export interface Processed {
  next: SeenState
  alerts: BatchAlert[]
}

/**
 * Compares a job list with what was seen before. `prev` is null the first time a computer is seen: that only sets the
 * baseline (its old batches are not announced). Batches that finished while `appActive` are marked as dealt with
 * without a notification: the owner was looking at the app.
 */
export function processJobs(prev: SeenState | null, jobs: PhoneJob[], isVideoRecipe: (recipeId: string) => boolean, appActive: boolean): Processed {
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
    if (!since || appActive) continue
    const a = alertForBatch(b)
    if (a) alerts.push(a)
  }
  return { next: { stamp, open, notified: [...prev.notified, ...added].slice(-MAX_NOTIFIED) }, alerts }
}

export function isSeenState(v: unknown): v is SeenState {
  if (!v || typeof v !== 'object') return false
  const s = v as Record<string, unknown>
  return typeof s.stamp === 'number' && Array.isArray(s.open) && Array.isArray(s.notified)
}
