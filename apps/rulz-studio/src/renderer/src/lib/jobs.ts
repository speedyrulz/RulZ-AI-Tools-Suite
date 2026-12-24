import type { GpuChoice, Job, JobState } from '@shared/types'
import { isRentalId } from './rental'

// Pure logic of the Queue page.

export const ACTIVE_STATES: JobState[] = ['waiting', 'queued', 'running', 'collecting']

export function isActive(job: Job): boolean {
  return ACTIVE_STATES.includes(job.state)
}

export function isFinished(job: Job): boolean {
  return !isActive(job)
}

export const STATE_LABELS: Record<JobState, string> = {
  waiting: 'Waiting',
  queued: 'Queued',
  running: 'Running',
  collecting: 'Saving',
  done: 'Done',
  failed: 'Failed',
  cancelled: 'Cancelled'
}

export type StateTone = 'neutral' | 'accent' | 'warn' | 'danger' | 'ok'

export function stateTone(state: JobState): StateTone {
  switch (state) {
    case 'waiting':
      return 'warn'
    case 'running':
    case 'collecting':
      return 'accent'
    case 'done':
      return 'ok'
    case 'failed':
      return 'danger'
    default:
      return 'neutral'
  }
}

export interface BatchGroup {
  batchId: string
  jobs: Job[]
  createdAt: number
  active: number
  done: number
  failed: number
}

/** Jobs grouped by batch, newest batch first; jobs of a batch in their order. The list is in the order of sending, and a
 *  retry keeps its place there, so a batch never moves under the pointer because one of its jobs was made anew. */
export function groupBatches(jobs: Job[]): BatchGroup[] {
  const map = new Map<string, BatchGroup>()
  for (const j of jobs) {
    let g = map.get(j.batchId)
    if (!g) {
      g = { batchId: j.batchId, jobs: [], createdAt: j.createdAt, active: 0, done: 0, failed: 0 }
      map.set(j.batchId, g)
    }
    g.jobs.push(j)
    g.createdAt = Math.max(g.createdAt, j.createdAt)
    if (isActive(j)) g.active++
    else if (j.state === 'done') g.done++
    else if (j.state === 'failed') g.failed++
  }
  const groups = [...map.values()]
  for (const g of groups) g.jobs.sort((a, b) => a.index - b.index)
  return groups.reverse()
}

// ---------------------------------------------------------------------------------------------
// Retry
// ---------------------------------------------------------------------------------------------
export function isRetryable(job: Job): boolean {
  return job.state === 'failed' || job.state === 'cancelled'
}

/** What the button of a batch retries: its failed jobs, or the cancelled ones when none failed. A batch of one has the
 *  button of its job. */
export function batchRetry(jobs: Job[]): { label: string; jobs: Job[] } | null {
  if (jobs.length < 2) return null
  const failed = jobs.filter((j) => j.state === 'failed')
  if (failed.length > 0) return { label: 'Retry failed', jobs: failed }
  const cancelled = jobs.filter((j) => j.state === 'cancelled')
  return cancelled.length > 0 ? { label: 'Retry cancelled', jobs: cancelled } : null
}

/** The job was for a rental, or ran on one. */
export function wasOnRental(job: Job): boolean {
  return isRentalId(job.pinnedServerId) || isRentalId(job.serverId)
}

export type RetryCard = { ask: false; gpu: GpuChoice } | { ask: true; why: string }

/** Where a retry goes without a question: the choice the jobs were sent with. A rental costs money and a card that does
 *  not answer would only keep the jobs waiting, so then the user chooses. `online`: the own cards that answer. */
export function retryCard(jobs: Job[], online: string[]): RetryCard {
  const one = jobs.length === 1
  if (jobs.some(wasOnRental)) return { ask: true, why: one ? 'This job was for a rental.' : 'These jobs were for a rental.' }
  const cards = new Set(jobs.map((j) => j.pinnedServerId ?? 'both'))
  if (cards.size !== 1) return { ask: true, why: 'These jobs were for different cards.' }
  const [gpu] = cards
  if (gpu === 'both' || online.includes(gpu)) return { ask: false, gpu }
  return { ask: true, why: `The card ${one ? 'this job was' : 'these jobs were'} for is offline, switched off or gone.` }
}

/** 0..1 of the job's own progress; 1 when done. */
export function jobFraction(job: Job): number {
  if (job.state === 'done') return 1
  const p = job.progress
  if (!p || p.max <= 0) return 0
  return Math.min(1, Math.max(0, p.value / p.max))
}

/** The heading of a batch card: "Batch of 3 pictures", or clips for a video batch. */
export function batchTitle(count: number, video: boolean): string {
  const noun = video ? 'clip' : 'picture'
  return `Batch of ${count} ${noun}${count === 1 ? '' : 's'}`
}

export function jobsOfServer(jobs: Job[], serverId: string): Job[] {
  return jobs.filter((j) => j.serverId === serverId && isActive(j))
}

/** The job to show in the live preview: the running one of the batch, else the last one that ran. */
export function previewJob(jobs: Job[], batchId: string | null): Job | undefined {
  if (!batchId) return undefined
  const mine = jobs.filter((j) => j.batchId === batchId).sort((a, b) => a.index - b.index)
  return (
    mine.find((j) => j.state === 'running' || j.state === 'collecting') ??
    mine.find((j) => j.state === 'queued' || j.state === 'waiting') ??
    [...mine].reverse().find((j) => j.state === 'done' || j.state === 'failed')
  )
}

export function activeCount(jobs: Job[]): number {
  return jobs.filter(isActive).length
}
