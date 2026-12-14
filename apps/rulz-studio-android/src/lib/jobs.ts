import type { JobState } from '@shared/types'
import type { PhoneJob } from '@shared/phone'

// Pure logic of the Queue tab (from Studio's lib/jobs.ts, for the phone's PhoneJob).

export const ACTIVE_STATES: JobState[] = ['waiting', 'queued', 'running', 'collecting']

export function isActive(job: Pick<PhoneJob, 'state'>): boolean {
  return ACTIVE_STATES.includes(job.state)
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
  jobs: PhoneJob[]
  createdAt: number
  active: number
  done: number
  failed: number
  cancelled: number
}

/** Jobs grouped by batch, newest batch first; jobs of a batch in their order. */
export function groupBatches(jobs: PhoneJob[]): BatchGroup[] {
  const map = new Map<string, BatchGroup>()
  for (const j of jobs) {
    let g = map.get(j.batchId)
    if (!g) {
      g = { batchId: j.batchId, jobs: [], createdAt: j.createdAt, active: 0, done: 0, failed: 0, cancelled: 0 }
      map.set(j.batchId, g)
    }
    g.jobs.push(j)
    g.createdAt = Math.max(g.createdAt, j.createdAt)
    if (isActive(j)) g.active++
    else if (j.state === 'done') g.done++
    else if (j.state === 'failed') g.failed++
    else g.cancelled++
  }
  const groups = [...map.values()]
  for (const g of groups) g.jobs.sort((a, b) => a.index - b.index)
  return groups.sort((a, b) => b.createdAt - a.createdAt || (a.batchId < b.batchId ? 1 : -1))
}

/** 0..1 of the job's own progress; 1 when done. */
export function jobFraction(job: PhoneJob): number {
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

/** The line under a running job's bar. */
export function progressLine(job: PhoneJob): string {
  if (job.state === 'collecting') return 'Saving'
  if (job.state !== 'running') return job.waitReason ?? ''
  if (job.decoding) return 'Decoding'
  if (job.progress && job.progress.max > 0) return `Step ${job.progress.value} of ${job.progress.max}`
  return 'Starting'
}

export function activeCount(jobs: PhoneJob[]): number {
  return jobs.filter(isActive).length
}
