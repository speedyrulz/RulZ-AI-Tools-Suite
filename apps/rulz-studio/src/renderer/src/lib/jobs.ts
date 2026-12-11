import type { Job, JobState } from '@shared/types'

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

/** Jobs grouped by batch, newest batch first; jobs of a batch in their order. */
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
  return groups.sort((a, b) => b.createdAt - a.createdAt || (a.batchId < b.batchId ? 1 : -1))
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
