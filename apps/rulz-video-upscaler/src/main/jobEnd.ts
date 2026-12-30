// What the app leaves when a render ends: a Windows notification when nobody is looking, and a note for the launcher
// (docs/job-notes-contract.md in the suite).
import type { Job } from '@shared/types'
import { jobKey, MIN_SECONDS, type JobNote } from './rulzEvents'

const APP = 'rulz-video-upscaler'

/** null for a render the person stopped. */
export function noteFor(job: Job, at: number): JobNote | null {
  if (job.state !== 'done' && job.state !== 'error') return null
  return { app: APP, result: job.state === 'done' ? 'done' : 'failed', title: job.sourceName, key: jobKey(APP, job.id), where: 'pc', at, seconds: job.elapsed }
}

/** null when it was a short render, or the person looks at the window. */
export function notificationFor(job: Job, inFront: boolean): { title: string; body: string } | null {
  if (inFront || job.elapsed < MIN_SECONDS) return null
  if (job.state === 'done') return { title: 'The render is finished', body: job.sourceName }
  return job.state === 'error' ? { title: 'The render failed', body: `${job.sourceName}. Open the app to see why.` } : null
}
