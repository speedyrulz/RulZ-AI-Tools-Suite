import { applyJobsChange, withNotices, type JobsChange } from '@shared/jobsFeed'
import type { GpuChoice, Job, PreviewFrame } from '@shared/types'
import { create } from 'zustand'
import { api } from '../lib/api'
import { guard } from '../lib/notify'

interface JobsState {
  jobs: Job[]
  /** Latest preview frame per job id. */
  previews: Record<string, string>
  /** Jobs whose retry was asked for: from the click until the list has the new ones, or until it was refused. */
  retrying: Record<string, true>
  load: () => Promise<void>
  setJobs: (jobs: Job[]) => void
  /** A notice of the main process. Jobs it does not name keep their object, so their rows are not looked at again. */
  applyChange: (change: JobsChange) => void
  setPreview: (frame: PreviewFrame) => void
  cancel: (jobId: string) => Promise<void>
  cancelBatch: (batchId: string) => Promise<void>
  cancelAll: () => Promise<void>
  /** True when the jobs were queued again. A second call for the same job does nothing. */
  retry: (jobIds: string[], gpu: GpuChoice) => Promise<boolean>
  /** True when ComfyUI took the request. */
  freeMemory: (jobId: string) => Promise<boolean>
  clearFinished: () => Promise<void>
}

const marks = (ids: string[]): Record<string, true> => Object.fromEntries(ids.map((id) => [id, true as const]))

/** For each full list that is being read: the notices that came meanwhile. */
const reads = new Set<JobsChange[]>()

export const useJobs = create<JobsState>()((set, get) => ({
  jobs: [],
  previews: {},
  retrying: {},
  load: async () => {
    const came: JobsChange[] = []
    reads.add(came)
    const jobs = await guard(() => api().queue.list())
    reads.delete(came)
    if (jobs) get().setJobs(withNotices(jobs, came))
  },
  applyChange: (change) => {
    for (const came of reads) came.push(change)
    const jobs = applyJobsChange(get().jobs, change)
    if (jobs) get().setJobs(jobs)
    else if (reads.size === 0) void get().load()
  },
  setJobs: (jobs) =>
    set((s) => {
      // Forget previews of jobs that are gone or finished (the final picture replaces the preview).
      const live = new Set(jobs.filter((j) => j.state !== 'done' && j.state !== 'failed' && j.state !== 'cancelled').map((j) => j.id))
      const previews: Record<string, string> = {}
      let changed = false
      for (const [id, url] of Object.entries(s.previews)) {
        if (live.has(id)) previews[id] = url
        else changed = true
      }
      return { jobs, previews: changed ? previews : s.previews }
    }),
  setPreview: (frame) => set((s) => ({ previews: { ...s.previews, [frame.jobId]: frame.dataUrl } })),
  cancel: async (jobId) => {
    await guard(() => api().queue.cancel(jobId))
  },
  cancelBatch: async (batchId) => {
    await guard(() => api().queue.cancelBatch(batchId))
  },
  cancelAll: async () => {
    await guard(() => api().queue.cancelAll())
  },
  retry: async (jobIds, gpu) => {
    if (jobIds.length === 0 || jobIds.some((id) => get().retrying[id])) return false
    set((s) => ({ retrying: { ...s.retrying, ...marks(jobIds) } }))
    const done = await guard(() => api().queue.retry({ jobIds, gpu }))
    if (done) await get().load() // the new jobs are shown before the button of the old ones could be pressed again
    set((s) => ({ retrying: marks(Object.keys(s.retrying).filter((id) => !jobIds.includes(id))) }))
    return !!done
  },
  freeMemory: async (jobId) => (await guard(async () => (await api().queue.freeMemory(jobId), true))) === true,
  clearFinished: async () => {
    await guard(() => api().queue.clearFinished())
  }
}))
