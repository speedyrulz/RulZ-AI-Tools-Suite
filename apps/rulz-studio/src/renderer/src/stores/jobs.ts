import type { Job, PreviewFrame } from '@shared/types'
import { create } from 'zustand'
import { api } from '../lib/api'
import { guard } from '../lib/notify'

interface JobsState {
  jobs: Job[]
  /** Latest preview frame per job id. */
  previews: Record<string, string>
  load: () => Promise<void>
  setJobs: (jobs: Job[]) => void
  setPreview: (frame: PreviewFrame) => void
  cancel: (jobId: string) => Promise<void>
  cancelBatch: (batchId: string) => Promise<void>
  cancelAll: () => Promise<void>
  clearFinished: () => Promise<void>
}

export const useJobs = create<JobsState>()((set) => ({
  jobs: [],
  previews: {},
  load: async () => {
    const jobs = await guard(() => api().queue.list())
    if (jobs) set({ jobs })
  },
  setJobs: (jobs) =>
    set((s) => {
      // Forget previews of jobs that are gone.
      const ids = new Set(jobs.map((j) => j.id))
      const previews: Record<string, string> = {}
      for (const [id, url] of Object.entries(s.previews)) if (ids.has(id)) previews[id] = url
      return { jobs, previews }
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
  clearFinished: async () => {
    await guard(() => api().queue.clearFinished())
  }
}))
