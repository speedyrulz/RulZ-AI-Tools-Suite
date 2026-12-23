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
  /** True when ComfyUI took the request. */
  freeMemory: (jobId: string) => Promise<boolean>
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
  freeMemory: async (jobId) => (await guard(async () => (await api().queue.freeMemory(jobId), true))) === true,
  clearFinished: async () => {
    await guard(() => api().queue.clearFinished())
  }
}))
