import { create } from 'zustand'
import type { PhoneJob } from '@shared/phone'
import { isActive } from '../lib/jobs'
import { link } from '../lib/remote'

// The computer's job list as the phone sees it: read after every (re)connection, then kept current by the `jobs` event
// (at most every half second). Jobs started on the computer are in it too.

interface JobsState {
  jobs: PhoneJob[]
  loaded: boolean
  error: string
  refresh: () => Promise<void>
  set: (jobs: PhoneJob[]) => void
  cancel: (jobId: string) => Promise<string | null>
  cancelBatch: (batchId: string) => Promise<string | null>
  clear: () => void
}

const message = (e: unknown): string => (e instanceof Error ? e.message : String(e))

export const useJobs = create<JobsState>((set, get) => ({
  jobs: [],
  loaded: false,
  error: '',
  refresh: async () => {
    try {
      set({ jobs: await link.invoke('phone.jobs'), loaded: true, error: '' })
    } catch (e) {
      set({ error: message(e) })
    }
  },
  set: (jobs) => set({ jobs, loaded: true }),
  /** Returns a message when the computer refused. */
  cancel: async (jobId) => {
    try {
      await link.invoke('queue.cancel', jobId)
      void get().refresh()
      return null
    } catch (e) {
      return message(e)
    }
  },
  cancelBatch: async (batchId) => {
    try {
      await link.invoke('queue.cancelBatch', batchId)
      void get().refresh()
      return null
    } catch (e) {
      return message(e)
    }
  },
  clear: () => set({ jobs: [], loaded: false, error: '' })
}))

export const anyJobActive = (jobs: PhoneJob[]): boolean => jobs.some(isActive)
