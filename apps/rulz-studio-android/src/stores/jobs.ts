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

/** Counts every list that comes in (an answer to phone.jobs, a pushed `jobs` event) and every clear: an answer that was
 *  asked for before a newer list arrived is older than it and is dropped. */
let seq = 0
const message = (e: unknown): string => (e instanceof Error ? e.message : String(e))

export const useJobs = create<JobsState>((set, get) => ({
  jobs: [],
  loaded: false,
  error: '',
  refresh: async () => {
    const mine = ++seq
    try {
      const jobs = await link.invoke('phone.jobs')
      if (mine === seq) set({ jobs, loaded: true, error: '' })
    } catch (e) {
      if (mine === seq) set({ error: message(e) })
    }
  },
  set: (jobs) => {
    seq++
    set({ jobs, loaded: true })
  },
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
  clear: () => {
    seq++
    set({ jobs: [], loaded: false, error: '' })
  }
}))

export const anyJobActive = (jobs: PhoneJob[]): boolean => jobs.some(isActive)
