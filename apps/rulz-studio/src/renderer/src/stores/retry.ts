import type { Job } from '@shared/types'
import { create } from 'zustand'
import { onlineServerIds } from '../lib/create'
import { retryCard } from '../lib/jobs'
import { useJobs } from './jobs'
import { useServers } from './servers'

/** The jobs whose card is being chosen in the Queue's retry window. */
export interface RetryAsk {
  jobs: Job[]
  /** Why it asks; undefined when the user wanted to choose. */
  why?: string
}

interface RetryState {
  ask: RetryAsk | null
  /** The Retry button: at once on the card the jobs were for, or the window when that is not possible. */
  start: (jobs: Job[]) => Promise<void>
  /** "Retry on another card": the window. */
  choose: (jobs: Job[]) => void
  close: () => void
}

export const useRetry = create<RetryState>()((set) => ({
  ask: null,
  start: async (jobs) => {
    const { servers, statuses } = useServers.getState()
    const card = retryCard(jobs, onlineServerIds(servers, statuses))
    if (card.ask) set({ ask: { jobs, why: card.why } })
    else await useJobs.getState().retry(jobs.map((j) => j.id), card.gpu)
  },
  choose: (jobs) => set({ ask: { jobs } }),
  close: () => set({ ask: null })
}))
