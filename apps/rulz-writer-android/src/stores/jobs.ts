import { toast } from 'sonner'
import { create } from 'zustand'
import type { WritingJob, WritingRunRequest } from '@shared/phone'
import type { RunMemo } from '../lib/accept'
import { errorMessage } from '../lib/format'
import { isRunning, jobsOf, reduceJobs, type JobMap } from '../lib/jobs'
import { loadPref, savePref } from '../lib/native'
import { link } from '../lib/remote'
import { isProseAction } from '../lib/runs'

// Writing jobs run on the computer. This keeps the phone's view of them: events update it, and a reconnect or
// opening a project asks the computer for everything it still holds. For prose jobs the phone also remembers
// the text it sent, so Accept can tell whether the buffer is still what the result was written for.

/** `folder` is missing in memos saved by older versions of the app. */
type StoredMemo = RunMemo & { at: number; folder?: string }
const MEMO_DAYS = 7
/** A memo of a job the computer no longer lists is dropped once it is this old. */
const GONE_MEMO_MS = 86_400_000

interface JobsStore {
  jobs: JobMap
  memos: Record<string, StoredMemo>
  /** When each job last reached the phone (event or run answer), and when each was dismissed here. */
  receivedAt: Record<string, number>
  removedAt: Record<string, number>
  init: () => Promise<void>
  /** Starts a job. Returns it, or null when the computer refused (the reason is shown). */
  run: (req: WritingRunRequest) => Promise<WritingJob | null>
  abort: (id: string) => Promise<void>
  dismiss: (id: string) => Promise<void>
  /** Asks the computer for the jobs it holds for a project (after opening it and after a reconnect). */
  /** Resolves true when the computer answered the listing, false when it could not be asked. */
  refresh: (folder: string) => Promise<boolean>
  clear: () => void
}

export const useJobs = create<JobsStore>((set, get) => {
  const saveMemos = (): void => void savePref('runMemos', get().memos)

  return {
    jobs: {},
    memos: {},
    receivedAt: {},
    removedAt: {},

    init: async () => {
      const stored = await loadPref<Record<string, StoredMemo>>('runMemos', {})
      const cutoff = Date.now() - MEMO_DAYS * 86_400_000
      set({ memos: Object.fromEntries(Object.entries(stored).filter(([, m]) => m.at > cutoff)) })
      link.on('writing:job', (job) => set((s) => ({ jobs: reduceJobs(s.jobs, { type: 'update', job }), receivedAt: { ...s.receivedAt, [job.id]: Date.now() } })))
    },

    run: async (req) => {
      try {
        const job = await link.invoke('writing:run', req)
        // Already finished and dismissed (an interview answer adopted from its event) before this answer came: its
        // older "preparing" snapshot must not bring it back as a running job.
        if (get().removedAt[job.id]) return job
        set((s) => ({ jobs: reduceJobs(s.jobs, { type: 'update', job }), receivedAt: { ...s.receivedAt, [job.id]: Date.now() } }))
        // (Only a prose result is put in the text; a check or a summary never looks at what it was made of.)
        if (isProseAction(req.action)) {
          set((s) => ({ memos: { ...s.memos, [job.id]: { text: req.text, baseHash: req.baseHash, at: Date.now(), folder: req.folder } } }))
          saveMemos()
        }
        return job
      } catch (e) {
        toast.error(errorMessage(e))
        return null
      }
    },

    abort: async (id) => {
      try {
        await link.invoke('writing:abort', id)
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },

    dismiss: async (id) => {
      // Gone from the screen at once; the computer forgets it a moment later (or on the next listing).
      set((s) => ({ jobs: reduceJobs(s.jobs, { type: 'remove', id }), removedAt: { ...s.removedAt, [id]: Date.now() } }))
      if (get().memos[id]) {
        set((s) => {
          const memos = { ...s.memos }
          delete memos[id]
          return { memos }
        })
        saveMemos()
      }
      try {
        await link.invoke('writing:dismiss', id)
      } catch {
        // If the computer didn't hear it, the job comes back with the next listing and can be dismissed again.
      }
    },

    refresh: async (folder) => {
      const startedAt = Date.now()
      try {
        const jobs = await link.invoke('writing:jobs', folder)
        set((s) => ({ jobs: reduceJobs(s.jobs, { type: 'load', folder, jobs, startedAt, receivedAt: s.receivedAt, removedAt: s.removedAt }) }))
        // The text a job was sent with is only useful while the computer still holds the job.
        const listed = new Set(jobs.map((j) => j.id))
        const old = Date.now() - GONE_MEMO_MS
        const stale = Object.entries(get().memos).filter(([id, m]) => m.folder === folder && !listed.has(id) && !get().jobs[id] && m.at < old)
        if (stale.length) {
          set((s) => ({ memos: Object.fromEntries(Object.entries(s.memos).filter(([id]) => !stale.some(([sid]) => sid === id))) }))
          saveMemos()
        }
        return true
      } catch {
        // The next reconnect asks again.
        return false
      }
    },

    clear: () => set({ jobs: reduceJobs(get().jobs, { type: 'clear' }) })
  }
})

export function useProjectJobs(folder: string | undefined): WritingJob[] {
  const jobs = useJobs((s) => s.jobs)
  return folder ? jobsOf(jobs, folder) : []
}

export function anyJobRunning(jobs: JobMap): boolean {
  return Object.values(jobs).some(isRunning)
}
