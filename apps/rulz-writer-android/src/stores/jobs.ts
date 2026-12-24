import { toast } from 'sonner'
import { create } from 'zustand'
import type { WritingJob, WritingRunRequest } from '@shared/phone'
import type { RunMemo } from '../lib/accept'
import { errorMessage } from '../lib/format'
import { isRunning, jobsOf, reduceJobs, type JobMap } from '../lib/jobs'
import { loadPref, savePref } from '../lib/native'
import { link } from '../lib/remote'
import { isProseAction } from '../lib/runs'
import { useResultPicks } from './resultPicks'

// Writing jobs run on the computer. This keeps the phone's view of them: events update it, and a reconnect or
// opening a project asks the computer for everything it still holds. For prose jobs the phone also remembers
// the text it sent, so Accept can tell whether the buffer is still what the result was written for.

/** `folder` is missing in memos saved by older versions of the app. */
type StoredMemo = RunMemo & { at: number; folder?: string }
const MEMO_DAYS = 7
/** A memo of a job the computer no longer lists is dropped once it is this old. */
const GONE_MEMO_MS = 86_400_000

const isMemo = (m: unknown): boolean => {
  const v = m as Partial<StoredMemo> | null
  return !!v && typeof v === 'object' && typeof v.text === 'string' && typeof v.baseHash === 'string' && typeof v.at === 'number'
}

/** The usable part of the stored memos, and whether all of them were. */
function sanitizeMemos(value: unknown): { value: Record<string, StoredMemo>; sound: boolean } {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return { value: {}, sound: false }
  const good = Object.entries(value).filter(([, m]) => isMemo(m))
  return { value: Object.fromEntries(good), sound: good.length === Object.keys(value).length }
}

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
  /** The stored memos were read. While they can't be, nothing is written: that would replace them with the new ones only. */
  let known = false
  let reading: Promise<void> | null = null
  let writing: Promise<unknown> = Promise.resolve()

  const readMemos = async (): Promise<void> => {
    let failed = false
    const stored = await loadPref<Record<string, StoredMemo>>('runMemos', {}, (why) => void (failed ||= why === 'failed'), sanitizeMemos)
    if (failed) return
    known = true
    const cutoff = Date.now() - MEMO_DAYS * 86_400_000
    // What came or went before they could be read is newer.
    set((s) => ({ memos: { ...Object.fromEntries(Object.entries(stored).filter(([id, m]) => m.at > cutoff && !s.removedAt[id])), ...s.memos } }))
  }
  const memosRead = async (): Promise<void> => {
    if (!known) await (reading ??= readMemos().finally(() => (reading = null)))
  }
  const saveMemos = async (): Promise<void> => {
    if (!known) await memosRead()
    // (Read again, and written then, at the next change.)
    if (!known) return
    // One write at a time, so an older one never lands after a newer one.
    writing = writing.then(() => savePref('runMemos', get().memos))
    await writing
  }

  /**
   * A job of another project that still counts as running, though the computer was restarted: it answers null for a job
   * it does not know, and refuses one of a project that is not open (that one may still run).
   */
  const checkElsewhere = async (folder: string): Promise<void> => {
    const { computerId } = link
    for (const { id } of Object.values(get().jobs).filter((j) => j.folder !== folder && isRunning(j))) {
      const asked = Date.now()
      const job = await link.invoke('writing:job', id).catch(() => undefined)
      if (link.computerId !== computerId) return
      if (job === null && (get().receivedAt[id] ?? 0) <= asked) set((s) => ({ jobs: reduceJobs(s.jobs, { type: 'remove', id }) }))
      else if (job) set((s) => (s.jobs[id] ? { jobs: reduceJobs(s.jobs, { type: 'update', job }) } : s))
    }
  }

  return {
    jobs: {},
    memos: {},
    receivedAt: {},
    removedAt: {},

    init: async () => {
      // Before anything is read: a job that ends meanwhile must not be missed.
      link.on('writing:job', (job) => set((s) => ({ jobs: reduceJobs(s.jobs, { type: 'update', job }), receivedAt: { ...s.receivedAt, [job.id]: Date.now() } })))
      await memosRead()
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
          void saveMemos()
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
        void saveMemos()
      }
      // The owner is done with it, so what was chosen from it goes too.
      useResultPicks.getState().drop(id)
      try {
        await link.invoke('writing:dismiss', id)
      } catch {
        // If the computer didn't hear it, the job comes back with the next listing and can be dismissed again.
      }
    },

    refresh: async (folder) => {
      const startedAt = Date.now()
      const { computerId } = link
      try {
        // (Tried again here when it failed before: without them a result can only be taken as a whole.)
        void memosRead()
        const jobs = await link.invoke('writing:jobs', folder)
        set((s) => ({ jobs: reduceJobs(s.jobs, { type: 'load', folder, jobs, startedAt, receivedAt: s.receivedAt, removedAt: s.removedAt }) }))
        // The text a job was sent with is only useful while the computer still holds the job.
        const listed = new Set(jobs.map((j) => j.id))
        const old = Date.now() - GONE_MEMO_MS
        const stale = Object.entries(get().memos).filter(([id, m]) => m.folder === folder && !listed.has(id) && !get().jobs[id] && m.at < old)
        if (stale.length) {
          set((s) => ({ memos: Object.fromEntries(Object.entries(s.memos).filter(([id]) => !stale.some(([sid]) => sid === id))) }))
          void saveMemos()
        }
        // Choices made from a job this computer has forgotten. (A job that reached the phone after the listing was asked
        // for is in `jobs` still.)
        if (link.computerId === computerId) void useResultPicks.getState().listed(computerId ?? '', folder, (id) => listed.has(id) || !!get().jobs[id])
        if (link.computerId === computerId) void checkElsewhere(folder)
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
