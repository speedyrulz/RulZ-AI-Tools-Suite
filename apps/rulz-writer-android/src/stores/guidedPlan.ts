import { toast } from 'sonner'
import { create } from 'zustand'
import type { GuidedGetResult, GuidedPlanChange, GuidedPlanFile, GuidedPlanJob, GuidedPlanJobRequest, GuidedPlannedChapter, GuidedPlannedScene, GuidedSceneRange } from '@shared/guided'
import {
  applyRequest,
  findProposal,
  isEdited,
  isPlanJobRunning,
  PLAN_UPDATE_MESSAGE,
  planError,
  planUnsupported,
  sameFolder,
  type ProposalEdit
} from '../lib/guidedPlan'
import { link } from '../lib/remote'
import { useProject } from './project'

/** Where a Fix it or Open button wants the chapter guide to go once it is shown. */
export interface GuideIntent {
  chapterId: string | null
  sceneId: string | null
  action: 'planChapters' | 'planScenes' | null
}

interface GuidedPlanStore {
  folder: string | null
  /** False when the computer is too old to plan chapters (guided:get has no plan keys, or a plan channel was refused). */
  supported: boolean
  /** 0.58.0: the computer knows scene ranges (guided:get `sceneRanges`). False = an older computer: no new keys or channel are sent to it. */
  sceneRanges: boolean
  plan: GuidedPlanFile | null
  /** plan.json does not parse: planning, Accept and Reject are off; the outline still works. */
  damaged: string | null
  jobs: Record<string, GuidedPlanJob>
  ownJobs: string[]
  shownJobId: string | null
  lastRequest: GuidedPlanJobRequest | null
  starting: boolean
  /** The author's card edits, per proposal id; the plan keeps the proposal as the model wrote it. */
  edits: Record<string, ProposalEdit>
  /** The proposal whose Accept is on its way. */
  applying: string | null
  /** The computer refused an Accept because the outline changed (per proposal id). */
  conflicts: Record<string, { message: string; canForce: boolean }>
  intent: GuideIntent | null

  reset: () => void
  applyGet: (folder: string, got: GuidedGetResult) => void
  setPlan: (change: GuidedPlanChange) => void
  loadJobs: (jobs: GuidedPlanJob[]) => void
  refreshPlan: () => Promise<void>
  hasEdits: () => boolean
  setIntent: (intent: GuideIntent | null) => void

  start: (req: GuidedPlanJobRequest) => Promise<GuidedPlanJob | null>
  retry: () => Promise<GuidedPlanJob | null>
  abort: () => Promise<void>
  dismissShown: () => void
  job: (job: GuidedPlanJob) => void

  editChapters: (proposalId: string, fn: (list: GuidedPlannedChapter[]) => GuidedPlannedChapter[]) => void
  editScenes: (proposalId: string, fn: (list: GuidedPlannedScene[]) => GuidedPlannedScene[]) => void
  accept: (proposalId: string, force?: boolean) => Promise<boolean>
  reject: (proposalId: string) => Promise<void>
  clearCheck: () => Promise<void>
  /** A chapter's own scene range (null = the story's default again). False when it was not saved (older computer, refusal). */
  setChapterScenes: (chapterId: string, range: GuidedSceneRange | null) => Promise<boolean>
}

const FRESH = {
  folder: null,
  supported: true,
  sceneRanges: false,
  plan: null,
  damaged: null,
  jobs: {},
  ownJobs: [],
  shownJobId: null,
  lastRequest: null,
  starting: false,
  edits: {},
  applying: null,
  conflicts: {},
  intent: null
}

/** A planning job is starting or running (one at a time on this phone; the computer allows one model job at a time). */
export const planBusy = (s: Pick<GuidedPlanStore, 'starting' | 'jobs' | 'ownJobs'>): boolean => s.starting || s.ownJobs.some((id) => s.jobs[id] && isPlanJobRunning(s.jobs[id]))

/** The ids of every proposal in a plan. */
function proposalIds(plan: GuidedPlanFile | null): Set<string> {
  const ids = new Set<string>()
  if (plan?.chapters) ids.add(plan.chapters.id)
  for (const p of plan?.redo ?? []) ids.add(p.id)
  for (const p of plan?.scenes ?? []) ids.add(p.id)
  return ids
}

/** Edits and conflicts of proposals that are no longer in the plan are forgotten. */
function keepKnown<T>(map: Record<string, T>, plan: GuidedPlanFile | null): Record<string, T> {
  const ids = proposalIds(plan)
  return Object.fromEntries(Object.entries(map).filter(([id]) => ids.has(id)))
}

export const useGuidedPlan = create<GuidedPlanStore>((set, get) => {
  const dismissed = new Set<string>()
  let refreshSeq = 0

  const failed = (e: unknown): string => {
    const message = planError(e)
    if (message === PLAN_UPDATE_MESSAGE) set({ supported: false })
    toast.error(message)
    return message
  }

  const mine = (folder: string): boolean => get().folder !== null && sameFolder(get().folder!, folder)

  return {
    ...FRESH,

    reset: () => {
      dismissed.clear()
      set({ ...FRESH })
    },

    applyGet: (folder, got) => {
      const same = get().folder !== null && sameFolder(get().folder!, folder)
      const plan = got.plan ?? null
      set((s) => ({
        ...(same ? {} : { ...FRESH }),
        folder,
        supported: !planUnsupported(got),
        sceneRanges: got.sceneRanges === true,
        plan,
        damaged: got.planDamaged ?? null,
        edits: keepKnown(same ? s.edits : {}, plan),
        conflicts: keepKnown(same ? s.conflicts : {}, plan)
      }))
    },

    setPlan: (change) => {
      if (!mine(change.folder)) return
      set((s) => ({ supported: true, plan: change.plan, damaged: change.damaged, edits: keepKnown(s.edits, change.plan), conflicts: keepKnown(s.conflicts, change.plan) }))
    },

    loadJobs: (jobs) => {
      for (const j of jobs) get().job(j)
    },

    refreshPlan: async () => {
      const folder = get().folder
      if (!folder) return
      const seq = ++refreshSeq
      try {
        const got = await link.invoke('guided:get', folder)
        // A newer reload, or another project, supersedes this answer.
        if (seq === refreshSeq && mine(folder)) get().applyGet(folder, got)
      } catch {
        // The next event or reload brings it.
      }
    },

    hasEdits: () => {
      const { plan, edits } = get()
      return Object.entries(edits).some(([id, edit]) => isEdited(findProposal(plan, id), edit))
    },

    setIntent: (intent) => set({ intent }),

    start: async (req) => {
      if (get().starting || get().ownJobs.some((id) => get().jobs[id] && isPlanJobRunning(get().jobs[id]))) return null
      set({ starting: true, lastRequest: req })
      try {
        const job = await link.invoke('guided:planJob', req)
        if (!mine(req.folder)) return null
        set((s) => ({ ownJobs: [...s.ownJobs, job.id], shownJobId: job.id }))
        get().job(get().jobs[job.id] ?? job)
        return job
      } catch (e) {
        failed(e)
        return null
      } finally {
        set({ starting: false })
      }
    },

    retry: async () => {
      const req = get().lastRequest
      return req ? get().start(req) : null
    },

    abort: async () => {
      const id = get().shownJobId
      if (!id) return
      try {
        await link.invoke('guided:abort', id)
      } catch (e) {
        failed(e)
      }
    },

    dismissShown: () => set({ shownJobId: null }),

    job: (job) => {
      if (!mine(job.folder)) return
      set((s) => ({ jobs: { ...s.jobs, [job.id]: job } }))
      const own = get().ownJobs.includes(job.id)
      if (own && !isPlanJobRunning(job) && !dismissed.has(job.id)) {
        dismissed.add(job.id)
        for (const w of new Set(job.warnings)) toast.warning(w)
        // The proposals (or the check) are in plan.json; the job itself can be forgotten on the computer.
        void get().refreshPlan()
        void link.invoke('guided:dismiss', job.id).catch(() => undefined)
      }
    },

    editChapters: (proposalId, fn) => {
      const proposal = findProposal(get().plan, proposalId)
      if (!proposal || proposal.kind !== 'chapters') return
      const edit = get().edits[proposalId]
      const list = edit?.kind === 'chapters' ? edit.chapters : proposal.chapters
      set((s) => ({ edits: { ...s.edits, [proposalId]: { kind: 'chapters', chapters: fn(list) } } }))
    },

    editScenes: (proposalId, fn) => {
      const proposal = findProposal(get().plan, proposalId)
      if (!proposal || proposal.kind !== 'scenes') return
      const edit = get().edits[proposalId]
      const list = edit?.kind === 'scenes' ? edit.scenes : proposal.scenes
      set((s) => ({ edits: { ...s.edits, [proposalId]: { kind: 'scenes', scenes: fn(list) } } }))
    },

    accept: async (proposalId, force = false) => {
      const folder = get().folder
      const proposal = findProposal(get().plan, proposalId)
      if (!folder || !proposal || get().applying) return false
      const built = applyRequest(folder, proposal, get().edits[proposalId], force)
      if ('problem' in built) {
        toast.error(built.problem)
        return false
      }
      set({ applying: proposalId })
      try {
        const res = await link.invoke('guided:applyProposal', built.request)
        if (!mine(folder)) return false
        if (res.ok) {
          for (const w of new Set(res.warnings)) toast.warning(w)
          toast.success(proposal.kind === 'chapters' ? 'Chapters added.' : proposal.kind === 'redo' ? 'Chapter updated.' : 'Scenes added.')
          set((s) => ({ edits: omit(s.edits, proposalId), conflicts: omit(s.conflicts, proposalId) }))
          await Promise.all([get().refreshPlan(), useProject.getState().reopen()])
          return true
        }
        if (res.reason === 'gone') {
          toast.error('This was already accepted or rejected on another screen. It has been reloaded.')
          await Promise.all([get().refreshPlan(), useProject.getState().reopen()])
          return false
        }
        if (res.reason === 'conflict') {
          set((s) => ({ conflicts: { ...s.conflicts, [proposalId]: { message: res.message, canForce: res.canForce } } }))
          await useProject.getState().reopen()
          return false
        }
        toast.error(res.error)
        return false
      } catch (e) {
        failed(e)
        return false
      } finally {
        set({ applying: null })
      }
    },

    reject: async (proposalId) => {
      const folder = get().folder
      if (!folder) return
      try {
        await link.invoke('guided:dropProposal', folder, proposalId)
        if (!mine(folder)) return
        set((s) => ({ edits: omit(s.edits, proposalId), conflicts: omit(s.conflicts, proposalId) }))
        await get().refreshPlan()
      } catch (e) {
        failed(e)
      }
    },

    setChapterScenes: async (chapterId, range) => {
      const folder = get().folder
      if (!folder || !get().sceneRanges) return false
      try {
        const res = await link.invoke('guided:setChapterScenes', { folder, chapterId, range })
        if (!mine(folder)) return false
        // A newer guided:planChanged may have arrived while this was on its way: an older plan is not installed.
        const have = get().plan
        if (!have || res.plan.rev >= have.rev) get().setPlan({ folder, plan: res.plan, damaged: null })
        return true
      } catch (e) {
        failed(e)
        // The chapter may be gone: read the plan and outline again.
        void get().refreshPlan()
        return false
      }
    },

    clearCheck: async () => {
      const folder = get().folder
      if (!folder) return
      try {
        await link.invoke('guided:clearCheck', folder)
        if (!mine(folder)) return
        const plan = get().plan
        if (plan) set({ plan: { ...plan, check: null } })
        await get().refreshPlan()
      } catch (e) {
        failed(e)
      }
    }
  }
})

function omit<T>(map: Record<string, T>, key: string): Record<string, T> {
  const { [key]: _gone, ...rest } = map
  return rest
}

/** Events from the computer: a plan job moved, or plan.json changed. */
export function listenForGuidedPlanChanges(): void {
  link.on('guided:planJob', (job) => useGuidedPlan.getState().job(job))
  link.on('guided:planChanged', (change) => useGuidedPlan.getState().setPlan(change))
}
