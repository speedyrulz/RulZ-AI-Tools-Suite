import { toast } from 'sonner'
import { create } from 'zustand'
import type { GuidedActGuide, GuidedGetResult, GuidedPlanChange, GuidedPlanFile, GuidedPlanJob, GuidedPlanJobRequest, GuidedPlannedChapter, GuidedPlannedScene, GuidedSceneRange } from '@shared/guided'
import { GUIDED_ACTS_CANON_UNSUPPORTED_MESSAGE } from '@shared/guided'
import { actProposalOf } from '@shared/guidedPlan'
import {
  actDraftOfProposal,
  actGuideOfDraft,
  actGuideSaveRefusal,
  applyRequest,
  findProposal,
  isActDraftEdited,
  isEdited,
  isPlanJobRunning,
  JOB_GONE_MESSAGE,
  PLAN_UPDATE_MESSAGE,
  planError,
  planUnsupported,
  sameFolder,
  type ActDraft,
  type ProposalEdit
} from '../lib/guidedPlan'
import { link } from '../lib/remote'
import { folderKey, guidedKept, keepGuided, onGuidedRead, type KeptPlan } from './guidedKeep'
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
  /**
   * 0.59.0: the computer knows the Act guide and Canon rules (guided:get `actsCanon`). False = an older computer: the new
   * controls are hidden and `canonRules`, `planActs`, `kind: 'acts'` and `guided:saveActGuide` are never sent to it.
   */
  actsCanon: boolean
  /** 0.61.0: the computer knows the story's Planning model (guided:get `twoModels`). False = an older computer: no picker, `planModelId` is never sent. */
  twoModels: boolean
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
  /** The author's edits of the act suggestion (per proposal id): the list, the split and the counts. */
  actDrafts: Record<string, ActDraft>
  /** The proposal whose Accept is on its way. */
  applying: string | null
  /** The computer refused an Accept because the outline changed (per proposal id). */
  conflicts: Record<string, { message: string; canForce: boolean }>
  intent: GuideIntent | null

  reset: () => void
  /** `mark`: planEventMark() taken when the request was sent; with it, a plan a newer event brought meanwhile is kept. */
  applyGet: (folder: string, got: GuidedGetResult, mark?: number) => void
  /** Counts guided:planChanged events applied; taken before a guided:get is sent. */
  planEventMark: () => number
  setPlan: (change: GuidedPlanChange) => void
  /** The ids of this phone's jobs that run now; taken before guided:planJobs is sent. */
  runningOwn: () => string[]
  /** The computer's jobs. `running`: runningOwn() from when the request was sent; one the computer does not list has ended. */
  loadJobs: (jobs: GuidedPlanJob[], running?: string[]) => void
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

  editActs: (proposalId: string, fn: (draft: ActDraft) => ActDraft) => void
  /** Accept the act suggestion with the author's edits. */
  acceptActs: (proposalId: string) => Promise<boolean>
  /** Save the accepted act guide (`guide` null removes it). `basis` is the guide the screen edited from. */
  saveActGuide: (basis: GuidedActGuide | null, guide: GuidedActGuide | null) => Promise<{ ok: true } | { ok: false; message: string; conflict?: true }>
}

const FRESH = {
  folder: null,
  supported: true,
  sceneRanges: false,
  actsCanon: false,
  twoModels: false,
  plan: null,
  damaged: null,
  jobs: {},
  ownJobs: [],
  shownJobId: null,
  lastRequest: null,
  starting: false,
  edits: {},
  actDrafts: {},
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
  const acts = actProposalOf(plan)
  if (acts) ids.add(acts.id)
  return ids
}

/** Edits and conflicts of proposals that are no longer in the plan are forgotten. */
function keepKnown<T>(map: Record<string, T>, plan: GuidedPlanFile | null): Record<string, T> {
  const ids = proposalIds(plan)
  return Object.fromEntries(Object.entries(map).filter(([id]) => ids.has(id)))
}

/** The computer the edits in the store were made for. */
let typedFor = ''

/** The edits for a plan: the ones on screen, and those kept on the phone from before the app was closed. */
function typedEdits(folder: string, plan: GuidedPlanFile | null, now: KeptPlan): KeptPlan {
  const kept = guidedKept(typedFor).plans[folderKey(folder)]
  return { edits: keepKnown({ ...kept?.edits, ...now.edits }, plan), actDrafts: keepKnown({ ...kept?.actDrafts, ...now.actDrafts }, plan) }
}

export const useGuidedPlan = create<GuidedPlanStore>((set, get) => {
  const dismissed = new Set<string>()
  let refreshSeq = 0
  let planEvents = 0
  // Which request owns `starting` and `applying`: an answer that settles late must not clear the flag of a newer request.
  let startSeq = 0
  let applySeq = 0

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

    planEventMark: () => planEvents,

    applyGet: (folder, got, mark) => {
      const same = get().folder !== null && sameFolder(get().folder!, folder)
      if (!same) typedFor = link.computerId ?? ''
      set((s) => {
        // A guided:planChanged event that came while this answer was on its way brought a newer plan: the older one is not
        // installed. Only then: without such an event the answer is the truth, even with a lower rev (the file was made anew).
        const eventSince = mark !== undefined && planEvents !== mark
        const older = same && eventSince && s.plan !== null && got.plan != null && got.plan.rev < s.plan.rev
        const plan = older ? s.plan : (got.plan ?? null)
        return {
          ...(same ? {} : { ...FRESH }),
          folder,
          supported: !planUnsupported(got),
          sceneRanges: got.sceneRanges === true,
          // Read again on every load, so a reconnect to an older computer turns the new controls off.
          actsCanon: got.actsCanon === true,
          twoModels: got.twoModels === true,
          plan,
          damaged: older ? s.damaged : (got.planDamaged ?? null),
          ...typedEdits(folder, plan, same ? s : FRESH),
          conflicts: keepKnown(same ? s.conflicts : {}, plan)
        }
      })
    },

    setPlan: (change) => {
      if (!mine(change.folder)) return
      // Events come in order on one connection, so each is the newest; counted so a guided:get answer sent before it
      // does not replace it.
      planEvents++
      set((s) => ({
        supported: true,
        plan: change.plan,
        damaged: change.damaged,
        ...typedEdits(change.folder, change.plan, s),
        conflicts: keepKnown(s.conflicts, change.plan)
      }))
    },

    runningOwn: () => get().ownJobs.filter((id) => get().jobs[id] && isPlanJobRunning(get().jobs[id])),

    loadJobs: (jobs, running = []) => {
      for (const j of jobs) get().job(j)
      // The computer keeps jobs in memory only: after a restart no event ever ends them here.
      for (const id of running) {
        const had = get().jobs[id]
        if (had && isPlanJobRunning(had) && !jobs.some((j) => j.id === id)) get().job({ ...had, status: 'error', error: JOB_GONE_MESSAGE, endedAt: Date.now() })
      }
    },

    refreshPlan: async () => {
      const folder = get().folder
      if (!folder) return
      const seq = ++refreshSeq
      const mark = planEvents
      try {
        const got = await link.invoke('guided:get', folder)
        // A newer reload, or another project, supersedes this answer.
        if (seq === refreshSeq && mine(folder)) get().applyGet(folder, got, mark)
      } catch {
        // The next event or reload brings it.
      }
    },

    hasEdits: () => {
      const { plan, edits, actDrafts } = get()
      const acts = actProposalOf(plan)
      return Object.entries(edits).some(([id, edit]) => isEdited(findProposal(plan, id), edit)) || (acts !== null && isActDraftEdited(actDrafts[acts.id], actDraftOfProposal(acts)))
    },

    setIntent: (intent) => set({ intent }),

    start: async (req) => {
      // Checked here, when it is sent: a sheet opened before the flag changed must not send Suggest acts to an older computer.
      if (req.kind === 'planActs' && !get().actsCanon) {
        toast.error(GUIDED_ACTS_CANON_UNSUPPORTED_MESSAGE)
        return null
      }
      if (get().starting || get().ownJobs.some((id) => get().jobs[id] && isPlanJobRunning(get().jobs[id]))) return null
      set({ starting: true })
      const token = ++startSeq
      try {
        const job = await link.invoke('guided:planJob', req)
        if (!mine(req.folder)) return null
        // Retry belongs to the job shown: a refused request must not replace the one it repeats.
        set((s) => ({ ownJobs: [...s.ownJobs, job.id], shownJobId: job.id, lastRequest: req }))
        get().job(get().jobs[job.id] ?? job)
        return job
      } catch (e) {
        failed(e)
        return null
      } finally {
        if (token === startSeq) set({ starting: false })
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
      // An ended job stays ended: an older snapshot (guided:planJobs, the answer of a start) must not make it run again.
      const had = get().jobs[job.id]
      if (had && !isPlanJobRunning(had) && isPlanJobRunning(job)) return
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
      if (!proposal || proposal.kind !== 'chapters' || get().applying === proposalId) return
      const edit = get().edits[proposalId]
      const list = edit?.kind === 'chapters' ? edit.chapters : proposal.chapters
      set((s) => ({ edits: { ...s.edits, [proposalId]: { kind: 'chapters', chapters: fn(list) } } }))
    },

    editScenes: (proposalId, fn) => {
      const proposal = findProposal(get().plan, proposalId)
      if (!proposal || proposal.kind !== 'scenes' || get().applying === proposalId) return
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
      const token = ++applySeq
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
        if (token === applySeq) set({ applying: null })
      }
    },

    reject: async (proposalId) => {
      const folder = get().folder
      if (!folder) return
      try {
        await link.invoke('guided:dropProposal', folder, proposalId)
        if (!mine(folder)) return
        set((s) => ({ edits: omit(s.edits, proposalId), actDrafts: omit(s.actDrafts, proposalId), conflicts: omit(s.conflicts, proposalId) }))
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

    editActs: (proposalId, fn) => {
      const proposal = actProposalOf(get().plan)
      if (!proposal || proposal.id !== proposalId || get().applying === proposalId) return
      const draft = get().actDrafts[proposalId] ?? actDraftOfProposal(proposal)
      set((s) => ({ actDrafts: { ...s.actDrafts, [proposalId]: fn(draft) } }))
    },

    acceptActs: async (proposalId) => {
      const folder = get().folder
      const proposal = actProposalOf(get().plan)
      if (!folder || !proposal || proposal.id !== proposalId || get().applying) return false
      // Checked when it is sent, not when the card was shown.
      if (!get().actsCanon) {
        toast.error(GUIDED_ACTS_CANON_UNSUPPORTED_MESSAGE)
        return false
      }
      const built = actGuideOfDraft(get().actDrafts[proposalId] ?? actDraftOfProposal(proposal))
      if ('problem' in built) {
        toast.error(built.problem)
        return false
      }
      set({ applying: proposalId })
      const token = ++applySeq
      try {
        const res = await link.invoke('guided:applyProposal', { folder, proposalId, kind: 'acts', guide: built.guide })
        if (!mine(folder)) return false
        if (res.ok) {
          for (const w of new Set(res.warnings)) toast.warning(w)
          toast.success('Act guide saved.')
          set((s) => ({ actDrafts: omit(s.actDrafts, proposalId), conflicts: omit(s.conflicts, proposalId) }))
          await get().refreshPlan()
          return true
        }
        if (res.reason === 'gone') {
          toast.error('This was already accepted or rejected on another screen. It has been reloaded.')
          await get().refreshPlan()
          return false
        }
        if (res.reason === 'conflict') {
          set((s) => ({ conflicts: { ...s.conflicts, [proposalId]: { message: res.message, canForce: false } } }))
          await get().refreshPlan()
          return false
        }
        toast.error(res.error)
        return false
      } catch (e) {
        failed(e)
        return false
      } finally {
        if (token === applySeq) set({ applying: null })
      }
    },

    saveActGuide: async (basis, guide) => {
      const folder = get().folder
      if (!folder) return { ok: false, message: '' }
      if (!get().actsCanon) {
        toast.error(GUIDED_ACTS_CANON_UNSUPPORTED_MESSAGE)
        return { ok: false, message: GUIDED_ACTS_CANON_UNSUPPORTED_MESSAGE }
      }
      const refusal = actGuideSaveRefusal(basis, guide)
      if (refusal) return { ok: false, message: refusal }
      try {
        const res = await link.invoke('guided:saveActGuide', { folder, basis, guide })
        if (!mine(folder)) return { ok: false, message: '' }
        if (res.ok) {
          // A newer guided:planChanged may have arrived while this was on its way: an older plan is not installed.
          const have = get().plan
          if (!have || res.plan.rev >= have.rev) get().setPlan({ folder, plan: res.plan, damaged: null })
          if (res.relabeled > 0) {
            toast.success(`Saved. ${res.relabeled} chapter${res.relabeled === 1 ? '' : 's'} renamed to match.`)
            await useProject.getState().reopen()
          } else toast.success('Saved.')
          return { ok: true }
        }
        // Another screen changed the guide: read it again; the author's text stays on the screen that sent it.
        // Read first, so the screen's "latest guide" is the one the computer has when the answer comes back.
        await get().refreshPlan()
        return { ok: false, message: res.message, conflict: true }
      } catch (e) {
        const message = failed(e)
        void get().refreshPlan()
        return { ok: false, message }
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

// Every edit goes to the phone too. Without a plan (its file is damaged, for example) the store has forgotten them, but
// they are still the author's; and leaving the project (no folder) is not a change of them.
useGuidedPlan.subscribe((s, p) => {
  if (s.folder === null || s.plan === null || (s.edits === p.edits && s.actDrafts === p.actDrafts)) return
  const { plans } = guidedKept(typedFor)
  const key = folderKey(s.folder)
  const { [key]: had, ...others } = plans
  const some = Object.keys(s.edits).length > 0 || Object.keys(s.actDrafts).length > 0
  if (some || had) keepGuided(typedFor, { plans: some ? { ...others, [key]: { edits: s.edits, actDrafts: s.actDrafts } } : others })
})
onGuidedRead(() => {
  const s = useGuidedPlan.getState()
  if (s.folder !== null && s.plan !== null) useGuidedPlan.setState(typedEdits(s.folder, s.plan, s))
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
