// Guided writing S2, desktop: the chapter guide's state beyond what guided:get sends (that is in stores/guided.ts): card
// edits that wait for Accept, the Plan dialog, what each card says after a conflict, and the planning jobs this window
// started. Every planning job and every Accept runs in main (the guided:* channels). Design: docs/guided-writing-design.md,
// sections 10.2 to 10.5.
import { create } from 'zustand'
import { toast } from 'sonner'
import type { GuidedApplyRequest, GuidedOpenTarget, GuidedPlanJob, GuidedPlanJobRequest, GuidedProposal, GuidedSceneRange } from '@shared/guided'
import { aiBusyReason } from '../lib/aiBusy'
import { errorMessage, invoke } from '../lib/api'
import { sameFolder } from '../lib/guidedForm'
import {
  applyOutcome,
  applyProblem,
  applyRequest,
  dialogRequest,
  editedLabels,
  moveCard,
  removeCard,
  retryRequestOf,
  routeOf,
  shownEdit,
  tryAgainRequest,
  editChapterCard,
  editSceneCard,
  setScenePov,
  togglePresent,
  type ApplyNote,
  type PlanDialog,
  type ProposalEdit
} from '../lib/guidedPlanView'
import { useGuided } from './guided'
import { useNovel } from './novel'

interface GuidedPlanState {
  /** Proposal id → the card as the author changed it. No entry = as the model wrote it. */
  edits: Record<string, ProposalEdit>
  /** Proposal ids being accepted now. */
  applying: Record<string, true>
  /** Proposal id → what its card says after an Accept that did not go through. */
  notes: Record<string, ApplyNote>
  /** The Plan dialog that is open. */
  dialog: PlanDialog | null
  /** A chapter (and scene) the guide should scroll to and open. */
  focus: { chapterId: string | null; sceneId: string | null; nonce: number } | null
  /** Job id → the request it came from, so Retry repeats it. */
  requests: Record<string, GuidedPlanJobRequest>
  /** A job is being started (the answer has not come yet). */
  starting: boolean

  openDialog: (dialog: PlanDialog) => void
  closeDialog: () => void
  clearFocus: () => void
  /** Open or Fix it: goes to the pane the target names. */
  openTarget: (target: GuidedOpenTarget) => void

  // cards
  proposalEdit: (p: GuidedProposal) => ProposalEdit
  setEdit: (id: string, edit: ProposalEdit) => void
  discardEdit: (id: string) => void
  editChapter: (p: GuidedProposal, key: string, patch: Parameters<typeof editChapterCard>[2]) => void
  editScene: (p: GuidedProposal, key: string, patch: Parameters<typeof editSceneCard>[2]) => void
  setPov: (p: GuidedProposal, key: string, pov: string | null) => void
  togglePresent: (p: GuidedProposal, key: string, entryId: string) => void
  moveCard: (p: GuidedProposal, index: number, dir: -1 | 1) => void
  removeCard: (p: GuidedProposal, index: number) => void
  setRedoText: (p: GuidedProposal, patch: Partial<{ title: string; act: string; summary: string }>) => void
  apply: (p: GuidedProposal, opts?: { force?: boolean }) => Promise<boolean>
  reject: (p: GuidedProposal) => Promise<void>
  tryAgain: (p: GuidedProposal) => Promise<void>

  // jobs
  startJob: (req: GuidedPlanJobRequest) => Promise<boolean>
  /** `value`: the chapter count (Plan chapters), the range for this run (Plan scenes; null = the chapter's or the story's), or ignored. */
  planFromDialog: (value: number | GuidedSceneRange | null, note: string) => Promise<boolean>
  /** Saves (range) or clears (null: use the story's) a chapter's own scene range. Returns the refusal sentence, or null when it was saved. */
  setChapterScenes: (chapterId: string, range: GuidedSceneRange | null) => Promise<string | null>
  retryJob: (job: GuidedPlanJob) => Promise<void>
  dismissJob: (job: GuidedPlanJob) => void
  checkStory: () => Promise<void>
  clearCheck: () => Promise<void>
  reset: () => void
}

let focusNonce = 0

export const useGuidedPlan = create<GuidedPlanState>((set, get) => {
  const folderOf = (): string | null => useGuided.getState().folder

  const patchEdit = (p: GuidedProposal, fn: (e: ProposalEdit) => ProposalEdit): void => {
    const cur = shownEdit(p, get().edits[p.id])
    set((s) => ({ edits: { ...s.edits, [p.id]: fn(cur) } }))
  }

  /** The plan and the outline are read again after an Accept or Reject. */
  const reloadAll = async (): Promise<void> => {
    await Promise.all([useGuided.getState().refresh(), useNovel.getState().reloadState()])
  }

  return {
    edits: {},
    applying: {},
    notes: {},
    dialog: null,
    focus: null,
    requests: {},
    starting: false,

    openDialog: (dialog) => set({ dialog }),
    closeDialog: () => set({ dialog: null }),
    clearFocus: () => set({ focus: null }),

    openTarget: (target) => {
      const route = routeOf(target)
      const g = useGuided.getState()
      if (route.pane === 'wizard') {
        if (route.template !== 'overview' && route.template !== 'style' && !route.entryId) return g.openList(route.template)
        return g.focusWizardField(route.template, route.entryId, route.fieldId)
      }
      if (route.pane === 'list') return g.openList(route.template)
      g.openChapters()
      set({ focus: route.chapterId ? { chapterId: route.chapterId, sceneId: route.sceneId, nonce: ++focusNonce } : null, dialog: route.dialog })
    },

    // ---- cards ---------------------------------------------------------------------------------

    proposalEdit: (p) => shownEdit(p, get().edits[p.id]),

    setEdit: (id, edit) => set((s) => ({ edits: { ...s.edits, [id]: edit } })),

    discardEdit: (id) =>
      set((s) => {
        const { [id]: _gone, ...rest } = s.edits
        void _gone
        return { edits: rest }
      }),

    editChapter: (p, key, patch) => patchEdit(p, (e) => (e.kind === 'chapters' ? { ...e, items: editChapterCard(e.items, key, patch) } : e)),

    editScene: (p, key, patch) => patchEdit(p, (e) => (e.kind === 'scenes' ? { ...e, items: editSceneCard(e.items, key, patch) } : e)),

    setPov: (p, key, pov) => patchEdit(p, (e) => (e.kind === 'scenes' ? { ...e, items: setScenePov(e.items, key, pov) } : e)),

    togglePresent: (p, key, entryId) => patchEdit(p, (e) => (e.kind === 'scenes' ? { ...e, items: togglePresent(e.items, key, entryId) } : e)),

    moveCard: (p, index, dir) =>
      patchEdit(p, (e) => (e.kind === 'chapters' ? { ...e, items: moveCard(e.items, index, dir) } : e.kind === 'scenes' ? { ...e, items: moveCard(e.items, index, dir) } : e)),

    removeCard: (p, index) =>
      patchEdit(p, (e) => (e.kind === 'chapters' ? { ...e, items: removeCard(e.items, index) } : e.kind === 'scenes' ? { ...e, items: removeCard(e.items, index) } : e)),

    setRedoText: (p, patch) => patchEdit(p, (e) => (e.kind === 'redo' ? { ...e, chapter: { ...e.chapter, ...patch } } : e)),

    apply: async (p, opts) => {
      const folder = folderOf()
      if (!folder || get().applying[p.id]) return false
      const edit = get().edits[p.id]
      const problem = applyProblem(p, edit)
      if (problem) {
        set((s) => ({ notes: { ...s.notes, [p.id]: { tone: 'danger', text: problem, canForce: false } } }))
        return false
      }
      const req: GuidedApplyRequest = applyRequest(folder, p, edit, opts)
      set((s) => ({ applying: { ...s.applying, [p.id]: true }, notes: withoutKey(s.notes, p.id) }))
      let outcome: ReturnType<typeof applyOutcome>
      try {
        outcome = applyOutcome(await invoke('guided:applyProposal', req))
      } catch (e) {
        set((s) => ({ applying: withoutKey(s.applying, p.id), notes: { ...s.notes, [p.id]: { tone: 'danger', text: errorMessage(e), canForce: false } } }))
        return false
      }
      if (useGuided.getState().folder !== folder) return false
      set((s) => ({
        applying: withoutKey(s.applying, p.id),
        edits: outcome.done ? withoutKey(s.edits, p.id) : s.edits,
        notes: outcome.note && !outcome.done ? { ...s.notes, [p.id]: outcome.note } : withoutKey(s.notes, p.id)
      }))
      if (outcome.done && outcome.note) toast.message(outcome.note.text)
      for (const w of outcome.warnings) toast.warning(w)
      if (outcome.reload) await reloadAll()
      return outcome.done && !outcome.note
    },

    reject: async (p) => {
      const folder = folderOf()
      if (!folder) return
      try {
        await invoke('guided:dropProposal', folder, p.id)
      } catch (e) {
        toast.error(errorMessage(e))
        return
      }
      get().discardEdit(p.id)
      set((s) => ({ notes: withoutKey(s.notes, p.id) }))
      await useGuided.getState().refresh()
    },

    tryAgain: async (p) => {
      const folder = folderOf()
      if (!folder) return
      // The new result replaces this card (and its edits) when it arrives.
      await get().startJob(tryAgainRequest(folder, p))
    },

    // ---- jobs ----------------------------------------------------------------------------------

    startJob: async (req) => {
      const busy = aiBusyReason()
      if (busy) {
        toast.message(`${busy} Try again when it has finished.`)
        return false
      }
      if (useGuided.getState().planDamaged) {
        toast.error('The plan file is damaged, so nothing can be planned until it is fixed.')
        return false
      }
      set({ starting: true })
      try {
        const job = await invoke('guided:planJob', req)
        if (!sameFolder(job.folder, useGuided.getState().folder)) return false
        set((s) => ({ requests: { ...s.requests, [job.id]: req } }))
        // A job event may have arrived first and be newer than this answer.
        const known = useGuided.getState().planJobs[job.id]
        if (!known) useGuided.getState().upsertPlanJob(job)
        return true
      } catch (e) {
        toast.error(errorMessage(e))
        return false
      } finally {
        set({ starting: false })
      }
    },

    planFromDialog: async (value, note) => {
      const folder = folderOf()
      const dialog = get().dialog
      if (!folder || !dialog) return false
      const req = dialogRequest(folder, dialog, value, note)
      if (!req) return false
      const ok = await get().startJob(req)
      if (ok) set({ dialog: null })
      return ok
    },

    setChapterScenes: async (chapterId, range) => {
      const folder = folderOf()
      if (!folder) return 'Open a guided story first.'
      try {
        const r = await invoke('guided:setChapterScenes', { folder, chapterId, range })
        // The plan comes back with the change; guided:planChanged says the same to the other screens.
        // An answer that arrives after a newer guided:planChanged must not bring an older plan back.
        if (sameFolder(folder, useGuided.getState().folder)) useGuided.setState((s) => (!s.plan || r.plan.rev >= s.plan.rev ? { plan: r.plan } : {}))
        return null
      } catch (e) {
        return errorMessage(e)
      }
    },

    retryJob: async (job) => {
      const req = retryRequestOf(job, get().requests[job.id])
      if (!req) return
      get().dismissJob(job)
      await get().startJob(req)
    },

    dismissJob: (job) => {
      useGuided.getState().forgetPlanJob(job.id)
      set((s) => ({ requests: withoutKey(s.requests, job.id) }))
      void invoke('guided:dismiss', job.id).catch(() => undefined)
    },

    checkStory: async () => {
      const folder = folderOf()
      if (folder) await get().startJob({ kind: 'storyCheck', folder })
    },

    clearCheck: async () => {
      const folder = folderOf()
      if (!folder) return
      try {
        await invoke('guided:clearCheck', folder)
        await useGuided.getState().refresh()
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },

    reset: () => set({ edits: {}, applying: {}, notes: {}, dialog: null, focus: null, requests: {}, starting: false })
  }
})

function withoutKey<T>(map: Record<string, T>, key: string): Record<string, T> {
  const { [key]: _gone, ...rest } = map
  void _gone
  return rest
}

/** Names of cards with edits that Accept has not sent yet, for the leave guard. */
export function editedCardLabels(): string[] {
  const { plan } = useGuided.getState()
  return editedLabels(plan, useGuidedPlan.getState().edits, useNovel.getState().state?.outline ?? null)
}

// Edits belong to one project and to proposals that still exist: they are dropped when the project changes, and for
// proposals that are gone from the plan (accepted or rejected on another screen).
useGuided.subscribe((s, prev) => {
  if (s.folder !== prev.folder) {
    useGuidedPlan.getState().reset()
    return
  }
  if (s.plan === prev.plan) return
  const { edits, notes } = useGuidedPlan.getState()
  const ids = new Set<string>()
  if (s.plan) {
    if (s.plan.chapters) ids.add(s.plan.chapters.id)
    for (const p of s.plan.redo) ids.add(p.id)
    for (const p of s.plan.scenes) ids.add(p.id)
  }
  const keep = (id: string): boolean => ids.has(id)
  const edited = Object.keys(edits).filter((id) => !keep(id))
  const noted = Object.keys(notes).filter((id) => !keep(id))
  if (edited.length === 0 && noted.length === 0) return
  useGuidedPlan.setState({
    edits: Object.fromEntries(Object.entries(edits).filter(([id]) => keep(id))),
    notes: Object.fromEntries(Object.entries(notes).filter(([id]) => keep(id)))
  })
})

