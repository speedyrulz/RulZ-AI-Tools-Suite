// Guided writing 0.59.0, desktop: the Act guide and Canon rules screens' state beyond what guided:get sends (stores/guided.ts):
// the typed canon text, the edits of a suggestion and of the accepted guide, and what each says after an answer that was not
// a plain success. Every save and every job runs in main (the guided:* channels). Design: docs/guided-writing-design.md, 14.
import { create } from 'zustand'
import { toast } from 'sonner'
import { GUIDED_PLAN_LIMITS, type GuidedActGuide, type GuidedSaveActGuideRequest } from '@shared/guided'
import { actGuideOf, actProposalOf, storySize } from '@shared/guidedPlan'
import { errorMessage, invoke } from '../lib/api'
import { sameFolder } from '../lib/guidedForm'
import {
  GUIDE_CHANGED_ELSEWHERE,
  actsApplyRequest,
  addAct,
  canonPatch,
  canonView,
  editAct,
  guideOfEditor,
  guideSaveProblem,
  guideView,
  matchRequestGuide,
  moveAct,
  rebaseGuideDraft,
  redoNoteProblem,
  removeAct,
  setSplit,
  startedSceneIds,
  suggestionView,
  unsavedActsCanonLabels,
  type ActEditor,
  type ActRow,
  type CanonDraft,
  type GuideDraft,
  type ProposalDraft
} from '../lib/guidedActsView'
import { applyOutcome, type ApplyNote } from '../lib/guidedPlanView'
import { useGuided } from './guided'
import { useGuidedPlan } from './guidedPlan'
import { useGuidedScene } from './guidedScene'
import { useNovel } from './novel'

interface GuidedActsState {
  /** Typed canon rules; null = the saved rules are shown. */
  canon: CanonDraft | null
  canonSaving: boolean
  /** What the last Save of the rules answered with (a refusal keeps the typed text). */
  canonMessage: string | null
  /** Typed changes to the suggestion. */
  proposalDraft: ProposalDraft | null
  /** Typed changes to the accepted guide. */
  guideDraft: GuideDraft | null
  /** accept: Accept of the suggestion; save and remove: the accepted guide. */
  busy: 'accept' | 'save' | 'remove' | null
  proposalNote: ApplyNote | null
  guideNote: ApplyNote | null
  /** What the pane says on its own, whatever cards show: a suggestion that was dealt with on another screen. */
  paneNote: ApplyNote | null

  // Canon rules
  typeCanon: (text: string) => void
  discardCanon: () => void
  /** Takes the saved rules (another screen changed them) in place of the typed text. */
  useTheirCanon: () => void
  saveCanon: () => Promise<boolean>

  // Suggestion
  suggest: (note: string) => Promise<boolean>
  editProposal: (fn: (e: ActEditor) => ActEditor) => void
  addProposalAct: () => void
  removeProposalAct: (key: string) => void
  moveProposalAct: (key: string, dir: -1 | 1) => void
  editProposalAct: (key: string, patch: Partial<Pick<ActRow, 'name' | 'summary' | 'chapters'>>) => void
  setProposalSplit: (split: ActEditor['split']) => void
  acceptProposal: () => Promise<boolean>
  discardProposal: () => Promise<void>

  // Accepted guide
  editGuide: (fn: (e: ActEditor) => ActEditor) => void
  addGuideAct: () => void
  removeGuideAct: (key: string) => void
  moveGuideAct: (key: string, dir: -1 | 1) => void
  editGuideAct: (key: string, patch: Partial<Pick<ActRow, 'name' | 'summary' | 'chapters'>>) => void
  setGuideSplit: (split: ActEditor['split']) => void
  /** Throws the typed changes away and shows the stored guide. */
  loadLatestGuide: () => void
  /** Keeps the typed changes and puts them on the stored guide (acts it no longer has become new acts). The author saves again. */
  rebaseGuide: () => void
  saveGuide: () => Promise<boolean>
  removeGuide: () => Promise<boolean>

  // Plan chapters dialog
  /** "Use {sum} chapters": sets the story's chapters. Returns the refusal sentence, or null when it was saved. */
  useChapterCount: (sum: number) => Promise<string | null>
  /** "Match the counts to the chapters": raises the counts of acts that have more chapters. Returns the refusal sentence, or null. */
  matchCounts: () => Promise<string | null>

  reset: () => void
}

const folderOf = (): string | null => useGuided.getState().folder
const storyChapters = (): number => {
  const setup = useGuided.getState().story?.setup
  return setup ? storySize(setup).chapters : 20
}

export const useGuidedActs = create<GuidedActsState>((set, get) => {
  /** A plan that comes back from a save is the newest one unless a later guided:planChanged was already taken. */
  const takePlan = (plan: NonNullable<ReturnType<typeof useGuided.getState>['plan']>): void => {
    useGuided.setState((s) => (!s.plan || plan.rev >= s.plan.rev ? { plan } : {}))
  }

  const patchProposal = (fn: (e: ActEditor) => ActEditor): void => {
    const plan = useGuided.getState().plan
    const proposal = actProposalOf(plan)
    const view = suggestionView(plan, get().proposalDraft, proposal)
    if (!proposal || !view) return
    set({ proposalDraft: { proposalId: proposal.id, editor: fn(view.editor) }, proposalNote: null })
  }

  const patchGuide = (fn: (e: ActEditor) => ActEditor): void => {
    const guide = actGuideOf(useGuided.getState().plan)
    const view = guideView(useGuided.getState().plan, get().guideDraft)
    if (!guide || !view) return
    set({ guideDraft: { basis: view.basis, editor: fn(view.editor) }, guideNote: null })
  }

  /** Sends one guided:saveActGuide and returns what it answered; false = a refusal or a conflict (the note says which). */
  const saveGuideWith = async (req: GuidedSaveActGuideRequest, kind: 'save' | 'remove'): Promise<boolean> => {
    set({ busy: kind, guideNote: null })
    try {
      const r = await invoke('guided:saveActGuide', req)
      if (!sameFolder(req.folder, folderOf())) return false
      if (!r.ok) {
        // The guide changed elsewhere: the typed changes stay, marked as based on an old guide (the pane offers Load the
        // latest guide and Use my edits on the latest guide). The old basis is never sent again.
        set({ busy: null, guideNote: { tone: 'warn', text: r.message, canForce: false } })
        await useGuided.getState().refresh()
        return false
      }
      takePlan(r.plan)
      set({
        busy: null,
        guideDraft: null,
        guideNote: r.relabeled > 0 ? { tone: 'info', text: r.relabeled === 1 ? '1 chapter took the new act name.' : `${r.relabeled} chapters took the new act names.`, canForce: false } : null
      })
      if (r.relabeled > 0) await useNovel.getState().reloadState()
      return true
    } catch (e) {
      // A refusal (a limit, a swap of names, a chapter changed meanwhile): the typed changes stay.
      if (sameFolder(req.folder, folderOf())) set({ busy: null, guideNote: { tone: 'danger', text: errorMessage(e), canForce: false } })
      return false
    }
  }

  return {
    canon: null,
    canonSaving: false,
    canonMessage: null,
    proposalDraft: null,
    guideDraft: null,
    busy: null,
    proposalNote: null,
    guideNote: null,
    paneNote: null,

    // ---- Canon rules ---------------------------------------------------------------------------

    typeCanon: (text) => {
      const setup = useGuided.getState().story?.setup
      const current = get().canon
      const base = current ? current.base : canonView(null, setup).rules
      set({ canon: { text, base }, canonMessage: null })
    },

    discardCanon: () => set({ canon: null, canonMessage: null }),

    useTheirCanon: () => set({ canon: null, canonMessage: null }),

    saveCanon: async () => {
      const folder = folderOf()
      const story = useGuided.getState().story
      if (!folder || !story || get().canonSaving) return false
      const view = canonView(get().canon, story.setup)
      if (!view.dirty || view.problem) return false
      set({ canonSaving: true, canonMessage: null })
      try {
        // The rev the screen showed: another screen's change makes this stale and the story is read again.
        const next = await invoke('guided:setSetup', folder, story.rev, canonPatch(view.rules))
        if (!sameFolder(folder, folderOf())) return false
        useGuided.setState({ story: next })
        set({ canon: null, canonSaving: false })
        return true
      } catch (e) {
        if (sameFolder(folder, folderOf())) {
          // The typed text stays; the story is read again so the next Save has the current rev.
          set({ canonSaving: false, canonMessage: errorMessage(e) })
          void useGuided.getState().refresh()
        }
        return false
      }
    },

    // ---- Suggestion ----------------------------------------------------------------------------

    suggest: async (note) => {
      const folder = folderOf()
      if (!folder) return false
      set({ paneNote: null })
      return useGuidedPlan.getState().startJob({ kind: 'planActs', folder, note: note.trim() })
    },

    editProposal: patchProposal,
    addProposalAct: () => patchProposal(addAct),
    removeProposalAct: (key) => patchProposal((e) => removeAct(e, key)),
    moveProposalAct: (key, dir) => patchProposal((e) => moveAct(e, key, dir)),
    editProposalAct: (key, patch) => patchProposal((e) => editAct(e, key, patch)),
    setProposalSplit: (split) => patchProposal((e) => setSplit(e, split, storyChapters())),

    acceptProposal: async () => {
      const folder = folderOf()
      const plan = useGuided.getState().plan
      const proposal = actProposalOf(plan)
      const view = suggestionView(plan, get().proposalDraft, proposal)
      if (!folder || !proposal || !view || get().busy) return false
      set({ busy: 'accept', proposalNote: null })
      let outcome: ReturnType<typeof applyOutcome>
      try {
        outcome = applyOutcome(await invoke('guided:applyProposal', actsApplyRequest(folder, proposal.id, view.editor)))
      } catch (e) {
        set({ busy: null, proposalNote: { tone: 'danger', text: errorMessage(e), canForce: false } })
        return false
      }
      if (!sameFolder(folder, folderOf())) return false
      set((s) => ({
        busy: null,
        proposalDraft: outcome.done ? null : s.proposalDraft,
        proposalNote: outcome.note && !outcome.done ? outcome.note : null,
        // A suggestion that was already dealt with elsewhere says so on the pane itself (its card is gone, and there may be no guide card).
        paneNote: outcome.done && outcome.note ? outcome.note : null
      }))
      for (const w of outcome.warnings) toast.warning(w)
      if (outcome.reload) await Promise.all([useGuided.getState().refresh(), useNovel.getState().reloadState()])
      return outcome.done && !outcome.note
    },

    discardProposal: async () => {
      const folder = folderOf()
      const proposal = actProposalOf(useGuided.getState().plan)
      if (!folder || !proposal) return
      try {
        await invoke('guided:dropProposal', folder, proposal.id)
      } catch (e) {
        toast.error(errorMessage(e))
        return
      }
      set({ proposalDraft: null, proposalNote: null })
      await useGuided.getState().refresh()
    },

    // ---- Accepted guide ------------------------------------------------------------------------

    editGuide: patchGuide,
    addGuideAct: () => patchGuide(addAct),
    removeGuideAct: (key) => patchGuide((e) => removeAct(e, key)),
    moveGuideAct: (key, dir) => patchGuide((e) => moveAct(e, key, dir)),
    editGuideAct: (key, patch) => patchGuide((e) => editAct(e, key, patch)),
    setGuideSplit: (split) => patchGuide((e) => setSplit(e, split, storyChapters())),

    loadLatestGuide: () => set({ guideDraft: null, guideNote: null }),

    rebaseGuide: () => {
      const draft = get().guideDraft
      const guide = actGuideOf(useGuided.getState().plan)
      if (!draft || !guide) return
      set({ guideDraft: rebaseGuideDraft(draft, guide), guideNote: null })
    },

    saveGuide: async () => {
      const folder = folderOf()
      const plan = useGuided.getState().plan
      const view = guideView(plan, get().guideDraft)
      if (!folder || !view || !view.dirty || get().busy) return false
      if (view.changedElsewhere) {
        set({ guideNote: { tone: 'warn', text: GUIDE_CHANGED_ELSEWHERE, canForce: false } })
        return false
      }
      const basis = view.basis
      const problem = guideSaveProblem(basis, view.editor)
      if (problem) {
        set({ guideNote: { tone: 'danger', text: problem, canForce: false } })
        return false
      }
      return saveGuideWith({ folder, basis, guide: guideOfEditor(view.editor) }, 'save')
    },

    removeGuide: async () => {
      const folder = folderOf()
      const plan = useGuided.getState().plan
      const guide = actGuideOf(plan)
      if (!folder || !guide || get().busy) return false
      const basis: GuidedActGuide = guideView(plan, get().guideDraft)?.basis ?? guide
      return saveGuideWith({ folder, basis, guide: null }, 'remove')
    },

    // ---- Plan chapters dialog ------------------------------------------------------------------

    useChapterCount: async (sum) => {
      const folder = folderOf()
      const story = useGuided.getState().story
      if (!folder || !story) return 'Open a guided story first.'
      try {
        const next = await invoke('guided:setSetup', folder, story.rev, { chapters: sum })
        if (sameFolder(folder, folderOf())) useGuided.setState({ story: next })
        return null
      } catch (e) {
        void useGuided.getState().refresh()
        return errorMessage(e)
      }
    },

    matchCounts: async () => {
      const folder = folderOf()
      const plan = useGuided.getState().plan
      const guide = actGuideOf(plan)
      const outline = useNovel.getState().state?.outline
      const words = useNovel.getState().state?.words
      if (!folder || !guide || !outline || !words) return 'Open a guided story first.'
      const next = matchRequestGuide(guide, outline, words, startedSceneIds(useGuidedScene.getState().list))
      try {
        const r = await invoke('guided:saveActGuide', { folder, basis: guide, guide: next })
        if (!r.ok) {
          void useGuided.getState().refresh()
          return r.message
        }
        if (sameFolder(folder, folderOf())) takePlan(r.plan)
        return null
      } catch (e) {
        return errorMessage(e)
      }
    },

    reset: () => set({ canon: null, canonSaving: false, canonMessage: null, proposalDraft: null, guideDraft: null, busy: null, proposalNote: null, guideNote: null, paneNote: null })
  }
})

/** The Redo note's limit and its sentence, for the pane. */
export const redoProblem = (note: string): string | null => redoNoteProblem(note, GUIDED_PLAN_LIMITS.note)

/** Names of typed canon, act-guide and suggestion changes that were not saved, for the leave guard. */
export function unsavedActsCanon(): string[] {
  const { story, plan } = useGuided.getState()
  const s = useGuidedActs.getState()
  return unsavedActsCanonLabels({
    canon: story ? canonView(s.canon, story.setup) : null,
    guide: guideView(plan, s.guideDraft),
    suggestion: suggestionView(plan, s.proposalDraft, actProposalOf(plan))
  })
}

// A project switch drops everything typed. A draft for a suggestion that is gone (accepted, discarded or replaced on another
// screen) is dropped; a draft of the accepted guide stays (its basis tells when it is stale), as do the typed canon rules.
useGuided.subscribe((s, prev) => {
  if (s.folder !== prev.folder) {
    useGuidedActs.getState().reset()
    return
  }
  if (s.plan === prev.plan) return
  const { proposalDraft } = useGuidedActs.getState()
  if (proposalDraft && actProposalOf(s.plan)?.id !== proposalDraft.proposalId) useGuidedActs.setState({ proposalDraft: null })
})
