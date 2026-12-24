import { create } from 'zustand'
import { loadPrefKept, savePref } from '../lib/native'
import { fromSaved, toSaved, withoutComputers, type Drafts } from '../lib/savedDrafts'
import { mergeSharedText, type SharedItem } from '../lib/share'
import { withFilePath } from '../lib/uiLogic'
import { useLink } from './link'

// The composer's typed text, kept per project so it survives a tab switch (the Composer unmounts off the Chat tab),
// and saved on the phone so it survives the app being closed.

interface ComposerState {
  drafts: Record<string, string>
  /** The question (its id) a draft was typed to answer, for the drafts that are an answer. Same keys as `drafts`. */
  draftFor: Record<string, string>
  /** `questionId`: the question open while typing, if any. */
  setDraft: (projectPath: string, text: string, questionId?: string) => void
  /** A question arrived: an answer typed for an earlier one (answered on the computer meanwhile) isn't one for this. */
  dropOldAnswer: (projectPath: string, questionId: string) => void
  /** What was typed under "Try another way" on the paused card, and for which pause. Kept until that answer went through. */
  tryOther: { promptId: string; text: string } | null
  setTryOther: (tryOther: { promptId: string; text: string } | null) => void
  /** Something shared from another app, waiting for a connected computer and an open project (in memory only). */
  pendingShare: SharedItem | null
  setPendingShare: (item: SharedItem | null) => void
  /** Puts shared text on a new line at the end of a project's draft. Never sends. */
  appendShared: (projectPath: string, text: string) => void
  /** "Ask about this file": puts a file's path at the end of a project's draft. Never sends. */
  addPath: (projectPath: string, path: string, questionId?: string) => void
  /** Reads the drafts saved last time. Nothing is saved before this has finished, or at all when they can't be read. */
  load: () => Promise<void>
}

const PREF = 'composerDrafts'
/** How long after the last key press a draft is saved. */
const SAVE_MS = 400

const keyOf = (projectPath: string): string => {
  const computer = useLink.getState().currentId
  return computer ? `${computer}|${projectPath.toLowerCase()}` : projectPath.toLowerCase()
}

const withDraftFor = (all: Record<string, string>, key: string, questionId: string | undefined): Record<string, string> => {
  const next = { ...all }
  if (questionId) next[key] = questionId
  else delete next[key]
  return next
}

export const useComposer = create<ComposerState>((set, get) => ({
  drafts: {},
  draftFor: {},
  tryOther: null,
  setTryOther: (tryOther) => set({ tryOther }),
  setDraft: (projectPath, text, questionId) =>
    set((s) => {
      const key = keyOf(projectPath)
      const drafts = { ...s.drafts }
      // Text begun before the question came is not (only) an answer to it, also when more is typed now.
      const answers = !s.drafts[key] || s.draftFor[key] === questionId
      if (text) drafts[key] = text
      else delete drafts[key]
      return { drafts, draftFor: withDraftFor(s.draftFor, key, text && answers ? questionId : undefined) }
    }),
  dropOldAnswer: (projectPath, questionId) =>
    set((s) => {
      const key = keyOf(projectPath)
      if (!s.draftFor[key] || s.draftFor[key] === questionId) return {}
      const drafts = { ...s.drafts }
      delete drafts[key]
      return { drafts, draftFor: withDraftFor(s.draftFor, key, undefined) }
    }),
  pendingShare: null,
  setPendingShare: (pendingShare) => set({ pendingShare }),
  appendShared: (projectPath, text) =>
    set((s) => {
      const key = keyOf(projectPath)
      const merged = mergeSharedText(s.drafts[key] ?? '', text)
      // Shared text must not go away with an old answer, so the draft no longer counts as one.
      return merged ? { drafts: { ...s.drafts, [key]: merged }, draftFor: withDraftFor(s.draftFor, key, undefined) } : {}
    }),
  addPath: (projectPath, path, questionId) => {
    // The Composer may not be on the page to do this: an answer typed for an earlier question goes first.
    if (questionId) get().dropOldAnswer(projectPath, questionId)
    get().setDraft(projectPath, withFilePath(get().drafts[keyOf(projectPath)] ?? '', path), questionId)
  },
  load: async () => {
    let saved: Drafts
    try {
      saved = fromSaved(await loadPrefKept<unknown>(PREF, null))
    } catch {
      // Still there, perhaps: saving stays off until the next start, so they are not written over.
      return
    }
    loaded = true
    set((s) => {
      // What was typed meanwhile is newer, and keeps its own note of whether it is an answer.
      const drafts = { ...saved.drafts, ...s.drafts }
      const draftFor = { ...s.draftFor }
      for (const [key, question] of Object.entries(saved.draftFor)) if (!(key in s.drafts)) draftFor[key] = question
      return { drafts, draftFor }
    })
  }
}))

let loaded = false
let saveTimer: ReturnType<typeof setTimeout> | null = null

function save(): void {
  if (saveTimer) clearTimeout(saveTimer)
  saveTimer = null
  void savePref(PREF, toSaved(useComposer.getState()))
}

/** Saves what is still waiting to be saved (the app is leaving the front). */
export function flushDrafts(): void {
  if (saveTimer) save()
}

useComposer.subscribe((s, before) => {
  if (!loaded || (s.drafts === before.drafts && s.draftFor === before.draftFor)) return
  // A draft that was sent or cleared must not come back: saved at once.
  if (Object.keys(before.drafts).some((key) => !(key in s.drafts))) return save()
  if (saveTimer) clearTimeout(saveTimer)
  saveTimer = setTimeout(save, SAVE_MS)
})

// A forgotten computer takes its drafts with it. Only one that was in the loaded list and then left it.
useLink.subscribe((s, before) => {
  if (!before.loaded || s.computers === before.computers) return
  const gone = before.computers.filter((c) => !s.computers.some((x) => x.id === c.id)).map((c) => c.id)
  if (!gone.length) return
  const all = useComposer.getState()
  const kept = withoutComputers(all, gone)
  if (kept.drafts !== all.drafts) useComposer.setState({ drafts: kept.drafts, draftFor: kept.draftFor })
})

export const draftOf = (projectPath: string): string => useComposer.getState().drafts[keyOf(projectPath)] ?? ''

export const selectDraft = (projectPath: string) => (s: ComposerState): string => s.drafts[keyOf(projectPath)] ?? ''
