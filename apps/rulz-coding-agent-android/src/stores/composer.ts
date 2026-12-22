import { create } from 'zustand'
import { mergeSharedText, type SharedItem } from '../lib/share'
import { useLink } from './link'

// The composer's typed text, kept per project so it survives a tab switch (the Composer unmounts off the Chat tab).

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
}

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

export const useComposer = create<ComposerState>((set) => ({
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
    })
}))

export const draftOf = (projectPath: string): string => useComposer.getState().drafts[keyOf(projectPath)] ?? ''

export const selectDraft = (projectPath: string) => (s: ComposerState): string => s.drafts[keyOf(projectPath)] ?? ''
