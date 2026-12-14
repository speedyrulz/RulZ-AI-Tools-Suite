import { create } from 'zustand'
import { mergeSharedText, type SharedItem } from '../lib/share'
import { useLink } from './link'

// The composer's typed text, kept per project so it survives a tab switch (the Composer unmounts off the Chat tab).

interface ComposerState {
  drafts: Record<string, string>
  setDraft: (projectPath: string, text: string) => void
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

export const useComposer = create<ComposerState>((set) => ({
  drafts: {},
  setDraft: (projectPath, text) =>
    set((s) => {
      const key = keyOf(projectPath)
      const drafts = { ...s.drafts }
      if (text) drafts[key] = text
      else delete drafts[key]
      return { drafts }
    }),
  pendingShare: null,
  setPendingShare: (pendingShare) => set({ pendingShare }),
  appendShared: (projectPath, text) =>
    set((s) => {
      const key = keyOf(projectPath)
      const merged = mergeSharedText(s.drafts[key] ?? '', text)
      return merged ? { drafts: { ...s.drafts, [key]: merged } } : {}
    })
}))

export const draftOf = (projectPath: string): string => useComposer.getState().drafts[keyOf(projectPath)] ?? ''

export const selectDraft = (projectPath: string) => (s: ComposerState): string => s.drafts[keyOf(projectPath)] ?? ''
