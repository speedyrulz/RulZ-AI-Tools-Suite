// The text typed for the next message, kept per project: it stays when the owner leaves the project, and is never sent to another one.
import { create } from 'zustand'

interface DraftsState {
  byProject: Record<string, string>
  setDraft: (projectPath: string, text: string | ((current: string) => string)) => void
}

export const useDrafts = create<DraftsState>((set) => ({
  byProject: {},
  setDraft: (projectPath, text) =>
    set((s) => ({ byProject: { ...s.byProject, [projectPath]: typeof text === 'string' ? text : text(s.byProject[projectPath] ?? '') } }))
}))
