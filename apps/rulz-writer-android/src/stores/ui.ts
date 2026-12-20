import { create } from 'zustand'

export type View = 'projects' | 'workspace' | 'settings' | 'adventures' | 'adventure-new' | 'adventure-play'
export type Tab = 'write' | 'bible' | 'state' | 'check' | 'interview' | 'guided'

interface UiState {
  view: View
  /** Where Settings goes back to. */
  previous: View
  tab: Tab
  /** The scene being written. */
  sceneId: string | null
  /** The character being interviewed. */
  characterId: string | null
  outlineOpen: boolean
  jobsOpen: boolean
  /** Focus mode: the workspace bars are hidden while writing. Not remembered. */
  focus: boolean
  /** The quick note layer is open over the current view (which keeps its state underneath). */
  captureOpen: boolean
  setFocus: (focus: boolean) => void
  go: (view: View) => void
  back: () => void
  setTab: (tab: Tab) => void
  setScene: (sceneId: string | null) => void
  setCharacter: (id: string | null) => void
  setOutlineOpen: (open: boolean) => void
  setJobsOpen: (open: boolean) => void
  /** Use openCapture() from stores/capture, which also stops reading aloud. */
  openCapture: () => void
  closeCapture: () => void
}

export const useUi = create<UiState>((set, get) => ({
  view: 'projects',
  previous: 'projects',
  tab: 'write',
  sceneId: null,
  characterId: null,
  outlineOpen: false,
  jobsOpen: false,
  focus: false,
  captureOpen: false,
  setFocus: (focus) => set({ focus }),
  // Focus mode only lasts inside the workspace's Write tab: going anywhere else (Settings included) ends it.
  go: (view) => set((s) => ({ view, focus: false, previous: view === 'settings' && s.view !== view ? s.view : s.previous, tab: view === 'workspace' && s.view !== 'workspace' ? 'write' : s.tab })),
  back: () => set({ focus: false, view: get().view === 'settings' ? get().previous : get().view === 'adventure-new' || get().view === 'adventure-play' ? 'adventures' : 'projects' }),
  setTab: (tab) => set({ tab, focus: false }),
  setScene: (sceneId) => set({ sceneId }),
  setCharacter: (characterId) => set({ characterId }),
  setOutlineOpen: (outlineOpen) => set({ outlineOpen }),
  setJobsOpen: (jobsOpen) => set({ jobsOpen }),
  openCapture: () => set({ captureOpen: true }),
  closeCapture: () => set({ captureOpen: false })
}))
