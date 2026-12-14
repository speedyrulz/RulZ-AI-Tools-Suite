import { create } from 'zustand'

export type Tab = 'create' | 'video' | 'queue' | 'gallery'
export type View = 'main' | 'settings'

interface UiState {
  view: View
  tab: Tab
  /** The gallery picture whose detail view is open. */
  detailId: string | null
  go: (view: View) => void
  setTab: (tab: Tab) => void
  openDetail: (id: string | null) => void
}

export const useUi = create<UiState>((set) => ({
  view: 'main',
  tab: 'create',
  detailId: null,
  go: (view) => set({ view }),
  setTab: (tab) => set({ tab, view: 'main' }),
  openDetail: (detailId) => set({ detailId })
}))
