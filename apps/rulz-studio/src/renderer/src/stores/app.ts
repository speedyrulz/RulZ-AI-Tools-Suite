import type { HandoffTargets, StudioSettings } from '@shared/types'
import { create } from 'zustand'
import { api } from '../lib/api'
import { guard, notifyInfo } from '../lib/notify'

export type Page = 'create' | 'edit' | 'video' | 'workflows' | 'test' | 'rental' | 'queue' | 'gallery' | 'settings'

interface AppState {
  page: Page
  settings: StudioSettings | null
  version: string
  targets: HandoffTargets
  setPage: (page: Page) => void
  /** Loads settings, version and the hand-off targets. */
  init: () => Promise<void>
  setTheme: (theme: StudioSettings['theme']) => Promise<void>
  patchSettings: (patch: Partial<StudioSettings>) => Promise<StudioSettings | undefined>
  chooseLibraryDir: () => Promise<void>
}

export const useApp = create<AppState>()((set, get) => ({
  page: 'create',
  settings: null,
  version: '',
  targets: {},
  setPage: (page) => set({ page }),
  init: async () => {
    const [settings, version, targets] = await Promise.all([
      guard(() => api().settings.get()),
      guard(() => api().app.version()),
      guard(() => api().handoff.targets())
    ])
    set({ settings: settings ?? get().settings, version: version ?? '', targets: targets ?? {} })
  },
  setTheme: async (theme) => {
    // Show it at once; the save follows.
    const current = get().settings
    if (current) set({ settings: { ...current, theme } })
    const saved = await get().patchSettings({ theme })
    // The save failed: show what is really stored.
    if (!saved && current && get().settings?.theme === theme) set({ settings: { ...get().settings!, theme: current.theme } })
  },
  patchSettings: async (patch) => {
    const next = await guard(() => api().settings.set(patch))
    if (next) set({ settings: next })
    return next
  },
  chooseLibraryDir: async () => {
    const before = get().settings?.libraryDir
    const next = await guard(() => api().settings.chooseLibraryDir())
    if (!next) return
    set({ settings: next })
    // Cancel gives the same folder back.
    if (before && next.libraryDir !== before) notifyInfo(`Library folder changed. Your earlier pictures are still in ${before}.`)
  }
}))
