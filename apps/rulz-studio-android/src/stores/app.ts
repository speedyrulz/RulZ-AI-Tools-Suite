import { create } from 'zustand'
import { loadPref, savePref } from '../lib/native'

export type Theme = 'dark' | 'light'

interface AppState {
  /** This phone's look (dark by default). */
  theme: Theme
  /** The computer answered at least once since the computer was chosen. */
  connectedOnce: boolean
  init: () => Promise<void>
  setTheme: (theme: Theme) => Promise<void>
}

export const useApp = create<AppState>((set) => ({
  theme: 'dark',
  connectedOnce: false,

  init: async () => {
    const saved = await loadPref<string>('theme', 'dark')
    const theme: Theme = saved === 'light' ? 'light' : 'dark'
    set({ theme })
    applyTheme(theme)
  },

  setTheme: async (theme) => {
    set({ theme })
    applyTheme(theme)
    await savePref('theme', theme)
  }
}))

export function applyTheme(theme: Theme): void {
  document.documentElement.classList.toggle('dark', theme === 'dark')
}
