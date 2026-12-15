import { create } from 'zustand'
import type { Theme } from '@shared/types'
import { loadPref, savePref } from '../lib/native'
import { DEFAULT_LINE_SPACING, DEFAULT_TEXT_SIZE, parseLineSpacing, parseTextSize, type LineSpacing, type TextSize } from '../lib/readingPrefs'

interface AppState {
  /** This phone's look. */
  theme: Theme
  /** The computer answered at least once since the computer was chosen. */
  connectedOnce: boolean
  /** Size and spacing of the text in the writing editors and adventure passages. */
  textSize: TextSize
  lineSpacing: LineSpacing
  init: () => Promise<void>
  setTheme: (theme: Theme) => Promise<void>
  setTextSize: (size: TextSize) => Promise<void>
  setLineSpacing: (spacing: LineSpacing) => Promise<void>
}

export const useApp = create<AppState>((set) => ({
  theme: 'dark',
  connectedOnce: false,
  textSize: DEFAULT_TEXT_SIZE,
  lineSpacing: DEFAULT_LINE_SPACING,

  init: async () => {
    const theme = await loadPref<Theme>('theme', 'dark')
    set({ theme })
    applyTheme(theme)
    const [textSize, lineSpacing] = await Promise.all([loadPref<unknown>('textSize', null), loadPref<unknown>('lineSpacing', null)])
    set({ textSize: parseTextSize(textSize), lineSpacing: parseLineSpacing(lineSpacing) })
  },

  setTextSize: async (textSize) => {
    set({ textSize })
    await savePref('textSize', textSize)
  },

  setLineSpacing: async (lineSpacing) => {
    set({ lineSpacing })
    await savePref('lineSpacing', lineSpacing)
  },

  setTheme: async (theme) => {
    set({ theme })
    applyTheme(theme)
    await savePref('theme', theme)
  }
}))

const media = window.matchMedia('(prefers-color-scheme: dark)')

export function isDarkTheme(theme: Theme): boolean {
  return theme === 'dark' || (theme === 'system' && media.matches)
}

export function applyTheme(theme: Theme): void {
  document.documentElement.classList.toggle('dark', isDarkTheme(theme))
}

media.addEventListener('change', () => {
  if (useApp.getState().theme === 'system') applyTheme('system')
})
