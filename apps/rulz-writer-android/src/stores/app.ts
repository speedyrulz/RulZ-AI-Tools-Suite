import { SystemBars, SystemBarsStyle } from '@capacitor/core'
import { create } from 'zustand'
import type { Theme } from '@shared/types'
import { isNative, loadPref, savePref } from '../lib/native'
import { DEFAULT_LINE_SPACING, DEFAULT_TEXT_SIZE, parseLineSpacing, parseTextSize, type LineSpacing, type TextSize } from '../lib/readingPrefs'

interface AppState {
  /** This phone's look. */
  theme: Theme
  /** The computer answered at least once since the computer was chosen. */
  connectedOnce: boolean
  /**
   * The owner chose "Work offline" on the Connecting page: the pages are shown although the computer has not answered.
   * Cleared by a connection and by choosing another computer.
   */
  offline: boolean
  /** The chosen computer has a project on this phone that can be opened without it (kept up to date by stores/offline.ts). */
  hasCopy: boolean
  /** Size and spacing of the text in the writing editors and adventure passages. */
  textSize: TextSize
  lineSpacing: LineSpacing
  init: () => Promise<void>
  setOffline: (offline: boolean) => void
  setTheme: (theme: Theme) => Promise<void>
  setTextSize: (size: TextSize) => Promise<void>
  setLineSpacing: (spacing: LineSpacing) => Promise<void>
}

export const useApp = create<AppState>((set) => ({
  theme: 'dark',
  connectedOnce: false,
  offline: false,
  hasCopy: false,
  textSize: DEFAULT_TEXT_SIZE,
  lineSpacing: DEFAULT_LINE_SPACING,

  init: async () => {
    const theme = await loadPref<Theme>('theme', 'dark')
    set({ theme })
    applyTheme(theme)
    const [textSize, lineSpacing] = await Promise.all([loadPref<unknown>('textSize', null), loadPref<unknown>('lineSpacing', null)])
    set({ textSize: parseTextSize(textSize), lineSpacing: parseLineSpacing(lineSpacing) })
  },

  setOffline: (offline) => set({ offline }),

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

/**
 * Whether the page itself is behind the clock and the gesture bar: from Android 15, with WebView 140 or later. Else there
 * is a strip in the phone's own light or dark colour, which the phone's choice of icons fits already.
 */
export function drawsBehindBars(userAgent: string): boolean {
  const version = (name: string): number => Number(new RegExp(`${name}[ /](\\d+)`).exec(userAgent)?.[1] ?? 0)
  return version('Android') >= 15 && version('Chrome') >= 140
}

export function applyTheme(theme: Theme): void {
  const dark = isDarkTheme(theme)
  document.documentElement.classList.toggle('dark', dark)
  // The phone picks the colour of its icons by its own setting, not by the app's look.
  if (isNative && drawsBehindBars(navigator.userAgent)) {
    void SystemBars.setStyle({ style: dark ? SystemBarsStyle.Dark : SystemBarsStyle.Light }).catch(() => undefined)
  }
}

media.addEventListener('change', () => {
  if (useApp.getState().theme === 'system') applyTheme('system')
})
