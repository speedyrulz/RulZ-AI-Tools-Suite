import { create } from 'zustand'
import { toast } from 'sonner'
import type { AppInfo } from '@shared/ipc'
import { chooseModel } from '@shared/modes'
import type { AppSettings, ConnectionInfo, ModelActivity, Theme } from '@shared/types'
import { errorMessage, invoke, on } from '../lib/api'
import { chosenRentalGone } from '../lib/modeLogic'
import { loadPref, savePref, setSystemBars } from '../lib/native'
import { link } from '../lib/remote'

interface AppState {
  /** The computer's settings (shared with its own window). */
  settings: AppSettings | null
  info: AppInfo | null
  /** The computer's connection to RulZ LLM Suite. */
  connection: ConnectionInfo
  activity: ModelActivity
  /** This phone's look (separate from the computer's). */
  theme: Theme
  init: () => Promise<void>
  /** Reloads everything from the computer after (re)connecting. */
  resync: () => Promise<void>
  /** Reads the computer's settings again: they can change there, and nothing tells the phone. Quiet when it fails. */
  refreshSettings: () => Promise<void>
  /** Saves on the computer; a refusal is shown. Whether it was saved. */
  updateSettings: (patch: Partial<AppSettings>) => Promise<boolean>
  setTheme: (theme: Theme) => Promise<void>
  reconnect: () => Promise<ConnectionInfo | null>
}

export const useApp = create<AppState>((set) => ({
  settings: null,
  info: null,
  connection: { status: 'checking', url: '', models: [] },
  activity: 'idle',
  theme: 'system',

  init: async () => {
    const theme = await loadPref<Theme>('theme', 'system')
    set({ theme })
    applyTheme(theme)
    on('server:changed', (connection) => set({ connection }))
    on('model:activity', (activity) => set({ activity }))
    on('project:changed', () => void useApp.getState().refreshSettings())
  },

  resync: async () => {
    const computer = link.target?.id
    try {
      const [settings, info, connection] = await Promise.all([invoke('settings:get'), invoke('app:info'), invoke('server:status')])
      set({ settings, info, connection })
    } catch (e) {
      // Another computer was chosen meanwhile (or none): the app closed that connection itself.
      if (link.target?.id === computer) toast.error(errorMessage(e))
    }
  },

  refreshSettings: async () => {
    const computer = link.target?.id
    try {
      const settings = await invoke('settings:get')
      // Another computer was chosen meanwhile: these are not its settings.
      if (link.target?.id === computer) set({ settings })
    } catch {
      // The last known ones stay; the next reconnect loads everything again.
    }
  },

  updateSettings: async (patch) => {
    try {
      set({ settings: await invoke('settings:update', patch) })
      return true
    } catch (e) {
      toast.error(`Could not save settings: ${errorMessage(e)}`)
      return false
    }
  },

  setTheme: async (theme) => {
    set({ theme })
    applyTheme(theme)
    await savePref('theme', theme)
  },

  reconnect: async () => {
    set((s) => ({ connection: { ...s.connection, status: 'checking' } }))
    try {
      const connection = await invoke('server:connect')
      set({ connection })
      return connection
    } catch (e) {
      toast.error(errorMessage(e))
      void invoke('server:status').then((connection) => set({ connection }), () => undefined)
      return null
    }
  }
}))

const media = window.matchMedia('(prefers-color-scheme: dark)')

export function isDarkTheme(theme: Theme): boolean {
  return theme === 'dark' || (theme === 'system' && media.matches)
}

export function applyTheme(theme: Theme): void {
  document.documentElement.classList.toggle('dark', isDarkTheme(theme))
  setSystemBars(isDarkTheme(theme))
}

media.addEventListener('change', () => {
  // With a fixed look too: an older WebView's status bar icons follow the phone (see systemBarsStyle). Once more a
  // moment later, because Android puts the icons' old colour back while it changes over.
  applyTheme(useApp.getState().theme)
  setTimeout(() => applyTheme(useApp.getState().theme), 500)
})

/**
 * The model the agent will use: the chosen one, or the server's best guess (never a rental's or an OpenRouter one; same rule
 * as the computer). A chosen model that was on a rental and is gone stays shown as chosen: the app says
 * so and does not use another one (see `chosenRentalGone`).
 */
export function activeModelId(settings: AppSettings | null, connection: ConnectionInfo): string {
  const chosen = settings?.model ?? ''
  const c = chooseModel(chosen, settings?.modelRental === true, connection.models, settings?.modelCloud === true)
  return c.ok ? c.model : chosen
}

export { chosenRentalGone }
