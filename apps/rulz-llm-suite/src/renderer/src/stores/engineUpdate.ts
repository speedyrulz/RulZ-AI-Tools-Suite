// The llama.cpp updater in Settings: its status and log, kept current by engineUpdate:changed and engineUpdate:log.
// The work runs in the main process (src/main/engine/updater.ts).
import { create } from 'zustand'
import { toast } from 'sonner'
import type { EngineCleanupItem, EngineSwitchTarget, EngineUpdateStatus } from '@shared/engineUpdate'
import { errorMessage, invoke, on } from '../lib/api'
import { once } from '../lib/once'
import { useApp } from './app'

const LOG_MAX = 3000

interface EngineUpdateState {
  status: EngineUpdateStatus | null
  log: string[]
  checking: boolean
  /** Models to unload before a switch can go ahead (the window asks "Unload all and switch"). */
  unloadPrompt: { target: EngineSwitchTarget; names: string[] } | null
  init: () => Promise<void>
  check: () => Promise<void>
  /** True when the update started. */
  start: (build: number, addUpstream: boolean) => Promise<boolean>
  cancel: () => Promise<void>
  switchTo: (target: EngineSwitchTarget, unloadFirst?: boolean) => Promise<void>
  dismissUnload: () => void
  cleanupList: () => Promise<EngineCleanupItem[]>
  cleanup: (dirs: string[]) => Promise<void>
}

export const useEngineUpdate = create<EngineUpdateState>((set, get) => ({
  status: null,
  log: [],
  checking: false,
  unloadPrompt: null,

  init: once(async () => {
    on('engineUpdate:changed', (status) => set({ status }))
    on('engineUpdate:log', (line) =>
      set((s) => {
        const log = [...s.log, line]
        return { log: log.length > LOG_MAX ? log.slice(-LOG_MAX) : log }
      })
    )
    try {
      const [status, log] = await Promise.all([invoke('engineUpdate:status'), invoke('engineUpdate:log')])
      set({ status, log })
    } catch (e) {
      toast.error(`Could not read the llama.cpp updater's state: ${errorMessage(e)}`)
    }
  }),

  check: async () => {
    if (get().checking) return
    set({ checking: true })
    try {
      set({ status: await invoke('engineUpdate:check') })
    } catch (e) {
      toast.error(`Could not check for a llama.cpp update: ${errorMessage(e)}`)
    } finally {
      set({ checking: false })
    }
  },

  start: async (build, addUpstream) => {
    try {
      set({ log: [] })
      set({ status: await invoke('engineUpdate:start', { build, addUpstream }) })
      return true
    } catch (e) {
      toast.error(errorMessage(e))
      // The refusal may come from a fresh check (a newer release, a problem); show it.
      set({ status: await invoke('engineUpdate:status').catch(() => get().status) })
      return false
    }
  },

  cancel: async () => {
    await invoke('engineUpdate:cancel').catch((e) => toast.error(errorMessage(e)))
  },

  switchTo: async (target, unloadFirst = false) => {
    set({ unloadPrompt: null })
    try {
      const r = await invoke('engineUpdate:switch', target, unloadFirst)
      if (r.ok) {
        useApp.setState({ settings: r.settings, engine: r.info })
        toast.success(`Switched to llama-server ${r.info.version ?? ''}.`)
      } else if ('needsUnload' in r) {
        set({ unloadPrompt: { target, names: r.needsUnload } })
      } else {
        toast.error(r.error)
        void useApp.getState().refreshEngine()
      }
    } catch (e) {
      toast.error(errorMessage(e))
    }
    set({ status: await invoke('engineUpdate:status').catch(() => get().status) })
  },

  dismissUnload: () => set({ unloadPrompt: null }),

  cleanupList: async () => {
    try {
      return await invoke('engineUpdate:cleanupList')
    } catch (e) {
      toast.error(errorMessage(e))
      return []
    }
  },

  cleanup: async (dirs) => {
    try {
      const r = await invoke('engineUpdate:cleanup', dirs)
      if (r.removed.length) toast.success(`Moved ${r.removed.length} build folder${r.removed.length === 1 ? '' : 's'} to the Recycle Bin.`)
      for (const f of r.failed) toast.error(`${f.dir}: ${f.error}`)
    } catch (e) {
      toast.error(errorMessage(e))
    }
  }
}))
