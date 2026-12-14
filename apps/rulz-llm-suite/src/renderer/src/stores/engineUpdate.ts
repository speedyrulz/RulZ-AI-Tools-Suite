// The llama.cpp updater in Settings: its status and log, kept current by engineUpdate:changed and engineUpdate:log.
// The work runs in the main process (src/main/engine/updater.ts).
import { create } from 'zustand'
import { toast } from 'sonner'
import type { EngineCleanupItem, EngineSwitchTarget, EngineUpdateStatus } from '@shared/engineUpdate'
import { errorMessage, invoke, on } from '../lib/api'
import { once } from '../lib/once'
import { useApp } from './app'

const LOG_MAX = 3000

/**
 * Takes a status unless it is older than the one shown (an invoke's answer can arrive after a newer event). A new
 * runId means a new update was accepted: its log starts empty.
 */
function nextStatus(s: { status: EngineUpdateStatus | null; log: string[] }, status: EngineUpdateStatus): Partial<{ status: EngineUpdateStatus; log: string[] }> {
  if (s.status && status.seq <= s.status.seq) return {}
  return s.status && status.runId !== s.status.runId ? { status, log: [] } : { status }
}

interface EngineUpdateState {
  status: EngineUpdateStatus | null
  log: string[]
  checking: boolean
  /** Clean up is listing (and sizing) the folders. */
  sizing: boolean
  /** Models to unload before a switch can go ahead (the window asks "Unload all and switch"). */
  unloadPrompt: { target: EngineSwitchTarget; names: string[] } | null
  init: () => Promise<void>
  check: () => Promise<void>
  /** True when the update started. */
  start: (build: number, addUpstream: boolean) => Promise<boolean>
  cancel: () => Promise<void>
  switchTo: (target: EngineSwitchTarget, unloadFirst?: boolean) => Promise<void>
  dismissUnload: () => void
  /** null when it is already running or failed (after a toast). */
  cleanupList: () => Promise<EngineCleanupItem[] | null>
  cleanup: (dirs: string[]) => Promise<void>
}

export const useEngineUpdate = create<EngineUpdateState>((set, get) => ({
  status: null,
  log: [],
  checking: false,
  sizing: false,
  unloadPrompt: null,

  init: once(async () => {
    on('engineUpdate:changed', (status) => set((s) => nextStatus(s, status)))
    on('engineUpdate:log', (line) =>
      set((s) => {
        const log = [...s.log, line]
        return { log: log.length > LOG_MAX ? log.slice(-LOG_MAX) : log }
      })
    )
    try {
      const status = await invoke('engineUpdate:status')
      set((s) => nextStatus(s, status))
      // Log lines sent before this answer are in it (IPC keeps order); later ones are appended as they come. A log of an
      // older run than the one shown now is not applied.
      const log = await invoke('engineUpdate:log')
      set((s) => (s.status && log.runId === s.status.runId ? { log: log.lines.slice(-LOG_MAX) } : {}))
    } catch (e) {
      toast.error(`Could not read the llama.cpp updater's state: ${errorMessage(e)}`)
    }
  }),

  check: async () => {
    const st = get().status
    if (get().checking || st?.switching || st?.running || st?.cleaning) return
    set({ checking: true })
    try {
      const status = await invoke('engineUpdate:check')
      set((s) => nextStatus(s, status))
    } catch (e) {
      toast.error(`Could not check for a llama.cpp update: ${errorMessage(e)}`)
    } finally {
      set({ checking: false })
    }
  },

  start: async (build, addUpstream) => {
    if (get().checking) return false
    try {
      // The log is cleared when the accepted update's status (a new runId) arrives, not before: a refusal keeps it.
      const status = await invoke('engineUpdate:start', { build, addUpstream })
      set((s) => nextStatus(s, status))
      return true
    } catch (e) {
      toast.error(errorMessage(e))
      // The refusal may come from a fresh check (a newer release, a problem); show it.
      const status = await invoke('engineUpdate:status').catch(() => null)
      if (status) set((s) => nextStatus(s, status))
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
    const status = await invoke('engineUpdate:status').catch(() => null)
    if (status) set((s) => nextStatus(s, status))
  },

  dismissUnload: () => set({ unloadPrompt: null }),

  cleanupList: async () => {
    if (get().sizing) return null
    set({ sizing: true })
    try {
      return await invoke('engineUpdate:cleanupList')
    } catch (e) {
      toast.error(errorMessage(e))
      return null
    } finally {
      set({ sizing: false })
    }
  },

  cleanup: async (dirs) => {
    if (get().sizing) return
    try {
      const r = await invoke('engineUpdate:cleanup', dirs)
      if (r.removed.length) toast.success(`Moved ${r.removed.length} build folder${r.removed.length === 1 ? '' : 's'} to the Recycle Bin.`)
      for (const f of r.failed) toast.error(`${f.dir}: ${f.error}`)
    } catch (e) {
      toast.error(errorMessage(e))
    }
  }
}))
