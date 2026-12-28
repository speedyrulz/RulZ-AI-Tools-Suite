// The llama.cpp updater in Settings: its status and log, kept current by engineUpdate:changed and engineUpdate:log.
// The work runs in the main process (src/main/engine/updater.ts).
import { create } from 'zustand'
import { toast } from 'sonner'
import { applyLogLine, applyLogSnapshot, type EngineCleanupItem, type EngineLogLine, type EngineLogView, type EngineSwitchTarget, type EngineUpdateStatus } from '@shared/engineUpdate'
import { errorMessage, invoke, on } from '../lib/api'
import { lineBatch } from '../lib/logLines'
import { once } from '../lib/once'
import { useApp } from './app'

/**
 * Takes a status unless it is older than the one shown (an invoke's answer can arrive after a newer event). A new
 * runId means a new update was accepted: its log starts empty.
 */
function nextStatus(s: { status: EngineUpdateStatus | null; logView: EngineLogView }, status: EngineUpdateStatus): Partial<{ status: EngineUpdateStatus; log: string[]; logView: EngineLogView }> {
  if (s.status && status.seq <= s.status.seq) return {}
  if (!s.status || status.runId === s.status.runId || s.logView.runId === status.runId) return { status }
  const logView = { lines: [], runId: status.runId, lastIndex: 0 }
  return { status, log: logView.lines, logView }
}

/** The log state after a line event or the snapshot. */
function withLog(logView: EngineLogView): { log: string[]; logView: EngineLogView } {
  return { log: logView.lines, logView }
}

interface EngineUpdateState {
  status: EngineUpdateStatus | null
  log: string[]
  /** The log with its run and the index of its last line (main numbers the lines of each run). */
  logView: EngineLogView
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
  logView: { lines: [], runId: 0, lastIndex: 0 },
  checking: false,
  sizing: false,
  unloadPrompt: null,

  init: once(async () => {
    on('engineUpdate:changed', (status) => set((s) => nextStatus(s, status)))
    // A build prints thousands of lines. One that waited here while a new update emptied the log belongs to the older run.
    const lines = lineBatch<EngineLogLine>((add) => set((s) => withLog(add.filter((e) => e.runId >= s.logView.runId).reduce(applyLogLine, s.logView))))
    on('engineUpdate:log', lines.push)
    try {
      const status = await invoke('engineUpdate:status')
      set((s) => nextStatus(s, status))
      // Lines that events brought after the snapshot was taken (higher index) are kept after it. A log of an older run
      // than the one shown now is not applied.
      const log = await invoke('engineUpdate:log')
      set((s) => (s.status ? withLog(applyLogSnapshot(s.logView, log, s.status.runId)) : {}))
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
