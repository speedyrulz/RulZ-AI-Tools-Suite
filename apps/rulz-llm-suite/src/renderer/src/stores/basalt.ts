// Basalt, the second engine for models on this PC (@shared/basalt): its status, and the log of an install or set-up, both
// kept current by the main process (src/main/basalt/service.ts), which does the work.
import { create } from 'zustand'
import { toast } from 'sonner'
import type { BasaltStatus } from '@shared/basalt'
import { errorMessage, invoke, on } from '../lib/api'
import { once } from '../lib/once'

const LOG_LINES = 500

interface BasaltState {
  /** Null until the main process has answered the first time. */
  status: BasaltStatus | null
  log: string[]
  /** GitHub is asked for the newest release. */
  checking: boolean
  /** Basalt is looked at (its files and its own check), which takes some seconds. */
  looking: boolean
  /** It is being deleted. */
  removing: boolean
  /** Asks for the status the first time; after that it comes by itself. Everything that shows it calls this. */
  load: () => Promise<void>
  refresh: () => Promise<void>
  check: () => Promise<void>
  install: () => Promise<void>
  prepare: () => Promise<void>
  cancel: () => Promise<void>
  remove: () => Promise<void>
}

export const useBasalt = create<BasaltState>((set, get) => {
  /** Takes a status unless it is older than the one shown: an answer can arrive after a newer event. */
  const take = (status: BasaltStatus | null): void =>
    set((s) => {
      if (!status || (s.status && status.seq < s.status.seq)) return {}
      // A run that starts has a new log.
      return status.busy && !s.status?.busy ? { status, log: [] } : { status }
    })

  /** Calls the main process, whose errors are sentences for the person. `flag` is on meanwhile. */
  const ask = async (channel: 'basalt:status' | 'basalt:refresh' | 'basalt:check' | 'basalt:install' | 'basalt:prepare' | 'basalt:remove', flag?: 'checking' | 'looking' | 'removing'): Promise<void> => {
    if (flag) set({ [flag]: true })
    try {
      take(await invoke(channel))
    } catch (e) {
      toast.error(errorMessage(e))
    } finally {
      if (flag) set({ [flag]: false })
    }
  }

  return {
    status: null,
    log: [],
    checking: false,
    // The page that shows it asks at once.
    looking: true,
    removing: false,

    load: once(async () => {
      on('basalt:changed', take)
      on('basalt:logLine', (line) => set((s) => ({ log: [...s.log, line].slice(-LOG_LINES) })))
      await ask('basalt:status', 'looking')
      // The window may have been opened in the middle of a run.
      const log = await invoke('basalt:log').catch(() => null)
      if (log?.length) set({ log })
    }),
    refresh: () => ask('basalt:refresh', 'looking'),
    check: async () => {
      if (!get().checking) await ask('basalt:check', 'checking')
    },
    install: () => ask('basalt:install'),
    prepare: () => ask('basalt:prepare'),
    cancel: () => invoke('basalt:cancel').catch((e) => void toast.error(errorMessage(e))),
    remove: () => ask('basalt:remove', 'removing')
  }
})
