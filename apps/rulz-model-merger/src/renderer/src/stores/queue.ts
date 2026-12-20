import { create } from 'zustand'
import { toast } from 'sonner'
import type { QueueAddRequest, QueueState } from '@shared/queue'
import { call, errText, invoke } from '../lib/api'
import { useApp } from './app'

interface QueueStore {
  state: QueueState | null
  /** A job is being added: a second press while this is true adds nothing (two quick clicks make one job). */
  adding: boolean
  /** Adds a job. Resolves true when it was added; a refusal is shown in a toast. */
  add: (req: QueueAddRequest) => Promise<boolean>
  start: () => Promise<void>
  /** "Pause after this job". */
  pause: () => Promise<void>
  /** Cancels the job going now. Resolves true when the main process answered. */
  cancelCurrent: () => Promise<boolean>
  remove: (id: string) => Promise<void>
  move: (id: string, dir: -1 | 1) => Promise<void>
  retry: (id: string) => Promise<void>
  clearFinished: () => Promise<void>
  setStopOnFailure: (value: boolean) => Promise<void>
  init: () => () => void
}

let stateSeq = 0

export const useQueue = create<QueueStore>((set, get) => {
  /** Keeps an answer or an event only when no newer one came in between (events and answers can cross). */
  const take = (s: QueueState | undefined): void => {
    const cur = get().state
    if (s && (!cur || s.rev >= cur.rev)) set({ state: s })
  }
  return {
    state: null,
    adding: false,

    add: async (req) => {
      if (get().adding) return false
      set({ adding: true })
      try {
        const s = await invoke('queue:add', structuredClone(req))
        take(s)
        toast.success('Added to the queue', {
          description: s.running ? undefined : 'Press Start queue to run it.',
          action: { label: 'Open queue', onClick: () => useApp.getState().setPage('queue') }
        })
        return true
      } catch (e) {
        toast.error(errText(e))
        return false
      } finally {
        set({ adding: false })
      }
    },

    start: async () => take(await call('queue:start')),
    pause: async () => take(await call('queue:pause')),
    cancelCurrent: async () => {
      const s = await call('queue:cancelCurrent')
      take(s)
      return !!s
    },
    remove: async (id) => take(await call('queue:remove', id)),
    move: async (id, dir) => take(await call('queue:move', id, dir)),
    retry: async (id) => take(await call('queue:retry', id)),
    clearFinished: async () => take(await call('queue:clearFinished')),
    setStopOnFailure: async (value) => take(await call('queue:setStopOnFailure', value)),

    init: () => {
      const seq = ++stateSeq
      const off = window.rulz.on('queue:state', (s) => take(s))
      void (async () => {
        const s = await call('queue:get')
        if (seq === stateSeq) take(s)
      })()
      return off
    }
  }
})
