// The computer's task queue for the open project (RulZ Coding Agent 0.29.0 or later): the same list and controls as the
// computer's window, followed live through 'queue:changed'.
import { create } from 'zustand'
import { toast } from 'sonner'
import type { QueueState } from '@shared/types'
import { errorMessage, invoke, on } from '../lib/api'
import { samePath } from '../lib/projectState'
import { queueAddProblem } from '../lib/queueLogic'
import { useWorkspace } from './workspace'

interface QueueStore {
  queue: QueueState | null
  /** Reads the open project's queue (after opening it or reconnecting). */
  load: () => Promise<void>
  /** False when it did not go in, so the typed text can stay. */
  add: (text: string) => Promise<boolean>
  remove: (id: string) => Promise<void>
  move: (id: string, delta: number) => Promise<void>
  /** `offMachineOk`: the owner's yes for a model on a rented computer or at OpenRouter. */
  start: (offMachineOk: boolean) => Promise<boolean>
  pause: () => Promise<void>
  stop: () => Promise<void>
  clearDone: () => Promise<void>
}

export const useQueue = create<QueueStore>((set, get) => {
  const path = (): string | undefined => useWorkspace.getState().project?.path
  const act = async (fn: (projectPath: string) => Promise<QueueState>): Promise<boolean> => {
    const p = path()
    if (!p) return false
    try {
      const next = await fn(p)
      if (samePath(path(), next.projectPath)) set({ queue: next })
      return true
    } catch (e) {
      toast.error(errorMessage(e))
      return false
    }
  }

  on('queue:changed', (state) => {
    if (samePath(path(), state.projectPath)) set({ queue: state })
  })

  return {
    queue: null,
    load: async () => {
      const p = path()
      if (!p) return set({ queue: null })
      // The queue of the project before this one must not stay while this one's is on its way.
      if (get().queue && !samePath(get().queue?.projectPath, p)) set({ queue: null })
      try {
        const q = await invoke('queue:state', p)
        if (samePath(path(), q.projectPath)) set({ queue: q })
      } catch {
        // An older computer, or the project closed meanwhile.
        if (!get().queue || !samePath(get().queue?.projectPath, p)) set({ queue: null })
      }
    },
    add: async (text) => {
      const problem = queueAddProblem(text, get().queue)
      if (problem) {
        toast.error(problem)
        return false
      }
      return act((p) => invoke('queue:add', p, text))
    },
    remove: async (id) => void (await act((p) => invoke('queue:remove', p, id))),
    move: async (id, delta) => void (await act((p) => invoke('queue:move', p, id, delta))),
    start: (offMachineOk) => act((p) => invoke('queue:start', p, offMachineOk)),
    pause: async () => void (await act((p) => invoke('queue:pause', p))),
    stop: async () => void (await act((p) => invoke('queue:stop', p))),
    clearDone: async () => void (await act((p) => invoke('queue:clearDone', p)))
  }
})
