// The open project's task queue, as the main process keeps it (see main/agent/queue.ts). Every screen (this window
// and the phone) follows the same queue through 'queue:changed'.
import { create } from 'zustand'
import { toast } from 'sonner'
import type { PointedElement } from '@shared/pointed'
import type { QueueItem, QueueState } from '@shared/types'
import { errorMessage, invoke, on } from '../lib/api'
import { useWorkspace } from './workspace'

interface QueueStore {
  queue: QueueState | null
  load: (projectPath: string) => Promise<void>
  /** False when it did not go in, so the typed text can stay. */
  add: (text: string, pointed?: PointedElement[]) => Promise<boolean>
  remove: (id: string) => Promise<void>
  move: (id: string, delta: number) => Promise<void>
  /** `offMachineOk`: the owner's yes for a model on a rented computer or at OpenRouter. */
  start: (offMachineOk: boolean) => Promise<boolean>
  pause: () => Promise<void>
  stop: () => Promise<void>
  clearDone: () => Promise<void>
}

const samePath = (a: string | undefined, b: string | undefined): boolean => !!a && !!b && a.toLowerCase() === b.toLowerCase()

export const useQueue = create<QueueStore>((set, get) => {
  const path = (): string | undefined => useWorkspace.getState().project?.path
  /** Runs a queue request for the open project and shows its answer; errors become a toast. */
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
  // Another project opened (here or from the phone): its own queue.
  useWorkspace.subscribe((s, prev) => {
    if (s.project?.path === prev.project?.path) return
    set({ queue: null })
    if (s.project) void get().load(s.project.path)
  })

  return {
    queue: null,
    load: async (projectPath) => {
      try {
        const q = await invoke('queue:state', projectPath)
        if (samePath(path(), q.projectPath)) set({ queue: q })
      } catch {
        // The project closed meanwhile.
      }
    },
    add: (text, pointed) => act((p) => (pointed?.length ? invoke('queue:add', p, text, pointed) : invoke('queue:add', p, text))),
    remove: async (id) => void (await act((p) => invoke('queue:remove', p, id))),
    move: async (id, delta) => void (await act((p) => invoke('queue:move', p, id, delta))),
    start: (offMachineOk) => act((p) => invoke('queue:start', p, offMachineOk)),
    pause: async () => void (await act((p) => invoke('queue:pause', p))),
    stop: async () => void (await act((p) => invoke('queue:stop', p))),
    clearDone: async () => void (await act((p) => invoke('queue:clearDone', p)))
  }
})

/** Requests that can still be removed or moved (not started yet). */
export const queueWaiting = (i: QueueItem): boolean => i.status === 'waiting' || i.status === 'paused-here'
/** Requests that are over: done, stopped or failed. */
export const queueFinished = (i: QueueItem): boolean => i.status === 'done' || i.status === 'stopped' || i.status === 'failed'
