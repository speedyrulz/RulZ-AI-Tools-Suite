// Dataset generator (0.74.0): the list of runs and the open run. Runs work in main; this store mirrors the open run from
// dataset:changed and dataset:item events, and the streaming text from dataset:delta.
import { create } from 'zustand'
import { toast } from 'sonner'
import type { DatasetCreate, DatasetRun, DatasetSummary, DatasetVerdict } from '@shared/dataset'
import { summarize } from '@shared/dataset'
import { errorMessage, invoke, on } from '../lib/api'
import { once } from '../lib/once'

interface DatasetStore {
  list: DatasetSummary[]
  /** The open run; null = the New run form. */
  run: DatasetRun | null
  /** Streaming text by item id (the open run only). */
  live: Record<string, string>
  init: () => Promise<void>
  open: (id: string | null) => Promise<void>
  create: (req: DatasetCreate) => Promise<boolean>
  start: () => Promise<void>
  stop: (now: boolean) => Promise<void>
  mark: (itemId: string, patch: { verdict?: DatasetVerdict; edited?: string | null }) => Promise<void>
  /** Rejects those of the outputs that are still undecided, with an Undo. */
  rejectMany: (itemIds: string[]) => Promise<void>
  retry: (itemIds: string[]) => Promise<void>
  remove: (id: string) => Promise<void>
}

/** The last run the user opened wins; the late answer for an earlier one is dropped. */
let openSeq = 0

const fail = (what: string) => (e: unknown) => toast.error(`${what}: ${errorMessage(e)}`)

export const useDataset = create<DatasetStore>((set, get) => ({
  list: [],
  run: null,
  live: {},

  init: once(async () => {
    on('dataset:changed', (run) => {
      set((s) => ({
        list: s.list.some((x) => x.id === run.id) ? s.list.map((x) => (x.id === run.id ? summarize(run) : x)) : [summarize(run), ...s.list],
        run: s.run?.id === run.id ? run : s.run
      }))
    })
    on('dataset:item', ({ item, summary }) => {
      set((s) => {
        const next: Partial<DatasetStore> = {
          list: s.list.map((x) => (x.id === summary.id ? summary : x)),
          run: s.run?.id === summary.id ? { ...s.run, status: summary.status, updatedAt: summary.updatedAt, items: s.run.items.map((i) => (i.id === item.id ? item : i)) } : s.run
        }
        // A finished item holds its own text; the streamed copy is only shown while it runs.
        if (item.state !== 'running' && item.id in s.live) {
          next.live = { ...s.live }
          delete next.live[item.id]
        }
        return next
      })
    })
    on('dataset:delta', (d) => {
      if (get().run?.id === d.id) set((s) => ({ live: { ...s.live, [d.itemId]: d.text } }))
    })
    try {
      set({ list: await invoke('dataset:list') })
    } catch (e) {
      fail('Could not read the dataset runs')(e)
    }
  }),

  open: async (id) => {
    const seq = ++openSeq
    if (!id) return set({ run: null, live: {} })
    try {
      const run = await invoke('dataset:get', id)
      if (seq === openSeq) set({ run, live: {} })
    } catch (e) {
      if (seq === openSeq) fail('Could not open the run')(e)
    }
  },

  create: async (req) => {
    const seq = ++openSeq
    try {
      const run = await invoke('dataset:create', req)
      set((s) => ({ ...(seq === openSeq ? { run, live: {} } : {}), list: [summarize(run), ...s.list.filter((x) => x.id !== run.id)] }))
      await invoke('dataset:start', run.id)
      return true
    } catch (e) {
      toast.error(errorMessage(e))
      return false
    }
  },

  start: async () => {
    const id = get().run?.id
    if (id) await invoke('dataset:start', id).catch(fail('Could not start'))
  },
  stop: async (now) => {
    const id = get().run?.id
    if (id) await invoke('dataset:stop', id, now).catch(fail('Could not stop'))
  },
  mark: async (itemId, patch) => {
    const id = get().run?.id
    if (id) await invoke('dataset:mark', id, itemId, patch).catch(fail('Could not save'))
  },
  rejectMany: async (itemIds) => {
    const id = get().run?.id
    if (!id) return
    try {
      const changed = await invoke('dataset:markMany', id, itemIds, null, 'reject')
      if (!changed.length) return
      toast.success(`Rejected ${changed.length.toLocaleString()} output${changed.length === 1 ? '' : 's'}.`, {
        // The run it was done in, also when another one is open by now.
        action: { label: 'Undo', onClick: () => void invoke('dataset:markMany', id, changed, 'reject', null).catch(fail('Could not undo')) }
      })
    } catch (e) {
      fail('Could not save')(e)
    }
  },
  retry: async (itemIds) => {
    const id = get().run?.id
    if (id) await invoke('dataset:retry', id, itemIds).catch(fail('Could not write it again'))
  },
  remove: async (id) => {
    try {
      await invoke('dataset:delete', id)
      set((s) => ({ list: s.list.filter((x) => x.id !== id), run: s.run?.id === id ? null : s.run }))
    } catch (e) {
      fail('Could not delete the run')(e)
    }
  }
}))
