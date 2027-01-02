// Dataset generator (0.74.0): the list of runs and the open run. Runs work in main; this store mirrors the open run from
// dataset:changed and dataset:item events, and the streaming text from dataset:delta.
import { create } from 'zustand'
import { toast } from 'sonner'
import type { DatasetConfig, DatasetCreate, DatasetInput, DatasetJudgeRequest, DatasetRun, DatasetSummary, DatasetVerdict } from '@shared/dataset'
import { summarize } from '@shared/dataset'
import { DEFAULT_GRADE_CRITERIA } from '@shared/judge'
import { errorMessage, invoke, on } from '../lib/api'
import { once } from '../lib/once'

/** What was filled in on the New run form. `source` is the imported file, null = the pasted lines. */
export interface NewRunDraft {
  title: string
  inputs: DatasetInput[]
  pasted: string
  source: string | null
  config: DatasetConfig
}

interface DatasetStore {
  list: DatasetSummary[]
  /** The open run; null = the New run form. */
  run: DatasetRun | null
  /** Streaming text by item id (the open run only). */
  live: Record<string, string>
  /** The New run form; null = not touched. Kept until its run is made. */
  draft: NewRunDraft | null
  init: () => Promise<void>
  open: (id: string | null) => Promise<void>
  create: (req: DatasetCreate) => Promise<boolean>
  start: () => Promise<void>
  stop: (now: boolean) => Promise<void>
  mark: (itemId: string, patch: { verdict?: DatasetVerdict; edited?: string | null }) => Promise<void>
  /** Rejects those of the outputs that are still undecided, with an Undo. */
  rejectMany: (itemIds: string[]) => Promise<void>
  /** Starts the judge on the open run; false when it was refused. */
  judge: (req: DatasetJudgeRequest) => Promise<boolean>
  /** Accepts the judge's suggestions for those of the outputs that are still undecided, with an Undo. */
  acceptMany: (itemIds: string[], pick: 'keep' | 'reject') => Promise<void>
  retry: (itemIds: string[]) => Promise<void>
  remove: (id: string) => Promise<void>
}

/** The last run the user opened wins; the late answer for an earlier one is dropped. */
let openSeq = 0

const fail = (what: string) => (e: unknown) => toast.error(`${what}: ${errorMessage(e)}`)

const JUDGE_KEY = 'rulz.datasetJudge'

/** The judge used last, for a run that was not judged yet. */
export function loadJudgeSetup(): { modelId: string; criteria: string } {
  try {
    const raw = JSON.parse(localStorage.getItem(JUDGE_KEY) ?? 'null') as { modelId?: unknown; criteria?: unknown } | null
    return { modelId: typeof raw?.modelId === 'string' ? raw.modelId : '', criteria: typeof raw?.criteria === 'string' && raw.criteria.trim() ? raw.criteria : DEFAULT_GRADE_CRITERIA }
  } catch {
    // a damaged entry reads as none
    return { modelId: '', criteria: DEFAULT_GRADE_CRITERIA }
  }
}

/** One verdict for those of the outputs that are still undecided. The Undo takes back exactly what this changed. */
async function decideMany(id: string | undefined, itemIds: string[], to: 'keep' | 'reject'): Promise<void> {
  if (!id) return
  try {
    const changed = await invoke('dataset:markMany', id, itemIds, null, to)
    if (!changed.length) return
    toast.success(`${to === 'keep' ? 'Kept' : 'Rejected'} ${changed.length.toLocaleString()} output${changed.length === 1 ? '' : 's'}.`, {
      // The run it was done in, also when another one is open by now.
      action: { label: 'Undo', onClick: () => void invoke('dataset:markMany', id, changed, to, null).catch(fail('Could not undo')) }
    })
  } catch (e) {
    fail('Could not save')(e)
  }
}

export const useDataset = create<DatasetStore>((set, get) => ({
  list: [],
  run: null,
  live: {},
  draft: null,

  init: once(async () => {
    on('dataset:changed', (run) => {
      set((s) => ({
        list: s.list.some((x) => x.id === run.id) ? s.list.map((x) => (x.id === run.id ? summarize(run) : x)) : [summarize(run), ...s.list],
        run: s.run?.id === run.id ? run : s.run
      }))
    })
    on('dataset:item', ({ item, summary, judging }) => {
      set((s) => {
        const next: Partial<DatasetStore> = {
          list: s.list.map((x) => (x.id === summary.id ? summary : x)),
          run: s.run?.id === summary.id ? { ...s.run, status: summary.status, updatedAt: summary.updatedAt, ...(judging ? { judging } : {}), items: s.run.items.map((i) => (i.id === item.id ? item : i)) } : s.run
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
    const sent = get().draft
    try {
      const run = await invoke('dataset:create', req)
      set((s) => ({ ...(s.draft === sent ? { draft: null } : {}), ...(seq === openSeq ? { run, live: {} } : {}), list: [summarize(run), ...s.list.filter((x) => x.id !== run.id)] }))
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
  rejectMany: (itemIds) => decideMany(get().run?.id, itemIds, 'reject'),
  judge: async (req) => {
    const id = get().run?.id
    if (!id) return false
    try {
      await invoke('dataset:judge', id, req)
    } catch (e) {
      fail('Could not start the judge')(e)
      return false
    }
    try {
      localStorage.setItem(JUDGE_KEY, JSON.stringify({ modelId: req.modelId, criteria: req.criteria }))
    } catch {
      // not kept: fine
    }
    return true
  },
  acceptMany: (itemIds, pick) => decideMany(get().run?.id, itemIds, pick),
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
