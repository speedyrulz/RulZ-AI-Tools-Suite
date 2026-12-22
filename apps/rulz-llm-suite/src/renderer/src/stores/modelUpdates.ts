// Model update notices (0.71.0): the last comparison of the models with their Hugging Face repositories. The check and
// the update downloads run in main; this store mirrors the report that arrives as discover:updatesChanged events.
import { create } from 'zustand'
import { toast } from 'sonner'
import type { ModelUpdateReport, ModelUpdateStatus } from '@shared/discover'
import { errorMessage, invoke, on } from '../lib/api'
import { once } from '../lib/once'

interface ModelUpdatesStore {
  report: ModelUpdateReport
  /** Model ids whose update is being queued. */
  queuing: string[]
  init: () => Promise<void>
  /** Checks every model, or one. */
  check: (modelId?: string) => Promise<void>
  downloadUpdate: (modelId: string) => Promise<boolean>
}

const EMPTY: ModelUpdateReport = { models: [], skipped: 0, checkedAt: null, running: false }

export const useModelUpdates = create<ModelUpdatesStore>((set, get) => ({
  report: EMPTY,
  queuing: [],

  init: once(async () => {
    try {
      on('discover:updatesChanged', (report) => set({ report }))
      set({ report: await invoke('discover:updates') })
    } catch (e) {
      toast.error(`Could not read the model update list: ${errorMessage(e)}`)
    }
  }),

  check: async (modelId) => {
    try {
      const report = await invoke('discover:checkUpdates', modelId)
      set({ report })
      if (!modelId) {
        const n = report.models.filter((m) => m.state === 'updated').length
        const unknown = report.models.filter((m) => m.state === 'unknown').length
        const newer = n ? `${n} model${n === 1 ? ' has' : 's have'} a newer version on Hugging Face.` : ''
        if (unknown) toast.warning(`${newer} ${unknown} model${unknown === 1 ? '' : 's'} could not be checked.`.trim())
        else toast.success(newer || 'Every model is the newest version.')
      }
    } catch (e) {
      toast.error(`Could not check for updates: ${errorMessage(e)}`)
    }
  },

  downloadUpdate: async (modelId) => {
    if (get().queuing.includes(modelId)) return false
    set((s) => ({ queuing: [...s.queuing, modelId] }))
    try {
      const list = await invoke('discover:downloadUpdate', modelId)
      toast.success(`Downloading the update (${list.length} file${list.length === 1 ? '' : 's'}). Follow it on the Discover page.`)
      return true
    } catch (e) {
      toast.error(errorMessage(e))
      return false
    } finally {
      set((s) => ({ queuing: s.queuing.filter((id) => id !== modelId) }))
    }
  }
}))

/** A short sentence for a model's status. */
export function updateSummary(u: ModelUpdateStatus): string {
  if (u.state === 'unknown') return u.error ?? 'The repository could not be read.'
  const changed = u.files.filter((f) => f.state === 'changed')
  const removed = u.files.filter((f) => f.state === 'removed')
  if (u.state === 'updated') {
    const bySize = changed.every((f) => f.by === 'size')
    return `${changed.length} file${changed.length === 1 ? ' is' : 's are'} newer on Hugging Face${bySize ? ' (the size differs; the file did not come from Discover, so only sizes can be compared)' : ''}.`
  }
  if (u.state === 'removed') return `${removed.length} file${removed.length === 1 ? ' is' : 's are'} no longer in the repository. Yours still work.`
  return 'The newest version.'
}
