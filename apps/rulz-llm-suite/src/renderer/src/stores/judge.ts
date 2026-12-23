// Judge model (0.76.0): the judge jobs running in main and the judge setup you last used. Verdicts go straight into the
// compare session or the benchmark run they belong to.
import { create } from 'zustand'
import { toast } from 'sonner'
import { DEFAULT_JUDGE_CRITERIA, type JudgeItem, type JudgeProgress, type JudgeSource } from '@shared/judge'
import { errorMessage, invoke, on } from '../lib/api'
import { once } from '../lib/once'
import { useCompare } from './compare'
import { useWbench } from './wbench'

export interface JudgeSetup {
  modelId: string
  criteria: string
  bothOrders: boolean
}

const SETUP_KEY = 'rulz.judgeSetup'

function loadSetup(): JudgeSetup {
  try {
    const raw = JSON.parse(localStorage.getItem(SETUP_KEY) ?? 'null') as Partial<JudgeSetup> | null
    if (raw && typeof raw === 'object') {
      return {
        modelId: typeof raw.modelId === 'string' ? raw.modelId : '',
        criteria: typeof raw.criteria === 'string' ? raw.criteria : DEFAULT_JUDGE_CRITERIA,
        bothOrders: raw.bothOrders !== false
      }
    }
  } catch {
    // a damaged entry reads as none
  }
  return { modelId: '', criteria: DEFAULT_JUDGE_CRITERIA, bothOrders: true }
}

export const jobKey = (source: JudgeSource, sourceId: string): string => `${source}:${sourceId}`

interface JudgeStore {
  /** Jobs by source key (running ones, and the last ended one until it is dismissed). */
  jobs: Record<string, JudgeProgress>
  setup: JudgeSetup
  init: () => Promise<void>
  saveSetup: (setup: JudgeSetup) => void
  start: (source: JudgeSource, sourceId: string, items: JudgeItem[]) => Promise<boolean>
  stop: (source: JudgeSource, sourceId: string) => void
  dismiss: (source: JudgeSource, sourceId: string) => void
}

export const useJudge = create<JudgeStore>((set, get) => ({
  jobs: {},
  setup: loadSetup(),

  init: once(async () => {
    on('judge:progress', (p) => {
      set((s) => ({ jobs: { ...s.jobs, [jobKey(p.source, p.sourceId)]: p } }))
      if (p.ended && typeof p.ended === 'object') toast.error(`The judge stopped: ${p.ended.error}`)
    })
    on('judge:verdict', (v) => {
      if (v.source === 'compare') useCompare.getState().setJudge(v.sourceId, v.key, v.verdict)
      else useWbench.getState().setJudge(v.sourceId, v.key, v.verdict)
    })
    try {
      const active = await invoke('judge:active')
      set((s) => ({ jobs: { ...s.jobs, ...Object.fromEntries(active.map((p) => [jobKey(p.source, p.sourceId), p])) } }))
    } catch {
      // nothing running is the same as not knowing here
    }
  }),

  saveSetup: (setup) => {
    set({ setup })
    try {
      localStorage.setItem(SETUP_KEY, JSON.stringify(setup))
    } catch {
      // not kept: fine
    }
  },

  start: async (source, sourceId, items) => {
    const { setup } = get()
    if (!setup.modelId) {
      toast.error('Pick a judge model first.')
      return false
    }
    if (!items.length) {
      toast('There is nothing left to judge.')
      return false
    }
    try {
      await invoke('judge:start', { source, sourceId, modelId: setup.modelId, criteria: setup.criteria, bothOrders: setup.bothOrders, items })
      return true
    } catch (e) {
      toast.error(`Could not start the judge: ${errorMessage(e)}`)
      return false
    }
  },

  stop: (source, sourceId) => {
    const job = get().jobs[jobKey(source, sourceId)]
    if (job && !job.ended) void invoke('judge:stop', job.jobId).catch(() => undefined)
  },

  dismiss: (source, sourceId) => {
    set((s) => {
      const jobs = { ...s.jobs }
      delete jobs[jobKey(source, sourceId)]
      return { jobs }
    })
  }
}))
