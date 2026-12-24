// Load-settings benchmark runs: the saved list, kept current by bench:changed, and start/stop/delete.
// The run itself happens in the main process.
import { create } from 'zustand'
import { toast } from 'sonner'
import type { BenchActive, BenchmarkRequest, BenchmarkRun, BenchSeriesRequest } from '@shared/benchmark'
import { insertRunIfAbsent, mergeRun } from '../lib/bench'
import { errorMessage, invoke, on } from '../lib/api'
import { once } from '../lib/once'
import { aiBusyReason } from '../lib/aiBusy'
import { isRunning } from '../lib/adventure'
import { useAdventure } from './adventure'
import { WBENCH_BUSY, wbenchRunning } from '../lib/wbenchFlag'

interface BenchState {
  loaded: boolean
  /** Newest first. */
  runs: BenchmarkRun[]
  /** bench:start or bench:startSeries is being answered. */
  starting: boolean
  /** The benchmark in progress, as main reports it; it stays set between two models of a queue. */
  active: BenchActive | null
  /** The requests of the queues started since the app opened, by series id: what runs again for the models that did not finish. */
  queued: Record<string, BenchmarkRequest[]>
  init: () => Promise<void>
  /** The new run, or null (after a toast) when it was refused. */
  start: (req: BenchmarkRequest) => Promise<BenchmarkRun | null>
  /** Benchmarks several models one after another; the first run, or null (after a toast) when it was refused. */
  startSeries: (requests: BenchmarkRequest[]) => Promise<BenchmarkRun | null>
  /** Runs some models of a queue again with the same requests. */
  rerun: (seriesId: string, modelIds: string[]) => Promise<BenchmarkRun | null>
  stop: () => Promise<void>
  remove: (runId: string) => Promise<void>
}

/**
 * Whether a benchmark is active: the one check for "is a hardware benchmark running" in the window. True from the click on
 * Start until main has unloaded everything, also between two models of a queue, when no run is in progress.
 */
export function benchActive(s: Pick<BenchState, 'starting' | 'active' | 'runs'>): boolean {
  return s.starting || s.active !== null || activeBenchRun(s.runs) !== undefined
}

/** The run in progress, if any (one at a time). For showing it; whether a benchmark is active is benchActive. */
export function activeBenchRun(runs: BenchmarkRun[]): BenchmarkRun | undefined {
  return runs.find((r) => r.status === 'running')
}

export const useBench = create<BenchState>((set, get) => {
  /** Asks main to start, unless something else uses the model; a refusal is shown and gives null. */
  const launch = async (send: () => Promise<BenchmarkRun>): Promise<BenchmarkRun | null> => {
    if (benchActive(get())) return null
    if (wbenchRunning()) {
      toast(WBENCH_BUSY)
      return null
    }
    // The benchmark unloads every model on this PC, so it must not cut a reply, batch or Writing action short.
    // A reply from an OpenRouter model uses nothing here, so it does not count (opts.local).
    const busy = aiBusyReason(undefined, { local: true }) ?? (isRunning(useAdventure.getState().job) ? 'An adventure passage is being written.' : null)
    if (busy) {
      toast(busy)
      return null
    }
    set({ starting: true })
    try {
      const run = await send()
      set((s) => ({ runs: insertRunIfAbsent(s.runs, run) }))
      return run
    } catch (e) {
      toast.error(errorMessage(e))
      return null
    } finally {
      set({ starting: false })
    }
  }

  /** `all`: the requests of every model of the queue, kept for running some of them again. */
  const startQueue = async (req: BenchSeriesRequest, all: BenchmarkRequest[]): Promise<BenchmarkRun> => {
    const run = await invoke('bench:startSeries', req)
    const id = run.series?.id
    if (id) set((s) => ({ queued: { ...s.queued, [id]: all } }))
    return run
  }

  return {
    loaded: false,
    runs: [],
    starting: false,
    active: null,
    queued: {},

    init: once(async () => {
      // An event that arrives before the list is newer than the list's copy of that run, so merge.
      on('bench:changed', (run) => set((s) => ({ runs: mergeRun(s.runs, run) })))
      let told = false
      on('bench:activeChanged', (active) => {
        told = true
        set({ active })
      })
      // An event that arrived first is newer than this answer.
      void invoke('bench:active').then(
        (active) => {
          if (!told) set({ active: active ?? null })
        },
        () => undefined
      )
      try {
        const list = await invoke('bench:list')
        set((s) => ({ runs: list.reduce(insertRunIfAbsent, s.runs), loaded: true }))
      } catch (e) {
        set({ loaded: true })
        toast.error(`Could not read the benchmark runs: ${errorMessage(e)}`)
      }
    }),

    start: (req) => launch(() => invoke('bench:start', req)),

    startSeries: (requests) => launch(() => startQueue({ requests }, requests)),

    rerun: async (seriesId, modelIds) => {
      const all = get().queued[seriesId]
      const requests = (all ?? []).filter((r) => modelIds.includes(r.modelId))
      if (!requests.length) return null
      return launch(() => startQueue({ requests, series: { id: seriesId, modelIds: all.map((r) => r.modelId) } }, all))
    },

    stop: async () => {
      try {
        await invoke('bench:stop')
      } catch (e) {
        toast.error(`Could not stop the benchmark: ${errorMessage(e)}`)
      }
    },

    remove: async (runId) => {
      try {
        await invoke('bench:delete', runId)
        set((s) => ({ runs: s.runs.filter((r) => r.id !== runId) }))
      } catch (e) {
        toast.error(`Could not delete the benchmark run: ${errorMessage(e)}`)
      }
    }
  }
})
