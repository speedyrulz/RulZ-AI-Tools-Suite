// Keeps the app's GPU order (see gpuOrder.ts) in gpu-order.json in the app's data folder.
import type { BenchmarkRun } from '@shared/benchmark'
import { readJson, writeJsonAtomic } from '../util/jsonFile'
import { asListed, canOrder, cleanRemembered, orderGpus, seedFromRuns, type GpuRow, type OrderedGpus, type RememberedGpu } from './gpuOrder'

export interface GpuOrderDeps {
  path: string
  /** The saved benchmark runs, newest first; asked only when no order is remembered yet. */
  benchRuns: () => Promise<BenchmarkRun[]>
  /** The app's own environment; injectable for tests. */
  env?: NodeJS.ProcessEnv
}

export class GpuOrderStore {
  private remembered: RememberedGpu[] | null = null
  private loaded = false
  /** Off for the rest of the run when the benchmarks could not be read: a later start may still seed from them. */
  private save = true
  /** The last write failed: the next reading tries again. */
  private unsaved = false
  /** What the first reading of several cards allowed, for the whole run: one odd reading must not renumber the cards. */
  private ordering: boolean | null = null

  constructor(private readonly deps: GpuOrderDeps) {}

  /**
   * Numbers one reading of nvidia-smi; null when it cannot be numbered for now: the saved order cannot be read (a locked file),
   * or a card that was told apart before has no uuid this time. A guess could be the wrong way round. Never
   * rejects. HardwareMonitor calls it for one reading at a time.
   */
  async number(rows: readonly GpuRow[]): Promise<OrderedGpus | null> {
    const env = this.deps.env ?? process.env
    const can = canOrder(rows, env)
    if (rows.length > 1) {
      this.ordering ??= can
      if (!this.ordering) return { gpus: asListed(rows), remembered: this.remembered, visibleDevices: null }
      if (!can) return null
    }
    // An empty answer after a good one: like a failed reading.
    if (!rows.length && this.ordering) return null
    if (!can) return orderGpus(rows, this.remembered, env)
    if (!this.loaded) {
      try {
        this.remembered = cleanRemembered(await readJson<unknown>(this.deps.path, null))
        this.loaded = true
      } catch (err) {
        console.error('Could not read the saved GPU order:', err)
        return null
      }
    }
    const before = this.remembered
    const result = orderGpus(rows, before ?? (await this.seed(rows)), env)
    this.remembered = result.remembered
    // Not awaited: a slow disk must not hold up the reading.
    if (this.save && (this.unsaved || this.remembered !== before)) {
      const retry = this.unsaved
      this.unsaved = false
      writeJsonAtomic(this.deps.path, this.remembered).catch((err) => {
        this.unsaved = true
        if (!retry) console.error('Could not save the GPU order; it is tried again:', err)
      })
    }
    return result
  }

  private async seed(rows: readonly GpuRow[]): Promise<RememberedGpu[] | null> {
    try {
      return seedFromRuns(rows, await this.deps.benchRuns())
    } catch (err) {
      this.save = false
      console.error("Could not read the benchmarks for the GPU order; nvidia-smi's order is used for now:", err)
      return null
    }
  }
}
