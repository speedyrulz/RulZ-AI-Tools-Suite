// Keeps the app's GPU order (see gpuOrder.ts) in gpu-order.json in the app's data folder.
import type { BenchmarkRun } from '@shared/benchmark'
import { readJson, writeJsonAtomic } from '../util/jsonFile'
import { canOrder, cleanRemembered, orderGpus, seedFromRuns, type GpuRow, type OrderedGpus, type RememberedGpu } from './gpuOrder'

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

  constructor(private readonly deps: GpuOrderDeps) {}

  /**
   * Numbers one reading of nvidia-smi; null while the saved order cannot be read (a locked file), since a guess could be the
   * wrong way round. Never rejects. HardwareMonitor calls it for one reading at a time.
   */
  async number(rows: readonly GpuRow[]): Promise<OrderedGpus | null> {
    const env = this.deps.env ?? process.env
    if (!canOrder(rows, env)) return orderGpus(rows, this.remembered, env)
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
    if (this.save && this.remembered !== before) {
      writeJsonAtomic(this.deps.path, this.remembered).catch((err) => console.error('Could not save the GPU order:', err))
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
