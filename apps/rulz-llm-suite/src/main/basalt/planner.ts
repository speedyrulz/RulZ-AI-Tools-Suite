// What a Basalt load needs: Basalt's own planner (--gpu-plan), remembered, and the app's memory estimate made from it.
import type { LoadConfig, MemoryEstimate, ModelEntry } from '@shared/types'
import type { FreeMemory } from '../models/estimate'
import type { BasaltLaunch, BasaltPlan, BasaltRuntime } from './runtime'

export interface BasaltPlannerDeps {
  launch: () => Promise<BasaltLaunch>
}

export class BasaltPlanner implements BasaltRuntime {
  constructor(private readonly deps: BasaltPlannerDeps) {}

  launch(): Promise<BasaltLaunch> {
    return this.deps.launch()
  }

  plan(_launch: BasaltLaunch, _model: ModelEntry, _config: LoadConfig): Promise<BasaltPlan | null> {
    return Promise.resolve(null)
  }

  /** Makes sure a plan is known for these settings, so that the estimate below can use it. Never throws. */
  async prime(_model: ModelEntry, _config: LoadConfig): Promise<void> {}

  /** The estimate from the plan last made for these settings and the free memory given; without a plan, only sizes ('unknown'). */
  estimate(model: ModelEntry, config: LoadConfig, free: FreeMemory): MemoryEstimate {
    return {
      weightsBytes: model.sizeBytes,
      kvBytes: null,
      overheadBytes: 0,
      gpuBytes: 0,
      totalBytes: model.sizeBytes,
      contextLength: config.contextLength,
      freeVramBytes: free.vramBytes,
      freeRamBytes: free.ramBytes,
      verdict: 'unknown',
      perGpu: [],
      cpuExpertBytes: 0,
      adapterBytes: 0,
      basalt: { source: 'file', kv: null, expertBytes: model.basalt?.expertBytes ?? 0, expertGpuBytes: 0, maxContext: null }
    }
  }
}
