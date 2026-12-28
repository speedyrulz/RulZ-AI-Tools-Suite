// The seams between the parts of the Basalt engine (docs/basalt-design.md):
//   service.ts  installs it, looks at it (doctor) and says how to start it: BasaltLaunch
//   planner.ts  asks it what a load needs (--gpu-plan): BasaltPlan, and the app's memory estimate
//   launch.ts   turns load settings into the command line
//   api.ts      fits requests written for llama-server to it
//   pack.ts     reads .basalt files
// engine/instances.ts starts and stops the servers, for both engines.
import type { BasaltGpu } from '@shared/basalt'
import type { LoadConfig, ModelEntry } from '@shared/types'

/** A Basalt that can start models. */
export interface BasaltLaunch {
  exe: string
  /** The install root: the folder with serve/, data/ and .venv. */
  dir: string
  version: string | null
  /** engineEnv() with the cuBLAS folder on the PATH and nothing of another Python in it. For every child of Basalt. */
  env: NodeJS.ProcessEnv
  /** The options this version knows, without dashes (its data/flags.toml); null = the table could not be read. */
  flags: ReadonlySet<string> | null
  /** The cards in the app's order. */
  gpus: BasaltGpu[]
}

/** One card in a plan, in bytes. */
export interface BasaltPlanCard {
  /** The app's number of the card. */
  index: number
  freeBytes: number
  totalBytes: number
  reserveBytes: number
  /** What the load needs there whatever happens: weights, the KV of the whole context, work space, runtime, vision. */
  baseBytes: number
  /** The KV part of baseBytes. */
  kvBytes: number
  kvBytesPerToken: number
  /** The expert weights this card could hold at most (all of them, or its share of them). */
  expertBytes: number
  /** The room of the fewest experts this card must hold for the model to run at all. Absent = not known. */
  leastExpertBytes?: number
}

/** What Basalt says a load needs (--gpu-plan), for the settings it was asked about. */
export interface BasaltPlan {
  /** 'fits' = everything on the GPUs; 'ram' = it starts, some experts stay in RAM; 'no' = it would be refused. */
  verdict: 'fits' | 'ram' | 'no'
  why?: string
  kv: string | null
  contextLength: number
  cards: BasaltPlanCard[]
  expertBytes: number
  /** RAM the load takes besides the experts. */
  hostBytes: number
  /** The longest context that starts, per KV format. */
  largestContext: Record<string, number>
}

/** What a load and an estimate need from the installed Basalt; InstanceManager and index.ts see only this. */
export interface BasaltRuntime {
  /**
   * The Basalt to start models with. Throws a sentence that says what to do when there is none or it is not set up. `again`
   * (a load the person asked for): a remembered failure is not taken as the answer, Basalt is looked at once more.
   */
  launch(again?: boolean): Promise<BasaltLaunch>
  /**
   * Asks Basalt what loading `model` needs right now. Null when it cannot say (an old version, a model it has no plan for,
   * a failed run): the load then goes ahead and Basalt itself refuses what does not fit. Never throws.
   */
  plan(launch: BasaltLaunch, model: ModelEntry, config: LoadConfig): Promise<BasaltPlan | null>
  /** Has the plan ready that the memory estimate of these settings is made from. Never throws, and waits for a limited time only. */
  prime?(model: ModelEntry, config: LoadConfig): Promise<void>
}
