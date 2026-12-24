// Messages between LoraMergeService and the merge worker thread.
import type { LoraBlockTable, LoraMergeRecipe, LoraRankTable } from '@shared/loraMerge'

export interface LoraWorkerRequest {
  inputs: Array<{ name: string; path: string; weight: number; blocks?: Record<string, number> }>
  recipe: LoraMergeRecipe
  /** Windows path the merged file is written to (inside this job's staging folder). */
  outPath: string
  appVersion: string
  /** Header SHA-256 of each input, in order (null when unknown); stored in the saved metadata. */
  inputHeaderSha256: Array<string | null>
  /** This worker's own file, for the threads it starts; without it everything runs on one. */
  workerPath?: string
  /** Number of helper threads, 0 for none. Default: what suits the machine (helperCount). */
  helpers?: number
}

export interface LoraWorkerDone {
  type: 'done'
  sizeBytes: number
  modules: number
  rank: { min: number; max: number }
  energyKept: { mean: number; min: number } | null
  verify: { ok: boolean; message: string }
  /** The metadata the file was saved with (key "rulz_model_merger" holds the record JSON). */
  metadata: Record<string, string>
  /** Layers that helper threads worked out (0 when all of it ran on one thread). */
  helperLayers?: number
}

export type LoraWorkerMessage =
  | { type: 'progress'; done: number; total: number }
  | LoraWorkerDone
  | { type: 'error'; message: string }

/** Computes a rank table instead of a merge (the worker tells the two apart by `kind`). */
export interface RankTableWorkerRequest {
  kind: 'rankTable'
  inputs: Array<{ name: string; path: string; weight: number; blocks?: Record<string, number> }>
  /** The rank chosen on the page; its row is always in the table. */
  rank: number
  workerPath?: string
  helpers?: number
}

export type RankTableWorkerMessage =
  | { type: 'progress'; done: number; total: number }
  | { type: 'tableDone'; table: LoraRankTable; helperLayers?: number }
  | { type: 'error'; message: string }

/** Computes the block table (only the inner products per block; weights and block strengths stay on the page). */
export interface BlockTableWorkerRequest {
  kind: 'blockTable'
  inputs: Array<{ name: string; path: string }>
  workerPath?: string
  helpers?: number
}

export type BlockTableWorkerMessage =
  | { type: 'progress'; done: number; total: number }
  | { type: 'blockTableDone'; table: LoraBlockTable; helperLayers?: number }
  | { type: 'error'; message: string }
