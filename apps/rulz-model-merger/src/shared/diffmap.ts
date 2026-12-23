// Compare models (Merge page, mode "Compare"): how much model B differs from model A, layer by layer.
//
// Computed by an app-owned Python script on Windows with the ComfyUI venv (diff_models.py), on the CPU only, as its own
// process. It reads both models the way ComfyUI does and changes nothing. Per weight both models have it reports
//   d2 = |B - A|^2, a2 = |A|^2, b2 = |B|^2, ab = <A, B>   (float64 sums over float32 chunks)
//   f2 = the expected |rounding noise|^2 of the pair, summed over both sides, or null when a side's format has no known
//        step (nvfp4 and others). int8 with a scale per row or tensor: cols * scale^2 / 12 per row and side, and rows
//        where both sides are int8 with scales within 2 % of each other share one grid (noise 0). Floats: step^2 / 12
//        per value and side, with the step of the stored type (bf16, fp16, fp8) at that value; the same float type and
//        scale on both sides, and fp32, count 0; scaled fp8 with nearly the same scale counts in part.
// Names are ComfyUI's own (relative to the diffusion model), so they match the block merge nodes' inputs by prefix.
import type { MergeSourceKind, ModelFileInfo } from './merge'

/** Version of the stored result. It is part of a result's identity. */
export const DIFF_FORMAT = 1
/** Stored results kept (the newest). */
export const DIFF_KEEP = 20

export interface DiffRecipe {
  kind: MergeSourceKind
  /** The base model. Name as in models/checkpoints or models/diffusion_models. */
  a: string
  /** The model compared with it. */
  b: string
}

export type DiffInspectRequest = DiffRecipe

export interface DiffLayer {
  /** ComfyUI's name of the weight. */
  n: string
  s: number[]
  d2: number
  a2: number
  b2: number
  ab: number
  /** Rounding noise to take off d2; null when it cannot be known. */
  f2: number | null
}

export interface DiffSummary {
  /** Weights both models have (the length of the layer list). */
  layers: number
  /** Of those, how many are exactly equal. */
  unchanged: number
  /** Weights only one of the two models has, and up to 5 names. */
  unmatched: number
  unmatchedSample: string[]
  /** A or B holds quantized weights. */
  quantized: boolean
  /** Fixed tables of the model that differ (ComfyUI's block merge cannot change those). */
  tables: number
  /** At least one weight is int8 in both models. */
  bothInt8: boolean
}

export interface DiffResult {
  summary: DiffSummary
  layers: DiffLayer[]
}

export interface DiffCheck {
  a: ModelFileInfo | null
  b: ModelFileInfo | null
  /** Block the run. Plain sentences. */
  problems: string[]
  warnings: string[]
  /** Weights both files have; null when a header was not read. */
  layers: number | null
  ramNeededBytes: number | null
  ramFreeBytes: number | null
}

/** A result that was kept on disk. */
export interface DiffStored {
  createdAt: number
  appVersion: string
  recipe: DiffRecipe
  result: DiffResult
}

export interface DiffInspection {
  check: DiffCheck
  /** The identity of the two files as they are now (see identityKey in main/diffmap/store.ts); null when a file was not
   *  read. Equal keys mean the same files, so a result a run could not keep can be told from one for other files. */
  key: string | null
  /** The kept result for these files as they are now; null when there is none, or the files changed since. */
  stored: DiffStored | null
  /** Why the kept result could not be read (a locked file, no access); null otherwise. */
  storedProblem: string | null
}

export type DiffStatus = 'running' | 'done' | 'error' | 'cancelled'

export interface DiffJob {
  id: string
  recipe: DiffRecipe
  status: DiffStatus
  createdAt: number
  finishedAt: number | null
  /** Layers done / total while running; null while the models are being opened. */
  progress: { done: number; total: number } | null
  error: string | null
  result: DiffResult | null
  /** Why a finished result was not kept for later; null when it was kept. */
  note: string | null
  /** The identity key of the files the run started with (same text as DiffInspection.key). */
  key: string
}

/** What a result belongs to. Two fine-tunes can have byte-identical headers, so size and mtime are part of it. */
export interface DiffFileIdentity {
  name: string
  size: number
  mtimeMs: number
  headerSha256: string
}

export interface DiffIdentity {
  format: number
  appVersion: string
  kind: MergeSourceKind
  a: DiffFileIdentity
  b: DiffFileIdentity
}
