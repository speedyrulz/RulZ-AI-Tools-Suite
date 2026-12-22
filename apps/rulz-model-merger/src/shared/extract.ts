// Extract a LoRA (Merge page, mode "Extract"): "what B changed from A", saved as a LoRA.
//
// Computed by an app-owned Python script on Windows with the ComfyUI venv, on the CPU only, as its own process. It needs
// the app's settings (ComfyUI folder, Python, models folder), not a running ComfyUI server. ComfyUI's own
// "Extract and Save Lora" node is not used: it does a full SVD per layer (55 to 199 s for one large layer on the CPU,
// measured 2026-12-15) and clips the largest 1% of the factors.
//
// Math, per 2-D layer (conv weights are flattened to 2-D): D = B - A in float32, D ~ up @ down with rank
// min(rank, rows, cols), factors balanced by sqrt(S), saved as fp16 with .alpha = the layer's rank (so scale 1).
// 1-D weights and biases that differ are saved as .diff / .diff_b. Layers without a change are left out and counted.
// Quantized files are unpacked the way ComfyUI does it. Their rounding noise is part of D and cannot be kept by a
// low-rank LoRA: a low kept share of quantized files does not by itself mean a bad LoRA.
// Keys: "diffusion_model.<ComfyUI's own layer name>.lora_up.weight" / ".lora_down.weight" / ".alpha".
// Only the diffusion model: a checkpoint's text encoder and VAE are left out, and the page says so.
import type { MergeSourceKind, ModelFileInfo } from './merge'

export const EXTRACT_RANK_MIN = 1
export const EXTRACT_RANK_MAX = 512

/** The blocking sentence about memory (needed above what is free). One function builds it for the check and for the job queue,
 *  which takes exactly this sentence out of the problems to wait for memory before it fails a job. */
export function extractMemoryProblem(neededBytes: number, freeBytes: number): string {
  const gib = (n: number): string => (n / 1024 ** 3).toFixed(1)
  return `This needs about ${gib(neededBytes)} GiB of memory and only ${gib(freeBytes)} GiB is free. Close other programs or use a lower rank.`
}
export const EXTRACT_RANK_PRESETS = [8, 16, 32, 64, 128, 256] as const
/** Sub-folder of models/loras the result is moved into. */
export const EXTRACT_SUBFOLDER = 'extracted'

export interface ExtractRecipe {
  kind: MergeSourceKind
  /** The base model. Name as in models/checkpoints or models/diffusion_models. */
  a: string
  /** The changed model (a fine-tune or a saved merge). A + LoRA comes close to B. */
  b: string
  rank: number
  /** File name stem; same rule as merges (sanitizeOutputName). */
  outputName: string
}

export const DEFAULT_EXTRACT_RECIPE: ExtractRecipe = { kind: 'diffusion', a: '', b: '', rank: 32, outputName: 'extracted-lora' }

export interface ExtractInspectRequest {
  kind: MergeSourceKind
  a: string
  b: string
  rank: number
}

export interface ExtractCheck {
  a: ModelFileInfo | null
  b: ModelFileInfo | null
  /** Block the run. Plain sentences. */
  problems: string[]
  warnings: string[]
  /** 2-D (and conv) layers both files have: the most layers the LoRA can have. null when a header was not read. */
  layers: number | null
  /** Upper estimate of the saved file. */
  estimatedBytes: number | null
  /** Free space where the result is written, in bytes. */
  diskFreeBytes: number | null
  ramNeededBytes: number | null
  ramFreeBytes: number | null
}

export type ExtractStatus = 'running' | 'saving' | 'done' | 'error' | 'cancelled'

/** Share of the change the LoRA keeps, 1 - |D - up@down|^2 / |D|^2, computed from the saved fp16 values. */
export interface ExtractKept {
  /** Over all low-rank layers together (weighted by the size of their change). */
  overall: number
  /** Lowest single layer, and its name. */
  min: number
  minLayer: string
}

export interface ExtractOutput {
  /** Final path in <models>\loras\extracted\ (a Windows path; the field keeps its name from the WSL days). */
  wslPath: string
  /** Name as ComfyUI lists it, e.g. "extracted/my-lora.safetensors". */
  loraName: string
  sizeBytes: number
  /** Layers saved as up/down pairs. */
  layers: number
  /** Saved as .diff / .diff_b (1-D weights and biases). */
  diffs: number
  /** Layers with no change, left out. */
  unchanged: number
  /** Weights only one of the two models has, left out (up to 5 names). */
  unmatched: number
  unmatchedSample: string[]
  /** null when no layer was saved as a pair. */
  kept: ExtractKept | null
  /** True when A or B is quantized: the kept share then includes rounding noise. */
  quantized: boolean
  verify: { ok: boolean; message: string }
  sidecarPath: string | null
}

export interface ExtractJob {
  id: string
  recipe: ExtractRecipe
  status: ExtractStatus
  createdAt: number
  finishedAt: number | null
  /** Layers done / total while running; null while the models are being opened. */
  progress: { done: number; total: number } | null
  error: string | null
  output: ExtractOutput | null
}

/** Stored in the LoRA's metadata (key "rulz_model_merger", JSON) and in <file>.recipe.json. */
export interface ExtractRecord {
  app: 'RulZ Model Merger'
  appVersion: string
  kind: 'extract'
  jobId: string
  createdAt: string
  recipe: ExtractRecipe
  sourceHeaderSha256: { a: string | null; b: string | null }
}
