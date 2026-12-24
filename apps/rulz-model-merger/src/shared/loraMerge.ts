// LoRA + LoRA merges (milestone 5). Computed by the app itself (worker thread, CPU), not by ComfyUI.
//
// Math: a LoRA layer changes a weight by  delta = up @ down * scale,  scale = alpha / rank (1 when there is no alpha).
// - concat (exact): the merged layer stacks the inputs along the rank:
//     up' = [w1*s1*up1 | w2*s2*up2 | ...]  (out x R),  down' = [down1; down2; ...]  (R x in),  alpha' = R
//   so  up' @ down' = sum_i w_i * s_i * up_i @ down_i  exactly (up to the saved dtype's rounding).
// - shrink: the stacked layer is reduced to rank min(k, R) with an SVD of the low-rank factors (never the full
//   out x in matrix). The kept share of the layer's energy (sum of kept squared singular values / sum of all) is
//   reported per layer. One LoRA is enough here (the result is that LoRA at the chosen rank, times its weight); one
//   LoRA in 'concat' mode would only be a copy and is refused.
// - block strengths: each input may carry a factor per block of the model (transformer or U-Net block, see
//   main/loras/blocks.ts). It multiplies that input's weight for the layers of the block, in both modes and in the rank
//   table. With one that is not 1, a single LoRA may also be kept at every rank (it is no longer a copy).
// - rank table: for a few target ranks the mean and lowest kept share, computed on demand from one decomposition per
//   layer (the same measure the shrink reports), so a rank can be picked before anything is saved.
// Conv layers (down [r, in, kh, kw], up [out, r, 1, 1]) are handled as 2-D by flattening down to [r, in*kh*kw].
// Supported: plain LoRA keys (lora_up/lora_down, lora_A/lora_B, lora.up/lora.down) with optional .alpha. Not
// supported (refused with a reason): LoKr, LoHa, DoRA (dora_scale), lora_mid (LoCon tucker), full diffs (.diff),
// OFT and BOFT (oft_blocks: rotations, not low-rank changes), the RulZ AI Trainer's combined files (rz_ / rz2_ key
// prefixes), and up weights with a kernel larger than 1x1.

/** Most input LoRAs one merge may combine. */
export const MAX_LORA_MERGE_INPUTS = 10

/** The largest rank one layer may have after the inputs are stacked, for a shrink or a rank table (memory: rank x rank
 *  matrices). Exact (concat) merges have no such limit. */
export const MAX_SHRINK_STACKED_RANK = 4096
/** How the problem about that limit starts (the block table stacks nothing, so the page lets it pass there). */
export const STACKED_RANK_PROBLEM_START = 'These LoRAs add up to rank '

/** Why one LoRA is refused in 'concat' mode (the result would be a copy of it). */
export const ONE_LORA_EXACT_PROBLEM =
  'One LoRA kept at every rank is the same file: choose Shrink to a smaller rank, or add another LoRA.'

/** Smallest and largest strength of a block, as for a weight. */
export const LORA_BLOCK_LIMIT = 10
/** Most block strengths one LoRA may carry (no model has that many blocks). */
export const MAX_LORA_BLOCKS = 1_000

/** "double_blocks.7", "down_blocks.1.0", "text_encoder", "other". */
const LORA_BLOCK_KEY = /^[a-z_]{1,64}(?:\.\d{1,4}){0,2}$/
const FORBIDDEN_BLOCK_KEYS = new Set(['__proto__', 'constructor', 'prototype'])

export function isLoraBlockKey(key: string): boolean {
  return LORA_BLOCK_KEY.test(key) && !FORBIDDEN_BLOCK_KEYS.has(key)
}

/** Why block strengths (from a saved file or the page, not trusted) cannot be used; null when they can, or when there are none. */
export function loraBlocksProblem(blocks: unknown): string | null {
  if (blocks === undefined || blocks === null) return null
  if (typeof blocks !== 'object' || Array.isArray(blocks)) return 'The block strengths are not valid.'
  const entries = Object.entries(blocks)
  if (entries.length > MAX_LORA_BLOCKS) return 'There are too many block strengths.'
  for (const [key, value] of entries) {
    if (!isLoraBlockKey(key)) return 'The block strengths name a block that is not valid.'
    if (typeof value !== 'number' || !Number.isFinite(value) || value < -LORA_BLOCK_LIMIT || value > LORA_BLOCK_LIMIT) {
      return `The strength of the block ${key} must be a number from -${LORA_BLOCK_LIMIT} to ${LORA_BLOCK_LIMIT}.`
    }
  }
  return null
}

/**
 * The `blocks` field of an input as it is saved and sent: only strengths other than 1, sorted by name, and no field at
 * all when none is left. So a recipe without block strengths (or with all at 1) is the same as before the field existed.
 * It does not check the values (see loraBlocksProblem): one that is not valid stays in, so it is refused and not lost.
 */
export function loraBlocksField(blocks: Record<string, number> | null | undefined): { blocks?: Record<string, number> } {
  const changed = Object.entries(blocks ?? {}).filter(([, v]) => v !== 1)
  if (changed.length === 0) return {}
  // fromEntries makes own properties only, also for a name like "__proto__".
  return { blocks: Object.fromEntries(changed.sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))) }
}

export type LoraMergeMode = 'concat' | 'shrink'
/** 'source' = the dtype of the first input's up weights. */
export type LoraMergeDtype = 'source' | 'bf16' | 'fp16' | 'fp32'

export interface LoraMergeInput {
  /** Name as the server lists it (relative to models/loras). */
  name: string
  /** Multiplies this LoRA's change; may be negative. -10..10. */
  weight: number
  /** Extra factor per block of the model, on top of the weight (-10..10); a block that is not listed has 1. Left out when
   *  every block has 1. Older versions of the app ignore it. */
  blocks?: Record<string, number>
}

export interface LoraMergeRecipe {
  inputs: LoraMergeInput[]
  mode: LoraMergeMode
  /** Target rank for 'shrink', 1..1024. Ignored for 'concat'. */
  rank: number
  dtype: LoraMergeDtype
  /** File name stem; letters, digits, - _ . and spaces only (same rule as model merges). */
  outputName: string
}

export const DEFAULT_LORA_MERGE_RECIPE: LoraMergeRecipe = {
  inputs: [],
  mode: 'concat',
  rank: 64,
  dtype: 'source',
  outputName: 'merged-lora'
}

/** What the app read from one input LoRA's header. */
export interface LoraMergeInputInfo {
  name: string
  readable: boolean
  error: string | null
  sizeBytes: number | null
  /** "LoRA", "LoKr", "LoHa", "DoRA", "OFT", "BOFT", "Combined (...)", "mixed" or "unknown". */
  format: string
  /** Block size of an OFT or BOFT file (shown instead of a rank); null or missing otherwise. */
  blockSize?: number | null
  keyStyle: 'comfy' | 'kohya' | 'diffusers' | 'unknown'
  /** Layers (modules) with a usable up/down pair. */
  modules: number
  /** Of those, text-encoder layers. */
  textEncoderModules: number
  /** Smallest and largest rank over its layers; null when none. */
  rank: { min: number; max: number } | null
  /** dtype of its up weights ("BF16", "F16", "F32"); "mixed" or null. */
  dtype: string | null
  baseModelHint: string | null
  /** false when the file cannot be merged (format not supported, no layers, dtype not readable). */
  supported: boolean
  unsupportedReason: string | null
}

/** One block of the model that the LoRAs change (see main/loras/blocks.ts). */
export interface LoraMergeBlock {
  /** Name in `LoraMergeInput.blocks`. */
  key: string
  /** For the page: "Double blocks 7", "Text encoder". */
  label: string
  /** Layers of the result in this block. */
  layers: number
  /** Which inputs (by position) have layers in it. */
  inputs: number[]
}

export interface LoraMergeCheck {
  inputs: LoraMergeInputInfo[]
  /** Block the merge. */
  problems: string[]
  warnings: string[]
  /** Layers in the result. */
  totalModules: number
  /** Layers that two or more inputs change. */
  sharedModules: number
  /** Rank of the result's layers (after shrink when the recipe asks for it), null when unknown. */
  outputRank: { min: number; max: number } | null
  /** Estimated size of the saved file in bytes, null when unknown. */
  estimatedBytes: number | null
  /** The blocks of the LoRAs that can be merged: the text encoder first, then in the order of the model, the rest last. */
  blocks?: LoraMergeBlock[]
}

/** Asks for the rank table of the LoRAs as they are weighted (the same inputs a merge would take). */
export interface LoraRankTableRequest {
  /** Chosen by the caller; the progress events of this request carry it. */
  id: string
  names: string[]
  /** One weight per name, -10..10. */
  weights: number[]
  /** The block strengths per name (null: none). Missing: no LoRA has any. */
  blocks?: Array<Record<string, number> | null>
  /** The rank chosen on the page; its row is always in the table. */
  rank: number
}

/** The kept share of each layer's energy when every layer is cut to `rank`: mean and lowest over the layers (0..1). */
export interface LoraRankTableRow {
  rank: number
  mean: number
  min: number
}

export interface LoraRankTable {
  /** Ascending by rank. The last row may be the full rank (everything kept). */
  rows: LoraRankTableRow[]
  /** Layers in the result. */
  layers: number
  /** The largest rank any layer has (the sum of the inputs' ranks in that layer): a row at this rank keeps everything. */
  maxRank: number
}

export interface LoraRankTableProgress {
  /** The id of the request this is the progress of. */
  id: string
  done: number
  total: number
}

/** Asks for the block table of the LoRAs. Weights and block strengths are not sent: the page applies them itself. */
export interface LoraBlockTableRequest {
  /** Chosen by the caller; the progress events of this request carry it. */
  id: string
  names: string[]
}

export interface LoraBlockTableBlock {
  /** Name in `LoraMergeInput.blocks`. */
  key: string
  label: string
  /** Layers of the result in this block. */
  layers: number
  /**
   * gram[i][j]: the changes of the LoRAs i and j in this block multiplied value by value and added up (the inner
   * product), from alpha/rank but without weights and block strengths. gram[i][i] is the square of the size of i's
   * change; 0 when it has none here.
   */
  gram: number[][]
}

/** One entry per block, in the order of the check. The LoRAs are in the order of the request. */
export interface LoraBlockTable {
  blocks: LoraBlockTableBlock[]
}

export type LoraBlockTableProgress = LoraRankTableProgress

export interface LoraMergeInspectRequest {
  names: string[]
  /** One weight per name; the check words warnings by weight (for example a one-LoRA shrink). Missing: weight 1. */
  weights?: number[]
  /** The block strengths per name (null: none). Missing: no LoRA has any. */
  blocks?: Array<Record<string, number> | null>
  mode: LoraMergeMode
  rank: number
  dtype: LoraMergeDtype
}

export type LoraMergeStatus = 'running' | 'saving' | 'done' | 'error' | 'cancelled'

export interface LoraMergeOutput {
  /** Final Windows path in <models>\loras\merged\ (the field keeps its old name, from the WSL days). */
  wslPath: string
  /** Name as ComfyUI lists it, e.g. "merged/my-lora.safetensors". */
  loraName: string
  sizeBytes: number
  modules: number
  rank: { min: number; max: number }
  /** shrink only: share of energy kept, mean and lowest over the layers (0..1). */
  energyKept: { mean: number; min: number } | null
  verify: { ok: boolean; message: string }
  sidecarPath: string | null
}

export interface LoraMergeJob {
  id: string
  recipe: LoraMergeRecipe
  status: LoraMergeStatus
  createdAt: number
  finishedAt: number | null
  /** Layers done / total while running. */
  progress: { done: number; total: number } | null
  error: string | null
  output: LoraMergeOutput | null
}

/** Stored in the saved file's metadata (key "rulz_model_merger", JSON) and in <file>.recipe.json. */
export interface LoraMergeRecord {
  app: 'RulZ Model Merger'
  appVersion: string
  kind: 'lora-merge'
  createdAt: string
  recipe: LoraMergeRecipe
  /** SHA-256 of each input's header, in input order (null if unreadable). */
  inputHeaderSha256: Array<string | null>
}
