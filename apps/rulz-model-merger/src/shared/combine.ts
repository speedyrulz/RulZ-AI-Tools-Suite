// Combine fine-tunes (Merge page, mode "Combine"): TIES or DARE of 2 to 5 fine-tunes of one base model A, saved as a full
// model. Computed by an app-owned Python script on Windows with the ComfyUI venv, on the CPU only, as its own process; no
// ComfyUI server is used (ComfyUI has no TIES or DARE node, so these merges cannot be swept without saving either).
// LoRAs are left out on purpose: a LoRA file cannot hold the dense result. Measured 2026-12-16 on 16 layers of real LoRAs,
// cut back to a LoRA's rank a TIES result pointed 93 to 97% the same way as a plain Shrink and was 21 to 35% weaker.
//
// THE MATH. combine_models.py and the app's own check (TypeScript) must give the same bits, so every operation below is one
// IEEE float32 operation, in this order (in TypeScript: Math.fround after each one). Per layer, entry by entry:
//   a, m_i      the stored values of A and fine-tune i as float32 (BF16, F16 and F32 convert exactly)
//   diff_i      = m_i - a                      (m_i == a gives 0: no change)
//   w_i         = fround(weight of fine-tune i)
// Which rule a layer gets (decided over the whole layer, from diff_i before any trim or drop):
//   - no fine-tune changes it: A's bytes are copied.
//   - exactly one changes it: nothing can interfere, so it is not trimmed or dropped (our choice; the papers trim every
//     layer): out = m_i when w_i == 1, else a + (w_i * diff_i).
//   - two or more: TIES or DARE over those that change it, in input order.
// TIES (trim, elect a sign, average those that agree):
//   k_i   = max(1, floor(keep * n + 0.5)), n = values in the layer; T_i = the k_i-th largest |diff_i|
//   kept  = |diff_i| >= T_i and diff_i != 0    (equal values at the threshold are all kept; the trim is per layer)
//   d_i   = w_i * diff_i where kept, else 0
//   sum   = ((0 + d_1) + d_2) + ...            sign = its sign; sum == 0 means no change at this entry
//   part  = ((0 + d_i) + ...) over the d_i with that sign; count = how many there are
//   out   = a + (part / count)
//   The weight is a strength: it scales the change and is not divided out again. With every weight 1 this is the paper's mean
//   over the fine-tunes that agree.
// DARE (drop at random, scale up the rest, add):
//   scale = fround(1 / (1 - drop)), drop threshold D = floor(drop * 2^32)
//   d_i   = (w_i * diff_i) * scale where hash_i(entry) >= D, else 0
//   out   = a + (((0 + d_1) + d_2) + ...)      a sum, like the exact LoRA merge, not a mean
//   hash_i(j), all in uint32 with wrap-around, j = the entry's index in the layer (row-major), fmix32 = MurmurHash3's finalizer
//   (h ^= h >> 16; h *= 0x85ebca6b; h ^= h >> 13; h *= 0xc2b2ae35; h ^= h >> 16):
//     [k0, k1] = the first two little-endian uint32 of SHA-256(utf8("<seed>|<layer>|<i>"))
//       seed as a decimal whole number, layer = its name as in the plan below (`name`), i = the fine-tune's number from 1
//     hash_i(j) = fmix32(fmix32(j ^ k0) + k1)
// out is then stored in A's dtype for that layer (round to nearest, ties to even). A value that is not finite ends the run.
// VALUES THAT ARE NOT NUMBERS (NaN or +-infinity: all exponent bits set), per layer that is combined, decided over the whole
// layer before any rule above:
//   - every value of a fine-tune's layer is not a number: that fine-tune is no change for this layer (diff_i = 0 everywhere,
//     so the rules above see one fine-tune fewer). The run goes on; the layer is listed (CombineNonFinite) as a warning.
//   - only some values of a fine-tune's layer are not numbers, or any value of A's layer is not a number but not all: the run
//     stops ("holds values that are not numbers").
//   - every value of A's layer is not a number: the run stops with a sentence that names A's file and the layer (the result
//     would not be a number there either).
//
// WHICH TENSORS. The result has A's tensors, names, order and dtypes. Combined: every float tensor of the diffusion model and,
// for checkpoints with textEncoder 'combine', of the text encoder. Everything else (VAE, whole-number tensors, schedule tables,
// anything unknown) is copied from A. In a file whose keys have no `model.diffusion_model.` prefix nothing marks the diffusion
// model, so every float tensor counts as part of it unless its name says otherwise (NOT_DIFFUSION in plan.ts). Layers are matched by ComfyUI's names (comparableKeys), so `_norm.scale` finds
// `_norm.weight`. Only BF16, F16 and F32 can be combined; quantized and fp8 files are refused.
import type { MergeSourceKind, ModelFileInfo } from './merge'

export const COMBINE_MIN_TUNES = 2
export const COMBINE_MAX_TUNES = 5
/** Sub-folder of models/diffusion_models or models/checkpoints the result is moved into. */
export const COMBINE_SUBFOLDER = 'merged'
/** Share of each change TIES keeps. */
export const COMBINE_KEEP_MIN = 0.01
export const COMBINE_KEEP_MAX = 1
/** Share of each change DARE drops. 0 adds the changes as they are. */
export const COMBINE_DROP_MIN = 0
export const COMBINE_DROP_MAX = 0.95
/** Weight of a fine-tune: above 0 and at most this. */
export const COMBINE_WEIGHT_MAX = 2
export const COMBINE_SEED_MAX = 2 ** 32 - 1

export type CombineMethod = 'ties' | 'dare'

export interface CombineTune {
  /** Name as in models/checkpoints or models/diffusion_models. */
  name: string
  weight: number
}

export interface CombineRecipe {
  kind: MergeSourceKind
  /** The base model the fine-tunes were made from. */
  a: string
  tunes: CombineTune[]
  method: CombineMethod
  /** TIES only (always stored): share of each change that is kept, 0.01..1. */
  keep: number
  /** DARE only (always stored): share of each change that is dropped, 0..0.95. */
  drop: number
  /** DARE only (always stored): whole number 0..2^32-1. The same seed gives the same file. */
  seed: number
  /** Checkpoints only: combine the text encoder too, or keep A's. */
  textEncoder: 'combine' | 'a'
  /** File name stem; same rule as merges (sanitizeOutputName). */
  outputName: string
}

export const DEFAULT_COMBINE_RECIPE: CombineRecipe = {
  kind: 'diffusion',
  a: '',
  tunes: [
    { name: '', weight: 1 },
    { name: '', weight: 1 }
  ],
  method: 'ties',
  keep: 0.2,
  drop: 0.5,
  seed: 0,
  textEncoder: 'combine',
  outputName: 'combined-model'
}

/** Everything the check looks at: the recipe without its name. */
export type CombineInspectRequest = Omit<CombineRecipe, 'outputName'>

export interface CombineCheck {
  a: ModelFileInfo | null
  /** One per fine-tune, in order; null where none is chosen yet. */
  tunes: Array<ModelFileInfo | null>
  /** Block the run. Plain sentences. */
  problems: string[]
  warnings: string[]
  /** Tensors that will be combined; null when a header was not read. */
  layers: number | null
  /** Size of the saved file (A's size). */
  estimatedBytes: number | null
  diskFreeBytes: number | null
  ramNeededBytes: number | null
  ramFreeBytes: number | null
}

/** The blocking sentence about memory. One function builds it for the check and for the job queue, which takes exactly this
 *  sentence out of the problems to wait for memory before it fails a job. */
export function combineMemoryProblem(neededBytes: number, freeBytes: number): string {
  const gib = (n: number): string => (n / 1024 ** 3).toFixed(1)
  return `This needs about ${gib(neededBytes)} GiB of memory and only ${gib(freeBytes)} GiB is free. Close other programs or use fewer fine-tunes.`
}

/** running: the script works. checking: the app recomputes some layers of the saved file. saving: it is being moved. */
export type CombineStatus = 'running' | 'checking' | 'saving' | 'done' | 'error' | 'cancelled'

/** The layers of one fine-tune whose values are all NaN or infinity: taken as no change for that fine-tune. */
export interface CombineNonFinite {
  /** The fine-tune's number, from 1. */
  tune: number
  /** Its file, as in the recipe. */
  file: string
  /** The layers' names in that file. */
  layers: string[]
}

/** The warning shown for layers of fine-tunes that hold no numbers at all. */
export function combineNonFiniteWarning(n: CombineNonFinite): string {
  const shown = n.layers.slice(0, 8).join(', ')
  const more = n.layers.length > 8 ? ` and ${n.layers.length - 8} more` : ''
  const count = n.layers.length === 1 ? 'a layer' : `${n.layers.length} layers`
  return `Fine-tune ${n.tune} (${n.file}) has ${count} whose values are all not numbers (NaN or infinity): ${shown}${more}. ${n.layers.length === 1 ? 'It was' : 'They were'} taken as no change for that fine-tune, so the result has the base model's values there for its share.`
}

/** What the plan did with the text encoder of a checkpoint when the recipe asked to combine it. */
export interface CombineTextEncoder {
  result: 'combined' | 'kept'
  /** Why the base model's text encoder was kept whole (the first tensor that decided it); null when combined. */
  reason: string | null
}

export interface CombineOutput {
  /** Final Windows path in <models>\<diffusion_models|checkpoints>\merged\ (the field keeps its old name). */
  wslPath: string
  /** Name as ComfyUI lists it, e.g. "merged/my-model.safetensors". */
  modelName: string
  sizeBytes: number
  /** Layers two or more fine-tunes changed (TIES or DARE was used). */
  combined: number
  /** Layers only one fine-tune changed (its change was taken whole). */
  single: number
  /** Layers no fine-tune changed. */
  unchanged: number
  /** Tensors copied from A because they are not part of the merge. */
  copied: number
  verify: { ok: boolean; message: string }
  sidecarPath: string | null
  /** Layers of fine-tunes that held no numbers at all and were taken as no change (a warning). Missing in jobs of
   *  versions before it was kept, and when there were none. */
  nonFinite?: CombineNonFinite[]
  /** What was done with the text encoder when the recipe asked to combine it. Missing in jobs of versions before it was kept,
   *  and when the recipe did not ask for it (a diffusion model, or "keep the base model's"). */
  textEncoder?: CombineTextEncoder
}

export interface CombineJob {
  id: string
  recipe: CombineRecipe
  status: CombineStatus
  createdAt: number
  finishedAt: number | null
  /** Bytes of the result written / total while running, layers while checking; null while the files are being opened. */
  progress: { done: number; total: number } | null
  error: string | null
  output: CombineOutput | null
}

/** Stored in the model's metadata (key "rulz_model_merger", JSON) and in <file>.recipe.json. */
export interface CombineRecord {
  app: 'RulZ Model Merger'
  appVersion: string
  kind: 'combine'
  jobId: string
  createdAt: string
  recipe: CombineRecipe
  /** SHA-256 of each file's header. */
  sourceHeaderSha256: { a: string | null; tunes: Array<string | null> }
  /** Only in <file>.recipe.json, and only when there were any: layers of fine-tunes that held no numbers at all and were
   *  taken as no change. The record in the model's own metadata is written before any layer is read, so it cannot say. */
  nonFinite?: CombineNonFinite[]
  /** Only in <file>.recipe.json: what the plan did with the text encoder when the recipe asked to combine it. */
  textEncoder?: CombineTextEncoder
}
