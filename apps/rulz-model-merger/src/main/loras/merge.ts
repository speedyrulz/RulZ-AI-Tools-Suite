// LoRA + LoRA merge math (milestone 5). Pure: parsing LoRA layers from a header, checking a merge, computing the merged
// tensors and verifying a saved result. File I/O lives in models/tensors.ts; the worker and service call this.
import type {
  LoraMergeBlock,
  LoraMergeCheck,
  LoraMergeDtype,
  LoraMergeInputInfo,
  LoraMergeMode,
  LoraMergeRecipe,
  LoraMergeRecord,
  LoraRankTable
} from '@shared/loraMerge'
import {
  MAX_LORA_MERGE_INPUTS,
  MAX_SHRINK_STACKED_RANK,
  ONE_LORA_EXACT_PROBLEM,
  STACKED_RANK_PROBLEM_START,
  loraBlocksField,
  loraBlocksProblem
} from '@shared/loraMerge'
import { combinedParts, describeLoraFile, isTextEncoderLoraKey } from '../merge/inspect'
import { allFinite, dtypeBytes, encodeValues, tensorValues, type TensorSlice } from '../models/tensors'
import type { SafetensorsHeader } from '../models/safetensors'
import { blockLabel, blockOf, blockStrength, compareBlocks } from './blocks'
import { layerEnergyAtRanks, shrinkLayer } from './linalg'

/** Above this total input size the check warns about memory use. */
const LARGE_INPUT_BYTES = 8 * 1024 ** 3

export interface LoraLayer {
  /** Key of the module as normalized for matching between files. */
  match: string
  /** Module name as in the file (without the .lora_up.weight etc. suffix). */
  base: string
  down: string
  up: string
  alpha: string | null
  rank: number
  out: number
  inFlat: number
  downShape: number[]
  upShape: number[]
  textEncoder: boolean
}

type Family = 'updown' | 'AB' | 'dot'
type KeyStyle = 'comfy' | 'kohya' | 'diffusers' | 'unknown'

const FAMILY_SUFFIXES: Array<{ family: Family; down: string; up: string }> = [
  { family: 'updown', down: '.lora_down.weight', up: '.lora_up.weight' },
  { family: 'AB', down: '.lora_A.default.weight', up: '.lora_B.default.weight' },
  { family: 'AB', down: '.lora_A.weight', up: '.lora_B.weight' },
  { family: 'dot', down: '.lora.down.weight', up: '.lora.up.weight' }
]
const FLOAT_DTYPES = new Set(['BF16', 'F16', 'F32', 'F64'])
const BASE_MODEL_PREFIX = 'base_model.model.'

export function normalizeLoraMatch(base: string): string {
  let m = base.startsWith(BASE_MODEL_PREFIX) ? base.slice(BASE_MODEL_PREFIX.length) : base
  if (m.startsWith('model.diffusion_model.')) m = m.slice('model.'.length)
  return m
}

const SGM_LAYER = /(?:^|[._])(?:input_blocks|middle_block|output_blocks)[._]/
const DIFFUSERS_LAYER = /(?:^|[._])(?:down_blocks|mid_block|up_blocks)[._]/

/** Which of the two U-Net namings a LoRA's layers use. Both are known to ComfyUI for the same weights. */
function unetNaming(layers: Map<string, LoraLayer>): { sgm: boolean; diffusers: boolean } {
  let sgm = false
  let diffusers = false
  for (const l of layers.values()) {
    if (l.textEncoder) continue
    if (SGM_LAYER.test(l.match)) sgm = true
    else if (DIFFUSERS_LAYER.test(l.match)) diffusers = true
  }
  return { sgm, diffusers }
}

function numel(shape: number[]): number {
  let n = 1
  for (const d of shape) n *= d
  return n
}

const OFT_REASON =
  'OFT and BOFT are rotations and cannot be merged with LoRAs here. Bake the file into a model instead. Extract a LoRA can turn that into a LoRA, but it keeps only a small part of a rotation.'

/** Why a file cannot be merged, from its key names alone; null when the keys look like a plain LoRA. */
function unsupportedFromKeys(keys: string[]): string | null {
  const parts = combinedParts(keys)
  if (parts) {
    const what = `it is a RulZ AI Trainer combined file (${parts.join(' + ')})`
    return parts.includes('OFT') ? `${what}. ${OFT_REASON}` : `${what}, which cannot be merged; only plain LoRA layers (up and down weights) can be merged`
  }
  if (keys.some((k) => k.endsWith('.oft_blocks'))) return OFT_REASON
  if (keys.some((k) => /\.(lokr_|hada_)/.test(k))) {
    return 'it is a LoKr or LoHa file; only plain LoRA layers (up and down weights) can be merged'
  }
  if (keys.some((k) => k.endsWith('.dora_scale'))) return 'it is a DoRA file (it has dora_scale weights), which cannot be merged'
  if (keys.some((k) => k.endsWith('.lora_mid.weight'))) return 'it has lora_mid weights (a LoCon tucker layout), which cannot be merged'
  if (keys.some((k) => k.endsWith('.diff') || k.endsWith('.diff_b'))) {
    return 'it holds full weight differences (.diff), which cannot be merged as a LoRA'
  }
  return null
}

export function parseLoraLayers(header: SafetensorsHeader): {
  layers: Map<string, LoraLayer>
  family: Family
  keyStyle: KeyStyle
  unsupported: string | null
} {
  const keys = Object.keys(header.tensors)
  const keySet = new Set(keys)
  const layers = new Map<string, LoraLayer>()
  const familyCount = new Map<Family, number>()
  let firstFamily: Family | null = null
  let unsupported = unsupportedFromKeys(keys)
  const note = (msg: string): void => {
    if (unsupported === null) unsupported = msg
  }

  for (const entry of FAMILY_SUFFIXES) {
    for (const key of keys) {
      if (!key.endsWith(entry.down)) continue
      // '.lora_A.weight' must not swallow keys that belong to '.lora_A.default.weight' (different suffix, no overlap),
      // so a plain endsWith is enough; but skip a module already taken by an earlier family.
      const base = key.slice(0, key.length - entry.down.length)
      if (base === '') continue
      const upKey = base + entry.up
      if (!keySet.has(upKey)) continue
      const match = normalizeLoraMatch(base)
      const existing = layers.get(match)
      if (existing) {
        // Two pairs that mean the same layer (e.g. 'diffusion_model.x' and 'model.diffusion_model.x'): merging only
        // one would silently drop the other, so the file is refused.
        if (existing.base !== base) note(`two of its layers have the same name after normalizing (${existing.base}, ${base})`)
        continue
      }
      const dt = header.tensors[key]
      const ut = header.tensors[upKey]
      const downOk = dt.shape.length === 2 || dt.shape.length === 4
      const upOk = ut.shape.length === 2 || (ut.shape.length === 4 && ut.shape[2] === 1 && ut.shape[3] === 1)
      if (ut.shape.length === 4 && (ut.shape[2] !== 1 || ut.shape[3] !== 1)) {
        note(`its up weights use a kernel larger than 1x1 (${upKey})`)
        continue
      }
      if (!downOk || !upOk) {
        note(`the layer ${base} has weights of an unexpected shape`)
        continue
      }
      if (!FLOAT_DTYPES.has(dt.dtype) || !FLOAT_DTYPES.has(ut.dtype)) {
        note(`it stores its weights as ${!FLOAT_DTYPES.has(dt.dtype) ? dt.dtype : ut.dtype}; only BF16, F16, F32 and F64 can be merged`)
        continue
      }
      if (dt.shape[0] !== ut.shape[1]) {
        note(`the layer ${base} has different ranks in its up (${ut.shape[1]}) and down (${dt.shape[0]}) weights`)
        continue
      }
      const alphaKey = `${base}.alpha`
      let alpha: string | null = null
      if (keySet.has(alphaKey)) {
        const at = header.tensors[alphaKey]
        if (!FLOAT_DTYPES.has(at.dtype) || numel(at.shape) !== 1) {
          note(`the alpha value of ${base} is not a single number`)
          continue
        }
        alpha = alphaKey
      }
      let inFlat = 1
      for (const d of dt.shape.slice(1)) inFlat *= d
      layers.set(match, {
        match,
        base,
        down: key,
        up: upKey,
        alpha,
        rank: dt.shape[0],
        out: ut.shape[0],
        inFlat,
        downShape: dt.shape,
        upShape: ut.shape,
        textEncoder: isTextEncoderLoraKey(base)
      })
      if (firstFamily === null) firstFamily = entry.family
      familyCount.set(entry.family, (familyCount.get(entry.family) ?? 0) + 1)
    }
  }
  if (layers.size === 0) note('it has no LoRA layers (no matching up and down weights)')
  const used = new Set<string>()
  for (const layer of layers.values()) {
    used.add(layer.down)
    used.add(layer.up)
    if (layer.alpha !== null) used.add(layer.alpha)
  }
  for (const key of keys) {
    if (!used.has(key) && !key.endsWith('.alpha')) {
      note(`its tensor ${key} is not part of an up/down pair, so it cannot be merged`)
      break
    }
  }
  let family: Family = firstFamily ?? 'updown'
  let best = 0
  for (const [f, n] of familyCount) {
    if (n > best) {
      best = n
      family = f
    }
  }
  const keyStyle = describeLoraFile('', header, null, null).keyStyle
  return { layers, family, keyStyle, unsupported }
}

function describeFormat(header: SafetensorsHeader): { format: string; hint: string | null; blockSize: number | null } {
  const d = describeLoraFile('', header, null, null)
  return { format: d.format, hint: d.baseModelHint, blockSize: d.blockSize }
}

export function describeMergeInput(name: string, header: SafetensorsHeader | null, error: string | null): LoraMergeInputInfo {
  if (!header) {
    const why = error ?? 'The file was not read.'
    return {
      name,
      readable: false,
      error: why,
      sizeBytes: null,
      format: 'unknown',
      keyStyle: 'unknown',
      modules: 0,
      textEncoderModules: 0,
      rank: null,
      blockSize: null,
      dtype: null,
      baseModelHint: null,
      supported: false,
      unsupportedReason: why
    }
  }
  const parsed = parseLoraLayers(header)
  const { format, hint, blockSize } = describeFormat(header)
  let min = Infinity
  let max = 0
  let te = 0
  const dtypes = new Set<string>()
  for (const l of parsed.layers.values()) {
    min = Math.min(min, l.rank)
    max = Math.max(max, l.rank)
    if (l.textEncoder) te++
    dtypes.add(header.tensors[l.up].dtype)
  }
  const reason = parsed.unsupported === null ? null : sentence(parsed.unsupported)
  return {
    name,
    readable: true,
    error: null,
    sizeBytes: header.fileBytes,
    format,
    keyStyle: parsed.keyStyle,
    modules: parsed.layers.size,
    textEncoderModules: te,
    rank: parsed.layers.size > 0 ? { min, max } : null,
    blockSize,
    dtype: dtypes.size === 0 ? null : dtypes.size === 1 ? [...dtypes][0] : 'mixed',
    baseModelHint: hint,
    supported: parsed.unsupported === null,
    unsupportedReason: reason
  }
}

function sentence(s: string): string {
  const t = s.charAt(0).toUpperCase() + s.slice(1)
  return t.endsWith('.') ? t : `${t}.`
}

function dtypeSize(d: LoraMergeDtype, sourceDtype: string | null): number | null {
  if (d === 'bf16' || d === 'fp16') return 2
  if (d === 'fp32') return 4
  if (sourceDtype === 'BF16' || sourceDtype === 'F16') return 2
  if (sourceDtype === 'F32' || sourceDtype === 'F64') return 4
  return null
}

function sameShape(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((d, i) => d === b[i])
}

/** The blocks of the usable inputs, with the layers of the result and the inputs in each. */
function listBlocks(usable: Array<{ index: number; layers: Map<string, LoraLayer> }>): LoraMergeBlock[] {
  const found = new Map<string, { layers: Set<string>; inputs: Set<number> }>()
  for (const u of usable) {
    for (const [match, layer] of u.layers) {
      const key = blockOf(layer)
      let b = found.get(key)
      if (!b) found.set(key, (b = { layers: new Set(), inputs: new Set() }))
      b.layers.add(match)
      b.inputs.add(u.index)
    }
  }
  return [...found]
    .sort(([a], [b]) => compareBlocks(a, b))
    .map(([key, b]) => ({ key, label: blockLabel(key), layers: b.layers.size, inputs: [...b.inputs] }))
}

/** What is odd about the block strengths of one LoRA (both would otherwise go unnoticed). */
function blockWarnings(name: string, index: number, strengths: Record<string, number>, blocks: LoraMergeBlock[]): string[] {
  const own = new Set(blocks.filter((b) => b.inputs.includes(index)).map((b) => b.key))
  const out: string[] = []
  const unknown = Object.keys(strengths).filter((k) => !own.has(k))
  if (unknown.length > 0) {
    const shown = unknown.slice(0, 3).join(', ')
    out.push(
      unknown.length === 1
        ? `${name} has a strength for a block it does not change (${shown}); it has no effect.`
        : `${name} has strengths for ${unknown.length} blocks it does not change (${shown}${unknown.length > 3 ? ', and more' : ''}); they have no effect.`
    )
  }
  if (own.size > 0 && [...own].every((k) => Object.hasOwn(strengths, k) && strengths[k] === 0)) {
    out.push(`${name} has every block at strength 0, so it adds nothing to the result.`)
  }
  return out
}

export function checkLoraMerge(
  infos: LoraMergeInputInfo[],
  headers: Array<SafetensorsHeader | null>,
  req: {
    mode: LoraMergeMode
    rank: number
    dtype: LoraMergeDtype
    weights?: number[]
    blocks?: Array<Record<string, number> | null | undefined>
    /** For the block table, which never stacks the ranks: no limit on them. */
    noRankLimit?: boolean
  }
): LoraMergeCheck {
  const problems: string[] = []
  const warnings: string[] = []
  // Block strengths can come from a saved file: a bad one is a problem of that LoRA, and is not looked at any further.
  const strengths = infos.map((info, i) => {
    const problem = loraBlocksProblem(req.blocks?.[i])
    if (problem !== null) problems.push(`${info.name}: ${problem}`)
    return problem === null ? loraBlocksField(req.blocks?.[i]).blocks : undefined
  })
  // One LoRA is enough to shrink (the result is that LoRA at the chosen rank); kept at every rank it would be a copy.
  if (infos.length === 0) problems.push(req.mode === 'shrink' ? 'Choose at least one LoRA.' : 'Choose at least two LoRAs to merge.')
  else if (infos.length === 1 && req.mode !== 'shrink' && !strengths[0]) problems.push(ONE_LORA_EXACT_PROBLEM)
  if (infos.length > MAX_LORA_MERGE_INPUTS) problems.push(`A merge combines at most ${MAX_LORA_MERGE_INPUTS} LoRAs.`)

  const usable: Array<{ index: number; info: LoraMergeInputInfo; layers: Map<string, LoraLayer>; header: SafetensorsHeader }> = []
  infos.forEach((info, index) => {
    if (!info.readable || !info.supported) {
      const why = info.unsupportedReason ?? info.error ?? 'it cannot be merged.'
      problems.push(`${info.name}: ${why}`)
      return
    }
    const header = headers[index]
    if (!header) {
      problems.push(`${info.name}: the file was not read.`)
      return
    }
    usable.push({ index, info, layers: parseLoraLayers(header).layers, header })
  })
  const blocks = listBlocks(usable)
  /** A block strength of this input really changes one of its layers. */
  const reweighted = (u: { index: number; layers: Map<string, LoraLayer> }): boolean => {
    const own = strengths[u.index]
    return own !== undefined && [...u.layers.values()].some((l) => blockStrength(own, l) !== 1)
  }
  // Strengths for blocks it does not have leave the file as it is.
  if (infos.length === 1 && req.mode !== 'shrink' && strengths[0] && usable.length === 1 && !reweighted(usable[0])) problems.push(ONE_LORA_EXACT_PROBLEM)

  let styleProblem = false
  if (usable.length > 1) {
    const first = usable[0]
    for (const u of usable.slice(1)) {
      if (u.info.keyStyle !== first.info.keyStyle) {
        styleProblem = true
        problems.push(
          `${first.info.name} and ${u.info.name} use different layer names (${first.info.keyStyle} / ${u.info.keyStyle}); ` +
            'they were probably made by different trainers or for different models.'
        )
      }
    }
    // One weight under two names would stay two layers in the merged file, and ComfyUI applies only the last of them.
    // Shared text encoder layers do not make such a pair mergeable.
    if (!styleProblem) {
      const names = usable.map((u) => unetNaming(u.layers))
      const sgm = names.findIndex((n) => n.sgm)
      const other = names.findIndex((n, i) => n.diffusers && i !== sgm)
      if (sgm >= 0 && other >= 0) {
        styleProblem = true
        problems.push(
          `${usable[sgm].info.name} and ${usable[other].info.name} use different layer names for the U-Net (input_blocks / down_blocks); ` +
            'ComfyUI would apply only one of them where they overlap, so they cannot be merged into one.'
        )
      }
    }
  }

  // Layers by match key.
  const byMatch = new Map<string, Array<{ input: number; layer: LoraLayer }>>()
  for (const u of usable) {
    for (const [match, layer] of u.layers) {
      const list = byMatch.get(match)
      if (list) list.push({ input: u.index, layer })
      else byMatch.set(match, [{ input: u.index, layer }])
    }
  }
  let shared = 0
  const badShape: string[] = []
  let badCount = 0
  for (const [match, list] of byMatch) {
    if (list.length < 2) continue
    shared++
    const a = list[0].layer
    const bad = list.some(
      (x) => x.layer.out !== a.out || x.layer.inFlat !== a.inFlat || !sameShape(x.layer.downShape.slice(2), a.downShape.slice(2))
    )
    if (bad) {
      badCount++
      if (badShape.length < 3) badShape.push(match)
    }
  }
  if (usable.length > 1 && shared === 0 && !styleProblem) {
    problems.push(
      'No layer is shared by two of the LoRAs, so they are for different model types and cannot be merged into one.'
    )
  }
  if (badCount > 0) {
    problems.push(
      `${badCount} shared layer${badCount === 1 ? ' has' : 's have'} a different shape between the LoRAs (for example ${badShape.join(', ')}); they are for different models.`
    )
  }
  if (req.mode === 'shrink' && !req.noRankLimit) {
    // The shrink decomposes the stacked layer (rank = the inputs' ranks added up) with rank x rank matrices.
    let stacked = 0
    for (const list of byMatch.values()) stacked = Math.max(stacked, list.reduce((n, x) => n + x.layer.rank, 0))
    if (stacked > MAX_SHRINK_STACKED_RANK) {
      problems.push(
        `${STACKED_RANK_PROBLEM_START}${stacked} in one layer; the app can shrink at most rank ${MAX_SHRINK_STACKED_RANK} at once. Merge fewer LoRAs, or shrink them one by one first.`
      )
    }
  }
  if (req.mode === 'shrink' && (!Number.isInteger(req.rank) || req.rank < 1 || req.rank > 1024)) {
    problems.push('The target rank must be a whole number from 1 to 1024.')
  }

  if (usable.length > 1 && shared > 0) {
    const smaller = Math.min(...usable.map((u) => u.layers.size))
    if (smaller > 0 && shared / smaller < 0.5) {
      warnings.push(
        `Only ${Math.round((shared / smaller) * 100)}% of the smaller LoRA's layers are also in another LoRA; the rest are copied over unchanged by their weight.`
      )
    }
  }
  if (req.mode === 'shrink' && infos.length === 1 && usable.length === 1 && Number.isInteger(req.rank) && req.rank >= 1) {
    let rankMax = 0
    for (const l of usable[0].layers.values()) rankMax = Math.max(rankMax, l.rank)
    if (rankMax > 0 && req.rank >= rankMax) {
      // Weight 0 has its own warning (the result adds nothing); weight 1 gives the same LoRA, any other a scaled copy.
      const w = req.weights?.[0]
      if (reweighted(usable[0])) {
        if (w !== 0) warnings.push(`Rank ${req.rank} is not below the LoRA's rank ${rankMax}: the file keeps every rank and only its strengths change.`)
      } else if (w === undefined || w === 1) warnings.push(`Rank ${req.rank} is not below the LoRA's rank ${rankMax}: the file only changes precision.`)
      else if (w !== 0) warnings.push(`Rank ${req.rank} is not below the LoRA's rank ${rankMax}: the file is a copy scaled by its weight, at the same rank.`)
    }
  }
  const hints = new Set(usable.map((u) => u.info.baseModelHint).filter((h): h is string => !!h))
  const totalInputBytes = infos.reduce((n, i) => n + (i.sizeBytes ?? 0), 0)
  if (totalInputBytes > LARGE_INPUT_BYTES) {
    warnings.push(
      `The LoRAs add up to ${(totalInputBytes / 1024 ** 3).toFixed(1)} GiB. The app holds all of them and the result in memory while merging; close other programs if memory is short.`
    )
  }
  if (hints.size > 1) warnings.push(`The LoRAs name different base models (${[...hints].join(' / ')}).`)
  if (req.weights) {
    infos.forEach((info, i) => {
      if (req.weights![i] === 0) warnings.push(`${info.name} has weight 0, so it adds nothing to the result.`)
    })
  }
  for (const u of usable) {
    const own = strengths[u.index]
    if (own) warnings.push(...blockWarnings(u.info.name, u.index, own, blocks))
  }

  let outputRank: { min: number; max: number } | null = null
  let estimatedBytes: number | null = null
  const firstUsable = usable[0]
  if (byMatch.size > 0 && firstUsable) {
    let min = Infinity
    let max = 0
    let bytes = 0
    const sourceDtype = firstUsable.info.dtype === 'mixed' ? null : firstUsable.info.dtype
    const per = dtypeSize(req.dtype, sourceDtype)
    for (const list of byMatch.values()) {
      let sum = 0
      for (const x of list) sum += x.layer.rank
      const r = req.mode === 'shrink' ? Math.max(1, Math.min(Math.floor(req.rank) || 1, sum)) : sum
      min = Math.min(min, r)
      max = Math.max(max, r)
      const l = list[0].layer
      if (per !== null) bytes += (l.out + l.inFlat) * r * per + 4 + 3 * (l.base.length + 90)
    }
    outputRank = { min, max }
    estimatedBytes = per === null ? null : bytes + 1024
  }
  return {
    inputs: infos,
    problems,
    warnings,
    totalModules: byMatch.size,
    sharedModules: shared,
    outputRank,
    estimatedBytes,
    blocks
  }
}

export interface MergeInput {
  name: string
  header: SafetensorsHeader
  data: Buffer
  weight: number
  /** Strength per block, on top of the weight (see LoraMergeInput.blocks). */
  blocks?: Record<string, number>
}

export interface MergeOptions {
  appVersion: string
  inputHeaderSha256: Array<string | null>
  onProgress?: (done: number, total: number) => void
  signal?: AbortSignal
  now?: () => Date
  /**
   * Works out the layer at an index of the merge (see layerMerger) on another thread. Default: here, one after another.
   * A layer it gives up on with HelperLost is worked out here too.
   */
  layer?: (index: number) => Promise<MergedLayer>
}

/** A helper thread could not start or stopped: nothing is wrong with the layer, it can still be worked out here. */
export class HelperLost extends Error {}

/** One finished layer: its weights encoded as they are saved. */
export interface MergedLayer {
  down: Buffer
  up: Buffer
  rank: number
  /** Share of the layer's energy that was kept (1 when nothing was dropped). */
  energyKept: number
  /** Every input has strength 0 here: nothing to keep, so the layer does not count in the kept share of the file. */
  empty?: boolean
}

export interface MergeResult {
  tensors: Array<{ key: string; dtype: string; shape: number[]; data: Buffer }>
  metadata: Record<string, string>
  modules: number
  rank: { min: number; max: number }
  energyKept: { mean: number; min: number } | null
}

function abortError(): Error {
  const e = new Error('The merge was cancelled.')
  e.name = 'AbortError'
  return e
}

function layerScale(input: MergeInput, layer: LoraLayer): number {
  // verifyMergedLora works this out by itself: a change here belongs there too.
  const weight = input.weight * blockStrength(input.blocks, layer)
  if (layer.alpha === null) return weight
  const alpha = tensorValues(input.header, input.data, layer.alpha)[0]
  return (weight * alpha) / layer.rank
}

function outputDtype(recipeDtype: LoraMergeDtype, firstUpDtype: string | null): 'BF16' | 'F16' | 'F32' {
  if (recipeDtype === 'bf16') return 'BF16'
  if (recipeDtype === 'fp16') return 'F16'
  if (recipeDtype === 'fp32') return 'F32'
  if (firstUpDtype === 'BF16') return 'BF16'
  if (firstUpDtype === 'F16') return 'F16'
  return 'F32'
}

export interface LayerSource {
  input: number
  layer: LoraLayer
}

/** The layers of all inputs by match key, in the order they first appear. */
export function collectSources(parsed: Array<{ layers: Map<string, LoraLayer> }>): { order: string[]; sources: Map<string, LayerSource[]> } {
  const order: string[] = []
  const sources = new Map<string, LayerSource[]>()
  parsed.forEach((p, input) => {
    for (const [match, layer] of p.layers) {
      const list = sources.get(match)
      if (list) list.push({ input, layer })
      else {
        sources.set(match, [{ input, layer }])
        order.push(match)
      }
    }
  })
  return { order, sources }
}

/** Typical value size (root mean square) below which fp16 starts to lose digits: its full precision ends at 2^-14. */
const FP16_SMALL = 2 ** -10

/**
 * Stacks the inputs' factors of one layer along the rank: up' = [w1*s1*up1 | w2*s2*up2 | ...] (out x R),
 * down' = [down1; down2; ...] (R x in). With balance (a shrink or a rank table), each input's factors are first scaled
 * to the same Frobenius norm (delta unchanged), so no input's directions fall under the rank-drop threshold of the Gram
 * eigen-decompositions just because its up and down weights have very different magnitudes. Concat keeps the factors
 * as they are, except with evenSmall (a file saved as fp16): factors so small that fp16 would lose their digits are
 * scaled the same way.
 */
function assembleLayer(
  inputs: MergeInput[],
  list: LayerSource[],
  balance: boolean,
  evenSmall = false,
  /** Leave `down` empty: the caller copies the bytes (see copiedDown). */
  skipDown = false
): { up: Float64Array; down: Float64Array; out: number; inFlat: number; R: number; empty: boolean } {
  const { out, inFlat } = list[0].layer
  let R = 0
  for (const x of list) R += x.layer.rank
  const up = new Float64Array(out * R)
  const down = new Float64Array(skipDown ? 0 : R * inFlat)
  let col = 0
  let empty = true
  for (const x of list) {
    const inp = inputs[x.input]
    const l = x.layer
    const scale = layerScale(inp, l)
    if (scale !== 0) empty = false
    const u = tensorValues(inp.header, inp.data, l.up)
    const d = skipDown ? NO_VALUES : tensorValues(inp.header, inp.data, l.down)
    let cu = scale
    let cd = 1
    if (balance || evenSmall) {
      let nu = 0
      let nd = 0
      for (let i = 0; i < u.length; i++) nu += u[i] * u[i]
      for (let i = 0; i < d.length; i++) nd += d[i] * d[i]
      nu = Math.sqrt(nu) * Math.abs(scale)
      nd = Math.sqrt(nd)
      // One broken value makes the whole decomposition NaN, which would read as a layer without a change. It also makes
      // its norm not finite, so the values are only looked at one by one then (a norm can overflow without one).
      if (
        balance &&
        !(Number.isFinite(scale) && Number.isFinite(nu) && Number.isFinite(nd)) &&
        !(Number.isFinite(scale) && u.every(Number.isFinite) && d.every(Number.isFinite))
      ) {
        throw new Error(`${inp.name}: the layer ${l.base} has a value that is not a finite number, so it cannot be shrunk.`)
      }
      const small = nu < FP16_SMALL * Math.sqrt(u.length) || nd < FP16_SMALL * Math.sqrt(d.length)
      if ((balance || small) && nu > 0 && nd > 0 && Number.isFinite(nu) && Number.isFinite(nd)) {
        const c = Math.sqrt(nd / nu)
        cu = scale * c
        cd = 1 / c
      }
    }
    for (let o = 0; o < out; o++) {
      const src = o * l.rank
      const dst = o * R + col
      for (let c = 0; c < l.rank; c++) up[dst + c] = cu * u[src + c]
    }
    if (skipDown) {
      // nothing to stack
    } else if (cd === 1) down.set(d, col * inFlat)
    else for (let i = 0; i < d.length; i++) down[col * inFlat + i] = cd * d[i]
    col += l.rank
  }
  return { up, down, out, inFlat, R, empty }
}

const NO_VALUES = new Float64Array(0)

/**
 * The down weights of an exact merge are the inputs' own, one below the other: when they are stored in the type of the
 * result they are copied as they are, without a trip through doubles. Null when they must be worked out (another type,
 * or fp16, where very small factors are scaled).
 */
function copiedDown(inputs: MergeInput[], list: LayerSource[], dtype: string): Buffer | null {
  if (dtype === 'F16') return null
  const parts: Buffer[] = []
  for (const { input, layer } of list) {
    const { header, data } = inputs[input]
    const t = header.tensors[layer.down]
    if (t.dtype !== dtype || t.offsets[1] - t.offsets[0] !== numel(t.shape) * dtypeBytes(dtype)! || t.offsets[1] > data.length) return null
    parts.push(data.subarray(t.offsets[0], t.offsets[1]))
  }
  return Buffer.concat(parts)
}

/** What a thread needs to work out any layer of this merge, by its index in the merge's layer order. */
export function layerMerger(inputs: MergeInput[], recipe: LoraMergeRecipe): (index: number) => MergedLayer {
  const parsed = inputs.map((i) => parseLoraLayers(i.header))
  const { order, sources } = collectSources(parsed)
  const firstLayer = parsed[0].layers.values().next().value as LoraLayer
  const dtype = outputDtype(recipe.dtype, inputs[0].header.tensors[firstLayer.up].dtype)
  const shrink = recipe.mode === 'shrink'
  return (index) => {
    const list = sources.get(order[index])!
    const copied = shrink ? null : copiedDown(inputs, list, dtype)
    const asm = assembleLayer(inputs, list, shrink, dtype === 'F16', copied !== null)
    let { up, down } = asm
    let rank = asm.R
    let energyKept = 1
    if (shrink && rank > recipe.rank) {
      const s = shrinkLayer(up, down, asm.out, asm.inFlat, rank, recipe.rank)
      up = s.up
      down = s.down
      rank = s.k
      energyKept = s.energyKept
    }
    return { down: copied ?? encodeValues(down, dtype), up: encodeValues(up, dtype), rank, energyKept, ...(asm.empty ? { empty: true } : {}) }
  }
}

/** Number of layers, and roughly the memory one of them takes while it is worked out (six copies of its factors as doubles). */
export function layerNeeds(inputs: MergeInput[]): { layers: number; bytes: number } {
  const { order, sources } = collectSources(inputs.map((i) => parseLoraLayers(i.header)))
  let bytes = 0
  for (const list of sources.values()) {
    const { out, inFlat } = list[0].layer
    bytes = Math.max(bytes, 6 * 8 * (out + inFlat) * list.reduce((n, x) => n + x.layer.rank, 0))
  }
  return { layers: order.length, bytes }
}

/**
 * Gives the results of `count` layers one by one, in order. On other threads every layer is asked for at once; the
 * results are taken in order, so the file is always the same. Layers that a lost helper leaves behind are worked out here.
 */
export function inLayerOrder<T>(count: number, makeLocal: () => (index: number) => T, away?: (index: number) => Promise<T>): (index: number) => Promise<T> {
  let local: ((index: number) => T) | null = null
  const here = (index: number): T => (local ??= makeLocal())(index)
  if (!away) return async (index) => here(index)
  const waiting = Array.from({ length: count }, (_, i) => away(i))
  for (const w of waiting) w.catch(() => undefined) // reported when its turn comes
  return async (index) => {
    try {
      return await waiting[index]
    } catch (e) {
      if (e instanceof HelperLost) return here(index)
      throw e // the layer's own error
    }
  }
}

export async function mergeLoras(inputs: MergeInput[], recipe: LoraMergeRecipe, opts: MergeOptions): Promise<MergeResult> {
  const infos = inputs.map((i) => describeMergeInput(i.name, i.header, null))
  const check = checkLoraMerge(
    infos,
    inputs.map((i) => i.header),
    { mode: recipe.mode, rank: recipe.rank, dtype: recipe.dtype, weights: inputs.map((i) => i.weight), blocks: inputs.map((i) => i.blocks) }
  )
  if (check.problems.length > 0) throw new Error(check.problems.join(' '))
  if (inputs.some((i) => !Number.isFinite(i.weight))) throw new Error('Every weight must be a number.')

  const parsed = inputs.map((i) => parseLoraLayers(i.header))
  const { order, sources } = collectSources(parsed)

  // Suffixes of the first input; dtype from its first layer's up weights.
  const firstLayer = parsed[0].layers.values().next().value as LoraLayer
  const downSuffix = firstLayer.down.slice(firstLayer.base.length)
  const upSuffix = firstLayer.up.slice(firstLayer.base.length)
  const dtype = outputDtype(recipe.dtype, inputs[0].header.tensors[firstLayer.up].dtype)

  const tensors: MergeResult['tensors'] = []
  let rankMin = Infinity
  let rankMax = 0
  let energySum = 0
  let energyMin = 1
  /** Layers that have something to keep. */
  let energyLayers = 0
  const shrink = recipe.mode === 'shrink'
  const total = order.length
  let done = 0
  const layerAt = inLayerOrder(total, () => layerMerger(inputs, recipe), opts.layer)
  for (const [index, match] of order.entries()) {
    if (opts.signal?.aborted) throw abortError()
    const ref = sources.get(match)![0].layer
    const { out, inFlat } = ref
    const layer = await layerAt(index)
    const outRank = layer.rank
    if (shrink && !layer.empty) {
      energyLayers++
      energySum += layer.energyKept
      energyMin = Math.min(energyMin, layer.energyKept)
    }
    rankMin = Math.min(rankMin, outRank)
    rankMax = Math.max(rankMax, outRank)
    const downShape = [outRank, ...(ref.downShape.length === 4 ? ref.downShape.slice(1) : [inFlat])]
    const upShape = ref.upShape.length === 4 ? [out, outRank, 1, 1] : [out, outRank]
    const alpha = Buffer.alloc(4)
    alpha.writeFloatLE(outRank, 0)
    tensors.push({ key: `${ref.base}.alpha`, dtype: 'F32', shape: [], data: alpha })
    tensors.push({ key: ref.base + downSuffix, dtype, shape: downShape, data: layer.down })
    tensors.push({ key: ref.base + upSuffix, dtype, shape: upShape, data: layer.up })
    done++
    opts.onProgress?.(done, total)
    await new Promise((r) => setImmediate(r))
    if (opts.signal?.aborted) throw abortError()
  }

  const record: LoraMergeRecord = {
    app: 'RulZ Model Merger',
    appVersion: opts.appVersion,
    kind: 'lora-merge',
    createdAt: (opts.now ? opts.now() : new Date()).toISOString(),
    recipe,
    inputHeaderSha256: opts.inputHeaderSha256
  }
  const metadata: Record<string, string> = {
    format: 'pt',
    rulz_model_merger: JSON.stringify(record),
    ss_network_dim: String(rankMax),
    ss_network_alpha: String(rankMax)
  }
  for (const key of ['ss_base_model', 'modelspec.architecture']) {
    const values = new Set(inputs.map((i) => i.header.metadata[key]).filter((v): v is string => typeof v === 'string' && v !== ''))
    if (values.size === 1) metadata[key] = [...values][0]
  }
  return {
    tensors,
    metadata,
    modules: total,
    rank: { min: rankMin, max: rankMax },
    energyKept: shrink ? { mean: energyLayers > 0 ? energySum / energyLayers : 1, min: energyMin } : null
  }
}

/** The ranks a rank table lists: 8, 16, 32, 64, 128 and the chosen one, each capped at the largest layer rank. */
export function rankTableRanks(maxRank: number, chosen: number): number[] {
  const set = new Set<number>()
  for (const r of [8, 16, 32, 64, 128, chosen]) {
    if (!Number.isFinite(r)) continue
    set.add(Math.min(Math.max(1, Math.floor(r)), Math.max(1, maxRank)))
  }
  return [...set].sort((a, b) => a - b)
}

/** What a thread needs for the energy shares of any layer, by its index in the merge's layer order. No shares ([]) for a
 *  layer where every input has strength 0. */
export function layerEnergies(inputs: MergeInput[]): (index: number, ranks: number[]) => number[] {
  const { order, sources } = collectSources(inputs.map((i) => parseLoraLayers(i.header)))
  return (index, ranks) => {
    // Assembled for every layer: it stops at a value that is not finite, as the shrink does.
    const asm = assembleLayer(inputs, sources.get(order[index])!, true)
    if (asm.empty) return []
    return asm.R <= ranks[0] ? ranks.map(() => 1) : layerEnergyAtRanks(asm.up, asm.down, asm.out, asm.inFlat, asm.R, ranks)
  }
}

/**
 * The share of each layer's energy kept at several target ranks, for the weighted sum of the inputs (one input is
 * allowed). One decomposition per layer gives all ranks at once, and it is the one a shrink uses: the share at the
 * chosen rank equals the energy a shrink to that rank reports. A layer whose rank is at or under a target keeps all of
 * it there (as in a shrink, which leaves such a layer alone).
 */
export async function computeRankTable(
  inputs: MergeInput[],
  chosenRank: number,
  opts: { onProgress?: (done: number, total: number) => void; signal?: AbortSignal; energy?: (index: number, ranks: number[]) => Promise<number[]> } = {}
): Promise<LoraRankTable> {
  const infos = inputs.map((i) => describeMergeInput(i.name, i.header, null))
  const check = checkLoraMerge(
    infos,
    inputs.map((i) => i.header),
    { mode: 'shrink', rank: chosenRank, dtype: 'source', weights: inputs.map((i) => i.weight), blocks: inputs.map((i) => i.blocks) }
  )
  if (check.problems.length > 0) throw new Error(check.problems.join(' '))
  if (inputs.some((i) => !Number.isFinite(i.weight))) throw new Error('Every weight must be a number.')
  const { order, sources } = collectSources(inputs.map((i) => parseLoraLayers(i.header)))
  let maxRank = 1
  for (const match of order) {
    let R = 0
    for (const x of sources.get(match)!) R += x.layer.rank
    maxRank = Math.max(maxRank, R)
  }
  const ranks = rankTableRanks(maxRank, chosenRank)
  const sum = ranks.map(() => 0)
  const min = ranks.map(() => 1)
  let counted = 0
  const total = order.length
  let done = 0
  const energyAt = inLayerOrder(
    total,
    () => {
      const energies = layerEnergies(inputs)
      return (index) => energies(index, ranks)
    },
    opts.energy && ((index) => opts.energy!(index, ranks))
  )
  for (let index = 0; index < order.length; index++) {
    if (opts.signal?.aborted) throw abortError()
    const energy = await energyAt(index)
    if (energy.length > 0) {
      counted++
      for (let i = 0; i < ranks.length; i++) {
        sum[i] += energy[i]
        min[i] = Math.min(min[i], energy[i])
      }
    }
    done++
    opts.onProgress?.(done, total)
    await new Promise((r) => setImmediate(r))
    if (opts.signal?.aborted) throw abortError()
  }
  return {
    rows: ranks.map((rank, i) => ({ rank, mean: counted > 0 ? sum[i] / counted : 1, min: min[i] })),
    layers: total,
    maxRank
  }
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** y = up (out x r) @ (down (r x n) @ v), times scale. */
function applyLayer(up: Float64Array, down: Float64Array, out: number, r: number, n: number, v: Float64Array, scale: number): Float64Array {
  const t = new Float64Array(r)
  for (let i = 0; i < r; i++) {
    let sum = 0
    const row = i * n
    for (let c = 0; c < n; c++) sum += down[row + c] * v[c]
    t[i] = sum
  }
  const y = new Float64Array(out)
  for (let o = 0; o < out; o++) {
    let sum = 0
    const row = o * r
    for (let i = 0; i < r; i++) sum += up[row + i] * t[i]
    y[o] = sum * scale
  }
  return y
}

function norm(a: Float64Array): number {
  let sum = 0
  for (const x of a) sum += x * x
  return Math.sqrt(sum)
}

/** One input's factors of a layer, for the check after saving. */
interface Part {
  layer: LoraLayer
  up: Float64Array
  down: Float64Array
  scale: number
  /** Its block has a strength other than 1. */
  ownStrength: boolean
}

/** What the check after saving needs of an input: what the merge read, and the strengths the recipe asks for. */
type VerifyInput = { header: SafetensorsHeader; data: Buffer; weight: number; blocks?: Record<string, number> }

/**
 * One layer of every block that has a strength other than 1, for each input that has one: a wrong strength there must not
 * slip between the evenly spaced layers. Layers that are looked at anyway go first; one without weights (never trained)
 * would not show a wrong strength, so it is only taken when the block has no other.
 */
function changedBlockLayers(inputs: VerifyInput[], parsed: Array<{ layers: Map<string, LoraLayer> }>, looked: ReadonlySet<string>): Set<string> {
  const picked = new Set<string>()
  inputs.forEach((inp, i) => {
    if (!inp.blocks) return
    const byBlock = new Map<string, LoraLayer[]>()
    for (const layer of parsed[i].layers.values()) {
      if (blockStrength(inp.blocks, layer) === 1) continue
      const key = blockOf(layer)
      const list = byBlock.get(key)
      if (list) list.push(layer)
      else byBlock.set(key, [layer])
    }
    const trained = (l: LoraLayer): boolean => [l.up, l.down].every((k) => tensorValues(inp.header, inp.data, k).some((x) => x !== 0))
    for (const list of byBlock.values()) picked.add((list.find((l) => looked.has(l.match) && trained(l)) ?? list.find(trained) ?? list[0]).match)
  })
  return picked
}

/** Most difference that the rounding of the saved type explains, as a share of the layer's change. */
const ROUNDING = 0.02
/** A layer that changes a vector by less than this share of its length does nothing, and a small type may store it as 0. */
const NO_CHANGE = 1e-9

/** The smallest of up to three measurements. A layer of a very low rank can by chance do almost nothing to one vector, and the
 *  rounding then looks large beside it; a real fault shows with every vector. */
function surely(measure: () => number): number {
  let best = measure()
  for (let n = 0; n < 2 && best > ROUNDING; n++) best = Math.min(best, measure())
  return best
}

/** Strength of the weakest direction a shrunk layer keeps: its up columns and down rows are the directions (see shrinkLayer). */
function weakestKept(up: Float64Array, down: Float64Array, rank: number): number {
  let least = Infinity
  for (let r = 0; r < rank; r++) {
    const row = down.subarray((r * down.length) / rank, ((r + 1) * down.length) / rank)
    let column = 0
    for (let o = r; o < up.length; o += rank) column += up[o] * up[o]
    least = Math.min(least, Math.sqrt(column) * norm(row))
  }
  return least
}

export function verifyMergedLora(
  // With `read` the saved file is fetched a tensor at a time; what it gives is used up before the next call.
  merged: { header: SafetensorsHeader } & ({ data: Buffer } | { read: (key: string) => TensorSlice }),
  inputs: VerifyInput[],
  recipe: LoraMergeRecipe
): { ok: boolean; message: string; checkedModules: number; maxRelError: number } {
  const slice = (key: string): TensorSlice => ('read' in merged ? merged.read(key) : merged)
  // A copy of the values, so it outlives the next read.
  const savedValues = (key: string): Float64Array => {
    const s = slice(key)
    return tensorValues(s.header, s.data, key)
  }
  const fail = (message: string, checked = 0, err = 0): { ok: boolean; message: string; checkedModules: number; maxRelError: number } => ({
    ok: false,
    message,
    checkedModules: checked,
    maxRelError: err
  })
  const out = parseLoraLayers(merged.header)
  if (out.unsupported !== null) return fail(`The saved file is not a plain LoRA: ${out.unsupported}.`)
  const parsed = inputs.map((i) => parseLoraLayers(i.header))
  const expected = new Map<string, Array<{ input: number; layer: LoraLayer }>>()
  parsed.forEach((p, input) => {
    for (const [match, layer] of p.layers) {
      const list = expected.get(match)
      if (list) list.push({ input, layer })
      else expected.set(match, [{ input, layer }])
    }
  })
  if (out.layers.size !== expected.size) {
    return fail(`The saved file has ${out.layers.size} layers but the inputs have ${expected.size} between them.`)
  }
  const matches: string[] = []
  for (const [match, layer] of out.layers) {
    const src = expected.get(match)
    if (!src) return fail(`The saved file has a layer (${layer.base}) that no input has.`)
    const ref = src[0].layer
    if (layer.out !== ref.out || layer.inFlat !== ref.inFlat) return fail(`The layer ${layer.base} has the wrong shape in the saved file.`)
    const sum = src.reduce((n, x) => n + x.layer.rank, 0)
    if (recipe.mode === 'concat' && layer.rank !== sum) {
      return fail(`The layer ${layer.base} has rank ${layer.rank} in the saved file but should have ${sum}.`)
    }
    if (recipe.mode === 'shrink' && (layer.rank < 1 || layer.rank > Math.max(sum, 1) || layer.rank > Math.max(recipe.rank, 1))) {
      return fail(`The layer ${layer.base} has rank ${layer.rank} in the saved file, outside what the recipe allows.`)
    }
    if (layer.alpha === null) return fail(`The layer ${layer.base} has no alpha value in the saved file.`)
    const alpha = savedValues(layer.alpha)[0]
    if (alpha !== layer.rank) return fail(`The layer ${layer.base} has alpha ${alpha} but rank ${layer.rank}.`)
    matches.push(match)
  }
  // Finite values everywhere.
  for (const layer of out.layers.values()) {
    for (const key of [layer.up, layer.down]) {
      const s = slice(key)
      if (!allFinite(s.header, s.data, key)) return fail(`The saved file has a value that is not a finite number (${key}).`)
    }
  }
  /** The inputs' factors of one layer with the scale of each, worked out here and not with the merge's own layerScale, so a
   *  mistake there is found. */
  const partsOf = (src: LayerSource[]): Part[] =>
    src.map((x) => {
      const inp = inputs[x.input]
      const alphaVal = x.layer.alpha === null ? null : tensorValues(inp.header, inp.data, x.layer.alpha)[0]
      const strength = blockStrength(inp.blocks, x.layer)
      return {
        layer: x.layer,
        up: tensorValues(inp.header, inp.data, x.layer.up),
        down: tensorValues(inp.header, inp.data, x.layer.down),
        scale: alphaVal === null ? inp.weight * strength : (inp.weight * strength * alphaVal) / x.layer.rank,
        ownStrength: strength !== 1
      }
    })
  /**
   * How far the saved layer is from the weighted sum of the inputs, both applied to v, as a share of the sum. `chosen`:
   * v was made for this layer, so an input may by chance do almost nothing to it; the rounding of that input is then
   * compared with what it does to any vector. `dropped`: how much a lower rank may change a vector of length 1.
   */
  const difference = (layer: LoraLayer, up: Float64Array, down: Float64Array, inputParts: Part[], v: Float64Array, chosen?: { dropped: number }): number => {
    const got = applyLayer(up, down, layer.out, layer.rank, layer.inFlat, v, 1)
    const want = new Float64Array(layer.out)
    let parts = 0
    let floor = chosen ? NO_CHANGE * norm(v) : 0
    let live = false
    for (const p of inputParts) {
      if (p.scale !== 0) live = true
      const y = applyLayer(p.up, p.down, p.layer.out, p.layer.rank, p.layer.inFlat, v, p.scale)
      parts += norm(y)
      if (chosen) floor += (0.25 * Math.abs(p.scale) * norm(p.up) * norm(p.down) * norm(v)) / Math.sqrt(p.layer.rank * p.layer.inFlat)
      for (let o = 0; o < want.length; o++) want[o] += y[o]
    }
    // Every input has strength 0 here: there is no size to compare with, and nothing may be left of the layer.
    if (!live) return got.some((g) => g !== 0) ? 1 : 0
    const diff = Math.max(0, norm(got.map((g, o) => g - want[o])) - (chosen ? chosen.dropped * norm(v) : 0))
    // Inputs that nearly cancel each other leave a sum smaller than the rounding of its parts: then the parts count.
    const size = Math.max(norm(want), 0.1 * parts, floor)
    return size > 0 ? diff / size : diff
  }

  const spaced = Math.min(16, matches.length)
  const looked = new Set(Array.from({ length: spaced }, (_, p) => matches[spaced === 1 ? 0 : Math.round((p * (matches.length - 1)) / (spaced - 1))]))
  const changed = changedBlockLayers(inputs, parsed, looked)
  for (const match of changed) looked.add(match)
  const picks = looked.size
  const rand = mulberry32(0x5eed1234)
  let maxRel = 0
  /** Shrink with block strengths: the largest difference that the lower rank does not explain. */
  let maxKept = 0
  for (const match of looked) {
    const layer = out.layers.get(match)!
    const src = expected.get(match)!
    const up = savedValues(layer.up)
    const down = savedValues(layer.down)
    const parts = partsOf(src)
    const anyVector = (): Float64Array => Float64Array.from({ length: layer.inFlat }, () => rand() * 2 - 1)
    let rel = difference(layer, up, down, parts, anyVector())
    // At a very low rank a vector can by chance miss the layer, and then the rounding looks large: others decide.
    if (recipe.mode === 'concat' && rel > ROUNDING) rel = surely(() => difference(layer, up, down, parts, anyVector()))
    if (!changed.has(match)) {
      maxRel = Math.max(maxRel, rel)
      continue
    }
    // A layer of a block with its own strength is looked at more closely.
    const faults: number[] = []
    const test = (vector: () => Float64Array, dropped = 0): void => {
      faults.push(surely(() => difference(layer, up, down, parts, vector(), { dropped })))
    }
    /** The rows of down weights added up, each with a random sign. A layer saved as zeros has none: any vector will do. */
    const alongRows = (rows: Float64Array) => (): Float64Array => {
      const v = new Float64Array(layer.inFlat)
      for (let at = 0; at < rows.length; at += v.length) {
        const sign = rand() < 0.5 ? -1 : 1
        for (let i = 0; i < v.length; i++) v[i] += sign * rows[at + i]
      }
      return norm(v) > 0 ? v : anyVector()
    }
    const cut = layer.rank < src.reduce((n, x) => n + x.layer.rank, 0)
    // A lower rank drops whole directions and leaves the others as they were. So for a vector along the rows of the saved
    // down weights the layer equals the full sum, however much was dropped.
    test(cut ? alongRows(down) : anyVector)
    // And it drops the weakest directions: no vector may lose more than the weakest one that was kept gives. Tried along
    // the rows of each input with its own strength, where that input shows most.
    const dropped = cut ? 1.05 * weakestKept(up, down, layer.rank) : 0
    for (const p of parts) if (p.ownStrength) test(alongRows(p.down), dropped)
    const fault = Math.max(...faults)
    if (recipe.mode === 'concat') maxRel = Math.max(maxRel, fault)
    else {
      maxRel = Math.max(maxRel, rel)
      maxKept = Math.max(maxKept, fault)
    }
  }
  if (!Number.isFinite(maxRel) || !Number.isFinite(maxKept)) return fail('The saved file could not be compared with the weighted sum: a value is not a finite number.', picks)
  const pct = `${(maxRel * 100).toFixed(1)}%`
  const layersWord = `${picks} layer${picks === 1 ? '' : 's'}`
  if (recipe.mode === 'concat') {
    if (maxRel > ROUNDING) {
      return {
        ok: false,
        message: `Checked ${layersWord}: the merged LoRA differs from the weighted sum by up to ${pct}, more than rounding explains.`,
        checkedModules: picks,
        maxRelError: maxRel
      }
    }
    return {
      ok: true,
      message: `Checked ${layersWord}: the merged LoRA equals the weighted sum (largest difference ${pct}).`,
      checkedModules: picks,
      maxRelError: maxRel
    }
  }
  if (maxKept > ROUNDING) {
    return {
      ok: false,
      message: `Checked ${layersWord}: the shrunk LoRA differs from the weighted sum by ${(maxKept * 100).toFixed(1)}% more than the lower rank explains.`,
      checkedModules: picks,
      maxRelError: maxKept
    }
  }
  return {
    ok: true,
    message: `Checked ${layersWord}: the shrunk LoRA differs from the weighted sum by at most ${pct} (the part dropped by the lower rank).`,
    checkedModules: picks,
    maxRelError: maxRel
  }
}
