// Pure checks for a merge: what a safetensors header says about a model, and whether two or three files can be merged.
import type { BlockNodeOption, LoraFileInfo, MergeCheck, MergeMode, MergeSourceKind, ModelFileInfo } from '@shared/merge'
import type { SafetensorsHeader, SafetensorsTensor } from '../models/safetensors'

const CHECKPOINT_PREFIX = 'model.diffusion_model.'
const UNET_PREFIX = 'diffusion_model.'
const QUANT_WEIGHT_DTYPES = new Set(['I8', 'U8', 'F8_E4M3', 'F8_E5M2', 'F4', 'U4'])
const EXCLUDED_BLOCK_NODES = new Set(['ModelMergeSimple', 'ModelMergeAdd', 'ModelMergeSubtract'])

function asRecord(v: unknown): Record<string, unknown> {
  return v !== null && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : {}
}

// Other prefixes ComfyUI strips (unet_prefix_from_state_dict in comfy/model_detection.py): Cosmos and Anima, audio models,
// AuraFlow and others. Like there, a few keys that happen to start this way do not count.
const OTHER_PREFIXES = ['net.', 'model.model.', 'model.']
const OTHER_PREFIX_MIN_KEYS = 6

function detectPrefix(keys: string[]): string {
  if (keys.some((k) => k.startsWith(CHECKPOINT_PREFIX))) return CHECKPOINT_PREFIX
  if (keys.some((k) => k.startsWith(UNET_PREFIX))) return UNET_PREFIX
  return OTHER_PREFIXES.find((p) => keys.filter((k) => k.startsWith(p)).length >= OTHER_PREFIX_MIN_KEYS) ?? ''
}

/** The diffusion model's tensors with the prefix removed. For a full checkpoint only keys under the prefix count. */
export function normalizeKeys(header: SafetensorsHeader): { prefix: string; keys: Map<string, SafetensorsTensor> } {
  const names = Object.keys(header.tensors)
  const prefix = detectPrefix(names)
  const keys = new Map<string, SafetensorsTensor>()
  for (const name of names) {
    if (prefix === '') keys.set(name, header.tensors[name])
    else if (name.startsWith(prefix)) keys.set(name.slice(prefix.length), header.tensors[name])
  }
  return { prefix, keys }
}

/** The name ComfyUI gives a diffusion-model key (without its prefix): for the Flux family it loads (and so saves)
 *  `<x>_norm.scale` as `<x>_norm.weight` (process_unet_state_dict in comfy/supported_models.py). */
export const comfyName = (key: string): string => (key.endsWith('_norm.scale') ? `${key.slice(0, -'.scale'.length)}.weight` : key)

/** normalizeKeys with ComfyUI's names. For comparing two files by name, where one may have been saved by ComfyUI and the
 *  other not. */
export function comparableKeys(header: SafetensorsHeader): Map<string, SafetensorsTensor> {
  const out = new Map<string, SafetensorsTensor>()
  for (const [k, t] of normalizeKeys(header).keys) out.set(comfyName(k), t)
  return out
}

function labelFromText(text: string): string | null {
  const t = text.toLowerCase()
  if (t.includes('nvfp4')) return 'nvfp4'
  if (t.includes('int8')) return 'int8'
  if (t.includes('fp8') || t.includes('float8')) return 'fp8'
  if (t.includes('fp4') || t.includes('float4')) return 'fp4'
  return null
}

function detectQuantization(
  header: SafetensorsHeader,
  keys: Map<string, SafetensorsTensor>,
  name: string
): { quantized: boolean; label: string | null } {
  const hasScales = [...keys.keys()].some((k) => /scale|comfy_quant/.test(k))
  const hasScale2 = [...keys.keys()].some((k) => k.endsWith('weight_scale_2'))
  const formats = new Set<string>()
  if (hasScales) {
    for (const [k, t] of keys) {
      if (!k.endsWith('.weight') || !QUANT_WEIGHT_DTYPES.has(t.dtype)) continue
      if (t.dtype === 'I8') formats.add('int8')
      else if (t.dtype === 'F8_E4M3' || t.dtype === 'F8_E5M2') formats.add('fp8')
      else if (t.dtype === 'F4') formats.add('fp4')
      else formats.add(hasScale2 ? 'nvfp4' : 'fp4') // U8 / U4 hold packed 4-bit values
    }
  }
  const metaKeys = Object.keys(header.metadata).filter((k) => /quant/i.test(k))
  const quantized = formats.size > 0 || metaKeys.length > 0
  if (!quantized) return { quantized: false, label: null }
  const hint = labelFromText(name)
  let label: string | null
  if (formats.size > 1) label = 'mixed'
  else if (formats.size === 1) {
    label = [...formats][0]
    if (label === 'fp4' && hint === 'nvfp4') label = 'nvfp4' // weak hint: the name settles an ambiguous 4-bit format
  } else {
    label = labelFromText(metaKeys.map((k) => header.metadata[k]).join(' ')) ?? hint
  }
  return { quantized, label }
}

export function describeModelFile(name: string, header: SafetensorsHeader | null, error?: string): ModelFileInfo {
  if (!header) {
    return {
      name,
      readable: false,
      error: error ?? 'The file was not read.',
      sizeBytes: null,
      tensorCount: 0,
      dtypes: {},
      quantized: false,
      quantLabel: null,
      keyPrefix: ''
    }
  }
  const dtypes: Record<string, number> = {}
  for (const t of Object.values(header.tensors)) dtypes[t.dtype] = (dtypes[t.dtype] ?? 0) + 1
  const { prefix, keys } = normalizeKeys(header)
  const q = detectQuantization(header, keys, name)
  return {
    name,
    readable: true,
    error: null,
    sizeBytes: header.fileBytes,
    tensorCount: Object.keys(header.tensors).length,
    dtypes,
    quantized: q.quantized,
    quantLabel: q.label,
    keyPrefix: prefix
  }
}

function floatInputs(node: Record<string, unknown>): { required: Record<string, unknown>; floats: string[] } {
  const input = asRecord(node.input)
  const required = asRecord(input.required)
  const optional = asRecord(input.optional)
  const floats: string[] = []
  for (const group of [required, optional]) {
    for (const [k, spec] of Object.entries(group)) {
      if (Array.isArray(spec) && spec[0] === 'FLOAT') floats.push(k)
    }
  }
  return { required, floats }
}

/**
 * The keys that start with `prefix` form one contiguous run in a sorted key list. Returns its [lo, hi) bounds
 * (lo === hi when none match). Same startsWith meaning as before: "double_blocks.1" also covers "double_blocks.10.x".
 */
function prefixRange(sorted: string[], prefix: string): [number, number] {
  let lo = 0
  let hi = sorted.length
  while (lo < hi) {
    const mid = (lo + hi) >>> 1
    if (sorted[mid] < prefix) lo = mid + 1
    else hi = mid
  }
  const start = lo
  let end = sorted.length
  while (lo < end) {
    const mid = (lo + end) >>> 1
    if (sorted[mid].startsWith(prefix)) lo = mid + 1
    else end = mid
  }
  return [start, lo]
}

/** Block merge nodes on the server (two MODEL inputs plus FLOAT block inputs), scored against model A's keys. */
export function blockNodeOptions(objectInfo: Record<string, unknown>, aHeader: SafetensorsHeader | null): BlockNodeOption[] {
  const keyList = aHeader ? [...normalizeKeys(aHeader).keys.keys()].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0)) : null
  const out: BlockNodeOption[] = []
  for (const [name, raw] of Object.entries(objectInfo)) {
    if (!name.startsWith('ModelMerge') || EXCLUDED_BLOCK_NODES.has(name)) continue
    const { required, floats } = floatInputs(asRecord(raw))
    const isModel = (k: string): boolean => {
      const spec = required[k]
      return Array.isArray(spec) && spec[0] === 'MODEL'
    }
    if (!isModel('model1') || !isModel('model2') || floats.length === 0) continue
    let match: number | null = null
    let activeInputs = floats
    if (keyList) {
      const ranges = floats.map((f) => prefixRange(keyList, f))
      activeInputs = floats.filter((_, i) => ranges[i][1] > ranges[i][0])
      // Share of A's layers that some input controls. Counting matched inputs instead would rank a generic DiT node
      // above the model's own node when that node has inputs for more blocks than this model has.
      // Covered = size of the union of the ranges (ranges of different inputs can overlap).
      let covered = 0
      let curEnd = 0
      for (const [s, e] of ranges.filter((r) => r[1] > r[0]).sort((x, y) => x[0] - y[0])) {
        const from = Math.max(s, curEnd)
        if (e > from) covered += e - from
        if (e > curEnd) curEnd = e
      }
      match = keyList.length > 0 ? covered / keyList.length : 0
    }
    out.push({ node: name, inputs: floats, match, activeInputs })
  }
  out.sort((x, y) => {
    if (x.match === null && y.match !== null) return 1
    if (x.match !== null && y.match === null) return -1
    if (x.match !== null && y.match !== null && x.match !== y.match) return y.match - x.match
    return x.node.localeCompare(y.node)
  })
  return out
}

const BASE_MODEL_PREFIX = 'base_model.model.'
const TE_PREFIXES = ['lora_te', 'text_encoder.', 'text_encoders.', 'text_model.', 'clip_l.', 'clip_g.', 't5xxl.', 'conditioner.']
const TE_PATTERN = /^(te\d?\.|text_encoders?_\d+\.)/

/** True for a LoRA key that belongs to a text encoder (lora_te*, text_encoder.*, te1.*, clip_l.*, t5xxl.*, ...). */
export function isTextEncoderLoraKey(key: string): boolean {
  const k = key.startsWith(BASE_MODEL_PREFIX) ? key.slice(BASE_MODEL_PREFIX.length) : key
  return TE_PREFIXES.some((p) => k.startsWith(p)) || TE_PATTERN.test(k)
}

type LoraFormat = 'LoRA' | 'LoKr' | 'LoHa' | 'OFT' | 'BOFT'
// Longest suffixes first. rank: the suffix names a down / A matrix (its smaller dimension is the rank). oft_blocks is
// OFT (3-D, [blocks, b, b]) or BOFT (4-D, [m, blocks, b, b]); the loop below tells them apart by the shape.
const LORA_SUFFIXES: Array<{ suffix: string; fmt: LoraFormat | 'DoRA' | null; rank?: boolean }> = [
  { suffix: '.oft_blocks', fmt: 'OFT' },
  { suffix: '.rescale', fmt: null },
  { suffix: '.lora_down.weight', fmt: 'LoRA', rank: true },
  { suffix: '.lora_up.weight', fmt: 'LoRA' },
  { suffix: '.lora_A.default.weight', fmt: 'LoRA', rank: true },
  { suffix: '.lora_B.default.weight', fmt: 'LoRA' },
  { suffix: '.lora_A.weight', fmt: 'LoRA', rank: true },
  { suffix: '.lora_B.weight', fmt: 'LoRA' },
  { suffix: '.lora.down.weight', fmt: 'LoRA', rank: true },
  { suffix: '.lora.up.weight', fmt: 'LoRA' },
  { suffix: '_lora.down.weight', fmt: 'LoRA', rank: true },
  { suffix: '_lora.up.weight', fmt: 'LoRA' },
  { suffix: '.lora_linear_layer.down.weight', fmt: 'LoRA', rank: true },
  { suffix: '.lora_linear_layer.up.weight', fmt: 'LoRA' },
  { suffix: '.lora_A', fmt: 'LoRA', rank: true },
  { suffix: '.lora_B', fmt: 'LoRA' },
  { suffix: '.lora_mid.weight', fmt: 'LoRA' },
  { suffix: '.lokr_w1_a', fmt: 'LoKr' },
  { suffix: '.lokr_w1_b', fmt: 'LoKr' },
  { suffix: '.lokr_w2_a', fmt: 'LoKr' },
  { suffix: '.lokr_w2_b', fmt: 'LoKr' },
  { suffix: '.lokr_w1', fmt: 'LoKr' },
  { suffix: '.lokr_w2', fmt: 'LoKr' },
  { suffix: '.lokr_t2', fmt: 'LoKr' },
  { suffix: '.hada_w1_a', fmt: 'LoHa' },
  { suffix: '.hada_w1_b', fmt: 'LoHa' },
  { suffix: '.hada_w2_a', fmt: 'LoHa' },
  { suffix: '.hada_w2_b', fmt: 'LoHa' },
  { suffix: '.hada_t1', fmt: 'LoHa' },
  { suffix: '.hada_t2', fmt: 'LoHa' },
  { suffix: '.dora_scale', fmt: 'DoRA' },
  { suffix: '.alpha', fmt: null },
  { suffix: '.diff_b', fmt: null },
  { suffix: '.diff', fmt: null },
  { suffix: '.w_norm', fmt: null },
  { suffix: '.b_norm', fmt: null }
]

const COMFY_PREFIXES = ['model.diffusion_model.', 'diffusion_model.']
const DIFFUSERS_PREFIXES = ['transformer.', 'unet.', BASE_MODEL_PREFIX]

/** kohya names built from the diffusers names of a UNet (SD 1.x and 2.x, some SDXL files). */
const DIFFUSERS_UNET_NAME = /^lora_unet_(down_blocks|mid_block|up_blocks|conv_in|conv_out|conv_norm_out|time_embedding|add_embedding)(_|$)/

/** `ldmUnet`: model A stores a UNet under its original names (input_blocks...). ComfyUI maps the diffusers names onto those
 *  per model, so the app cannot match them. */
function loraKeyStyle(module: string, ldmUnet: boolean): LoraFileInfo['keyStyle'] {
  if (COMFY_PREFIXES.some((p) => module.startsWith(p))) return 'comfy'
  if (ldmUnet && DIFFUSERS_UNET_NAME.test(module)) return 'diffusers'
  if (module.startsWith('lora_unet_')) return 'kohya'
  if (DIFFUSERS_PREFIXES.some((p) => module.startsWith(p))) return 'diffusers'
  return 'unknown'
}

/** True when a LoRA module ("layers.0.proj.k") targets one part of a weight A stores fused ("layers.0.proj.qkv",
 *  "attn.to_qkv", "ffn.up_gate"). ComfyUI maps such LoRA keys onto the fused weight when it loads them. */
export function isFusedInto(module: string, children: Map<string, string[]>): boolean {
  const dot = module.lastIndexOf('.')
  if (dot < 0) return false
  const parent = module.slice(0, dot)
  const part = bare(module.slice(dot + 1))
  if (!part) return false
  for (const sibling of children.get(parent) ?? []) {
    const pieces = bare(sibling).split('_').filter(Boolean)
    if (pieces.length > 1 && pieces.includes(part)) return true
    // "qkv" holds q, k and v.
    if (pieces.length === 1 && part.length === 1 && /^[qkv]{2,3}$/.test(pieces[0]) && pieces[0].includes(part)) return true
  }
  return false
}

/** Module names of the parts a LoRA may train for each fused weight of A: "x.qkv" gives x.q, x.to_q, x.q_proj ... */
export function fusedPartNames(children: Map<string, string[]>): string[] {
  const out: string[] = []
  for (const [parent, kids] of children) {
    for (const kid of kids) {
      const b = bare(kid)
      const pieces = b.split('_').filter(Boolean)
      let parts: string[] = []
      if (pieces.length > 1) parts = pieces
      else if (/^[qkv]{2,3}$/.test(b)) parts = b.split('')
      for (const p of parts) out.push(`${parent}.${p}`, `${parent}.to_${p}`, `${parent}.${p}_proj`)
    }
  }
  return out
}

function bare(name: string): string {
  return name.replace(/^to_/, '').replace(/_proj$/, '')
}

/** Key prefix of the RulZ AI Trainer's combined files: layout 1 "rz_oft." / "rz_lora.", layout 2 "rz2_oft." / "rz2_lora." /
 *  "rz2_lokr.". Decided by the prefix, never by the file's metadata. */
const COMBINED_PREFIX = /^rz2?_(oft|lora|lokr|loha)\./
const COMBINED_PARTS: Array<{ part: string; label: string }> = [
  { part: 'oft', label: 'OFT' },
  { part: 'lora', label: 'LoRA' },
  { part: 'lokr', label: 'LoKr' },
  { part: 'loha', label: 'LoHa' }
]

/** Why a bake cannot use a combined file: ComfyUI's own LoRA loader does not read the rz_ / rz2_ keys. */
export const COMBINED_BAKE_BLOCK =
  "This file holds several adapters in one (RulZ AI Trainer combined format). ComfyUI's own LoRA loader cannot read it; " +
  'load it with the RulZ OFT + LoRA + LoKr Loader node from ComfyUI-RulZnodes instead.'

/** The parts ("OFT", "LoRA", "LoKr", "LoHa") of a combined file by key prefix, in a fixed order; null when the header
 *  has no combined keys. */
export function combinedParts(keys: Iterable<string>): string[] | null {
  const found = new Set<string>()
  for (const key of keys) {
    const m = COMBINED_PREFIX.exec(key)
    if (m) found.add(m[1])
  }
  if (found.size === 0) return null
  return COMBINED_PARTS.filter((p) => found.has(p.part)).map((p) => p.label)
}

/** "Combined (OFT + LoRA + LoKr)". */
export function combinedFormatName(parts: string[]): string {
  return `Combined (${parts.join(' + ')})`
}

export function describeLoraFile(
  name: string,
  header: SafetensorsHeader | null,
  aHeader: SafetensorsHeader | null,
  error: string | null
): LoraFileInfo {
  if (!header) {
    return {
      name,
      readable: false,
      error: error ?? 'The file was not read.',
      sizeBytes: null,
      tensorCount: 0,
      format: 'unknown',
      rank: null,
      blockSize: null,
      blockedReason: null,
      keyStyle: 'unknown',
      modules: 0,
      match: null,
      textEncoderModules: 0,
      baseModelHint: null
    }
  }
  const formats = new Set<LoraFormat>()
  let dora = false
  let rank: number | null = null
  let blockSize: number | null = null
  const diffusionModules = new Set<string>()
  const teModules = new Set<string>()
  const parts = combinedParts(Object.keys(header.tensors))
  for (const [rawKey, t] of Object.entries(header.tensors)) {
    // A combined file names its layers "rz2_oft.<layer>.oft_blocks": the layer is what comes after the prefix.
    const key = parts ? rawKey.replace(COMBINED_PREFIX, '') : rawKey
    const hit = LORA_SUFFIXES.find((x) => key.endsWith(x.suffix))
    if (!hit) continue
    const module = key.slice(0, key.length - hit.suffix.length)
    if (module === '') continue
    let fmt = hit.fmt
    if (hit.suffix === '.oft_blocks') {
      fmt = t.shape.length >= 4 ? 'BOFT' : 'OFT'
      if (blockSize === null && t.shape.length >= 3) blockSize = t.shape[t.shape.length - 1]
    }
    if (fmt === 'DoRA') dora = true
    else if (fmt) formats.add(fmt)
    if (hit.rank && rank === null && t.shape.length >= 2) rank = Math.min(t.shape[0], t.shape[1])
    if (isTextEncoderLoraKey(module)) teModules.add(module)
    else diffusionModules.add(module)
  }
  let format: string
  if (formats.size === 0) format = 'unknown'
  else if (formats.size > 1) format = 'mixed'
  else format = [...formats][0]
  if (dora && formats.size === 1 && formats.has('LoRA')) format = 'DoRA'
  let blockedReason: string | null = null
  if (parts) {
    // Several adapters in one file: no single rank or block size describes it, and ComfyUI's LoRA loader cannot read it.
    format = combinedFormatName(parts)
    rank = null
    blockSize = null
    blockedReason = COMBINED_BAKE_BLOCK
  }

  const ldmUnet = !!aHeader && [...normalizeKeys(aHeader).keys.keys()].some((k) => k.startsWith('input_blocks.'))
  const styleCount = new Map<LoraFileInfo['keyStyle'], number>()
  for (const m of diffusionModules) {
    const st = loraKeyStyle(m, ldmUnet)
    styleCount.set(st, (styleCount.get(st) ?? 0) + 1)
  }
  let keyStyle: LoraFileInfo['keyStyle'] = 'unknown'
  let best = 0
  for (const st of ['comfy', 'kohya', 'diffusers', 'unknown'] as const) {
    const n = styleCount.get(st) ?? 0
    if (n > best) {
      best = n
      keyStyle = st
    }
  }

  let match: number | null = null
  if (aHeader && (keyStyle === 'comfy' || keyStyle === 'kohya') && diffusionModules.size > 0) {
    // ComfyUI's names: a LoRA made from a model ComfyUI loaded says "<x>_norm" for a weight the file calls "<x>_norm.scale".
    const aKeys = [...comparableKeys(aHeader).keys()]
    let hits = 0
    // Weights of A per parent module, to find fused layers (q/k/v trained apart, stored as one qkv weight).
    const children = new Map<string, string[]>()
    for (const k of aKeys) {
      if (!k.endsWith('.weight')) continue
      const mod = k.slice(0, -'.weight'.length)
      const dot = mod.lastIndexOf('.')
      if (dot < 0) continue
      const parent = mod.slice(0, dot)
      children.set(parent, [...(children.get(parent) ?? []), mod.slice(dot + 1)])
    }
    if (keyStyle === 'comfy') {
      const aSet = new Set(aKeys)
      for (const m of diffusionModules) {
        const prefix = COMFY_PREFIXES.find((p) => m.startsWith(p)) ?? ''
        const x = m.slice(prefix.length)
        if (aSet.has(`${x}.weight`) || aSet.has(x)) hits++
        else if (isFusedInto(x, children)) hits++
      }
    } else {
      const flatten = (s: string): string => s.replace(/\./g, '_')
      const flat = new Set(aKeys.map((k) => flatten(k.endsWith('.weight') ? k.slice(0, -'.weight'.length) : k)))
      // kohya names lose the dots, so the parts of fused weights are listed under their flattened names too.
      for (const v of fusedPartNames(children)) flat.add(flatten(v))
      for (const m of diffusionModules) if (flat.has(m.slice('lora_unet_'.length))) hits++
    }
    match = hits / diffusionModules.size
  }

  let baseModelHint: string | null = null
  for (const k of ['ss_base_model', 'modelspec.architecture', 'ss_base_model_version', 'base_model']) {
    const v = (header.metadata[k] ?? '').trim()
    if (v !== '') {
      baseModelHint = v.slice(0, 80)
      break
    }
  }

  return {
    name,
    readable: true,
    error: null,
    sizeBytes: header.fileBytes,
    tensorCount: Object.keys(header.tensors).length,
    format,
    rank,
    blockSize,
    blockedReason,
    keyStyle,
    modules: diffusionModules.size,
    match,
    textEncoderModules: teModules.size,
    baseModelHint
  }
}

interface Source {
  info: ModelFileInfo
  header: SafetensorsHeader | null
}

// Rough RAM estimate: the source files' sizes times 1.2, or 1.5 when any source is quantized (dequantized while merging).
const RAM_FACTOR_PLAIN = 1.2
const RAM_FACTOR_QUANT = 1.5

/** The merge warns about memory when what it needs is above this share of what is free. */
export const RAM_WARN_SHARE = 0.8

export function formatName(info: ModelFileInfo): string {
  return info.quantized ? (info.quantLabel ?? 'quantized') : 'unquantized'
}

const PACKED_DTYPES = new Set(['U8', 'U4', 'F4'])
/** Quantization data next to a weight (weight_scale, weight_scale_2, input_scale, scale_weight, comfy_quant), not a
 *  layer that merely has "scale" in its name (upscale.weight, scale_shift_table). */
export const QUANT_META_KEY = /(^|\.)(weight_scale(_2)?|input_scale|scale_weight|comfy_quant)$/

/** QUANT_META_KEY and the other values the formats keep next to a weight (old fp8 names, grouped 3 to 6 bit formats). They
 *  say how a layer is stored, not which layers a model has. */
const STORAGE_KEY =
  /(^|\.)(weight_scale(_2)?|input_scale|scale_weight|scale_input|scaled_fp8|comfy_quant|pre_quant_scale|weight_s_rel|weight_s_channel|weight_codebook)$/

/** Bits per value of the grouped formats, which pack a row into int8 and keep a weight_s_rel next to the weight. */
const GROUPED_BITS = [3, 4, 5, 6]

/** The row lengths a weight can have once unpacked; null when its dtype is not packed. */
function groupedWidths(key: string, t: SafetensorsTensor, keys: Map<string, SafetensorsTensor>): number[] | null {
  if (t.dtype !== 'I8' || t.shape.length !== 2 || !keys.has(key.replace(/\.weight$/, '.weight_s_rel'))) return null
  return GROUPED_BITS.map((bits) => (t.shape[1] * 8) / bits)
}

/** Shapes that legitimately differ between storage formats, only when the files can be stored differently (checkMerge
 *  allows mixed formats; the result is saved in A's format): a packed weight against another dtype or packing of the
 *  same layer (same leading dimensions, last one equal or shortened by the packing). */
function formatDependentShape(
  key: string,
  a: SafetensorsTensor,
  b: SafetensorsTensor,
  mixed: boolean,
  ka: Map<string, SafetensorsTensor>,
  kb: Map<string, SafetensorsTensor>
): boolean {
  if (!mixed || !key.endsWith('.weight')) return false
  const ga = groupedWidths(key, a, ka)
  const gb = groupedWidths(key, b, kb)
  if (ga || gb) {
    const widths = (t: SafetensorsTensor, g: number[] | null): number[] =>
      g ?? (PACKED_DTYPES.has(t.dtype) ? [t.shape[1], t.shape[1] * 2] : [t.shape[1]])
    const wb = widths(b, gb)
    return a.shape.length === 2 && b.shape.length === 2 && a.shape[0] === b.shape[0] && widths(a, ga).some((w) => wb.includes(w))
  }
  if (a.dtype === b.dtype) return false
  const [packed, wide] = PACKED_DTYPES.has(a.dtype) ? [a, b] : PACKED_DTYPES.has(b.dtype) ? [b, a] : [null, null]
  if (!packed || !wide || packed.shape.length !== wide.shape.length || packed.shape.length === 0) return false
  const last = packed.shape.length - 1
  if (packed.shape.some((d, i) => i < last && d !== wide.shape[i])) return false
  return packed.shape[last] === wide.shape[last] || packed.shape[last] * 2 === wide.shape[last]
}

export function comparePair(la: string, a: SafetensorsHeader, lb: string, b: SafetensorsHeader, problems: string[], mixed: boolean): void {
  const layersOf = (all: Map<string, SafetensorsTensor>): Map<string, SafetensorsTensor> => new Map([...all].filter(([k]) => !STORAGE_KEY.test(k)))
  const allA = comparableKeys(a)
  const allB = comparableKeys(b)
  const ka = layersOf(allA)
  const kb = layersOf(allB)
  const smaller = Math.min(ka.size, kb.size)
  if (smaller === 0) {
    problems.push(`${la} and ${lb} look like different model types (no diffusion-model layers found in one of them).`)
    return
  }
  let shared = 0
  const badShape: string[] = []
  let badCount = 0
  for (const [k, ta] of ka) {
    const tb = kb.get(k)
    if (!tb) continue
    shared++
    if (formatDependentShape(k, ta, tb, mixed, allA, allB)) continue
    if (ta.shape.length !== tb.shape.length || ta.shape.some((d, i) => d !== tb.shape[i])) {
      badCount++
      if (badShape.length < 3) badShape.push(k)
    }
  }
  const pct = Math.round((shared / smaller) * 100)
  if (shared / smaller < 0.9) {
    problems.push(`${la} and ${lb} look like different model types (only ${pct}% of their layers match).`)
  }
  if (badCount > 0) {
    problems.push(
      `${la} and ${lb} have ${badCount} layer${badCount === 1 ? '' : 's'} with a different shape (for example ${badShape.join(', ')}).`
    )
  }
}

export function checkMerge(input: {
  kind: MergeSourceKind
  mode: MergeMode
  a: Source | null
  b: Source | null
  c: Source | null
  objectInfo: Record<string, unknown>
  ramFreeBytes: number | null
  loras: LoraFileInfo[]
}): MergeCheck {
  const problems: string[] = []
  const warnings: string[] = []
  const { a, b, c, mode } = input
  const bake = mode === 'bake'
  const needC = mode === 'addDifference'
  const named = (s: Source | null): boolean => !!s && s.info.name.trim() !== ''

  if (!named(a)) problems.push('Choose model A.')
  if (!bake && !named(b)) problems.push('Choose model B.')
  if (needC && !named(c)) problems.push('Difference mode needs a model C (the model subtracted from B).')
  if (!bake && named(a) && named(b) && a!.info.name === b!.info.name) {
    problems.push('A and B are the same file. Choose two different models.')
  }
  if (needC && named(c) && named(a) && c!.info.name === a!.info.name) {
    problems.push('C is the same file as A. Choose a different model C.')
  }
  if (needC && named(c) && named(b) && c!.info.name === b!.info.name) {
    problems.push('C is the same file as B, so there is no difference to add. Choose a different model C.')
  }

  const labelled: Array<[string, Source | null, boolean]> = [
    ['A', a, true],
    ['B', b, !bake],
    ['C', c, needC]
  ]
  const needed = labelled.filter(([, s, need]) => need && named(s))
  const readable = (s: Source | null): s is Source => !!s && s.info.readable && s.header !== null
  let anyUnreadable = needed.length < (bake ? 1 : needC ? 3 : 2)
  for (const [label, s] of needed) {
    if (!readable(s)) {
      anyUnreadable = true
      const why = s!.info.error ? ` (${s!.info.error})` : ''
      warnings.push(`${label} could not be read${why}, so it was not checked. ComfyUI will report a mismatch itself.`)
    }
  }

  // Two files with the same label ("mixed") can still store one layer in different formats.
  const storedDifferently = (x: Source, y: Source): boolean => formatName(x.info) !== formatName(y.info) || (x.info.quantized && y.info.quantized)
  if (!bake && readable(a) && readable(b)) comparePair('A', a.header!, 'B', b.header!, problems, storedDifferently(a, b))
  if (needC && readable(b) && readable(c)) comparePair('B', b.header!, 'C', c.header!, problems, storedDifferently(b, c))

  // One warning per quantization label ("A and B are int8"), not one per source.
  const byLabel = new Map<string, string[]>()
  for (const [label, s] of needed) {
    if (readable(s) && s.info.quantized) {
      const q = s.info.quantLabel ?? 'quantized'
      byLabel.set(q, [...(byLabel.get(q) ?? []), label])
    }
  }
  for (const [q, labels] of byLabel) {
    const who = labels.length === 1 ? `${labels[0]} is` : `${labels.slice(0, -1).join(', ')} and ${labels[labels.length - 1]} are`
    warnings.push(`${who} ${q}: weights are merged, then saved as ${q} again, which adds a little loss. Merging the bf16 originals is best.`)
  }
  if (!bake && readable(a) && readable(b) && formatName(a.info) !== formatName(b.info)) {
    warnings.push(
      `A and B are stored differently (A: ${formatName(a.info)}, B: ${formatName(b.info)}); the result is saved in A's format.`
    )
  }

  if (bake && input.loras.length === 0) problems.push('Add at least one LoRA to bake.')
  for (const l of input.loras) {
    if (!l.readable) {
      anyUnreadable = true
      const why = l.error ? ` (${l.error})` : ''
      warnings.push(`${l.name} could not be read${why}, so it was not checked.`)
      continue
    }
    if (l.blockedReason) {
      problems.push(`${l.name}: ${l.blockedReason}`)
      continue
    }
    if (l.modules === 0) {
      // A checkpoint's LoraLoader can apply a text-encoder-only LoRA; a diffusion-model file has nothing for it.
      if (input.kind === 'checkpoint' && l.textEncoderModules > 0) {
        warnings.push(`${l.name} only changes the text encoder (${l.textEncoderModules} layers).`)
      } else {
        problems.push(`${l.name} has no layers for the diffusion model.`)
      }
      continue
    }
    if (l.match === null && (l.keyStyle === 'diffusers' || l.keyStyle === 'unknown')) {
      warnings.push(
        `${l.name} uses ${l.keyStyle === 'diffusers' ? 'diffusers' : 'unrecognised'} layer names, so the app cannot check it before baking. After the bake it reports any weights ComfyUI skipped.`
      )
    }
    if (l.match === 0) {
      problems.push(`${l.name} does not fit model A: none of its ${l.modules} layers are in A. It is probably for another model type.`)
    } else if (l.match !== null && l.match < 0.9) {
      warnings.push(`${l.name} fits only ${Math.round(l.match * 100)}% of model A's layers; the rest is skipped.`)
    }
    if (l.textEncoderModules > 0 && input.kind === 'diffusion') {
      warnings.push(
        `${l.name} also changes the text encoder (${l.textEncoderModules} layers); a diffusion-model file has none, so that part is left out.`
      )
    }
  }

  const readableSources = needed.map(([, s]) => s).filter(readable)
  const loraBytes = input.loras.filter((l) => l.readable).reduce((n, l) => n + (l.sizeBytes ?? 0), 0)
  let ramNeeded: number | null = null
  if (readableSources.length > 0) {
    const factor = readableSources.some((s) => s.info.quantized) ? RAM_FACTOR_QUANT : RAM_FACTOR_PLAIN
    ramNeeded = Math.round(
      (readableSources.reduce((n, s) => n + (s.info.sizeBytes ?? s.header!.fileBytes), 0) + loraBytes) * factor
    )
    if (input.ramFreeBytes !== null && ramNeeded > input.ramFreeBytes * RAM_WARN_SHARE) {
      const gib = (n: number): string => (n / 1024 ** 3).toFixed(1)
      warnings.push(
        `The merge may need about ${gib(ramNeeded)} GiB of memory and only ${gib(input.ramFreeBytes)} GiB is free. It may run slowly or fail.`
      )
    }
  }

  const blockNodes = blockNodeOptions(input.objectInfo, a?.header ?? null)
  const best = blockNodes.find((o) => o.match !== null && o.match >= 0.9)
  return {
    a: a?.info ?? null,
    b: b?.info ?? null,
    c: c?.info ?? null,
    compatible: problems.length > 0 ? false : anyUnreadable ? null : true,
    problems,
    warnings,
    blockNodes,
    suggestedBlockNode: best ? best.node : null,
    loras: input.loras,
    ramNeededBytes: ramNeeded,
    ramFreeBytes: input.ramFreeBytes
  }
}
