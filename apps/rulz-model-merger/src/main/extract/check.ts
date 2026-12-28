// Pure checks for "Extract a LoRA": can B - A be saved as a LoRA, how big can the file get, and how much memory it takes.
import { EXTRACT_RANK_MAX, EXTRACT_RANK_MIN, extractMemoryProblem, type ExtractCheck } from '@shared/extract'
import type { MergeSourceKind, ModelFileInfo } from '@shared/merge'
import { comparableKeys, comparePair, isW6a8Weight, QUANT_META_KEY } from '../merge/inspect'
import type { SafetensorsHeader, SafetensorsTensor } from '../models/safetensors'

const GIB = 1024 ** 3
const gib = (n: number): string => (n / GIB).toFixed(1)

export const RANK_PROBLEM = `The rank must be a whole number from ${EXTRACT_RANK_MIN} to ${EXTRACT_RANK_MAX}.`

/** The blocking sentence about memory (needed above what is free). The job queue takes it out of `problems` by this exact
 *  text (the same function builds both) and waits for memory before it fails the job. */
export function memoryProblem(needed: number, free: number): string {
  return extractMemoryProblem(needed, free)
}

export function isExtractRank(rank: unknown): rank is number {
  return Number.isInteger(rank) && (rank as number) >= EXTRACT_RANK_MIN && (rank as number) <= EXTRACT_RANK_MAX
}

/** Values stored next to a quantized weight that are not layers (besides QUANT_META_KEY). */
export const PACKING_KEY = /(^|\.)(weight_s_rel|weight_s_channel|weight_codebook|pre_quant_scale)$/

/** Columns of the unpacked weight per stored column, at most: 4-bit formats keep two values in one, and the grouped
 *  formats of 3 to 6 bits (known by their weight_s_rel) up to 8 / 3. */
function unpackFactor(key: string, t: SafetensorsTensor, keys: Map<string, SafetensorsTensor>): number {
  if (t.dtype === 'U8' || t.dtype === 'U4' || t.dtype === 'F4') return 2
  if (isW6a8Weight(key, t, keys)) return 4 / 3
  if (t.dtype === 'I8' && keys.has(key.replace(/\.weight$/, '.weight_s_rel'))) return 8 / 3
  return 1
}

/** Rows and columns of a layer as the LoRA sees it (a conv weight is flattened), unpacked; null for a 1-D weight. */
function matrixOf(key: string, t: SafetensorsTensor, keys: Map<string, SafetensorsTensor>): { rows: number; cols: number } | null {
  if (t.shape.length < 2) return null
  const cols = t.shape.slice(1).reduce((n, d) => n * d, 1)
  return { rows: t.shape[0], cols: Math.round(cols * unpackFactor(key, t, keys)) }
}

const numel = (t: SafetensorsTensor): number => t.shape.reduce((n, d) => n * d, 1)

export interface ExtractSize {
  layers: number
  /** Most bytes the file can have: every layer changed. */
  bytes: number
  /** Values in the largest layer. */
  largest: number
}

export function extractSize(a: SafetensorsHeader, b: SafetensorsHeader, rank: number): ExtractSize {
  const ka = comparableKeys(a)
  const kb = comparableKeys(b)
  const out: ExtractSize = { layers: 0, bytes: 0, largest: 0 }
  for (const [key, ta] of ka) {
    const tb = kb.get(key)
    if (!tb || QUANT_META_KEY.test(key) || PACKING_KEY.test(key)) continue
    const ma = matrixOf(key, ta, ka)
    const mb = matrixOf(key, tb, kb)
    if (ma && mb) {
      const rows = Math.max(ma.rows, mb.rows)
      const cols = Math.max(ma.cols, mb.cols)
      out.layers++
      out.bytes += 2 * Math.min(rank, rows, cols) * (rows + cols)
      out.largest = Math.max(out.largest, rows * cols)
    } else out.bytes += 4 * numel(ta)
    // Names, shapes and offsets in the header: at most three entries per layer.
    out.bytes += 3 * (key.length + 120)
  }
  return out
}

// Measured 2026-12-15, peak private memory against ramNeeded: int8 Klein pair (5.8 GB files) 3783 of 4687 MiB, bf16 Flux 2
// Klein 9B pair (18 GB files) 2428 of 4006 MiB, fp16 SDXL checkpoints (6.9 GB) 931 of 2087 MiB.
const RAM_BASE = 1.5 * GIB
/** float32 copies of the largest layer held at one time. */
const RAM_LAYER_COPIES = 4

/** Private memory of the run. The files themselves stay mapped, except the plain 16-bit layers inside a quantized file,
 *  which ComfyUI turns into float32 when it opens it. */
export function ramNeeded(files: Array<{ info: ModelFileInfo; header: SafetensorsHeader }>, size: ExtractSize): number {
  let widened = 0
  for (const f of files) {
    if (!f.info.quantized) continue
    for (const [key, t] of comparableKeys(f.header)) {
      if (key.endsWith('.weight') && t.shape.length >= 2 && (t.dtype === 'BF16' || t.dtype === 'F16')) widened += numel(t) * 4
    }
  }
  return Math.round(RAM_BASE + widened + RAM_LAYER_COPIES * 4 * size.largest + size.bytes)
}

export interface ExtractSource {
  info: ModelFileInfo
  header: SafetensorsHeader | null
}

export function checkExtract(input: {
  kind: MergeSourceKind
  rank: number
  a: ExtractSource | null
  b: ExtractSource | null
  diskFreeBytes: number | null
  ramFreeBytes: number | null
}): ExtractCheck {
  const { a, b, rank } = input
  const problems: string[] = []
  const warnings: string[] = []
  if (!a) problems.push('Choose model A.')
  if (!b) problems.push('Choose model B.')
  if (a && b && a.info.name === b.info.name) problems.push('A and B are the same file. Choose two different models.')
  if (!isExtractRank(rank)) problems.push(RANK_PROBLEM)
  for (const [label, s] of [
    ['A', a],
    ['B', b]
  ] as const) {
    if (s && !s.header) problems.push(`Model ${label} could not be read${s.info.error ? ` (${s.info.error})` : ''}.`)
  }

  let size: ExtractSize | null = null
  let ram: number | null = null
  if (a?.header && b?.header) {
    // true: two "mixed" files can pack the same layer in different formats. The script compares the unpacked shapes.
    comparePair('A', a.header, 'B', b.header, problems, true)
    if (isExtractRank(rank)) {
      size = extractSize(a.header, b.header, rank)
      ram = ramNeeded([a as { info: ModelFileInfo; header: SafetensorsHeader }, b as { info: ModelFileInfo; header: SafetensorsHeader }], size)
    }
    const packed = ([['A', a], ['B', b]] as const).filter(([, s]) => s.info.quantized || Object.keys(s.info.dtypes).some((d) => d.startsWith('F8')))
    if (packed.length > 0) {
      const name = (s: ExtractSource): string => (s.info.quantized ? (s.info.quantLabel ?? 'quantized') : 'fp8')
      const who =
        packed.length === 1
          ? `${packed[0][0]} is ${name(packed[0][1])}`
          : name(a) === name(b)
            ? `A and B are ${name(a)}`
            : `A is ${name(a)} and B is ${name(b)}`
      warnings.push(
        `${who}: the rounding of the stored weights counts as a change too, and a LoRA can keep only part of it. Use the bf16 originals if you have them.`
      )
    }
  }
  if (input.kind === 'checkpoint') {
    warnings.push('Only the diffusion model is compared. Changes to the text encoder and the VAE are left out of the LoRA.')
  }
  const free = input.diskFreeBytes
  if (size && free !== null && size.bytes > free) {
    problems.push(`The LoRA can be up to ${gib(size.bytes)} GiB and only ${gib(free)} GiB is free. Free some space or use a lower rank.`)
  }
  const mem = input.ramFreeBytes
  if (ram !== null && mem !== null) {
    if (ram > mem) {
      problems.push(memoryProblem(ram, mem))
    } else if (ram > mem * 0.8) {
      warnings.push(`This needs about ${gib(ram)} GiB of memory and only ${gib(mem)} GiB is free. It may fail if other programs take more.`)
    }
  }
  return {
    a: a?.info ?? null,
    b: b?.info ?? null,
    problems,
    warnings,
    layers: size?.layers ?? null,
    estimatedBytes: size?.bytes ?? null,
    diskFreeBytes: free,
    ramNeededBytes: ram,
    ramFreeBytes: mem
  }
}
