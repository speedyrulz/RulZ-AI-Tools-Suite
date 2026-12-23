// Quantize your own models (0.79.0): makes smaller GGUF files from a model in the library (F16, BF16, F32 or Q8_0) or
// from a Hugging Face model folder (safetensors, converted first with llama.cpp's convert_hf_to_gguf.py), with
// llama.cpp's llama-quantize, optionally guided by an importance matrix (a file, or one made with llama-imatrix from a
// calibration text). Shared by main (which runs the tools) and the renderer (the dialog).
// On request the new files are then measured against the source with llama-perplexity (see quality.ts).
import { checkMeasureChoice, type MeasureChoice, type QualityMeasurement } from './quality'

export interface QuantType {
  /** llama-quantize's name for it. */
  id: string
  /** Bits per weight, roughly (for the size estimate). */
  bpw: number
  /** One line for the picker. */
  note: string
  /** llama-quantize refuses it without an importance matrix. */
  needsImatrix?: boolean
  /** Much better with an importance matrix. */
  wantsImatrix?: boolean
}

export const QUANT_TYPES: QuantType[] = [
  { id: 'Q8_0', bpw: 8.5, note: 'Almost lossless, about half of F16' },
  { id: 'Q6_K', bpw: 6.56, note: 'Very close to the original' },
  { id: 'Q5_K_M', bpw: 5.69, note: 'High quality' },
  { id: 'Q5_K_S', bpw: 5.54, note: 'High quality, a little smaller' },
  { id: 'Q4_K_M', bpw: 4.89, note: 'The usual choice: good quality for its size' },
  { id: 'Q4_K_S', bpw: 4.58, note: 'A little smaller than Q4_K_M' },
  { id: 'IQ4_XS', bpw: 4.25, note: 'Close to Q4_K_S, smaller', wantsImatrix: true },
  { id: 'IQ4_NL', bpw: 4.5, note: 'Non-linear 4-bit', wantsImatrix: true },
  { id: 'Q3_K_L', bpw: 4.27, note: '3-bit, larger mix', wantsImatrix: true },
  { id: 'Q3_K_M', bpw: 3.91, note: '3-bit: noticeable loss', wantsImatrix: true },
  { id: 'IQ3_M', bpw: 3.66, note: '3-bit, better than Q3_K_M', wantsImatrix: true },
  { id: 'IQ3_XXS', bpw: 3.06, note: 'Small 3-bit', wantsImatrix: true },
  { id: 'Q2_K', bpw: 2.96, note: '2-bit: large loss', wantsImatrix: true },
  { id: 'IQ2_M', bpw: 2.7, note: '2-bit, for very large models', needsImatrix: true },
  { id: 'IQ2_XS', bpw: 2.31, note: '2-bit, smaller', needsImatrix: true },
  { id: 'IQ2_XXS', bpw: 2.06, note: '2-bit, smallest', needsImatrix: true },
  { id: 'IQ1_M', bpw: 1.75, note: '1-bit: only for huge models', needsImatrix: true }
]

export const QUANT_BY_ID: ReadonlyMap<string, QuantType> = new Map(QUANT_TYPES.map((t) => [t.id, t]))

/** Types a converted Hugging Face folder can be written as before quantizing. */
export type ConvertType = 'bf16' | 'f16' | 'f32'

/** Types llama-quantize may set for the output and token-embedding tensors ('' = its own choice). */
export const TENSOR_TYPES = ['', 'q8_0', 'q6_k', 'f16', 'bf16'] as const
export type TensorType = (typeof TENSOR_TYPES)[number]

export type QuantizeSource =
  /** A model of the library, by id. */
  | { kind: 'gguf'; modelId: string }
  /** A Hugging Face model folder (config.json and safetensors). */
  | { kind: 'hf'; folder: string; convertType: ConvertType; keepConverted: boolean }

export type ImatrixChoice =
  | { kind: 'none' }
  | { kind: 'file'; path: string }
  /** Made with llama-imatrix from a text file: runs the model, on the GPUs unless gpuLayers is 0. */
  | { kind: 'make'; calibration: string; gpuLayers: number | null; chunks: number | null }

export interface QuantizeJob {
  source: QuantizeSource
  /** Ids from QUANT_TYPES, one output each. */
  types: string[]
  imatrix: ImatrixChoice
  outputTensorType: TensorType
  embeddingType: TensorType
  /** Where the files go; '' = next to the source GGUF, or the models folder for a Hugging Face folder. */
  outFolder: string
  /** The file name before "-<TYPE>.gguf"; '' = from the source's name. */
  baseName: string
  /** CPU threads (null = llama-quantize's default). */
  threads: number | null
  /** Measure each new file against the source afterwards with llama-perplexity (runs the model); absent or null = no. */
  measure?: MeasureChoice | null
}

/** measureBase: the source is run over the text once; measure: one new file is compared with it. */
export type QuantizeStep = 'convert' | 'imatrix' | 'quantize' | 'measureBase' | 'measure'

/**
 * The quality measurement of a job that asked for one. It never changes the job's own state: the files are written
 * before it starts, so a job whose measurement failed or was stopped is still done.
 */
export interface QuantizeMeasureReport {
  state: 'pending' | 'running' | 'done' | 'failed' | 'cancelled'
  /** The numbers of each file measured so far. */
  results: QualityMeasurement[]
  /** Why nothing, or not every file, was measured. */
  error?: string
}

export interface QuantizeProgress {
  jobId: string
  state: 'running' | 'done' | 'failed' | 'cancelled'
  step: QuantizeStep
  /** The type being written (quantize step) or measured (measure step). */
  type?: string
  /** Steps done and planned. */
  index: number
  total: number
  /** Share of the current step done, when the tool says (0..1). */
  fraction: number | null
  /** Files written so far (full paths). */
  outputs: string[]
  error?: string
  /** Only when the job asked for a quality measurement. */
  measure?: QuantizeMeasureReport
}

export interface QuantizeToolsStatus {
  /** llama-quantize next to the engine's llama-server, if there. */
  quantize: string | null
  imatrix: string | null
  /** llama-perplexity, for the optional quality measurement; Quantize itself works without it. */
  perplexity: string | null
  /** convert_hf_to_gguf.py in the llama.cpp folder the engine was built from. */
  converter: string | null
  python: string | null
  /** Why something is missing, in one or two sentences. */
  error?: string
}

export interface QuantizeIpcInvoke {
  'quantize:status': () => QuantizeToolsStatus
  'quantize:start': (job: QuantizeJob) => { ok: true; jobId: string } | { ok: false; error: string }
  'quantize:stop': () => void
  'quantize:active': () => QuantizeProgress | null
  /** The last job of this app session, running or ended, so the dialog shows its result when it is opened again. */
  'quantize:last': () => QuantizeProgress | null
  /** The saved quality numbers of a model file, when the file is still the one that was measured. */
  'quantize:quality': (path: string) => QualityMeasurement | null
}

export interface QuantizeIpcEvents {
  'quantize:progress': QuantizeProgress
  'quantize:log': string
}

/** Bits per weight of a source, from its quantization label (null = unknown). */
export function sourceBpw(quantization: string | undefined): number | null {
  const q = (quantization ?? '').toUpperCase()
  if (/\bF32\b|ALL_F32/.test(q)) return 32
  if (/\bBF16\b|\bF16\b|MOSTLY_F16|MOSTLY_BF16/.test(q)) return 16
  if (/Q8_0/.test(q)) return 8.5
  const t = QUANT_TYPES.find((x) => q.includes(x.id))
  if (t) return t.bpw
  // Types the picker does not offer (Q4_0, IQ3_S, TQ1_0, MXFP4): about half a bit above their number.
  const other = /Q(\d)|MXFP(\d)/.exec(q)
  return other ? Number(other[1] ?? other[2]) + 0.5 : null
}

/** Whether the source is already quantized below 8 bits (quantizing it again loses more). */
export function isLowBitSource(quantization: string | undefined): boolean {
  const b = sourceBpw(quantization)
  return b !== null && b < 8
}

/** Rough size of the output, in bytes (null when the source's own bits per weight are unknown). */
export function estimateQuantBytes(sourceBytes: number, sourceBits: number | null, type: string): number | null {
  const t = QUANT_BY_ID.get(type)
  if (!t || !sourceBits) return null
  return Math.round((sourceBytes * t.bpw) / sourceBits)
}

const SPLIT = /-\d{5}-of-\d{5}$/i
/** A quantization or precision tag at the end of a model name, e.g. "-F16", ".Q8_0", "_bf16". */
const QUANT_TAG = /[-_.](f32|f16|bf16|fp16|fp32|q\d(_[a-z0-9]+)*|iq\d(_[a-z0-9]+)*|mxfp4(_moe)?)$/i

/** The name the outputs start with: the source's file name without folder, shard number, ".gguf" or quant tag. */
export function quantBaseName(source: string): string {
  let stem = source.split(/[\\/]/).pop() ?? ''
  stem = stem.replace(/\.gguf$/i, '').replace(SPLIT, '')
  for (let i = 0; i < 2 && QUANT_TAG.test(stem); i++) stem = stem.replace(QUANT_TAG, '')
  return cleanBaseName(stem)
}

/** A safe file name part: no folders, no characters Windows forbids, no trailing dots or spaces. */
export function cleanBaseName(name: string): string {
  const s = name
    .split(/[\\/]/)
    .pop()!
    // eslint-disable-next-line no-control-regex
    .replace(/[<>:"|?*\u0000-\u001f]/g, '')
    .replace(/\.{2,}/g, '.')
    .replace(/^[. ]+|[. ]+$/g, '')
    .trim()
  if (/^(con|prn|aux|nul|com\d|lpt\d)$/i.test(s)) return ''
  return s.slice(0, 150)
}

export function quantFileName(base: string, type: string): string {
  return `${base}-${type}.gguf`
}

/** Whether a source path is the first shard of a split GGUF. */
export function isSplitGguf(path: string): boolean {
  return SPLIT.test(path.replace(/\.gguf$/i, ''))
}

/** What is wrong with a job before it starts, or null. `hasModel` = the library has the source model. */
export function checkQuantizeJob(job: QuantizeJob): string | null {
  if (!job.types.length) return 'Choose at least one type.'
  if (new Set(job.types).size !== job.types.length) return 'A type is chosen twice.'
  const unknown = job.types.find((t) => !QUANT_BY_ID.has(t))
  if (unknown) return `Unknown type ${unknown}.`
  if (job.imatrix.kind === 'none') {
    const needs = job.types.filter((t) => QUANT_BY_ID.get(t)?.needsImatrix)
    if (needs.length) return `${needs.join(', ')} need${needs.length === 1 ? 's' : ''} an importance matrix: choose a file or make one.`
  }
  if (job.imatrix.kind === 'file' && !job.imatrix.path.trim()) return 'Choose the importance matrix file.'
  if (job.imatrix.kind === 'make' && !job.imatrix.calibration.trim()) return 'Choose a calibration text file for the importance matrix.'
  if (job.source.kind === 'hf' && !job.source.folder.trim()) return 'Choose the Hugging Face model folder.'
  if (job.source.kind === 'gguf' && !job.source.modelId) return 'Choose a model.'
  if (job.baseName && !cleanBaseName(job.baseName)) return 'The file name is not usable.'
  if (job.threads !== null && (!Number.isInteger(job.threads) || job.threads < 1 || job.threads > 512)) return 'Threads must be a whole number from 1 to 512.'
  if (job.measure) return checkMeasureChoice(job.measure)
  return null
}

/** llama-quantize's progress lines: "[  12/ 291]  blk.0.attn_k.weight ...". */
export function quantizeLineProgress(line: string): number | null {
  const m = line.match(/^\s*\[\s*(\d+)\s*\/\s*(\d+)\s*\]/)
  if (!m) return null
  const total = Number(m[2])
  return total > 0 ? Math.min(1, Number(m[1]) / total) : null
}

/** convert_hf_to_gguf.py's progress bar: "Writing:  45%|████". */
export function convertLineProgress(line: string): number | null {
  const m = line.match(/Writing:\s*(\d{1,3})%\|/)
  return m ? Math.min(1, Number(m[1]) / 100) : null
}

/** llama-imatrix: "computing over 120 chunks" sets the total, then "[12]5.1234," marks chunk 12 done. */
export function imatrixLineProgress(line: string, total: number | null): { total: number | null; fraction: number | null } {
  const t = line.match(/computing over (\d+) chunks/i)
  if (t) return { total: Number(t[1]), fraction: 0 }
  if (!total) return { total, fraction: null }
  const all = [...line.matchAll(/\[(\d+)\]\s*[\d.]+/g)]
  if (!all.length) return { total, fraction: null }
  return { total, fraction: Math.min(1, Number(all[all.length - 1][1]) / total) }
}
