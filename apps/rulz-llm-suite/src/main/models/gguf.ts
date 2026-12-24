import { closeSync, fstatSync, openSync, promises as fs, readSync } from 'node:fs'
import { MAX_LAYERS } from '@shared/loopSplit'
import type { GgufInfo } from '@shared/types'

// GGUF value types (https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
const U8 = 0, I8 = 1, U16 = 2, I16 = 3, U32 = 4, I32 = 5, F32 = 6, BOOL = 7, STR = 8, ARR = 9, U64 = 10, I64 = 11, F64 = 12 // prettier-ignore
const SCALAR_SIZE: Record<number, number> = { [U8]: 1, [I8]: 1, [U16]: 2, [I16]: 2, [U32]: 4, [I32]: 4, [F32]: 4, [BOOL]: 1, [U64]: 8, [I64]: 8, [F64]: 8 } // prettier-ignore
const CHUNK = 1 << 20
/** Numeric arrays up to this length are kept (per-layer head counts and similar). */
const MAX_KEPT_ARRAY = 1024
/** First read size for the async parser; most headers (tokenizer included) fit in a few MiB. */
const ASYNC_FIRST_READ = 8 << 20

/** Returns at least `need` bytes of the file starting at `pos` (up to `want`). */
type Loader = (pos: number, want: number, need: number) => Buffer

/** Thrown by a prefetched loader when the header runs past the bytes read so far. */
export class NeedMoreBytes extends Error {}

/** No string in a real header is this long; a longer one means the file is damaged. */
const MAX_STRING = 64 * 1024 * 1024

/** Sequential reader with a sliding window over the file. */
class Reader {
  private buf: Buffer = Buffer.alloc(0)
  private start = 0
  pos = 0

  constructor(
    private readonly load: Loader,
    readonly size: number
  ) {}

  private view(n: number): number {
    if (this.pos < this.start || this.pos + n > this.start + this.buf.length) {
      if (this.pos + n > this.size) throw new Error('Unexpected end of GGUF header')
      this.buf = this.load(this.pos, Math.min(Math.max(n, CHUNK), this.size - this.pos), n)
      this.start = this.pos
    }
    const off = this.pos - this.start
    this.pos += n
    return off
  }

  // view() may swap this.buf, so the offset must be taken before touching the buffer.
  private at<T>(n: number, read: (buf: Buffer, off: number) => T): T {
    const off = this.view(n)
    return read(this.buf, off)
  }

  u8 = (): number => this.at(1, (b, o) => b.readUInt8(o))
  i8 = (): number => this.at(1, (b, o) => b.readInt8(o))
  u16 = (): number => this.at(2, (b, o) => b.readUInt16LE(o))
  i16 = (): number => this.at(2, (b, o) => b.readInt16LE(o))
  u32 = (): number => this.at(4, (b, o) => b.readUInt32LE(o))
  i32 = (): number => this.at(4, (b, o) => b.readInt32LE(o))
  f32 = (): number => this.at(4, (b, o) => b.readFloatLE(o))
  f64 = (): number => this.at(8, (b, o) => b.readDoubleLE(o))
  u64 = (): number => this.at(8, (b, o) => Number(b.readBigUInt64LE(o)))
  i64 = (): number => this.at(8, (b, o) => Number(b.readBigInt64LE(o)))

  str(): string {
    const len = this.u64()
    if (len > MAX_STRING) throw new Error('GGUF string too long')
    const off = this.view(len)
    return this.buf.toString('utf8', off, off + len)
  }

  /** Skips a string without decoding it (tokenizer vocabularies hold 100k+ of them). */
  skipStr(): void {
    const len = this.u64()
    if (len > MAX_STRING) throw new Error('GGUF string too long')
    this.skip(len)
  }

  /** skipStr `count` times (a tokenizer has hundreds of thousands), without a BigInt per string. */
  skipStrs(count: number): void {
    let left = count
    while (left > 0) {
      const { buf } = this
      const end = buf.length - 8
      let off = this.pos - this.start
      while (left > 0 && off >= 0 && off <= end) {
        // Negative with the top bit set, so any length skipStr would refuse is left to it, as is a string at the end.
        const len = buf[off] | (buf[off + 1] << 8) | (buf[off + 2] << 16) | (buf[off + 3] << 24)
        if (len < 0 || len > MAX_STRING || buf[off + 4] || buf[off + 5] || buf[off + 6] || buf[off + 7]) break
        if (this.start + off + 8 + len > this.size) break
        off += 8 + len
        left--
      }
      this.pos = this.start + off
      if (left > 0) {
        this.skipStr()
        left--
      }
    }
  }

  skip(n: number): void {
    if (this.pos + n > this.size) throw new Error('Unexpected end of GGUF header')
    this.pos += n
  }
}

function readScalar(r: Reader, type: number): number | boolean {
  switch (type) {
    case U8: return r.u8() // prettier-ignore
    case I8: return r.i8() // prettier-ignore
    case U16: return r.u16() // prettier-ignore
    case I16: return r.i16() // prettier-ignore
    case U32: return r.u32() // prettier-ignore
    case I32: return r.i32() // prettier-ignore
    case F32: return r.f32() // prettier-ignore
    case BOOL: return r.u8() !== 0 // prettier-ignore
    case U64: return r.u64() // prettier-ignore
    case I64: return r.i64() // prettier-ignore
    case F64: return r.f64() // prettier-ignore
    default: throw new Error(`Unknown GGUF value type ${type}`) // prettier-ignore
  }
}

/** Reads a value; large arrays and arrays of strings are skipped and returned as undefined. */
function readValue(r: Reader, type: number): unknown {
  if (type === STR) return r.str()
  if (type !== ARR) return readScalar(r, type)
  const elemType = r.u32()
  const count = r.u64()
  const size = SCALAR_SIZE[elemType]
  if (size !== undefined) {
    if (count > MAX_KEPT_ARRAY) {
      r.skip(count * size)
      return undefined
    }
    const out: (number | boolean)[] = []
    for (let i = 0; i < count; i++) out.push(readScalar(r, elemType))
    return out
  }
  if (elemType === STR) r.skipStrs(count)
  else for (let i = 0; i < count; i++) readValue(r, elemType)
  return undefined
}

export interface GgufHeader {
  version: number
  tensorCount: number
  kv: Record<string, unknown>
  /** Whether the file holds built-in multi-token-prediction (nextn) layers. */
  hasNextn: boolean
  /** Bytes of routed-expert weights in this file per layer index (0 where a layer has none);
   *  undefined when the file has no expert tensors or its tensor list could not be read. */
  expertBytes?: number[]
  /** Bytes of every tensor in this file (see TensorSizes); undefined when its tensor list could not be read. */
  tensorSizes?: TensorSizes
}

/**
 * Tensor sizes in a compact form: a layer's tensor is filed under its name with the layer number replaced by "#"
 * ("blk.#.attn_q.weight") and holds one size per layer; any other tensor holds its size under its own name.
 */
export type TensorSizes = Record<string, number | number[]>

/** Most per-layer sizes kept for one file; a real model needs a few ten thousand. */
const MAX_LAYER_SIZES = 1 << 18

/** The layer number in a tensor name. A damaged or hostile file must not make the lists grow until the app runs out of memory. */
function layerNumber(text: string): number {
  const layer = Number(text)
  if (layer >= MAX_LAYERS) throw new Error(`Layer number ${text} is out of range`)
  return layer
}

const BLOCK_TENSOR = /^blk\.(\d+)\.(.+)$/

/** Each tensor runs up to the next one's offset in the data section; the last one to the end of the file. */
function tensorSizes(tensors: { name: string; offset: number }[], dataBytes: number): TensorSizes {
  const sorted = [...tensors].sort((a, b) => a.offset - b.offset)
  const out: TensorSizes = {}
  let kept = 0
  sorted.forEach((t, i) => {
    const bytes = Math.max(0, (i + 1 < sorted.length ? sorted[i + 1].offset : dataBytes) - t.offset)
    const m = BLOCK_TENSOR.exec(t.name)
    if (!m) {
      out[t.name] = ((out[t.name] as number | undefined) ?? 0) + bytes
      return
    }
    const key = `blk.#.${m[2]}`
    const layers = Array.isArray(out[key]) ? (out[key] as number[]) : (out[key] = [])
    const layer = layerNumber(m[1])
    kept += Math.max(0, layer + 1 - layers.length)
    if (kept > MAX_LAYER_SIZES) throw new Error('Too many layer tensors')
    while (layers.length <= layer) layers.push(0)
    layers[layer] += bytes
  })
  return out
}

/** Adds the sizes of `more` (another shard of the same model) into `into`. */
export function mergeTensorSizes(into: TensorSizes, more: TensorSizes): TensorSizes {
  for (const [key, v] of Object.entries(more)) {
    const have = into[key]
    if (Array.isArray(v)) {
      const layers = Array.isArray(have) ? have : []
      v.forEach((b, i) => (layers[i] = (layers[i] ?? 0) + b))
      into[key] = Array.from(layers, (b) => b ?? 0)
    } else into[key] = (typeof have === 'number' ? have : 0) + v
  }
  return into
}

/** Calls `fn` with the name and size of every tensor in `sizes` (layer tensors one per layer, empty layers skipped). */
export function forEachTensor(sizes: TensorSizes, fn: (name: string, bytes: number, layer: number | null) => void): void {
  for (const [key, v] of Object.entries(sizes)) {
    if (!Array.isArray(v)) fn(key, v, null)
    else v.forEach((b, i) => b > 0 && fn(`blk.${i}.${key.slice('blk.#.'.length)}`, b, i))
  }
}

/** The tensors llama.cpp's --cpu-moe / --n-cpu-moe move to the CPU (LLM_FFN_EXPS_REGEX). */
export const EXPERT_TENSOR = /^blk\.(\d+)\.ffn_(?:up|down|gate|gate_up)_(?:ch)?exps\b/

/** Adds up expert tensor sizes per layer; each tensor runs up to the next one's offset in the data section. */
function expertBytesByLayer(tensors: { name: string; offset: number }[], dataBytes: number): number[] | undefined {
  const sorted = [...tensors].sort((a, b) => a.offset - b.offset)
  const out: number[] = []
  sorted.forEach((t, i) => {
    const m = EXPERT_TENSOR.exec(t.name)
    if (!m) return
    const end = i + 1 < sorted.length ? sorted[i + 1].offset : dataBytes
    const layer = layerNumber(m[1])
    while (out.length <= layer) out.push(0)
    out[layer] += Math.max(0, end - t.offset)
  })
  return out.length ? out : undefined
}

function parseHeader(r: Reader): GgufHeader {
  if (r.u32() !== 0x46554747) throw new Error('Not a GGUF file')
  const version = r.u32()
  if (version < 2 || version > 3) throw new Error(`Unsupported GGUF version ${version}`)
  const tensorCount = r.u64()
  const kvCount = r.u64()
  const kv: Record<string, unknown> = {}
  for (let i = 0; i < kvCount; i++) {
    const key = r.str()
    const type = r.u32()
    const value = readValue(r, type)
    kv[key] = value === undefined ? null : value
  }
  // Tensor infos follow the metadata: name, dims, type, offset (relative to the aligned data section).
  let hasNextn = false
  let expertBytes: number[] | undefined
  let sizes: TensorSizes | undefined
  try {
    const tensors: { name: string; offset: number }[] = []
    for (let i = 0; i < tensorCount; i++) {
      const name = r.str()
      if (name.includes('.nextn.')) hasNextn = true
      r.skip(r.u32() * 8 + 4)
      tensors.push({ name, offset: r.u64() })
    }
    const align = typeof kv['general.alignment'] === 'number' && kv['general.alignment'] > 0 ? (kv['general.alignment'] as number) : 32
    const dataStart = Math.ceil(r.pos / align) * align
    expertBytes = expertBytesByLayer(tensors, r.size - dataStart)
    sizes = tensorSizes(tensors, r.size - dataStart)
  } catch (err) {
    if (err instanceof NeedMoreBytes) throw err
    // A truncated tensor table or an impossible layer number only costs the MTP check and the expert sizes.
  }
  return { version, tensorCount, kv, hasNextn, expertBytes, tensorSizes: sizes }
}

/** Synchronous header read (tests and tools); the app uses readGgufHeaderAsync. */
export function readGgufHeader(path: string): GgufHeader {
  const fd = openSync(path, 'r')
  try {
    const load: Loader = (pos, want) => {
      const buf = Buffer.allocUnsafe(want)
      readSync(fd, buf, 0, want, pos)
      return buf
    }
    return parseHeader(new Reader(load, fstatSync(fd).size))
  } finally {
    closeSync(fd)
  }
}

/**
 * Reads the header without blocking the main process on disk I/O: the start of the file is read
 * asynchronously and parsed from memory, reading more only for unusually large headers.
 */
export async function readGgufHeaderAsync(path: string, firstRead = ASYNC_FIRST_READ): Promise<GgufHeader> {
  const fh = await fs.open(path, 'r')
  try {
    const size = (await fh.stat()).size
    let pre = Buffer.alloc(0)
    let bytesRead = 0
    for (let length = Math.min(size, firstRead); ; length = Math.min(size, length * 2)) {
      // What was read already is kept; only the rest is read.
      const grown = Buffer.allocUnsafe(length)
      pre.copy(grown, 0, 0, bytesRead)
      pre = grown
      const more = (await fh.read(pre, bytesRead, length - bytesRead, bytesRead)).bytesRead
      // Cut short since its size was asked for: reading on would never end.
      if (!more && bytesRead < length) throw new Error('Unexpected end of GGUF header')
      bytesRead += more
      const load: Loader = (pos, want, need) => {
        if (pos + need > bytesRead) throw new NeedMoreBytes()
        return pre.subarray(pos, Math.min(pos + want, bytesRead))
      }
      try {
        return parseHeader(new Reader(load, size))
      } catch (err) {
        if (!(err instanceof NeedMoreBytes) || bytesRead >= size) throw err
      }
    }
  } finally {
    await fh.close()
  }
}

/**
 * Parses the header of a GGUF from its first bytes in memory (a ranged download of the start of a remote file).
 * `fileSize` is the size of the whole file: the last tensor runs to its end. Throws NeedMoreBytes when the bytes end
 * inside the header (read more and call again), and another error when they are not a GGUF header.
 */
export function parseGgufBuffer(bytes: Buffer, fileSize: number): GgufHeader {
  const load: Loader = (pos, want, need) => {
    if (pos + need > bytes.length) throw new NeedMoreBytes()
    return bytes.subarray(pos, Math.min(pos + want, bytes.length))
  }
  return parseHeader(new Reader(load, fileSize))
}

/**
 * The GGUF info of a model from the headers of its files: `first` is the header of the first (or only) file, `others`
 * those of the other shards (null = a shard whose header could not be read). Used for the files on disk and for remote ones.
 * Split models keep their MTP (nextn) layers at the end, in the last shard, spread their experts over every shard, and can
 * hold a big table alone in a shard (Qwen4's per-layer token embeddings), so every tensor list counts: expert and tensor
 * sizes are only given when every shard was read.
 */
export function infoFromHeaders(first: GgufHeader, others: (GgufHeader | null)[], fileName: string): GgufInfo {
  if (!others.length) return toGgufInfo(first.kv, fileName, first.hasNextn, first.expertBytes, first.tensorSizes)
  let hasNextn = first.hasNextn
  const experts = [...(first.expertBytes ?? [])]
  let sizes: TensorSizes | undefined = first.tensorSizes ? mergeTensorSizes({}, first.tensorSizes) : undefined
  let complete = true
  for (const h of others) {
    if (!h) {
      complete = false
      continue
    }
    hasNextn ||= h.hasNextn
    h.expertBytes?.forEach((b, i) => (experts[i] = (experts[i] ?? 0) + b))
    if (sizes && h.tensorSizes) mergeTensorSizes(sizes, h.tensorSizes)
    else sizes = undefined
  }
  const expertBytes = complete && experts.length ? Array.from(experts, (b) => b ?? 0) : undefined
  return toGgufInfo(first.kv, fileName, hasNextn, expertBytes, complete ? sizes : undefined)
}

/**
 * Reads the leading keys of a GGUF from its first bytes only (a ranged download of the start of a file whose size is not
 * known here). Stops once `general.architecture` is found and `general.name` follows it or has been seen; when the
 * bytes end after the architecture is known, what was read is returned. Returns null when the bytes end before the
 * architecture (read more and call again). Throws when the bytes are not a GGUF.
 */
export function readGgufArchitecture(bytes: Buffer): { architecture: string; name?: string } | null {
  const load: Loader = (pos, want, need) => {
    if (pos + need > bytes.length) throw new NeedMoreBytes()
    return bytes.subarray(pos, Math.min(pos + want, bytes.length))
  }
  // The real size is unknown: any bound beyond the bytes read makes the loader ask for more instead of failing.
  const r = new Reader(load, Number.MAX_SAFE_INTEGER)
  const kv: Record<string, unknown> = {}
  const result = (): { architecture: string; name?: string } | null => {
    const arch = kv['general.architecture']
    if (typeof arch !== 'string' || !arch) return null
    const name = kv['general.name']
    return typeof name === 'string' && name ? { architecture: arch, name } : { architecture: arch }
  }
  try {
    if (r.u32() !== 0x46554747) throw new Error('Not a GGUF file')
    const version = r.u32()
    if (version < 2 || version > 3) throw new Error(`Unsupported GGUF version ${version}`)
    r.u64()
    const kvCount = r.u64()
    let after = 0
    for (let i = 0; i < kvCount; i++) {
      const key = r.str()
      const value = readValue(r, r.u32())
      kv[key] = value === undefined ? null : value
      if (typeof kv['general.architecture'] === 'string') {
        // The name sits right after the architecture in files made by llama.cpp; do not read on for it for long.
        if (typeof kv['general.name'] === 'string' || ++after > 6) break
      }
    }
  } catch (err) {
    if (err instanceof NeedMoreBytes) return result()
    throw err
  }
  return result()
}

// llama_ftype → quantization name
const FILE_TYPES: Record<number, string> = {
  0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 7: 'Q8_0', 8: 'Q5_0', 9: 'Q5_1', 10: 'Q2_K', 11: 'Q3_K_S',
  12: 'Q3_K_M', 13: 'Q3_K_L', 14: 'Q4_K_S', 15: 'Q4_K_M', 16: 'Q5_K_S', 17: 'Q5_K_M', 18: 'Q6_K',
  19: 'IQ2_XXS', 20: 'IQ2_XS', 21: 'Q2_K_S', 22: 'IQ3_XS', 23: 'IQ3_XXS', 24: 'IQ1_S', 25: 'IQ4_NL',
  26: 'IQ3_S', 27: 'IQ3_M', 28: 'IQ2_S', 29: 'IQ2_M', 30: 'IQ4_XS', 31: 'IQ1_M', 32: 'BF16',
  36: 'TQ1_0', 37: 'TQ2_0', 38: 'MXFP4_MOE'
} // prettier-ignore

const QUANT_IN_NAME = /(?:^|[-_.])((?:UD-)?(?:I?Q\d+(?:_[A-Z0-9]+)*|BF16|F16|F32|MXFP4(?:_MOE)?))(?=$|[-_.])/i
/** Every quantization tag in a name, with its leading separator, for stripping it. */
export const QUANT_TAGS = new RegExp(QUANT_IN_NAME.source, 'gi')

export function quantFromName(fileName: string): string | undefined {
  const base = fileName.replace(/\.gguf$/i, '').replace(/-\d{5}-of-\d{5}$/i, '')
  const parts = base.match(new RegExp(QUANT_IN_NAME.source, 'gi'))
  const last = parts?.at(-1)?.replace(/^[-_.]/, '')
  return last?.toUpperCase()
}

function num(v: unknown, mode: 'mean' | 'max' = 'max'): number | undefined {
  if (typeof v === 'number') return v
  if (Array.isArray(v)) {
    const nums = v.filter((x): x is number => typeof x === 'number')
    if (!nums.length) return undefined
    return mode === 'max' ? Math.max(...nums) : nums.reduce((a, b) => a + b, 0) / nums.length
  }
  return undefined
}

/**
 * Sliding-window layouts llama.cpp hard-codes per architecture (src/models/*.cpp, load_swa_pattern),
 * used when the GGUF has no attention.sliding_window_pattern key: every n-th layer is full attention.
 */
const SWA_PATTERNS: Record<string, number> = {
  gemma2: 2, 'gpt-oss': 2,
  cohere2: 4, cohere2moe: 4, llama4: 4, exaone4: 4, 'exaone-moe': 4, afmoe: 4, laguna: 4, limite: 4,
  mellum: 4, 'muse-glimmer': 4, olmo2: 4, smallthinker: 4,
  gemma3n: 5, ricursive: 5,
  gemma3: 6, 'gemma-embedding': 6, 'gemma-embedding2': 6,
  plamo3: 8
} // prettier-ignore

/** The window llama.cpp actually uses: some architectures default it or override the GGUF's value. */
function swaWindow(arch: string, window: number | undefined, blocks: number | undefined): number | undefined {
  switch (arch) {
    case 'gemma2':
      return window ?? 4096
    case 'exaone-moe':
      return window ?? 128
    case 'exaone4':
      return blocks === 64 ? (window ?? 4096) : undefined // only the 32B has sliding layers
    case 'llama4':
      return window === 0 ? 0 : 8192 // chunked attention; a 0 in the file turns it off
    case 'smallthinker':
      return window ? 4096 : window
    default:
      return window
  }
}

/** The number of layers; undefined when it cannot be right, because lists with one entry per layer are made from it. */
function layerCount(v: unknown): number | undefined {
  const n = num(v)
  return n !== undefined && Number.isInteger(n) && n >= 0 && n <= MAX_LAYERS ? n : undefined
}

/** The loop keys of an inkling2_loop file; undefined when any of them is missing. */
function loopInfo(a: (k: string) => unknown): GgufInfo['loop'] {
  const start = num(a('loop.start'))
  const end = num(a('loop.end'))
  const count = num(a('loop.count'))
  if (start === undefined || end === undefined || count === undefined) return undefined
  return { start, end, count, varying: a('loop.varying') === true }
}

/** Architectures whose linear-attention layers llama.cpp knows without metadata: every n-th layer has full attention (src/models/*.cpp). */
const FULL_ATTENTION_INTERVAL: Record<string, number> = { qwen3next: 4, qwen35: 4, qwen35moe: 4, qwen4exp: 4, 'minimax-01': 8 }
/** The other architectures that use these keys (clover_moe, zonos3) always have them. */
const HYBRID_KEYS = new Set([...Object.keys(FULL_ATTENTION_INTERVAL), 'clover_moe', 'zonos3'])

/** Which layers have linear attention and so no KV cache; undefined when none has. */
function recurrentLayers(arch: string, a: (k: string) => unknown, blockCount: number | undefined): boolean[] | undefined {
  if (!blockCount || !HYBRID_KEYS.has(arch)) return undefined
  const listed = a('attention.recurrent_layers')
  let flags: boolean[]
  if (Array.isArray(listed) && listed.length) flags = Array.from({ length: blockCount }, (_, l) => !!listed[l])
  else {
    const every = num(a('full_attention_interval')) ?? FULL_ATTENTION_INTERVAL[arch]
    if (!every) return undefined
    // The built-in MTP layers at the end have full attention.
    const own = blockCount - (num(a('nextn_predict_layers')) ?? 0)
    flags = Array.from({ length: blockCount }, (_, l) => l < own && (l + 1) % every !== 0)
  }
  return flags.some(Boolean) ? flags : undefined
}

export function toGgufInfo(kv: Record<string, unknown>, fileName: string, hasNextn = false, expertBytes?: number[], sizes?: TensorSizes): GgufInfo {
  const arch = typeof kv['general.architecture'] === 'string' ? (kv['general.architecture'] as string) : 'unknown'
  const a = (k: string): unknown => kv[`${arch}.${k}`]
  const fileType = num(kv['general.file_type'])
  const str = (k: string): string | undefined => (typeof kv[k] === 'string' ? (kv[k] as string) : undefined)
  const headCount = num(a('attention.head_count'))
  const embeddingLength = num(a('embedding_length'))
  const blockCount = layerCount(a('block_count'))
  const recurrent = recurrentLayers(arch, a, blockCount)
  // With the linear-attention layers known, the mean is taken over the others only.
  const kvHeads = a('attention.head_count_kv')
  const ownKvHeads = recurrent && Array.isArray(kvHeads) ? kvHeads.filter((_, l) => !recurrent[l]) : kvHeads
  const indexer = arch === 'qwen4exp' && [a('attention.compress_ratios')].flat().some((r) => typeof r === 'number' && r > 0) ? num(a('attention.indexer.key_length')) : undefined
  const pattern = a('attention.sliding_window_pattern') ?? SWA_PATTERNS[arch]
  let slidingWindowFraction: number | undefined
  if (Array.isArray(pattern) && pattern.length) slidingWindowFraction = pattern.filter(Boolean).length / pattern.length
  else if (typeof pattern === 'number' && pattern > 1) slidingWindowFraction = (pattern - 1) / pattern
  return {
    architecture: arch,
    type: str('general.type'),
    name: str('general.name'),
    sizeLabel: str('general.size_label'),
    fileType,
    quantization: quantFromName(fileName) ?? (fileType !== undefined ? FILE_TYPES[fileType] : undefined),
    contextLength: num(a('context_length')),
    blockCount,
    embeddingLength,
    headCount,
    // Per-layer arrays: hybrid models have 0 KV heads on recurrent layers, so the mean gives the right total.
    headCountKv: num(ownKvHeads, 'mean') ?? headCount,
    keyLength: num(a('attention.key_length')) ?? (headCount && embeddingLength ? embeddingLength / headCount : undefined),
    valueLength: num(a('attention.value_length')) ?? (headCount && embeddingLength ? embeddingLength / headCount : undefined),
    expertCount: num(a('expert_count')),
    expertUsedCount: num(a('expert_used_count')),
    expertBytesByLayer: expertBytes?.length ? expertBytes : undefined,
    tensorSizes: sizes && Object.keys(sizes).length ? sizes : undefined,
    slidingWindow: swaWindow(arch, num(a('attention.sliding_window')), blockCount),
    slidingWindowFraction,
    slidingWindowPattern: Array.isArray(pattern) && pattern.length ? pattern.map(Boolean) : undefined,
    recurrentLayers: recurrent,
    // The key of every token and the pooled key side by side (llama-memory-hybrid-idx.cpp).
    indexerCacheLength: recurrent && indexer ? indexer * 2 : undefined,
    vocabSize: num(a('vocab_size')),
    loop: loopInfo(a),
    hasChatTemplate: typeof kv['tokenizer.chat_template'] === 'string',
    mtpLayers: hasNextn ? num(a('nextn_predict_layers')) || undefined : undefined,
    adapterType: str('adapter.type'),
    loraAlpha: typeof kv['adapter.lora.alpha'] === 'number' ? (kv['adapter.lora.alpha'] as number) : undefined,
    baseModelName: str('general.base_model.0.name') ?? str('general.basename')
  }
}
