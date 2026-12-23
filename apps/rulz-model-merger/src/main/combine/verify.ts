// The app's own check of a file combine_models.py saved, before it is moved into the models folder: its header against the
// base model's, and some layers computed again from the sources and compared bit for bit with the layers read back from the
// saved file (through the system's file cache, by plain Windows paths). Written from the contract in src/shared/combine.ts,
// not from the script, so a mistake in one of the two shows. Math.fround after every operation makes each one the float32
// operation the contract asks for.
import { createHash } from 'node:crypto'
import { read } from 'node:fs'
import { open, type FileHandle } from 'node:fs/promises'
import { availableParallelism } from 'node:os'
import { promisify } from 'node:util'
import { Worker } from 'node:worker_threads'
import type { CombineRecipe } from '@shared/combine'
import { readSafetensorsHeader, type SafetensorsHeader } from '../models/safetensors'
import { COMBINE_WIDTH, dataOrder, numel, type PlanTensor } from './plan'
import type { ScriptNonFinite } from './scripts'

export type CombineNumbers = Pick<CombineRecipe, 'method' | 'keep' | 'drop' | 'seed'>

/** What happened to a tensor, as the script reports it: combined, single, unchanged or copied. */
export type CombineKind = 'c' | 's' | 'u' | '-'

// ---- The header

/** What is wrong with the saved file, or null. `metadata` is exactly what it must hold. */
export function combineFileProblem(saved: SafetensorsHeader, a: SafetensorsHeader, want: { bytes: number; metadata: Record<string, string> }): string | null {
  if (saved.fileBytes !== want.bytes) return 'its size is not what was written'
  const keys = Object.keys(want.metadata)
  if (Object.keys(saved.metadata).length !== keys.length || keys.some((k) => saved.metadata[k] !== want.metadata[k])) return 'its record is missing'
  const theirs = dataOrder(a)
  const ours = dataOrder(saved)
  if (ours.length !== theirs.length) return 'it does not have the same number of layers as the base model'
  let at = 0
  for (let i = 0; i < ours.length; i++) {
    const [key, t] = ours[i]
    const [keyA, ta] = theirs[i]
    if (key !== keyA) return `the layer ${keyA} is not where it belongs`
    if (t.dtype !== ta.dtype || t.shape.join() !== ta.shape.join()) return `the layer ${key} has another type or shape than in the base model`
    if (t.offsets[0] !== at || t.offsets[1] - at !== ta.offsets[1] - ta.offsets[0]) return `the layer ${key} has a wrong size`
    at = t.offsets[1]
  }
  if (8 + saved.headerBytes + at !== saved.fileBytes) return 'it is cut short'
  return null
}

// ---- The maths of the contract

/** Values worked on at a time. */
const BLOCK = 1 << 16
const f32 = Math.fround

const tables = new Map<string, Float32Array>()
/** The float32 value of each of the 65536 BF16 or F16 codes. */
function tableOf(dtype: 'BF16' | 'F16'): Float32Array {
  let t = tables.get(dtype)
  if (!t) {
    t = new Float32Array(65536)
    const bits = new Uint32Array(t.buffer)
    for (let c = 0; c < 65536; c++) {
      if (dtype === 'BF16') bits[c] = c << 16
      else {
        const e = (c >> 10) & 31
        const m = c & 1023
        const size = e === 31 ? (m ? NaN : Infinity) : e === 0 ? m * 2 ** -24 : (1024 + m) * 2 ** (e - 25)
        t[c] = c & 0x8000 ? -size : size
      }
    }
    tables.set(dtype, t)
  }
  return t
}

/** The stored bytes of one layer in one file. */
export interface Stored {
  dtype: string
  bytes: Uint8Array
}

/** A reader of float32 values: fill(first, n, out). */
function reader(s: Stored): (first: number, n: number, out: Float32Array) => void {
  if (s.dtype === 'F32') {
    const v = new Float32Array(s.bytes.buffer, s.bytes.byteOffset, s.bytes.byteLength / 4)
    return (first, n, out) => out.set(v.subarray(first, first + n))
  }
  const table = tableOf(s.dtype as 'BF16' | 'F16')
  const v = new Uint16Array(s.bytes.buffer, s.bytes.byteOffset, s.bytes.byteLength / 2)
  return (first, n, out) => {
    for (let j = 0; j < n; j++) out[j] = table[v[first + j]]
  }
}

/** float32 bits -> F16 code, to nearest, ties to even. */
export function f16Code(bits: number): number {
  const sign = (bits >>> 16) & 0x8000
  const size = bits & 0x7fffffff
  if (size >= 0x7f800000) return sign | (size > 0x7f800000 ? 0x7e00 : 0x7c00)
  const e = size >>> 23
  if (e >= 113) {
    const x = size - (112 << 23)
    const rest = x & 0x1fff
    let code = x >>> 13
    if (rest > 0x1000 || (rest === 0x1000 && code & 1)) code++
    return sign | Math.min(code, 0x7c00)
  }
  // Below 2^-14: a multiple of 2^-24. shift: how many bits of the 24-bit mantissa are cut off.
  const shift = 126 - e
  if (shift > 25) return sign
  const m = (size & 0x7fffff) | 0x800000
  const half = 2 ** (shift - 1)
  const rest = m % (2 * half)
  let code = Math.floor(m / (2 * half))
  if (rest > half || (rest === half && code & 1)) code++
  return sign | code
}

/** float32 bits -> BF16 code, to nearest, ties to even. */
export function bf16Code(bits: number): number {
  const code = bits >>> 16
  const rest = bits & 0xffff
  return rest > 0x8000 || (rest === 0x8000 && code & 1) ? (code + 1) & 0xffff : code
}

/** The k-th largest value of x, which is reordered on the way. */
export function kthLargest(x: Float32Array, k: number): number {
  const target = x.length - k
  let lo = 0
  let hi = x.length - 1
  while (lo < hi) {
    const p = x[lo]
    const q = x[(lo + hi) >>> 1]
    const r = x[hi]
    const pivot = Math.max(Math.min(p, q), Math.min(Math.max(p, q), r))
    let i = lo
    let j = hi
    while (i <= j) {
      while (x[i] < pivot) i++
      while (x[j] > pivot) j--
      if (i <= j) {
        const t = x[i]
        x[i++] = x[j]
        x[j--] = t
      }
    }
    if (target <= j) hi = j
    else if (target >= i) lo = i
    else break
  }
  return x[target]
}

function fmix32(h: number): number {
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b)
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35)
  return (h ^ (h >>> 16)) >>> 0
}

/** hash_i of the contract: DARE keeps entry j of a layer in fine-tune i (from 1) when this is at least floor(drop * 2^32). */
export function dareHash(seed: number, layer: string, i: number): (j: number) => number {
  const d = createHash('sha256').update(`${seed}|${layer}|${i}`, 'utf8').digest()
  const k0 = d.readUInt32LE(0)
  const k1 = d.readUInt32LE(4)
  return (j) => fmix32(fmix32(j ^ k0) + k1)
}

export interface LayerResult {
  kind: Exclude<CombineKind, '-'>
  /** The first entry where the saved file holds something else, or null. Also set (to the first value that is not a
   *  number) for a layer the script stops on, whatever the file holds: such a file is never accepted. */
  differsAt: number | null
  /** Fine-tunes (by position, from 0) whose layer holds no numbers at all and were taken as no change; only when any. */
  empty?: number[]
}

/** NaN or +-infinity. */
const notNumber = (v: number): boolean => v !== v || v === Infinity || v === -Infinity

/** Computes one layer from its stored values and compares it with what the file holds. */
export function checkLayer(name: string, r: CombineNumbers, a: Stored, tunes: Array<Stored & { weight: number }>, saved: Stored): LayerResult {
  const n = a.bytes.byteLength / COMBINE_WIDTH[a.dtype]
  const readA = reader(a)
  const read = tunes.map(reader)
  const av = new Float32Array(BLOCK)
  const mv = tunes.map(() => new Float32Array(BLOCK))

  // Values that are not numbers, decided over the whole layer (the contract in src/shared/combine.ts): a base model with
  // any, or a fine-tune with some but not all, stops the run; a fine-tune with none at all is no change.
  let baseBad = -1
  for (let first = 0; first < n && baseBad < 0; first += BLOCK) {
    const c = Math.min(BLOCK, n - first)
    readA(first, c, av)
    for (let j = 0; j < c; j++) {
      if (notNumber(av[j])) {
        baseBad = first + j
        break
      }
    }
  }
  /** Per fine-tune: 'empty' (no numbers at all), 'changed', 'same', or the first entry that is not a number. */
  const states = tunes.map((_, i): 'empty' | 'changed' | 'same' | number => {
    let numbers = false
    let bad = -1
    let changed = false
    for (let first = 0; first < n; first += BLOCK) {
      const c = Math.min(BLOCK, n - first)
      readA(first, c, av)
      read[i](first, c, mv[i])
      for (let j = 0; j < c; j++) {
        const m = mv[i][j]
        if (notNumber(m)) {
          if (bad < 0) bad = first + j
        } else {
          numbers = true
          // Two float32 values differ exactly when their difference is not 0. A difference too large for float32 is refused,
          // as the script refuses it ("too far from the base model").
          const diff = f32(m - av[j])
          if (!Number.isFinite(diff)) {
            if (bad < 0) bad = first + j
          } else if (diff !== 0) changed = true
        }
      }
      if (numbers && bad >= 0) return bad
    }
    return !numbers ? 'empty' : changed ? 'changed' : 'same'
  })
  const empty = states.flatMap((s, i) => (s === 'empty' ? [i] : []))
  const withEmpty = <T extends LayerResult>(x: T): T => (empty.length ? { ...x, empty } : x)
  const who = states.flatMap((s, i) => (s === 'changed' ? [i] : []))
  const kindNow: LayerResult['kind'] = who.length === 0 ? 'u' : who.length === 1 ? 's' : 'c'
  if (baseBad >= 0) return withEmpty({ kind: kindNow, differsAt: baseBad })
  const partly = states.find((s): s is number => typeof s === 'number')
  if (partly !== undefined) return withEmpty({ kind: kindNow, differsAt: partly })
  if (who.length === 0) {
    // The base model's bytes, compared as bytes (a NaN is never equal to itself as a number).
    if (Buffer.compare(a.bytes, saved.bytes) === 0) return withEmpty({ kind: 'u', differsAt: null })
    // Slow, so only to find where they differ.
    const at = a.bytes.findIndex((b, i) => b !== saved.bytes[i])
    return withEmpty({ kind: 'u', differsAt: at < 0 ? null : Math.floor(at / COMBINE_WIDTH[a.dtype]) })
  }

  const w = tunes.map((t) => f32(t.weight))
  const out = new Float32Array(BLOCK)
  let entries: (first: number, c: number) => void
  if (who.length === 1) {
    const m = mv[who[0]]
    const wi = w[who[0]]
    entries = (_, c) => {
      for (let j = 0; j < c; j++) out[j] = wi === 1 ? m[j] : f32(av[j] + f32(wi * f32(m[j] - av[j])))
    }
  } else if (r.method === 'ties') {
    const k = Math.max(1, Math.floor(r.keep * n + 0.5))
    const size = new Float32Array(n)
    const threshold = who.map((i) => {
      for (let first = 0; first < n; first += BLOCK) {
        const c = Math.min(BLOCK, n - first)
        readA(first, c, av)
        read[i](first, c, mv[i])
        for (let j = 0; j < c; j++) size[first + j] = Math.abs(f32(mv[i][j] - av[j]))
      }
      return kthLargest(size, k)
    })
    const d = new Float32Array(who.length)
    entries = (_, c) => {
      for (let j = 0; j < c; j++) {
        const base = av[j]
        let sum = 0
        for (let s = 0; s < who.length; s++) {
          const diff = f32(mv[who[s]][j] - base)
          d[s] = diff !== 0 && Math.abs(diff) >= threshold[s] ? f32(w[who[s]] * diff) : 0
          sum = f32(sum + d[s])
        }
        if (sum === 0) {
          out[j] = base
          continue
        }
        let part = 0
        let count = 0
        for (let s = 0; s < who.length; s++) {
          if (sum > 0 ? d[s] > 0 : d[s] < 0) {
            part = f32(part + d[s])
            count++
          }
        }
        out[j] = f32(base + f32(part / count))
      }
    }
  } else {
    const scale = f32(1 / (1 - r.drop))
    const limit = Math.floor(r.drop * 2 ** 32)
    const hash = who.map((i) => dareHash(r.seed, name, i + 1))
    entries = (first, c) => {
      for (let j = 0; j < c; j++) {
        let sum = 0
        for (let s = 0; s < who.length; s++) {
          if (hash[s](first + j) >= limit) sum = f32(sum + f32(f32(w[who[s]] * f32(mv[who[s]][j] - av[j])) * scale))
        }
        out[j] = f32(av[j] + sum)
      }
    }
  }

  const bits = new Uint32Array(out.buffer)
  const wide = a.dtype === 'F32'
  const held = wide
    ? new Uint32Array(saved.bytes.buffer, saved.bytes.byteOffset, n)
    : new Uint16Array(saved.bytes.buffer, saved.bytes.byteOffset, n)
  const code = a.dtype === 'BF16' ? bf16Code : f16Code
  // All exponent bits set: infinity or NaN, which the contract never saves.
  const notFinite = wide ? 0x7f800000 : a.dtype === 'BF16' ? 0x7f80 : 0x7c00
  const kind = who.length === 1 ? 's' : 'c'
  for (let first = 0; first < n; first += BLOCK) {
    const c = Math.min(BLOCK, n - first)
    readA(first, c, av)
    for (const i of who) read[i](first, c, mv[i])
    entries(first, c)
    for (let j = 0; j < c; j++) {
      const want = wide ? bits[j] : code(bits[j])
      if (want !== held[first + j] || (want & notFinite) === notFinite) return withEmpty({ kind, differsAt: first + j })
    }
  }
  return withEmpty({ kind, differsAt: null })
}

// ---- Which layers

export interface PickLimits {
  layers: number
  /** Most values in one picked layer, and in all of them together. */
  layerValues: number
  totalValues: number
  copies: number
  copyBytes: number
}

/** Measured 2026-12-16 on FLUX.2 Klein 9B (bf16, two fine-tunes, with the version before Windows, which read the files over a
 *  network path), on one thread: about 5.5 s for a layer of 67 M values, 29 to 32 s and 0.9 GiB of memory for all 16 picked
 *  layers. */
export const PICK_LIMITS: PickLimits = { layers: 16, layerValues: 110e6, totalValues: 500e6, copies: 4, copyBytes: 16 * 1024 ** 2 }

/** Memory the check may use for the layers it works on at one time: it holds the layer of every file and, for TIES, one
 *  float32 per value. */
const LAYER_BYTES = 1.5 * 1024 ** 3

/** PICK_LIMITS with smaller layers when the files are many or wide (five fp32 fine-tunes: 50 M values instead of 110 M). */
export function limitsFor(dtypes: string[]): PickLimits {
  const perValue = dtypes.reduce((n, d) => n + (COMBINE_WIDTH[d] ?? 4), 4)
  return { ...PICK_LIMITS, layerValues: Math.min(PICK_LIMITS.layerValues, Math.floor(LAYER_BYTES / perValue)) }
}

/** Positions in `tensors` of the layers to compute again: spread over the file, in each stretch the largest within its share
 *  of the values, else the smallest if that leaves half of the values for the rest. Most are layers that were really
 *  combined; a few places are kept for the other two kinds. Then some copied tensors. */
export function pickLayers(tensors: PlanTensor[], kinds: string, limits: PickLimits = PICK_LIMITS): { layers: number[]; copies: number[] } {
  const size = tensors.map(numel)
  const largest = (of: number[]): number => of.reduce((x, i) => (size[i] > size[x] ? i : x))
  const smallest = (of: number[]): number => of.reduce((x, i) => (size[i] < size[x] ? i : x))
  const ofKind = (kind: string): number[] => size.map((_, i) => i).filter((i) => kinds[i] === kind)
  let values = limits.totalValues
  const layers: number[] = []
  for (const kind of ['c', 's', 'u']) {
    const of = ofKind(kind).filter((i) => size[i] <= limits.layerValues)
    const later = (kind === 'c' && kinds.includes('s') ? 2 : 0) + (kind !== 'u' && kinds.includes('u') ? 1 : 0)
    const want = Math.min(Math.max(1, limits.layers - layers.length - later), of.length)
    for (let p = 0; p < want; p++) {
      const stretch = of.slice(Math.floor((p * of.length) / want), Math.floor(((p + 1) * of.length) / want))
      const fits = stretch.filter((i) => size[i] <= values / (want - p + later))
      const best = fits.length ? largest(fits) : smallest(stretch)
      if (!fits.length && size[best] > values / 2) continue
      layers.push(best)
      values -= size[best]
    }
  }
  // Every combined layer is over the limits: the smallest one is checked all the same.
  const main = ['c', 's'].find((k) => kinds.includes(k))
  if (main && !layers.some((i) => kinds[i] === main)) layers.push(smallest(ofKind(main)))
  const copied = ofKind('-').filter((i) => size[i] > 0 && size[i] * 8 <= limits.copyBytes)
  const count = Math.min(limits.copies, copied.length)
  const copies = Array.from({ length: count }, (_, p) => copied[Math.floor(((p + 0.5) * copied.length) / count)])
  return { layers: layers.sort((x, y) => x - y), copies }
}

// ---- The whole check

/** Layers of fine-tunes that held no numbers at all that are computed again besides those pickLayers chose, at most. */
export const NON_FINITE_PICKS = 4

export interface CombineVerifyRequest extends CombineNumbers {
  /** Windows paths of the base model, the fine-tunes and the saved file. */
  a: string
  tunes: Array<{ path: string; weight: number }>
  saved: string
  /** Header hashes the sources must still have, in the order base model, fine-tunes. */
  headerSha256: string[]
  tensors: PlanTensor[]
  /** One letter per tensor (CombineKind), as the script reported it. */
  kinds: string
  bytes: number
  metadata: Record<string, string>
  /** What the script reported: per fine-tune (from 1) its layers that hold no numbers at all, by their names in its file. */
  nonFinite?: ScriptNonFinite[]
  limits?: PickLimits
  /** The bundled worker file (worker.ts), for helper threads; without it everything runs on the calling thread. */
  workerPath?: string
}

/** Fine-tunes (by position, from 0) the script took as no change for the tensor at `i`, by its report. */
function reportedEmpty(req: CombineVerifyRequest, i: number): number[] {
  const from = req.tensors[i].from ?? []
  return (req.nonFinite ?? []).flatMap((n) => (from[n.tune - 1] !== undefined && n.layers.includes(from[n.tune - 1]) ? [n.tune - 1] : []))
}

const readFd = promisify(read)

class File {
  /** `fd` is good in every thread of the process. `fh`: only in the thread that opened the file, which closes it. */
  constructor(
    readonly fd: number,
    readonly header: SafetensorsHeader,
    private readonly fh: FileHandle | null = null
  ) {}

  static async open(path: string): Promise<File> {
    const header = await readSafetensorsHeader(path)
    const fh = await open(path, 'r')
    return new File(fh.fd, header, fh)
  }

  async read(key: string): Promise<Stored> {
    const t = this.header.tensors[key]
    const size = t.offsets[1] - t.offsets[0]
    // Its own memory, so the 16- and 32-bit views are aligned.
    const bytes = new Uint8Array(new ArrayBuffer(size))
    const start = 8 + this.header.headerBytes + t.offsets[0]
    for (let got = 0; got < size; ) {
      const r = await readFd(this.fd, bytes, got, Math.min(size - got, 16 * 1024 ** 2), start + got)
      if (r.bytesRead === 0) throw new Error('A model file ended while it was read for the check.')
      got += r.bytesRead
    }
    return { dtype: t.dtype, bytes }
  }

  async close(): Promise<void> {
    await this.fh?.close()
  }
}

/** How often a layer had to be read to match: 1 or 2, or 0 when it did not match the second time either. */
type Reads = 0 | 1 | 2

/** Checks; on a difference once more, as a read can go wrong too. */
async function readsToMatch(once: () => Promise<boolean>): Promise<Reads> {
  return (await once()) ? 1 : (await once()) ? 2 : 0
}

/** Computes the layer at `i` and compares it. `files`: the base model, the fine-tunes, the saved file. */
function checkPicked(req: CombineVerifyRequest, i: number, files: File[]): Promise<Reads> {
  const a = files[0]
  const saved = files[files.length - 1]
  const tunes = files.slice(1, -1)
  const t = req.tensors[i]
  const from = t.from ?? []
  return readsToMatch(async () => {
    const [base, held, ...theirs] = await Promise.all([a.read(t.key), saved.read(t.key), ...tunes.map((f, x) => f.read(from[x]))])
    const r = checkLayer(t.name, req, base, theirs.map((s, x) => ({ ...s, weight: req.tunes[x].weight })), held)
    // The fine-tunes taken as no change must be exactly those the script named for this layer.
    return r.kind === req.kinds[i] && r.differsAt === null && (r.empty ?? []).join() === reportedEmpty(req, i).join()
  })
}

// ---- Helper threads

export interface CombineHelperRequest extends CombineVerifyRequest {
  helper: true
  /** The files the check worker has open. A helper opens none itself: a thread that is stopped while it opens a file leaves
   *  the handle open until the app ends, and the saved file could then not be moved. */
  files: Array<{ fd: number; header: SafetensorsHeader }>
}

/** A helper's answer about layer `i`; null when it could not tell (a failed read, no memory). */
type HelperAnswer = { i: number; reads: Reads | null }

/** The body of a helper thread: checks the layers it is sent, one at a time. */
export function serveLayers(req: CombineHelperRequest, port: { on(e: 'message', f: (i: number) => void): unknown; postMessage(m: HelperAnswer): void }): void {
  const files = req.files.map((f) => new File(f.fd, f.header))
  port.on('message', (i) => {
    checkPicked(req, i, files).then(
      (reads) => port.postMessage({ i, reads }),
      () => port.postMessage({ i, reads: null })
    )
  })
}

/** Helper threads worth starting for layers that need this much memory: one per core (half of the logical processors), at
 *  most 3 as more gave nothing, and no more than there are layers that fit into memory together. 0 when only one would run. */
export function helperCount(needs: number[], cores = availableParallelism()): number {
  let used = 0
  const together = [...needs].sort((x, y) => x - y).filter((n) => (used += n) <= LAYER_BYTES).length
  const n = Math.min(3, Math.floor(cores / 2), together)
  return n > 1 ? n : 0
}

/** Checks layers on `count` helper threads, as many at a time as fit into LAYER_BYTES. Never rejects: a layer the helpers
 *  could not settle is missing from the result. After a wrong layer only those before it in the file are still checked, as
 *  the first wrong one is reported. The threads have ended when this resolves, so the files can be closed. */
async function checkOnHelpers(req: CombineHelperRequest, count: number, layers: number[], need: (i: number) => number, onRight: () => void): Promise<Map<number, Reads>> {
  const found = new Map<number, Reads>()
  const alive = new Set<Worker>()
  /** The layer each busy helper works on. */
  const running = new Map<Worker, number>()
  // Largest first, so the threads end at about the same time.
  const waiting = [...layers].sort((x, y) => need(y) - need(x))
  let firstWrong = Infinity
  let used = 0
  let ended = false
  try {
    await new Promise<void>((resolve) => {
      const next = (): void => {
        if (ended) return
        for (const w of alive) {
          if (running.has(w)) continue
          const at = waiting.findIndex((i) => i < firstWrong && (running.size === 0 || used + need(i) <= LAYER_BYTES))
          if (at < 0) break
          const [i] = waiting.splice(at, 1)
          running.set(w, i)
          used += need(i)
          w.postMessage(i)
        }
        if (alive.size === 0 || ![...running.values(), ...waiting].some((i) => i < firstWrong)) {
          ended = true
          resolve()
        }
      }
      const release = (w: Worker): void => {
        const i = running.get(w)
        if (i !== undefined) used -= need(i)
        running.delete(w)
      }
      for (let n = 0; n < count; n++) {
        let w: Worker
        try {
          w = new Worker(req.workerPath!, { workerData: req })
        } catch {
          break
        }
        alive.add(w)
        w.on('message', ({ i, reads }: HelperAnswer) => {
          if (ended) return
          release(w)
          if (reads !== null) found.set(i, reads)
          if (reads === 0) firstWrong = Math.min(firstWrong, i)
          else if (reads) onRight()
          next()
        })
        // 'exit' always follows; without a listener the error would end this thread too.
        w.on('error', () => undefined)
        w.on('exit', () => {
          alive.delete(w)
          release(w)
          next()
        })
      }
      next()
    })
  } finally {
    await Promise.all([...alive].map((w) => w.terminate().catch(() => 0)))
  }
  return found
}

/** Resolves with the sentence about what was checked; rejects with a plain sentence when the file is not right. */
export async function verifyCombined(req: CombineVerifyRequest, onProgress: (done: number, total: number) => void = () => undefined, cores = availableParallelism()): Promise<string> {
  const files: File[] = []
  try {
    for (const path of [req.a, ...req.tunes.map((t) => t.path), req.saved]) files.push(await File.open(path))
    const a = files[0]
    const saved = files[files.length - 1]
    const tunes = files.slice(1, -1)
    if ([a, ...tunes].some((f, i) => f.header.headerSha256 !== req.headerSha256[i])) {
      throw new Error('One of the model files was changed while the merge ran. The result was not kept. Try again.')
    }
    const bad = combineFileProblem(saved.header, a.header, req)
    if (bad) throw new Error(`The saved model is not complete: ${bad}. It was not kept. Try again.`)

    const widest = (f: File): string => Object.values(f.header.tensors).reduce((w, t) => ((COMBINE_WIDTH[t.dtype] ?? 0) > (COMBINE_WIDTH[w] ?? 0) ? t.dtype : w), 'BF16')
    const limits = req.limits ?? limitsFor(files.map(widest))
    const picked = pickLayers(req.tensors, req.kinds, limits)
    const { copies } = picked
    // Layers a fine-tune held no numbers in are computed again too (a few, spread over the file): the app confirms the
    // fine-tune holds none there and the result is what the others give (the base model's own bytes when nobody else changed it).
    const skipped = req.tensors.flatMap((t, i) => (t.from && !picked.layers.includes(i) && reportedEmpty(req, i).length && numel(t) <= limits.layerValues ? [i] : []))
    const extra = Math.min(NON_FINITE_PICKS, skipped.length)
    const layers = [...picked.layers, ...Array.from({ length: extra }, (_, p) => skipped[Math.floor(((p + 0.5) * skipped.length) / extra)])].sort((x, y) => x - y)
    const total = layers.length + copies.length
    let done = 0
    let twice = 0
    onProgress(0, total)
    const right = (): void => onProgress(++done, total)
    const settle = (key: string, reads: Reads): void => {
      if (reads === 0) {
        throw new Error(`The app computed the layer ${key} itself and got other values than the saved model holds, so the model was not kept. Try again. If it happens again, check this computer's memory and disk.`)
      }
      if (reads === 2) twice++
    }
    // On helper threads first. What they could not settle is checked below, on this thread.
    const perValue = files.map(widest).reduce((n, d) => n + (COMBINE_WIDTH[d] ?? 4), 4)
    const need = (i: number): number => numel(req.tensors[i]) * perValue
    const helpers = req.workerPath ? helperCount(layers.map(need), cores) : 0
    const known = helpers
      ? await checkOnHelpers({ ...req, helper: true, files: files.map(({ fd, header }) => ({ fd, header })) }, helpers, layers, need, right)
      : new Map<number, Reads>()
    // In the order of the file, so the first wrong layer is the one that is named.
    for (const i of layers) {
      const reads = known.get(i)
      settle(req.tensors[i].key, reads ?? (await checkPicked(req, i, files)))
      if (reads === undefined) right()
    }
    for (const i of copies) {
      const { key } = req.tensors[i]
      settle(
        key,
        await readsToMatch(async () => {
          const [x, y] = await Promise.all([a.read(key), saved.read(key)])
          return Buffer.compare(x.bytes, y.bytes) === 0
        })
      )
      right()
    }
    const all = req.tensors.filter((t) => t.from).length
    const parts = [`Read back from the saved file and complete. The app computed ${layers.length} of ${all} layers itself: the same, bit for bit.`]
    if (copies.length) parts.push(`${copies.length} copied ${copies.length === 1 ? 'tensor is' : 'tensors are'} the same as in the base model.`)
    if (twice) parts.push(`${twice} of them had to be read a second time to match; check this computer's memory and disk.`)
    return parts.join(' ')
  } finally {
    for (const f of files) await f.close().catch(() => undefined)
  }
}
