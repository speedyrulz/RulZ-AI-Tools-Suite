// Reading and writing tensor data of .safetensors files (the header reader lives in safetensors.ts).
// Only small files are loaded whole (LoRAs); writes go through a file handle in chunks.
import { createHash } from 'node:crypto'
import { closeSync, openSync, readSync } from 'node:fs'
import { open } from 'node:fs/promises'
import { readSafetensorsHeader, type SafetensorsHeader } from './safetensors'

const READ_CHUNK = 64 * 1024 * 1024
const WRITE_CHUNK = 16 * 1024 * 1024

const DTYPE_BYTES: Record<string, number> = {
  BOOL: 1,
  U8: 1,
  I8: 1,
  F8_E4M3: 1,
  F8_E5M2: 1,
  I16: 2,
  U16: 2,
  F16: 2,
  BF16: 2,
  I32: 4,
  U32: 4,
  F32: 4,
  I64: 8,
  U64: 8,
  F64: 8
}

export function dtypeBytes(dtype: string): number | null {
  return DTYPE_BYTES[dtype] ?? null
}

function numel(shape: number[]): number {
  let n = 1
  for (const d of shape) n *= d
  return n
}

/** Shared memory can be read by other threads without a copy per thread. Null when there is none to be had. */
function sharedBuffer(size: number): Buffer | null {
  try {
    return Buffer.from(new SharedArrayBuffer(size))
  } catch {
    return null
  }
}

/**
 * Reads a whole file: its header and the bytes after it (tensor offsets are relative to `data`). With `shared` the bytes
 * are in shared memory if possible.
 */
export async function readSafetensorsFile(path: string, shared = false): Promise<{ header: SafetensorsHeader; data: Buffer }> {
  const header = await readSafetensorsHeader(path)
  const start = 8 + header.headerBytes
  const size = header.fileBytes - start
  const data = (shared ? sharedBuffer(size) : null) ?? Buffer.allocUnsafe(size)
  const fh = await open(path, 'r')
  try {
    let got = 0
    while (got < size) {
      const want = Math.min(READ_CHUNK, size - got)
      const r = await fh.read(data, got, want, start + got)
      if (r.bytesRead === 0) throw new Error('The file ended before all of its tensor data was read.')
      got += r.bytesRead
    }
  } finally {
    await fh.close()
  }
  checkOffsets(header, size)
  return { header, data }
}

function checkOffsets(header: SafetensorsHeader, size: number): void {
  for (const [key, t] of Object.entries(header.tensors)) {
    const [a, b] = t.offsets
    if (!Number.isInteger(a) || !Number.isInteger(b) || a < 0 || b < a || b > size) {
      throw new Error(`Tensor "${key}" points outside the file's data.`)
    }
  }
}

/** A header and the bytes its tensor offsets are relative to: what tensorValues and allFinite take. */
export interface TensorSlice {
  header: SafetensorsHeader
  data: Buffer
}

/**
 * Reads a file a tensor at a time, so that checking a saved file does not take its size in RAM. `read` puts the tensor's
 * bytes in one buffer that it reuses (as large as the largest tensor read so far) and returns a header with only that
 * tensor, its offsets moved to 0. A result is valid only until the next read. An unknown key gives a header without it.
 */
export function openTensorReader(path: string, header: SafetensorsHeader): { read: (key: string) => TensorSlice; close: () => void } {
  const start = 8 + header.headerBytes
  checkOffsets(header, header.fileBytes - start)
  const fd = openSync(path, 'r')
  let scratch = Buffer.allocUnsafeSlow(0)
  const read = (key: string): TensorSlice => {
    const t = header.tensors[key]
    if (!t) return { header: { ...header, tensors: {} }, data: scratch.subarray(0, 0) }
    const [a, b] = t.offsets
    const size = b - a
    if (scratch.length < size) scratch = Buffer.allocUnsafeSlow(size)
    let got = 0
    while (got < size) {
      const n = readSync(fd, scratch, got, Math.min(READ_CHUNK, size - got), start + a + got)
      if (n === 0) throw new Error('The file ended before all of its tensor data was read.')
      got += n
    }
    return { header: { ...header, tensors: { [key]: { ...t, offsets: [0, size] } } }, data: scratch.subarray(0, size) }
  }
  return { read, close: () => closeSync(fd) }
}

const f64 = new Float64Array(1)
const f64Words = new Uint32Array(f64.buffer) // low word first

/** The tensor's values as doubles. Handles BF16, F16, F32 and F64 (little-endian). */
export function tensorValues(header: SafetensorsHeader, data: Buffer, key: string): Float64Array {
  const t = header.tensors[key]
  if (!t) throw new Error(`The file has no tensor "${key}".`)
  const bytes = dtypeBytes(t.dtype)
  if (t.dtype !== 'BF16' && t.dtype !== 'F16' && t.dtype !== 'F32' && t.dtype !== 'F64') {
    throw new Error(`Tensor "${key}" is stored as ${t.dtype}; only BF16, F16, F32 and F64 can be read.`)
  }
  const n = numel(t.shape)
  const [a, b] = t.offsets
  if (a < 0 || b < a || b > data.length) throw new Error(`Tensor "${key}" points outside the file's data.`)
  if (b - a !== n * bytes!) {
    throw new Error(`Tensor "${key}" has ${b - a} bytes but its shape and ${t.dtype} type need ${n * bytes!}.`)
  }
  const out = new Float64Array(n)
  if (t.dtype === 'BF16') {
    // Widened to F32 in one array: a value at a time through Buffer calls takes several times longer.
    const half = halfWords(data, a, n)
    const wide = new Uint32Array(n)
    for (let i = 0; i < n; i++) wide[i] = half[i] << 16
    out.set(new Float32Array(wide.buffer))
  } else if (t.dtype === 'F16') {
    const values = halfValues()
    const half = halfWords(data, a, n)
    for (let i = 0; i < n; i++) out[i] = values[half[i]]
  } else if (t.dtype === 'F32') {
    const at = data.byteOffset + a
    // A tensor may start at any byte of the file, but a Float32Array only at a multiple of 4: copy those.
    out.set(at % 4 === 0 ? new Float32Array(data.buffer, at, n) : new Float32Array(copyBytes(data, a, 4 * n)))
  } else {
    for (let i = 0; i < n; i++) out[i] = data.readDoubleLE(a + 8 * i)
  }
  return out
}

function copyBytes(data: Buffer, a: number, bytes: number): ArrayBuffer {
  const copy = new Uint8Array(bytes)
  copy.set(data.subarray(a, a + bytes))
  return copy.buffer
}

/** The n 16-bit words at byte `a` of data (a tensor may start at an odd byte, a Uint16Array only at an even one). */
function halfWords(data: Buffer, a: number, n: number): Uint16Array {
  const at = data.byteOffset + a
  return at % 2 === 0 ? new Uint16Array(data.buffer, at, n) : new Uint16Array(copyBytes(data, a, 2 * n))
}

/** No value of the tensor is infinite or not a number. BF16 and F16 are read from their exponent bits. */
export function allFinite(header: SafetensorsHeader, data: Buffer, key: string): boolean {
  const t = header.tensors[key]
  const n = t ? numel(t.shape) : 0
  if ((t?.dtype === 'BF16' || t?.dtype === 'F16') && t.offsets[1] - t.offsets[0] === n * 2 && t.offsets[1] <= data.length) {
    const words = halfWords(data, t.offsets[0], n)
    const exp = t.dtype === 'BF16' ? 0x7f80 : 0x7c00
    for (let i = 0; i < n; i++) if ((words[i] & exp) === exp) return false
    return true
  }
  const values = tensorValues(header, data, key)
  for (let i = 0; i < n; i++) if (!Number.isFinite(values[i])) return false
  return true
}

let halves: Float64Array | null = null

/** The value of every F16 code: looking it up is many times faster than working it out for each value of a LoRA. */
function halfValues(): Float64Array {
  if (!halves) {
    halves = new Float64Array(65536)
    for (let h = 0; h < 65536; h++) halves[h] = halfToDouble(h)
  }
  return halves
}

function halfToDouble(h: number): number {
  const sign = h & 0x8000 ? -1 : 1
  const e = (h >> 10) & 0x1f
  const m = h & 0x3ff
  if (e === 0) return sign * m * 2 ** -24
  if (e === 31) return m === 0 ? sign * Infinity : NaN
  return sign * (1 + m / 1024) * 2 ** (e - 15)
}

/** Round half to even for non-negative x. */
function roundEven(x: number): number {
  const r = Math.floor(x)
  const d = x - r
  if (d > 0.5 || (d === 0.5 && r % 2 === 1)) return r + 1
  return r
}

function f16Bits(v: number): number {
  // Sign, exponent and mantissa from the double's own bits: this runs for every value of a merge, and powers are slow.
  f64[0] = v
  const lo = f64Words[0]
  const hi = f64Words[1]
  const sign = (hi >>> 16) & 0x8000
  const e = ((hi >>> 20) & 0x7ff) - 1023
  const m = hi & 0xfffff
  if (e === 1024 && (m !== 0 || lo !== 0)) return 0x7e00 // NaN
  if (e > 15) return sign | 0x7c00
  if (e < -14) return sign | roundEven(Math.abs(v) * 2 ** 24) // subnormal or 0; 1024 carries into the smallest normal
  const code = ((e + 15) << 10) | (m >>> 10)
  const rest = m & 0x3ff
  // Nearest, ties to even; the carry runs on into the exponent, and past the largest value to infinity.
  return sign | (rest > 512 || (rest === 512 && (lo !== 0 || (code & 1) === 1)) ? code + 1 : code)
}

/** Encodes doubles as BF16 (round to nearest even), F16 or F32, little-endian. */
export function encodeValues(values: Float64Array, dtype: 'BF16' | 'F16' | 'F32'): Buffer {
  const n = values.length
  if (dtype === 'F32') {
    return Buffer.from(new Float32Array(values).buffer)
  }
  const out = new Uint16Array(n)
  if (dtype === 'BF16') {
    const bits = new Uint32Array(new Float32Array(values).buffer)
    for (let i = 0; i < n; i++) {
      const b = bits[i]
      out[i] = (b & 0x7fffffff) > 0x7f800000 ? 0x7fc0 : (b + 0x7fff + ((b >>> 16) & 1)) >>> 16
    }
  } else if (dtype === 'F16') for (let i = 0; i < n; i++) out[i] = f16Bits(values[i])
  else throw new Error(`Cannot encode values as ${String(dtype)}.`)
  return Buffer.from(out.buffer)
}

export interface TensorToWrite {
  key: string
  dtype: string
  shape: number[]
  data: Buffer
}

/** Writes a valid .safetensors file. Returns its size and the SHA-256 of its JSON header. */
export async function writeSafetensors(
  path: string,
  tensors: TensorToWrite[],
  metadata: Record<string, string>
): Promise<{ bytes: number; headerSha256: string }> {
  const seen = new Set<string>()
  const header: Record<string, unknown> = { __metadata__: metadata }
  let offset = 0
  for (const t of tensors) {
    if (seen.has(t.key)) throw new Error(`The tensor "${t.key}" appears twice.`)
    seen.add(t.key)
    if (t.key === '__metadata__') throw new Error('A tensor cannot be called "__metadata__".')
    const bytes = dtypeBytes(t.dtype)
    if (bytes === null) throw new Error(`Tensor "${t.key}" has the unknown type ${t.dtype}.`)
    const want = numel(t.shape) * bytes
    if (t.data.length !== want) {
      throw new Error(`Tensor "${t.key}" has ${t.data.length} bytes but its shape and ${t.dtype} type need ${want}.`)
    }
    header[t.key] = { dtype: t.dtype, shape: t.shape, data_offsets: [offset, offset + t.data.length] }
    offset += t.data.length
  }
  let json = JSON.stringify(header)
  const jsonBytes = Buffer.byteLength(json, 'utf8')
  json += ' '.repeat((8 - (jsonBytes % 8)) % 8)
  const headerBuf = Buffer.from(json, 'utf8')
  const lenBuf = Buffer.alloc(8)
  lenBuf.writeBigUInt64LE(BigInt(headerBuf.length), 0)

  const fh = await open(path, 'w')
  try {
    await writeAll(fh, lenBuf)
    await writeAll(fh, headerBuf)
    for (const t of tensors) {
      for (let p = 0; p < t.data.length; p += WRITE_CHUNK) {
        await writeAll(fh, t.data.subarray(p, Math.min(t.data.length, p + WRITE_CHUNK)))
      }
    }
  } finally {
    await fh.close()
  }
  return { bytes: 8 + headerBuf.length + offset, headerSha256: createHash('sha256').update(headerBuf).digest('hex') }
}

async function writeAll(fh: Awaited<ReturnType<typeof open>>, buf: Buffer): Promise<void> {
  let done = 0
  while (done < buf.length) {
    const r = await fh.write(buf, done, buf.length - done)
    if (r.bytesWritten === 0) throw new Error('Writing the file made no progress.')
    done += r.bytesWritten
  }
}
