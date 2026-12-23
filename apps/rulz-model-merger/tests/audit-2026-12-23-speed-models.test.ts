// Audit 2026-12-23, speed: the faster number code of LoRA merges, Compare models and Combine gives the numbers of the old one.
import { spawnSync } from 'node:child_process'
import { join } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import { checkLayer, type CombineNumbers, type Stored } from '../src/main/combine/verify'
import { layerEnergyAtRanks, shrinkLayer } from '../src/main/loras/linalg'
import type { SafetensorsHeader } from '../src/main/models/safetensors'
import { encodeValues, tensorValues } from '../src/main/models/tensors'

/** The same numbers on every run. */
function random(seed: number): () => number {
  let s = seed
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0
    return s / 2 ** 32
  }
}

function read(dtype: string, data: Buffer, n: number, at = 0): Float64Array {
  const header: SafetensorsHeader = { tensors: { t: { dtype, shape: [n], offsets: [at, data.length] } }, metadata: {}, headerBytes: 0, fileBytes: 0, headerSha256: '' }
  return tensorValues(header, data, 't')
}

// The formulas used before, straight from the definition of the format.
function oldValue(h: number): number {
  const sign = h & 0x8000 ? -1 : 1
  const e = (h >> 10) & 0x1f
  const m = h & 0x3ff
  if (e === 0) return sign * m * 2 ** -24
  if (e === 31) return m === 0 ? sign * Infinity : NaN
  return sign * (1 + m / 1024) * 2 ** (e - 15)
}

function roundEven(x: number): number {
  const r = Math.floor(x)
  const d = x - r
  return d > 0.5 || (d === 0.5 && r % 2 === 1) ? r + 1 : r
}

function oldBits(v: number): number {
  if (Number.isNaN(v)) return 0x7e00
  const sign = v < 0 || Object.is(v, -0) ? 0x8000 : 0
  const abs = Math.abs(v)
  if (abs >= 65520) return sign | 0x7c00
  if (abs < 2 ** -14) return sign | roundEven(abs * 2 ** 24)
  let e = Math.floor(Math.log2(abs))
  if (2 ** e > abs) e--
  else if (2 ** (e + 1) <= abs) e++
  return sign | (((e + 15) << 10) + roundEven((abs / 2 ** e - 1) * 1024))
}

function expectOldBits(values: number[]): void {
  const got = encodeValues(Float64Array.from(values), 'F16')
  const wrong = values.filter((v, i) => got.readUInt16LE(2 * i) !== oldBits(v))
  expect(wrong).toEqual([])
}

describe('F16 values', () => {
  const codes = Buffer.alloc(131072)
  for (let h = 0; h < 65536; h++) codes.writeUInt16LE(h, 2 * h)

  it('reads all 65536 codes as before', () => {
    const got = read('F16', codes, 65536)
    expect([...got.keys()].filter((h) => !Object.is(got[h], oldValue(h)))).toEqual([])
  })

  it('writes every value back as its own code', () => {
    const back = encodeValues(read('F16', codes, 65536), 'F16')
    const wrong = [...Array(65536).keys()].filter((h) => back.readUInt16LE(2 * h) !== (Number.isNaN(oldValue(h)) ? 0x7e00 : h))
    expect(wrong).toEqual([])
  })

  it('rounds between two codes as before', () => {
    const values: number[] = []
    for (let h = 0; h < 0x7bff; h++) {
      const mid = (oldValue(h) + oldValue(h + 1)) / 2
      for (const v of [mid, mid * (1 + 2 ** -52), mid * (1 - 2 ** -52)]) values.push(v, -v)
    }
    expectOldBits(values)
  })

  it('writes special, tiny, huge and random values as before', () => {
    const values = [0, -0, NaN, Infinity, 65519.99, 65520, 1e300, 5e-324, 2 ** -25, 2 ** -25 * (1 + 2 ** -52), 2 ** -14, 2 ** -14 * (1 - 2 ** -53)].flatMap((v) => [v, -v])
    const r = random(1)
    for (let i = 0; i < 200_000; i++) values.push((r() * 2 - 1) * 2 ** (r() * 50 - 30))
    expectOldBits(values)
  })
})

describe('F32 values', () => {
  const values = [0, -0, 1, -1.5, 0.1, 1e-45, 3.4e38, 1e39, -Infinity, NaN]

  it('are read right wherever the tensor starts', () => {
    for (const at of [0, 1, 2, 3, 4]) {
      const data = Buffer.alloc(at + 4 * values.length)
      values.forEach((v, i) => data.writeFloatLE(v, at + 4 * i))
      expect([...read('F32', data, values.length, at)]).toEqual(values.map(Math.fround))
    }
  })

  it('are written as single floats', () => {
    const got = encodeValues(Float64Array.from(values), 'F32')
    expect(got.length).toBe(4 * values.length)
    expect(values.map((_, i) => got.readFloatLE(4 * i))).toEqual(values.map(Math.fround))
  })
})

describe('shrinkLayer', () => {
  const product = (up: Float64Array, down: Float64Array, out: number, inFlat: number, k: number): Float64Array => {
    const p = new Float64Array(out * inFlat)
    for (let o = 0; o < out; o++) for (let t = 0; t < k; t++) for (let j = 0; j < inFlat; j++) p[o * inFlat + j] += up[o * k + t] * down[t * inFlat + j]
    return p
  }
  const norm = (a: Float64Array): number => Math.sqrt(a.reduce((s, v) => s + v * v, 0))
  /** The largest difference of A A^t (rows) from a diagonal matrix, relative to its largest entry. */
  const offDiagonal = (rows: number[][]): number => {
    let most = 0
    let off = 0
    rows.forEach((a, i) => rows.forEach((b, j) => {
      const dot = Math.abs(a.reduce((s, v, c) => s + v * b[c], 0))
      if (i === j) most = Math.max(most, dot)
      else off = Math.max(off, dot)
    }))
    return off / most
  }

  // [out, inFlat, rank, column of up and row of down set to zero]
  const cases: Array<[string, number, number, number, number | null]> = [
    ['a tall and a wide side', 40, 60, 8, null],
    ['a rank above the outputs', 5, 60, 8, null],
    ['a rank above the inputs', 40, 5, 8, null],
    ['a rank above both', 6, 5, 8, null],
    ['a component that is zero', 40, 60, 8, 3],
    ['a first component that is zero', 40, 60, 8, 0]
  ]
  it.each(cases)('keeps the layer and gives orthogonal terms with %s', (_, out, inFlat, rank, zero) => {
    const r = random(out + inFlat)
    const up = Float64Array.from({ length: out * rank }, (_x, i) => (i % rank === zero ? 0 : r() - 0.5))
    const down = Float64Array.from({ length: rank * inFlat }, (_x, i) => (Math.floor(i / inFlat) === zero ? 0 : r() - 0.5))
    const full = product(up, down, out, inFlat, rank)
    const most = Math.min(out, inFlat, zero === null ? rank : rank - 1)
    const ranks = [1, 2, most - 1, rank]
    const shares = layerEnergyAtRanks(up, down, out, inFlat, rank, ranks)
    ranks.forEach((k, n) => {
      const s = shrinkLayer(up, down, out, inFlat, rank, k)
      expect(s.k).toBe(Math.min(k, most))
      expect(s.energyKept).toBe(shares[n])
      const lost = norm(product(s.up, s.down, out, inFlat, s.k).map((v, i) => v - full[i])) / norm(full)
      // What is lost is exactly the energy of the terms left out: the best result at this rank.
      expect(Math.abs(lost * lost - (1 - s.energyKept))).toBeLessThan(1e-13)
      if (k === rank) expect(lost).toBeLessThan(1e-13)
      const terms = [...Array(s.k).keys()]
      expect(offDiagonal(terms.map((c) => [...Array(out).keys()].map((o) => s.up[o * s.k + c])))).toBeLessThan(1e-13)
      expect(offDiagonal(terms.map((c) => [...s.down.subarray(c * inFlat, (c + 1) * inFlat)]))).toBeLessThan(1e-13)
    })
  })
})

it('compares an unchanged layer at once, and still finds where one differs', () => {
  const recipe: CombineNumbers = { method: 'ties', keep: 1, drop: 0.5, seed: 0 }
  const layer = (codes: number[]): Stored => ({ dtype: 'BF16', bytes: new Uint8Array(Uint16Array.from(codes).buffer) })
  const base = [0x3f80, 0x8000, 0x4000, 0]
  const tune = { ...layer(base), weight: 1 }
  const slow = vi.spyOn(Uint8Array.prototype, 'findIndex')
  try {
    expect(checkLayer('l', recipe, layer(base), [tune], layer(base))).toEqual({ kind: 'u', differsAt: null })
    expect(slow).not.toHaveBeenCalled()
    expect(checkLayer('l', recipe, layer(base), [tune], layer([0x3f80, 0x8000, 0x4001, 0]))).toEqual({ kind: 'u', differsAt: 2 })
  } finally {
    slow.mockRestore()
  }
})

// Needs a Python with torch (RULZ_TEST_PYTHON, or `python`); skipped without one.
const PYTHON = process.env.RULZ_TEST_PYTHON || 'python'
const env = { ...process.env, PYTHONUTF8: '1', PYTHONDONTWRITEBYTECODE: '1' }
const hasTorch = spawnSync(PYTHON, ['-c', 'import torch'], { env, windowsHide: true, timeout: 60_000 }).status === 0

it.skipIf(!hasTorch)('Compare models gives the same sums in small steps as in one', () => {
  const src = join(__dirname, '..', 'src', 'main').replaceAll('\\', '/')
  const code = `
import json, sys
sys.path[:0] = sys.argv[1:]
import diff_models as D
import torch
g = torch.Generator().manual_seed(3)
a = torch.randn(700, 1000, generator=g) * 0.03
b = a + torch.randn(700, 1000, generator=g) * 0.001
grids = [("float", "F16", D.FLOATS["F16"], 1.0), ("float", "BF16", D.FLOATS["BF16"], 1.0)]
a, b = a.half(), b.bfloat16()
small, step = D.sums(a, b, *grids), D.CHUNK
D.CHUNK = 1 << 23
print(json.dumps({"step": step, "small": small, "large": D.sums(a, b, *grids), "same": (setattr(D, "CHUNK", step), D.sums(a, a, *grids))[1][0]}))
`
  const r = spawnSync(PYTHON, ['-c', code, `${src}/diffmap`, `${src}/extract`], { env, windowsHide: true, encoding: 'utf8', timeout: 100_000 })
  expect(r.status, r.stderr).toBe(0)
  const out = JSON.parse(r.stdout) as { step: number; small: number[]; large: number[]; same: number }
  expect(out.step).toBeLessThan(700_000)
  out.small.forEach((v, i) => expect(Math.abs(v - out.large[i])).toBeLessThanOrEqual(1e-12 * Math.abs(out.large[i])))
  expect(out.small.every((v) => v > 0)).toBe(true)
  expect(out.same).toBe(0)
}, 120_000)
