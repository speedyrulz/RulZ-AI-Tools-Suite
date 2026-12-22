import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { numel, type PlanTensor } from '../src/main/combine/plan'
import {
  bf16Code,
  checkLayer,
  combineFileProblem,
  dareHash,
  f16Code,
  kthLargest,
  limitsFor,
  PICK_LIMITS,
  pickLayers,
  verifyCombined,
  type CombineNumbers,
  type CombineVerifyRequest,
  type Stored
} from '../src/main/combine/verify'
import { readSafetensorsHeader, type SafetensorsHeader } from '../src/main/models/safetensors'

const NAME = 'blocks.0.weight'
const f32 = Math.fround
const bitsOf = (v: number): number => new Uint32Array(new Float32Array([v]).buffer)[0]
const valueOf = (bits: number): number => new Float32Array(new Uint32Array([bits]).buffer)[0]
const stored = (values: number[] | Float32Array): Stored => ({ dtype: 'F32', bytes: new Uint8Array(Float32Array.from(values).buffer) })
const codes = (dtype: string, c: number[]): Stored => ({ dtype, bytes: new Uint8Array(Uint16Array.from(c).buffer) })
const ties = (keep: number): CombineNumbers => ({ method: 'ties', keep, drop: 0.5, seed: 0 })
const dare = (drop: number, seed = 5): CombineNumbers => ({ method: 'dare', keep: 0.2, drop, seed })
type Tune = [values: number[], weight?: number]

/** The layer is exactly `want`, and a file that differs in one bit anywhere is not accepted. */
function gives(r: CombineNumbers, a: number[], tunes: Tune[], want: number[], kind: 'c' | 's' | 'u' = 'c'): void {
  const theirs = tunes.map(([v, weight]) => ({ ...stored(v), weight: weight ?? 1 }))
  expect(checkLayer(NAME, r, stored(a), theirs, stored(want))).toEqual({ kind, differsAt: null })
  for (let j = 0; j < want.length; j++) {
    const off = stored(want)
    off.bytes[4 * j] ^= 1
    expect(checkLayer(NAME, r, stored(a), theirs, off)).toEqual({ kind, differsAt: j })
  }
}

describe('TIES by hand', () => {
  it('trims each change, elects a sign, and averages those that agree', () => {
    // Half of 4 values: the two largest of each change, 4 -3 and 5 -6.
    gives(ties(0.5), [0, 0, 0, 0], [[[4, -3, 1, 0.5]], [[2, 5, -6, 0]]], [4, 5, -6, 0])
    gives(ties(1), [1, 1, 1], [[[2, 4, 1]], [[4, 1, 1]]], [3, 4, 1])
    // 1 + 3 - 2 is positive: the mean of 1 and 3, the -2 is left out.
    gives(ties(1), [10], [[[11]], [[13]], [[8]]], [12])
  })
  it('keeps every value that is as large as the threshold', () => {
    gives(ties(0.01), [0, 0, 0, 0], [[[1, -1, 1, 0.5]], [[0, 0, 0, 2]]], [1, -1, 1, 2])
  })
  it('a sum of 0 keeps the value bit for bit, also -0', () => {
    gives(ties(1), [-0, 5, 0], [[[1, 6, 1]], [[-1, 4, 1]]], [-0, 5, 1])
  })
  it('a weight scales the change after the trim and is not divided out', () => {
    gives(ties(0.5), [0, 0], [[[4, 1], 0.5], [[2, 3], 2]], [2, 6])
    gives(ties(1), [0], [[[4], 0.5], [[2], 2]], [3])
  })
  it('a kept change that the weight rounds to 0 does not count in the mean', () => {
    gives(ties(1), [0, 0], [[[2 ** -149, 1], 0.3], [[3, 1], 1]], [3, f32(f32(f32(0.3) + 1) / 2)])
  })
  it('rounds the number of kept values half up, never below 1', () => {
    // 0.5 x 5 = 2.5 -> 3
    gives(ties(0.5), [0, 0, 0, 0, 0], [[[5, 4, 3, 2, 1]], [[0, 0, 0, 0, 9]]], [5, 4, 3, 0, 9])
  })
})

describe('layers fewer than two fine-tunes change', () => {
  it('one change is taken whole: no trim, no drop, and the stored values themselves at weight 1', () => {
    for (const r of [ties(0.01), dare(0.95)]) {
      gives(r, [0, 1, 2], [[[0, 1, 2]], [[0.5, 1.5, 2.25]]], [0.5, 1.5, 2.25], 's')
      gives(r, [0, 1, 2], [[[0.5, 1.5, 3], 0.5], [[0, 1, 2]]], [0.25, 1.25, 2.5], 's')
    }
    // 1e8 + (1 - 1e8) is 0 in float32.
    gives(ties(0.2), [1e8], [[[1]], [[1e8]]], [1], 's')
    gives(ties(0.2), [1e8], [[[1], 1.5], [[1e8]]], [f32(1e8 - f32(1.5e8))], 's')
  })
  it('no change keeps the bytes; the sign of a zero is no change', () => {
    gives(ties(0.2), [-0, 0, 7], [[[0, -0, 7]], [[-0, 0, 7], 2]], [-0, 0, 7], 'u')
  })
})

describe('DARE', () => {
  const at = [0, 1, 2, 3, 4, 5, 65536, 2 ** 32 - 1]
  // Worked out once with Python's hashlib and whole numbers.
  it.each([
    [5, NAME, 1, [3904088032, 3280621469, 1137601816, 1040109406, 1335902184, 2920642896, 2815235046, 3891972394]],
    [5, NAME, 2, [137948528, 362475437, 690315560, 4044052084, 2401509634, 2544037717, 3517690344, 1080007902]],
    [2 ** 32 - 1, 'é.weight', 1, [1429808207, 3972847840, 457196818, 4123023722, 2200621175, 3315424049, 2075993496, 1141245401]]
  ])('the numbers of seed %i, layer %s, fine-tune %i never change', (seed, layer, i, want) => {
    expect(at.map(dareHash(seed, layer, i))).toEqual(want)
  })

  it('drops by those numbers, scales up the rest and adds', () => {
    // Half of 2^32 is 2147483648: fine-tune 1 keeps entries 0, 1 and 5, fine-tune 2 keeps 3, 4 and 5.
    gives(dare(0.5), [1, 1, 1, 1, 1, 1], [[[2, 2, 2, 2, 2, 2]], [[4, 4, 4, 4, 4, 4], 0.5]], [3, 3, 1, 4, 4, 6])
  })
  it('0 drops nothing: the plain sum', () => {
    gives(dare(0), [1, 1], [[[2, 0.5]], [[4, 1.25], 2]], [8, 1])
  })
  it("uses the fine-tune's place in the recipe, also when an earlier one changes nothing", () => {
    const one = Array(6).fill(0)
    const third = [0, 1, 2, 3, 4, 5].map(dareHash(5, NAME, 3)).map((h) => (h >= 2 ** 31 ? 20 : 0))
    const second = [0, 0, 0, 2, 2, 2]
    gives(dare(0.5), one, [[one], [Array(6).fill(1)], [Array(6).fill(10)]], second.map((v, j) => v + third[j]))
  })
  it('numbers the entries over the whole layer, past the size of a block', () => {
    const n = 70000
    const hash = [1, 2].map((i) => dareHash(5, NAME, i))
    const want = Float32Array.from({ length: n }, (_, j) => (hash[0](j) >= 2 ** 31 ? 2 : 0) + (hash[1](j) >= 2 ** 31 ? 8 : 0))
    const r = checkLayer(NAME, dare(0.5), stored(new Float32Array(n)), [1, 4].map((v) => ({ ...stored(new Float32Array(n).fill(v)), weight: 1 })), stored(want))
    expect(r).toEqual({ kind: 'c', differsAt: null })
    want[69999] += 1
    expect(checkLayer(NAME, dare(0.5), stored(new Float32Array(n)), [1, 4].map((v) => ({ ...stored(new Float32Array(n).fill(v)), weight: 1 })), stored(want)).differsAt).toBe(69999)
  })
})

describe('stored types', () => {
  it('does not accept a difference too large for float32, which the script refuses too', () => {
    // 3e38 - (-3e38) is more than a float32 can hold; the fine-tune alone would otherwise be taken whole.
    const tune = { ...stored([3e38, 1]), weight: 1 }
    const plain = { ...stored([0, 1]), weight: 1 }
    expect(checkLayer(NAME, dare(0), stored([-3e38, 1]), [tune, plain], stored([3e38, 1]))).toMatchObject({ differsAt: 0 })
  })

  it('does not accept infinity, also when the file holds the same', () => {
    // 2 * 3e38 is more than a float32 can hold.
    const big = stored([3e38])
    const doubled = { ...big, weight: 2 }
    expect(checkLayer(NAME, dare(0), stored([0]), [doubled, doubled], stored([Infinity]))).toEqual({ kind: 'c', differsAt: 0 })
    // 3.4e38 fits float32 and rounds to infinity in bf16.
    const most = { ...stored([valueOf(0x7f7fffff)]), weight: 1 }
    expect(checkLayer(NAME, ties(1), codes('BF16', [0]), [most, most], codes('BF16', [0x7f80]))).toEqual({ kind: 'c', differsAt: 0 })
  })
  const half = (c: number): number => {
    const e = (c >> 10) & 31
    return e ? 2 ** (e - 15) * (1 + (c & 1023) / 1024) : ((c & 1023) / 1024) * 2 ** -14
  }
  it('rounds to F16 to nearest, ties to even, over the whole range', () => {
    for (let c = 0; c < 0x7c00; c++) {
      const bits = bitsOf(half(c))
      const mid = bitsOf((half(c) + half(c + 1)) / 2)
      const even = c % 2 ? c + 1 : c
      const got = [f16Code(bits), f16Code(mid - 1), f16Code(mid), f16Code(mid + 1), f16Code((mid | 0x80000000) >>> 0)]
      if (got.join() !== [c, c, even, c + 1, 0x8000 | even].join()) expect.fail(`code ${c}: ${got.join()}`)
    }
    expect([0, 0x80000000, 1, bitsOf(Infinity), bitsOf(-1e9)].map(f16Code)).toEqual([0, 0x8000, 0, 0x7c00, 0xfc00])
  })
  it('rounds to BF16 to nearest, ties to even', () => {
    expect([0x3f800000, 0x3f808000, 0x3f808001, 0x3f818000, 0x3f817fff, 0x7f7fffff, 0x80000001].map(bf16Code)).toEqual([0x3f80, 0x3f80, 0x3f81, 0x3f82, 0x3f81, 0x7f80, 0x8000])
  })
  it('combines files of different types in the type of the base model', () => {
    const a = codes('BF16', [0x3f80, 0x3f80])
    // 1 + 2^-8 lies halfway between two bf16 values; 1 + 3 x 2^-8 halfway between the next two.
    const tunes = [
      { ...stored([1 + 2 ** -8, 1 + 3 * 2 ** -8]), weight: 1 },
      { ...codes('F16', [0x3c00, 0x3c00]), weight: 1 }
    ]
    expect(valueOf(0x3f808000)).toBe(1 + 2 ** -8)
    expect(checkLayer(NAME, ties(1), a, tunes, codes('BF16', [0x3f80, 0x3f82]))).toEqual({ kind: 's', differsAt: null })
    expect(checkLayer(NAME, ties(1), a, tunes, codes('BF16', [0x3f80, 0x3f81]))).toEqual({ kind: 's', differsAt: 1 })
  })
})

it('the k-th largest is the one sorting gives', () => {
  let s = 1
  const next = (): number => (s = (s * 48271) % 2147483647) / 2147483647
  for (const n of [1, 2, 3, 10, 1000, 5001]) {
    for (const of of [() => next(), () => Math.floor(next() * 4), () => 0]) {
      const x = Float32Array.from({ length: n }, of)
      const sorted = [...x].sort((p, q) => q - p)
      for (const k of new Set([1, Math.ceil(n / 5), Math.ceil(n / 2), n])) expect(kthLargest(x.slice(), k)).toBe(sorted[k - 1])
    }
  }
})

describe('which layers are computed again', () => {
  it('takes smaller layers when the files are many or wide, so the check stays within its memory', () => {
    // Base model, fine-tunes and the saved file.
    expect(limitsFor(Array(4).fill('BF16'))).toEqual(PICK_LIMITS)
    expect(limitsFor(Array(7).fill('BF16')).layerValues).toBe(89478485)
    expect(limitsFor(Array(7).fill('F32')).layerValues).toBe(50331648)
  })
  const t = (n: number, from = true): PlanTensor => ({ key: `k${n}`, name: `k${n}`, dtype: 'BF16', shape: [n], from: from ? ['x'] : null })
  it('spreads over the file and takes combined layers first, large ones that fit', () => {
    const tensors = Array.from({ length: 40 }, (_, i) => t(i % 2 ? 1e6 + i : 10))
    const p = pickLayers(tensors, 'c'.repeat(40), { layers: 4, layerValues: 2e6, totalValues: 1e7, copies: 2, copyBytes: 100 })
    expect(p).toEqual({ layers: [9, 19, 29, 39], copies: [] })
    expect(pickLayers(tensors, 'u'.repeat(39) + 'c', { layers: 2, layerValues: 2e6, totalValues: 1e7, copies: 0, copyBytes: 0 }).layers).toEqual([37, 39])
  })
  it('keeps places for layers one fine-tune changed and for unchanged ones', () => {
    const kinds = 'c'.repeat(20) + 's'.repeat(10) + 'u'.repeat(10)
    const { layers } = pickLayers(Array.from({ length: 40 }, () => t(10)), kinds, { layers: 8, layerValues: 100, totalValues: 1000, copies: 0, copyBytes: 0 })
    expect(layers.map((i) => kinds[i]).join('')).toBe('cccccssu')
  })
  it('keeps to the limits, and still checks a combined layer when all of them are over', () => {
    const limits = { layers: 4, layerValues: 100, totalValues: 150, copies: 1, copyBytes: 1000 }
    const tensors = [t(1000), t(900), t(5), t(50, false), t(5000, false)]
    expect(pickLayers(tensors, 'ccu--', limits)).toEqual({ layers: [1, 2], copies: [3] })
    const many = pickLayers(Array.from({ length: 4 }, () => t(90)), 'cccc', limits).layers
    expect(many.length * 90).toBeLessThanOrEqual(150)
    expect(many.length).toBeGreaterThan(0)
  })
})

describe('the header of the saved file', () => {
  const header = (): SafetensorsHeader => ({
    tensors: { a: { dtype: 'F16', shape: [2], offsets: [0, 4] }, b: { dtype: 'F32', shape: [1], offsets: [4, 8] } },
    metadata: { m: '1' },
    headerBytes: 10,
    fileBytes: 26,
    headerSha256: 'x'
  })
  const problem = (change: (h: SafetensorsHeader) => void): string | null => {
    const h = header()
    change(h)
    return combineFileProblem(h, header(), { bytes: 26, metadata: { m: '1' } })
  }
  it('must have the layers of the base model, its record and its size', () => {
    expect(problem(() => undefined)).toBeNull()
    expect(problem((h) => (h.fileBytes = 25))).toContain('size')
    expect(problem((h) => (h.metadata.m = '2'))).toContain('record')
    expect(problem((h) => (h.metadata.n = '2'))).toContain('record')
    expect(problem((h) => delete h.tensors.b)).toContain('number of layers')
    expect(problem((h) => (h.tensors = { c: h.tensors.a, b: h.tensors.b }))).toContain('layer a is not where')
    expect(problem((h) => (h.tensors.a.dtype = 'BF16'))).toContain('another type')
    expect(problem((h) => (h.tensors.a.shape = [1, 2]))).toContain('another type or shape')
    expect(problem((h) => (h.tensors.b.offsets = [4, 9]))).toContain('wrong size')
    expect(problem((h) => (h.headerBytes = 9))).toContain('cut short')
  })
})

// What combine_models.py wrote for small models in all three types (tests/combine-golden.py --fixture): the script and the
// code above must give the same bits.
describe("against the script's own output", () => {
  interface Fixture {
    weights: number[]
    tensors: PlanTensor[]
    a: string
    tunes: string[]
    runs: Array<CombineNumbers & { metadata: Record<string, string>; result: { bytes: number; kinds: string }; saved: string }>
  }
  const fx = JSON.parse(readFileSync(join(__dirname, 'fixtures/combine/script-output.json'), 'utf8')) as Fixture
  const everything = { layers: 1000, layerValues: 1e9, totalValues: 1e9, copies: 10, copyBytes: 1e9 }
  let dir: string
  let base: Pick<CombineVerifyRequest, 'a' | 'tunes' | 'headerSha256' | 'tensors' | 'limits'>
  beforeAll(async () => {
    dir = mkdtempSync(join(tmpdir(), 'combine-'))
    const put = (name: string, data: string): string => {
      writeFileSync(join(dir, name), Buffer.from(data, 'base64'))
      return join(dir, name)
    }
    const a = put('a', fx.a)
    const tunes = fx.tunes.map((t, i) => ({ path: put(`t${i}`, t), weight: fx.weights[i] }))
    const headerSha256 = await Promise.all([a, ...tunes.map((t) => t.path)].map(async (p) => (await readSafetensorsHeader(p)).headerSha256))
    base = { a, tunes, headerSha256, tensors: fx.tensors, limits: everything }
  })
  afterAll(() => rmSync(dir, { recursive: true, force: true }))
  const request = (i: number, change: (b: Buffer) => void = () => undefined): CombineVerifyRequest => {
    const { method, keep, drop, seed, metadata, result, saved } = fx.runs[i]
    const data = Buffer.from(saved, 'base64')
    change(data)
    writeFileSync(join(dir, `saved${i}`), data)
    return { ...base, saved: join(dir, `saved${i}`), method, keep, drop, seed, metadata, kinds: result.kinds, bytes: result.bytes }
  }

  it.each(fx.runs.map((r, i) => [i, r.method, r.method === 'ties' ? r.keep : r.drop] as const))('run %i (%s %s): every layer is the same', async (i) => {
    const layers = fx.tensors.filter((t) => t.from).length
    const seen: string[] = []
    const message = await verifyCombined(request(i), (done, total) => seen.push(`${done}/${total}`))
    expect(message).toBe(`Read back from the saved file and complete. The app computed ${layers} of ${layers} layers itself: the same, bit for bit. 2 copied tensors are the same as in the base model.`)
    expect([seen[0], seen.at(-1)]).toEqual([`0/${layers + 2}`, `${layers + 2}/${layers + 2}`])
    expect(new Set(fx.runs[i].result.kinds)).toEqual(new Set('csu-'))
  })

  it('holds all three types, also mixed within one layer', () => {
    expect(new Set(fx.tensors.filter((t) => t.from).map((t) => t.dtype))).toEqual(new Set(['BF16', 'F16', 'F32']))
    expect(fx.tensors.some((t) => t.from && numel(t) > 200)).toBe(true)
  })

  it('refuses one changed bit, other numbers, a wrong report and a changed source', async () => {
    const start = (b: Buffer): number => 8 + Number(b.readBigUInt64LE(0))
    await expect(verifyCombined(request(0, (b) => (b[start(b)] ^= 1)))).rejects.toThrow('got other values than the saved model holds, so the model was not kept')
    await expect(verifyCombined(request(0, (b) => (b[b.length - 1] ^= 1)))).rejects.toThrow('got other values')
    await expect(verifyCombined({ ...request(0), keep: 0.5 })).rejects.toThrow('got other values')
    await expect(verifyCombined({ ...request(2), seed: 1 })).rejects.toThrow('got other values')
    await expect(verifyCombined({ ...request(0), kinds: request(0).kinds.replace('s', 'c') })).rejects.toThrow('got other values')
    await expect(verifyCombined({ ...request(0), headerSha256: [base.headerSha256[0], 'x', ...base.headerSha256.slice(2)] })).rejects.toThrow('was changed while the merge ran')
    await expect(verifyCombined({ ...request(0), bytes: 5 })).rejects.toThrow('The saved model is not complete: its size is not what was written. It was not kept.')
  })
})

// A layer of a fine-tune that holds no numbers at all is no change for that fine-tune; some values that are not numbers in
// a fine-tune, or any in the base model, are never accepted (the script stops on them). In all three stored types.
describe('values that are not numbers', () => {
  // NaN, +infinity, -infinity, and 1, 2, 3 in each type.
  const TYPES: Array<[string, (v: number[]) => Stored, number[], [number, number, number]]> = [
    ['F32', (v) => stored(v), [NaN, Infinity, -Infinity], [1, 2, 3]],
    ['F16', (v) => codes('F16', v), [0x7e00, 0x7c00, 0xfc00], [0x3c00, 0x4000, 0x4200]],
    ['BF16', (v) => codes('BF16', v), [0x7fc0, 0x7f80, 0xff80], [0x3f80, 0x4000, 0x4040]]
  ]
  const w = (s: Stored, weight = 1): Stored & { weight: number } => ({ ...s, weight })

  it.each(TYPES)('%s: a fine-tune that holds no numbers in a layer is no change there, and is named', (_, enc, bad, [one, two, three]) => {
    const a = enc([one, one, one])
    const none = w(enc([bad[0], bad[1], bad[2]]))
    const moved = w(enc([two, one, three]))
    const other = w(enc([one, three, one]))
    // One other fine-tune changes it: taken whole from that one.
    expect(checkLayer(NAME, ties(1), a, [none, moved], enc([two, one, three]))).toEqual({ kind: 's', differsAt: null, empty: [0] })
    expect(checkLayer(NAME, ties(1), a, [moved, none], enc([two, one, three]))).toEqual({ kind: 's', differsAt: null, empty: [1] })
    expect(checkLayer(NAME, ties(1), a, [none, moved], enc([one, one, one]))).toEqual({ kind: 's', differsAt: 0, empty: [0] })
    // Two others change it: the same result as when the first one held the base model's own values.
    for (const r of [dare(0), ties(1), ties(0.5), dare(0.5, 3)]) {
      for (const saved of [enc([two, three, three]), enc([one, one, one])]) {
        const plain = checkLayer(NAME, r, a, [w(a), moved, other], saved)
        expect(plain.kind).toBe('c')
        expect(checkLayer(NAME, r, a, [none, moved, other], saved)).toEqual({ ...plain, empty: [0] })
      }
    }
    // dare(0) is the plain sum: 1 + (2 - 1) + (1 - 1) = 2, 1 + 0 + 2 = 3, 1 + 2 + 0 = 3.
    expect(checkLayer(NAME, dare(0), a, [none, moved, other], enc([two, three, three]))).toEqual({ kind: 'c', differsAt: null, empty: [0] })
    expect(checkLayer(NAME, dare(0), a, [none, moved, other], enc([two, three, two]))).toEqual({ kind: 'c', differsAt: 2, empty: [0] })
    // No fine-tune holds a number, or the others are the base model's own: the base model's bytes.
    expect(checkLayer(NAME, ties(1), a, [none, none], a)).toEqual({ kind: 'u', differsAt: null, empty: [0, 1] })
    expect(checkLayer(NAME, ties(1), a, [w(a), none], a)).toEqual({ kind: 'u', differsAt: null, empty: [1] })
    expect(checkLayer(NAME, ties(1), a, [w(a), none], enc([one, two, one]))).toEqual({ kind: 'u', differsAt: 1, empty: [1] })
    // A layer where every fine-tune holds numbers names none.
    expect(checkLayer(NAME, ties(1), a, [moved, w(a)], enc([two, one, three]))).toEqual({ kind: 's', differsAt: null })
  })

  it.each(TYPES)('%s: some values that are not numbers in a fine-tune are never accepted, whatever the file holds', (_, enc, bad, [one, two, three]) => {
    const a = enc([one, one, one])
    const moved = w(enc([two, one, three]))
    for (const b of bad) {
      expect(checkLayer(NAME, ties(1), a, [w(enc([one, b, two])), moved], enc([two, one, three])).differsAt).toBe(1)
      expect(checkLayer(NAME, ties(1), a, [moved, w(enc([two, one, b]))], enc([two, one, three])).differsAt).toBe(2)
      // a fine-tune with none and one with some: the second one is still refused
      expect(checkLayer(NAME, ties(1), a, [w(enc([bad[0], bad[1], bad[2]])), w(enc([b, one, three]))], enc([one, one, three])).differsAt).toBe(0)
    }
  })

  it.each(TYPES)('%s: a base model layer with values that are not numbers is never accepted, also when it holds none at all', (_, enc, bad, [one, two, three]) => {
    const moved = w(enc([two, one, three]))
    for (const b of bad) {
      expect(checkLayer(NAME, ties(1), enc([one, b, one]), [moved, moved], enc([two, b, three])).differsAt).toBe(1)
      const none = enc([b, b, b])
      expect(checkLayer(NAME, ties(1), none, [moved, moved], none).differsAt).toBe(0)
      expect(checkLayer(NAME, ties(1), none, [w(none), w(none)], none).differsAt).toBe(0)
    }
  })
})

// What combine_models.py wrote for files with layers that hold no numbers, in each type (tests/combine-golden.py --fixture):
// the app's check must accept them exactly with the script's own list of those layers.
describe("against the script's own output, with layers that hold no numbers", () => {
  interface Run extends CombineNumbers {
    metadata: Record<string, string>
    result: { bytes: number; kinds: string; nonFinite: Array<{ tune: number; layers: string[] }> }
    saved: string
  }
  interface Files {
    dtype: string
    weights: number[]
    tensors: PlanTensor[]
    a: string
    tunes: string[]
    runs: Run[]
  }
  const fx = JSON.parse(readFileSync(join(__dirname, 'fixtures/combine/non-finite-output.json'), 'utf8')) as { files: Files[] }
  const everything = { layers: 1000, layerValues: 1e9, totalValues: 1e9, copies: 10, copyBytes: 1e9 }
  let dir: string
  beforeAll(() => {
    dir = mkdtempSync(join(tmpdir(), 'combine-nf-'))
  })
  afterAll(() => rmSync(dir, { recursive: true, force: true }))
  const request = async (f: number, i: number): Promise<CombineVerifyRequest> => {
    const files = fx.files[f]
    const put = (name: string, data: string): string => {
      writeFileSync(join(dir, `${f}-${name}`), Buffer.from(data, 'base64'))
      return join(dir, `${f}-${name}`)
    }
    const a = put('a', files.a)
    const tunes = files.tunes.map((t, x) => ({ path: put(`t${x}`, t), weight: files.weights[x] }))
    const headerSha256 = await Promise.all([a, ...tunes.map((t) => t.path)].map(async (p) => (await readSafetensorsHeader(p)).headerSha256))
    const { method, keep, drop, seed, metadata, result, saved } = files.runs[i]
    return { a, tunes, headerSha256, tensors: files.tensors, saved: put(`saved${i}`, saved), method, keep, drop, seed, metadata, kinds: result.kinds, bytes: result.bytes, nonFinite: result.nonFinite }
  }
  const cases = fx.files.flatMap((f, x) => f.runs.map((r, i) => [f.dtype, r.method, x, i] as const))

  it('covers fp32, fp16 and bf16, each with layers no fine-tune, one or two fine-tunes hold numbers in', () => {
    expect(fx.files.map((f) => f.dtype)).toEqual(['F32', 'F16', 'BF16'])
    for (const f of fx.files) for (const r of f.runs) expect(r.result.nonFinite.map((n) => n.tune)).toEqual([1, 2, 3])
  })

  it.each(cases)('%s %s (%i, run %i): every layer is the same, with the script\'s list', async (_, __, f, i) => {
    const req = await request(f, i)
    const layers = req.tensors.filter((t) => t.from).length
    expect(await verifyCombined({ ...req, limits: everything })).toMatch(new RegExp(`^Read back from the saved file and complete\\. The app computed ${layers} of ${layers} layers itself`))
    // With the usual limits the layers named as holding no numbers are among those checked too.
    expect(await verifyCombined(req)).toMatch(/^Read back from the saved file and complete\./)
  })

  it.each(cases)('%s %s (%i, run %i): refuses a list that leaves out or adds a layer', async (_, __, f, i) => {
    const req = await request(f, i)
    const [first, ...rest] = req.nonFinite ?? []
    const fewer = [{ ...first, layers: first.layers.slice(1) }, ...rest]
    await expect(verifyCombined({ ...req, nonFinite: fewer, limits: everything })).rejects.toThrow('got other values')
    await expect(verifyCombined({ ...req, nonFinite: [], limits: everything })).rejects.toThrow('got other values')
    const more = (req.nonFinite ?? []).map((n) => (n.tune === 3 ? { ...n, layers: [...n.layers, 'fine.0.weight'] } : n))
    await expect(verifyCombined({ ...req, nonFinite: more, limits: everything })).rejects.toThrow('got other values')
  })
})
