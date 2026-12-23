// Memory audit 2026-12-23, LoRA merge: the saved file is checked a tensor at a time instead of being read whole.
import { mkdtempSync, rmSync, statSync, truncateSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { mergeLoras, verifyMergedLora, type MergeInput } from '../src/main/loras/merge'
import { readSafetensorsHeader } from '../src/main/models/safetensors'
import { encodeValues, openTensorReader, readSafetensorsFile, tensorValues, writeSafetensors, type TensorToWrite } from '../src/main/models/tensors'
import type { LoraMergeRecipe } from '../src/shared/loraMerge'

let dir = ''
beforeAll(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-memory-loras-'))
})
afterAll(() => rmSync(dir, { recursive: true, force: true }))

const values = (n: number, seed: number): Float64Array => Float64Array.from({ length: n }, (_, i) => Math.sin(seed + i * 1.7) * 0.5)

function tensor(key: string, dtype: 'BF16' | 'F16' | 'F32' | 'F64', shape: number[], seed: number): TensorToWrite {
  const v = values(shape.reduce((a, b) => a * b, 1), seed)
  return { key, dtype, shape, data: dtype === 'F64' ? Buffer.from(v.slice().buffer) : encodeValues(v, dtype) }
}

describe('openTensorReader', () => {
  // The one byte of "pad" puts every tensor after it at an odd offset.
  const tensors = (): TensorToWrite[] => [
    { key: 'pad', dtype: 'U8', shape: [1], data: Buffer.from([1]) },
    tensor('bf16', 'BF16', [3, 5], 1),
    tensor('f16', 'F16', [7], 2),
    tensor('f32', 'F32', [4, 9], 3),
    tensor('f64', 'F64', [11], 4),
    tensor('big', 'F32', [100], 5),
    tensor('empty', 'F32', [0], 6)
  ]
  const keys = ['bf16', 'f16', 'f32', 'f64', 'big', 'bf16', 'empty', 'f32']

  it('gives the values readSafetensorsFile gives, with no more memory than the largest tensor read', async () => {
    const path = join(dir, 'a.safetensors')
    await writeSafetensors(path, tensors(), {})
    const whole = await readSafetensorsFile(path)
    expect(whole.header.tensors.f32.offsets[0] % 2).toBe(1)
    const reader = openTensorReader(path, await readSafetensorsHeader(path))
    let largest = 0
    try {
      for (const key of keys) {
        const s = reader.read(key)
        const [a, b] = whole.header.tensors[key].offsets
        largest = Math.max(largest, b - a)
        expect(s.header.tensors[key].offsets).toEqual([0, b - a])
        expect(s.data.length).toBe(b - a)
        expect(tensorValues(s.header, s.data, key)).toEqual(tensorValues(whole.header, whole.data, key))
        expect(s.data.buffer.byteLength).toBeLessThanOrEqual(largest)
      }
      const none = reader.read('nope')
      expect(() => tensorValues(none.header, none.data, 'nope')).toThrow('The file has no tensor "nope".')
    } finally {
      reader.close()
    }
  })

  it('says so when the file ends early', async () => {
    const path = join(dir, 'cut.safetensors')
    await writeSafetensors(path, tensors(), {})
    const header = await readSafetensorsHeader(path)
    truncateSync(path, statSync(path).size - 8)
    const reader = openTensorReader(path, header)
    try {
      expect(() => reader.read('big')).toThrow('The file ended before all of its tensor data was read.')
    } finally {
      reader.close()
    }
  })

  it('refuses a header whose tensors point outside the data', async () => {
    const path = join(dir, 'b.safetensors')
    await writeSafetensors(path, tensors(), {})
    const header = await readSafetensorsHeader(path)
    header.tensors.big.offsets = [0, header.fileBytes]
    expect(() => openTensorReader(path, header)).toThrow('Tensor "big" points outside the file\'s data.')
  })
})

describe('verifyMergedLora reading a tensor at a time', () => {
  const recipe: LoraMergeRecipe = { inputs: [], mode: 'concat', rank: 4, dtype: 'source', outputName: 'm' }

  async function input(name: string, seed: number): Promise<MergeInput> {
    const path = join(dir, `${name}.safetensors`)
    const specs: TensorToWrite[] = []
    for (let l = 0; l < 3; l++) {
      // Layers grow, so the reader's buffer has to grow too.
      const base = `lora_unet_l${l}`
      specs.push(
        tensor(`${base}.lora_down.weight`, 'BF16', [2, 9 + l * 4], seed + l),
        tensor(`${base}.lora_up.weight`, 'F32', [6, 2], seed + 10 + l),
        { key: `${base}.alpha`, dtype: 'F32', shape: [], data: encodeValues(Float64Array.of(2), 'F32') }
      )
    }
    await writeSafetensors(path, specs, {})
    return { name, weight: 0.8, ...(await readSafetensorsFile(path)) }
  }

  it('gives the same result as with the whole file, for a good and for a damaged file', async () => {
    const inputs = [await input('x', 1), await input('y', 50)]
    const merged = await mergeLoras(inputs, recipe, { appVersion: 't', inputHeaderSha256: ['a', 'b'] })
    const up = 'lora_unet_l1.lora_up.weight'
    const down = 'lora_unet_l2.lora_down.weight'
    const flipped = (t: TensorToWrite): TensorToWrite => {
      if (t.key !== up) return t
      const data = Buffer.from(t.data)
      data.writeFloatLE(data.readFloatLE(0) + 3, 0)
      return { ...t, data }
    }
    const withNan = (t: TensorToWrite): TensorToWrite => {
      if (t.key !== down) return t
      const data = Buffer.from(t.data)
      data.writeFloatLE(NaN, 0)
      return { ...t, data }
    }
    const cases = [
      { name: 'good', edit: (t: TensorToWrite) => t, message: /equals the weighted sum/ },
      { name: 'flipped', edit: flipped, message: /differs from the weighted sum/ },
      { name: 'nan', edit: withNan, message: /not a finite number \(lora_unet_l2/ }
    ]
    for (const c of cases) {
      const path = join(dir, `merged-${c.name}.safetensors`)
      await writeSafetensors(path, merged.tensors.map(c.edit), merged.metadata)
      const whole = await readSafetensorsFile(path)
      const want = verifyMergedLora(whole, inputs, recipe)
      const header = await readSafetensorsHeader(path)
      const reader = openTensorReader(path, header)
      try {
        const got = verifyMergedLora({ header, read: reader.read }, inputs, recipe)
        expect(got.message).toMatch(c.message)
        expect(got).toEqual(want)
      } finally {
        reader.close()
      }
    }
  })
})
