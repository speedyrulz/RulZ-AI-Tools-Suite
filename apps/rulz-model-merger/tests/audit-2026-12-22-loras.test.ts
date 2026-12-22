// Audit 2026-12-22, LoRA merge: broken values in a shrink, the two U-Net namings of SDXL, and small factors saved as fp16.
import { describe, expect, it } from 'vitest'
import { checkLoraMerge, computeRankTable, describeMergeInput, mergeLoras, verifyMergedLora, type MergeInput } from '../src/main/loras/merge'
import type { SafetensorsHeader } from '../src/main/models/safetensors'
import { encodeValues, tensorValues } from '../src/main/models/tensors'
import type { LoraMergeRecipe } from '../src/shared/loraMerge'

type Dtype = 'F16' | 'F32'
interface Tensor {
  key: string
  dtype: string
  shape: number[]
  data: Buffer
}

function fileOf(tensors: Tensor[]): { header: SafetensorsHeader; data: Buffer } {
  const out: SafetensorsHeader['tensors'] = {}
  let off = 0
  for (const t of tensors) {
    out[t.key] = { dtype: t.dtype, shape: t.shape, offsets: [off, off + t.data.length] }
    off += t.data.length
  }
  return { header: { tensors: out, metadata: {}, headerBytes: 1, fileBytes: off, headerSha256: 'h' }, data: Buffer.concat(tensors.map((t) => t.data)) }
}

/** A LoRA with layers of 12 x 10; `edit` can change the down values of a layer before they are stored. */
function lora(
  name: string,
  bases: string[],
  o: { rank?: number; alpha?: number; upSize?: number; dtype?: Dtype; weight?: number; seed?: number; edit?: (base: string, down: Float64Array) => void } = {}
): MergeInput {
  const { rank = 4, alpha = rank, upSize = 1, dtype = 'F32', weight = 1, edit } = o
  let seed = o.seed ?? 1
  const values = (n: number, size: number): Float64Array =>
    Float64Array.from({ length: n }, () => {
      seed = (Math.imul(seed, 1103515245) + 12345) & 0x7fffffff
      return size * ((seed / 0x7fffffff) * 2 - 1)
    })
  const tensors: Tensor[] = []
  for (const base of bases) {
    const down = values(rank * 10, 1)
    edit?.(base, down)
    tensors.push(
      { key: `${base}.alpha`, dtype: 'F32', shape: [], data: encodeValues(Float64Array.of(alpha), 'F32') },
      { key: `${base}.lora_down.weight`, dtype, shape: [rank, 10], data: encodeValues(down, dtype) },
      { key: `${base}.lora_up.weight`, dtype, shape: [12, rank], data: encodeValues(values(12 * rank, upSize), dtype) }
    )
  }
  return { name, ...fileOf(tensors), weight }
}

const recipe = (over: Partial<LoraMergeRecipe>): LoraMergeRecipe => ({ inputs: [], mode: 'concat', rank: 64, dtype: 'source', outputName: 'm', ...over })
const opts = { appVersion: '0', inputHeaderSha256: [null, null] }
const check = (inputs: MergeInput[], mode: 'concat' | 'shrink' = 'concat') =>
  checkLoraMerge(inputs.map((i) => describeMergeInput(i.name, i.header, null)), inputs.map((i) => i.header), { mode, rank: 8, dtype: 'source' })

describe('a LoRA with a value that is not a finite number', () => {
  const bases = ['lora_unet_a', 'lora_unet_b', 'lora_unet_c']
  for (const [bad, dtype] of [[NaN, 'F32'], [Infinity, 'F16']] as Array<[number, Dtype]>) {
    const broken = (): MergeInput => lora('broken.safetensors', bases, { rank: 16, dtype, edit: (b, d) => void (b === 'lora_unet_b' && (d[3] = bad)) })

    it(`${bad}: a shrink stops and names the file and the layer`, async () => {
      for (const rank of [4, 16]) {
        await expect(mergeLoras([broken()], recipe({ mode: 'shrink', rank }), opts)).rejects.toThrow(/broken\.safetensors.*lora_unet_b.*not a finite number/)
      }
    })

    it(`${bad}: the rank table stops too, also for a layer below its smallest rank`, async () => {
      await expect(computeRankTable([broken()], 8)).rejects.toThrow(/broken\.safetensors.*lora_unet_b.*not a finite number/)
      const small = lora('small.safetensors', bases, { rank: 2, dtype, edit: (b, d) => void (b === 'lora_unet_b' && (d[3] = bad)) })
      await expect(computeRankTable([small], 8)).rejects.toThrow(/small\.safetensors.*lora_unet_b/)
    })
  }

  it('the check of a saved shrink never passes a difference that is not a number', async () => {
    const good = lora('x', bases, { rank: 16 })
    const r = await mergeLoras([good], recipe({ mode: 'shrink', rank: 4 }), opts)
    expect(verifyMergedLora(fileOf(r.tensors), [good], recipe({ mode: 'shrink', rank: 4 })).ok).toBe(true)
    const bad = lora('x', bases, { rank: 16, edit: (b, d) => void (b === 'lora_unet_b' && (d[3] = NaN)) })
    const v = verifyMergedLora(fileOf(r.tensors), [bad], recipe({ mode: 'shrink', rank: 4 }))
    expect(v.ok).toBe(false)
    expect(v.message).not.toContain('NaN')
  })
})

describe('the two U-Net namings of SDXL', () => {
  const te = ['lora_te1_text_model_encoder_layers_0_mlp_fc1', 'lora_te1_text_model_encoder_layers_1_mlp_fc1']
  const sgm = 'lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q'
  const diffusers = 'lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q'

  it('are refused together, whatever text encoder layers they share and in either order', () => {
    const a = lora('a.safetensors', [sgm, ...te])
    const b = lora('b.safetensors', [diffusers, ...te])
    for (const mode of ['concat', 'shrink'] as const) {
      expect(check([a, b], mode).problems).toEqual([expect.stringMatching(/^a\.safetensors and b\.safetensors use different layer names/)])
      expect(check([b, a], mode).problems).toHaveLength(1)
    }
    const mid = [lora('a', ['lora_unet_middle_block_1_proj_in', ...te]), lora('b', ['lora_unet_mid_block_attentions_0_proj_in', ...te])]
    expect(check(mid).problems).toHaveLength(1)
  })

  it('merge as before when both LoRAs use the same one', () => {
    for (const unet of [sgm, diffusers]) {
      expect(check([lora('a', [unet, ...te]), lora('b', [unet, ...te])]).problems).toEqual([])
    }
    const flux = ['lora_unet_double_blocks_0_img_attn_proj', 'lora_unet_single_blocks_0_linear1']
    expect(check([lora('a', flux), lora('b', flux)]).problems).toEqual([])
  })
})

describe('an exact merge saved as fp16', () => {
  const bases = ['lora_unet_a', 'lora_unet_b']

  it('keeps the digits of a small alpha, weight and up side', async () => {
    const o = { rank: 128, alpha: 1, upSize: 1e-3, dtype: 'F16' as const, weight: 0.1 }
    const inputs = [lora('a', bases, { ...o, seed: 3 }), lora('b', bases, { ...o, seed: 4 })]
    for (const dtype of ['source', 'fp16'] as const) {
      const r = await mergeLoras(inputs, recipe({ dtype }), opts)
      const v = verifyMergedLora(fileOf(r.tensors), inputs, recipe({ dtype }))
      expect(v.ok, v.message).toBe(true)
      expect(v.maxRelError).toBeLessThan(0.002)
      expect(r.tensors.every((t) => t.key.endsWith('.alpha') || t.dtype === 'F16')).toBe(true)
    }
  })

  it('leaves the factors of an ordinary LoRA as they are', async () => {
    const inputs = [lora('a', bases, { dtype: 'F16', upSize: 0.1, seed: 5 }), lora('b', bases, { dtype: 'F16', upSize: 0.1, seed: 6 })]
    const r = await mergeLoras(inputs, recipe({}), opts)
    const down = r.tensors.find((t) => t.key === 'lora_unet_a.lora_down.weight')!
    const own = inputs.map((i) => tensorValues(i.header, i.data, 'lora_unet_a.lora_down.weight'))
    expect(down.data.equals(encodeValues(Float64Array.from([...own[0], ...own[1]]), 'F16'))).toBe(true)
  })
})
