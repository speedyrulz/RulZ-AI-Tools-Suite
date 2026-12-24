import { describe, expect, it } from 'vitest'
import { COMBINED_BAKE_BLOCK, checkMerge, describeLoraFile, describeModelFile } from '../src/main/merge/inspect'
import { checkLoraMerge, describeMergeInput } from '../src/main/loras/merge'
import type { SafetensorsHeader, SafetensorsTensor } from '../src/main/models/safetensors'
import { formatInputKind } from '../src/renderer/src/lib/loraMerge'

type Shapes = Record<string, number[]>

function header(shapes: Shapes, metadata: Record<string, string> = {}): SafetensorsHeader {
  const t: Record<string, SafetensorsTensor> = {}
  for (const [k, shape] of Object.entries(shapes)) t[k] = { dtype: 'BF16', shape, offsets: [0, 0] }
  return { tensors: t, metadata, headerBytes: 10, fileBytes: 1000, headerSha256: 'x' }
}

/** Model A: layers.0..n-1 with proj.k weights, under the checkpoint prefix. */
function modelA(n = 4): SafetensorsHeader {
  const t: Shapes = {}
  for (let i = 0; i < n; i++) t[`model.diffusion_model.layers.${i}.proj.k.weight`] = [8, 8]
  return header(t)
}

const A = modelA(4)
const layer = (i: number, prefix = 'diffusion_model.'): string => `${prefix}layers.${i}.proj.k`

/** n layers of a plain OFT file: oft_blocks [blocks, b, b] (3-D), BOFT [m, blocks, b, b] (4-D), alpha, optional rescale. */
function oft(n: number, opts: { boft?: boolean; rescale?: boolean; alpha?: boolean; prefix?: string; b?: number } = {}): SafetensorsHeader {
  const b = opts.b ?? 4
  const t: Shapes = {}
  for (let i = 0; i < n; i++) {
    const base = layer(i, opts.prefix)
    t[`${base}.oft_blocks`] = opts.boft ? [2, 2, b, b] : [2, b, b]
    if (opts.alpha !== false) t[`${base}.alpha`] = []
    if (opts.rescale) t[`${base}.rescale`] = [8]
  }
  return header(t)
}

/** A combined file in layout 1 ("rz_") or 2 ("rz2_"): OFT, LoRA and (layout 2) LoKr parts on separate layers. */
function combined(layout: 1 | 2, parts: Array<'oft' | 'lora' | 'lokr'> = layout === 1 ? ['oft', 'lora'] : ['oft', 'lora', 'lokr'], inner = 'diffusion_model.'): SafetensorsHeader {
  const p = layout === 1 ? 'rz_' : 'rz2_'
  const t: Shapes = {}
  parts.forEach((part, i) => {
    const base = `${p}${part}.${layer(i, inner)}`
    if (part === 'oft') {
      t[`${base}.oft_blocks`] = [8, 32, 32]
      t[`${base}.alpha`] = []
    } else if (part === 'lora') {
      t[`${base}.lora_down.weight`] = [16, 64]
      t[`${base}.lora_up.weight`] = [64, 16]
      t[`${base}.alpha`] = []
    } else {
      t[`${base}.lokr_w1`] = [4, 4]
      t[`${base}.lokr_w2`] = [16, 16]
    }
  })
  return header(t, { rulztrainer_network: parts.join(''), rulztrainer_oftlora_layout: String(layout) })
}

const BAKE_BLOCKED = COMBINED_BAKE_BLOCK
const OFT_MERGE_REASON = 'OFT and BOFT are rotations and cannot be merged with LoRAs here. Bake the file into a model instead. Extract a LoRA can turn that into a LoRA, but it keeps only a small part of a rotation.'

describe('describeLoraFile: names ComfyUI changes', () => {
  it('a LoRA for "<x>_norm" fits a Flux-type file that stores "<x>_norm.scale"', () => {
    const t = { dtype: 'F32', shape: [8], offsets: [0, 0] as [number, number] }
    const file = (tensors: SafetensorsHeader['tensors']): SafetensorsHeader => ({ tensors, metadata: {}, headerBytes: 10, headerSha256: 'x', fileBytes: 1000 })
    const base = file({ 'single_blocks.0.norm.key_norm.scale': t, 'single_blocks.0.linear1.weight': t })
    const lora = file({ 'diffusion_model.single_blocks.0.norm.key_norm.diff': t, 'diffusion_model.single_blocks.0.other.diff': t })
    expect(describeLoraFile('l', lora, base, null)).toMatchObject({ modules: 2, match: 0.5 })
  })
})

describe('describeLoraFile: rarer forms ComfyUI also loads', () => {
  const t = { dtype: 'F32', shape: [8, 8], offsets: [0, 0] as [number, number] }
  const file = (tensors: SafetensorsHeader['tensors']): SafetensorsHeader => ({ tensors, metadata: {}, headerBytes: 10, headerSha256: 'x', fileBytes: 1000 })
  const base = file({ 'blocks.0.attn.weight': t, 'blocks.1.attn.weight': t })
  const x = 'diffusion_model.blocks.0.attn'

  it('a GLoRA file fits the model its layers are in, and not another one', () => {
    const glora = (m: string): SafetensorsHeader => file({ [`${m}.a1.weight`]: t, [`${m}.a2.weight`]: t, [`${m}.b1.weight`]: t, [`${m}.b2.weight`]: t, [`${m}.alpha`]: t })
    expect(describeLoraFile('g', glora(x), base, null)).toMatchObject({ format: 'GLoRA', modules: 1, match: 1 })
    expect(describeLoraFile('g', glora('diffusion_model.other.0'), base, null)).toMatchObject({ modules: 1, match: 0 })
  })

  it('a file that replaces whole weights', () => {
    expect(describeLoraFile('s', file({ [`${x}.set_weight`]: t }), base, null)).toMatchObject({ modules: 1, match: 1 })
  })
})

describe('describeLoraFile: OFT and BOFT', () => {
  it('reads a plain OFT file with its block size and fits it against A', () => {
    const d = describeLoraFile('o.safetensors', oft(4, { b: 32 }), A, null)
    expect(d).toMatchObject({ format: 'OFT', rank: null, blockSize: 32, blockedReason: null, keyStyle: 'comfy', modules: 4, match: 1, textEncoderModules: 0 })
    expect(describeLoraFile('o', oft(2), A, null).match).toBe(1)
    expect(describeLoraFile('o', oft(4, { prefix: 'diffusion_model.zzz.' }), A, null).match).toBe(0)
  })

  it('tells BOFT (4-D blocks) from OFT (3-D blocks), with the last dimension as block size', () => {
    expect(describeLoraFile('b', oft(2, { boft: true, b: 16 }), A, null)).toMatchObject({ format: 'BOFT', rank: null, blockSize: 16, modules: 2, match: 1 })
    expect(describeLoraFile('o', oft(2, { b: 16 }), A, null)).toMatchObject({ format: 'OFT', blockSize: 16 })
  })

  it('counts a layer once with or without rescale and alpha', () => {
    for (const o of [{ rescale: true }, { rescale: false }, { alpha: false }, { rescale: true, alpha: false }]) {
      const d = describeLoraFile('o', oft(3, o), A, null)
      expect(d, JSON.stringify(o)).toMatchObject({ format: 'OFT', modules: 3, blockSize: 4, match: 1 })
    }
  })

  it('fits kohya names and leaves diffusers names to ComfyUI', () => {
    const kohya = header({ 'lora_unet_layers_0_proj_k.oft_blocks': [2, 4, 4], 'lora_unet_layers_9_proj_k.oft_blocks': [2, 4, 4] })
    expect(describeLoraFile('k', kohya, A, null)).toMatchObject({ format: 'OFT', keyStyle: 'kohya', modules: 2, match: 0.5 })
    const diffusers = header({ 'transformer.transformer_blocks.0.attn.to_k.oft_blocks': [32, 128, 128], 'transformer.transformer_blocks.0.attn.to_k.alpha': [] })
    expect(describeLoraFile('d', diffusers, A, null)).toMatchObject({ format: 'OFT', keyStyle: 'diffusers', blockSize: 128, modules: 1, match: null })
  })

  it('calls a file with OFT and LoRA keys mixed, and still shows both numbers', () => {
    const h = header({
      [`${layer(0)}.oft_blocks`]: [2, 4, 4],
      [`${layer(1)}.lora_down.weight`]: [16, 64],
      [`${layer(1)}.lora_up.weight`]: [64, 16]
    })
    expect(describeLoraFile('m', h, A, null)).toMatchObject({ format: 'mixed', rank: 16, blockSize: 4, blockedReason: null })
  })

  it('leaves a plain LoRA and an unreadable file with no block size', () => {
    const lora = header({ [`${layer(0)}.lora_down.weight`]: [16, 64], [`${layer(0)}.lora_up.weight`]: [64, 16] })
    expect(describeLoraFile('l', lora, A, null)).toMatchObject({ format: 'LoRA', rank: 16, blockSize: null, blockedReason: null })
    expect(describeLoraFile('gone', null, A, 'nope')).toMatchObject({ readable: false, blockSize: null, blockedReason: null })
  })
})

describe('describeLoraFile: combined files', () => {
  it('names the parts present, in a fixed order, by key prefix', () => {
    expect(describeLoraFile('c2', combined(2), A, null)).toMatchObject({ format: 'Combined (OFT + LoRA + LoKr)', rank: null, blockSize: null, blockedReason: BAKE_BLOCKED })
    expect(describeLoraFile('c1', combined(1), A, null)).toMatchObject({ format: 'Combined (OFT + LoRA)', rank: null, blockSize: null, blockedReason: BAKE_BLOCKED })
    expect(describeLoraFile('x', combined(2, ['lokr', 'oft']), A, null).format).toBe('Combined (OFT + LoKr)')
    expect(describeLoraFile('x', combined(2, ['lora']), A, null).format).toBe('Combined (LoRA)')
  })

  it('decides by key prefix and not by metadata', () => {
    const h = combined(2)
    h.metadata = {}
    expect(describeLoraFile('c', h, A, null).format).toBe('Combined (OFT + LoRA + LoKr)')
    // a plain OFT file that carries the trainer metadata is still plain
    const plain = oft(2)
    plain.metadata = { rulztrainer_network: 'oftloralokr', rulztrainer_oftlora_layout: '2' }
    expect(describeLoraFile('p', plain, A, null)).toMatchObject({ format: 'OFT', blockedReason: null })
  })

  it('counts layers without the part prefix, also with diffusers names', () => {
    expect(describeLoraFile('c', combined(2), A, null)).toMatchObject({ keyStyle: 'comfy', modules: 3 })
    const real = header({
      'rz2_oft.transformer.transformer_blocks.10.attn.to_gate.oft_blocks': [192, 32, 32],
      'rz2_oft.transformer.transformer_blocks.10.attn.to_gate.alpha': [],
      'rz2_lora.transformer.transformer_blocks.10.attn.to_q.lora_down.weight': [16, 64],
      'rz2_lora.transformer.transformer_blocks.10.attn.to_q.lora_up.weight': [64, 16],
      'rz2_lokr.transformer.transformer_blocks.10.attn.to_k.lokr_w1': [4, 4],
      'rz2_lokr.transformer.transformer_blocks.10.attn.to_k.lokr_w2': [4, 4]
    })
    expect(describeLoraFile('real', real, A, null)).toMatchObject({ format: 'Combined (OFT + LoRA + LoKr)', keyStyle: 'diffusers', modules: 3, match: null })
  })
})

describe('Bake check', () => {
  const aSrc = { info: describeModelFile('a.safetensors', A), header: A }
  const bake = { kind: 'diffusion' as const, mode: 'bake' as const, a: aSrc, b: null, c: null, objectInfo: {}, ramFreeBytes: null }
  const lora = (name: string, h: SafetensorsHeader) => describeLoraFile(name, h, A, null)

  it('allows OFT and BOFT files that fit A', () => {
    for (const h of [oft(4), oft(4, { boft: true }), oft(4, { rescale: true })]) {
      const res = checkMerge({ ...bake, loras: [lora('x.safetensors', h)] })
      expect(res.problems).toEqual([])
      expect(res.warnings).toEqual([])
      expect(res.compatible).toBe(true)
    }
  })

  it('blocks an OFT file for another model and warns when it fits in part', () => {
    expect(checkMerge({ ...bake, loras: [lora('w.safetensors', oft(3, { prefix: 'diffusion_model.zzz.' }))] }).problems).toEqual([
      'w.safetensors does not fit model A: none of its 3 layers are in A. It is probably for another model type.'
    ])
    const half = checkMerge({ ...bake, loras: [lora('h.safetensors', oft(8))] })
    expect(half.problems).toEqual([])
    expect(half.warnings).toEqual(["h.safetensors fits only 50% of model A's layers; the rest is skipped."])
  })

  it('blocks a combined file whatever its layers are, with the reason', () => {
    for (const h of [combined(1), combined(2), combined(2, ['lora', 'lokr'])]) {
      const res = checkMerge({ ...bake, loras: [lora('c.safetensors', h)] })
      expect(res.problems).toEqual([`c.safetensors: ${BAKE_BLOCKED}`])
      expect(res.compatible).toBe(false)
    }
    expect(BAKE_BLOCKED).toBe(
      "This file holds several adapters in one (RulZ AI Trainer combined format). ComfyUI's own LoRA loader cannot read it; " +
        'load it with the RulZ OFT + LoRA + LoKr Loader node from ComfyUI-RulZnodes instead.'
    )
    // the other LoRAs of the bake are still checked
    const mixed = checkMerge({ ...bake, loras: [lora('c.safetensors', combined(2)), lora('o.safetensors', oft(4))] })
    expect(mixed.problems).toEqual([`c.safetensors: ${BAKE_BLOCKED}`])
  })
})

describe('LoRA merge check', () => {
  const cases: Array<[string, SafetensorsHeader, string, number | null]> = [
    ['OFT', oft(4), 'OFT', 4],
    ['OFT with rescale', oft(4, { rescale: true }), 'OFT', 4],
    ['BOFT', oft(4, { boft: true, b: 8 }), 'BOFT', 8],
    ['diffusers-named OFT', header({ 'transformer.transformer_blocks.0.attn.to_k.oft_blocks': [32, 128, 128], 'transformer.transformer_blocks.0.attn.to_k.alpha': [] }), 'OFT', 128],
    ['OFT mixed with LoRA keys', header({ [`${layer(0)}.oft_blocks`]: [2, 4, 4], [`${layer(1)}.lora_down.weight`]: [16, 64], [`${layer(1)}.lora_up.weight`]: [64, 16] }), 'mixed', 4]
  ]

  it.each(cases)('refuses %s with the reason and the later route', (_label, h, format, blockSize) => {
    const info = describeMergeInput('f.safetensors', h, null)
    expect(info).toMatchObject({ readable: true, supported: false, format, blockSize })
    expect(info.unsupportedReason).toBe(OFT_MERGE_REASON)
    const plain = describeMergeInput('p.safetensors', header({ [`${layer(0)}.lora_down.weight`]: [16, 64], [`${layer(0)}.lora_up.weight`]: [64, 16] }), null)
    for (const mode of ['concat', 'shrink'] as const) {
      const check = checkLoraMerge([info, plain], [h, null], { mode, rank: 8, dtype: 'source' })
      expect(check.problems).toContain(`f.safetensors: ${OFT_MERGE_REASON}`)
    }
    // one OFT file alone, shrinking: refused the same way
    expect(checkLoraMerge([info], [h], { mode: 'shrink', rank: 8, dtype: 'source' }).problems).toEqual([`f.safetensors: ${OFT_MERGE_REASON}`])
  })

  it('refuses combined files of both layouts', () => {
    for (const [h, parts] of [
      [combined(1), 'OFT + LoRA'],
      [combined(2), 'OFT + LoRA + LoKr']
    ] as const) {
      const info = describeMergeInput('c.safetensors', h, null)
      expect(info).toMatchObject({ supported: false, format: `Combined (${parts})` })
      expect(info.unsupportedReason).toBe(`It is a RulZ AI Trainer combined file (${parts}). ${OFT_MERGE_REASON}`)
    }
    // a combined file without OFT is refused too, without the rotation text
    const info = describeMergeInput('c.safetensors', combined(2, ['lora', 'lokr']), null)
    expect(info.supported).toBe(false)
    expect(info.unsupportedReason).toBe('It is a RulZ AI Trainer combined file (LoRA + LoKr), which cannot be merged; only plain LoRA layers (up and down weights) can be merged.')
  })

  it('shows a block size instead of a rank', () => {
    expect(formatInputKind('OFT', null, 32)).toBe('OFT block 32')
    expect(formatInputKind('BOFT', null, 8)).toBe('BOFT block 8')
    expect(formatInputKind('LoRA', { min: 16, max: 16 }, null)).toBe('LoRA r16')
    expect(formatInputKind('Combined (OFT + LoRA)', null, null)).toBe('Combined (OFT + LoRA)')
    expect(formatInputKind('unknown', null)).toBe('unknown')
  })
})
