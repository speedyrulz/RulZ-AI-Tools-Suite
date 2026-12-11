// M3 builder rules: modelKey of the base files only, image/mask params written as upload names, recipes without
// a prompt or a LoRA chain. Uses small inline recipes (the real edit recipe files live elsewhere).
import { describe, expect, it } from 'vitest'
import type { ApiGraph, JobSettings, LoraInfo, Recipe } from '@shared/types'
import { buildJob, jobInputRefs, modelKeyOf } from '../src/main/recipes/build'
import { recipe as realRecipe, recipes as realRecipes } from './recipes-helpers'

const none = (): LoraInfo | undefined => undefined
const SHA_A = 'a'.repeat(64)
const SHA_B = 'b'.repeat(64)
const REF_A = `input:${SHA_A}`
const REF_B = `input:${SHA_B}`

const MODELS = { diffusion: 'example_diffusion.safetensors', textEncoder: 'example_te.safetensors', vae: 'example_vae.safetensors' }

function t2i(): Recipe {
  const graph: ApiGraph = {
    '1': { class_type: 'UNETLoader', inputs: { unet_name: 'x' } },
    '2': { class_type: 'CLIPLoader', inputs: { clip_name: 'x' } },
    '3': { class_type: 'VAELoader', inputs: { vae_name: 'x' } },
    '4': { class_type: 'CLIPTextEncode', inputs: { text: '', clip: ['2', 0] } },
    '5': { class_type: 'KSampler', inputs: { seed: 0, model: ['1', 0], positive: ['4', 0] } },
    '9': { class_type: 'SaveImage', inputs: { filename_prefix: 'x', images: ['5', 0] } }
  }
  return {
    id: 'mini-t2i',
    version: 1,
    family: 'testfam',
    task: 'text-to-image',
    label: 'Mini',
    source: 'tests',
    graph,
    params: [
      { key: 'prompt', label: 'Prompt', kind: 'text', targets: [{ node: '4', input: 'text' }], default: '' },
      { key: 'seed', label: 'Seed', kind: 'seed', targets: [{ node: '5', input: 'seed' }], default: 0 }
    ],
    modelSlots: [
      { slot: 'diffusion', label: 'Diffusion', folder: 'diffusion_models', target: { node: '1', input: 'unet_name' } },
      { slot: 'textEncoder', label: 'Text encoder', folder: 'text_encoders', target: { node: '2', input: 'clip_name' } },
      { slot: 'vae', label: 'VAE', folder: 'vae', target: { node: '3', input: 'vae_name' } }
    ],
    variants: [{ id: 'turbo', label: 'Turbo', models: { ...MODELS }, defaults: {}, ramGiB: 10, vramMiB: 8000 }],
    loraChain: { from: ['1', 0], to: [{ node: '5', input: 'model' }] },
    output: { node: '9', input: 'filename_prefix', kind: 'image' },
    sizes: [[1024, 1024]],
    previewMethod: 'auto'
  } as Recipe
}

/** Inpaint on the same files: a picture, a mask (the same file may feed two nodes), and an upscale model slot. */
function inpaint(): Recipe {
  const r = t2i()
  r.id = 'mini-inpaint'
  r.task = 'inpaint'
  r.variants[0].id = 'edit' // another variant id on purpose: the key must not depend on it
  r.variants[0].models.upscale = '4x-UltraSharpV2.safetensors'
  r.graph['20'] = { class_type: 'LoadImage', inputs: { image: 'example.png' } }
  r.graph['21'] = { class_type: 'LoadImageMask', inputs: { image: 'example.png', channel: 'red' } }
  r.graph['22'] = { class_type: 'LoadImage', inputs: { image: 'example.png' } }
  r.graph['23'] = { class_type: 'UpscaleModelLoader', inputs: { model_name: 'x' } }
  r.modelSlots.push({ slot: 'upscale', label: 'Upscale model', folder: 'upscale_models', target: { node: '23', input: 'model_name' } })
  r.params.push(
    { key: 'image', label: 'Picture', kind: 'image', targets: [{ node: '20', input: 'image' }, { node: '22', input: 'image' }], default: '' },
    { key: 'mask', label: 'Mask', kind: 'mask', targets: [{ node: '21', input: 'image' }], default: '' }
  )
  return r
}

/** Plain upscale: no prompt, no base model, no LoRA chain (and no `from` at all). */
function upscaleModel(): Recipe {
  const graph: ApiGraph = {
    '1': { class_type: 'LoadImage', inputs: { image: 'example.png' } },
    '2': { class_type: 'UpscaleModelLoader', inputs: { model_name: 'x' } },
    '3': { class_type: 'ImageUpscaleWithModel', inputs: { upscale_model: ['2', 0], image: ['1', 0] } },
    '9': { class_type: 'SaveImage', inputs: { filename_prefix: 'x', images: ['3', 0] } }
  }
  return {
    id: 'mini-upscale-model',
    version: 1,
    family: 'upscale-model',
    task: 'upscale',
    label: 'Upscale',
    source: 'tests',
    graph,
    params: [{ key: 'image', label: 'Picture', kind: 'image', targets: [{ node: '1', input: 'image' }], default: '' }],
    modelSlots: [{ slot: 'upscale', label: 'Upscale model', folder: 'upscale_models', target: { node: '2', input: 'model_name' } }],
    variants: [{ id: 'default', label: 'Default', models: { upscale: '4x-UltraSharpV2.safetensors' }, defaults: {}, ramGiB: 1, vramMiB: 2000 }],
    loraChain: { to: [] } as unknown as Recipe['loraChain'],
    output: { node: '9', input: 'filename_prefix', kind: 'image' },
    sizes: [[1024, 1024]],
    previewMethod: 'none'
  } as Recipe
}

const settings = (r: Recipe, values: JobSettings['values'], over: Partial<JobSettings> = {}): JobSettings => ({
  recipeId: r.id,
  recipeVersion: 1,
  variantId: r.variants[0].id,
  values,
  models: {},
  loras: [],
  ...over
})

describe('build M3: modelKey', () => {
  it('t2i and an edit recipe on the same files give the same key (no recipe or variant id)', () => {
    const a = buildJob(t2i(), settings(t2i(), { prompt: 'p', seed: 1 }), 'j', none).modelKey
    const b = buildJob(inpaint(), settings(inpaint(), { prompt: 'p', seed: 1, image: REF_A, mask: REF_B }), 'j', none).modelKey
    expect(a).toBe('diffusion_models/example_diffusion.safetensors|text_encoders/example_te.safetensors|vae/example_vae.safetensors')
    expect(b).toBe(a)
  })

  it('LoRAs and upscale models do not change it; another base file does', () => {
    const r = inpaint()
    const s = settings(r, { prompt: 'p', seed: 1, image: REF_A, mask: REF_B })
    const k = buildJob(r, s, 'j', none).modelKey
    expect(buildJob(r, { ...s, loras: [{ file: 'example_lora.safetensors', strength: 1, triggers: [] }] }, 'j', none).modelKey).toBe(k)
    expect(buildJob(r, { ...s, models: { upscale: 'other_upscaler.safetensors' } }, 'j', none).modelKey).toBe(k)
    expect(buildJob(r, { ...s, models: { vae: 'other_vae.safetensors' } }, 'j', none).modelKey).not.toBe(k)
  })

  it('a recipe without a base model uses its upscale model file', () => {
    const r = upscaleModel()
    expect(buildJob(r, settings(r, { image: REF_A }), 'j', none).modelKey).toBe('upscale_models/4x-UltraSharpV2.safetensors')
    expect(modelKeyOf([{ folder: 'loras', file: 'l.safetensors' }])).toBe('')
  })
})

describe('build M3: image and mask params', () => {
  it('writes rulz-studio/<sha>.png into every LoadImage / LoadImageMask target and lists the refs once', () => {
    const r = inpaint()
    const b = buildJob(r, settings(r, { prompt: 'p', seed: 1, image: REF_A, mask: REF_B }), 'j', none)
    expect(b.graph['20'].inputs.image).toBe(`rulz-studio/${SHA_A}.png`)
    expect(b.graph['22'].inputs.image).toBe(`rulz-studio/${SHA_A}.png`)
    expect(b.graph['21'].inputs.image).toBe(`rulz-studio/${SHA_B}.png`)
    expect(b.graph['21'].inputs.channel).toBe('red')
    expect(b.inputs).toEqual([REF_A, REF_B])
    // the same file as picture and mask is uploaded once
    expect(buildJob(r, settings(r, { prompt: 'p', seed: 1, image: REF_A, mask: REF_A }), 'j', none).inputs).toEqual([REF_A])
  })

  it('text-to-image jobs list no inputs', () => {
    expect(buildJob(t2i(), settings(t2i(), { prompt: 'p', seed: 1 }), 'j', none).inputs).toEqual([])
  })

  it('a missing or empty picture leaves the literal and lists nothing (server check); required refuses it', () => {
    const r = inpaint()
    for (const v of [{}, { image: '', mask: '' }] as JobSettings['values'][]) {
      const s = settings(r, { prompt: 'p', seed: 1, ...v })
      const b = buildJob(r, s, 'j', none)
      expect(b.graph['20'].inputs.image).toBe('example.png')
      expect(b.graph['21'].inputs.image).toBe('example.png')
      expect(b.inputs).toEqual([])
      expect(jobInputRefs(r, s)).toEqual([])
      expect(() => jobInputRefs(r, s, { required: true })).toThrow(/Pick a picture to edit first/)
    }
    expect(() => jobInputRefs(r, settings(r, { image: REF_A }), { required: true })).toThrow(/Paint a mask first/)
    expect(buildJob(r, settings(r, { prompt: 'p', seed: 1, image: REF_A }), 'j', none).inputs).toEqual([REF_A])
  })

  it.each([
    ['a path instead of a ref', { image: 'pictures/a.png', mask: REF_B }, /Pick a picture to edit first/],
    ['upper-case hex', { image: `input:${'A'.repeat(64)}`, mask: REF_B }, /Pick a picture to edit first/],
    ['a traversal name', { image: REF_A, mask: '../../x.png' }, /Paint a mask first/],
    ['a number', { image: 5, mask: REF_B }, /Pick a picture to edit first/]
  ])('refuses %s', (_n, v, re) => {
    const r = inpaint()
    const s = settings(r, { prompt: 'p', seed: 1, ...(v as JobSettings['values']) })
    expect(() => buildJob(r, s, 'j', none)).toThrow(re)
    expect(() => jobInputRefs(r, s)).toThrow(re)
    expect(() => jobInputRefs(r, s, { required: true })).toThrow(re)
  })

  it('jobInputRefs gives the same refs as the build, and none for a hidden param', () => {
    const r = inpaint()
    const s = settings(r, { prompt: 'p', seed: 1, image: REF_A, mask: REF_B })
    expect(jobInputRefs(r, s)).toEqual([REF_A, REF_B])
    r.variants[0].hide = ['mask']
    const { mask: _m, ...rest } = s.values
    expect(jobInputRefs(r, { ...s, values: rest })).toEqual([REF_A])
  })
})

describe('build M3: recipes without a prompt or a LoRA chain', () => {
  it('plain upscale: sentPrompt is empty, no LoRA chain is read', () => {
    const r = upscaleModel()
    const b = buildJob(r, settings(r, { image: REF_A }), 'j', none)
    expect(b.sentPrompt).toBe('')
    expect(b.graph['1'].inputs.image).toBe(`rulz-studio/${SHA_A}.png`)
    expect(b.graph['9'].inputs.filename_prefix).toBe('RulZ Studio/j')
    expect(b.models).toEqual([{ folder: 'upscale_models', file: '4x-UltraSharpV2.safetensors' }])
    expect(Object.keys(b.graph).sort()).toEqual(['1', '2', '3', '9'])
  })

  it('a recipe with an empty chain refuses LoRAs', () => {
    const r = upscaleModel()
    const s = settings(r, { image: REF_A }, { loras: [{ file: 'example_lora.safetensors', strength: 1, triggers: ['x'] }] })
    expect(() => buildJob(r, s, 'j', none)).toThrow('This recipe takes no LoRAs')
  })

  it('an edit recipe with a prompt still gets the trigger words and the LoRA chain', () => {
    const r = inpaint()
    const s = settings(r, { prompt: 'a cat', seed: 1, image: REF_A, mask: REF_B }, {
      loras: [{ file: 'example_lora.safetensors', strength: 0.5, triggers: ['exmpl'] }]
    })
    const b = buildJob(r, s, 'j', none)
    expect(b.sentPrompt).toBe('exmpl, a cat')
    expect(b.graph['5'].inputs.model).toEqual(['studio_lora_1', 0])
  })
})

describe('build M3: the real recipe files', () => {
  it('every recipe builds with no values and no LoRAs (the server check in models.ts does this)', () => {
    const all = realRecipes.list()
    expect(all.length).toBeGreaterThanOrEqual(19)
    for (const r of all) {
      const b = realRecipes.build({ recipeId: r.id, recipeVersion: r.version, variantId: r.variants[0].id, values: {}, models: {}, loras: [] }, 'probe', none)
      expect(b.inputs, r.id).toEqual([])
      expect(b.modelKey, r.id).not.toBe('')
    }
  })

  it('krea2 i2i and t2i share the modelKey; upscale-model keys on its upscale file and has no prompt', () => {
    const probe = (id: string, values: JobSettings['values'] = {}) => {
      const r = realRecipe(id)
      return realRecipes.build({ recipeId: id, recipeVersion: r.version, variantId: r.variants[0].id, values, models: {}, loras: [] }, 'j', none)
    }
    expect(probe('krea2-turbo-i2i', { image: REF_A }).modelKey).toBe(probe('krea2-turbo-t2i').modelKey)
    const i2i = probe('krea2-turbo-i2i', { image: REF_A })
    expect(i2i.inputs).toEqual([REF_A])
    expect(JSON.stringify(i2i.graph)).toContain(`rulz-studio/${SHA_A}.png`)
    const up = probe('upscale-model', { image: REF_A })
    expect(up.sentPrompt).toBe('')
    expect(up.modelKey).toMatch(/^upscale_models\/[^|]+$/)
    expect(up.inputs).toEqual([REF_A])
    const inp = probe('qwen21-turbo-inpaint', { image: REF_A, mask: REF_B })
    expect(inp.inputs).toEqual([REF_A, REF_B])
  })

  it('MiniMax i2i writes width and height to every target', () => {
    const r = realRecipe('minimax-h3-image-i2i')
    const w = r.params.find((p) => p.key === 'width')!
    const b = realRecipes.build({ recipeId: r.id, recipeVersion: r.version, variantId: r.variants[0].id, values: { image: REF_A, width: 1024 }, models: {}, loras: [] }, 'j', none)
    expect(w.targets.length).toBeGreaterThanOrEqual(2)
    for (const t of w.targets) expect(b.graph[t.node].inputs[t.input]).toBe(1024)
  })
})
