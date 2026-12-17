// M4: the MiniMax H3 video recipes: they load, validate, build exactly the job that rendered in the live test of
// 2026-12-11, and the video-only rules of the recipe checks hold.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import type { ApiGraph, Recipe } from '@shared/types'
import { validateRecipe } from '../src/main/recipes'
import { getInputSpecs, parseSpec } from '../src/main/recipes/objectInfo'
import { jobInputRefs } from '../src/main/recipes/build'
import { RECIPES_DIR, EXAMPLE_REF, VIDEO_IDS, goldenSettings, loraInfoFor, modelListsFromFixture, objectInfo, recipe, recipes } from './recipes-helpers'

const clone = <T>(x: T): T => JSON.parse(JSON.stringify(x)) as T
const raw = (id: string): Recipe => JSON.parse(readFileSync(join(RECIPES_DIR, `${id}.json`), 'utf8')) as Recipe
const T2V = 'minimax-h3-video-t2v'
const R2V = 'minimax-h3-video-r2v'
const EXT = 'minimax-h3-video-extend'

/** The probe job as it was sent and rendered (271 s and 231 s on the RTX 5060 Ti), in the order of its notes. */
function probeJob(ref: boolean): ApiGraph {
  const g: ApiGraph = {
    '1': { class_type: 'UNETLoader', inputs: { unet_name: 'minimax_h3_ref2va_pruned_int8_convrot.safetensors', weight_dtype: 'default' } },
    '2': { class_type: 'CLIPLoader', inputs: { clip_name: 'qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors', type: 'minimax', device: 'default' } },
    '3': { class_type: 'VAELoader', inputs: { vae_name: 'minimax_h3_sol_vae_int8_convrot.safetensors' } },
    '4': { class_type: 'VAELoader', inputs: { vae_name: 'minimax_h3_audio_vae_fp32.safetensors' } },
    '5': { class_type: 'WASPikaH3FlexLoRA', inputs: { model: ['1', 0], lora_name: 'h3video/pika_h3_flex_ref2va_v1_bf16.safetensors', strength: 1, mode: 'bypass', adaln_fp32: true } },
    '7': { class_type: 'WASPikaH3FlexSampling', inputs: { knots: '1000, 750, 500, 250, 100, 40, 0' } },
    '8': { class_type: 'RandomNoise', inputs: { noise_seed: 42 } },
    '9': {
      class_type: 'MiniMaxH3ReferenceToVideo',
      inputs: { clip: ['2', 0], vae: ['3', 0], audio_vae: ['4', 0], prompt: 'a gull over a grey sea', width: 1024, height: 1024, length: 124, ref_image_size: 'match' }
    },
    '10': { class_type: 'BasicGuider', inputs: { model: ['5', 0], conditioning: ['9', 0] } },
    '11': { class_type: 'SamplerCustomAdvanced', inputs: { noise: ['8', 0], guider: ['10', 0], sampler: ['7', 0], sigmas: ['7', 1], latent_image: ['9', 1] } },
    '12': { class_type: 'VAEDecode', inputs: { samples: ['11', 0], vae: ['3', 0] } },
    '13': { class_type: 'VAEDecodeAudio', inputs: { samples: ['11', 0], vae: ['4', 0] } },
    '14': { class_type: 'CreateVideo', inputs: { images: ['12', 0], audio: ['13', 0], fps: 24 } },
    '15': { class_type: 'SaveVideo', inputs: { video: ['14', 0], filename_prefix: 'RulZ Studio/job-1', format: 'auto', codec: 'auto' } }
  }
  if (ref) {
    g['20'] = { class_type: 'LoadImage', inputs: { image: `rulz-studio/${'b'.repeat(64)}.png` } }
    g['9'].inputs['ref_images.ref_image_0'] = ['20', 0]
  }
  return g
}

const noMeta = (g: ApiGraph): ApiGraph => Object.fromEntries(Object.entries(g).map(([k, n]) => [k, { class_type: n.class_type, inputs: n.inputs }]))

describe('the video recipes: files and validation', () => {
  it('all load, validate and are listed with the family minimax-h3-video', () => {
    for (const id of VIDEO_IDS) {
      expect(validateRecipe(raw(id), id)).toEqual([])
      expect(recipe(id).family).toBe('minimax-h3-video')
      expect(recipe(id).output).toEqual({ node: '15', input: 'filename_prefix', kind: 'video' })
    }
    expect(recipe(T2V).task).toBe('text-to-video')
    expect(recipe(T2V).label).toBe('MiniMax H3 video (text to video)')
    expect(recipe(R2V).task).toBe('reference-to-video')
    expect(recipe(R2V).label).toBe('MiniMax H3 video (reference picture)')
    expect(recipe(EXT).task).toBe('extend-video')
    expect(recipes.list().filter((r) => r.output.kind === 'video').map((r) => r.id).sort()).toEqual([EXT, R2V, T2V])
  })

  it('builds exactly the probe job, for both modes', () => {
    for (const ref of [false, true]) {
      const id = ref ? R2V : T2V
      const settings = goldenSettings(recipe(id), 'plain')
      settings.values = { ...settings.values, prompt: 'a gull over a grey sea', seed: 42, ...(ref ? { image: EXAMPLE_REF } : {}) }
      const built = recipes.build(settings, 'job-1', loraInfoFor('plain'))
      expect(noMeta(built.graph)).toEqual(probeJob(ref))
      expect(built.inputs).toEqual(ref ? [EXAMPLE_REF] : [])
    }
  })

  it('the picture mode has exactly one reference picture param; the text mode has none', () => {
    expect(recipe(R2V).params.filter((p) => p.key === 'image').map((p) => p.label)).toEqual(['Reference picture'])
    expect(recipe(T2V).params.some((p) => p.key === 'image')).toBe(false)
    expect(recipe(R2V).params.map((p) => p.key).sort()).toEqual(['height', 'image', 'knots', 'length', 'prompt', 'seed', 'width'])
    expect(recipe(T2V).params.map((p) => p.key).sort()).toEqual(['height', 'knots', 'length', 'prompt', 'seed', 'width'])
  })

  it('length is a whole number of 17 k + 5 frames from 22 to 362 (default 124); knots are advanced text', () => {
    const p = recipe(T2V).params.find((x) => x.key === 'length')!
    expect([p.kind, p.default, p.min, p.max, p.step]).toEqual(['int', 124, 22, 362, 17])
    expect((p.default as number - p.min!) % p.step!).toBe(0)
    expect((p.max! - p.min!) % p.step!).toBe(0)
    const k = recipe(T2V).params.find((x) => x.key === 'knots')!
    expect([k.kind, k.advanced, k.default, k.targets]).toEqual(['text', true, '1000, 750, 500, 250, 100, 40, 0', [{ node: '7', input: 'knots' }]])
  })

  it('refuses a length that is not 17 k + 5 frames, in the builder too', () => {
    const settings = goldenSettings(recipe(T2V), 'plain')
    for (const bad of [23, 85, 123, 21]) {
      settings.values = { ...settings.values, length: bad }
      expect(() => recipes.build(settings, 'job-1', loraInfoFor('plain'))).toThrow(/length/i)
    }
    for (const ok of [22, 90, 124, 362]) {
      settings.values = { ...settings.values, length: ok }
      expect(() => recipes.build(settings, 'job-1', loraInfoFor('plain'))).not.toThrow()
    }
  })

  it('the sizes are multiples of 32, the first is 1024x1024, and the preview method is auto', () => {
    for (const id of VIDEO_IDS) {
      const r = recipe(id)
      expect(r.sizes).toEqual([[1024, 1024], [1344, 768], [768, 1344], [1152, 896], [896, 1152]])
      for (const [w, h] of r.sizes) expect([w % 32, h % 32]).toEqual([0, 0])
      expect(r.previewMethod).toBe('auto')
      expect(r.untested).toBe(false)
    }
  })

  it('the one variant needs an RTX 50 card and 40 GiB, with the model files of the probe', () => {
    for (const id of VIDEO_IDS) {
      const v = recipe(id).variants
      expect(v).toHaveLength(1)
      expect(v[0].requiresRtx50).toBe(true)
      expect(v[0].ramGiB).toBe(40)
      expect(v[0].models).toEqual({
        diffusion: 'minimax_h3_ref2va_pruned_int8_convrot.safetensors',
        textEncoder: 'qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors',
        vae: 'minimax_h3_sol_vae_int8_convrot.safetensors',
        audioVae: 'minimax_h3_audio_vae_fp32.safetensors',
        adapter: 'h3video/pika_h3_flex_ref2va_v1_bf16.safetensors'
      })
    }
    const slots = recipe(T2V).modelSlots
    expect(slots.map((s) => [s.slot, s.folder, s.filter])).toEqual([
      ['diffusion', 'diffusion_models', '^minimax_h3_ref2va'],
      ['textEncoder', 'text_encoders', '^qwen3vl_32b_minimax_h3'],
      ['vae', 'vae', '^minimax_h3_(sol|video)_vae'],
      ['audioVae', 'vae', '^minimax_h3_audio_vae'],
      ['adapter', 'loras', 'pika_h3_flex_ref2va']
    ])
    // the user's LoRAs go in front of the adapter
    expect(recipe(T2V).loraChain).toEqual({ from: ['1', 0], to: [{ node: '5', input: 'model' }] })
  })

  it('the adapter does not decide which base models are loaded (it is a LoRA-folder file)', () => {
    const built = recipes.build(goldenSettings(recipe(T2V), 'plain'), 'job-1', loraInfoFor('plain'))
    expect(built.models).toContainEqual({ folder: 'loras', file: 'h3video/pika_h3_flex_ref2va_v1_bf16.safetensors' })
    expect(built.modelKey).not.toContain('pika')
    expect(built.modelKey.split('|')).toHaveLength(4)
  })

  it('a user LoRA is chained between the model loader and the adapter', () => {
    const built = recipes.build(goldenSettings(recipe(T2V), 'loras'), 'job-1', loraInfoFor('loras'))
    expect(built.graph['5'].inputs.model).toEqual(['studio_lora_2', 0])
    expect(built.graph.studio_lora_1.inputs.model).toEqual(['1', 0])
  })

  it('the reference mode refuses a job without a picture, with a plain message', () => {
    const r = recipe(R2V)
    const s = goldenSettings(r, 'plain')
    s.values = { ...s.values, image: '' }
    expect(() => jobInputRefs(r, s, { required: true })).toThrow('Pick a reference picture first')
    expect(() => jobInputRefs(r, { ...s, values: { ...s.values, image: 'not a ref' } })).toThrow('Pick a reference picture first')
  })

  it('a length outside the recipe limits is refused when the job is built', () => {
    const s = goldenSettings(recipe(T2V), 'plain')
    s.values = { ...s.values, length: 400 }
    expect(() => recipes.build(s, 'job-1', () => undefined)).toThrow(/above the maximum 362/)
    s.values = { ...s.values, length: 5 }
    expect(() => recipes.build(s, 'job-1', () => undefined)).toThrow(/below the minimum 22/)
  })
})

describe('the video rules of the recipe checks', () => {
  const mutate = (id: string, f: (r: Recipe) => void): string => {
    const r = clone(raw(id))
    f(r)
    return validateRecipe(r, id).join('; ')
  }
  it('a video recipe needs output kind video, and an image recipe may not have it', () => {
    expect(mutate(T2V, (r) => { r.output.kind = 'image' })).toMatch(/needs output kind video/)
    const krea = clone(raw('krea2-turbo-t2i'))
    krea.output.kind = 'video'
    expect(validateRecipe(krea, 'krea2-turbo-t2i').join('; ')).toMatch(/only for the video tasks/)
  })
  it('a text-to-video recipe has no image or mask; a reference-to-video recipe has exactly one image and no mask', () => {
    expect(mutate(T2V, (r) => { r.params.push({ ...raw(R2V).params[0] }) })).toMatch(/text-to-video recipe has no image or mask param/)
    expect(mutate(R2V, (r) => { r.params = r.params.filter((p) => p.key !== 'image') })).toMatch(/needs exactly one image param/)
    expect(mutate(R2V, (r) => { r.params.push({ key: 'mask', label: 'Mask', kind: 'mask', targets: [{ node: '20', input: 'image' }], default: '' }) })).toMatch(/no mask param/)
  })
  it('the image target must be a LoadImage node', () => {
    expect(mutate(R2V, (r) => { r.params[0].targets = [{ node: '9', input: 'prompt' }] })).toMatch(/must be the image input of a LoadImage node/)
  })
  it('knows the new param keys and refuses a bad requiresRtx50', () => {
    expect(mutate(T2V, (r) => { (r.params[0] as { key: string }).key = 'duration' })).toMatch(/unknown/)
    expect(mutate(T2V, (r) => { (r.variants[0] as { requiresRtx50: unknown }).requiresRtx50 = 'yes' })).toMatch(/requiresRtx50 must be true or false/)
  })
  it('the adapter file must match its filter', () => {
    expect(mutate(T2V, (r) => { r.variants[0].models.adapter = 'other_adapter.safetensors' })).toMatch(/does not match the adapter filter/)
  })
})

describe('the server check understands the Pika adapter list', () => {
  it('reads COMBO,STRING as a combo with its options', () => {
    const spec = getInputSpecs(objectInfo, 'WASPikaH3FlexLoRA')!.lora_name
    expect(spec.type).toBe('COMBO')
    expect(spec.options).toContain('h3video/pika_h3_flex_ref2va_v1_bf16.safetensors')
    expect(parseSpec(['COMBO,STRING', { widgetType: 'COMBO', options: ['a'] }], true)?.type).toBe('COMBO')
    expect(parseSpec(['STRING', { multiline: true }], true)?.type).toBe('STRING')
  })
  it('a server without the adapter file reports it missing; with it, the job passes', () => {
    const built = recipes.build(goldenSettings(recipe(T2V), 'plain'), 'job-1', loraInfoFor('plain'))
    const lists = modelListsFromFixture()
    expect(recipes.check(built.graph, objectInfo, lists, 's').ok).toBe(true)
    const without = { ...lists, loras: lists.loras.filter((f) => !f.includes('pika')) }
    const res = recipes.check(built.graph, objectInfo, without, 's')
    expect(res.ok).toBe(false)
    expect(res.missingModels).toContainEqual({ folder: 'loras', file: 'h3video/pika_h3_flex_ref2va_v1_bf16.safetensors' })
  })
  it('a server without the WAS nodes reports them missing', () => {
    const built = recipes.build(goldenSettings(recipe(T2V), 'plain'), 'job-1', loraInfoFor('plain'))
    const info = { ...objectInfo }
    delete info.WASPikaH3FlexLoRA
    delete info.WASPikaH3FlexSampling
    expect(recipes.check(built.graph, info, modelListsFromFixture(), 's').missingNodes.sort()).toEqual(['WASPikaH3FlexLoRA', 'WASPikaH3FlexSampling'])
  })
})
