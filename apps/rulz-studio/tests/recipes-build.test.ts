import { describe, expect, it } from 'vitest'
import type { JobSettings, Recipe } from '@shared/types'
import { MAX_SEED } from '@shared/types'
import { buildJob, sentPromptFor } from '../src/main/recipes'
import { EXAMPLE_COMBINED, EXAMPLE_LORA, goldenSettings, info, loraInfoFor, recipe, recipes } from './recipes-helpers'

const none = (): undefined => undefined
const krea = recipe('krea2-turbo-t2i')
const base = (): JobSettings => goldenSettings(krea, 'plain')
const build = (s: JobSettings, load = loraInfoFor('plain')) => recipes.build(s, 'job-x', load)
const withValues = (v: JobSettings['values']): JobSettings => ({ ...base(), values: { ...base().values, ...v } })

describe('build: merging values', () => {
  it('uses recipe default < variant default < the user value, and writes every target', () => {
    const r = JSON.parse(JSON.stringify(krea)) as Recipe
    r.params.find((p) => p.key === 'steps')!.default = 20 // recipe default
    r.params.find((p) => p.key === 'seed')!.targets.push({ node: '30:5', input: 'batch_size' }) // second target
    const s = withValues({})
    expect(buildJob(r, s, 'j', none).graph['30:3'].inputs.steps).toBe(8) // variant default wins over the recipe's 20
    expect(buildJob(r, withValues({ steps: 14 }), 'j', none).graph['30:3'].inputs.steps).toBe(14) // user wins
    const g = buildJob(r, withValues({ seed: 7 }), 'j', none).graph
    expect(g['30:3'].inputs.seed).toBe(7)
    expect(g['30:5'].inputs.batch_size).toBe(7)
  })

  it('does not change the recipe it was given, and the built graph does not share objects with it', () => {
    const before = JSON.stringify(krea.graph)
    const g = build(base()).graph
    expect(JSON.stringify(krea.graph)).toBe(before)
    g['30:3'].inputs.seed = 1
    expect(JSON.stringify(krea.graph)).toBe(before)
  })

  it('uses a model file from settings.models over the variant default', () => {
    const s = { ...base(), models: { diffusion: 'krea2/other_turbo.safetensors' } }
    const b = build(s)
    expect(b.graph['30:10'].inputs.unet_name).toBe('krea2/other_turbo.safetensors')
    expect(b.models[0]).toEqual({ folder: 'diffusion_models', file: 'krea2/other_turbo.safetensors' })
  })

  it('leaves a hidden param alone', () => {
    const r = JSON.parse(JSON.stringify(krea)) as Recipe
    r.variants[0].hide = ['guidance']
    const g = buildJob(r, withValues({ guidance: 9 }), 'j', none).graph
    expect(g['30:3'].inputs.cfg).toBe(1)
  })

  it('modelKey is the recipe, variant and the sorted base model files, and ignores LoRAs', () => {
    const a = build(base()).modelKey
    expect(a).toBe(
      'krea2-turbo-t2i|turbo|diffusion_models/krea2/krea2_turbo_int8_convrot.safetensors|' +
        'text_encoders/qwen3_vl_4b_instruct_nvfp4.safetensors|vae/qwen_image_vae.safetensors'
    )
    const withLora = { ...base(), loras: [{ file: EXAMPLE_LORA, strength: 1, triggers: [] }] }
    expect(build(withLora).modelKey).toBe(a)
    expect(build({ ...base(), models: { vae: 'a.safetensors' } }).modelKey).not.toBe(a)
  })

  it('lists every model file the job loads, LoRAs last with folder loras', () => {
    const s = { ...base(), loras: [{ file: EXAMPLE_LORA, strength: 1, triggers: [] }] }
    expect(build(s).models.map((m) => m.folder)).toEqual(['diffusion_models', 'text_encoders', 'vae', 'loras'])
  })
})

describe('build: LoRA chain', () => {
  it('chains plain LoRAs from the model loader and points every chain target at the last loader', () => {
    const s = goldenSettings(krea, 'loras')
    const g = recipes.build(s, 'j', loraInfoFor('loras')).graph
    expect(g.studio_lora_1.inputs).toMatchObject({ model: ['30:10', 0], lora_name: EXAMPLE_LORA, strength_model: 0.8 })
    expect(g.studio_lora_1.class_type).toBe('LoraLoaderModelOnly')
    expect(g.studio_lora_2.inputs).toMatchObject({ model: ['studio_lora_1', 0], lora_name: EXAMPLE_COMBINED, strength_model: 0.5 })
    expect(g['30:3'].inputs.model).toEqual(['studio_lora_2', 0])
  })

  it('uses the RulZnodes loader for a combined file, and puts it first in the chain', () => {
    const g = recipes.build(goldenSettings(krea, 'combined'), 'j', loraInfoFor('combined')).graph
    // picks were [plain, combined]; the combined loader comes first so its OFT part rotates the base model
    expect(g.studio_lora_1.class_type).toBe('RulZOFTLoRALoader')
    expect(g.studio_lora_1.inputs).toEqual({
      model: ['30:10', 0], lora_name: EXAMPLE_COMBINED, strength_oft: 0.65, strength_lora: 0.65, strength_lokr: 0.65
    })
    expect(g.studio_lora_2.class_type).toBe('LoraLoaderModelOnly')
    expect(g.studio_lora_2.inputs.model).toEqual(['studio_lora_1', 0])
    expect(g['30:3'].inputs.model).toEqual(['studio_lora_2', 0])
  })

  it('treats a LoRA the catalog does not know as a plain LoRA', () => {
    const s = { ...base(), loras: [{ file: 'unknown.safetensors', strength: -0.5, triggers: [] }] }
    const g = build(s, none).graph
    expect(g.studio_lora_1.inputs.strength_model).toBe(-0.5)
  })

  it('without LoRAs leaves the chain inputs as in the recipe', () => {
    expect(build(base()).graph['30:3'].inputs.model).toEqual(['30:10', 0])
  })

  it('Qwen: the chain feeds the cache node, not the sampler', () => {
    const q = recipe('qwen21-t2i')
    const g = recipes.build(goldenSettings(q, 'loras'), 'j', loraInfoFor('loras')).graph
    expect(g['459:480'].inputs.model).toEqual(['studio_lora_2', 0])
    expect(g['459:458'].inputs.model).toEqual(['459:480', 0])
  })
})

describe('build: trigger words', () => {
  it('puts the triggers of all LoRAs first, de-duplicated and without words the prompt already has', () => {
    const b = recipes.build(goldenSettings(krea, 'loras'), 'j', loraInfoFor('loras'))
    expect(b.sentPrompt).toBe('exmpl, Example Style, blue tint, a red bicycle leaning on a brick wall')
    expect(b.graph['30:6'].inputs.text).toBe(b.sentPrompt)
  })

  it('has no leading separator without triggers, and no trailing one with an empty prompt', () => {
    expect(sentPromptFor('a cat', [[], []])).toBe('a cat')
    expect(sentPromptFor('a cat', [['  '], ['']])).toBe('a cat')
    expect(sentPromptFor('', [['rzcmb', 'x']])).toBe('rzcmb, x')
  })

  it('matches whole words only, case-insensitively', () => {
    expect(sentPromptFor('a woman walking', [['man']])).toBe('man, a woman walking')
    expect(sentPromptFor('a Man walking', [['man']])).toBe('a Man walking')
    expect(sentPromptFor('a man, walking', [['MAN', 'man', 'Hat']])).toBe('Hat, a man, walking')
    expect(sentPromptFor('(zk-style) cat', [['zk-style']])).toBe('(zk-style) cat')
  })

  it('writes the sent prompt to the Qwen prompt input and keeps the negative separate', () => {
    const q = recipe('qwen21-t2i')
    const b = recipes.build(goldenSettings(q, 'loras'), 'j', loraInfoFor('loras'))
    expect(b.graph['459:452'].inputs.prompt).toBe(b.sentPrompt)
    expect(b.graph['459:452'].inputs.negative_prompt).toBe('blurry, low quality')
  })
})

describe('build: refusals', () => {
  it('unknown recipe', () => {
    expect(() => build({ ...base(), recipeId: 'nope' })).toThrow(/Unknown recipe "nope"/)
  })
  it('unknown variant', () => {
    expect(() => build({ ...base(), variantId: 'nope' })).toThrow(/no variant "nope"/)
  })
  it('unknown param', () => {
    expect(() => build(withValues({ shift: 3 }))).toThrow(/no setting "shift"/)
    const turbo = recipe('qwen21-turbo-t2i')
    const s = { ...goldenSettings(turbo, 'plain'), values: { ...goldenSettings(turbo, 'plain').values, steps: 8 } }
    expect(() => recipes.build(s, 'j', none)).toThrow(/no setting "steps"/)
  })
  it('unknown model slot', () => {
    expect(() => build({ ...base(), models: { upscaler: 'x.safetensors' } })).toThrow(/no model slot "upscaler"/)
  })
  it('a target that is a link, or missing', () => {
    const r = JSON.parse(JSON.stringify(krea)) as Recipe
    r.params.find((p) => p.key === 'steps')!.targets = [{ node: '30:3', input: 'model' }]
    expect(() => buildJob(r, base(), 'j', none)).toThrow(/30:3\.model is a link/)
    const r2 = JSON.parse(JSON.stringify(krea)) as Recipe
    r2.params.find((p) => p.key === 'steps')!.targets = [{ node: '30:3', input: 'nope' }]
    expect(() => buildJob(r2, base(), 'j', none)).toThrow(/no such input/)
    const r3 = JSON.parse(JSON.stringify(krea)) as Recipe
    r3.modelSlots[0].target = { node: '99', input: 'unet_name' }
    expect(() => buildJob(r3, base(), 'j', none)).toThrow(/node is missing/)
  })
  it('a chain target that is not a link', () => {
    const r = JSON.parse(JSON.stringify(krea)) as Recipe
    r.graph['30:3'].inputs.model = 'x'
    const s = { ...base(), loras: [{ file: EXAMPLE_LORA, strength: 1, triggers: [] }] }
    expect(() => buildJob(r, s, 'j', none)).toThrow(/not a link/)
  })
  it.each([
    ['negative', -1], ['fraction', 1.5], ['too big', MAX_SEED + 1], ['text', '12'], ['NaN', Number.NaN]
  ])('a bad seed: %s', (_n, seed) => {
    expect(() => build(withValues({ seed: seed as number }))).toThrow(/Seed must be a whole number/)
  })
  it('accepts the seed range ends', () => {
    expect(build(withValues({ seed: 0 })).graph['30:3'].inputs.seed).toBe(0)
    expect(build(withValues({ seed: MAX_SEED })).graph['30:3'].inputs.seed).toBe(MAX_SEED)
  })
  it('a non-number for int and float params', () => {
    expect(() => build(withValues({ steps: '8' as unknown as number }))).toThrow(/Steps must be a number/)
    expect(() => build(withValues({ guidance: 'a' as unknown as number }))).toThrow(/Guidance \(CFG\) must be a number/)
    expect(() => build(withValues({ width: Number.NaN }))).toThrow(/Width must be a number/)
  })
  it('a fraction for an int param', () => {
    expect(() => build(withValues({ steps: 7.5 }))).toThrow(/Steps must be a whole number/)
  })
  it('a value outside min and max', () => {
    expect(() => build(withValues({ steps: 0 }))).toThrow(/Steps is below the minimum 1/)
    expect(() => build(withValues({ steps: 101 }))).toThrow(/Steps is above the maximum 100/)
    expect(() => build(withValues({ width: 100 }))).toThrow(/Width is below the minimum 256/)
    expect(() => build(withValues({ guidance: 31 }))).toThrow(/above the maximum 30/)
  })
  it('a non-text prompt, sampler or negative', () => {
    expect(() => build(withValues({ prompt: 5 }))).toThrow(/Prompt must be text/)
    expect(() => build(withValues({ sampler: 5 }))).toThrow(/Sampler must be text/)
  })
  it('a LoRA strength that is not a number', () => {
    const s = { ...base(), loras: [{ file: EXAMPLE_LORA, strength: Number.NaN, triggers: [] }] }
    expect(() => build(s)).toThrow(/strength must be a number/)
  })
  it('a missing model file for a slot', () => {
    const r = JSON.parse(JSON.stringify(krea)) as Recipe
    delete r.variants[0].models.vae
    expect(() => buildJob(r, base(), 'j', none)).toThrow(/No model file chosen for VAE/)
  })
})

describe('build: other families use their own targets', () => {
  it('Turbo Qwen writes the seed to RandomNoise and cfg to CFGGuider', () => {
    const t = recipe('qwen21-turbo-t2i')
    const g = recipes.build({ ...goldenSettings(t, 'plain'), values: { prompt: 'p', seed: 5, guidance: 1.5, sampler: 'heun' } }, 'j', none).graph
    expect(g['459:488'].inputs.noise_seed).toBe(5)
    expect(g['459:489'].inputs.cfg).toBe(1.5)
    expect(g['459:487'].inputs.sampler_name).toBe('heun')
  })
  it('H3 writes width and height to the conditioning node', () => {
    const h = recipe('minimax-h3-image-t2i')
    const g = recipes.build({ ...goldenSettings(h, 'plain'), values: { prompt: 'p', seed: 1, width: 1760, height: 1184 } }, 'j', none).graph
    expect(g['23:5'].inputs).toMatchObject({ prompt: 'p', width: 1760, height: 1184 })
  })
  it('info() helper builds a LoraInfo', () => {
    expect(info('a', 'lora').adapter).toBe('lora')
  })
})
