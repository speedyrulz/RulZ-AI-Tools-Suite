// M3: the edit recipes (image to image, inpaint, upscale, edit with a prompt). They cannot be rendered in a test, so
// the guard is structural: every node, input, link and literal is checked against the fixture object info, and the
// graph shapes are pinned.
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import type { ApiGraph, ParamKey, Recipe } from '@shared/types'
import { checkGraph, validateRecipe } from '../src/main/recipes'
import { getInputSpecs, isDynamicType, isLink } from '../src/main/recipes/objectInfo'
import { RECIPES_DIR, RECIPE_IDS, VIDEO_IDS, objectInfo, recipe, recipes } from './recipes-helpers'

const clone = <T>(x: T): T => JSON.parse(JSON.stringify(x)) as T
const raw = (id: string): Recipe => JSON.parse(readFileSync(join(RECIPES_DIR, `${id}.json`), 'utf8')) as Recipe

const ALL = readdirSync(RECIPES_DIR).filter((f) => f.endsWith('.json')).map((f) => f.replace(/\.json$/, '')).sort()
const EDITS = ALL.filter((id) => !RECIPE_IDS.includes(id) && !VIDEO_IDS.includes(id))
const SHA = 'a'.repeat(64)
const UPLOADED = `rulz-studio/${SHA}.png`

const UPSCALE_MODELS = getInputSpecs(objectInfo, 'UpscaleModelLoader')!.model_name.options as string[]
const lists = (): Record<string, string[]> => ({ upscale_models: UPSCALE_MODELS })

const keys = (r: Recipe): ParamKey[] => r.params.map((p) => p.key)
const cls = (r: Recipe, c: string): [string, ApiGraph[string]][] => Object.entries(r.graph).filter(([, n]) => n.class_type === c)
const only = (r: Recipe, c: string): [string, ApiGraph[string]] => {
  const found = cls(r, c)
  expect(found, `${r.id}: ${c}`).toHaveLength(1)
  return found[0]
}
const samplerOf = (r: Recipe): [string, ApiGraph[string]] => {
  const found = [...cls(r, 'KSampler'), ...cls(r, 'SamplerCustomAdvanced')]
  expect(found, r.id).toHaveLength(1)
  return found[0]
}

describe('the edit recipes: the files', () => {
  it('there are fifteen of them, one per family and task, each named <family>-<task>', () => {
    expect(EDITS).toEqual([
      'krea2-turbo-i2i', 'krea2-turbo-inpaint', 'krea2-turbo-upscale',
      'minimax-h3-image-i2i', 'minimax-h3-image-inpaint', 'minimax-h3-image-upscale',
      'qwen21-edit', 'qwen21-i2i', 'qwen21-inpaint', 'qwen21-turbo-edit', 'qwen21-turbo-i2i', 'qwen21-turbo-inpaint',
      'qwen21-turbo-upscale', 'qwen21-upscale', 'upscale-model'
    ])
    const task = { i2i: 'image-to-image', inpaint: 'inpaint', upscale: 'upscale', edit: 'edit' } as const
    for (const id of EDITS) {
      const tail = id.split('-').pop() as keyof typeof task | 'model'
      expect(recipe(id).task, id).toBe(tail === 'model' ? 'upscale' : task[tail])
    }
  })
  it('only the three MiniMax H3 edit recipes are marked untested', () => {
    expect(recipes.list().filter((r) => r.untested).map((r) => r.id).sort()).toEqual([
      'minimax-h3-image-i2i', 'minimax-h3-image-inpaint', 'minimax-h3-image-upscale'
    ])
  })
  it('no file holds a local path or a stray model name', () => {
    for (const id of ALL) expect(readFileSync(join(RECIPES_DIR, `${id}.json`), 'utf8'), id).not.toMatch(/C:\\|\/home\/|\/mnt\/|\\\\wsl|Users\\|F:\\|probe/)
  })
  it('the edit recipes copy their text-to-image recipe: variants, LoRA chain target, sizes and sampler settings', () => {
    for (const id of EDITS.filter((i) => i !== 'upscale-model')) {
      const t2i = recipe(id.startsWith('krea2') ? 'krea2-turbo-t2i' : id.startsWith('minimax') ? 'minimax-h3-image-t2i' : id.startsWith('qwen21-turbo') ? 'qwen21-turbo-t2i' : 'qwen21-t2i')
      const r = recipe(id)
      expect(r.family, id).toBe(t2i.family)
      expect(r.sizes, id).toEqual(t2i.sizes)
      expect(r.variants.map((v) => v.id), id).toEqual(t2i.variants.map((v) => v.id))
      for (const k of ['diffusion', 'textEncoder', 'vae']) expect(r.variants[0].models[k], `${id} ${k}`).toBe(t2i.variants[0].models[k])
      expect(r.output.kind).toBe('image')
      expect(r.loraChain.to.length, id).toBe(1)
      expect(r.loraChain.to, id).toEqual(t2i.loraChain.to)
      expect(r.loraChain.from, id).toEqual(t2i.loraChain.from)
    }
  })
})

describe('the edit recipes: every graph conforms to the object info', () => {
  it.each(ALL)('%s: validateRecipe finds nothing wrong', (id) => {
    expect(validateRecipe(raw(id), id)).toEqual([])
  })

  it.each(ALL)('%s: classes, required inputs and literal values are valid, and no model is missing', (id) => {
    const r = recipe(id)
    // empty LoadImage values are the recipe as it stands, before a page fills them
    const res = checkGraph(r.graph, objectInfo, lists(), 'fixture')
    expect(res).toEqual({ serverId: 'fixture', ok: true, missingNodes: [], missingModels: [], badValues: [] })
  })

  it.each(ALL)('%s: every link points at an existing node, a valid output index and an output of the right type', (id) => {
    const r = recipe(id)
    for (const [nodeId, node] of Object.entries(r.graph)) {
      const specs = getInputSpecs(objectInfo, node.class_type)!
      for (const [input, v] of Object.entries(node.inputs)) {
        if (!isLink(v)) continue
        const where = `${id} ${nodeId}.${input}`
        const src = r.graph[v[0]]
        expect(src, `${where}: node ${v[0]}`).toBeDefined()
        const outputs = (objectInfo[src.class_type] as { output: string[] }).output
        expect(v[1], `${where}: output index`).toBeLessThan(outputs.length)
        const spec = specs[input]
        // an input of the autogrow list ('images.image_1') takes a picture; others are looked up by name
        const want = spec && !isDynamicType(spec.type) ? spec.type : (input.startsWith('images.') || input.startsWith('ref_images.')) ? 'IMAGE' : input.startsWith('videos.') ? 'VIDEO' : undefined
        expect(want, `${where}: no input type`).toBeDefined()
        expect(outputs[v[1]], `${where}: type`).toBe(want)
      }
    }
  })

  it.each(ALL)('%s: no node is left dangling (everything leads to the SaveImage)', (id) => {
    const r = recipe(id)
    const seen = new Set<string>()
    const walk = (n: string): void => {
      if (seen.has(n)) return
      seen.add(n)
      for (const v of Object.values(r.graph[n].inputs)) if (isLink(v)) walk(v[0])
    }
    walk(r.output.node)
    expect([...seen].sort(), id).toEqual(Object.keys(r.graph).sort())
  })

  it.each(ALL)('%s: image and mask params write into the right load nodes, others into literals', (id) => {
    const r = recipe(id)
    for (const p of r.params) {
      expect(p.targets.length, `${id} ${p.key}`).toBeGreaterThan(0)
      for (const t of p.targets) expect(isLink(r.graph[t.node].inputs[t.input]), `${id} ${p.key}`).toBe(false)
    }
    for (const [key, c] of [['image', 'LoadImage'], ['mask', 'LoadImageMask']] as const) {
      const p = r.params.find((x) => x.key === key)
      if (!p) continue
      expect(p.kind).toBe(key)
      expect(p.default).toBe('')
      expect(p.advanced).toBeFalsy()
      for (const t of p.targets) expect([r.graph[t.node].class_type, t.input]).toEqual([c, 'image'])
    }
    for (const k of ['denoise', 'maskGrow', 'maskBlend'] as const) expect(r.params.find((x) => x.key === k)?.advanced, `${id} ${k}`).toBeFalsy()
  })
})

describe('the edit recipes: param keys', () => {
  const T2I_KEYS: Record<string, ParamKey[]> = {
    krea2: ['prompt', 'seed', 'steps', 'guidance', 'sampler', 'scheduler'],
    minimax: ['prompt', 'seed', 'steps', 'guidance', 'sampler', 'scheduler'],
    qwen21: ['prompt', 'negative', 'seed', 'steps', 'guidance', 'sampler', 'scheduler'],
    'qwen21-turbo': ['prompt', 'negative', 'seed', 'guidance', 'sampler']
  }
  const base = (id: string): ParamKey[] => T2I_KEYS[id.startsWith('krea2') ? 'krea2' : id.startsWith('minimax') ? 'minimax' : id.startsWith('qwen21-turbo') ? 'qwen21-turbo' : 'qwen21']
  const sorted = (a: ParamKey[]): ParamKey[] => [...a].sort()

  it.each(EDITS.filter((i) => i.endsWith('-i2i')))('%s: image, the text-to-image settings, width, height and denoise', (id) => {
    expect(sorted(keys(recipe(id)))).toEqual(sorted(['image', ...base(id), 'width', 'height', 'denoise']))
    expect(recipe(id).params.find((p) => p.key === 'denoise')).toMatchObject({ kind: 'float', default: 0.6, min: 0, max: 1 })
  })
  it.each(EDITS.filter((i) => i.endsWith('-inpaint')))('%s: image, mask, the text-to-image settings, denoise, maskGrow, maskBlend; no size', (id) => {
    expect(sorted(keys(recipe(id)))).toEqual(sorted(['image', 'mask', ...base(id), 'denoise', 'maskGrow', 'maskBlend']))
    const r = recipe(id)
    expect(r.params.find((p) => p.key === 'denoise')?.default).toBe(1)
    expect(r.params.find((p) => p.key === 'maskGrow')).toMatchObject({ kind: 'int', default: 8 })
    expect(r.params.find((p) => p.key === 'maskBlend')).toMatchObject({ kind: 'int', default: 32 })
  })
  it.each(EDITS.filter((i) => i.endsWith('-upscale')))('%s: image, the text-to-image settings, width, height (64 to 8192) and denoise 0.3', (id) => {
    const r = recipe(id)
    expect(sorted(keys(r))).toEqual(sorted(['image', ...base(id), 'width', 'height', 'denoise']))
    for (const k of ['width', 'height'] as const) {
      expect(r.params.find((p) => p.key === k)).toMatchObject({ kind: 'int', min: 64, max: 8192 })
    }
    expect(r.params.find((p) => p.key === 'denoise')?.default).toBe(0.3)
  })
  it.each(EDITS.filter((i) => i.endsWith('-edit')))('%s: image and the text-to-image settings; no size, no denoise', (id) => {
    expect(sorted(keys(recipe(id)))).toEqual(sorted(['image', ...base(id)]))
  })
  it('upscale-model: image, width and height only', () => {
    expect(sorted(keys(recipe('upscale-model')))).toEqual(sorted(['image', 'width', 'height']))
  })
})

describe('the edit recipes: graph shapes', () => {
  const withTask = (task: string) => EDITS.filter((id) => recipe(id).task === task && id !== 'upscale-model')

  it('image to image: LoadImage -> ImageScale -> VAEEncode -> sampler, and no empty latent', () => {
    for (const id of withTask('image-to-image')) {
      const r = recipe(id)
      expect(cls(r, 'EmptyLatentImage'), id).toEqual([])
      const [loadId] = only(r, 'LoadImage')
      const [scaleId, scale] = only(r, 'ImageScale')
      expect(scale.inputs).toMatchObject({ image: [loadId, 0], upscale_method: 'lanczos', crop: 'disabled' })
      const [encId, enc] = only(r, 'VAEEncode')
      expect(enc.inputs.pixels).toEqual([scaleId, 0])
      expect(samplerOf(r)[1].inputs.latent_image).toEqual([encId, 0])
      const w = r.params.find((p) => p.key === 'width')!
      expect(w.targets[0]).toEqual({ node: scaleId, input: 'width' })
    }
  })
  it('KSampler recipes take denoise on the sampler, Turbo recipes through Split Sigmas (Denoise) low_sigmas', () => {
    for (const id of EDITS.filter((i) => /-(i2i|inpaint|upscale)$/.test(i) && i !== 'upscale-model')) {
      const r = recipe(id)
      const [samplerId, sampler] = samplerOf(r)
      const d = r.params.find((p) => p.key === 'denoise')!
      if (sampler.class_type === 'KSampler') {
        expect(d.targets, id).toEqual([{ node: samplerId, input: 'denoise' }])
      } else {
        const [splitId, split] = only(r, 'SplitSigmasDenoise')
        expect(d.targets, id).toEqual([{ node: splitId, input: 'denoise' }])
        expect(sampler.inputs.sigmas, id).toEqual([splitId, 1]) // low_sigmas
        expect(r.graph[(split.inputs.sigmas as [string, number])[0]].class_type).toBe('ManualSigmas')
        expect(cls(r, 'KSampler')).toEqual([])
      }
    }
  })
  it('inpaint: crop, encode the crop, noise mask, sample, decode, stitch, save; the source is never rescaled', () => {
    for (const id of withTask('inpaint')) {
      const r = recipe(id)
      const [loadId] = only(r, 'LoadImage')
      const [maskLoadId, maskLoad] = only(r, 'LoadImageMask')
      expect(maskLoad.inputs.channel).toBe('red')
      const [cropId, crop] = only(r, 'InpaintCropImproved')
      expect(crop.inputs).toMatchObject({
        image: [loadId, 0], mask: [maskLoadId, 0], // mask_fill_holes off: a painted ring must not redraw the unpainted inside (pixels outside the mask never change)
        preresize: false, mask_fill_holes: false, mask_invert: false,
        mask_expand_pixels: 8, mask_blend_pixels: 32, output_target_width: 1024, output_target_height: 1024,
        // live test 2026-12-10: at 1.2 the crop was almost all mask and both families drew a whole new scene in it;
        // at 3 the model sees the person around the mask and fills it to match
        context_from_mask_extend_factor: 3
      })
      expect(cls(r, 'ImageScale'), id).toEqual([])
      const [encId, enc] = only(r, 'VAEEncode')
      expect(enc.inputs.pixels).toEqual([cropId, 1]) // cropped_image
      const [maskedId, masked] = only(r, 'SetLatentNoiseMask')
      expect(masked.inputs).toEqual({ samples: [encId, 0], mask: [cropId, 2] }) // cropped_mask
      expect(samplerOf(r)[1].inputs.latent_image).toEqual([maskedId, 0])
      const [decodeId] = only(r, 'VAEDecode')
      const [stitchId, stitch] = only(r, 'InpaintStitchImproved')
      expect(stitch.inputs).toEqual({ stitcher: [cropId, 0], inpainted_image: [decodeId, 0] })
      expect(r.graph[r.output.node].inputs.images).toEqual([stitchId, 0])
      expect(r.params.find((p) => p.key === 'maskGrow')!.targets).toEqual([{ node: cropId, input: 'mask_expand_pixels' }])
      expect(r.params.find((p) => p.key === 'maskBlend')!.targets).toEqual([{ node: cropId, input: 'mask_blend_pixels' }])
      expect(r.params.find((p) => p.key === 'mask')!.targets).toEqual([{ node: maskLoadId, input: 'image' }])
    }
  })
  it('upscale with a second pass: LoadImage -> upscale model -> ImageScale -> VAEEncode -> sampler, model slot upscale', () => {
    for (const id of withTask('upscale')) {
      const r = recipe(id)
      const [loadId] = only(r, 'LoadImage')
      const [loaderId, loader] = only(r, 'UpscaleModelLoader')
      expect(loader.inputs.model_name).toBe('4x-UltraSharpV2.safetensors')
      const [upId, up] = only(r, 'ImageUpscaleWithModel')
      expect(up.inputs).toEqual({ upscale_model: [loaderId, 0], image: [loadId, 0] })
      const [scaleId, scale] = only(r, 'ImageScale')
      expect(scale.inputs.image).toEqual([upId, 0])
      const [encId, enc] = only(r, 'VAEEncode')
      expect(enc.inputs.pixels).toEqual([scaleId, 0])
      expect(samplerOf(r)[1].inputs.latent_image).toEqual([encId, 0])
      const slot = r.modelSlots.find((s) => s.slot === 'upscale')!
      expect(slot).toMatchObject({ folder: 'upscale_models', target: { node: loaderId, input: 'model_name' } })
      for (const v of r.variants) expect(v.models.upscale, id).toBe('4x-UltraSharpV2.safetensors')
      expect(new RegExp(slot.filter!, 'i').test('4x-UltraSharpV2.safetensors')).toBe(true)
    }
  })
  it('upscale-model: no diffusion model, prompt, seed or LoRAs', () => {
    const r = recipe('upscale-model')
    expect(r.label).toBe('Upscale model only')
    expect(r.family).toBe('upscale-model')
    expect(r.modelSlots.map((s) => s.slot)).toEqual(['upscale'])
    expect(r.variants).toHaveLength(1)
    expect(r.variants[0]).toMatchObject({ id: 'default', ramGiB: 1, vramMiB: 1024, models: { upscale: '4x-UltraSharpV2.safetensors' } })
    expect(Object.values(r.graph).map((n) => n.class_type).sort()).toEqual(['ImageScale', 'ImageUpscaleWithModel', 'LoadImage', 'SaveImage', 'UpscaleModelLoader'])
    expect(r.loraChain.to).toEqual([])
  })
  it('edit: the picture is the reference image_1, the VAE is linked and the latent comes from the encoder', () => {
    for (const id of ['qwen21-edit', 'qwen21-turbo-edit']) {
      const r = recipe(id)
      const [loadId] = only(r, 'LoadImage')
      const [encId, enc] = only(r, 'TextEncodeQwenImage21')
      expect(enc.inputs['images.image_1']).toEqual([loadId, 0])
      expect(enc.inputs.vae).toEqual(['459:454', 0])
      expect(r.graph['459:454'].class_type).toBe('VAELoader')
      expect(cls(r, 'EmptyLatentImage')).toEqual([])
      expect(cls(r, 'VAEEncode')).toEqual([])
      expect(samplerOf(r)[1].inputs.latent_image).toEqual([encId, 2])
    }
    expect(only(recipe('qwen21-turbo-edit'), 'SamplerCustomAdvanced')[1].inputs.sigmas).toEqual(['459:484', 0])
    expect(recipe('qwen21-edit').label).toBe('Qwen-Image 2.1 (edit with a prompt)')
  })
  it('the LoRA chain of an edit recipe feeds the same kind of node as its text-to-image recipe', () => {
    for (const id of EDITS.filter((i) => i !== 'upscale-model')) {
      const r = recipe(id)
      for (const t of r.loraChain.to) expect(r.graph[t.node].inputs[t.input], id).toEqual(r.loraChain.from)
    }
  })
})

describe('validateRecipe: the task rules', () => {
  const problems = (r: Recipe, id: string): string => validateRecipe(r, id).join('; ')

  it('a text-to-image recipe with an image param is refused', () => {
    const r = clone(raw('krea2-turbo-t2i'))
    r.graph['40'] = { class_type: 'LoadImage', inputs: { image: '' } }
    r.params.push({ key: 'image', label: 'Source', kind: 'image', targets: [{ node: '40', input: 'image' }], default: '' })
    expect(problems(r, 'krea2-turbo-t2i')).toMatch(/text-to-image recipe has no image or mask param/)
  })
  it('an inpaint recipe without a mask param is refused', () => {
    const r = clone(raw('krea2-turbo-inpaint'))
    r.params = r.params.filter((p) => p.key !== 'mask')
    expect(problems(r, 'krea2-turbo-inpaint')).toMatch(/inpaint recipe needs exactly one mask param/)
  })
  it('an image-to-image recipe with a mask param, or with no image param, is refused', () => {
    const withMask = clone(raw('krea2-turbo-i2i'))
    const mask = clone(raw('krea2-turbo-inpaint')).params.find((p) => p.key === 'mask')!
    withMask.graph['99'] = { class_type: 'LoadImageMask', inputs: { image: '', channel: 'red' } }
    mask.targets = [{ node: '99', input: 'image' }]
    withMask.params.push(mask)
    expect(problems(withMask, 'krea2-turbo-i2i')).toMatch(/image-to-image recipe has no mask param/)
    const noImage = clone(raw('qwen21-edit'))
    noImage.params = noImage.params.filter((p) => p.key !== 'image')
    expect(problems(noImage, 'qwen21-edit')).toMatch(/edit recipe needs exactly one image param/)
  })
  it('an image param whose target is the wrong node class is refused', () => {
    const r = clone(raw('krea2-turbo-i2i'))
    const p = r.params.find((x) => x.key === 'image')!
    p.targets = [{ node: '30:6', input: 'text' }]
    expect(problems(r, 'krea2-turbo-i2i')).toMatch(/must be the image input of a LoadImage node/)
    const m = clone(raw('krea2-turbo-inpaint'))
    const loadId = Object.keys(m.graph).find((k) => m.graph[k].class_type === 'LoadImage')!
    m.params.find((x) => x.key === 'mask')!.targets = [{ node: loadId, input: 'image' }]
    expect(problems(m, 'krea2-turbo-inpaint')).toMatch(/must be the image input of a LoadImageMask node/)
  })
  it('an image param of the wrong kind is refused', () => {
    const r = clone(raw('krea2-turbo-i2i'))
    r.params.find((x) => x.key === 'image')!.kind = 'text'
    expect(problems(r, 'krea2-turbo-i2i')).toMatch(/param image: kind must be "image"/)
  })
  it('an unknown task is refused, untested must be true or false', () => {
    const r = clone(raw('krea2-turbo-i2i'))
    ;(r as { task: string }).task = 'outpaint'
    expect(problems(r, 'krea2-turbo-i2i')).toMatch(/task must be one of/)
    const u = clone(raw('krea2-turbo-i2i'))
    ;(u as { untested: unknown }).untested = 'yes'
    expect(problems(u, 'krea2-turbo-i2i')).toMatch(/untested must be true or false/)
  })
  it('a recipe with a diffusion model still needs prompt and seed; the upscale-model family does not', () => {
    const r = clone(raw('krea2-turbo-upscale'))
    r.params = r.params.filter((p) => p.key !== 'prompt' && p.key !== 'seed')
    expect(problems(r, 'krea2-turbo-upscale')).toMatch(/param prompt is required.*param seed is required/)
    expect(validateRecipe(raw('upscale-model'), 'upscale-model')).toEqual([])
  })
  it('an empty loraChain.to is accepted whatever "from" is; a non-empty one still needs a real "from"', () => {
    const r = clone(raw('upscale-model'))
    r.loraChain = { from: ['nowhere', 7], to: [] }
    expect(validateRecipe(r, 'upscale-model')).toEqual([])
    const k = clone(raw('krea2-turbo-t2i'))
    k.loraChain.from = ['99', 0]
    expect(problems(k, 'krea2-turbo-t2i')).toMatch(/loraChain.from must link to a node/)
    const none = clone(raw('upscale-model'))
    ;(none as { loraChain: unknown }).loraChain = {}
    expect(problems(none, 'upscale-model')).toMatch(/loraChain must have a "to" list/)
  })
})

describe('check: pictures and the upscale model', () => {
  const picture = (id: string): ApiGraph => {
    const g = clone(recipe(id).graph)
    for (const n of Object.values(g)) if (n.class_type === 'LoadImage' || n.class_type === 'LoadImageMask') n.inputs.image = UPLOADED
    return g
  }

  it('an image-to-image graph with an uploaded picture is ok on a server whose LoadImage list lacks it', () => {
    const list = (objectInfo.LoadImage as { input: { required: { image: [string[]] } } }).input.required.image[0]
    expect(list).not.toContain(UPLOADED)
    expect(checkGraph(picture('krea2-turbo-i2i'), objectInfo, lists(), 's')).toEqual({
      serverId: 's', ok: true, missingNodes: [], missingModels: [], badValues: []
    })
  })
  it('the mask picture of an inpaint graph is skipped too', () => {
    expect(checkGraph(picture('qwen21-inpaint'), objectInfo, lists(), 's').ok).toBe(true)
  })
  it('a picture name that is not an upload and not in the list is still a bad value', () => {
    const g = picture('krea2-turbo-i2i')
    const [id] = Object.entries(g).find(([, n]) => n.class_type === 'LoadImage')!
    g[id].inputs.image = 'somewhere/else.png'
    const r = checkGraph(g, objectInfo, lists(), 's')
    expect(r.ok).toBe(false)
    expect(r.badValues).toEqual([expect.objectContaining({ node: id, input: 'image', value: 'somewhere/else.png' })])
  })
  it('a missing upscale model is reported as an upscale_models file', () => {
    for (const id of ['krea2-turbo-upscale', 'upscale-model']) {
      const r = checkGraph(picture(id), objectInfo, { upscale_models: ['something_else.safetensors'] }, 's')
      expect(r.ok, id).toBe(false)
      expect(r.missingModels, id).toEqual([{ folder: 'upscale_models', file: '4x-UltraSharpV2.safetensors' }])
      expect(r.badValues, id).toEqual([])
    }
  })
  it('the upscale model is found in the server list, and falls back to the combo options without a list', () => {
    expect(checkGraph(picture('upscale-model'), objectInfo, { upscale_models: ['4x-UltraSharpV2.safetensors'] }, 's').ok).toBe(true)
    expect(checkGraph(picture('upscale-model'), objectInfo, {}, 's').ok).toBe(true)
  })
  it('a missing node of an edit recipe is named', () => {
    const oi = clone(objectInfo)
    delete oi.InpaintCropImproved
    delete oi.InpaintStitchImproved
    expect([...checkGraph(picture('krea2-turbo-inpaint'), oi, lists(), 's').missingNodes].sort()).toEqual(['InpaintCropImproved', 'InpaintStitchImproved'])
  })
})
