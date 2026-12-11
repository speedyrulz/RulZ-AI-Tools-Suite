import { mkdtempSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import type { Recipe } from '@shared/types'
import { createRecipes, parseRecipe, validateRecipe } from '../src/main/recipes'
import { EXTRA_FILES, FIXTURES_DIR, RECIPES_DIR, RECIPE_IDS, VIDEO_IDS, objectInfo, recipe, recipes } from './recipes-helpers'

const clone = <T>(x: T): T => JSON.parse(JSON.stringify(x)) as T
/** M3: the edit recipes next to the four text-to-image ones. */
const EDIT_IDS = [
  'krea2-turbo-i2i', 'krea2-turbo-inpaint', 'krea2-turbo-upscale',
  'minimax-h3-image-i2i', 'minimax-h3-image-inpaint', 'minimax-h3-image-upscale',
  'qwen21-edit', 'qwen21-i2i', 'qwen21-inpaint', 'qwen21-upscale',
  'qwen21-turbo-edit', 'qwen21-turbo-i2i', 'qwen21-turbo-inpaint', 'qwen21-turbo-upscale',
  'upscale-model'
]
const ALL_IDS = [...RECIPE_IDS, ...EDIT_IDS, ...VIDEO_IDS].sort()
/** The recipes that sample with a diffusion model: prompt, seed and three model files. */
const diffusionRecipes = (): Recipe[] => recipes.list().filter((r) => r.family !== 'upscale-model' && r.family !== 'minimax-h3-video')
const raw = (id: string): Recipe => JSON.parse(readFileSync(join(RECIPES_DIR, `${id}.json`), 'utf8')) as Recipe

describe('recipes folder', () => {
  it('has exactly the text-to-image recipe files, the edit recipes and the video recipes, and they all load', () => {
    expect(readdirSync(RECIPES_DIR).filter((f) => f.endsWith('.json')).sort()).toEqual(ALL_IDS.map((i) => `${i}.json`))
    expect(recipes.list().map((r) => r.id).sort()).toEqual(ALL_IDS)
  })
  it('get() finds a recipe by id and returns undefined for others', () => {
    expect(recipes.get('qwen21-t2i')?.label).toBe('Qwen-Image 2.1')
    expect(recipes.get('nope')).toBeUndefined()
  })
  it('the loaded recipes carry no $comment and use LF line endings on disk', () => {
    for (const r of recipes.list()) expect('$comment' in r).toBe(false)
    for (const id of ALL_IDS) expect(readFileSync(join(RECIPES_DIR, `${id}.json`), 'utf8')).not.toContain('\r')
  })
  it.each(ALL_IDS)('%s: every class type and input of the graph exists in the fixture object info', (id) => {
    for (const n of Object.values(recipe(id).graph)) {
      const entry = objectInfo[n.class_type] as { input: { required?: object; optional?: object } } | undefined
      expect(entry, n.class_type).toBeDefined()
      const names = new Set([...Object.keys(entry!.input.required ?? {}), ...Object.keys(entry!.input.optional ?? {})])
      // 'images.image_1' is a member of the autogrow input 'images'
      for (const input of Object.keys(n.inputs)) expect(names.has(input) || names.has(input.split('.')[0]), `${n.class_type}.${input}`).toBe(true)
    }
  })
  it.each(ALL_IDS)('%s: no prompt-enhancer or other leftover nodes', (id) => {
    const bad = ['TextGenerateV2', 'ComfySwitchNode', 'PrimitiveBoolean', 'PrimitiveStringMultiline', 'StringConcatenate',
      'StringReplace', 'JsonExtractString', 'PreviewAny', 'ResolutionSelector', 'SaveImageAdvanced']
    for (const n of Object.values(recipe(id).graph)) expect(bad).not.toContain(n.class_type)
  })
  it('every recipe has previews on and version 1', () => {
    for (const r of recipes.list()) {
      expect(r.previewMethod).toBe('auto')
      expect(r.version).toBe(1)
    }
  })
  it('the variants name their model files and RAM and VRAM floors', () => {
    for (const r of diffusionRecipes()) {
      const v = r.variants[0]
      const upscales = r.task === 'upscale' // the upscale recipes with a second pass also name the upscale model
      expect(Object.keys(v.models).sort()).toEqual(upscales ? ['diffusion', 'textEncoder', 'upscale', 'vae'] : ['diffusion', 'textEncoder', 'vae'])
      // MOSS Image is the smallest (about 12 GiB of files, estimated at 14); the others are 16 GiB and more
      expect(v.ramGiB).toBeGreaterThan(10)
      expect(v.vramMiB).toBe(4096)
    }
    expect(recipe('krea2-turbo-t2i').variants[0].prefersNvfp4).toBe(true)
    expect(recipe('minimax-h3-image-t2i').variants[0].prefersNvfp4).toBe(true)
    expect(recipe('qwen21-t2i').variants[0].prefersNvfp4).toBeUndefined()
  })
  it('createRecipes throws, naming the file, when a recipe is not valid', () => {
    const dir = mkdtempSync(join(tmpdir(), 'studio-recipes-'))
    writeFileSync(join(dir, 'broken.json'), '{ not json')
    expect(() => createRecipes(dir)).toThrow(/broken\.json/)
    writeFileSync(join(dir, 'broken.json'), JSON.stringify({ id: 'broken' }))
    expect(() => createRecipes(dir)).toThrow(/broken\.json is not valid/)
  })
})

describe('validateRecipe: each kind of mistake is caught', () => {
  const cases: [string, (r: Recipe) => void, RegExp][] = [
    ['wrong id for the file', (r) => { r.id = 'other' }, /must equal the file name/],
    ['task', (r) => { (r as { task: string }).task = 'video' }, /task must be/],
    ['preview method', (r) => { (r as { previewMethod: string }).previewMethod = 'x' }, /previewMethod/],
    ['a link to a missing node', (r) => { r.graph['30:3'].inputs.model = ['99', 0] }, /links to missing node 99/],
    ['a param target that is a link', (r) => { r.params[0].targets = [{ node: '30:3', input: 'model' }] }, /is a link, not a literal/],
    ['a param target that is missing', (r) => { r.params[0].targets = [{ node: '30:3', input: 'nope' }] }, /has no input nope/],
    ['a param with no targets', (r) => { r.params[0].targets = [] }, /no targets/],
    ['an unknown param key', (r) => { (r.params[0] as { key: string }).key = 'zoom' }, /unknown/],
    ['no seed param', (r) => { r.params = r.params.filter((p) => p.key !== 'seed') }, /seed is required/],
    ['a default outside min and max', (r) => { r.params.find((p) => p.key === 'steps')!.default = 500 }, /default is above the maximum/],
    ['a variant default of the wrong kind', (r) => { (r.variants[0].defaults as Record<string, unknown>).steps = 'x' }, /default steps must be a number/],
    ['a variant default for an unknown param', (r) => { (r.variants[0].defaults as Record<string, unknown>).shift = 3 }, /unknown param shift/],
    ['a variant file that fails its slot filter', (r) => { r.variants[0].models.vae = 'other_vae.safetensors' }, /does not match the vae filter/],
    ['a variant without a file for a slot', (r) => { delete r.variants[0].models.vae }, /no file for slot vae/],
    ['a graph loader that differs from the first variant', (r) => { r.graph['30:12'].inputs.vae_name = 'x.safetensors' }, /not the first variant's file/],
    ['a slot target that is a link', (r) => { r.modelSlots[0].target = { node: '30:3', input: 'model' } }, /is a link/],
    ['a slot folder that does not exist', (r) => { (r.modelSlots[0] as { folder: string }).folder = 'weights' }, /folder "weights"/],
    ['a bad filter regex', (r) => { r.modelSlots[0].filter = '(' }, /not a valid regex/],
    ['a loraChain.to that does not take from', (r) => { r.loraChain.to = [{ node: '30:3', input: 'seed' }] }, /does not take/],
    ['a loraChain.from that is no node', (r) => { r.loraChain.from = ['99', 0] }, /loraChain.from/],
    ['an output that is a link', (r) => { r.output.node = '30:3' }, /filename_prefix/],
    ['a size outside the limits', (r) => { r.sizes[1] = [100, 1024] }, /width is below the minimum/],
    ['a size off the step', (r) => { r.sizes[1] = [1030, 1024] }, /not a multiple of 16/],
    ['a default size that is not the first size', (r) => { r.params.find((p) => p.key === 'width')!.default = 768 }, /width default must equal the first size/],
    ['no sizes', (r) => { r.sizes = [] }, /sizes is empty/]
  ]
  it.each(cases)('%s', (_name, mutate, re) => {
    const r = clone(raw('krea2-turbo-t2i'))
    mutate(r)
    const problems = validateRecipe(r, 'krea2-turbo-t2i')
    expect(problems.join('; ')).toMatch(re)
    expect(() => parseRecipe(JSON.stringify(r), 'krea2-turbo-t2i.json')).toThrow()
  })
  it('the unmodified recipes have no problems', () => {
    for (const id of ALL_IDS) expect(validateRecipe(raw(id), id)).toEqual([])
  })
})

describe('recipe contents: variants, filters and sizes', () => {
  it.each(RECIPE_IDS)('%s: variant defaults match their slot filters; sizes fit the width and height limits', (id) => {
    const r = recipe(id)
    for (const v of r.variants) {
      for (const s of r.modelSlots) expect(new RegExp(s.filter!, 'i').test(v.models[s.slot]), `${v.id}/${s.slot}`).toBe(true)
    }
    const w = r.params.find((p) => p.key === 'width')!
    const h = r.params.find((p) => p.key === 'height')!
    for (const [sw, sh] of r.sizes) {
      expect(sw).toBeGreaterThanOrEqual(w.min!)
      expect(sw).toBeLessThanOrEqual(w.max!)
      expect(sh).toBeGreaterThanOrEqual(h.min!)
      expect(sh).toBeLessThanOrEqual(h.max!)
    }
    expect(w.default).toBe(r.sizes[0][0])
  })
  it('the Qwen base filter keeps turbo files out and the turbo filter keeps base files out', () => {
    const base = new RegExp(recipe('qwen21-t2i').modelSlots[0].filter!, 'i')
    const turbo = new RegExp(recipe('qwen21-turbo-t2i').modelSlots[0].filter!, 'i')
    expect(base.test('qwen_image_2.1_int8_convrot.safetensors')).toBe(true)
    expect(base.test('qwen_image_2.1_turbo_int8_convrot.safetensors')).toBe(false)
    expect(base.test('qwen-image-2.1-turbo/qwen_image_2.1_turbo_bf16.safetensors')).toBe(false)
    expect(turbo.test('qwen_image_2.1_turbo_int8_convrot.safetensors')).toBe(true)
    expect(turbo.test('qwen_image_2.1_int8_convrot.safetensors')).toBe(false)
  })
})

describe('the repository is public: no private names in tracked fixtures or recipes', () => {
  const MODEL_FILE = /^[^\n|]*\.(safetensors|ckpt|pt|pth|gguf|bin|sft)$/i
  // the second public upscale model, listed by the fixture's UpscaleModelLoader next to the recipes' default
  const allowed = new Set<string>([...EXTRA_FILES, '4x-UltraSharpV2_Lite.safetensors'])
  for (const r of recipes.list()) for (const v of r.variants) for (const f of Object.values(v.models)) allowed.add(f)

  function strings(x: unknown, out: string[] = []): string[] {
    if (typeof x === 'string') out.push(x)
    else if (x && typeof x === 'object') for (const y of Object.values(x)) strings(y, out)
    return out
  }

  it('the object info fixture names only the recipe defaults and the example files', () => {
    const files = strings(objectInfo).filter((s) => MODEL_FILE.test(s))
    expect(files.length).toBeGreaterThan(10)
    const stray = files.filter((s) => !allowed.has(s))
    expect(stray).toEqual([])
  })
  it('the lora_name lists hold only the example files', () => {
    const list = (objectInfo.LoraLoaderModelOnly as { input: { required: { lora_name: [string[]] } } }).input.required.lora_name[0]
    expect(list.sort()).toEqual([...EXTRA_FILES].sort())
  })
  it('the expected jobs name only allowed files', () => {
    for (const f of readdirSync(join(FIXTURES_DIR, 'recipes')).filter((n) => n.endsWith('.json'))) {
      const stray = strings(JSON.parse(readFileSync(join(FIXTURES_DIR, 'recipes', f), 'utf8'))).filter((s) => MODEL_FILE.test(s) && !allowed.has(s))
      expect(stray, f).toEqual([])
    }
  })
  it('no fixture or recipe file holds a local path', () => {
    const files = [
      join(FIXTURES_DIR, 'object_info.json'),
      ...ALL_IDS.map((i) => join(RECIPES_DIR, `${i}.json`)),
      ...readdirSync(join(FIXTURES_DIR, 'recipes')).map((n) => join(FIXTURES_DIR, 'recipes', n))
    ]
    for (const f of files) expect(readFileSync(f, 'utf8'), f).not.toMatch(/C:\\|\/home\/|\/mnt\/|\\\\wsl|Users\\|F:\\/)
  })
})
