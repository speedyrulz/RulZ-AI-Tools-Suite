// Extending a clip: the recipe file, its validation, building, the server check, and the settings checks that touch the
// clip param (parseJobSettings, looks). The graph is the one tested on a real server.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { CLIP_REF_RE, clipUploadName, type Recipe } from '@shared/types'
import { EXTEND_DEFAULT_FRAMES, EXTEND_MIN_FRAMES, VIDEO_MAX_FRAMES } from '@shared/video'
import { validateRecipe } from '../src/main/recipes'
import { jobInputRefs } from '../src/main/recipes/build'
import { parseJobSettings, parseLook } from '../src/main/validate'
import { EXAMPLE_CLIP, EXAMPLE_REF, RECIPES_DIR, goldenSettings, loraInfoFor, modelListsFromFixture, objectInfo, recipe, recipes } from './recipes-helpers'

const EXT = 'minimax-h3-video-extend'
const R2V = 'minimax-h3-video-r2v'
const clone = <T>(x: T): T => JSON.parse(JSON.stringify(x)) as T
const raw = (id: string): Recipe => JSON.parse(readFileSync(join(RECIPES_DIR, `${id}.json`), 'utf8')) as Recipe
const settings = (values: Record<string, string | number> = {}) => {
  const s = goldenSettings(recipe(EXT), 'plain')
  s.values = { ...s.values, ...values }
  return s
}

describe('the extend recipe file', () => {
  it('loads, validates and takes the model files of the reference recipe', () => {
    expect(validateRecipe(raw(EXT), EXT)).toEqual([])
    const r = recipe(EXT)
    const r2v = recipe(R2V)
    expect(r).toMatchObject({ family: 'minimax-h3-video', task: 'extend-video', output: { node: '15', input: 'filename_prefix', kind: 'video' } })
    expect(r.variants).toEqual(r2v.variants)
    expect(r.modelSlots).toEqual(r2v.modelSlots)
    expect(r.loraChain).toEqual(r2v.loraChain)
    expect(r.sizes).toEqual(r2v.sizes)
    expect(r.previewMethod).toBe(r2v.previewMethod)
    expect(r.promptStyle).toBeTruthy()
    expect(r.untested).toBe(r2v.untested)
    expect(r.params.map((p) => p.key)).toEqual(['prompt', 'seed', 'width', 'height', 'length', 'knots', 'clip'])
  })

  it('has the tested graph: the guide, the cut, the brightness correction as literals, the join', () => {
    const g = recipe(EXT).graph
    expect(Object.keys(g).sort((a, b) => Number(a) - Number(b))).toEqual(
      ['1', '2', '3', '4', '5', '7', '8', '9', '10', '11', '12', '13', '14', '15', '16', '20', '21', '22', '23', '30', '31', '32', '33', '34', '35']
    )
    expect(g['10'].inputs.conditioning).toEqual(['30', 0])
    expect(g['16']).toMatchObject({ class_type: 'Video Slice', inputs: { video: ['20', 0], start_time: -1.875 } })
    expect(g['22'].inputs).toMatchObject({ image: ['21', 0], batch_index: -39, length: 39 })
    expect(g['31'].inputs).toMatchObject({ image: ['12', 0], batch_index: 39 })
    expect(g['35']).toMatchObject({ class_type: 'ConcatenateVideo', inputs: { 'videos.video0': ['20', 0], 'videos.video1': ['14', 0] } })
    expect(g['15'].inputs.video).toEqual(['35', 0])
    // the brightness correction: not params, and the values that were tested
    expect(g['32'].inputs.color).toBe(230 * 65536 + 200 * 256 + 190)
    expect(g['33'].inputs.blend_factor).toBe(0.01)
    expect(recipe(EXT).params.some((p) => p.targets.some((t) => (t.node === '32' && t.input === 'color') || (t.node === '33' && t.input === 'blend_factor')))).toBe(false)
  })

  it('width and height go to the model node and to the empty picture; the clip goes to LoadVideo.file; length is 56 to 362 in steps of 17', () => {
    const p = (k: string) => recipe(EXT).params.find((x) => x.key === k)!
    expect(p('width').targets).toEqual([{ node: '9', input: 'width' }, { node: '32', input: 'width' }])
    expect(p('height').targets).toEqual([{ node: '9', input: 'height' }, { node: '32', input: 'height' }])
    expect(p('clip')).toMatchObject({ kind: 'video', targets: [{ node: '20', input: 'file' }], default: '' })
    expect(p('length')).toMatchObject({ default: EXTEND_DEFAULT_FRAMES, min: EXTEND_MIN_FRAMES, max: VIDEO_MAX_FRAMES, step: 17 })
    expect(EXTEND_DEFAULT_FRAMES).toBe(141)
  })
})

describe('the extend recipe rules', () => {
  const problems = (change: (r: Recipe) => void): string[] => {
    const r = clone(raw(EXT))
    change(r)
    return validateRecipe(r, EXT)
  }
  it('wants exactly one clip param, aimed at the file input of a LoadVideo, and no picture or mask', () => {
    expect(problems((r) => (r.params = r.params.filter((p) => p.key !== 'clip'))).join(' ')).toMatch(/exactly one clip param/)
    expect(problems((r) => r.params.push({ ...r.params[0], key: 'image', kind: 'image', targets: [{ node: '20', input: 'file' }] })).join(' ')).toMatch(/no image or mask param/)
    expect(problems((r) => (r.params.find((p) => p.key === 'clip')!.targets = [{ node: '9', input: 'prompt' }])).join(' ')).toMatch(/LoadVideo/)
    expect(problems((r) => (r.params.find((p) => p.key === 'clip')!.kind = 'text')).join(' ')).toMatch(/kind must be "video"/)
    expect(problems((r) => (r.params.find((p) => p.key === 'clip')!.default = 5)).join(' ')).toMatch(/must be text/)
    expect(problems((r) => (r.output.kind = 'image')).join(' ')).toMatch(/needs output kind video/)
  })
  it('keeps the clip param and the video kind to the extend task', () => {
    const r2v = (change: (r: Recipe) => void): string[] => {
      const r = clone(raw(R2V))
      change(r)
      return validateRecipe(r, R2V)
    }
    expect(r2v((r) => r.params.push({ key: 'clip', label: 'Clip', kind: 'video', targets: [{ node: '20', input: 'image' }], default: '' })).join(' ')).toMatch(/no clip param/)
    expect(r2v((r) => (r.params.find((p) => p.key === 'knots')!.kind = 'video')).join(' ')).toMatch(/only for the clip param/)
  })
})

describe('building an extension', () => {
  it('writes the upload name of the clip into LoadVideo and the size into both nodes, and lists the clip as the input', () => {
    const built = recipes.build(settings({ width: 1344, height: 768, length: 90 }), 'job-1', loraInfoFor('plain'))
    expect(built.graph['20'].inputs.file).toBe(clipUploadName(EXAMPLE_CLIP))
    expect(built.graph['20'].inputs.file).toBe(`rulz-studio/${'c'.repeat(64)}.mp4`)
    expect(built.graph['9'].inputs).toMatchObject({ width: 1344, height: 768, length: 90 })
    expect(built.graph['32'].inputs).toMatchObject({ width: 1344, height: 768 })
    expect(built.inputs).toEqual([EXAMPLE_CLIP])
    expect(built.graph['15'].inputs.filename_prefix).toBe('RulZ Studio/job-1')
  })

  it('takes a clip reference for the clip and a picture reference for a picture, never the other way round', () => {
    expect(() => recipes.build(settings({ clip: EXAMPLE_REF }), 'j', loraInfoFor('plain'))).toThrow(/Pick a clip to extend first/)
    expect(() => recipes.build(settings({ clip: 'rulz-studio/x.mp4' }), 'j', loraInfoFor('plain'))).toThrow(/Pick a clip to extend first/)
    expect(() => recipes.build(settings({ clip: `clip:${'C'.repeat(64)}` }), 'j', loraInfoFor('plain'))).toThrow(/Pick a clip/)
    expect(() => recipes.build(settings({ clip: 7 }), 'j', loraInfoFor('plain'))).toThrow(/Pick a clip/)
    const r2v = goldenSettings(recipe(R2V), 'plain')
    r2v.values.image = EXAMPLE_CLIP
    expect(() => recipes.build(r2v, 'j', loraInfoFor('plain'))).toThrow(/Pick a reference picture first/)
    expect(CLIP_REF_RE.test(EXAMPLE_REF)).toBe(false)
  })

  it('leaves the literal alone with no clip (the server check builds every recipe with no values) but refuses a job with none', () => {
    const s = settings()
    delete s.values.clip
    const built = recipes.build(s, 'j', loraInfoFor('plain'))
    expect(built.graph['20'].inputs.file).toBe('')
    expect(built.inputs).toEqual([])
    expect(jobInputRefs(recipe(EXT), s)).toEqual([])
    expect(() => jobInputRefs(recipe(EXT), s, { required: true })).toThrow(/Pick a clip to extend first/)
    expect(jobInputRefs(recipe(EXT), settings(), { required: true })).toEqual([EXAMPLE_CLIP])
  })

  it('refuses a length the model cannot make and a setting the recipe does not have', () => {
    expect(() => recipes.build(settings({ length: 55 }), 'j', loraInfoFor('plain'))).toThrow(/minimum 56|Length/)
    expect(() => recipes.build(settings({ length: 100 }), 'j', loraInfoFor('plain'))).toThrow(/plus a multiple of 17/)
    expect(() => recipes.build(settings({ image: EXAMPLE_REF }), 'j', loraInfoFor('plain'))).toThrow(/no setting "image"/)
  })

  it('puts the LoRAs on the Pika adapter like the other video recipes', () => {
    const built = recipes.build(goldenSettings(recipe(EXT), 'loras'), 'j', loraInfoFor('loras'))
    expect(built.graph['5'].inputs.model).toEqual(['studio_lora_2', 0])
  })
})

describe('the server check of an extension', () => {
  const lists = modelListsFromFixture()
  it('passes with the uploaded clip, and with no clip yet', () => {
    const built = recipes.build(settings(), 'j', loraInfoFor('plain'))
    expect(recipes.check(built.graph, objectInfo, lists, 's')).toEqual({ serverId: 's', ok: true, missingNodes: [], missingModels: [], badValues: [] })
    const s = settings()
    delete s.values.clip
    const empty = recipes.build(s, 'j', loraInfoFor('plain'))
    expect(recipes.check(empty.graph, objectInfo, lists, 's').ok).toBe(true)
  })
  it('asks for the nodes the server lacks and does not take another file name for the clip', () => {
    const built = recipes.build(settings(), 'j', loraInfoFor('plain'))
    const info = clone(objectInfo)
    delete info.ConcatenateVideo
    expect(recipes.check(built.graph, info, lists, 's').missingNodes).toEqual(['ConcatenateVideo'])
    const other = clone(built.graph)
    other['20'].inputs.file = 'somewhere/else.mp4'
    expect(recipes.check(other, objectInfo, lists, 's').badValues).toEqual([
      expect.objectContaining({ node: '20', input: 'file', reason: expect.stringMatching(/not one of the choices|file name/) })
    ])
  })
})

describe('the clip in the settings of a request', () => {
  const base = (values: Record<string, unknown>) => ({ recipeId: EXT, recipeVersion: 1, variantId: 'default', values, models: {}, loras: [] })
  it('takes a clip reference or nothing, and no other text', () => {
    expect(parseJobSettings(base({ prompt: 'x', clip: EXAMPLE_CLIP })).values.clip).toBe(EXAMPLE_CLIP)
    expect(parseJobSettings(base({ prompt: 'x', clip: '' })).values.clip).toBe('')
    for (const bad of [EXAMPLE_REF, 'clip:abc', `clip:${'c'.repeat(64)}.mp4`, '../x.mp4', 5]) {
      expect(() => parseJobSettings(base({ clip: bad }))).toThrow(/clip must be a clip stored by RulZ Render|must be text or a number/)
    }
    // a picture setting takes a picture reference only
    expect(() => parseJobSettings(base({ image: EXAMPLE_CLIP }))).toThrow(/picture stored by RulZ Render/)
  })
  it('a look keeps no clip (as it keeps no picture or mask)', () => {
    const look = parseLook({ name: 'x', settings: base({ prompt: 'p', seed: 1, image: EXAMPLE_REF, mask: EXAMPLE_REF, clip: EXAMPLE_CLIP, length: 90 }) })
    expect(look.settings.values).toEqual({ length: 90 })
  })
})
