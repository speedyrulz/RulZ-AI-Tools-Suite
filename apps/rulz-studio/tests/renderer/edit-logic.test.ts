import { describe, expect, it } from 'vitest'
import { EDIT_MAX_MP, EDIT_SIZE_STEP, INPUT_MAX_SIDE, UPSCALE_MAX_OUTPUT_MP, type RecipeSummary } from '@shared/types'
import { MaskBuffer, maskToRgba, MASK_UNDO_LIMIT } from '@renderer/components/edit/maskBuffer'
import { FAKE_RECIPES, fakeRef } from '@renderer/dev/fakeStudio'
import {
  EMPTY_MASK_MESSAGE,
  NO_SOURCE_MESSAGE,
  buildEditRequest,
  canReseed,
  sizeLimits,
  tooThinMessage,
  effectiveSecondPass,
  factorFromSizes,
  fitEditSize,
  pickRecipe,
  recipeStem,
  recipesForTab,
  secondPassChoices,
  textToImageRecipes,
  upscaleSize,
  visibleTabs,
  type EditInput,
  type EditTab
} from '@renderer/lib/edit'
import { groupRecipes, newSeedRequest, variationsRequest } from '@renderer/lib/create'

const recipe = (id: string): RecipeSummary => FAKE_RECIPES.find((r) => r.id === id)!
const SRC = { ref: fakeRef('source'), width: 1000, height: 800 }

function input(tab: EditTab, recipeId: string, over: Partial<EditInput> = {}): EditInput {
  const r = recipe(recipeId)
  return {
    tab,
    recipe: r,
    variantId: r.variants[0].id,
    values: { prompt: 'a red door', denoise: 0.6, maskGrow: 8, maskBlend: 32, steps: 8 },
    models: { ...r.variants[0].models },
    loras: [{ file: 'krea2/example_style.safetensors', strength: 0.8, triggers: ['examplestyle'] }],
    source: SRC,
    maskRef: null,
    seed: 42,
    seedMode: 'fixed',
    count: 2,
    gpu: 'both',
    upscaleFactor: 2,
    secondPass: true,
    ...over
  }
}

describe('edit sizes', () => {
  it('keeps a source under the cap, rounded down to 16, aspect kept', () => {
    expect(fitEditSize(1000, 800)).toEqual({ width: 992, height: 800 })
    expect(fitEditSize(1024, 1024)).toEqual({ width: 1024, height: 1024 })
  })
  it('lowers a big source to at most EDIT_MAX_MP, both sides multiples of the step, aspect close', () => {
    const s = fitEditSize(4000, 3000)
    expect(s.width % EDIT_SIZE_STEP).toBe(0)
    expect(s.height % EDIT_SIZE_STEP).toBe(0)
    expect(s.width * s.height).toBeLessThanOrEqual(EDIT_MAX_MP * 1e6)
    expect(s.width * s.height).toBeGreaterThan(EDIT_MAX_MP * 1e6 * 0.95)
    expect(Math.abs(s.width / s.height - 4 / 3)).toBeLessThan(0.02)
  })
  it('never goes below one step', () => {
    expect(fitEditSize(5, 7)).toEqual({ width: 16, height: 16 })
  })
})

describe('upscale size', () => {
  it('is the source times the factor rounded to the step', () => {
    expect(upscaleSize(1000, 800, 2, true)).toEqual({ width: 2000, height: 1600, lowered: false, message: null })
    const s = upscaleSize(1000, 800, 1.5, true)
    expect(s).toMatchObject({ width: 1504, height: 1200, lowered: false })
  })
  it('lowers a big result with the second pass, keeping the aspect, and says so', () => {
    const s = upscaleSize(2000, 1500, 4, true)
    expect(s.lowered).toBe(true)
    expect(s.width * s.height).toBeLessThanOrEqual(UPSCALE_MAX_OUTPUT_MP * 1e6)
    expect(s.width % EDIT_SIZE_STEP).toBe(0)
    expect(Math.abs(s.width / s.height - 4 / 3)).toBeLessThan(0.02)
    expect(s.message).toBe(`Lowered to ${s.width} x ${s.height} (the second pass cannot fit more)`)
  })
  it('without the second pass the megapixel cap does not apply, only the side limit', () => {
    const s = upscaleSize(2000, 1500, 4, false)
    expect(s).toMatchObject({ width: 8000, height: 6000, lowered: false })
    const big = upscaleSize(4000, 2000, 4, false)
    expect(big.lowered).toBe(true)
    expect(big.width).toBe(INPUT_MAX_SIDE)
    expect(big.height).toBe(4096)
  })
})

describe('recipes per tab', () => {
  it('lists each tab from the recipe task, upscale split by the second pass', () => {
    expect(recipesForTab(FAKE_RECIPES, 'image-to-image').map((r) => r.id)).toEqual(['krea2-turbo-i2i', 'qwen21-base-i2i', 'qwen21-turbo-i2i', 'minimax-h3-image-i2i'])
    expect(recipesForTab(FAKE_RECIPES, 'inpaint').map((r) => r.id)).toEqual(['krea2-turbo-inpaint'])
    expect(recipesForTab(FAKE_RECIPES, 'upscale', true).map((r) => r.id)).toEqual(['krea2-turbo-upscale'])
    expect(recipesForTab(FAKE_RECIPES, 'upscale', false).map((r) => r.id)).toEqual(['upscale-model'])
    expect(recipesForTab(FAKE_RECIPES, 'edit').map((r) => r.id)).toEqual(['qwen21-turbo-edit'])
  })
  it('offers Edit with a prompt only when a recipe for it exists', () => {
    expect(visibleTabs(FAKE_RECIPES)).toEqual(['image-to-image', 'inpaint', 'upscale', 'edit'])
    expect(visibleTabs(FAKE_RECIPES.filter((r) => r.task !== 'edit'))).toEqual(['image-to-image', 'inpaint', 'upscale'])
  })
  it('Create and Test list only text-to-image recipes', () => {
    expect(textToImageRecipes(FAKE_RECIPES).every((r) => r.task === 'text-to-image')).toBe(true)
    expect(textToImageRecipes(FAKE_RECIPES)).toHaveLength(4)
    const groups = groupRecipes(FAKE_RECIPES)
    expect(groups.flatMap((g) => g.recipes).every((r) => r.task === 'text-to-image')).toBe(true)
    expect(groups.map((g) => g.family)).toEqual(['krea2', 'qwen-image-2.1', 'minimax-h3-image'])
  })
  it('the stem names the model flavour', () => {
    expect(recipeStem('qwen21-turbo-t2i')).toBe('qwen21-turbo')
    expect(recipeStem('upscale-model')).toBe('upscale-model')
  })
  it('defaults to the same flavour as the source recipe: turbo stays turbo', () => {
    const c = recipesForTab(FAKE_RECIPES, 'image-to-image')
    expect(pickRecipe(c, { recipeId: 'qwen21-turbo-t2i', family: 'qwen-image-2.1' })?.id).toBe('qwen21-turbo-i2i')
    expect(pickRecipe(c, { recipeId: 'qwen21-base-t2i', family: 'qwen-image-2.1' })?.id).toBe('qwen21-base-i2i')
  })
  it('falls back to the same family, then to the first recipe', () => {
    const c = recipesForTab(FAKE_RECIPES, 'image-to-image')
    expect(pickRecipe(c, { recipeId: 'qwen21-other-t2i', family: 'qwen-image-2.1' })?.id).toBe('qwen21-base-i2i')
    expect(pickRecipe(c, { recipeId: 'something-t2i', family: 'unknown' })?.id).toBe('krea2-turbo-i2i')
    expect(pickRecipe(c)?.id).toBe('krea2-turbo-i2i')
    expect(pickRecipe([])).toBeUndefined()
  })
  it('the second-pass switch follows what the recipes allow', () => {
    expect(secondPassChoices(FAKE_RECIPES)).toEqual({ on: true, off: true })
    const onlyPlain = FAKE_RECIPES.filter((r) => r.id !== 'krea2-turbo-upscale')
    expect(effectiveSecondPass(onlyPlain, true)).toBe(false)
    expect(effectiveSecondPass(FAKE_RECIPES, false)).toBe(false)
  })
  it('a factor is recovered from the sizes of a finished upscale', () => {
    expect(factorFromSizes(1000, 3000)).toBe(3)
    expect(factorFromSizes(1000, 1500)).toBe(1.5)
    expect(factorFromSizes(0, 100)).toBe(2)
  })
})

describe('the batch request of each tab', () => {
  it('image to image: picture ref, denoise, the source size, the seed, models and LoRAs', () => {
    const res = buildEditRequest(input('image-to-image', 'krea2-turbo-i2i', { sourceItemId: 'item-1' }))
    expect(res.ok).toBe(true)
    if (!res.ok) return
    const { request } = res
    expect(request.settings.recipeId).toBe('krea2-turbo-i2i')
    expect(request.settings.values).toMatchObject({ image: SRC.ref, denoise: 0.6, width: 992, height: 800, seed: 42, prompt: 'a red door' })
    expect(request.settings.values.mask).toBeUndefined()
    expect(request.settings.models.diffusion).toBe('krea2/example-krea2-turbo-int8.safetensors')
    expect(request.settings.loras).toEqual([{ file: 'krea2/example_style.safetensors', strength: 0.8, triggers: ['examplestyle'] }])
    expect(request).toMatchObject({ count: 2, seedMode: 'fixed', gpu: 'both', sourceItemId: 'item-1' })
  })
  it('leaves sourceItemId out when the picture came from a file', () => {
    const res = buildEditRequest(input('image-to-image', 'krea2-turbo-i2i'))
    expect(res.ok && 'sourceItemId' in res.request).toBe(false)
  })
  it('inpaint: mask ref, grow and blend, and no size (inpaint never rescales)', () => {
    const maskRef = fakeRef('mask')
    const res = buildEditRequest(input('inpaint', 'krea2-turbo-inpaint', { maskRef }))
    expect(res.ok).toBe(true)
    if (!res.ok) return
    expect(res.request.settings.values).toMatchObject({ image: SRC.ref, mask: maskRef, maskGrow: 8, maskBlend: 32, seed: 42 })
    expect(res.request.settings.values.width).toBeUndefined()
    expect(res.request.settings.values.height).toBeUndefined()
  })
  it('inpaint with an empty mask is refused', () => {
    expect(buildEditRequest(input('inpaint', 'krea2-turbo-inpaint', { maskRef: null }))).toEqual({ ok: false, message: EMPTY_MASK_MESSAGE })
  })
  it('upscale: the size is the source times the factor, lowered with a second pass', () => {
    const res = buildEditRequest(input('upscale', 'krea2-turbo-upscale', { upscaleFactor: 2 }))
    expect(res.ok && res.request.settings.values).toMatchObject({ width: 2000, height: 1600 })
    const big = buildEditRequest(input('upscale', 'krea2-turbo-upscale', { source: { ...SRC, width: 2000, height: 1500 }, upscaleFactor: 4 }))
    expect(big.ok).toBe(true)
    if (!big.ok) return
    expect(Number(big.request.settings.values.width) * Number(big.request.settings.values.height)).toBeLessThanOrEqual(UPSCALE_MAX_OUTPUT_MP * 1e6)
  })
  it('upscale without the second pass uses the upscale-model recipe and no megapixel cap', () => {
    const res = buildEditRequest(input('upscale', 'upscale-model', { source: { ...SRC, width: 2000, height: 1500 }, upscaleFactor: 4, secondPass: false, values: {}, loras: [] }))
    expect(res.ok).toBe(true)
    if (!res.ok) return
    expect(res.request.settings.recipeId).toBe('upscale-model')
    expect(res.request.settings.values).toMatchObject({ image: SRC.ref, width: 8000, height: 6000 })
    expect(res.request.settings.values.denoise).toBeUndefined()
    expect(res.request.settings.values.prompt).toBeUndefined()
  })
  it('edit with a prompt: the picture is the reference, the instruction is the prompt, size from the source', () => {
    const res = buildEditRequest(input('edit', 'qwen21-turbo-edit', { values: { prompt: 'make the shirt blue' }, loras: [] }))
    expect(res.ok && res.request.settings.values).toMatchObject({ image: SRC.ref, prompt: 'make the shirt blue', width: 992, height: 800 })
  })
  it('keeps out values the recipe does not show', () => {
    const res = buildEditRequest(input('image-to-image', 'krea2-turbo-i2i', { values: { prompt: 'x', guidance: 4, bogus: 1 } as never }))
    expect(res.ok && Object.keys(res.request.settings.values).sort()).toEqual(['height', 'image', 'prompt', 'seed', 'width'])
  })
  it('refuses without a picture, and when the recipe takes no picture', () => {
    expect(buildEditRequest(input('image-to-image', 'krea2-turbo-i2i', { source: null }))).toEqual({ ok: false, message: NO_SOURCE_MESSAGE })
    const res = buildEditRequest(input('image-to-image', 'krea2-turbo-t2i' as never))
    expect(res.ok).toBe(false)
  })
})

describe('the mask paint buffer', () => {
  it('a stroke gives white pixels where painted and black elsewhere, at the source size', () => {
    const m = new MaskBuffer(40, 30)
    m.beginStroke()
    m.line(10, 10, 20, 10, 3, false)
    m.endStroke()
    const rgba = maskToRgba(m.data)
    expect(rgba.length).toBe(40 * 30 * 4)
    const px = (x: number, y: number): number[] => Array.from(rgba.slice((y * 40 + x) * 4, (y * 40 + x) * 4 + 4))
    expect(px(15, 10)).toEqual([255, 255, 255, 255])
    expect(px(10, 12)).toEqual([255, 255, 255, 255])
    expect(px(30, 25)).toEqual([0, 0, 0, 255])
    expect(px(15, 20)).toEqual([0, 0, 0, 255])
    // every pixel is opaque and pure white or black
    for (let i = 0; i < rgba.length; i += 4) {
      expect([0, 255]).toContain(rgba[i])
      expect(rgba[i + 3]).toBe(255)
      expect(rgba[i + 1]).toBe(rgba[i])
    }
  })
  it('is empty until something is painted', () => {
    const m = new MaskBuffer(20, 20)
    expect(m.isEmpty()).toBe(true)
    m.beginStroke()
    m.stamp(5, 5, 2, false)
    m.endStroke()
    expect(m.isEmpty()).toBe(false)
  })
  it('the eraser removes paint and the brush stays inside the picture', () => {
    const m = new MaskBuffer(20, 20)
    m.beginStroke()
    m.stamp(0, 0, 6, false)
    m.stamp(19, 19, 6, false)
    m.endStroke()
    expect(m.data[0]).toBe(255)
    expect(m.data[19 * 20 + 19]).toBe(255)
    m.beginStroke()
    m.stamp(0, 0, 10, true)
    m.endStroke()
    expect(m.data[0]).toBe(0)
    expect(m.data[19 * 20 + 19]).toBe(255)
  })
  it('invert swaps white and black, clear empties, and undo takes each back', () => {
    const m = new MaskBuffer(10, 10)
    m.beginStroke()
    m.stamp(5, 5, 2, false)
    m.endStroke()
    const painted = m.data.filter((v) => v === 255).length
    m.invert()
    expect(m.data.filter((v) => v === 255).length).toBe(100 - painted)
    expect(m.undo()).toBe(true)
    expect(m.data.filter((v) => v === 255).length).toBe(painted)
    m.clear()
    expect(m.isEmpty()).toBe(true)
    expect(m.undo()).toBe(true)
    expect(m.data.filter((v) => v === 255).length).toBe(painted)
    expect(m.undo()).toBe(true)
    expect(m.isEmpty()).toBe(true)
    expect(m.undo()).toBe(false)
  })
  it('keeps at least 20 undo steps', () => {
    expect(MASK_UNDO_LIMIT).toBeGreaterThanOrEqual(20)
    const m = new MaskBuffer(200, 10)
    for (let i = 0; i < 25; i++) {
      m.beginStroke()
      m.stamp(4 + i * 7, 5, 2, false)
      m.endStroke()
    }
    let steps = 0
    while (m.undo()) steps++
    expect(steps).toBe(25)
    expect(m.isEmpty()).toBe(true)
  })
  it('a stroke that changed nothing is not an undo step', () => {
    const m = new MaskBuffer(10, 10)
    m.beginStroke()
    m.stamp(5, 5, 2, true)
    m.endStroke()
    expect(m.canUndo).toBe(false)
  })
  it('loads a stored mask at the same size only', () => {
    const m = new MaskBuffer(4, 2)
    m.load([0, 255, 200, 10, 0, 0, 255, 255])
    expect(Array.from(m.data)).toEqual([0, 255, 255, 0, 0, 0, 255, 255])
    expect(() => m.load([1, 2, 3])).toThrow()
  })
})

describe('sizes inside the recipe limits', () => {
  const i2i = sizeLimits(recipe('krea2-turbo-i2i'))
  const up = sizeLimits(recipe('krea2-turbo-upscale'))
  it('reads the limits from the recipe parameters', () => {
    expect(i2i).toMatchObject({ minW: 256, maxW: 4096, minH: 256, maxH: 4096 })
  })
  it('raises a small picture to the recipe minimum', () => {
    expect(fitEditSize(200, 200, EDIT_MAX_MP, i2i)).toEqual({ width: 256, height: 256 })
  })
  it('lowers a wide picture to the recipe maximum, aspect kept', () => {
    const s = fitEditSize(5000, 400, EDIT_MAX_MP, i2i)
    expect(s.width).toBe(4096)
    expect(s.height).toBeGreaterThanOrEqual(256)
    expect(s.error).toBeUndefined()
  })
  it('reports a picture whose aspect cannot fit', () => {
    const s = fitEditSize(8192, 16, EDIT_MAX_MP, i2i)
    expect(s.error).toBe(tooThinMessage(8192, 16))
  })
  it('keeps an upscale with the second pass inside 64..8192', () => {
    const s = upscaleSize(8192, 256, 4, true, up)
    expect(s.error).toBeUndefined()
    expect(s.width).toBeLessThanOrEqual(8192)
    expect(s.height).toBeGreaterThanOrEqual(64)
    expect(s.width * s.height).toBeLessThanOrEqual(UPSCALE_MAX_OUTPUT_MP * 1e6)
  })
  it('refuses to build a request for a picture that is too long and thin', () => {
    const res = buildEditRequest(input('image-to-image', 'krea2-turbo-i2i', { source: { ...SRC, width: 8192, height: 16 } }))
    expect(res).toEqual({ ok: false, message: tooThinMessage(8192, 16) })
  })
  it('builds a request at the limit size', () => {
    const res = buildEditRequest(input('image-to-image', 'krea2-turbo-i2i', { source: { ...SRC, width: 200, height: 200 } }))
    expect(res.ok && res.request.settings.values).toMatchObject({ width: 256, height: 256 })
  })
})

describe('Same with a new seed and Variations on an edit', () => {
  const item = (extra: object = {}) =>
    ({ settings: { recipeId: 'krea2-turbo-i2i', recipeVersion: 1, variantId: 'int8', values: { image: SRC.ref, seed: 1 }, models: {}, loras: [] }, server: { id: 's1' }, sourceItemId: 'orig', ...extra }) as never
  it('keep the source item and the stored input refs', () => {
    for (const req of [newSeedRequest(item(), ['s1'], () => 0.5), variationsRequest(item(), ['s1'], () => 0.5)]) {
      expect(req.sourceItemId).toBe('orig')
      expect(req.settings.values.image).toBe(SRC.ref)
    }
  })
  it('add no sourceItemId to a picture without one', () => {
    expect('sourceItemId' in newSeedRequest(item({ sourceItemId: undefined }), ['s1'])).toBe(false)
  })
  it('are offered only for recipes with a seed', () => {
    expect(canReseed(recipe('krea2-turbo-i2i'))).toBe(true)
    expect(canReseed(recipe('upscale-model'))).toBe(false)
  })
})
