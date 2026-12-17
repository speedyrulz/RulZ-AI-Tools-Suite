// Shared by the recipe tests: paths, fixtures, and the fixed settings of the golden cases.
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import type { JobSettings, LoraInfo, Recipe } from '@shared/types'
import { createRecipes } from '../src/main/recipes'

const here = dirname(fileURLToPath(import.meta.url))
export const RECIPES_DIR = join(here, '..', 'recipes')
export const FIXTURES_DIR = join(here, 'fixtures')

export const recipes = createRecipes(RECIPES_DIR)
export const objectInfo = JSON.parse(readFileSync(join(FIXTURES_DIR, 'object_info.json'), 'utf8')) as Record<string, unknown>

export const RECIPE_IDS = ['ideogram46-t2i', 'krea2-turbo-t2i', 'minimax-h3-image-t2i', 'moss-image-t2i', 'qwen21-t2i', 'qwen21-turbo-t2i']
/** M4: the video recipes (text, one reference picture, and extending a clip). */
export const VIDEO_IDS = ['minimax-h3-video-r2v', 'minimax-h3-video-t2v', 'minimax-h3-video-extend']
export const GOLDEN_IDS = [...RECIPE_IDS, ...VIDEO_IDS]
export const EXAMPLE_REF = `input:${'b'.repeat(64)}`
export const EXAMPLE_CLIP = `clip:${'c'.repeat(64)}`
export const GOLDEN_CASES = ['plain', 'loras', 'combined'] as const
export type GoldenCase = (typeof GOLDEN_CASES)[number]

export const EXAMPLE_LORA = 'example_lora.safetensors'
export const EXAMPLE_COMBINED = 'example_combined.safetensors'
export const EXTRA_FILES = [EXAMPLE_LORA, EXAMPLE_COMBINED]

export function info(file: string, adapter: LoraInfo['adapter']): LoraInfo {
  return { file, familySource: 'unknown', adapter, triggers: [], triggerSource: 'none' }
}

export function loraInfoFor(c: GoldenCase): (file: string) => LoraInfo | undefined {
  return (file) => {
    if (file === EXAMPLE_COMBINED) return info(file, c === 'combined' ? 'rulz-combined' : 'lokr')
    if (file === EXAMPLE_LORA) return info(file, 'lora')
    return undefined
  }
}

/** The fixed settings of a golden case for one recipe. Only params the recipe has are set. */
export function goldenSettings(recipe: Recipe, c: GoldenCase): JobSettings {
  const variant = recipe.variants[0]
  const has = (k: string): boolean => recipe.params.some((p) => p.key === k)
  const values: JobSettings['values'] = { prompt: 'a red bicycle leaning on a brick wall', seed: 123456789 }
  if (c !== 'plain') {
    values.seed = 42
    if (has('width')) { values.width = recipe.sizes[1][0]; values.height = recipe.sizes[1][1] }
    if (has('steps')) values.steps = 12
    if (has('negative')) values.negative = 'blurry, low quality'
    if (has('guidance')) values.guidance = 2.5
    if (has('length')) values.length = 90
  }
  if (has('image')) values.image = EXAMPLE_REF
  if (has('clip')) values.clip = EXAMPLE_CLIP
  const loras: JobSettings['loras'] =
    c === 'loras'
      ? [
          { file: EXAMPLE_LORA, strength: 0.8, triggers: ['exmpl', 'Example Style'] },
          { file: EXAMPLE_COMBINED, strength: 0.5, triggers: ['example style', 'bicycle', 'blue tint'] }
        ]
      : c === 'combined'
        ? [
            { file: EXAMPLE_LORA, strength: 1, triggers: [] },
            { file: EXAMPLE_COMBINED, strength: 0.65, triggers: ['rzcmb'] }
          ]
        : []
  return { recipeId: recipe.id, recipeVersion: recipe.version, variantId: variant.id, values, models: {}, loras }
}

/** Model lists as a server would answer them, made from the fixture's combo options. */
export function modelListsFromFixture(): Record<string, string[]> {
  const list = (cls: string, input: string): string[] => {
    const spec = (objectInfo[cls] as { input: { required: Record<string, [unknown]> } }).input.required[input][0]
    return spec as string[]
  }
  return {
    diffusion_models: list('UNETLoader', 'unet_name'),
    text_encoders: list('CLIPLoader', 'clip_name'),
    vae: list('VAELoader', 'vae_name'),
    // the Pika adapter is a "loras" model too (its node declares the list as COMBO,STRING)
    loras: [...list('LoraLoaderModelOnly', 'lora_name'), 'h3video/pika_h3_flex_ref2va_v1_bf16.safetensors']
  }
}

export function recipe(id: string): Recipe {
  const r = recipes.get(id)
  if (!r) throw new Error('no recipe ' + id)
  return r
}
