import type { BatchRequest, LibraryItem, RecipeSummary } from '@shared/types'
import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { BulkList, BulkUpscaleDialog, resultLine } from '@renderer/components/gallery/BulkUpscale'
import { api } from '@renderer/lib/api'
import {
  BULK_UPSCALE_MAX,
  bulkRequest,
  carriesInstruction,
  oneAtATime,
  planBulkUpscale,
  sendBulkUpscale,
  type BulkOptions,
  type BulkPlan,
  type ReadyPlan
} from '@renderer/lib/bulkUpscale'
import { itemSetup } from '@renderer/lib/edit'
import { useCatalog } from '@renderer/stores/catalog'
import { boot, teardown, type Harness } from './helpers'

let h: Harness
let recipes: RecipeSummary[]
let base: LibraryItem

beforeEach(async () => {
  h = await boot()
  recipes = useCatalog.getState().recipes
  base = h.fake.fake.state.items.find((i) => i.kind === 'image' && i.settings.recipeId === 'krea2-turbo-t2i')!
})
afterEach(teardown)

const picture = (id: string, patch: Partial<LibraryItem> = {}, recipeId = 'krea2-turbo-t2i', settings: Partial<LibraryItem['settings']> = {}): LibraryItem => ({
  ...base,
  id,
  kind: 'image',
  width: 1024,
  height: 1024,
  ...patch,
  settings: {
    ...base.settings,
    recipeId,
    variantId: 'turbo',
    values: { prompt: `prompt of ${id}`, negative: 'blurry', seed: 1, width: 1024, height: 1024 },
    models: {},
    loras: [{ file: 'krea2/example_style.safetensors', strength: 0.8, triggers: ['examplestyle'] }],
    ...settings
  }
})

const options = (patch: Partial<BulkOptions> = {}): BulkOptions => ({ recipes, files: {}, loras: [], factor: 2, secondPass: true, denoise: 0.45, ...patch })
const plan = (items: (LibraryItem | null)[], patch: Partial<BulkOptions> = {}): BulkPlan[] =>
  planBulkUpscale(items.map((item, i) => ({ id: item?.id ?? `gone${i}`, item })), options(patch))
const ready = (p: BulkPlan): ReadyPlan => {
  if (!p.ok) throw new Error(p.reason)
  return p
}
const reason = (p: BulkPlan): string => (p.ok ? '' : p.reason)
const info = (width = 1024, height = 1024) => ({ ref: 'input:' + 'a'.repeat(64), kind: 'image' as const, width, height, bytes: 1 })

describe('bulk upscale plan', () => {
  it('only scales an upscale that carries an edit instruction along', async () => {
    const values = { prompt: 'make the shirt blue' }
    const edit = picture('e', {}, 'qwen21-turbo-edit', { values })
    const up = picture('u', { sourceItemId: 'e' }, 'krea2-turbo-t2i', { values })
    const other = picture('o', { sourceItemId: 'e' })
    const get = async (id: string): Promise<LibraryItem | null> => (id === 'e' ? edit : null)
    expect(await carriesInstruction(up, recipes, get)).toBe(true)
    expect(await carriesInstruction(other, recipes, get)).toBe(false)
    expect(await carriesInstruction(up, recipes, async () => null)).toBe(false)
    const [p] = planBulkUpscale([{ id: 'u', item: up, instruction: true }], options())
    expect(ready(p)).toMatchObject({ plain: true, setup: { loras: [] } })
  })

  it('skips WebP, which the input folder does not take', () => {
    expect(reason(plan([picture('w', { file: 'x/w.webp' })])[0])).toContain('WebP')
  })

  it("keeps each picture's prompt, negative prompt, LoRAs and family", () => {
    const [a] = plan([picture('a')])
    expect(ready(a)).toMatchObject({ recipe: { id: 'krea2-turbo-upscale' }, width: 2048, height: 2048, plain: false })
    expect(ready(a).setup.values).toMatchObject({ prompt: 'prompt of a', denoise: 0.45 })
    expect(ready(a).setup.loras).toEqual([{ file: 'krea2/example_style.safetensors', strength: 0.8, triggers: ['examplestyle'] }])
  })

  it("never takes another family's recipe: the plain one is used instead", () => {
    const list = plan([
      picture('qwen', {}, 'qwen21-turbo-t2i'),
      picture('unknown', {}, 'not-installed'),
      picture('flow', {}, 'krea2-turbo-t2i', { workflow: { id: 'w', name: 'w' } as never }),
      picture('edit', {}, 'qwen21-turbo-edit')
    ])
    for (const p of list) {
      expect(ready(p).recipe.id).toBe('upscale-model')
      expect(ready(p).setup.loras).toEqual([])
      expect(ready(p).setup.values.prompt).toBeUndefined()
    }
  })

  it('uses the plain recipe for all with the detail pass off', () => {
    expect(ready(plan([picture('a')], { secondPass: false })[0]).recipe.id).toBe('upscale-model')
  })

  it('skips clips, grids, pictures that are gone and pictures that would not get larger', () => {
    const list = plan([picture('v', { kind: 'video' }), picture('g', { kind: 'grid' }), null, picture('big', { width: 2048, height: 2048 })])
    expect(list.map((p) => p.ok)).toEqual([false, false, false, false])
    expect(reason(list[0])).toContain('clip')
    expect(reason(list[1])).toContain('test grid')
    expect(reason(list[2])).toContain('no longer there')
    expect(reason(list[3])).toContain('4.2 megapixels')
    // without the detail pass there is no megapixel cap
    expect(plan([picture('big', { width: 2048, height: 2048 })], { secondPass: false })[0].ok).toBe(true)
  })

  it('names a missing model or LoRA file, only when the list was read', () => {
    const krea = picture('a')
    const lora = reason(plan([krea], { loras: ['other.safetensors'] })[0])
    expect(lora).toBe('LoRA file missing: krea2/example_style.safetensors')
    expect(reason(plan([krea], { files: { diffusion_models: ['other.safetensors'] } })[0])).toContain('Model file missing: krea2/example-krea2-turbo')
    expect(plan([krea], { files: { diffusion_models: [] }, loras: [] })[0].ok).toBe(true)
  })

  it('skips what needs the plain recipe when it is not installed', () => {
    const list = plan([picture('q', {}, 'qwen21-turbo-t2i'), picture('k')], { recipes: recipes.filter((r) => r.id !== 'upscale-model') })
    expect(reason(list[0])).toBe('The plain upscale recipe is not installed')
    expect(list[1].ok).toBe(true)
  })

  it('takes the request size and ref from the stored copy', () => {
    const p = ready(plan([picture('a')])[0])
    const built = bulkRequest(p, info(800, 640), { factor: 2, gpu: 'both', seed: 7 })
    if (!built.ok) throw new Error(built.message)
    expect(built.request).toMatchObject({ count: 1, seedMode: 'random', sourceItemId: 'a', gpu: 'both' })
    expect(built.request.settings.values).toMatchObject({ image: info().ref, width: 1600, height: 1280, seed: 7 })
  })

  it('setup from an item is what the Edit page opens with', () => {
    const item = picture('a')
    const recipe = recipes.find((r) => r.id === 'krea2-turbo-upscale')!
    const setup = itemSetup(recipe, item, recipes.find((r) => r.id === item.settings.recipeId), 'upscale')
    expect(setup).toMatchObject({ recipeId: recipe.id, values: { prompt: 'prompt of a' } })
    expect(setup.values.width).toBeUndefined()
  })
})

describe('bulk upscale sending', () => {
  const plans = (n: number): ReadyPlan[] => plan(Array.from({ length: n }, (_, i) => picture(`p${i}`))).map(ready)

  it('sends one job per picture in order, and a failure does not stop the others', async () => {
    const sent: BatchRequest[] = []
    const res = await sendBulkUpscale(plans(3), { factor: 2, gpu: 'both' }, {
      fromItem: async (id) => {
        if (id === 'p1') throw new Error('gone')
        return info()
      },
      submit: async (r) => void sent.push(r)
    })
    expect(res).toEqual({ sent: 2, failed: [{ id: 'p1', reason: 'gone' }] })
    expect(sent.map((r) => r.sourceItemId)).toEqual(['p0', 'p2'])
    expect(resultLine(res)).toBe('2 pictures added to the queue. 1 failed.')
  })

  it('sends nothing more once told to stop, and refuses more than the limit', async () => {
    const res = await sendBulkUpscale(plans(2), { factor: 2, gpu: 'both' }, { fromItem: async () => info(), submit: async () => undefined, stop: () => 'The rental is gone' })
    expect(res.sent).toBe(0)
    expect(res.failed).toHaveLength(2)
    await expect(sendBulkUpscale(plans(BULK_UPSCALE_MAX + 1), { factor: 2, gpu: 'both' }, { fromItem: async () => info(), submit: async () => undefined })).rejects.toThrow('At most 64')
  })

  it('does nothing on a second click while sending', async () => {
    const once = oneAtATime()
    let release = (): void => undefined
    const first = once(() => new Promise<void>((r) => (release = r)))
    expect(once(async () => undefined)).toBeNull()
    release()
    await first
    expect(once(async () => undefined)).not.toBeNull()
  })
})

describe('bulk upscale window', () => {
  it('is not there while closed', () => {
    expect(renderToString(createElement(BulkUpscaleDialog, { ids: ['a'], open: false, onOpenChange: () => undefined }))).toBe('')
  })

  it('lists the new size and recipe, or why a picture is skipped', () => {
    expect(api()).toBe(h.fake)
    const out = renderToString(createElement(BulkList, { plans: plan([picture('a'), null]) })).replaceAll('<!-- -->', '')
    expect(out).toContain('2048 x 2048')
    expect(out).toContain('Skipped. The picture is no longer there')
  })
})

describe('bulk upscale negative prompt', () => {
  it('is kept by a variant that takes one, and no other family gets it', () => {
    const own = recipes.find((r) => r.id === 'krea2-turbo-upscale')!
    const negative = { ...own.params.find((r) => r.key === 'prompt')!, key: 'negative' as const }
    const shown = { ...own, params: [...own.params.filter((r) => r.key !== 'negative'), negative], variants: own.variants.map((v) => ({ ...v, hide: [] })) }
    const [p] = plan([picture('a')], { recipes: recipes.map((r) => (r.id === own.id ? shown : r)) })
    expect(ready(p).setup.values.negative).toBe('blurry')
  })
})
