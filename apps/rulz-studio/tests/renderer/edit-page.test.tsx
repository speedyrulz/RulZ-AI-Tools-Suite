import type { InputInfo, LibraryItem } from '@shared/types'
import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { MaskBuffer } from '@renderer/components/edit/maskBuffer'
import { TooltipProvider } from '@renderer/components/ui'
import { NavRail } from '@renderer/components/shell/NavRail'
import { fakeRef, sampleSettings } from '@renderer/dev/fakeStudio'
import { EMPTY_MASK_MESSAGE, SOURCE_GONE_MESSAGE } from '@renderer/lib/edit'
import { EditPage } from '@renderer/pages/EditPage'
import { CreatePage } from '@renderer/pages/CreatePage'
import { useApp } from '@renderer/stores/app'
import { useCatalog } from '@renderer/stores/catalog'
import { useCreate } from '@renderer/stores/create'
import { carryFromItem, resetEditModule, setMaskExporter, useEdit } from '@renderer/stores/edit'
import { boot, teardown, type Harness } from './helpers'

// Same trick as smoke.test.tsx: renderToString reads each store's current state.
vi.mock('zustand', async (importOriginal) => {
  const z = await importOriginal<typeof import('zustand')>()
  return {
    ...z,
    create: () => (init: never) => {
      const api = z.createStore(init)
      const live = { ...api, getInitialState: api.getState }
      const hook = (selector: (s: unknown) => unknown) => z.useStore(live as never, selector as never)
      return Object.assign(hook, api)
    }
  }
})

const html = (el: () => ReturnType<typeof createElement>): string =>
  renderToString(createElement(TooltipProvider, null, createElement(el))).replaceAll('<!-- -->', '')

let h: Harness
const edit = () => useEdit.getState()
const recipe = (id: string) => useCatalog.getState().recipes.find((r) => r.id === id)!
const info = (text: string, width = 1000, height = 800, kind: InputInfo['kind'] = 'image'): InputInfo => ({ ref: fakeRef(text), kind, width, height, bytes: 10 })

/** A gallery item made with the given recipe. */
function itemOf(recipeId: string, extra: Partial<LibraryItem> = {}): LibraryItem {
  const base = h.fake.fake.state.items[0]
  const settings = sampleSettings(recipe(recipeId), 77, 'a lighthouse on a cliff')
  const item: LibraryItem = { ...structuredClone(base), id: `item-${recipeId}`, settings, family: recipe(recipeId).family, recipeLabel: recipe(recipeId).label, width: 1000, height: 800, ...extra }
  h.fake.fake.state.items.push(item)
  return item
}

beforeEach(async () => {
  h = await boot()
  useEdit.setState(useEdit.getInitialState(), true)
  resetEditModule()
})
afterEach(() => {
  setMaskExporter(null)
  resetEditModule()
  teardown()
})

describe('the Edit page', () => {
  it('renders with the fake API: tabs, source card, model, one start button', () => {
    edit().ensureRecipe()
    const out = html(EditPage)
    for (const text of ['Image to image', 'Inpaint', 'Upscale', 'Edit with a prompt', 'Open a picture...', 'No picture yet', 'Krea 2', 'Seed', 'Ctrl+Enter', 'Nothing rendering yet', 'No picture to edit']) {
      expect(out).toContain(text)
    }
    expect(out).toContain('Denoise')
  })

  it('shows the Not tested yet badge for a recipe marked untested', () => {
    edit().ensureRecipe()
    expect(html(EditPage)).not.toContain('Not tested yet')
    edit().selectRecipe('minimax-h3-image-i2i')
    expect(html(EditPage)).toContain('Not tested yet')
  })

  it('has an Edit page in the navigation after Create', () => {
    const out = html(NavRail)
    expect(out.indexOf('aria-label="Create"')).toBeGreaterThan(-1)
    expect(out.indexOf('aria-label="Edit"')).toBeGreaterThan(out.indexOf('aria-label="Create"'))
  })

  it('shows the inpaint settings and the upscale choices on their tabs', () => {
    edit().setTab('inpaint')
    let out = html(EditPage)
    expect(out).toContain('Grow the mask')
    expect(out).toContain('Soft edge')
    edit().setTab('upscale')
    out = html(EditPage)
    for (const text of ['1.5x', '2x', '3x', '4x', 'Second pass with the picture']) expect(out).toContain(text)
    edit().setTab('edit')
    out = html(EditPage)
    expect(out).toContain('Say what to change')
    expect(out).toContain('Qwen-Image 2.1')
  })

  it('offers Edit with a prompt only when its recipe exists', () => {
    useCatalog.setState({ recipes: useCatalog.getState().recipes.filter((r) => r.task !== 'edit') })
    edit().ensureRecipe()
    expect(html(EditPage)).not.toContain('Edit with a prompt')
  })

  it('shows the lowered-size message for a big upscale', () => {
    edit().setSource(info('big', 2000, 1500))
    edit().setTab('upscale')
    edit().setUpscaleFactor(4)
    expect(html(EditPage)).toContain('the second pass cannot fit more')
    edit().setSecondPass(false)
    expect(html(EditPage)).not.toContain('the second pass cannot fit more')
  })
})

describe('Create and routing', () => {
  it('Create lists only text-to-image recipes', () => {
    const out = html(CreatePage)
    expect(out).toContain('Krea 2')
    expect(out).not.toContain('image to image')
    expect(out).not.toContain('Upscale model only')
    expect(useCreate.getState().recipeId).toBe('krea2-turbo-t2i')
  })

  it('Use these settings on an edit item opens the Edit page with its recipe and settings', async () => {
    const source = info('source-pic')
    const item = itemOf('krea2-turbo-i2i', { sourceItemId: 'gone-original' })
    item.settings.values = { ...item.settings.values, image: source.ref, denoise: 0.4, prompt: 'a red door' }
    h.fake.fake.state.inputs[source.ref] = source
    useCreate.getState().applyItem(item)
    await vi.waitFor(() => expect(edit().source?.ref).toBe(source.ref))
    expect(useApp.getState().page).toBe('edit')
    expect(edit().tab).toBe('image-to-image')
    expect(edit().recipeId).toBe('krea2-turbo-i2i')
    expect(edit().values).toMatchObject({ denoise: 0.4, prompt: 'a red door' })
    expect(edit().source).toMatchObject({ width: 1000, height: 800, itemId: 'gone-original' })
    expect(useCreate.getState().recipeId).toBe('krea2-turbo-t2i')
  })

  it('Use these settings on a text-to-image item still opens Create', () => {
    useCreate.getState().applyItem(h.fake.fake.state.items[0])
    expect(useApp.getState().page).toBe('create')
    expect(edit().source).toBeNull()
  })

  it('reopening an edit whose input is gone says so and leaves the source empty', async () => {
    const item = itemOf('krea2-turbo-i2i')
    item.settings.values = { ...item.settings.values, image: fakeRef('not stored') }
    await edit().openEditItem(item)
    expect(edit().source).toBeNull()
    expect(edit().sourceNote).toBe(SOURCE_GONE_MESSAGE)
    expect(html(EditPage).replaceAll('&#x27;', "'")).toContain(SOURCE_GONE_MESSAGE)
    expect(edit().recipeId).toBe('krea2-turbo-i2i')
  })

  it('reopening an inpaint asks the painter to load its stored mask', async () => {
    const source = info('src2')
    const mask = info('mask2', 1000, 800, 'mask')
    h.fake.fake.state.inputs[source.ref] = source
    h.fake.fake.state.inputs[mask.ref] = mask
    const item = itemOf('krea2-turbo-inpaint')
    item.settings.values = { ...item.settings.values, image: source.ref, mask: mask.ref, maskGrow: 12, maskBlend: 20 }
    await edit().openEditItem(item)
    expect(edit().tab).toBe('inpaint')
    expect(edit().pendingMask).toBe(mask.ref)
    expect(edit().values).toMatchObject({ maskGrow: 12, maskBlend: 20 })
  })
})

describe('opening a gallery picture', () => {
  it('defaults to the recipe of the same flavour and carries prompt, LoRAs and models', async () => {
    const item = itemOf('qwen21-turbo-t2i')
    item.settings.loras = [{ file: 'qwen21/example_person.safetensors', strength: 0.8, triggers: ['examplewoman'] }]
    await edit().openWithItem(item, 'image-to-image')
    expect(edit().recipeId).toBe('qwen21-turbo-i2i')
    expect(edit().values.prompt).toBe('a lighthouse on a cliff')
    expect(edit().loras.map((l) => l.file)).toEqual(['qwen21/example_person.safetensors'])
    expect(edit().models.diffusion).toBe('qwen21/example-qwen21-turbo.safetensors')
    expect(edit().source).toMatchObject({ itemId: item.id, width: 1000, height: 800 })
    expect(useApp.getState().page).toBe('edit')
    await edit().openWithItem(itemOf('qwen21-base-t2i'), 'image-to-image')
    expect(edit().recipeId).toBe('qwen21-base-i2i')
  })

  it('starts the prompt empty on Edit with a prompt: a picture description is not an instruction', async () => {
    await edit().openWithItem(itemOf('qwen21-turbo-t2i'), 'edit')
    expect(edit().recipeId).toBe('qwen21-turbo-edit')
    expect(edit().values.prompt ?? '').toBe('')
  })

  it('keeps the two kinds of prompt apart when switching tabs', () => {
    edit().ensureRecipe()
    edit().setValue('prompt', 'a red door')
    edit().setTab('edit')
    expect(edit().values.prompt).toBe('')
    edit().setValue('prompt', 'make the door blue')
    edit().setTab('image-to-image')
    expect(edit().values.prompt).toBe('a red door')
    edit().setTab('edit')
    expect(edit().values.prompt).toBe('make the door blue')
  })

  it('a family that does not match carries nothing', () => {
    const rec = recipe('krea2-turbo-i2i')
    const item = itemOf('qwen21-turbo-t2i')
    const carry = carryFromItem(rec, item, recipe('qwen21-turbo-t2i'), 'image-to-image')
    expect(carry.values).toEqual({})
    expect(carry.loras).toEqual([])
  })

  it('a new source clears the mask', () => {
    edit().setSource(info('a'))
    edit().mask!.beginStroke()
    edit().mask!.stamp(10, 10, 5, false)
    edit().mask!.endStroke()
    edit().markMask()
    expect(edit().maskPainted).toBe(true)
    edit().setSource(info('b'))
    expect(edit().maskPainted).toBe(false)
    expect(edit().mask!.isEmpty()).toBe(true)
  })

  it('opens a picked file, or does nothing when the dialog is cancelled', async () => {
    expect(await edit().openFile()).toBe(false)
    h.fake.fake.state.nextPick = info('picked', 640, 480)
    expect(await edit().openFile()).toBe(true)
    expect(edit().source).toMatchObject({ width: 640, height: 480, itemId: null })
    expect(edit().recipeId).toBe('krea2-turbo-i2i')
  })
})

describe('starting an edit', () => {
  it('submits an image-to-image batch with the picture, size and sourceItemId', async () => {
    await edit().openWithItem(itemOf('krea2-turbo-t2i', { id: 'src-item' }), 'image-to-image')
    edit().setValue('denoise', 0.5)
    edit().setSeedMode('fixed')
    edit().setSeed(5)
    edit().setCount(2)
    expect(await edit().start()).toBe(true)
    const req = h.fake.fake.state.submitted.at(-1)!
    expect(req.settings.recipeId).toBe('krea2-turbo-i2i')
    expect(req.settings.values).toMatchObject({ image: edit().source!.ref, denoise: 0.5, width: 992, height: 800, seed: 5 })
    expect(req).toMatchObject({ count: 2, seedMode: 'fixed', sourceItemId: 'src-item' })
    expect(edit().batchId).not.toBeNull()
    expect(h.errors).toEqual([])
  })

  it('refuses an empty mask in plain words and sends nothing', async () => {
    edit().setSource(info('p'))
    edit().setTab('inpaint')
    expect(await edit().start()).toBe(false)
    expect(h.errors).toEqual([EMPTY_MASK_MESSAGE])
    expect(h.fake.fake.state.submitted).toHaveLength(0)
  })

  it('stores the painted mask and puts its ref in the request', async () => {
    edit().setSource(info('p'))
    edit().setTab('inpaint')
    const m = edit().mask!
    m.beginStroke()
    m.line(100, 100, 300, 100, 20, false)
    m.endStroke()
    edit().markMask()
    let exported: MaskBuffer | null = null
    // The test runner has no canvas: a stand-in makes the PNG header of the right size.
    setMaskExporter(async (mask) => {
      exported = mask
      const png = new Uint8Array(33)
      const dv = new DataView(png.buffer)
      dv.setUint32(16, mask.width)
      dv.setUint32(20, mask.height)
      return png
    })
    expect(await edit().start()).toBe(true)
    expect(exported).toBe(m)
    const req = h.fake.fake.state.submitted.at(-1)!
    const stored = h.fake.fake.state.inputs[String(req.settings.values.mask)]
    expect(stored).toMatchObject({ kind: 'mask', width: 1000, height: 800 })
    expect(req.settings.values).toMatchObject({ image: edit().source!.ref, maskGrow: 8, maskBlend: 32 })
  })

  it('sends nothing when the source changes while the mask is being saved', async () => {
    edit().setSource(info('first'))
    edit().setTab('inpaint')
    const m = edit().mask!
    m.beginStroke()
    m.stamp(100, 100, 20, false)
    m.endStroke()
    edit().markMask()
    let release: () => void = () => undefined
    setMaskExporter(async (mask) => {
      await new Promise<void>((res) => (release = res))
      const png = new Uint8Array(33)
      const dv = new DataView(png.buffer)
      dv.setUint32(16, mask.width)
      dv.setUint32(20, mask.height)
      return png
    })
    const run = edit().start()
    await vi.waitFor(() => expect(edit().submitting).toBe(true))
    await vi.waitFor(() => expect(typeof release).toBe('function'))
    edit().setSource(info('second'))
    release()
    expect(await run).toBe(false)
    expect(h.fake.fake.state.submitted).toHaveLength(0)
    expect(edit().submitting).toBe(false)
  })

  it('sends nothing when the mask is painted on while it is being saved', async () => {
    edit().setSource(info('first'))
    edit().setTab('inpaint')
    const m = edit().mask!
    m.beginStroke()
    m.stamp(100, 100, 20, false)
    m.endStroke()
    edit().markMask()
    let release: () => void = () => undefined
    setMaskExporter(async () => {
      await new Promise<void>((res) => (release = res))
      const png = new Uint8Array(33)
      const dv = new DataView(png.buffer)
      dv.setUint32(16, 1000)
      dv.setUint32(20, 800)
      return png
    })
    const run = edit().start()
    await vi.waitFor(() => expect(typeof release).toBe('function'))
    m.beginStroke()
    m.stamp(400, 400, 20, false)
    m.endStroke()
    release()
    expect(await run).toBe(false)
    expect(h.fake.fake.state.submitted).toHaveLength(0)
  })

  it('refuses a picture too long and thin for the recipe before sending', async () => {
    edit().setSource(info('thin', 8192, 16))
    edit().ensureRecipe()
    expect(await edit().start()).toBe(false)
    expect(h.errors[0]).toContain('too long and thin')
    expect(h.fake.fake.state.submitted).toHaveLength(0)
  })

  it('refuses without a picture', async () => {
    edit().ensureRecipe()
    expect(await edit().start()).toBe(false)
    expect(h.errors).toEqual(['Open a picture first'])
  })

  it('upscale without the second pass sends the upscale-model recipe', async () => {
    edit().setSource(info('u', 500, 400))
    edit().setTab('upscale')
    edit().setSecondPass(false)
    expect(edit().recipeId).toBe('upscale-model')
    edit().setUpscaleFactor(3)
    expect(await edit().start()).toBe(true)
    const req = h.fake.fake.state.submitted.at(-1)!
    expect(req.settings.recipeId).toBe('upscale-model')
    expect(req.settings.values).toMatchObject({ width: 1504, height: 1200 })
    edit().setSecondPass(true)
    expect(edit().recipeId).toBe('krea2-turbo-upscale')
    expect(edit().values.denoise).toBe(0.3)
  })

  it('blocks the start when no server can run the recipe', async () => {
    const [s1, s2] = h.fake.fake.state.servers
    for (const s of [s1, s2]) h.fake.fake.setMissing(s.id, [{ folder: 'diffusion_models', file: 'krea2/x.safetensors' }])
    edit().setSource(info('p'))
    edit().ensureRecipe()
    expect(await edit().start()).toBe(false)
    expect(h.fake.fake.state.submitted).toHaveLength(0)
  })
})
