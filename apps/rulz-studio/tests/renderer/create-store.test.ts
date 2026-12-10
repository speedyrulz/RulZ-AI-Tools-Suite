import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { OFFLINE_NOTE, canGenerate, enabledTriggers, loraNote, sentPromptPreview, toLoraPicks } from '@renderer/lib/create'
import { useApp } from '@renderer/stores/app'
import { useCatalog } from '@renderer/stores/catalog'
import { batchResults, resetCreateModule, useCreate } from '@renderer/stores/create'
import { bootStores } from '@renderer/stores/events'
import { useServers } from '@renderer/stores/servers'
import { boot, teardown, type Harness } from './helpers'

let h: Harness
const create = () => useCreate.getState()
const lora = (part: string) => useCatalog.getState().loras.find((l) => l.file.includes(part))!

beforeEach(async () => {
  h = await boot()
})
afterEach(teardown)

describe('starting up', () => {
  it('opens the first recipe with its variant defaults and only the parameters it shows', () => {
    const s = create()
    expect(s.ready).toBe(true)
    expect(s.recipeId).toBe('krea2-turbo-t2i')
    expect(s.variantId).toBe('int8')
    expect(s.models.diffusion).toBe('krea2/example-krea2-turbo-int8.safetensors')
    expect(s.values).toMatchObject({ steps: 8, width: 1024, height: 1024 })
    expect(s.values.negative).toBeUndefined()
    expect(s.values.guidance).toBeUndefined()
    expect(s.checks).toHaveLength(2)
  })
  it('loads the model folders of the recipe slots', () => {
    expect(useCatalog.getState().files.diffusion_models).toContain('qwen21/example-qwen21-base.safetensors')
    expect(useCatalog.getState().files.loras).toHaveLength(6)
  })
})

describe('recipes and variants', () => {
  it('switching recipe loads its defaults and keeps the prompt', () => {
    create().setValue('prompt', 'a lighthouse')
    create().selectRecipe('qwen21-base-t2i')
    const s = create()
    expect(s.recipeId).toBe('qwen21-base-t2i')
    expect(s.values.prompt).toBe('a lighthouse')
    expect(s.values.steps).toBe(30)
    expect(s.values.negative).toBe('')
    expect(s.values.width).toBe(1328)
  })
  it('remembers what was chosen on a recipe while switching back and forth', () => {
    create().selectRecipe('minimax-h3-image-t2i')
    create().selectVariant('turbo')
    expect(create().values.steps).toBe(8)
    create().selectRecipe('krea2-turbo-t2i')
    create().selectRecipe('minimax-h3-image-t2i')
    expect(create().variantId).toBe('turbo')
  })
  it('a variant change swaps the model files', () => {
    create().selectVariant('nvfp4')
    expect(create().models.diffusion).toBe('krea2/example-krea2-turbo-nvfp4.safetensors')
  })
})

describe('LoRA stack', () => {
  it('adds, changes strength, toggles trigger words and removes', () => {
    create().addLora(lora('example_person'))
    create().addLora(lora('example_person'))
    expect(create().loras).toHaveLength(1)
    create().setStrength(lora('example_person').file, 5)
    expect(create().loras[0].strength).toBe(2)
    create().setStrength(lora('example_person').file, 0.65)
    create().toggleTrigger(lora('example_person').file, 'examplewoman')
    expect(toLoraPicks(create().loras)).toEqual([{ file: lora('example_person').file, strength: 0.65, triggers: ['portrait photo'] }])
    create().removeLora(lora('example_person').file)
    expect(create().loras).toEqual([])
  })
  it('warns when a LoRA was trained for another family, never blocks', async () => {
    const info = lora('example_person')
    expect(loraNote(info, create().recipeId ? 'krea2' : '')).toEqual({ kind: 'mismatch', family: 'qwen-image-2.1' })
    create().addLora(info)
    expect(await create().generate()).toBe(true)
    expect(h.fake.fake.state.submitted).toHaveLength(1)
  })
  it('editing trigger words saves them through the API and refreshes the entry', async () => {
    const file = lora('example_detail').file
    create().addLora(lora('example_detail'))
    await create().setLoraTriggers(file, ['one', 'two'])
    expect(h.fake.fake.state.loras.find((l) => l.file === file)?.triggers).toEqual(['one', 'two'])
    expect(enabledTriggers(create().loras[0])).toEqual(['one', 'two'])
    expect(lora('example_detail').triggers).toEqual(['one', 'two'])
  })
  it('previews the sent prompt with the switched-on trigger words first', () => {
    create().addLora(lora('example_person'))
    create().setValue('prompt', 'a sailor')
    expect(sentPromptPreview(create().loras, String(create().values.prompt))).toBe('examplewoman, portrait photo, a sailor')
    create().toggleTrigger(lora('example_person').file, 'portrait photo')
    expect(sentPromptPreview(create().loras, 'a sailor')).toBe('examplewoman, a sailor')
  })
})

describe('Generate', () => {
  it('submits the batch with the shown settings and the LoRA picks', async () => {
    create().setValue('prompt', 'a lighthouse')
    create().setSize(832, 1216)
    create().setCount(3)
    create().setSeedMode('increment')
    create().setSeed(100)
    create().addLora(lora('example_style'))
    expect(await create().generate()).toBe(true)
    const req = h.fake.fake.state.submitted[0]
    expect(req).toMatchObject({ count: 3, seedMode: 'increment', gpu: 'both' })
    expect(req.settings).toMatchObject({ recipeId: 'krea2-turbo-t2i', variantId: 'int8' })
    expect(req.settings.values).toMatchObject({ prompt: 'a lighthouse', seed: 100, width: 832, height: 1216, steps: 8 })
    expect(req.settings.values.negative).toBeUndefined()
    expect(req.settings.loras).toEqual([{ file: lora('example_style').file, strength: 1, triggers: ['examplestyle'] }])
    expect(create().batchId).toMatch(/^batch-/)
    expect(create().seed).toBe(103)
  })
  it('random mode rolls a new seed for every batch', async () => {
    create().setSeedMode('random')
    await create().generate()
    await create().generate()
    const [a, b] = h.fake.fake.state.submitted.map((r) => r.settings.values.seed)
    expect(a).not.toBe(b)
  })
  it('stays enabled while one server can run it, and is off when none can', async () => {
    const [s1, s2] = h.fake.fake.state.servers
    h.fake.fake.setMissing(s2.id, [{ folder: 'diffusion_models', file: create().models.diffusion }])
    await create().runCheck()
    expect(canGenerate(create().checks, 'both')).toBe(true)
    expect(canGenerate(create().checks, s2.id)).toBe(false)
    h.fake.fake.setMissing(s1.id, [{ folder: 'diffusion_models', file: create().models.diffusion }])
    await create().runCheck()
    expect(canGenerate(create().checks, 'both')).toBe(false)
    expect(await create().generate()).toBe(false)
    expect(h.fake.fake.state.submitted).toHaveLength(0)
    expect(h.errors[0]).toMatch(/No server can run/)
  })
  it('a card that went offline counts as Both when sending', async () => {
    const [s1, s2] = h.fake.fake.state.servers
    create().setGpu(s2.id)
    h.fake.fake.setOnline(s2.id, false)
    await useServers.getState().load()
    await create().generate()
    expect(h.fake.fake.state.submitted[0].gpu).toBe('both')
    expect(s1.id).toBeTruthy()
  })
  it('a card that is up is sent as pinned', async () => {
    const [s1] = h.fake.fake.state.servers
    create().setGpu(s1.id)
    await create().generate()
    expect(h.fake.fake.state.submitted[0].gpu).toBe(s1.id)
  })
  it('with one server online there is nothing to pin and the job still goes', async () => {
    const [s1, s2] = h.fake.fake.state.servers
    h.fake.fake.setOnline(s2.id, false)
    await useServers.getState().load()
    expect(await create().generate()).toBe(true)
    expect(h.fake.fake.state.submitted[0].gpu).toBe('both')
    expect(s1.id).toBeTruthy()
  })
  it('an API error becomes a message, not a crash', async () => {
    h.fake.queue.submit = async () => {
      throw new Error('server said no')
    }
    expect(await create().generate()).toBe(false)
    expect(h.errors).toContain('server said no')
    expect(create().submitting).toBe(false)
  })
})

describe('the last settings', () => {
  it('are saved after Generate and restored on the next start', async () => {
    create().selectRecipe('qwen21-base-t2i')
    create().setValue('prompt', 'remember me')
    create().addLora(lora('example_person'))
    create().toggleTrigger(lora('example_person').file, 'portrait photo')
    create().setCount(5)
    await create().generate()
    expect(h.fake.fake.state.settings.last?.recipeId).toBe('qwen21-base-t2i')
    resetCreateModule()
    useCreate.setState(useCreate.getInitialState(), true)
    useApp.setState(useApp.getInitialState(), true)
    await bootStores()
    const s = create()
    expect(s.recipeId).toBe('qwen21-base-t2i')
    expect(s.values.prompt).toBe('remember me')
    expect(s.count).toBe(5)
    expect(enabledTriggers(s.loras[0])).toEqual(['examplewoman'])
  })
})

describe('from the gallery', () => {
  const item = () => h.fake.fake.state.items[2]

  it('Use these settings fills Create and pins the card that made it', () => {
    useApp.getState().setPage('gallery')
    create().applyItem(item())
    const s = create()
    expect(s.recipeId).toBe('qwen21-turbo-t2i')
    expect(s.seed).toBe(item().settings.values.seed)
    expect(s.seedMode).toBe('fixed')
    expect(s.gpu).toBe(item().server.id)
    expect(s.note).toBeNull()
    expect(s.values.prompt).toBe(item().settings.values.prompt)
    expect(s.loras[0].off).toEqual(['portrait photo'])
    expect(useApp.getState().page).toBe('create')
  })
  it('falls back to Both with a note when that card is offline', async () => {
    h.fake.fake.setOnline(item().server.id, false)
    await useServers.getState().load()
    create().applyItem(item())
    expect(create().gpu).toBe('both')
    expect(create().note).toBe(OFFLINE_NOTE)
  })
  it('says so when the recipe is gone', () => {
    const gone = { ...item(), settings: { ...item().settings, recipeId: 'removed' } }
    const before = create().recipeId
    create().applyItem(gone)
    expect(create().recipeId).toBe(before)
    expect(h.errors[0]).toMatch(/removed/)
  })
  it('Same with a new seed queues one picture on the same card with another seed', async () => {
    expect(await create().sameWithNewSeed(item())).toBe(true)
    const req = h.fake.fake.state.submitted[0]
    expect(req.count).toBe(1)
    expect(req.gpu).toBe(item().server.id)
    expect(req.settings.values.seed).not.toBe(item().settings.values.seed)
    expect(req.settings.values.prompt).toBe(item().settings.values.prompt)
    expect(req.settings.loras).toEqual(item().settings.loras)
  })
  it('Variations queues four pictures with random seeds', async () => {
    expect(await create().variations(item())).toBe(true)
    expect(h.fake.fake.state.submitted[0]).toMatchObject({ count: 4, seedMode: 'random' })
    expect(h.infos[0]).toMatch(/4 variations/)
  })
})

describe('pictures of the batch', () => {
  it('collects the added pictures of the followed batch only, oldest first', async () => {
    await create().generate()
    const batchId = create().batchId!
    const mine = h.fake.fake.state.items.slice(0, 2).map((i, n) => ({ ...i, batchId, createdAt: 10 - n }))
    const other = { ...h.fake.fake.state.items[3], batchId: 'elsewhere' }
    create().onLibraryAdded([mine[0], other])
    create().onLibraryAdded([mine[1]])
    expect(batchResults(create().recent, batchId).map((i) => i.id)).toEqual([mine[1].id, mine[0].id])
    expect(batchResults(create().recent, null)).toEqual([])
  })
})
