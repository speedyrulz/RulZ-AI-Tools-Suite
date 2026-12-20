import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { joinPrompt } from '@shared/looks'
import { MAX_SEED, type JobSettings, type LibraryItem } from '@shared/types'
import { liveLine, planBatch } from '@renderer/lib/wildcards'
import { lookKey } from '@renderer/lib/looks'
import { useApp } from '@renderer/stores/app'
import { useCatalog } from '@renderer/stores/catalog'
import { pageKeyOf, useCreate } from '@renderer/stores/create'
import { usePresets } from '@renderer/stores/presets'
import { useServers } from '@renderer/stores/servers'
import { useTests } from '@renderer/stores/tests'
import { boot, teardown, type Harness } from './helpers'

let h: Harness
const create = () => useCreate.getState()
const lora = (part: string) => useCatalog.getState().loras.find((l) => l.file.includes(part))!
const fake = () => h.fake.fake.state
const flush = async (): Promise<void> => {
  for (let i = 0; i < 5; i++) await new Promise((r) => setTimeout(r, 0))
}

beforeEach(async () => {
  localStorage_clear()
  h = await boot()
})
afterEach(teardown)

function localStorage_clear(): void {
  try {
    globalThis.localStorage?.clear()
  } catch {
    // no storage in this environment
  }
}

async function addList(name: string, lines: string[]): Promise<void> {
  expect(await usePresets.getState().saveList({ name, lines })).toBeTruthy()
}

describe('wildcards off: the prompt goes as it is', () => {
  it.each([
    ['braces', 'a {red|blue} car'],
    ['double underscores', 'a __hair__ person __x'],
    ['edge spaces', '  padded prompt  '],
    ['line breaks', 'one\r\ntwo\n\nthree\n'],
    ['unbalanced braces', 'a } b { c']
  ])('sends %s byte for byte through queue.submit', async (_n, prompt) => {
    create().setValue('prompt', prompt)
    create().setCount(3)
    expect(await create().generate()).toBe(true)
    expect(fake().submittedLists).toHaveLength(0)
    expect(fake().submitted).toHaveLength(1)
    expect(fake().submitted[0].settings.values.prompt).toBe(prompt)
    expect(fake().submitted[0].count).toBe(3)
  })
  it('with wildcards on but no group in the prompt it is the same single request', async () => {
    create().setWildcards(true)
    create().setValue('prompt', ' plain prompt ')
    expect(await create().generate()).toBe(true)
    expect(fake().submittedLists).toHaveLength(0)
    expect(fake().submitted[0].settings.values.prompt).toBe(' plain prompt ')
  })
  it('a look text is joined to the prompt', async () => {
    create().setBefore('soft light')
    create().setAfter('film grain')
    create().setValue('prompt', 'a cat')
    await create().generate()
    expect(fake().submitted[0].settings.values.prompt).toBe('soft light, a cat, film grain')
  })
})

describe('wildcards on: a batch with one prompt per picture', () => {
  beforeEach(async () => {
    await addList('hair', ['red hair', 'black hair', 'blonde hair'])
  })

  it('makes 12 pictures with their own prompts and seeds, each carrying the pattern', async () => {
    create().setWildcards(true)
    create().setValue('prompt', 'a {man|woman} with __hair__')
    create().setCount(12)
    create().setSeedMode('increment')
    create().setSeed(1000)
    expect(await create().generate()).toBe(true)
    expect(fake().submitted).toHaveLength(0)
    const sent = fake().submittedLists[0]
    expect(sent.jobs).toHaveLength(12)
    const lists = usePresets.getState().lists
    const expected = planBatch({ prompt: 'a {man|woman} with __hair__', before: '', after: '', wildcards: true, pickMode: 'random', lists, seed: 1000, count: 12 })
    expect(sent.jobs.map((j) => j.settings.values.prompt)).toEqual(expected.prompts)
    expect(new Set(expected.prompts).size).toBeGreaterThan(2)
    expect(sent.jobs.map((j) => j.settings.values.seed)).toEqual(Array.from({ length: 12 }, (_x, i) => 1000 + i))
    for (const j of sent.jobs) {
      expect(j.promptPattern).toEqual({ text: 'a {man|woman} with __hair__', mode: 'random', seed: 1000, seedMode: 'increment', count: 12 })
    }
    expect(create().seed).toBe(1012)
  })
  it('a fixed seed repeats for every picture, and the picks still differ', async () => {
    create().setWildcards(true)
    create().setValue('prompt', '{a|b|c|d|e|f}')
    create().setCount(10)
    create().setSeedMode('fixed')
    create().setSeed(55)
    await create().generate()
    const jobs = fake().submittedLists[0].jobs
    expect(new Set(jobs.map((j) => j.settings.values.seed))).toEqual(new Set([55]))
    expect(new Set(jobs.map((j) => j.settings.values.prompt)).size).toBeGreaterThan(2)
    expect(create().seed).toBe(55)
  })
  it('every combination makes one picture per combination, in order', async () => {
    create().setWildcards(true)
    create().setPickMode('every')
    create().setValue('prompt', '{a|b} {x|y|z}')
    create().setCount(1)
    create().setSeedMode('increment')
    create().setSeed(10)
    await create().generate()
    const jobs = fake().submittedLists[0].jobs
    expect(jobs.map((j) => j.settings.values.prompt)).toEqual(['a x', 'a y', 'a z', 'b x', 'b y', 'b z'])
    expect(jobs.map((j) => j.settings.values.seed)).toEqual([10, 11, 12, 13, 14, 15])
    expect(jobs[0].promptPattern).toMatchObject({ mode: 'every', count: 6, seed: 10 })
  })
  it('the look text goes around the pattern before the picks', async () => {
    create().setWildcards(true)
    create().setBefore('{soft|hard} light')
    create().setValue('prompt', 'a cat')
    create().setCount(4)
    await create().generate()
    const jobs = fake().submittedLists[0].jobs
    expect(jobs).toHaveLength(4)
    expect(jobs.every((j) => /^(soft|hard) light, a cat$/.test(String(j.settings.values.prompt)))).toBe(true)
    expect(jobs[0].promptPattern?.text).toBe('{soft|hard} light, a cat')
  })
  it('a pattern that cannot be used queues nothing and says why', async () => {
    create().setWildcards(true)
    create().setValue('prompt', 'a {oops')
    expect(await create().generate()).toBe(false)
    expect(fake().submitted).toHaveLength(0)
    expect(fake().submittedLists).toHaveLength(0)
    expect(h.errors[0]).toMatch(/never closed/)
    create().setValue('prompt', '__nolist__')
    expect(await create().generate()).toBe(false)
    expect(h.errors[1]).toMatch(/no wildcard list named "nolist"/)
  })
  it('more than 64 combinations queue nothing', async () => {
    create().setWildcards(true)
    create().setPickMode('every')
    create().setValue('prompt', '{1|2|3|4|5} {1|2|3|4|5|6} {1|2|3}')
    expect(await create().generate()).toBe(false)
    expect(fake().submittedLists).toHaveLength(0)
    expect(h.errors[0]).toMatch(/90/)
  })
  it('the seed after a batch lands as the seed mode says, and above 2^32 works', async () => {
    create().setWildcards(true)
    create().setValue('prompt', '{a|b}')
    create().setCount(3)
    create().setSeedMode('increment')
    create().setSeed(2 ** 40)
    await create().generate()
    expect(fake().submittedLists[0].jobs.map((j) => j.settings.values.seed)).toEqual([2 ** 40, 2 ** 40 + 1, 2 ** 40 + 2])
    expect(create().seed).toBeLessThanOrEqual(MAX_SEED)
  })
  it('the live line shows the same first prompt Generate sends', async () => {
    create().setWildcards(true)
    create().setValue('prompt', 'a {man|woman} with __hair__')
    create().setCount(6)
    create().setSeedMode('increment')
    create().setSeed(808)
    const s = create()
    const line = liveLine({ prompt: String(s.values.prompt), before: s.before, after: s.after, wildcards: s.wildcards, pickMode: s.pickMode, lists: usePresets.getState().lists, seed: s.seed, count: s.count }, true)
    await create().generate()
    const first = String(fake().submittedLists[0].jobs[0].settings.values.prompt)
    expect(line.kind).toBe('info')
    expect((line as { text: string }).text).toBe(`Makes 6 pictures. First: ${first}`)
  })
})

describe('generate variations with a look text and wildcards', () => {
  it('adds before and after to each prompt; with wildcards on prompt i is expanded at index i, with a pattern that reproduces it', async () => {
    await addList('hair', ['red', 'black'])
    create().setBefore('soft')
    create().setWildcards(true)
    create().setSeedMode('increment')
    create().setSeed(300)
    expect(await create().generateVariations(['a {x|y}', 'plain', 'b __hair__'])).toBe(true)
    const jobs = fake().submittedLists[0].jobs
    expect(jobs.map((j) => j.settings.values.seed)).toEqual([300, 301, 302])
    expect(jobs[1].settings.values.prompt).toBe('soft, plain')
    expect(jobs[1].promptPattern).toBeUndefined()
    for (const [i, j] of jobs.entries()) {
      if (!j.promptPattern) continue
      expect(String(j.settings.values.prompt)).not.toMatch(/[{}]|__/)
      const again = planBatch({
        prompt: j.promptPattern.text, before: '', after: '', wildcards: true, pickMode: 'random', lists: usePresets.getState().lists, seed: j.promptPattern.seed, count: j.promptPattern.count
      })
      expect(again.prompts[i]).toBe(j.settings.values.prompt)
    }
    expect(jobs[0].promptPattern).toBeDefined()
    expect(jobs[2].promptPattern).toBeDefined()
  })
  it('with wildcards off nothing is expanded', async () => {
    await create().generateVariations(['a {x|y}', 'b'])
    const jobs = fake().submittedLists[0].jobs
    expect(jobs[0].settings.values.prompt).toBe('a {x|y}')
    expect(jobs[0].promptPattern).toBeUndefined()
  })
})

describe('Use these settings and Use the pattern', () => {
  const pattern = { text: 'a {cat|dog} __hair__', mode: 'every' as const, seed: 4242, seedMode: 'increment' as const, count: 6 }
  const item = (): LibraryItem => ({ ...fake().items[2], promptPattern: pattern, settings: { ...fake().items[2].settings, values: { ...fake().items[2].settings.values, prompt: 'a cat red' } } })

  it('Use these settings puts the picture own words back, wildcards off and the look text cleared', () => {
    create().setWildcards(true)
    create().setBefore('b')
    create().setAfter('a')
    create().applyItem(item())
    expect(create().wildcards).toBe(false)
    expect(create().before).toBe('')
    expect(create().after).toBe('')
    expect(create().values.prompt).toBe('a cat red')
  })
  it('Use the pattern puts the pattern text, wildcards on, mode, count and seed back', () => {
    create().applyPattern(item())
    const s = create()
    expect(s.values.prompt).toBe(pattern.text)
    expect(s.wildcards).toBe(true)
    expect(s.pickMode).toBe('every')
    expect(s.count).toBe(6)
    expect(s.seed).toBe(4242)
    expect(s.seedMode).toBe('increment')
    expect(s.before).toBe('')
    expect(useApp.getState().page).toBe('create')
  })
  it('a fixed seed mode comes back fixed, and anything else too', () => {
    create().applyPattern({ ...item(), promptPattern: { ...pattern, seedMode: 'random' } })
    expect(create().seedMode).toBe('fixed')
    create().applyPattern({ ...item(), promptPattern: { ...pattern, seedMode: 'fixed' } })
    expect(create().seedMode).toBe('fixed')
  })
  it('does nothing for a picture without a pattern', () => {
    const before = create().values.prompt
    create().applyPattern({ ...item(), promptPattern: undefined })
    expect(create().values.prompt).toBe(before)
    expect(create().wildcards).toBe(false)
  })
  it('the pictures made from a wildcard batch carry their pattern in the library', async () => {
    await addList('hair', ['red', 'black'])
    create().setWildcards(true)
    create().setValue('prompt', 'a __hair__ cat')
    create().setCount(2)
    await create().generate()
    const mine = fake().jobs.filter((j) => j.batchId === create().batchId)
    expect(mine).toHaveLength(2)
    expect(mine.every((j) => j.promptPattern?.text === 'a __hair__ cat')).toBe(true)
    const made: (string | undefined)[] = []
    for (let i = 0; i < 80; i++) {
      const it = h.fake.fake.advance()
      if (it && mine.some((j) => j.id === it.jobId)) made.push(it.promptPattern?.text)
    }
    expect(made).toEqual(['a __hair__ cat', 'a __hair__ cat'])
  })
})

describe('looks', () => {
  const recipeValues = () => ({ ...create().values })
  async function saveBase(name = 'Base', before = '', after = ''): Promise<string> {
    const look = await create().saveLookAs(name, before, after)
    expect(look).toBeTruthy()
    return look!.id
  }

  it('saves the page without the seed and prompt, and the page then follows it', async () => {
    create().setValue('prompt', 'secret prompt')
    create().setSeed(999)
    create().setValue('steps', 12)
    create().addLora(lora('example_style'))
    create().setBefore('old before')
    const look = await create().saveLookAs('Style one', 'my before', 'my after')
    expect(look?.name).toBe('Style one')
    expect(look?.settings.values.prompt).toBeUndefined()
    expect(look?.settings.values.seed).toBeUndefined()
    expect(look?.settings.values.steps).toBe(12)
    expect(look?.settings.loras).toHaveLength(1)
    expect(look?.settings.models).toEqual(create().models)
    expect(create().lookId).toBe(look?.id)
    expect(create().before).toBe('my before')
    expect(create().after).toBe('my after')
    // "changed" is false right after saving
    const l = usePresets.getState().looks[0]
    expect(pageKeyOf(create())).toBe(lookKey(l, useCatalog.getState().recipes.find((r) => r.id === l.settings.recipeId)))
  })
  it('a look applied while another is being saved stays the page\'s look, with its own text', async () => {
    const id = await saveBase('First', 'first before', '')
    create().setBefore('typed')
    const saving = create().saveLookAs('Second', 'second before', 'second after')
    void create().applyLook(usePresets.getState().looks.find((l) => l.id === id)!)
    expect((await saving)?.name).toBe('Second')
    expect(create().lookId).toBe(id)
    expect(create().before).toBe('first before')
    expect(create().after).toBe('')
  })
  it('a look applied while another is being updated keeps its Undo', async () => {
    const a = await saveBase('A', 'a before', '')
    await saveBase('B', 'b before', '')
    const updating = create().updateLook()
    void create().applyLook(usePresets.getState().looks.find((l) => l.id === a)!)
    expect(await updating).toBe(true)
    expect(create().lookId).toBe(a)
    expect(create().lookUndo).not.toBeNull()
  })
  it('a name taken (any case) is refused with a sentence and nothing is saved', async () => {
    await saveBase('Same')
    expect(await create().saveLookAs('same', '', '')).toBeNull()
    expect(h.errors.at(-1)).toMatch(/already a look named/)
    expect(usePresets.getState().looks).toHaveLength(1)
  })
  it('apply sets recipe, variant, models, values and LoRAs but keeps the prompt, seed, seed mode, count and card', async () => {
    create().setValue('steps', 11)
    create().addLora(lora('example_style'))
    const id = await saveBase('Look A', 'pre', '')
    create().selectRecipe('qwen21-base-t2i')
    create().setValue('prompt', 'my prompt')
    create().setSeed(77)
    create().setSeedMode('increment')
    create().setCount(5)
    create().setBefore('')
    const look = usePresets.getState().looks.find((l) => l.id === id)!
    expect(await create().applyLook(look)).toBe(true)
    const s = create()
    expect(s.recipeId).toBe(look.settings.recipeId)
    expect(s.values.steps).toBe(11)
    expect(s.loras.map((x) => x.file)).toEqual([lora('example_style').file])
    expect(s.values.prompt).toBe('my prompt')
    expect(s.seed).toBe(77)
    expect(s.seedMode).toBe('increment')
    expect(s.count).toBe(5)
    expect(s.before).toBe('pre')
    expect(s.lookId).toBe(id)
    expect(pageKeyOf(s)).toBe(lookKey(look, useCatalog.getState().recipes.find((r) => r.id === look.settings.recipeId)))
  })
  it('a look without text clears the page text; the Wildcards switch stays', async () => {
    const id = await saveBase('Plain')
    create().setBefore('x')
    create().setAfter('y')
    create().setWildcards(true)
    await create().applyLook(usePresets.getState().looks.find((l) => l.id === id)!)
    expect(create().before).toBe('')
    expect(create().after).toBe('')
    expect(create().wildcards).toBe(true)
  })
  it('names the look own model files this PC lacks through the normal check, not again as a note', async () => {
    const id = await saveBase('Lacks')
    const lookFile = usePresets.getState().looks.find((l) => l.id === id)!.settings.models.diffusion
    create().selectRecipe('qwen21-base-t2i')
    for (const s of fake().servers) h.fake.fake.setMissing(s.id, [{ folder: 'diffusion_models', file: lookFile }])
    await create().applyLook(usePresets.getState().looks.find((l) => l.id === id)!)
    await new Promise((r) => setTimeout(r, 450)) // the check starts 300 ms after the apply
    await flush()
    expect(create().models.diffusion).toBe(lookFile)
    expect(JSON.stringify(create().checks)).toContain(lookFile)
    expect(create().lookNotes.join(' ')).not.toContain(lookFile)
  })
  it('notes a LoRA that is not in the servers list, a variant that is gone and a recipe that is gone', async () => {
    create().addLora(lora('example_style'))
    const id = await saveBase('Notes')
    const base = usePresets.getState().looks.find((l) => l.id === id)!
    // a LoRA the catalog does not list
    const ghost = structuredClone(base)
    ghost.settings.loras = [{ file: 'krea2/not-there.safetensors', strength: 1, triggers: [] }]
    await create().applyLook(ghost)
    await flush()
    expect(create().lookNotes.some((n) => n.includes('not-there'))).toBe(true)
    // the variant is gone: the first one is used and the note says so
    const noVariant = structuredClone(base)
    noVariant.settings.variantId = 'no-such-variant'
    await create().applyLook(noVariant)
    expect(create().lookNotes.some((n) => /variant/i.test(n))).toBe(true)
    // the recipe is gone: an error, nothing changes
    const before = { ...create().values }
    const goneRecipe = structuredClone(base)
    goneRecipe.settings.recipeId = 'removed-recipe'
    expect(await create().applyLook(goneRecipe)).toBe(false)
    expect(h.errors.at(-1)).toMatch(/not installed any more/)
    expect(create().values).toEqual(before)
  })
  it('a setting the recipe no longer has is named', async () => {
    const id = await saveBase('Extra')
    const look = structuredClone(usePresets.getState().looks.find((l) => l.id === id)!)
    look.settings.values.negative = 'blurry'
    look.settings.values.shift = 3
    await create().applyLook(look)
    expect(create().lookNotes.length).toBeGreaterThan(0)
  })
  it('with no server online it does not claim the LoRAs are fine', async () => {
    create().addLora(lora('example_style'))
    const id = await saveBase('Offline')
    for (const s of fake().servers) h.fake.fake.setOnline(s.id, false)
    await useServers.getState().load()
    await create().applyLook(usePresets.getState().looks.find((l) => l.id === id)!)
    await flush()
    expect(create().lookNotes.some((n) => /not be checked|could not be checked/i.test(n))).toBe(true)
  })
  it('the newest apply wins when an older one finishes later', async () => {
    create().addLora(lora('example_style'))
    const a = await saveBase('A')
    create().removeLora(lora('example_style').file)
    const b = await saveBase('B')
    const looks = usePresets.getState().looks
    const la = structuredClone(looks.find((l) => l.id === a)!)
    la.settings.loras = [{ file: 'krea2/ghost.safetensors', strength: 1, triggers: [] }]
    useCatalog.setState({ loras: [] })
    const first = create().applyLook(la)
    const second = create().applyLook(looks.find((l) => l.id === b)!)
    await Promise.all([first, second])
    await flush()
    expect(create().lookId).toBe(b)
    expect(create().lookNotes.some((n) => n.includes('ghost'))).toBe(false)
  })

  describe('undo', () => {
    it('puts the page back as it was (except the prompt) and is offered only while the page is as the look left it', async () => {
      create().setValue('steps', 11)
      const id = await saveBase('U')
      create().selectRecipe('qwen21-base-t2i')
      create().setBefore('before text')
      create().setValue('prompt', 'p1')
      const pre = { recipeId: create().recipeId, variantId: create().variantId, models: { ...create().models }, values: recipeValues() }
      await create().applyLook(usePresets.getState().looks.find((l) => l.id === id)!)
      expect(create().lookUndo).not.toBeNull()
      create().setValue('prompt', 'p2')
      create().undoLook()
      const s = create()
      expect(s.recipeId).toBe(pre.recipeId)
      expect(s.variantId).toBe(pre.variantId)
      expect(s.models).toEqual(pre.models)
      expect(s.values.steps).toBe(pre.values.steps)
      expect(s.values.prompt).toBe('p2')
      expect(s.before).toBe('before text')
      expect(s.lookUndo).toBeNull()
    })
    it('is not offered once the page has changed since the apply', async () => {
      const id = await saveBase('U2')
      await create().applyLook(usePresets.getState().looks.find((l) => l.id === id)!)
      create().setValue('steps', 3)
      create().undoLook()
      expect(create().values.steps).toBe(3)
      expect(create().lookUndo).toBeNull()
    })
    it('changing only the prompt or the seed keeps Undo', async () => {
      const id = await saveBase('U3')
      create().setBefore('zzz')
      await create().applyLook(usePresets.getState().looks.find((l) => l.id === id)!)
      create().setValue('prompt', 'new')
      create().setSeed(5)
      const key = create().lookUndo!.key
      expect(pageKeyOf(create())).toBe(key)
    })
    it('two applies in a row: Undo goes back to before the second', async () => {
      create().setValue('steps', 9)
      const a = await saveBase('First')
      create().setValue('steps', 10)
      const b = await saveBase('Second')
      const looks = usePresets.getState().looks
      await create().applyLook(looks.find((l) => l.id === a)!)
      expect(create().values.steps).toBe(9)
      await create().applyLook(looks.find((l) => l.id === b)!)
      expect(create().values.steps).toBe(10)
      create().undoLook()
      expect(create().values.steps).toBe(9)
      expect(create().lookId).toBe(a)
    })
  })

  describe('update and changed', () => {
    it('Update look overwrites the current look keeping its name and id', async () => {
      const id = await saveBase('Keep me')
      create().setValue('steps', 14)
      expect(await create().updateLook()).toBe(true)
      const l = usePresets.getState().looks
      expect(l).toHaveLength(1)
      expect(l[0].id).toBe(id)
      expect(l[0].name).toBe('Keep me')
      expect(l[0].settings.values.steps).toBe(14)
    })
    it('does nothing without a current look', async () => {
      expect(await create().updateLook()).toBe(false)
    })
    it('a changed page differs from the look key, an untouched one does not', async () => {
      const id = await saveBase('Chg')
      const look = usePresets.getState().looks.find((l) => l.id === id)!
      const want = lookKey(look, useCatalog.getState().recipes.find((r) => r.id === look.settings.recipeId))
      expect(pageKeyOf(create())).toBe(want)
      create().setValue('steps', 2)
      expect(pageKeyOf(create())).not.toBe(want)
    })
  })

  describe('managing', () => {
    it('duplicates as "<name> copy" then "copy 2", and removes', async () => {
      const id = await saveBase('Orig')
      const copy1 = await usePresets.getState().duplicateLook(id)
      expect(copy1?.name).toBe('Orig copy')
      const copy2 = await usePresets.getState().duplicateLook(id)
      expect(copy2?.name).toBe('Orig copy 2')
      expect(await usePresets.getState().removeLook(copy1!.id)).toBe(true)
      expect(usePresets.getState().looks.map((l) => l.name)).toEqual(['Orig', 'Orig copy 2'])
    })
    it('renames and edits before and after text, refusing a name that is taken', async () => {
      const a = await saveBase('One')
      const b = await saveBase('Two')
      const look = usePresets.getState().looks.find((l) => l.id === b)!
      expect(await usePresets.getState().saveLook({ id: b, name: 'one', settings: look.settings, before: '', after: '' })).toBeNull()
      expect(h.errors.at(-1)).toMatch(/already a look named/)
      const ok = await usePresets.getState().saveLook({ id: b, name: 'Three', settings: look.settings, before: 'x', after: 'y' })
      expect(ok?.name).toBe('Three')
      expect(usePresets.getState().looks.find((l) => l.id === a)?.name).toBe('One')
    })
  })
})

describe('the Test page takes the joined prompt', () => {
  beforeEach(async () => {
    await addList('hair', ['red hair', 'black hair'])
  })
  const based = (): JobSettings => useTests.getState().base!
  it('takes the joined prompt with wildcards off', () => {
    create().setBefore('soft')
    create().setValue('prompt', 'a {x|y} cat')
    expect(useTests.getState().takeFromCreate()).toBe(true)
    expect(based().values.prompt).toBe(joinPrompt('soft', 'a {x|y} cat', ''))
  })
  it('with wildcards on and a group takes picture 1 picks for the current seed and says so', () => {
    create().setWildcards(true)
    create().setSeed(31)
    create().setSeedMode('increment')
    create().setValue('prompt', 'a {x|y} with __hair__')
    expect(useTests.getState().takeFromCreate()).toBe(true)
    const expected = planBatch({ prompt: 'a {x|y} with __hair__', before: '', after: '', wildcards: true, pickMode: 'random', lists: usePresets.getState().lists, seed: 31, count: 1 })
    expect(based().values.prompt).toBe(expected.prompts[0])
    expect(h.infos.some((m) => /one pick/.test(m))).toBe(true)
  })
  it('a broken pattern says why and takes nothing; silent takes the joined text', () => {
    create().setWildcards(true)
    create().setValue('prompt', 'a {broken')
    expect(useTests.getState().takeFromCreate()).toBe(false)
    expect(h.errors.at(-1)).toMatch(/never closed/)
    expect(useTests.getState().base).toBeNull()
    expect(useTests.getState().takeFromCreate(true)).toBe(true)
    expect(based().values.prompt).toBe('a {broken')
  })
})

describe('the extras are remembered over a restart', () => {
  class MemoryStorage {
    data = new Map<string, string>()
    getItem(k: string): string | null {
      return this.data.get(k) ?? null
    }
    setItem(k: string, v: string): void {
      this.data.set(k, v)
    }
    removeItem(k: string): void {
      this.data.delete(k)
    }
    clear(): void {
      this.data.clear()
    }
  }
  afterEach(() => vi.unstubAllGlobals())

  async function freshCreate() {
    vi.resetModules()
    const mod = await import('@renderer/stores/create')
    return mod.useCreate
  }

  it('writes switch, mode, texts and look id, and a new start reads them back', async () => {
    const storage = new MemoryStorage()
    vi.stubGlobal('localStorage', storage)
    create().setWildcards(true)
    create().setPickMode('every')
    create().setBefore('b text')
    create().setAfter('a text')
    const raw = JSON.parse(storage.getItem('rulz-studio.create-extras') ?? 'null') as Record<string, unknown>
    expect(raw).toMatchObject({ wildcards: true, pickMode: 'every', before: 'b text', after: 'a text', lookId: '' })
    const again = (await freshCreate()).getState()
    expect(again.wildcards).toBe(true)
    expect(again.pickMode).toBe('every')
    expect(again.before).toBe('b text')
    expect(again.after).toBe('a text')
  })
  it('garbage or wrong types fall back to the defaults', async () => {
    const storage = new MemoryStorage()
    vi.stubGlobal('localStorage', storage)
    storage.setItem('rulz-studio.create-extras', '{ not json')
    let s = (await freshCreate()).getState()
    expect([s.wildcards, s.pickMode, s.before, s.after, s.lookId]).toEqual([false, 'random', '', '', ''])
    storage.setItem('rulz-studio.create-extras', JSON.stringify({ wildcards: 'yes', pickMode: 'all', before: 5, after: 'x'.repeat(5000), lookId: {} }))
    s = (await freshCreate()).getState()
    expect([s.wildcards, s.pickMode, s.before, s.after, s.lookId]).toEqual([false, 'random', '', '', ''])
  })
  it('defaults when there is no storage at all', async () => {
    vi.stubGlobal('localStorage', undefined)
    const s = (await freshCreate()).getState()
    expect(s.wildcards).toBe(false)
  })
})
