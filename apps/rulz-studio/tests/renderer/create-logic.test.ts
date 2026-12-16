import { MAX_SEED, type LoraInfo, type RecipeCheck } from '@shared/types'
import { describe, expect, it } from 'vitest'
import { FAKE_LORAS, FAKE_RECIPES } from '@renderer/dev/fakeStudio'
import {
  canGenerate,
  choicesFor,
  clampCount,
  defaultValues,
  effectiveGpu,
  enabledTriggers,
  entryFromPick,
  gpuOptions,
  groupRecipes,
  loraNote,
  missingLines,
  newLoraEntry,
  parseSeed,
  parseWords,
  planFromItem,
  promptTriggers,
  randomSeed,
  replaceTriggers,
  seedAfterBatch,
  seedForBatch,
  sentPromptPreview,
  serverSummary,
  slotFiles,
  snapToStep,
  toLoraPicks,
  toggleTrigger,
  validateParam,
  validateSize,
  visibleParams
} from '@renderer/lib/create'
import { createFakeStudio } from '@renderer/dev/fakeStudio'

const person = FAKE_LORAS.find((l) => l.file.includes('example_person')) as LoraInfo
const krea = FAKE_RECIPES[0]

describe('seeds', () => {
  it('randomSeed stays in range, also at the extremes of rng', () => {
    expect(randomSeed(() => 0)).toBe(0)
    expect(randomSeed(() => 1 - Number.EPSILON / 2)).toBeLessThanOrEqual(MAX_SEED)
    expect(Number.isSafeInteger(randomSeed())).toBe(true)
  })
  it('parseSeed takes whole numbers in range only', () => {
    expect(parseSeed(' 42 ')).toBe(42)
    expect(parseSeed('0')).toBe(0)
    expect(parseSeed('-1')).toBeNull()
    expect(parseSeed('1.5')).toBeNull()
    expect(parseSeed('abc')).toBeNull()
    expect(parseSeed(String(MAX_SEED))).toBe(MAX_SEED)
    expect(parseSeed('9007199254740993')).toBeNull()
  })
  it('seed modes: random rolls, fixed keeps, increment moves past the batch', () => {
    expect(seedForBatch('random', 5, () => 0.5)).not.toBe(5)
    expect(seedForBatch('fixed', 5)).toBe(5)
    expect(seedForBatch('increment', 5)).toBe(5)
    expect(seedAfterBatch('fixed', 5, 4)).toBe(5)
    expect(seedAfterBatch('increment', 5, 4)).toBe(9)
    expect(seedAfterBatch('increment', MAX_SEED, 1)).toBe(0)
  })
  it('batch count is clamped to 1..64', () => {
    expect(clampCount(0)).toBe(1)
    expect(clampCount(100)).toBe(64)
    expect(clampCount(2.6)).toBe(3)
    expect(clampCount(Number.NaN)).toBe(1)
  })
})

describe('recipes and parameters', () => {
  it('groups recipes by family in order of appearance', () => {
    const groups = groupRecipes(FAKE_RECIPES)
    expect(groups.map((g) => g.family)).toEqual(['krea2', 'qwen-image-2.1', 'minimax-h3-image'])
    expect(groups[1].recipes.map((r) => r.id)).toEqual(['qwen21-base-t2i', 'qwen21-turbo-t2i'])
    expect(groups[1].label).toBe('Qwen-Image 2.1')
  })
  it('hides the parameters a variant hides', () => {
    const keys = visibleParams(krea, krea.variants[0]).map((p) => p.key)
    expect(keys).not.toContain('negative')
    expect(keys).not.toContain('guidance')
    expect(keys).toContain('steps')
    const qwen = FAKE_RECIPES[1]
    expect(visibleParams(qwen, qwen.variants[0]).map((p) => p.key)).toContain('negative')
  })
  it('defaults come from the variant, then the param, and the size from the first preset', () => {
    const h3 = FAKE_RECIPES[3]
    const turbo = h3.variants[1]
    const v = defaultValues(h3, turbo)
    expect(v.steps).toBe(8)
    expect(v.guidance).toBe(1)
    expect(v.negative).toBeUndefined()
    expect(v.width).toBe(1024)
    expect(defaultValues(FAKE_RECIPES[1], FAKE_RECIPES[1].variants[0]).width).toBe(1328)
    expect(defaultValues(krea, krea.variants[0]).seed).toBeUndefined()
  })
  it('sampler and scheduler fall back to a list when the recipe gives none', () => {
    const sampler = krea.params.find((p) => p.key === 'sampler')!
    expect(choicesFor(sampler)).toContain('euler')
    expect(choicesFor({ ...sampler, choices: ['a'] })).toEqual(['a'])
  })
  it('size validation follows min, max and step', () => {
    const w = krea.params.find((p) => p.key === 'width')!
    expect(validateParam(1024, w)).toBeNull()
    expect(validateParam(1000, w)).toMatch(/steps of 16/)
    expect(validateParam(100, w)).toMatch(/At least 256/)
    expect(validateParam(4096, w)).toMatch(/At most 2048/)
    expect(validateParam(1.5, w)).toMatch(/whole number/)
    expect(snapToStep(1000, w)).toBe(1008)
    expect(snapToStep(5000, w)).toBe(2048)
    expect(snapToStep(10, w)).toBe(256)
    expect(validateSize(1024, 1000, krea.params)).toEqual({ field: 'height', message: 'Use steps of 16' })
    expect(validateSize(1024, 1024, krea.params)).toBeNull()
  })
  it('filters model files by the slot filter and keeps the current one', () => {
    expect(slotFiles(['a/x.safetensors', 'b/y.gguf'], 'gguf$', 'a/x.safetensors')).toEqual(['a/x.safetensors', 'b/y.gguf'])
    expect(slotFiles(['a', 'b'], undefined, 'c')).toEqual(['c', 'a', 'b'])
    expect(slotFiles(['a'], '(', undefined)).toEqual(['a'])
  })
})

describe('LoRA stack and trigger words', () => {
  it('a new entry offers every trigger word, all on, at strength 1', () => {
    const e = newLoraEntry(person)
    expect(e.strength).toBe(1)
    expect(enabledTriggers(e)).toEqual(['examplewoman', 'portrait photo'])
  })
  it('toggling a chip switches a word off and on again', () => {
    let e = newLoraEntry(person)
    e = toggleTrigger(e, 'examplewoman')
    expect(enabledTriggers(e)).toEqual(['portrait photo'])
    expect(toLoraPicks([e])[0].triggers).toEqual(['portrait photo'])
    e = toggleTrigger(e, 'EXAMPLEWOMAN')
    expect(enabledTriggers(e)).toEqual(['examplewoman', 'portrait photo'])
  })
  it('editing the words keeps the state of kept words and starts new ones on', () => {
    let e = toggleTrigger(newLoraEntry(person), 'portrait photo')
    e = replaceTriggers(e, ['portrait photo', 'newword'])
    expect(enabledTriggers(e)).toEqual(['newword'])
    expect(parseWords('a, b\nA,, c ')).toEqual(['a', 'b', 'c'])
  })
  it('a saved pick restores switched-off words from the info', () => {
    const e = entryFromPick({ file: person.file, strength: 0.8, triggers: ['examplewoman'] }, person)
    expect(e.off).toEqual(['portrait photo'])
    expect(entryFromPick({ file: 'gone.safetensors', strength: 3, triggers: ['x'] }, undefined)).toMatchObject({ strength: 2, off: [] })
  })
  it('the sent prompt has the trigger words first, each once, skipping words the prompt already has', () => {
    const a = newLoraEntry(person)
    const b = newLoraEntry({ ...person, file: 'other.safetensors', triggers: ['Portrait Photo', 'second'] })
    expect(sentPromptPreview([a, b], 'a sailor')).toBe('examplewoman, portrait photo, second, a sailor')
    expect(promptTriggers([a], 'examplewoman, a sailor')).toEqual(['portrait photo'])
    // Whole words anywhere in the prompt count, like the job builder: 'examplewoman' inside a sentence is skipped,
    // but 'woman' is not taken as already present in 'examplewoman'.
    expect(promptTriggers([a], 'photo of examplewoman at sea')).toEqual(['portrait photo'])
    expect(promptTriggers([a], 'portrait photo of the sea')).toEqual(['examplewoman'])
    expect(sentPromptPreview([], '  just text ')).toBe('just text')
    expect(sentPromptPreview([a], '')).toBe('examplewoman, portrait photo')
  })
  it('the family note warns on a mismatch, names unknown, and never blocks', () => {
    expect(loraNote(person, 'krea2')).toEqual({ kind: 'mismatch', family: 'qwen-image-2.1' })
    expect(loraNote(person, 'qwen-image-2.1')).toBeNull()
    const unknown = FAKE_LORAS.find((l) => l.family === undefined)!
    expect(loraNote(unknown, 'krea2')).toEqual({ kind: 'unknown' })
    expect(loraNote(undefined, 'krea2')).toBeNull()
  })
})

describe('servers and the card choice', () => {
  const fake = createFakeStudio().fake.state
  const [s1, s2] = fake.servers
  it('lists Both plus every online server', () => {
    expect(gpuOptions(fake.servers, fake.statuses).map((o) => o.value)).toEqual(['both', s1.id, s2.id])
    const one = fake.statuses.map((s) => (s.id === s2.id ? { ...s, online: false } : s))
    expect(gpuOptions(fake.servers, one).map((o) => o.value)).toEqual(['both', s1.id])
  })
  it('with one server up Both is still offered and a pinned offline card counts as Both', () => {
    expect(effectiveGpu(s2.id, [s1.id])).toBe('both')
    expect(effectiveGpu(s1.id, [s1.id])).toBe(s1.id)
    expect(effectiveGpu('both', [s1.id])).toBe('both')
  })
  it('summarises how many servers run', () => {
    expect(serverSummary(fake.servers, fake.statuses)).toMatchObject({ text: '2 of 2 servers running', tone: 'ok' })
    const one = fake.statuses.map((s) => (s.id === s2.id ? { ...s, online: false } : s))
    expect(serverSummary(fake.servers, one)).toMatchObject({ text: '1 of 2 servers running', tone: 'warn' })
    expect(serverSummary(fake.servers, [])).toMatchObject({ online: 0, tone: 'danger' })
  })
})

describe('a rental among the servers', () => {
  const fake = createFakeStudio().fake.state
  const rentalServer = { id: 'rental:abc', name: 'Rental RTX 5080', url: 'http://127.0.0.1:50123', source: 'rental' as const, enabled: true, machineId: 'rental:abc' }
  const servers = [...fake.servers, rentalServer]
  const online = (rentalUp: boolean) => [...fake.statuses, { ...fake.statuses[0], id: 'rental:abc', online: rentalUp, gpuName: undefined }]
  it('is its own option after the own cards, also while it connects, and never in Both', () => {
    expect(gpuOptions(servers, online(true)).map((o) => o.value)).toEqual(['both', fake.servers[0].id, fake.servers[1].id, 'rental:abc'])
    expect(gpuOptions(servers, online(false)).at(-1)).toEqual({ value: 'rental:abc', label: 'Rental RTX 5080 (connecting)' })
    expect(gpuOptions(servers, online(true), false).map((o) => o.value)).not.toContain('rental:abc')
  })
  it('does not count in the summary of the own cards', () => {
    expect(serverSummary(servers, online(true)).text).toBe('2 of 2 servers running')
  })
  it('a rental choice is never turned into an own card by the helper', () => {
    expect(effectiveGpu('rental:abc', [fake.servers[0].id])).toBe('both')
    expect(effectiveGpu('rental:abc', [fake.servers[0].id], ['rental:abc'])).toBe('rental:abc')
  })
})

describe('checks and the Generate button', () => {
  const ok = (serverId: string): RecipeCheck => ({ serverId, ok: true, missingNodes: [], missingModels: [], badValues: [] })
  const bad = (serverId: string): RecipeCheck => ({
    serverId,
    ok: false,
    missingNodes: ['FancyNode'],
    missingModels: [{ folder: 'diffusion_models', file: 'krea2/x.safetensors' }],
    badValues: []
  })
  it('stays on until no server can run it', () => {
    expect(canGenerate(null, 'both')).toBe(true)
    expect(canGenerate([ok('a'), bad('b')], 'both')).toBe(true)
    expect(canGenerate([bad('a'), bad('b')], 'both')).toBe(false)
    expect(canGenerate([], 'both')).toBe(false)
  })
  it('a pinned card only looks at its own check', () => {
    expect(canGenerate([ok('a'), bad('b')], 'b')).toBe(false)
    expect(canGenerate([ok('a'), bad('b')], 'a')).toBe(true)
  })
  it('lists what each server lacks', () => {
    expect(missingLines([ok('a'), bad('b')], { b: '4060 Ti' })).toEqual([
      '4060 Ti: missing model krea2/x.safetensors',
      '4060 Ti: missing node FancyNode'
    ])
  })
})

describe('Use these settings plan', () => {
  const state = createFakeStudio().fake.state
  const item = state.items[2]
  it('pins the server that made the picture when it is online', () => {
    const plan = planFromItem(item, state.servers.map((s) => s.id))
    expect(plan).toMatchObject({ gpu: item.server.id, serverOffline: false })
    expect(plan.settings).toEqual(item.settings)
    expect(plan.settings).not.toBe(item.settings)
  })
  it('falls back to Both and says so when that server is offline', () => {
    const other = state.servers.find((s) => s.id !== item.server.id)!
    expect(planFromItem(item, [other.id])).toMatchObject({ gpu: 'both', serverOffline: true })
  })
})
