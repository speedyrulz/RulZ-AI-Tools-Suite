// "Add to this sweep" in the main process: the real GridService over the fake servers of tests/fixtures/twoGpu.ts and real model,
// input and grid files. Every image here holds the whole prompt that made it, so a copied image under other settings, or a new
// one made in another way than a normal sweep makes it, shows at once.
import { existsSync, promises } from 'node:fs'
import { cp, mkdir, readdir, readFile, rm, stat, writeFile } from 'node:fs/promises'
import * as nativePath from 'node:path'
import { dirname, join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { GRID_START_CANCELLED, type GridAxis, type GridJob, type GridRecord, type GridRequest } from '@shared/grid'
import { ADD_BAD, ADD_ROWS, ADD_TWO_CARDS, applyAdd, seedsOf, type GridAddChanges, type GridAddPlan } from '@shared/gridAdd'
import { loraRules, type LoraFileInfo, type MergeRecipe } from '@shared/merge'
import { ADD_DAMAGED, ADD_NOTHING_NEW, ADD_NOTHING_OLD, carriedNotes, cellKey, wholeImage } from '../src/main/grid/add'
import { laterNote } from '../src/main/grid/finish'
import { isLoraCheckNote } from '../src/main/grid/loraCheck'
import { GridService, type GridServiceDeps } from '../src/main/grid/service'
import { heavyBusyWhat, type HeavyServices } from '../src/main/queue/busy-what'
import { makeRig, objectInfo, recipe as BASE, until, WORKFLOW, type Rig } from './fixtures/twoGpu'

const hooks = vi.hoisted(() => ({ write: null as ((path: string) => Promise<void> | void) | null, stage: null as (() => Promise<void>) | null }))
type Fs = typeof import('node:fs/promises')
const hooked = vi.hoisted(() => (real: Fs): Fs => ({
  ...real,
  writeFile: (async (path: string, ...rest: unknown[]) => {
    await hooks.write?.(String(path))
    return (real.writeFile as (...a: unknown[]) => Promise<void>)(path, ...rest)
  }) as Fs['writeFile']
}))
vi.mock('node:fs/promises', async (original) => hooked(await original<Fs>()))
vi.mock('../src/main/grid/inputs', async (original) => {
  const real = await original<typeof import('../src/main/grid/inputs')>()
  return {
    ...real,
    stageInputs: async (...a: Parameters<typeof real.stageInputs>) => {
      await hooks.stage?.()
      return real.stageInputs(...a)
    }
  }
})

// Waits here end on an event, so a slow PC only needs more time.
vi.setConfig({ testTimeout: 60_000, hookTimeout: 30_000 })

let r: Rig
let modelsDir: string
let templatePath: string
/** Every prompt sent to the first server, in order. */
let sent: string[]

const png = (text: string): Buffer =>
  Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), Buffer.from(text), Buffer.from([0, 0, 0, 0, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82])])

async function safetensors(rel: string, header: unknown, weights = 'w'): Promise<string> {
  const path = join(modelsDir, ...rel.split('/'))
  await mkdir(dirname(path), { recursive: true })
  const body = Buffer.from(JSON.stringify(header))
  const length = Buffer.alloc(8)
  length.writeBigUInt64LE(BigInt(body.length))
  await writeFile(path, Buffer.concat([length, body, Buffer.from(weights)]))
  return path
}
const model = (name: string, tag = name): Promise<string> => safetensors(`diffusion_models/${name}.safetensors`, { __metadata__: { tag }, 'blocks.0.proj.weight': { dtype: 'U8', shape: [1], data_offsets: [0, 1] } })
const lora = (name: string, tag = name): Promise<string> =>
  safetensors(`loras/${name}.safetensors`, {
    __metadata__: { tag },
    ...Object.fromEntries(['lora_down', 'lora_up'].map((k) => [`diffusion_model.blocks.0.proj.${k}.weight`, { dtype: 'F16', shape: [4, 4], data_offsets: [0, 0] }]))
  })

const MODELS = ['a', 'b', 'c', 'd'].map((n) => `${n}.safetensors`)
/** In a folder, as a Windows server lists them. */
const LORAS = ['l.safetensors', 'ep\\1.safetensors', 'ep\\2.safetensors', 'ep\\3.safetensors']
const BLOCKS = ['blocks.0.', 'blocks.1.', 'blocks.2.']

/** A service as after a start of the app: it knows nothing but what is on disk. */
function restart(extra: Partial<GridServiceDeps> = {}): GridService {
  const deps = (r.grids as unknown as { d: GridServiceDeps }).d
  r.grids = new GridService({ ...deps, ownFolders: () => ({ base: join(r.root, 'base'), comfy: join(r.root, 'comfy'), models: modelsDir, path: nativePath }), ...extra })
  r.grids.on('job', (j: GridJob) => r.jobs.push(j))
  return r.grids
}

const inputFile = (): string => join(r.root, 'comfy', 'input', 'pose.png')

beforeEach(async () => {
  r = await makeRig()
  modelsDir = join(r.root, 'models')
  await Promise.all([...MODELS.map((m) => model(m.replace('.safetensors', ''))), ...LORAS.map((l) => lora(l.replace(/\\/g, '/').replace('.safetensors', '')))])
  await mkdir(dirname(inputFile()), { recursive: true })
  await writeFile(inputFile(), 'pose')
  templatePath = join(r.root, 'with-input.json')
  await writeFile(templatePath, JSON.stringify({ ...WORKFLOW, '10': { class_type: 'LoadImage', inputs: { image: 'pose.png' } }, '8': { ...WORKFLOW['8'], inputs: { ...WORKFLOW['8'].inputs, extra: ['10', 0] } } }))
  sent = []
  for (const comfy of [r.comfy1, r.comfy2]) {
    const { client } = comfy
    const info = objectInfo(MODELS) as Record<string, { input: { required: Record<string, unknown> } }>
    info.LoraLoaderModelOnly.input.required.lora_name = [LORAS, {}]
    info.ModelMergeTiny = { input: { required: { model1: ['MODEL'], model2: ['MODEL'], ...Object.fromEntries(BLOCKS.map((b) => [b, ['FLOAT', {}]])) } } }
    comfy.info = info
    const prompts = new Map<string, string>()
    const queue = client.queuePrompt
    client.queuePrompt = async (prompt, ...rest) => {
      const answer = await queue(prompt, ...rest)
      prompts.set(`${answer.promptId}.png`, JSON.stringify(prompt))
      if (comfy === r.comfy1) sent.push(JSON.stringify(prompt))
      return answer
    }
    client.viewImage = async (img) => png(prompts.get(img.filename) as string)
  }
  restart()
  await r.startFirst()
})
afterEach(async () => {
  hooks.write = hooks.stage = null
  await r.cleanUp()
})

const ratio = (values: number[]): GridAxis => ({ kind: 'ratio', loraIndex: null, values })
const sweep = (over: Partial<GridRequest> = {}): GridRequest => r.oneCard({ axis: ratio([0, 0.5, 1]), prompts: ['one', 'two'], templatePath, ...over })
const dir = (id: string): string => join(r.gridsDir, id)
const text = (id: string): Promise<string> => readFile(join(dir(id), 'grid.json'), 'utf8')
const record = async (id: string): Promise<GridRecord> => JSON.parse(await text(id)) as GridRecord
const change = async (id: string, fn: (rec: GridRecord) => void): Promise<void> => {
  const rec = await record(id)
  fn(rec)
  await writeFile(join(dir(id), 'grid.json'), `${JSON.stringify(rec, null, 2)}\n`)
}
const folders = async (): Promise<string[]> => (await readdir(r.gridsDir).catch(() => [] as string[])).sort()
const run = async (req: GridRequest = sweep()): Promise<GridJob> => r.ended((await r.grids.start(req)).id)
const at = (job: GridJob, col: number, row: number): GridJob['cells'][number] => job.cells.find((c) => c.col === col && c.row === row) as GridJob['cells'][number]
const reusedOf = (job: GridJob): string[] => job.cells.filter((c) => c.reused).map((c) => `${c.col}/${c.row}`)
const codes = (p: GridAddPlan): string[] => p.confirms.map((c) => c.code)
const kinds = (p: GridAddPlan): string[] => p.confirms.map((c) => c.code.split(':')[0])

/** The note about the LoRA weights the source reported. */
const earlier = (n: number, sample: string): string =>
  `While the earlier sweep ran that images were copied from, ComfyUI reported ${n} LoRA weights it did not load (for example ${sample}). Its log does not say which LoRA or job they belong to: it can be a LoRA of that sweep (it may be for another model, or no longer in this sweep), a LoRA loader in the workflow, or another job on the same server.`

/** Every file of a sweep's folder, with its time. */
async function everything(id: string): Promise<Record<string, string>> {
  const out: Record<string, string> = {}
  for (const n of (await readdir(dir(id))).sort()) out[n] = `${(await stat(join(dir(id), n))).mtimeMs} ${(await readFile(join(dir(id), n))).toString('latin1')}`
  return out
}
/** What each cell shows: the prompt inside its image. */
async function shown(job: GridJob): Promise<Record<string, string>> {
  const out: Record<string, string> = {}
  for (const c of job.cells) out[`${c.col}/${c.row}`] = c.file ? (await readFile(join(dir(job.id), c.file))).toString('latin1') : c.status
  return out
}
/** Adds with every question answered, and waits for the end. The source must be as it was. */
async function add(id: string, changes: GridAddChanges): Promise<GridJob> {
  const before = await everything(id)
  const plan = await r.grids.addPlan(id, changes)
  expect(plan.blocks).toEqual([])
  const n = sent.length
  const started = await r.grids.addTo(id, changes, codes(plan))
  expect(started.id).not.toBe(id)
  const job = await r.ended(started.id)
  expect(reusedOf(job)).toHaveLength(plan.reused)
  expect(sent.length - n).toBe(plan.cells - plan.reused)
  expect(await everything(id)).toEqual(before)
  return job
}
/** The result is the sweep a normal start of the same request makes: every image under the settings it was made with, by the
 *  very same prompt. */
async function likeNormal(job: GridJob): Promise<void> {
  const normal = await run({ ...structuredClone(job.request), templatePath })
  expect(normal.status).toBe('done')
  expect(await shown(job)).toEqual(await shown(normal))
}
/** Refused by the plan and by the start itself, with this text; nothing is made, sent or changed. */
async function refused(id: string, changes: GridAddChanges, why: string | RegExp): Promise<GridAddPlan> {
  const [have, before, n] = [await folders(), await everything(id), sent.length]
  const plan = await r.grids.addPlan(id, changes)
  expect(plan.blocks.join(' ')).toMatch(why)
  await expect(r.grids.addTo(id, changes, codes(plan))).rejects.toThrow(why)
  expect([await folders(), await everything(id), sent.length]).toEqual([have, before, n])
  return plan
}

describe('the request', () => {
  it('takes the lists it is given and everything else from what was saved', () => {
    const saved = sweep({ axisY: { kind: 'loraStrength', loraIndex: 0, values: [0, 1] }, twoGpus: { first: { index: 0, name: 'x' }, second: { index: 1, name: 'y' }, confirmed: [], references: true } })
    const copy = structuredClone(saved)
    const { twoGpus: _, ...rest } = saved
    expect(applyAdd(saved, {})).toEqual(rest)
    expect(applyAdd(saved, { values: [1, 0], valuesY: [2, 0, 1], prompts: ['x'], templatePath: 'other', recipe: {} })).toEqual({ ...rest, axis: ratio([1, 0]), axisY: { ...saved.axisY, values: [2, 0, 1] }, prompts: ['x'] })
    expect(saved).toEqual(copy)
  })

  it('numbers the columns of files, and turns one prompt with seeds into seed rows and back', () => {
    const files = sweep({ axis: { kind: 'modelFile', loraIndex: null, values: [0, 1], models: ['a', 'b'] } })
    expect(applyAdd(files, { files: ['c', 'a', 'b'] }).axis).toEqual({ kind: 'modelFile', loraIndex: null, values: [0, 1, 2], models: ['c', 'a', 'b'] })
    const one = sweep({ prompts: ['one'] })
    const seeds = applyAdd(one, { seeds: [5, 6] })
    expect(seeds).toEqual({ ...one, rowKind: 'seeds', seeds: [5, 6] })
    expect(seedsOf(seeds)).toEqual([5, 6])
    expect(applyAdd(seeds, { seeds: [6], prompts: ['one', 'two'] })).toEqual({ ...one, rowKind: 'prompts', seed: 6, prompts: ['one', 'two'] })
    // Taking a seed away keeps the rows seeds.
    expect(applyAdd(seeds, { seeds: [6] })).toMatchObject({ rowKind: 'seeds', seeds: [6] })
  })

  it('refuses what is no list of the right things', () => {
    for (const bad of [null, 'x', { values: 'x' }, { values: ['1'] }, { values: Array.from({ length: 101 }, () => 1) }, { files: ['a'] }, { valuesY: [1] }, { prompts: [1] }, { seeds: ['1'] }]) {
      expect(() => applyAdd(sweep(), bad), JSON.stringify(bad)).toThrow(ADD_BAD)
    }
    const files = sweep({ axis: { kind: 'modelFile', loraIndex: null, values: [0, 1], models: ['a', 'b'] } })
    expect(() => applyAdd(files, { values: [0, 1, 2] })).toThrow(ADD_BAD)
    expect(() => applyAdd(sweep(), { seeds: [1, 2] })).toThrow(ADD_ROWS)
    expect(() => applyAdd(sweep(), { seeds: [] })).toThrow('at least one seed')
  })
})

describe('the key of an image', () => {
  const at0 = { col: 0, row: 0 }
  const key = (over: Partial<GridRequest> = {}, cell = at0, blocks: string[] | null = null): string => cellKey({ recipe: BASE, axis: ratio([0.5, 1]), prompts: ['p', 'q'], seed: 1, templatePath: 't', ...over }, cell, blocks)
  const withLora = (name: string, strength = 1, clipStrength = 1): MergeRecipe => ({ ...BASE, loras: [{ name, strength, clipStrength }] })

  it('is the same for the same settings, wherever they are and however they are written', () => {
    expect(key()).toBe(key({ axis: ratio([1, 0.50]), prompts: ['q', 'p'], templatePath: 'other' }, { col: 1, row: 1 }))
    expect(key()).toBe(key({ recipe: { ...BASE, outputName: 'another' } }))
    expect(key()).toBe(key({ rowKind: 'seeds', prompts: ['p'], seeds: [3, 1], seed: 9 }, { col: 0, row: 1 }))
    const { a, ...rest } = BASE
    expect(key()).toBe(key({ recipe: { ...rest, a } }))
    expect(key({ recipe: withLora('x\\l.safetensors') })).toBe(key({ recipe: withLora('x/l.safetensors') }))
    expect(key({ axis: ratio([-0, 1]) })).toBe(key({ axis: ratio([0, 1]) }))
    // A block with its own value and one that takes the ratio are the same merge.
    const blocks = { ...BASE, mode: 'blocks' as const, blockNode: 'ModelMergeTiny' }
    expect(key({ recipe: { ...blocks, blocks: { 'blocks.0.': 0.5 } } }, at0, BLOCKS)).toBe(key({ recipe: { ...blocks, blocks: { 'blocks.1.': 0.5, 'blocks.0.': 0.5 } } }, at0, BLOCKS))
  })

  it('is another one for anything that can change the image', () => {
    const all = [
      key(),
      key({ axis: ratio([0.5001, 1]) }),
      key({}, { col: 0, row: 1 }),
      key({ seed: 2 }),
      key({ prompts: ['p ', 'q'] }),
      key({ recipe: { ...BASE, a: 'c.safetensors' } }),
      key({ recipe: { ...BASE, a: BASE.b, b: BASE.a } }),
      key({ recipe: { ...BASE, weightDtype: 'fp8_e4m3fn' } }),
      key({ recipe: withLora('l') }),
      key({ recipe: withLora('l', 0.5) }),
      key({ recipe: withLora('l', 1, 0.5) }),
      key({ recipe: withLora('L') }),
      key({ recipe: { ...withLora('l'), loras: [...withLora('l').loras, ...withLora('m').loras] } }),
      key({ recipe: { ...withLora('l'), loras: [...withLora('m').loras, ...withLora('l').loras] } }),
      // A field this version does not know, as a later one may add.
      key({ recipe: { ...withLora('l'), loras: [{ name: 'l', strength: 1, clipStrength: 1, blocks: { 1: 0 } } as never] } }),
      key({ axis: { kind: 'modelFile', loraIndex: null, values: [0, 1], models: ['a.safetensors', 'b.safetensors'] } })
    ]
    expect(new Set(all).size).toBe(all.length)
    expect(() => key({ axis: ratio([Number.NaN, 1]) })).toThrow('no value')
    expect(() => key({ axisY: { ...ratio([0]), values: [Number.NaN] } })).toThrow('no value')
    expect(() => key({ axis: { kind: 'modelFile', loraIndex: null, values: [2], models: ['a'] } })).toThrow('no model file')
  })

  it('a whole image starts and ends like one', () => {
    expect(wholeImage(png('some pixels'))).toBe(true)
    expect(wholeImage(png('some pixels').subarray(0, -1))).toBe(false)
    expect(wholeImage(Buffer.from('some text that is long enough to be a picture'))).toBe(false)
    expect(wholeImage(Buffer.alloc(0))).toBe(false)
    const jpg = Buffer.concat([Buffer.from([0xff, 0xd8, 0xff]), Buffer.alloc(40), Buffer.from([0xff, 0xd9])])
    expect([wholeImage(jpg), wholeImage(jpg.subarray(0, -2))]).toEqual([true, false])
    const webp = Buffer.concat([Buffer.from('RIFF'), Buffer.from([32, 0, 0, 0]), Buffer.from('WEBP'), Buffer.alloc(28)])
    expect([wholeImage(webp), wholeImage(webp.subarray(0, -1))]).toEqual([true, false])
  })
})

describe('adding to a sweep', () => {
  it('copies what exists to its new place, makes only the rest and leaves the old sweep alone', async () => {
    const old = await run()
    await r.grids.setFavourites(old.id, [{ col: 1, row: 1 }, { col: 2, row: 0 }])
    const changes = { values: [1, 0.25, 0.5], prompts: ['zero', 'two', 'one'] }
    expect(await r.grids.addPlan(old.id, changes)).toEqual({ cells: 9, reused: 4, blocks: [], confirms: [] })
    const n = sent.length
    const job = await add(old.id, changes)
    expect(job).toMatchObject({ status: 'done', error: null, continuedFrom: { id: old.id, reused: 4 }, templateName: old.templateName })
    expect(job.sourceId).toBeUndefined()
    expect(job.request).toEqual({ ...old.request, axis: ratio([1, 0.25, 0.5]), prompts: ['zero', 'two', 'one'] })
    // Column by column, and nothing for a cell that has its image.
    expect(sent.slice(n)).toHaveLength(5)
    expect(r.comfy1.seen.slice(n)).toEqual(['1|zero|5', '0.25|zero|5', '0.25|two|5', '0.25|one|5', '0.5|zero|5'])
    expect(reusedOf(job)).toEqual(['0/1', '2/1', '0/2', '2/2'])
    expect(at(job, 0, 2)).toEqual({ col: 0, row: 2, status: 'done', file: 'c0-r2.png', error: null, seconds: at(old, 2, 0).seconds, reused: true })
    expect(at(job, 0, 0).reused).toBeUndefined()
    expect(job.cells.every((c) => c.madeAt === undefined)).toBe(true)
    // The stars follow their images.
    expect(job.favourites).toEqual([{ col: 2, row: 1 }, { col: 0, row: 2 }])
    expect(await readFile(join(dir(job.id), 'template.json'), 'utf8')).toBe(await readFile(join(dir(old.id), 'template.json'), 'utf8'))
    expect((await record(job.id)).job).toEqual(job)
    expect((await restart().getJob(job.id))).toEqual(job)
    expect((await r.grids.list()).map((j) => j.id).sort()).toEqual([old.id, job.id].sort())
    await likeNormal(job)
  })

  it('an image in every cell of a column: no prompt goes out for it', async () => {
    const old = await run()
    const n = r.comfy1.seen.length
    const job = await add(old.id, { values: [0, 0.5, 0.7, 1] })
    expect(r.comfy1.seen.slice(n)).toEqual(['0.7|one|5', '0.7|two|5'])
    expect(job.continuedFrom?.reused).toBe(6)
  })

  it('two settings: values moved, taken out and put in on both, with prompts and seeds', async () => {
    const recipe: MergeRecipe = { ...BASE, loras: [{ name: LORAS[0], strength: 0.4, clipStrength: 0.4 }] }
    const old = await run(sweep({ recipe, axisY: { kind: 'loraStrength', loraIndex: 0, values: [0, 0.5, 1] } }))
    expect(old.status).toBe('done')
    const job = await add(old.id, { values: [1, 0.3, 0], valuesY: [1, 0.2, 0.5], prompts: ['two', 'new'] })
    expect(job.cells).toHaveLength(18)
    expect(reusedOf(job)).toEqual(['0/0', '2/0', '0/2', '2/2'])
    await likeNormal(job)

    // One prompt left, then more seeds: the old seed is still the same image.
    const seeds = await add(job.id, { prompts: ['two'], seeds: [9, 5] })
    expect(seeds.request).toMatchObject({ rowKind: 'seeds', seeds: [9, 5], prompts: ['two'] })
    expect(seeds.continuedFrom).toEqual({ id: job.id, reused: 9 })
    await likeNormal(seeds)
  })

  it('a block ratio, with blocks that take the ratio', async () => {
    const recipe: MergeRecipe = { ...BASE, mode: 'blocks', blockNode: 'ModelMergeTiny', blocks: { 'blocks.2.': 0.9 }, ratio: 0.5 }
    const old = await run(sweep({ recipe, axis: ratio([0, 0.5]), axisY: { kind: 'blockRatio', loraIndex: null, values: [0, 1], blockKeys: ['blocks.0.'] } }))
    const job = await add(old.id, { values: [0.5, 0.75, 0], valuesY: [0.5, 1, 0] })
    expect(job.continuedFrom?.reused).toBe(8)
    await likeNormal(job)
  })

  it('LoRA files, in an extra slot with the strength down the page', async () => {
    const recipe: MergeRecipe = { ...BASE, loras: [{ name: LORAS[1], strength: 1, clipStrength: 1 }] }
    const axis: GridAxis = { kind: 'loraFile', loraIndex: 0, values: [0, 1], loraFiles: [LORAS[1], LORAS[2]], extraSlot: true }
    const old = await run(sweep({ recipe, axis, axisY: { kind: 'loraStrength', loraIndex: 0, values: [0.5, 1] } }))
    expect(old.status).toBe('done')
    const files = old.files as NonNullable<GridJob['files']>
    // The file the slot was made with goes, others come before and after the one that stays.
    const job = await add(old.id, { files: [LORAS[3], LORAS[2], LORAS[0]], valuesY: [1, 0.25] })
    expect(job.request.axis).toMatchObject({ values: [0, 1, 2], loraFiles: [LORAS[3], LORAS[2], LORAS[0]], extraSlot: true })
    expect(reusedOf(job)).toEqual(['1/0', '1/2'])
    expect((await record(job.id)).version).toBe(4)
    await likeNormal(job)
    // Records: the old ones as they were, new ones for the new files, none for the file that went.
    const names = (job.files ?? []).map((f) => `${f.kind} ${f.name}`).sort()
    expect(names).toEqual(['input pose.png', 'lora ep/2.safetensors', 'lora ep/3.safetensors', 'lora l.safetensors', 'model a.safetensors', 'model b.safetensors'])
    for (const f of files.filter((x) => x.name !== 'ep/1.safetensors')) expect(job.files).toContainEqual(f)
  })

  it('model files', async () => {
    const old = await run(sweep({ axis: { kind: 'modelFile', loraIndex: null, values: [0, 1, 2], models: MODELS.slice(0, 3) } }))
    // A file that was taken out may be gone.
    await rm(join(modelsDir, 'diffusion_models', 'b.safetensors'))
    const job = await add(old.id, { files: ['d.safetensors', 'c.safetensors', 'a.safetensors'] })
    expect(reusedOf(job)).toEqual(['1/0', '2/0', '1/1', '2/1'])
    expect((job.files ?? []).filter((f) => f.kind === 'model').map((f) => f.name).sort()).toEqual(['a.safetensors', 'c.safetensors', 'd.safetensors'])
    await likeNormal(job)
  })

  it('a value that is there twice: each cell gets its own image and star, or shares the only one', async () => {
    const old = await run(sweep({ axis: ratio([0.5, 1, 0.5]), prompts: ['one'] }))
    // The two are told apart by their bytes only.
    await writeFile(join(dir(old.id), 'c2-r0.png'), png('the second 0.5'))
    await r.grids.setFavourites(old.id, [{ col: 2, row: 0 }])
    const both = await add(old.id, { values: [0, 0.5, 0.5] })
    expect([(await shown(both))['1/0'], (await shown(both))['2/0']]).toEqual([(await shown(old))['0/0'], png('the second 0.5').toString('latin1')])
    expect(both.favourites).toEqual([{ col: 2, row: 0 }])
    await rm(join(dir(old.id), 'c0-r0.png'))
    const shared = await add(old.id, { values: [0, 0.5, 0.5] })
    expect(reusedOf(shared)).toEqual(['1/0', '2/0'])
    expect((await shown(shared))['1/0']).toBe((await shown(shared))['2/0'])
  })

  it('equal numbers written in another way, and rounded ones, are the same value', async () => {
    const old = await run(sweep({ axis: ratio([0.1 + 0.2, 1]) }))
    expect(old.request.axis.values).toEqual([0.3, 1])
    const job = await add(old.id, { values: [0.30000000000000004, 0.30001, Number('.8'), 1.0] })
    expect(job.request.axis.values).toEqual([0.3, 0.3, 0.8, 1])
    expect(reusedOf(job)).toHaveLength(6)
    await likeNormal(job)
  })

  it('a sweep that was stopped or partly failed: what is not a whole image of its own cell is made', async () => {
    const old = await run(sweep({ axis: ratio([0, 0.25, 0.5, 0.75, 1]), prompts: ['one'] }))
    restart()
    const image = (col: number): string => join(dir(old.id), `c${col}-r0.png`)
    await rm(image(0))
    await writeFile(image(1), (await readFile(image(1))).subarray(0, -5))
    await change(old.id, (rec) => {
      rec.job.status = 'cancelled'
      // This cell points at the image of another one.
      rec.job.cells[2].file = 'c4-r0.png'
      Object.assign(rec.job.cells[3], { status: 'error', error: 'broken' })
    })
    const n = r.comfy1.seen.length
    const job = await add(old.id, {})
    expect(r.comfy1.seen.slice(n)).toEqual(['0|one|5', '0.25|one|5', '0.5|one|5', '0.75|one|5'])
    expect([job.status, reusedOf(job)]).toEqual(['done', ['4/0']])
    await likeNormal(job)
  })

  it('uses the workflow in the folder of the source, not the file as it is now', async () => {
    const old = await run()
    const workflow = await readFile(templatePath)
    await writeFile(templatePath, '{}')
    const job = await add(old.id, { values: [0, 0.5, 0.6, 1] })
    await writeFile(templatePath, workflow)
    await likeNormal(job)
  })

  it('any change of any sweep gives what a normal start gives', async () => {
    // A small generator with a fixed seed: the same cases on every PC.
    let state = 7
    const rand = (n: number): number => {
      state = (state * 1103515245 + 12345) % 2 ** 31
      return Math.floor((state / 2 ** 31) * n)
    }
    const pick = <T>(all: T[], min: number, max: number): T[] => {
      const left = all.slice()
      return Array.from({ length: min + rand(max - min + 1) }, () => left.splice(rand(left.length), 1)[0])
    }
    const recipe: MergeRecipe = { ...BASE, loras: [{ name: LORAS[0], strength: 0.4, clipStrength: 0.4 }] }
    const numbers = [0, 0.25, 0.5, 0.75, 1]
    let copied = 0
    for (let i = 0; i < 24; i++) {
      const kind = (['ratio', 'loraFile', 'modelFile', 'blockRatio'] as const)[i % 4]
      const names = kind === 'modelFile' ? MODELS : LORAS
      const files = pick(names, 2, 3)
      const base =
        kind === 'ratio'
          ? { recipe, axis: ratio(pick(numbers, 2, 3)) }
          : kind === 'blockRatio'
            ? { recipe: { ...recipe, mode: 'blocks' as const, blockNode: 'ModelMergeTiny' }, axis: { ...ratio(pick(numbers, 2, 3)), kind, blockKeys: BLOCKS.slice(1) } }
            : { recipe, axis: { kind, loraIndex: kind === 'loraFile' ? 0 : null, values: files.map((_, k) => k), [kind === 'loraFile' ? 'loraFiles' : 'models']: files } as GridAxis }
      const hasY = kind !== 'modelFile' && rand(2) === 1
      const old = await run(sweep({ ...base, ...(hasY ? { axisY: { kind: 'loraStrength', loraIndex: 0, values: pick(numbers, 2, 2) } } : {}), prompts: pick(['one', 'two', 'three'], 1, 2) }))
      expect(old.status).toBe('done')
      const changes: GridAddChanges = {
        ...(kind === 'loraFile' || kind === 'modelFile' ? { files: pick(names, 2, 4) } : { values: pick(numbers, 2, 4) }),
        ...(hasY ? { valuesY: pick(numbers, 2, 3) } : {}),
        ...(rand(2) ? { prompts: ['two'], seeds: pick([5, 6, 7], 1, 2) } : { prompts: pick(['one', 'two', 'three'], 1, 2) })
      }
      const plan = await r.grids.addPlan(old.id, changes)
      if (plan.blocks.length) {
        expect([ADD_NOTHING_NEW, ADD_NOTHING_OLD]).toContain(plan.blocks.join())
        continue
      }
      const job = await add(old.id, changes)
      copied += job.continuedFrom?.reused ?? 0
      await likeNormal(job)
    }
    expect(copied).toBeGreaterThan(20)
  })
})

describe('afterwards it is a sweep like any other', () => {
  const more = { values: [0, 0.5, 0.6, 0.7, 1] }

  it('cancelled, it keeps the copied images, and the rest can be made later', async () => {
    const old = await run()
    r.comfy1.holdFrom = r.comfy1.seen.length + 2
    const { id, status } = await r.grids.addTo(old.id, more, [])
    expect(status).toBe('running')
    await until(() => r.comfy1.holding === 1, 'the second new image')
    await r.grids.cancel(id)
    r.comfy1.release()
    const cut = await r.ended(id)
    expect(cut.status).toBe('cancelled')
    expect(cut.cells.filter((c) => c.status === 'done')).toHaveLength(7)
    restart()
    expect(await r.grids.finishPlan(id)).toEqual({ missing: 3, blocks: [], confirms: [] })
    await r.grids.finishMissing(id, [])
    const job = await r.ended(id)
    expect([job.status, reusedOf(job).length, job.continuedFrom?.reused]).toEqual(['done', 6, 6])
    await likeNormal(job)
  })

  it('cancelled before the first new image it stays, as every sweep that ran does', async () => {
    const old = await run()
    r.comfy1.holdFrom = r.comfy1.seen.length + 1
    const { id } = await r.grids.addTo(old.id, more, [])
    await until(() => r.comfy1.holding === 1, 'the first new image')
    await r.grids.cancel(id)
    r.comfy1.release()
    expect((await r.ended(id)).cells.map((c) => c.status).filter((s) => s === 'done')).toHaveLength(6)
  })

  it('it can be added to again, zoomed into, started again and deleted, and so can the source', async () => {
    const old = await run()
    const job = await add(old.id, more)
    const again = await add(job.id, { values: [0.1, 0.6] })
    expect(again.continuedFrom).toEqual({ id: job.id, reused: 2 })
    expect((await r.ended((await r.grids.zoom(job.id, { values: [0.5, 0.55, 0.6] })).id)).continuedFrom).toBeUndefined()
    expect((await run(job.request)).cells.some((c) => c.reused)).toBe(false)
    await r.grids.delete(old.id)
    expect((await r.grids.getJob(job.id))?.continuedFrom?.id).toBe(old.id)
    await r.grids.delete(job.id)
  })

  it('takes the warnings along: they are about the copied images too', async () => {
    const old = await run()
    restart()
    await change(old.id, (rec) => Object.assign(rec.job, { notes: ['Something about these images.', 5], loraNotLoaded: { count: 2, sample: ['x'] } }))
    const job = await add(old.id, more)
    // The count is that of the earlier sweep, so it is told as a note and not as this sweep's own.
    expect(job.notes).toEqual(['Something about these images.', earlier(2, 'x')])
    expect(job.loraNotLoaded).toBeUndefined()
    expect((await r.grids.getJob(job.id))?.notes).toEqual(job.notes)
  })

  it('counts the weights that are not loaded from zero, and checks its own LoRA files', async () => {
    const recipe: MergeRecipe = { ...BASE, loras: [{ name: LORAS[1], strength: 1, clipStrength: 1 }] }
    const old = await run(sweep({ recipe, axis: { kind: 'loraFile', loraIndex: 0, values: [0, 1], loraFiles: [LORAS[1], LORAS[2]] }, prompts: ['one'] }))
    const listen = (l: (text: string) => void): (() => void) => {
      r.first.on('log', l)
      return () => void r.first.off('log', l)
    }
    restart({ onServerLog: listen })
    await change(old.id, (rec) => Object.assign(rec.job, { notes: ["ep\\1.safetensors fits only 50% of model A's layers; the rest is skipped."], loraNotLoaded: { count: 30, sample: ['a', 'b', 'c', 'd'] } }))
    // A text encoder part that a diffusion model has no use for.
    await safetensors('loras/ep/3.safetensors', Object.fromEntries(['diffusion_model.blocks.0.proj', 'lora_te_text_model_encoder_layers_0_mlp_fc1'].flatMap((m) => ['lora_down', 'lora_up'].map((k) => [`${m}.${k}.weight`, { dtype: 'F16', shape: [4, 4], data_offsets: [0, 0] }]))))
    r.comfy1.holdFrom = r.comfy1.seen.length + 1
    const { id } = await r.grids.addTo(old.id, { files: [LORAS[2], LORAS[3]] }, [])
    await until(() => r.comfy1.holding === 1, 'the new image')
    for (let i = 0; i < 3; i++) r.first.emit('log', `lora key not loaded: diffusion_model.x.${i}.lora_up.weight\n`)
    r.comfy1.release()
    const job = await r.ended(id)
    expect(job.loraNotLoaded).toMatchObject({ count: 3 })
    expect(job.notes).toEqual([expect.stringMatching(/^ep\\3\.safetensors also changes the text encoder/), earlier(30, 'a, b, c')])
  })

  it('leaves the count of the earlier sweep out when no image made with a LoRA was copied', async () => {
    const recipe: MergeRecipe = { ...BASE, loras: [{ name: LORAS[1], strength: 1, clipStrength: 1 }] }
    const old = await run(sweep({ recipe, axis: { kind: 'loraFile', loraIndex: 0, values: [0, 1], loraFiles: [LORAS[1], LORAS[2]] }, axisY: { kind: 'loraStrength', loraIndex: 0, values: [0, 1] }, prompts: ['one'] }))
    restart()
    await change(old.id, (rec) => Object.assign(rec.job, { loraNotLoaded: { count: 30, sample: ['a'] } }))
    // The one image that is copied has the LoRA at strength 0.
    const without = await add(old.id, { files: [LORAS[1], LORAS[3]], valuesY: [0, 0.5] })
    expect([reusedOf(without), without.notes, without.loraNotLoaded]).toEqual([['0/0'], undefined, undefined])
    expect((await add(old.id, { files: [LORAS[1], LORAS[3]] })).notes).toEqual([earlier(30, 'a')])
  })

  it('takes the note about images that were made later along only with such an image', async () => {
    const old = await run()
    restart()
    const why = 'ComfyUI 0.49.0 before, ComfyUI 0.50.0 later'
    await change(old.id, (rec) => {
      rec.job.notes = [laterNote([{ code: 'x', message: 'x', note: why }]) as string]
      for (const c of rec.job.cells) if (c.col === 2) c.madeAt = 5
    })
    expect((await add(old.id, { values: [0, 0.5, 0.6] })).notes).toBeUndefined()
    const job = await add(old.id, { values: [0.6, 1] })
    expect(job.notes).toEqual([`Some of the copied images may have been made later, with Finish missing images, and not under the same conditions as the others: ${why}.`])
    // Which of the copied images it is about is not in the record: it goes on with any of them, and not without.
    expect((await add(job.id, { values: [0.7, 1] })).notes).toEqual(job.notes)
    expect((await add(job.id, { values: [0.7, 0.6] })).notes).toBeUndefined()
  })

  it('damaged hints about the copy are dropped when it is read, not the sweep', async () => {
    const old = await run()
    const job = await add(old.id, more)
    for (const bad of [5, null, 'x', {}, { id: '../x', reused: 1 }, { id: old.id, reused: 99 }, { id: old.id, reused: 0.5 }, { id: old.id, reused: '6' }, { id: old.id }]) {
      await change(job.id, (rec) => {
        Object.assign(rec.job, { continuedFrom: bad })
        Object.assign(rec.job.cells[0], { reused: 'yes' })
      })
      const read = await restart().getJob(job.id)
      expect([read?.status, read?.cells.length, read?.continuedFrom, read?.cells[0].reused, read?.cells[1].reused]).toEqual(['done', 10, undefined, undefined, true])
    }
  })
})

describe('the notes that go along', () => {
  const recipe: MergeRecipe = { ...BASE, loras: [{ name: 'l', strength: 1, clipStrength: 1 }] }
  const notesOf = (over: Partial<GridJob>, cols: number[], workflowLoras = false, req: Partial<GridRequest> = { recipe }, unchecked?: string[]): string[] => {
    const cells = [0, 1, 2].map((col) => ({ col, row: 0, status: 'done', file: `c${col}-r0.png`, error: null, seconds: 1, ...(col === 0 ? { reused: true } : col === 2 ? { madeAt: 5 } : {}) }) as GridJob['cells'][number])
    const job = { request: { recipe: BASE, axis: ratio([0, 0.5, 1]), prompts: ['p'], seed: 1, templatePath: 't', ...req }, cells, ...over } as GridJob
    return carriedNotes(job, cols.map((c) => cells[c]), workflowLoras, unchecked)
  }

  it('knows every note of the LoRA check, and no other', () => {
    const info: LoraFileInfo = { name: 'x', size: 1, baseHint: null, readable: true, error: null, blockedReason: null, keyStyle: 'kohya', modules: 10, textEncoderModules: 0, match: 1 } as never
    const all = [
      loraRules([{ ...info, readable: false }, { ...info, readable: false, error: 'EIO' }], 'diffusion', 'sweep').warnings,
      loraRules([{ ...info, modules: 0, textEncoderModules: 3 }], 'checkpoint', 'sweep').warnings,
      loraRules([{ ...info, match: null, keyStyle: 'diffusers' }, { ...info, match: null, keyStyle: 'unknown' }], 'diffusion', 'sweep').warnings,
      loraRules([{ ...info, match: 0.5, textEncoderModules: 3 }], 'diffusion', 'sweep').warnings
    ].flat()
    expect(all).toHaveLength(7)
    expect(all.filter((n) => !isLoraCheckNote(n))).toEqual([])
    for (const n of ['The app could not check whether the LoRAs fit: it did not start this server, so it does not read its files.', 'The app could not check whether the LoRAs fit model A, because model A could not be read (EIO).']) expect(isLoraCheckNote(n), n).toBe(true)
    for (const n of ['Something else.', laterNote([{ code: '', message: '', note: 'x' }]) as string, earlier(2, 'x')]) expect(isLoraCheckNote(n), n).toBe(false)
    expect(notesOf({ notes: [...all, 'Something else.'] }, [0, 1, 2])).toEqual(['Something else.'])
    // The new sweep could not check its LoRAs: what is known about them stays, not what was about others.
    const half = (n: string): string => `${n} fits only 50% of model A's layers; the rest is skipped.`
    expect(notesOf({ notes: [half('l'), half('l2')] }, [1], false, undefined, ['l'])).toEqual([half('l')])
  })

  it('the note about a copy with other conditions goes along with an image that was not copied then', () => {
    const notes = ['Some images were copied from an earlier sweep, and the others were not made under the same conditions: x.']
    expect(notesOf({ notes }, [1])).toEqual(['Some of the copied images may have been made later, with Add to this sweep, and not under the same conditions as the others: x.'])
    // Column 0 was copied itself, column 2 was made with Finish missing images, which has its own note.
    expect(notesOf({ notes }, [0, 2])).toEqual([])
  })

  it('the count of weights goes along only with images that its run made with LoRAs', () => {
    const loraNotLoaded = { count: 1, sample: [] }
    const one = 'While the earlier sweep ran that images were copied from, ComfyUI reported 1 LoRA weight it did not load. '
    expect(notesOf({ loraNotLoaded }, [1])).toEqual([expect.stringContaining(one)])
    expect(notesOf({ loraNotLoaded }, [0])).toEqual([])
    const off = { recipe: { ...recipe, loras: [{ name: 'l', strength: 0, clipStrength: 1 }] } }
    expect(notesOf({ loraNotLoaded }, [1], false, off)).toEqual([])
    expect(notesOf({ loraNotLoaded }, [1], false, { recipe: { ...off.recipe, kind: 'checkpoint' } })).toHaveLength(1)
    // The LoRA can be one of the workflow, which stays.
    expect(notesOf({ loraNotLoaded }, [1], true, off)).toHaveLength(1)
    // One that was about a still earlier sweep stays with the images copied from there.
    expect(notesOf({ notes: [earlier(2, 'x')] }, [0])).toEqual([earlier(2, 'x')])
    expect(notesOf({ notes: [earlier(2, 'x')] }, [1])).toEqual([])
    for (const bad of ['y', 5, { count: 'x' }, { count: 0 }, { count: 1.5 }]) expect(notesOf({ loraNotLoaded: bad as never, notes: 'x' as never }, [1])).toEqual([])
  })
})

describe('what stops it', () => {
  const more = { values: [0, 0.5, 0.6, 1] }

  it('ids, codes and changes that are not valid', async () => {
    const { id } = await run()
    for (const bad of [null, 5, '../x', 'gone']) {
      await expect(r.grids.addPlan(bad, more)).rejects.toThrow('That grid is not known.')
      await expect(r.grids.addTo(bad, more, [])).rejects.toThrow('That grid is not known.')
    }
    await expect(r.grids.addTo(id, more, 'x')).rejects.toThrow('not valid')
    await refused(id, { values: 5 } as never, ADD_BAD)
    await refused(id, { values: [0] }, 'Use 2 to 8 values.')
    await refused(id, { values: [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] }, 'Use 2 to 8 values.')
    await refused(id, { values: [0, 2] }, 'The ratio must be between 0 and 1.')
    await refused(id, { prompts: ['one', '2', '3', '4', '5'] }, 'Use 1 to 4 prompts.')
    await refused(id, { prompts: ['one', ' '] }, 'Every prompt needs text.')
    await refused(id, { prompts: ['one'], seeds: [5, 6, 7, 8, 9] }, 'Use 1 to 4 seeds.')
    await refused(id, { prompts: ['one'], seeds: [5, 5] }, 'The seeds must all be different.')
    await refused(id, { prompts: ['one', 'two'], seeds: [5, 6] }, ADD_ROWS)
    expect(r.grids.isBusy()).toBe(false)
  })

  it('nothing to make, or nothing to copy', async () => {
    const { id } = await run()
    expect(await refused(id, {}, ADD_NOTHING_NEW)).toMatchObject({ cells: 6, reused: 6 })
    await refused(id, { values: [1, 0] }, ADD_NOTHING_NEW)
    expect(await refused(id, { values: [0.1, 0.2] }, ADD_NOTHING_OLD)).toMatchObject({ cells: 4, reused: 0 })
    await refused(id, { seeds: [6] }, ADD_NOTHING_OLD)
  })

  it('it ran on two cards', async () => {
    const { id } = await run(r.req({ prompts: ['one', 'two'] }))
    await until(() => !r.grids.isBusy(), 'the second server to stop')
    await refused(id, { values: [0.2, 0.5, 0.8] }, ADD_TWO_CARDS)
  })

  it('it, or another sweep, runs', async () => {
    const old = await run()
    r.comfy1.holdFrom = 1
    const { id } = await r.grids.start(sweep())
    await refused(old.id, more, 'A grid is already running')
    expect((await r.grids.addPlan(id, more)).blocks).toEqual(['This sweep is running. Wait for it to finish or cancel it first.'])
    await expect(r.grids.addTo(id, more, [])).rejects.toThrow('A grid is already running')
    r.comfy1.release()
    await r.ended(id)
  })

  it('it is being finished, scored or deleted, or a reference image renders', async () => {
    const { id } = await run()
    let scoring: string | null = 'This grid is being scored. Cancel the scoring first.'
    let rendering: string | null = null
    let binned!: () => void
    const bin = new Promise<undefined>((ok) => (binned = () => ok(undefined)))
    restart({ deleteBlocked: () => scoring, externalBusy: () => rendering, trashItem: () => bin })
    await refused(id, more, 'This grid is being scored.')
    scoring = null
    rendering = 'Model A alone is being rendered for a grid.'
    await refused(id, more, 'Model A alone is being rendered')
    rendering = null
    await rm(join(dir(id), 'c0-r0.png'))
    const finishing = r.grids.finishMissing(id, [])
    await expect(r.grids.addTo(id, more, [])).rejects.toThrow('A grid is already running')
    await finishing
    await r.ended(id)
    const deleted = r.grids.delete(id)
    await refused(id, more, 'This sweep is being deleted.')
    binned()
    await deleted
  })

  it('the record or the workflow is damaged', async () => {
    const { id } = await run()
    restart()
    await change(id, (rec) => (rec.job.request.axis.values[0] = 'x' as never))
    await refused(id, more, ADD_DAMAGED)
    await change(id, (rec) => {
      rec.job.request.axis.values[0] = 0
      rec.job.cells[3] = { ...rec.job.cells[0] }
    })
    await refused(id, more, ADD_DAMAGED)
    const other = await run()
    await writeFile(join(dir(other.id), 'template.json'), '{ nope')
    await refused(other.id, more, /workflow that was saved with this sweep cannot be used\. The file is not valid JSON/)
    await rm(join(dir(other.id), 'template.json'))
    await refused(other.id, more, /workflow that was saved with this sweep cannot be used/)
  })

  it('a file it uses is another one now or is gone; the files are named', async () => {
    const { id } = await run()
    await model('b', 'x')
    await refused(id, more, '"b.safetensors" has changed since this sweep was made')
    await rm(join(modelsDir, 'diffusion_models', 'b.safetensors'))
    await refused(id, more, /b\.safetensors" is not there any more/)
    await model('b')
    await writeFile(inputFile(), 'POSE')
    await refused(id, more, '"pose.png" has changed since this sweep was made')
  })

  it('a changed LoRA file stops it only while its column stays', async () => {
    const axis: GridAxis = { kind: 'loraFile', loraIndex: 0, values: [0, 1, 2], loraFiles: LORAS.slice(1), extraSlot: true }
    const { id } = await run(sweep({ recipe: { ...BASE, loras: [{ name: LORAS[1], strength: 1, clipStrength: 1 }] }, axis }))
    await lora('ep/2', 'trained again')
    await refused(id, { files: LORAS }, '"ep/2.safetensors" has changed since this sweep was made')
    const job = await add(id, { files: [LORAS[0], LORAS[1], LORAS[3]] })
    await likeNormal(job)
  })

  it('no server', async () => {
    const { id } = await run()
    const deps = (r.grids as unknown as { d: GridServiceDeps }).d
    restart({ getConnection: async () => ({ ...(await deps.getConnection()), reachable: false }) })
    // How many there would be is known all the same.
    expect(await refused(id, more, 'No ComfyUI server is reachable')).toMatchObject({ cells: 8, reused: 6 })
  })
})

describe('what the user has to agree to', () => {
  const more = { values: [0, 0.5, 0.6, 1] }

  it('another ComfyUI or app version: asked, noted, and asked again of the new sweep', async () => {
    const old = await run()
    restart()
    await change(old.id, (rec) => (rec.appVersion = '0.30.0'))
    r.versions.one = '0.50.0'
    const plan = await r.grids.addPlan(old.id, more)
    expect(kinds(plan)).toEqual(['app', 'version'])
    expect(plan.confirms.map((c) => c.message).join(' ')).toMatch(/the new images can look different.*The new images can look a little different/)
    await expect(r.grids.addTo(old.id, more, codes(plan).slice(1))).rejects.toThrow('Agree to this first: This sweep was made with version 0.30.0')
    expect(await folders()).toEqual([old.id])
    const job = await add(old.id, more)
    expect(job.notes).toEqual([expect.stringMatching(/^Some images were copied from an earlier sweep, and the others were not made under the same conditions: version 0\.30\.0.*ComfyUI 0\.49\.0 before, ComfyUI 0\.50\.0 later\.$/)])
    expect(await record(job.id)).toMatchObject({ appVersion: '0.30.0', serverVersion: '0.49.0' })
    expect(kinds(await r.grids.addPlan(job.id, { values: [0, 0.1] }))).toEqual(['app', 'version'])
  })

  it('no note when no new image was made', async () => {
    const old = await run()
    r.versions.one = '0.50.0'
    r.comfy1.holdFrom = r.comfy1.seen.length + 1
    const { id } = await r.grids.addTo(old.id, more, codes(await r.grids.addPlan(old.id, more)))
    await until(() => r.comfy1.holding === 1, 'the first new image')
    await r.grids.cancel(id)
    r.comfy1.release()
    expect((await r.ended(id)).notes).toBeUndefined()
  })

  it('no file records: asked, and the new sweep does not claim to know the files either', async () => {
    const old = await run()
    restart()
    await change(old.id, (rec) => delete rec.job.files)
    expect(kinds(await r.grids.addPlan(old.id, more))).toEqual(['no-records'])
    const job = await add(old.id, more)
    expect(job.files).toBeUndefined()
  })

  it('another server: where the first images were made stays in the record', async () => {
    const old = await run()
    restart()
    await change(old.id, (rec) => Object.assign(rec.job, { own: false, serverUrl: 'http://10.0.0.9:8188' }))
    expect(kinds(await r.grids.addPlan(old.id, more))).toEqual(['server'])
    const job = await add(old.id, more)
    expect([job.own, job.serverUrl]).toEqual([false, 'http://10.0.0.9:8188'])
    r.live.mode = 'url'
    const mine = await run(sweep())
    expect(kinds(await r.grids.addPlan(mine.id, more))).toEqual(['no-records'])
  })
})

describe('while the images are copied', () => {
  const more = { values: [0, 0.5, 0.6, 1] }
  /** Holds the copy at its n-th image. */
  function holdCopy(n: number): { held: () => boolean; release: () => void } {
    let release!: () => void
    const open = new Promise<void>((ok) => (release = ok))
    let seen = 0
    hooks.write = async (path) => {
      if (/^c\d+-r\d+\./.test(nativePath.basename(path)) && ++seen === n) await open
    }
    return { held: () => seen >= n, release }
  }

  it('the source is not deleted, nothing else starts, and nobody sees half a sweep', async () => {
    const old = await run()
    const copy = holdCopy(3)
    const events = r.jobs.length
    const started = r.grids.addTo(old.id, more, [])
    await until(copy.held, 'the copy')
    await expect(r.grids.delete(old.id)).rejects.toThrow('The images of this sweep are being copied')
    await expect(r.grids.start(sweep())).rejects.toThrow('A grid is already running')
    await expect(r.grids.finishMissing(old.id, [])).rejects.toThrow('A grid is already running')
    expect((await r.grids.list()).map((j) => j.id)).toEqual([old.id])
    expect(r.jobs).toHaveLength(events)
    const quiet = { isBusy: () => false }
    const services = { merge: quiet, lora: { ...quiet, isTableRunning: () => false }, extract: { isBusy: false }, combine: { isBusy: false }, diff: { isBusy: false }, quant: quiet, scores: quiet, grids: r.grids }
    expect(heavyBusyWhat(services as HeavyServices)).toBe('a sweep')
    copy.release()
    const { id } = await started
    // From here on the source may go.
    await r.grids.delete(old.id)
    await likeNormal(await r.ended(id))
  })

  it('cancelled: nothing is left of it, nothing was sent, and it can be started again', async () => {
    const old = await run()
    const [before, n] = [await everything(old.id), sent.length]
    const copy = holdCopy(3)
    const started = r.grids.addTo(old.id, more, [])
    started.catch(() => undefined)
    await until(copy.held, 'the copy')
    expect(r.grids.cancelStart()).toBe(true)
    copy.release()
    await expect(started).rejects.toThrow(GRID_START_CANCELLED)
    expect([await folders(), await everything(old.id), sent.length, r.grids.isBusy(), r.grids.cancelStart()]).toEqual([[old.id], before, n, false, false])
    hooks.write = null
    await likeNormal(await add(old.id, more))
  })

  it('the app closes: nothing is left either', async () => {
    const old = await run()
    const copy = holdCopy(2)
    const started = r.grids.addTo(old.id, more, [])
    started.catch(() => undefined)
    await until(copy.held, 'the copy')
    r.grids.close()
    copy.release()
    await expect(started).rejects.toThrow('The app is closing.')
    expect(await folders()).toEqual([old.id])
  })

  it('a full disk, for an image or for the record: refused, and nothing is left', async () => {
    const old = await run()
    const before = await everything(old.id)
    const full = (): never => {
      throw Object.assign(new Error('ENOSPC: no space left on device'), { code: 'ENOSPC' })
    }
    const cases: Array<[(path: string) => Promise<void> | void, string]> = [
      // A part of the image is there already.
      [async (path) => {
        if (!path.endsWith('c1-r1.png')) return
        const { writeFile: write } = await vi.importActual<Fs>('node:fs/promises')
        await write(path, 'part')
        full()
      }, 'The images could not be copied, so nothing was started: ENOSPC'],
      [(path) => void (path.endsWith('template.json') && full()), 'ENOSPC'],
      [(path) => void (path.endsWith('grid.json.tmp') && full()), 'The grid could not be saved: ENOSPC'],
      [(path) => void (path.endsWith('grid.json.tmp') && existsSync(join(dirname(path), 'c0-r0.png')) && full()), 'The grid could not be saved: ENOSPC']
    ]
    for (const [write, why] of cases) {
      hooks.write = write
      await expect(r.grids.addTo(old.id, more, [])).rejects.toThrow(why)
      hooks.write = null
      expect([await folders(), r.grids.isBusy()]).toEqual([[old.id], false])
      expect(await everything(old.id)).toEqual(before)
    }
    await likeNormal(await add(old.id, more))
  })

  it('an image that goes away after the check is made like the others', async () => {
    const old = await run()
    hooks.write = async (path) => {
      if (path.endsWith('template.json')) await rm(join(dir(old.id), 'c2-r1.png'))
    }
    const n = r.comfy1.seen.length
    const job = await r.ended((await r.grids.addTo(old.id, more, [])).id)
    hooks.write = null
    expect(r.comfy1.seen.slice(n)).toEqual(['0.6|one|5', '0.6|two|5', '1|two|5'])
    expect(job.continuedFrom?.reused).toBe(5)
    await likeNormal(job)
  })

  it('an input file that changes after the check is refused by the hash of its copy', async () => {
    const old = await run()
    await rm(join(r.root, 'base', 'input'), { recursive: true, force: true })
    hooks.stage = () => writeFile(inputFile(), 'POSE')
    await expect(r.grids.addTo(old.id, more, [])).rejects.toThrow('"pose.png" has changed since this sweep was made')
    expect(await folders()).toEqual([old.id])
  })

  it('what is left of a cancelled copy never names an image that is gone: the record goes first', async () => {
    const old = await run()
    const removed = vi.spyOn(promises, 'unlink')
    const copy = holdCopy(3)
    const started = r.grids.addTo(old.id, more, [])
    started.catch(() => undefined)
    await until(copy.held, 'the copy')
    r.grids.cancelStart()
    copy.release()
    await expect(started).rejects.toThrow(GRID_START_CANCELLED)
    const gone = removed.mock.calls.map(([path]) => nativePath.basename(String(path)))
    removed.mockRestore()
    expect(gone[0]).toBe('grid.json')
    expect(gone).toContain('c0-r0.png')
  })

  it('a crash half way: the sweep reads as stopped without images, and can be made', async () => {
    const old = await run()
    await r.grids.setFavourites(old.id, [{ col: 0, row: 0 }])
    const copy = holdCopy(3)
    const started = r.grids.addTo(old.id, more, [])
    started.catch(() => undefined)
    await until(copy.held, 'the copy')
    // The app is gone: another one reads a copy of what it left, because the old service still lives in this process.
    const left = join(r.root, 'grids-after-the-crash')
    await cp(r.gridsDir, left, { recursive: true })
    r.grids.cancelStart()
    copy.release()
    await expect(started).rejects.toThrow()
    hooks.write = null
    r.gridsDir = left
    restart({ gridsDir: left })
    const id = (await folders()).find((f) => f !== old.id) as string
    expect(existsSync(join(dir(id), 'c0-r0.png'))).toBe(true)
    const cut = (await r.grids.getJob(id)) as GridJob
    // A star is for an image, and there is none.
    expect(cut.favourites).toBeUndefined()
    expect([cut.status, cut.continuedFrom, cut.cells.every((c) => c.status === 'cancelled' && c.file === null)]).toEqual(['cancelled', { id: old.id, reused: 0 }, true])
    await r.grids.finishMissing(id, [])
    const job = await r.ended(id)
    expect(job.status).toBe('done')
    await likeNormal(job)
  })
})
