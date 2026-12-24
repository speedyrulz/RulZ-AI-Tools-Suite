// Sweeps and their LoRAs: the check before the start (the Merge page's rules, on real header files), the count of weights
// ComfyUI says it skipped, and the texts the pages show. The real services over the fake servers of tests/fixtures/twoGpu.ts.
import { existsSync } from 'node:fs'
import { mkdir, readdir, readFile, writeFile } from 'node:fs/promises'
import * as nativePath from 'node:path'
import { dirname, join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { GridJob, GridRequest } from '@shared/grid'
import { DEFAULT_RECIPE, type LoraFileInfo, type MergeRecipe } from '@shared/merge'
import { GridService, type GridServiceDeps } from '../src/main/grid/service'
import { checkMerge, describeLoraFile, describeModelFile } from '../src/main/merge/inspect'
import { readSafetensorsHeader } from '../src/main/models/safetensors'
import { buildAdapters, type AdapterServices } from '../src/main/queue/adapters'
import { QueueService } from '../src/main/queue/service'
import { QueueStore } from '../src/main/queue/store'
import { buildBlockState, gridBlockReason, sweepLoraProblem, sweepWarnings, type GridFormSlice } from '../src/renderer/src/lib/grid'
import { makeRig, objectInfo, until, WORKFLOW, type Rig } from './fixtures/twoGpu'

// Waits here end on an event, so a slow PC only needs more time.
vi.setConfig({ testTimeout: 30_000, hookTimeout: 30_000 })

const lora = (name: string, strength = 1): MergeRecipe['loras'][number] => ({ name, strength, clipStrength: 1 })
const layers = (name: (i: number) => string, n: number): string[] => Array.from({ length: n }, (_, i) => name(i))
const loraKeys = (module: (i: number) => string, n = 2): string[] =>
  Array.from({ length: n }, (_, i) => [`${module(i)}.lora_down.weight`, `${module(i)}.lora_up.weight`]).flat()

const FITS = loraKeys((i) => `diffusion_model.blocks.${i}.proj`)
const OTHER = loraKeys((i) => `diffusion_model.double_blocks.${i}.attn`)
const HALF = [...loraKeys((i) => `diffusion_model.blocks.${i}.proj`), ...loraKeys((i) => `diffusion_model.other.${i}.proj`)]
const NO_FIT = 'bad.safetensors does not fit model A: none of its 2 layers are in A. It is probably for another model type.'

let r: Rig
let root: string
let modelsDir: string

async function file(rel: string, keys: string[]): Promise<string> {
  const path = join(modelsDir, ...rel.split('/'))
  await mkdir(dirname(path), { recursive: true })
  const header = Buffer.from(JSON.stringify(Object.fromEntries(keys.map((k) => [k, { dtype: 'F16', shape: [4, 4], data_offsets: [0, 0] }]))))
  const length = Buffer.alloc(8)
  length.writeBigUInt64LE(BigInt(header.length))
  await writeFile(path, Buffer.concat([length, header]))
  return path
}

const LORAS = ['good.safetensors', 'bad.safetensors', 'half.safetensors', 'combined.safetensors', 'broken.safetensors', 'gone.safetensors', 'te.safetensors']

/** /object_info that lists every LoRA of these tests. */
const listed = (): Record<string, unknown> => ({
  ...objectInfo(),
  LoraLoaderModelOnly: { input: { required: { model: ['MODEL'], lora_name: [LORAS, {}], strength_model: ['FLOAT', {}] } } }
})

/** The service of the rig with the own server's folders and log, as the app wires it. */
function makeService(extra: Partial<GridServiceDeps> = {}): GridService {
  const deps = (r.grids as unknown as { d: GridServiceDeps }).d
  return new GridService({
    ...deps,
    ownFolders: () => ({ base: join(root, 'base'), comfy: join(root, 'comfy'), models: modelsDir, path: nativePath }),
    onServerLog: (l) => {
      r.first.on('log', l)
      return () => {
        r.first.off('log', l)
      }
    },
    ...extra
  })
}

beforeEach(async () => {
  r = await makeRig()
  root = r.root
  modelsDir = join(root, 'models')
  await file('diffusion_models/a.safetensors', layers((i) => `blocks.${i}.proj.weight`, 8))
  await file('diffusion_models/b.safetensors', layers((i) => `blocks.${i}.proj.weight`, 8))
  await file('loras/good.safetensors', FITS)
  await file('loras/bad.safetensors', OTHER)
  await file('loras/half.safetensors', HALF)
  await file('loras/combined.safetensors', ['rz_oft.diffusion_model.blocks.0.proj.oft_blocks'])
  await writeFile(join(modelsDir, 'loras', 'broken.safetensors'), 'not one')
  r.comfy1.info = listed()
  r.comfy2.info = listed()
  r.grids = makeService()
})
afterEach(async () => {
  await r.cleanUp()
})

const recipeWith = (names: string[], over: Partial<MergeRecipe> = {}): MergeRecipe => ({ ...r.oneCard().recipe, loras: names.map((n) => lora(n)), ...over })
const sweep = (names: string[], over: Partial<GridRequest> = {}): GridRequest => r.oneCard({ recipe: recipeWith(names), ...over })
const folders = async (dir: string): Promise<string[]> => (existsSync(dir) ? await readdir(dir) : [])
const run = async (req: GridRequest): Promise<GridJob> => {
  const { id } = await r.grids.start(req)
  return r.ended(id)
}
const listeners = (): number[] => [r.first.listenerCount('log'), r.second.listenerCount('log')]

describe('the LoRA check before a sweep', () => {
  /** The workflow reads an image only the ComfyUI folder has: a sweep that starts copies it. */
  async function withInput(): Promise<string> {
    await mkdir(join(root, 'comfy', 'input'), { recursive: true })
    await writeFile(join(root, 'comfy', 'input', 'pose.png'), 'png')
    const path = join(root, 'with-input.json')
    await writeFile(path, JSON.stringify({ ...WORKFLOW, '10': { class_type: 'LoadImage', inputs: { image: 'pose.png' } }, '8': { ...WORKFLOW['8'], inputs: { ...WORKFLOW['8'].inputs, extra: ['10', 0] } } }))
    return path
  }

  const refused = async (req: GridRequest, text: string): Promise<void> => {
    await expect(r.grids.start(req)).rejects.toThrow(text)
    await until(() => !r.grids.isBusy(), 'the service to be free')
    expect(await folders(r.gridsDir)).toEqual([])
    expect(await folders(join(root, 'base', 'input'))).toEqual([])
    expect(r.procs).toHaveLength(1)
    expect(r.comfy1.seen).toEqual([])
  }

  it('refuses a LoRA for another model, with the Merge page\'s words, at strength 0 too', async () => {
    await r.startFirst()
    const templatePath = await withInput()
    const recipe = recipeWith([], { loras: [lora('good.safetensors'), lora('bad.safetensors', 0)] })
    const axis = { kind: 'loraStrength' as const, loraIndex: 1, values: [0, 0] }
    await refused(r.oneCard({ recipe, axis, templatePath }), NO_FIT)
    await refused(r.req({ recipe, templatePath }), NO_FIT)
    // The same text as the Merge page's check of these files.
    const a = await readSafetensorsHeader(join(modelsDir, 'diffusion_models', 'a.safetensors'))
    const bad = await readSafetensorsHeader(join(modelsDir, 'loras', 'bad.safetensors'))
    const source = { info: describeModelFile('a.safetensors', a), header: a }
    const check = checkMerge({ kind: 'diffusion', mode: 'bake', a: source, b: null, c: null, objectInfo: {}, ramFreeBytes: null, loras: [describeLoraFile('bad.safetensors', bad, a, null)] })
    expect(check.problems).toEqual([NO_FIT])
  })

  it('refuses a combined file of the Trainer', async () => {
    await r.startFirst()
    await refused(sweep(['combined.safetensors']), 'combined.safetensors: This file holds several adapters in one')
  })

  it('notes a LoRA that fits only in part, and keeps the note with the sweep', async () => {
    await r.startFirst()
    const job = await run(sweep(['half.safetensors']))
    expect(job.status).toBe('done')
    expect(job.notes).toEqual(["half.safetensors fits only 50% of model A's layers; the rest is skipped."])
  })

  it('adds no note when every LoRA fits, and reads nothing without LoRAs', async () => {
    await r.startFirst()
    expect((await run(sweep(['good.safetensors']))).notes).toBeUndefined()
    r.grids = makeService({ ownFolders: () => ({ base: join(root, 'base'), comfy: join(root, 'comfy'), models: join(root, 'nowhere'), path: nativePath }) })
    expect((await run(sweep([]))).notes).toBeUndefined()
  })

  it('never refuses for a file it cannot read', async () => {
    await r.startFirst()
    const job = await run(sweep(['broken.safetensors', 'gone.safetensors']))
    expect(job.status).toBe('done')
    expect(job.notes).toHaveLength(2)
    expect(job.notes?.[0]).toMatch(/^broken\.safetensors could not be read \(.*\), so it was not checked\.$/)
    expect(job.notes?.[1]).toMatch(/^gone\.safetensors could not be read \(.*\), so it was not checked\.$/)
  })

  it('still refuses a combined file when model A cannot be read, and notes that A was not checked', async () => {
    await r.startFirst()
    await writeFile(join(modelsDir, 'diffusion_models', 'a.safetensors'), 'not one')
    await refused(sweep(['combined.safetensors']), 'several adapters in one')
    const job = await run(sweep(['bad.safetensors']))
    expect(job.status).toBe('done')
    expect(job.notes).toEqual([expect.stringMatching(/^The app could not check whether the LoRAs fit model A, because model A could not be read \(/)])
  })

  it('only notes a missing models folder', async () => {
    await r.startFirst()
    const gone = join(root, 'nowhere')
    r.grids = makeService({ ownFolders: () => ({ base: join(root, 'base'), comfy: join(root, 'comfy'), models: gone, path: nativePath }) })
    expect((await run(sweep(['bad.safetensors']))).notes).toEqual([`The app could not check whether the LoRAs fit: the models folder "${gone}" was not found.`])
  })

  it('only notes a server by URL, and does not listen to the own server\'s log', async () => {
    await r.startFirst()
    r.live.mode = 'url'
    const before = listeners()
    r.comfy2.holdFrom = 1
    const { id } = await r.grids.start(sweep(['bad.safetensors']))
    await until(() => r.comfy2.holding === 1)
    expect(listeners()).toEqual(before)
    r.comfy2.release()
    const job = await r.ended(id)
    expect(job.status).toBe('done')
    expect(job.notes).toEqual(['The app could not check whether the LoRAs fit: it did not start this server, so it does not read its files.'])
  })

  it('does not check a Model file sweep', async () => {
    await r.startFirst()
    const axis = { kind: 'modelFile' as const, loraIndex: null, values: [0, 1], models: ['a.safetensors', 'b.safetensors'] }
    const job = await run(sweep(['bad.safetensors'], { axis }))
    expect(job.status).toBe('done')
    expect(job.notes).toBeUndefined()
  })

  describe('of checkpoints', () => {
    const CKPT_WORKFLOW = {
      ...WORKFLOW,
      '1': { class_type: 'CheckpointLoaderSimple', inputs: { ckpt_name: 'a.safetensors' } }
    }
    const ckptSweep = async (name: string): Promise<GridRequest> => {
      const templatePath = join(root, 'ckpt.json')
      await writeFile(templatePath, JSON.stringify(CKPT_WORKFLOW))
      const info = {
        ...listed(),
        CheckpointLoaderSimple: { input: { required: { ckpt_name: [['a.safetensors', 'b.safetensors'], {}] } } },
        CheckpointSave: { input: { required: {} } },
        CLIPMergeSimple: { input: { required: {} } },
        LoraLoader: { input: { required: { lora_name: [LORAS, {}] } } }
      }
      r.comfy1.info = info
      return sweep([], { recipe: recipeWith([name], { kind: 'checkpoint' }), templatePath })
    }
    beforeEach(async () => {
      // Only the keys under the checkpoint prefix are the diffusion model.
      const keys = [...layers((i) => `model.diffusion_model.blocks.${i}.proj.weight`, 8), 'first_stage_model.decoder.weight']
      await file('checkpoints/a.safetensors', keys)
      await file('checkpoints/b.safetensors', keys)
      await file('loras/te.safetensors', loraKeys((i) => `lora_te_text_model_${i}`))
    })

    it('reads A from the checkpoints folder', async () => {
      await r.startFirst()
      await refused(await ckptSweep('bad.safetensors'), NO_FIT)
      const job = await run(await ckptSweep('good.safetensors'))
      expect(job.status).toBe('done')
      expect(job.notes).toBeUndefined()
    })

    it('takes a LoRA that only changes the text encoder, and counts its skipped text-encoder weights', async () => {
      await r.startFirst()
      r.comfy1.holdFrom = 1
      const { id } = await r.grids.start(await ckptSweep('te.safetensors'))
      await until(() => r.comfy1.holding === 1)
      r.procs[0].say('lora key not loaded: lora_te_text_model_0.lora_down.weight\n')
      r.comfy1.release()
      const job = await r.ended(id)
      expect(job.notes).toEqual(['te.safetensors only changes the text encoder (2 layers).'])
      expect(job.loraNotLoaded).toEqual({ count: 1, sample: ['lora_te_text_model_0.lora_down.weight'] })
    })
  })

  it('ends a queued sweep as failed with the text', async () => {
    await r.startFirst()
    const { EventEmitter } = await import('node:events')
    const none = (): object => Object.assign(new EventEmitter(), { jobs: () => [] })
    const services = { merge: none(), lora: none(), extract: none(), combine: none(), quant: none(), grids: r.grids, settings: () => r.live.own, ownRecord: () => null }
    const q = new QueueService({
      store: new QueueStore(join(root, 'queue.json')),
      adapters: buildAdapters(services as unknown as AdapterServices),
      host: {
        busyWhat: () => null,
        target: async () => ({ ok: true, target: { mode: 'own' } }),
        place: () => ({ mode: 'own' }),
        wsl: () => ({ comfyDir: r.live.own.comfyDir, modelsDir: '' }),
        freeOwnServer: async () => undefined
      },
      onState: () => undefined,
      pollMs: 5,
      memoryWaitMs: 30
    })
    await q.load()
    await q.add({ kind: 'grid', recipe: sweep(['bad.safetensors']) } as never)
    q.start()
    await until(() => !q.get().running, 'the queue to stop')
    expect(q.get().entries.map((e) => [e.status, e.error])).toEqual([['error', NO_FIT]])
    await q.dispose()
  })
})

describe('the LoRA weights ComfyUI skipped', () => {
  const held = async (req: GridRequest): Promise<string> => {
    if (r.first.state().status !== 'running') await r.startFirst()
    r.comfy1.holdFrom = r.comfy2.holdFrom = 1
    const { id } = await r.grids.start(req)
    await until(() => r.comfy1.holding === 1, 'a held prompt')
    return id
  }
  const line = (key: string): string => `lora key not loaded: ${key}\n`

  it('counts each key once, over chunks and CRLF, without text-encoder keys', async () => {
    const id = await held(sweep(['good.safetensors']))
    const p = r.procs[0]
    p.say('lora key not loaded: diffusion_model.q.lora_up.we')
    p.say('ight\r\nlora key not loaded: lora_te1_x.lora_down.weight\r\nNOT LOADED diffusion_model.r.alpha\r\n')
    p.sayErr('lora key not loaded: diffusion_model.q.lora_up.weight\r\n')
    // The last line has no end yet: it counts when the sweep ends.
    p.say('lora key not loaded: diffusion_model.s.alpha')
    r.comfy1.release()
    const job = await r.ended(id)
    expect(job.loraNotLoaded).toEqual({ count: 3, sample: ['diffusion_model.q.lora_up.weight', 'diffusion_model.r.alpha', 'diffusion_model.s.alpha'] })
  })

  it('keeps 5 examples and nothing from before or after the sweep', async () => {
    await r.startFirst()
    r.procs[0].say(line('before'))
    const id = await held(sweep([]))
    for (let i = 1; i <= 7; i++) r.procs[0].say(line(`k${i}`))
    r.comfy1.release()
    const job = await r.ended(id)
    r.procs[0].say(line('after'))
    expect(job.loraNotLoaded).toEqual({ count: 7, sample: ['k1', 'k2', 'k3', 'k4', 'k5'] })
    expect((await r.grids.getJob(id))?.loraNotLoaded).toEqual(job.loraNotLoaded)
  })

  it('has no field when no line came', async () => {
    await r.startFirst()
    expect('loraNotLoaded' in (await run(sweep(['good.safetensors'])))).toBe(false)
  })

  it('counts both servers of a sweep on two cards together, without joining their lines', async () => {
    const id = await held(r.req({ recipe: recipeWith(['good.safetensors']) }))
    await until(() => r.comfy2.holding === 1, 'the second card to hold')
    r.procs[0].say('lora key not loaded: one')
    r.proc2()?.say(line('two'))
    r.proc2()?.say(line('both'))
    r.procs[0].say('.a\n' + line('both'))
    r.comfy1.release()
    r.comfy2.release()
    const job = await r.ended(id)
    expect(job.loraNotLoaded?.count).toBe(3)
    expect([...(job.loraNotLoaded?.sample ?? [])].sort()).toEqual(['both', 'one.a', 'two'])
  })

  it('listens on the second server only for a sweep on two cards', async () => {
    const before = listeners()
    await held(sweep([]))
    expect(listeners()).toEqual([before[0] + 1, before[1]])
    r.comfy1.release()
  })

  const ends: Array<[string, (id: string) => Promise<unknown> | void]> = [
    ['done', () => {
      r.comfy1.release()
      r.comfy2.release()
    }],
    ['failed cells', () => {
      r.comfy1.failWhen = r.comfy2.failWhen = () => true
      r.comfy1.release()
      r.comfy2.release()
    }],
    ['cancelled', (id) => r.grids.cancel(id)],
    ['the first server lost', () => r.comfy1.die()],
    ['the first server stopped', () => r.first.stop()],
    ['the app closing', () => r.grids.close()]
  ]
  for (const cards of [1, 2]) {
    for (const [name, end] of ends) {
      if (cards === 1 && name === 'the first server stopped') continue
      it(`stops listening when a sweep on ${cards} ${cards === 1 ? 'card' : 'cards'} ends: ${name}`, async () => {
        const before = listeners()
        const id = await held(cards === 1 ? sweep([]) : r.req())
        expect(listeners()).toEqual([before[0] + 1, before[1] + cards - 1])
        await end(id)
        if (name !== 'the app closing') await r.ended(id)
        await until(() => listeners().join() === before.join(), 'the listeners to be gone')
      })
    }
  }

  it('keeps counting on the first card when the second server is lost, and stops listening at the end', async () => {
    const before = listeners()
    const id = await held(r.req())
    await until(() => r.comfy2.holding === 1, 'the second card to hold')
    r.comfy2.die()
    r.procs[0].say(line('kept'))
    r.comfy1.release()
    expect((await r.ended(id)).loraNotLoaded?.count).toBe(1)
    await until(() => listeners().join() === before.join(), 'the listeners to be gone')
  })
})

describe('notes and counts in grid.json', () => {
  const stars = [{ col: 0, row: 0 }]

  it('survive a reload and starring', async () => {
    await r.startFirst()
    r.comfy1.holdFrom = 1
    const { id } = await r.grids.start(sweep(['half.safetensors']))
    await until(() => r.comfy1.holding === 1)
    r.procs[0].say('lora key not loaded: k\n')
    r.comfy1.release()
    const job = await r.ended(id)
    const fresh = makeService()
    const read = (await fresh.list())[0]
    expect([read.notes, read.loraNotLoaded]).toEqual([job.notes, { count: 1, sample: ['k'] }])
    for (const svc of [r.grids, fresh]) {
      const starred = await svc.setFavourites(id, stars)
      expect([starred.notes, starred.loraNotLoaded]).toEqual([read.notes, read.loraNotLoaded])
    }
    const version = JSON.parse(await readFile(join(r.gridsDir, id, 'grid.json'), 'utf8')).version
    expect(version).toBeUndefined()
  })

  it('a malformed value in a saved file breaks nothing', async () => {
    await r.startFirst()
    const { id } = await r.grids.start(sweep([]))
    await r.ended(id)
    const path = join(r.gridsDir, id, 'grid.json')
    const saved = JSON.parse(await readFile(path, 'utf8'))
    for (const bad of [null, 'text', 7, [null, 1, {}], { count: 'x', sample: 5 }]) {
      await writeFile(path, JSON.stringify({ ...saved, job: { ...saved.job, notes: bad, loraNotLoaded: bad } }))
      const read = (await makeService().list())[0]
      expect(sweepWarnings(read)).toEqual([])
    }
  })
})

describe('the texts on the pages', () => {
  const warn = (v: unknown): string[] => sweepWarnings(v as GridJob)

  it('shows the notes, then the skipped weights, without naming whose they are', () => {
    expect(warn({})).toEqual([])
    expect(warn({ notes: ['A note.', 'A note.', ''], loraNotLoaded: { count: 9, sample: ['a', 'b', 'c', 'd'] } })).toEqual([
      'A note.',
      'While this sweep ran, ComfyUI reported 9 LoRA weights it did not load (for example a, b, c). Its log does not say which LoRA or job they belong to: it can be a LoRA of this sweep (it may be for another model), a LoRA loader in the workflow, or another job on the same server.'
    ])
    expect(warn({ loraNotLoaded: { count: 1, sample: null } })[0]).toMatch(/reported 1 LoRA weight it did not load\. Its log/)
    expect(warn({ loraNotLoaded: { count: 0, sample: [] } })).toEqual([])
  })

  const info = (name: string, over: Partial<LoraFileInfo> = {}): LoraFileInfo => ({
    ...describeLoraFile(name, null, null, null),
    readable: true,
    keyStyle: 'comfy',
    modules: 2,
    match: 0,
    ...over
  })
  const recipe: MergeRecipe = { ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors', loras: [lora('bad.safetensors')] }
  const check = { a: describeModelFile('a.safetensors', null), loras: [info('bad.safetensors')], blockNodes: [] }

  it('takes the LoRA problem from the Merge page\'s check only when it is of these files', () => {
    expect(sweepLoraProblem(recipe, check)).toBe(NO_FIT)
    expect(sweepLoraProblem(recipe, null)).toBeNull()
    expect(sweepLoraProblem({ ...recipe, a: 'other.safetensors' }, check)).toBeNull()
    expect(sweepLoraProblem({ ...recipe, loras: [lora('good.safetensors')] }, check)).toBeNull()
    expect(sweepLoraProblem({ ...recipe, loras: [...recipe.loras, lora('good.safetensors')] }, check)).toBeNull()
    expect(sweepLoraProblem(recipe, { ...check, loras: [info('bad.safetensors', { match: 0.5 })] })).toBeNull()
  })

  it('is the reason why Start is off, but not for a Model file sweep', () => {
    const form: GridFormSlice = {
      template: { path: 't.json', name: 't.json', error: null, warnings: [], modelLoader: { id: '1', classType: 'UNETLoader' }, promptInput: null, seedInputs: [], imageOutputs: ['9'], defaultPrompt: null },
      axisKey: 'ratio',
      valuesText: '0.2, 0.8',
      models: ['a.safetensors', 'b.safetensors'],
      blockKeys: [],
      axisYKey: 'none',
      valuesTextY: '',
      blockKeysY: [],
      rowKind: 'prompts',
      prompts: ['one'],
      seed: 1,
      seeds: [1],
      grids: [],
      starting: false
    } as GridFormSlice
    expect(gridBlockReason(buildBlockState(true, form, recipe, check))).toBe(NO_FIT)
    expect(gridBlockReason(buildBlockState(true, form, recipe, null))).toBeNull()
    expect(gridBlockReason(buildBlockState(true, { ...form, axisKey: 'modelFile' }, recipe, check))).toBeNull()
  })
})
