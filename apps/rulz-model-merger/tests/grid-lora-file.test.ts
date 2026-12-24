// Sweeps with LoRA files as columns (the axis kind loraFile): the shared rules, and the real GridService over the fake servers of
// tests/fixtures/twoGpu.ts with real LoRA headers and grid files. What must never happen: a column with another file than its
// label says, a damaged record that is shown, or another kind of sweep that gets a new record version.
import { cp, mkdir, readFile, rm, utimes, writeFile } from 'node:fs/promises'
import * as nativePath from 'node:path'
import { dirname, join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  axisLabel,
  axisPairProblem,
  gridRecordVersion,
  gridRowLabel,
  gridYLabel,
  isFileAxis,
  loraFileLabels,
  lorasOfSweep,
  mergeOfSweep,
  recipeForCell,
  type GridAxis,
  type GridJob,
  type GridRecord,
  type GridRequest
} from '@shared/grid'
import { MAX_LORAS, type MergeRecipe } from '@shared/merge'
import { referenceProblem } from '@shared/scores'
import { ZOOM_LORA_FILES, applyZoom, zoomRequest } from '@shared/zoom'
import { jobNoteFor } from '../src/main/finalNote'
import { GridService, type GridServiceDeps } from '../src/main/grid/service'
import { filesOf } from '../src/main/grid/twoGpu'
import { QueueStore } from '../src/main/queue/store'
import { validateGridRequest } from '../src/main/queue/validate'
import { GIB, makeRig, objectInfo, recipe as BASE_RECIPE, until, type FakeComfy, type Rig } from './fixtures/twoGpu'

// Waits here end on an event, so a slow PC only needs more time.
vi.setConfig({ testTimeout: 30_000, hookTimeout: 30_000 })

type Lora = MergeRecipe['loras'][number]
const lora = (name: string, strength = 1, clipStrength = 1): Lora => ({ name, strength, clipStrength })
/** As a Windows server lists them. */
const E1 = 'epochs\\cat-000010.safetensors'
const E2 = 'epochs\\cat-000020.safetensors'
const E3 = 'cat.safetensors'
const LISTED = [E1, E2, E3, 'other.safetensors', 'bad.safetensors']

const across = (over: Partial<GridAxis> = {}): GridAxis => ({ kind: 'loraFile', loraIndex: 0, values: [0, 1, 2], loraFiles: [E1, E2, E3], extraSlot: true, ...over })
const strengthDown = (loraIndex: number, values = [0, 0.5]): GridAxis => ({ kind: 'loraStrength', loraIndex, values })
const recipeWith = (loras: Lora[], over: Partial<MergeRecipe> = {}): MergeRecipe => ({ ...BASE_RECIPE, loras, ...over })
/** A request with an extra slot after `loras`. */
const extraReq = (loras: Lora[] = [], over: Partial<GridRequest> = {}): GridRequest => ({
  recipe: recipeWith([...loras, lora(E1, 0.8, 0.8)]),
  axis: across({ loraIndex: loras.length }),
  prompts: ['one', 'two'],
  seed: 5,
  templatePath: 't',
  ...over
})

describe('the shared rules', () => {
  it('labels a column with its file, never with a bare number', () => {
    expect(loraFileLabels([E1, E2, E3])).toEqual(['cat-000010', 'cat-000020', 'cat'])
    // Alike: with the folder. Alike in the folder too: with the extension.
    expect(loraFileLabels(['a\\x.safetensors', 'b/sub/X.safetensors', 'y.safetensors'])).toEqual(['a/x', 'b/sub/X', 'y'])
    expect(loraFileLabels(['a\\x.safetensors', 'a\\x.pt'])).toEqual(['a/x.safetensors', 'a/x.pt'])
    expect(loraFileLabels(['x.safetensors', 'x.ckpt'])).toEqual(['x.safetensors', 'x.ckpt'])
    expect(loraFileLabels(['cat\\10.safetensors', '20.safetensors'])).toEqual(['cat/10', '20.safetensors'])
    const req = extraReq()
    expect(req.axis.values.map((v) => axisLabel(req.axis, req.recipe, v))).toEqual(['cat-000010', 'cat-000020', 'cat'])
    expect(axisLabel(req.axis, req.recipe, Number.NaN)).toBe('LoRA file')
    expect(axisLabel(across({ loraFiles: undefined }), req.recipe, 1)).toBe('LoRA file')
    expect(isFileAxis('loraFile') && isFileAxis('modelFile') && !isFileAxis('loraStrength')).toBe(true)
  })

  it('puts the file of the column in its slot and leaves the rest of the merge alone', () => {
    const other = lora('other.safetensors', 0.3, 0.4)
    const req = extraReq([other])
    expect(recipeForCell(req, { col: 1, row: 0 })).toEqual({ ...req.recipe, loras: [other, lora(E2, 0.8, 0.8)] })
    const inPlace: GridRequest = { ...req, recipe: recipeWith([lora('old.safetensors', 0.6, 0.2), other]), axis: across({ extraSlot: undefined }) }
    expect(recipeForCell(inPlace, { col: 2, row: 1 }).loras).toEqual([lora(E3, 0.6, 0.2), other])
    expect(lorasOfSweep(inPlace).map((l) => l.name)).toEqual([E1, E2, E3, 'other.safetensors'])
    // The request's own recipe is not touched.
    expect(inPlace.recipe.loras[0].name).toBe('old.safetensors')
  })

  it('sets the strength of the files down the page; an added slot has one strength, a slot of the merge keeps its text encoder one', () => {
    const req = extraReq([], { axisY: strengthDown(0) })
    expect(recipeForCell(req, { col: 1, row: 0 }).loras).toEqual([lora(E2, 0, 0)])
    expect(recipeForCell(req, { col: 1, row: 3 }).loras).toEqual([lora(E2, 0.5, 0.5)])
    const own = { ...req, axis: across({ extraSlot: undefined }) }
    expect(recipeForCell(own, { col: 1, row: 1 }).loras).toEqual([lora(E2, 0.5, 0.8)])
    // No file is named by the row: every column has another one.
    expect(gridYLabel(req, 1)).toBe('LoRA strength 0.5')
    expect(gridYLabel(req, -1)).toBe('LoRA strength')
    expect(gridRowLabel(req, 3)).toBe('LoRA strength 0.5, two')
    expect(gridYLabel(extraReq([lora('other.safetensors')], { axisY: strengthDown(0) }), 0)).toBe('other strength 0')
  })

  it('goes with any second setting but a file one', () => {
    for (const y of [strengthDown(0), strengthDown(1), { kind: 'ratio', loraIndex: null, values: [0, 1] }, { kind: 'blockRatio', loraIndex: null, values: [0, 1], blockKeys: ['a.'] }] as GridAxis[]) {
      expect(axisPairProblem(across(), y)).toBeNull()
    }
    expect(axisPairProblem({ kind: 'ratio', loraIndex: null, values: [0, 1] }, across())).toBe('LoRA file can only be the first setting.')
    expect(axisPairProblem(across(), across())).toBe('LoRA file can only be the first setting.')
    expect(axisPairProblem(across(), { kind: 'modelFile', loraIndex: null, values: [0, 1], models: ['a', 'b'] })).toBe('A Model file sweep cannot vary a second setting.')
  })

  it('gives the merge back without the slot it added', () => {
    const other = lora('other.safetensors', 0.3)
    const req = extraReq([other])
    expect(mergeOfSweep(req)).toEqual({ ...req.recipe, loras: [other] })
    const own = { ...req, axis: across({ extraSlot: undefined }) }
    expect(mergeOfSweep(own)).toBe(own.recipe)
  })

  it('has record version 4, on two cards too, and leaves the version of every other sweep alone', () => {
    const twoGpus = { first: { index: 0, name: 'x' }, second: { index: 1, name: 'y' }, confirmed: [], references: false }
    const ratio: GridAxis = { kind: 'ratio', loraIndex: null, values: [0, 1] }
    const v = (over: Partial<GridRequest>): number | undefined => gridRecordVersion(extraReq([], over))
    expect(v({})).toBe(4)
    expect(v({ twoGpus, axisY: strengthDown(0) })).toBe(4)
    expect(v({ axis: ratio })).toBeUndefined()
    expect(v({ axis: strengthDown(0) })).toBeUndefined()
    expect(v({ axis: { kind: 'modelFile', loraIndex: null, values: [0, 1], models: ['a', 'b'] } })).toBeUndefined()
    expect(v({ axis: { kind: 'blockRatio', loraIndex: null, values: [0, 1], blockKeys: ['a.'] } })).toBe(2)
    expect(v({ axis: ratio, axisY: strengthDown(0) })).toBe(2)
    expect(v({ axis: ratio, twoGpus })).toBe(3)
  })

  it('has no Zoom in, and can be compared with a column or with Model A alone', () => {
    const req = extraReq([], { axisY: strengthDown(0) })
    expect(zoomRequest(req, { col: 1, row: 0 })).toEqual({ problem: ZOOM_LORA_FILES })
    expect(() => applyZoom(req, { values: [0, 1] })).toThrow(ZOOM_LORA_FILES)
    expect(referenceProblem(req, { kind: 'pureA' })).toBeNull()
    expect(referenceProblem(req, { kind: 'column', col: 2 })).toBeNull()
    expect(referenceProblem(req, { kind: 'column', col: 3 })).toMatch(/not in this sweep/)
  })

  it('names every file it reads, and that only one of them is loaded at a time', () => {
    const inPlace = { ...extraReq(), recipe: recipeWith([lora('old.safetensors'), lora('other.safetensors')]), axis: across({ extraSlot: undefined }) }
    expect(filesOf(inPlace)).toEqual({
      models: [{ kind: 'diffusion', name: 'a.safetensors' }, { kind: 'diffusion', name: 'b.safetensors' }],
      loras: ['other.safetensors'],
      oneLoraOf: [E1, E2, E3]
    })
    // A form that is not filled in yet.
    expect(filesOf({ axis: { kind: 'loraFile', loraIndex: 0 }, recipe: { a: 'a.safetensors' } })).toEqual({ models: [{ kind: 'diffusion', name: 'a.safetensors' }], loras: [], oneLoraOf: [] })
  })
})

describe('in the job queue', () => {
  it('keeps the files and the extra slot, through the queue file too', async () => {
    const req = extraReq([lora('other.safetensors')], { axisY: strengthDown(1), rowKind: 'prompts' })
    expect(validateGridRequest(req)).toEqual(req)
    const own = { ...req, axis: across({ extraSlot: undefined }) }
    expect('extraSlot' in validateGridRequest(own).axis).toBe(false)
    const r = await makeRig()
    try {
      const file = join(r.root, 'queue.json')
      const entry = { id: 'q1', kind: 'grid', recipe: req }
      await new QueueStore(file).save({ stopOnFailure: true, entries: [entry] } as never)
      const back = await new QueueStore(file).load()
      // The queue file's own version stays as it is.
      expect(back.file?.version).toBe(JSON.parse(await readFile(file, 'utf8')).version)
      expect(validateGridRequest((back.file?.entries[0] as { recipe: unknown }).recipe)).toEqual(req)
    } finally {
      await r.cleanUp()
    }
  })

  it('refuses damaged fields instead of guessing', () => {
    const bad = (over: Record<string, unknown>): (() => unknown) => () => validateGridRequest(extraReq([], { axis: { ...across(), ...over } as GridAxis }))
    expect(bad({ extraSlot: false })).toThrow('The extra LoRA of the sweep is not valid.')
    expect(bad({ extraSlot: 1 })).toThrow('The extra LoRA of the sweep is not valid.')
    expect(bad({ loraFiles: 'x' })).toThrow(/LoRA files/)
    expect(bad({ loraFiles: [E1, 3] })).toThrow(/LoRA file/)
    expect(bad({ loraFiles: Array.from({ length: 9 }, (_, i) => `f${i}`) })).toThrow(/LoRA files/)
    expect(bad({ kind: 'loraFiles' })).toThrow(/kind/)
  })
})

describe('in the main process', () => {
  let r: Rig
  let modelsDir: string
  let sent: Record<string, Array<Record<string, { class_type: string; inputs: Record<string, unknown> }>>>

  async function header(rel: string, keys: string[], tag = 'x'): Promise<string> {
    const path = join(modelsDir, ...rel.split(/[\\/]/))
    await mkdir(dirname(path), { recursive: true })
    const body = Buffer.from(JSON.stringify({ __metadata__: { tag }, ...Object.fromEntries(keys.map((k) => [k, { dtype: 'F16', shape: [4, 4], data_offsets: [0, 0] }])) }))
    const length = Buffer.alloc(8)
    length.writeBigUInt64LE(BigInt(body.length))
    await writeFile(path, Buffer.concat([length, body]))
    return path
  }
  const loraFile = (name: string, layer = 'blocks.0.proj', tag = name): Promise<string> =>
    header(`loras/${name}`, ['lora_down', 'lora_up'].map((k) => `diffusion_model.${layer}.${k}.weight`), tag)

  const info = (loras = LISTED): Record<string, unknown> => ({
    ...objectInfo(),
    // The app reads the list of LoRAs from this node.
    LoraLoader: { input: { required: { lora_name: [loras, {}] } } },
    LoraLoaderModelOnly: { input: { required: { model: ['MODEL'], lora_name: [loras, {}], strength_model: ['FLOAT', {}] } } }
  })
  function record(comfy: FakeComfy): void {
    sent[comfy.tag] = []
    const real = comfy.client.queuePrompt.bind(comfy.client)
    comfy.client.queuePrompt = (prompt, ...rest) => {
      sent[comfy.tag].push(prompt as (typeof sent)[string][number])
      return real(prompt, ...rest)
    }
  }
  /** The LoRAs of every prompt a server got, in the order they are applied: "name x strength". */
  const lorasSent = (tag = 'card1'): string[][] =>
    sent[tag].map((p) => Object.values(p).filter((n) => n.class_type === 'LoraLoaderModelOnly').map((n) => `${String(n.inputs.lora_name)} x ${String(n.inputs.strength_model)}`))

  /** A service as after a start of the app. */
  function restart(): GridService {
    const deps = (r.grids as unknown as { d: GridServiceDeps }).d
    r.grids = new GridService({ ...deps, ownFolders: () => ({ base: join(r.root, 'base'), comfy: join(r.root, 'comfy'), models: modelsDir, path: nativePath }) })
    r.grids.on('job', (j: GridJob) => r.jobs.push(j))
    return r.grids
  }

  beforeEach(async () => {
    r = await makeRig()
    modelsDir = join(r.root, 'models')
    sent = {}
    for (const c of [r.comfy1, r.comfy2]) {
      c.info = info()
      record(c)
    }
    for (const n of ['a', 'b']) await header(`diffusion_models/${n}.safetensors`, ['blocks.0.proj.weight', 'blocks.1.proj.weight'], n)
    for (const n of [E1, E2, E3, 'other.safetensors']) await loraFile(n)
    await loraFile('bad.safetensors', 'double_blocks.0.attn')
    restart()
    await r.startFirst()
  })
  afterEach(() => r.cleanUp())

  const sweep = (over: Partial<GridRequest> = {}): GridRequest => ({ ...extraReq(), templatePath: r.oneCard().templatePath, ...over })
  const run = async (req: GridRequest): Promise<GridJob> => r.ended((await r.grids.start(req)).id)
  const file = (id: string): string => join(r.gridsDir, id, 'grid.json')
  const read = async (id: string): Promise<GridRecord> => JSON.parse(await readFile(file(id), 'utf8')) as GridRecord
  const refused = async (req: GridRequest, text: string | RegExp): Promise<void> => {
    await expect(r.grids.start(req)).rejects.toThrow(text)
    expect(await r.grids.list()).toEqual([])
    expect(r.comfy1.seen).toEqual([])
  }

  it('renders each file in its own column, with the server\'s spelling, and keeps a record of every file', async () => {
    const job = await run(sweep({ recipe: recipeWith([lora('other.safetensors', 0.3), lora(E1, 0.8)]), axis: across({ loraIndex: 1 }), prompts: ['one'] }))
    expect(job.status).toBe('done')
    expect(lorasSent()).toEqual([E1, E2, E3].map((f) => ['other.safetensors x 0.3', `${f} x 0.8`]))
    const saved = await read(job.id)
    expect(saved.version).toBe(4)
    expect(saved.job.request.axis).toEqual(across({ loraIndex: 1 }))
    expect(saved.job.files?.filter((f) => f.kind === 'lora').map((f) => f.name).sort()).toEqual(['cat.safetensors', 'epochs/cat-000010.safetensors', 'epochs/cat-000020.safetensors', 'other.safetensors'])
    // Read back from the disk as it was, and it can be starred there.
    expect(await restart().getJob(job.id)).toEqual(saved.job)
    await r.grids.setFavourites(job.id, [{ col: 2, row: 0 }])
    expect(await read(job.id)).toMatchObject({ version: 4, job: { favourites: [{ col: 2, row: 0 }] } })
    expect(jobNoteFor({ kind: 'grid', job } as never)).toMatchObject({ title: 'Sweep a' })
  })

  it('takes the place of a LoRA of the merge, with its strength down the page', async () => {
    // The file it takes the place of does not have to be there.
    const req = sweep({ recipe: recipeWith([lora('gone.safetensors', 0.6), lora('other.safetensors')], { mode: 'bake', b: '' }), axis: across({ extraSlot: undefined, values: [0, 1], loraFiles: [E1, E2] }), axisY: strengthDown(0), prompts: ['one'] })
    const job = await run(req)
    expect(job.status).toBe('done')
    expect(new Set(lorasSent().map((l) => l.join(', ')))).toEqual(new Set([E1, E2].flatMap((f) => [0, 0.5].map((s) => `${f} x ${s}, other.safetensors x 1`))))
    expect((await read(job.id)).job.request.recipe.loras[0]).toEqual(lora('gone.safetensors', 0.6))
  })

  it('refuses a file that does not fit or is not there, and names it', async () => {
    await refused(sweep({ axis: across({ loraFiles: [E1, 'bad.safetensors', E3] }) }), 'bad.safetensors does not fit model A: none of its 1 layers are in A.')
    await refused(sweep({ axis: across({ loraFiles: [E1, 'nope.safetensors', E3] }) }), /^LoRA "nope.safetensors" is not in the server's loras list\.$/)
    // Another spelling is not the server's.
    await refused(sweep({ axis: across({ loraFiles: ['epochs/cat-000010.safetensors', E2, E3] }) }), 'LoRA "epochs/cat-000010.safetensors" is not in the server\'s loras list.')
  })

  it('finds a file that came in after the lists were read', async () => {
    r.comfy1.info = info([E1])
    await expect(r.grids.start(sweep())).rejects.toThrow('is not in the server\'s loras list')
    r.comfy1.info = info()
    expect((await run(sweep())).status).toBe('done')
  })

  it('refuses a request that is not sound', async () => {
    const nine = Array.from({ length: 9 }, (_, i) => `f${i}.safetensors`)
    const count = (n: number): Partial<GridAxis> => ({ values: Array.from({ length: n }, (_, i) => i), loraFiles: nine.slice(0, n) })
    const axis = (over: Partial<GridAxis>): GridRequest => sweep({ axis: across(over) })
    await refused(axis(count(1)), /2 to 8/)
    await refused(axis(count(9)), /2 to 8/)
    await refused(axis({ loraFiles: undefined }), 'Choose 2 to 8 LoRA files.')
    await refused(axis({ loraFiles: [E1, 'epochs/cat-000010.safetensors', E3] }), 'The LoRA files must all be different.')
    await refused(axis({ loraFiles: [E1, '..\\x.safetensors', E3] }), 'is not a file name inside the loras folder')
    await refused(axis({ loraFiles: [E1, '', E3] }), 'Every LoRA file needs a name.')
    await refused(axis({ values: [0, 2, 1] }), /column numbers/)
    for (const loraIndex of [null, 1, -1, 0.5]) await refused(axis({ loraIndex }), 'Choose which LoRA the files take the place of.')
    // An extra slot is the last one, or a LoRA of the merge would go with it.
    await refused(sweep({ recipe: recipeWith([lora(E1), lora('other.safetensors')]) }), 'The extra LoRA of this sweep is not valid.')
    await refused(axis({ extraSlot: false as unknown as true }), 'The extra LoRA of this sweep is not valid.')
    await refused(sweep({ axis: { kind: 'ratio', loraIndex: null, values: [0, 1] }, axisY: across() }), 'LoRA file can only be the first setting.')
    await refused(sweep({ axisY: { kind: 'modelFile', loraIndex: null, values: [0, 1], models: ['a.safetensors', 'b.safetensors'] } }), 'cannot vary a second setting')
  })

  it('refuses an extra slot when the merge has the most LoRAs already', async () => {
    const loras = (n: number): Lora[] => Array.from({ length: n }, () => lora('other.safetensors', 0.1))
    await refused(sweep({ ...extraReq(loras(MAX_LORAS)), templatePath: r.oneCard().templatePath }), `A merge can have at most ${MAX_LORAS} LoRAs`)
    expect((await run(sweep({ ...extraReq(loras(MAX_LORAS - 1)), templatePath: r.oneCard().templatePath }))).status).toBe('done')
  })

  describe('on two cards', () => {
    const two = (over: Partial<GridRequest> = {}, extra: Partial<NonNullable<GridRequest['twoGpus']>> = {}): GridRequest => ({ ...sweep(over), twoGpus: { ...(r.req().twoGpus as NonNullable<GridRequest['twoGpus']>), ...extra } })

    it('gives every page to one card, with every file on it, and still has version 4', async () => {
      const job = await run(two({}, { references: true }))
      expect(job.status).toBe('done')
      for (const tag of ['card1', 'card2']) expect(lorasSent(tag)).toEqual([[`${E1} x 0.8`], [`${E2} x 0.8`], [`${E3} x 0.8`], []])
      expect(job.referencesError).toBeNull()
      const saved = await read(job.id)
      expect(saved.version).toBe(4)
      expect(saved.job.lanes?.map((l) => l.pages)).toEqual([[0], [1]])
      await until(() => !r.grids.isBusy(), 'the second server to be gone')
      expect(await restart().getJob(job.id)).toEqual(saved.job)
    })

    it('counts one of the files for the memory, the largest', async () => {
      r.memory = { free: 64 * GIB, sizes: { 'a.safetensors': 12 * GIB, 'b.safetensors': 10 * GIB, 'cat-000010.safetensors': GIB, 'cat-000020.safetensors': 3 * GIB, 'cat.safetensors': 2 * GIB, 'other.safetensors': GIB } }
      const check = await r.grids.checkTwoGpus(sweep({ recipe: recipeWith([lora('other.safetensors'), lora(E1)]), axis: across({ loraIndex: 1 }) }))
      expect(check.memory.needBytes).toBe(16 * GIB)
    })

    it('refuses when the second server lacks one of the files', async () => {
      r.comfy2.info = info(LISTED.filter((n) => n !== E2))
      await refused(two(), E2)
    })

    it('hides a record whose cards or pages are damaged', async () => {
      const { id } = await run(two())
      await until(() => !r.grids.isBusy(), 'the second server to be gone')
      const good = await read(id)
      const hidden = async (fn: (rec: GridRecord) => void): Promise<void> => {
        const rec = structuredClone(good)
        fn(rec)
        await writeFile(file(id), JSON.stringify(rec))
        expect(await restart().list()).toEqual([])
      }
      await hidden((x) => delete x.job.lanes)
      await hidden((x) => delete x.job.request.twoGpus)
      await hidden((x) => (x.job.lanes![1].pages = [0]))
      await hidden((x) => (x.job.lanes![0].card = { index: 7, name: 'x' }))
      await writeFile(file(id), JSON.stringify(good))
      expect((await restart().list()).map((j) => j.id)).toEqual([id])
    })
  })

  it('hides a damaged record, and one whose version does not go with its setting', async () => {
    const { id } = await run(sweep({ recipe: recipeWith([lora('other.safetensors'), lora(E1)]), axis: across({ loraIndex: 1 }), axisY: strengthDown(1) }))
    const plain = await run(sweep({ axis: { kind: 'ratio', loraIndex: null, values: [0, 1] } }))
    const good = await read(id)
    const axis = (over: Record<string, unknown>) => (x: GridRecord): void => void Object.assign(x.job.request.axis, over)
    const damage: Record<string, (x: GridRecord) => void> = {
      // Not damaged: a copy under a name of this kind is read.
      copyOnly: () => undefined,
      noFiles: (x) => delete x.job.request.axis.loraFiles,
      textFiles: axis({ loraFiles: 'abc' }),
      oneFile: axis({ loraFiles: [E1] }),
      fewer: axis({ loraFiles: [E1, E2] }),
      number: axis({ loraFiles: [E1, 2, E3] }),
      twice: axis({ loraFiles: [E1, E1, E3] }),
      outside: axis({ loraFiles: [E1, '../x.safetensors', E3] }),
      values: axis({ values: [0, 2, 1] }),
      half: axis({ values: [0, 1.5, 2] }),
      noSlot: axis({ loraIndex: null }),
      textSlot: axis({ loraIndex: '1' }),
      farSlot: axis({ loraIndex: 2 }),
      otherSlot: axis({ loraIndex: 0 }),
      extra: axis({ extraSlot: 'yes' }),
      noLoras: (x) => (x.job.request.recipe.loras = []),
      badLoras: (x) => (x.job.request.recipe.loras = [null, lora(E1)] as never),
      badStrength: (x) => (x.job.request.recipe.loras[1].strength = null as never),
      badLorasText: (x) => (x.job.request.recipe.loras = 'xy' as never),
      down: (x) => (x.job.request.axisY = across()),
      downFar: (x) => (x.job.request.axisY = strengthDown(5)),
      downNull: (x) => (x.job.request.axisY = null as never),
      cell: (x) => x.job.cells.pop(),
      cellTwice: (x) => (x.job.cells[1] = x.job.cells[0]),
      kind: axis({ kind: 'loraStrength' }),
      version3: (x) => (x.version = 3),
      version2: (x) => (x.version = 2),
      noVersion: (x) => delete x.version,
      between: (x) => (x.version = 3.5),
      newer: (x) => (x.version = 5)
    }
    for (const [name, fn] of Object.entries(damage)) {
      const rec = structuredClone(good)
      rec.job.id = name
      fn(rec)
      await mkdir(join(r.gridsDir, name))
      await writeFile(file(name), JSON.stringify(rec))
    }
    // The same with one setting: the cells and the files are checked there too.
    await cp(join(r.gridsDir, plain.id), join(r.gridsDir, 'v4ratio'), { recursive: true })
    await writeFile(file('v4ratio'), JSON.stringify({ ...(await read(plain.id)), version: 4, job: { ...plain, id: 'v4ratio' } }))
    const one = structuredClone(good)
    one.job.id = 'one'
    delete one.job.request.axisY
    await mkdir(join(r.gridsDir, 'one'))
    await writeFile(file('one'), JSON.stringify(one)) // still the cells of two settings
    expect((await restart().list()).map((j) => j.id).sort()).toEqual([id, plain.id, 'copyOnly'].sort())
    expect((await read(plain.id)).version).toBeUndefined()
  })

  describe('Finish missing images', () => {
    /** Stopped after the first image. */
    async function stopped(over: Partial<GridRequest> = {}): Promise<string> {
      r.comfy1.holdFrom = r.comfy1.seen.length + 2
      const { id } = await r.grids.start(sweep({ prompts: ['one'], ...over }))
      await until(() => r.comfy1.holding === 1, 'the next image to render')
      await r.grids.cancel(id)
      r.comfy1.release()
      await r.ended(id)
      sent.card1.length = 0
      restart()
      return id
    }

    it('makes the missing columns with their own files', async () => {
      const id = await stopped({ axisY: strengthDown(0, [0.5, 1]) })
      const plan = await r.grids.finishPlan(id)
      expect(plan).toMatchObject({ blocks: [], confirms: [] })
      await r.grids.finishMissing(id, [])
      const job = await r.ended(id)
      expect(job.status).toBe('done')
      expect(lorasSent().map((l) => l[0]).sort()).toEqual([E1, E2, E3].flatMap((f) => [0.5, 1].map((s) => `${f} x ${s}`)).filter((l) => l !== `${E1} x 0.5`).sort())
      expect((await read(id)).version).toBe(4)
    })

    it('is refused when one of the files is another one now, or gone, and asks when one was saved again', async () => {
      const id = await stopped()
      const path = join(modelsDir, 'loras', ...E3.split('\\'))
      await loraFile(E3, 'blocks.1.proj', 'new')
      expect((await r.grids.finishPlan(id)).blocks.join(' ')).toMatch(/"cat\.safetensors" has changed since this sweep was made/)
      await rm(path)
      expect((await r.grids.finishPlan(id)).blocks.join(' ')).toMatch(/cat\.safetensors" is not there any more/)
      await loraFile(E3)
      await utimes(path, new Date(1000), new Date(1000))
      const asked = await r.grids.finishPlan(id)
      expect(asked.blocks).toEqual([])
      expect(asked.confirms.map((c) => c.code.split(':')[0])).toEqual(['file-time'])
    })
  })
})
