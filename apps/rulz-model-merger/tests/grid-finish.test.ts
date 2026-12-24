// "Finish missing images" in the main process: the real GridService over the fake servers of tests/fixtures/twoGpu.ts and real
// model, input and grid files. What it must never do is change an image, a star or grid.json of a sweep it then refuses.
import { existsSync } from 'node:fs'
import { cp, mkdir, readdir, readFile, rm, stat, utimes, writeFile } from 'node:fs/promises'
import * as nativePath from 'node:path'
import { dirname, join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { GridFileRecord, GridJob, GridRecord, GridRequest } from '@shared/grid'
import type { GridFinishPlan } from '@shared/gridFinish'
import { SCORES_VERSION, type ScoreEntry } from '@shared/scores'
import { jobNoteFor } from '../src/main/finalNote'
import { CELLS_BUILT_ALIKE_SINCE, FINISH_DAMAGED, FINISH_NOTHING, FINISH_TWO_CARDS, appDifferences, checkStagedInputs } from '../src/main/grid/finish'
import { ScoreService, type ScoreServiceDeps } from '../src/main/grid/scores'
import { GridService, type GridServiceDeps } from '../src/main/grid/service'
import { heavyBusyWhat, type HeavyServices } from '../src/main/queue/busy-what'
import { makeRig, objectInfo, until, WORKFLOW, type Rig } from './fixtures/twoGpu'

const hooks = vi.hoisted(() => ({
  write: null as ((path: string, options?: unknown) => Promise<void> | void) | null,
  rename: null as ((to: string) => Promise<void> | void) | null,
  /** Between the check of a sweep and the copy of its input files. */
  stage: null as (() => Promise<void> | void) | null
}))
type Fs = typeof import('node:fs/promises')
const hooked = vi.hoisted(() => (real: Fs): Fs => ({
  ...real,
  writeFile: (async (path: string, ...rest: unknown[]) => {
    await hooks.write?.(String(path), rest[1])
    return (real.writeFile as (...a: unknown[]) => Promise<void>)(path, ...rest)
  }) as Fs['writeFile'],
  rename: async (from, to) => {
    await hooks.rename?.(String(to))
    return real.rename(from, to)
  }
}))
vi.mock('node:fs/promises', async (original) => hooked(await original<Fs>()))
vi.mock('node:fs', async (original) => {
  const real = await original<typeof import('node:fs')>()
  return { ...real, promises: hooked(real.promises) }
})

vi.mock('../src/main/grid/inputs', async (original) => {
  const real = await original<typeof import('../src/main/grid/inputs')>()
  const stageInputs: typeof real.stageInputs = async (...args) => {
    await hooks.stage?.()
    return real.stageInputs(...args)
  }
  return { ...real, stageInputs }
})

// Waits here end on an event, so a slow PC only needs more time.
vi.setConfig({ testTimeout: 30_000, hookTimeout: 30_000 })

let r: Rig
let modelsDir: string
let templatePath: string

/** A .safetensors file: `tag` changes the header, `weights` only the bytes after it. */
async function model(rel: string, tag = 'x', weights = 'w'): Promise<string> {
  const path = join(modelsDir, ...rel.split('/'))
  await mkdir(dirname(path), { recursive: true })
  const header = Buffer.from(JSON.stringify({ __metadata__: { tag }, 'blocks.0.proj.weight': { dtype: 'U8', shape: [1], data_offsets: [0, 1] } }))
  const length = Buffer.alloc(8)
  length.writeBigUInt64LE(BigInt(header.length))
  await writeFile(path, Buffer.concat([length, header, Buffer.from(weights)]))
  return path
}

/** A LoRA for the layer `layer`; the models above have blocks.0.proj. */
async function lora(name: string, layer = 'blocks.0.proj'): Promise<void> {
  const path = join(modelsDir, 'loras', name)
  await mkdir(dirname(path), { recursive: true })
  const keys = ['lora_down', 'lora_up'].map((k) => `diffusion_model.${layer}.${k}.weight`)
  const header = Buffer.from(JSON.stringify(Object.fromEntries(keys.map((k) => [k, { dtype: 'F16', shape: [4, 4], data_offsets: [0, 0] }]))))
  const length = Buffer.alloc(8)
  length.writeBigUInt64LE(BigInt(header.length))
  await writeFile(path, Buffer.concat([length, header]))
}

/** A service as after a start of the app: it knows nothing but what is on disk. */
function restart(extra: Partial<GridServiceDeps> = {}): GridService {
  const deps = (r.grids as unknown as { d: GridServiceDeps }).d
  r.grids = new GridService({
    ...deps,
    ownFolders: () => ({ base: join(r.root, 'base'), comfy: join(r.root, 'comfy'), models: modelsDir, path: nativePath }),
    onServerLog: (l) => {
      r.first.on('log', l)
      return () => {
        r.first.off('log', l)
      }
    },
    ...extra
  })
  r.grids.on('job', (j: GridJob) => r.jobs.push(j))
  return r.grids
}

/** Holds the first write to a file whose path fits, until it is let go. */
function holdWrite(fits: (path: string) => boolean): { held: () => boolean; release: () => void } {
  let release!: () => void
  const open = new Promise<void>((ok) => (release = ok))
  let held = false
  hooks.write = async (path) => {
    if (held || !fits(path)) return
    held = true
    await open
  }
  return { held: () => held, release }
}
/** Everything that waits for nothing but promises that are settled already has run after this. */
const settled = (): Promise<void> => new Promise((ok) => setImmediate(ok))
/** The next service tells here when a finish begins its check: asking for the server is the first thing that does. */
function restartWatched(): { checks: () => number } {
  const { getConnection } = (r.grids as unknown as { d: GridServiceDeps }).d
  let n = 0
  restart({
    getConnection: () => {
      n++
      return getConnection()
    }
  })
  return { checks: () => n }
}

const inputFile = (): string => join(r.root, 'comfy', 'input', 'pose.png')

beforeEach(async () => {
  r = await makeRig()
  modelsDir = join(r.root, 'models')
  for (const n of ['a', 'b']) await model(`diffusion_models/${n}.safetensors`, n)
  await mkdir(dirname(inputFile()), { recursive: true })
  await writeFile(inputFile(), 'pose')
  templatePath = join(r.root, 'with-input.json')
  await writeFile(templatePath, JSON.stringify({ ...WORKFLOW, '10': { class_type: 'LoadImage', inputs: { image: 'pose.png' } }, '8': { ...WORKFLOW['8'], inputs: { ...WORKFLOW['8'].inputs, extra: ['10', 0] } } }))
  restart()
  await r.startFirst()
})
afterEach(async () => {
  hooks.write = hooks.rename = hooks.stage = null
  await r.cleanUp()
})

const sweep = (over: Partial<GridRequest> = {}): GridRequest => r.oneCard({ prompts: ['one', 'two'], templatePath, ...over })
const dir = (id: string): string => join(r.gridsDir, id)
const text = (id: string): Promise<string> => readFile(join(dir(id), 'grid.json'), 'utf8')
const record = async (id: string): Promise<GridRecord> => JSON.parse(await text(id)) as GridRecord
const change = async (id: string, fn: (rec: GridRecord) => void): Promise<void> => {
  const rec = await record(id)
  fn(rec)
  await writeFile(join(dir(id), 'grid.json'), `${JSON.stringify(rec, null, 2)}\n`)
}
const done = (job: GridJob): string[] => job.cells.filter((c) => c.status === 'done').map((c) => `${c.col}/${c.row}`)
const at = (job: GridJob, col: number, row: number): GridJob['cells'][number] => job.cells.find((c) => c.col === col && c.row === row) as GridJob['cells'][number]

/** Starts what `go` starts, lets `n` images be made and cancels it while the next one renders. */
async function stopAfter(n: number, go: () => Promise<GridJob>): Promise<GridJob> {
  r.comfy1.holdFrom = r.comfy1.seen.length + n + 1
  const { id } = await go()
  await until(() => r.comfy1.holding === 1, 'the next image to render')
  await r.grids.cancel(id)
  r.comfy1.release()
  return r.ended(id)
}
const stopped = (n = 1, over: Partial<GridRequest> = {}): Promise<GridJob> => stopAfter(n, () => r.grids.start(sweep(over)))
const codes = (p: GridFinishPlan): string[] => p.confirms.map((c) => c.code)
const kinds = (p: GridFinishPlan): string[] => p.confirms.map((c) => c.code.split(':')[0])
const finish = async (id: string): Promise<GridJob> => {
  await r.grids.finishMissing(id, codes(await r.grids.finishPlan(id)))
  return r.ended(id)
}
/** The bytes and times of the images that are there. */
async function images(id: string): Promise<Record<string, string>> {
  const out: Record<string, string> = {}
  for (const n of (await readdir(dir(id))).filter((f) => /^c\d/.test(f))) {
    const file = join(dir(id), n)
    out[n] = `${(await stat(file)).mtimeMs} ${await readFile(file, 'utf8')}`
  }
  return out
}

/** Refused, by the plan and by the start itself, with this text; and nothing on disk or on the server has changed. */
async function refused(id: string, why: string | RegExp): Promise<GridFinishPlan> {
  const before = [await text(id), JSON.stringify(await images(id)), r.comfy1.seen.length, JSON.stringify(await r.grids.getJob(id))]
  const plan = await r.grids.finishPlan(id)
  expect(plan.blocks.join(' ')).toMatch(why)
  await expect(r.grids.finishMissing(id, codes(plan))).rejects.toThrow(why)
  expect([await text(id), JSON.stringify(await images(id)), r.comfy1.seen.length, JSON.stringify(await r.grids.getJob(id))]).toEqual(before)
  return plan
}

describe('finishing a sweep', () => {
  for (const when of ['in the same session', 'after a restart of the app']) {
    it(`${when}: makes only the missing images; the others, the stars and the first start stay`, async () => {
      const old = await stopped(2)
      const { id } = old
      expect(done(old)).toEqual(['0/0', '0/1'])
      await r.grids.setFavourites(id, [{ col: 0, row: 1 }])
      if (when !== 'in the same session') restart()
      const [before, files, sent] = [await images(id), (await record(id)).job.files, r.comfy1.seen.length]
      expect(await r.grids.finishPlan(id)).toEqual({ missing: 2, blocks: [], confirms: [] })
      expect(r.comfy1.seen).toHaveLength(sent)

      const running = await r.grids.finishMissing(id, [])
      expect(running).toMatchObject({ id, status: 'running', createdAt: old.createdAt, finishedAt: null, favourites: [{ col: 0, row: 1 }] })
      expect(running.resumedAt).toBeGreaterThanOrEqual(old.createdAt)
      expect(running.cells.map((c) => c.status)).toEqual(['done', 'pending', 'done', 'pending'])
      const job = await r.ended(id)
      expect(job.status).toBe('done')
      expect(job.error).toBeNull()
      expect(r.comfy1.seen.slice(sent)).toEqual(['0.8|one|5', '0.8|two|5'])
      const after = await images(id)
      expect(Object.keys(after).sort()).toEqual(['c0-r0.png', 'c0-r1.png', 'c1-r0.png', 'c1-r1.png'])
      for (const n of Object.keys(before)) expect(after[n]).toBe(before[n])
      // The finished cells are the same records; the new ones say that they were made later.
      for (const c of old.cells.filter((x) => x.status === 'done')) expect(at(job, c.col, c.row)).toEqual(c)
      expect(at(job, 1, 0)).toMatchObject({ status: 'done', file: 'c1-r0.png', madeAt: expect.any(Number) })
      const saved = await record(id)
      expect(saved.job).toEqual(job)
      expect(saved.serverVersion).toBe('0.49.0')
      expect(saved.job.files).toEqual(files)
      expect(saved.job.favourites).toEqual([{ col: 0, row: 1 }])
      expect(saved.job.notes).toBeUndefined()
      expect((await r.grids.list()).map((j) => j.id)).toEqual([id])
      expect((await r.grids.finishPlan(id)).blocks).toEqual([FINISH_NOTHING])
    })
  }

  it('cancelled and finished again and again, it keeps every image made so far', async () => {
    const { id } = await stopped(1)
    let kept = await images(id)
    for (let round = 0; round < 2; round++) {
      const job = await stopAfter(1, () => r.grids.finishMissing(id, []))
      expect(job.status).toBe('cancelled')
      expect(done(job)).toHaveLength(round + 2)
      const now = await images(id)
      expect(now).toMatchObject(kept)
      expect(Object.keys(now)).toHaveLength(round + 2)
      expect((await record(id)).job).toEqual(job)
      kept = now
      if (round === 0) restart()
    }
    const job = await finish(id)
    expect(job.status).toBe('done')
    expect(done(job)).toHaveLength(4)
    expect(await images(id)).toMatchObject(kept)
  })

  it('makes the failed images of a done sweep, and takes their errors away', async () => {
    r.comfy1.failWhen = (what) => what.startsWith('0.8|two')
    const old = await r.ended((await r.grids.start(sweep())).id)
    expect([old.status, at(old, 1, 1).status]).toEqual(['done', 'error'])
    r.comfy1.failWhen = () => false
    const sent = r.comfy1.seen.length
    const job = await finish(old.id)
    expect(r.comfy1.seen.slice(sent)).toEqual(['0.8|two|5'])
    expect(at(job, 1, 1)).toMatchObject({ status: 'done', error: null })
  })

  it('a done cell whose image file is gone or empty counts as missing; one that only cannot be read does not', async () => {
    const { id } = await r.ended((await r.grids.start(sweep())).id)
    await rm(join(dir(id), 'c0-r1.png'))
    await writeFile(join(dir(id), 'c1-r0.png'), '')
    expect((await r.grids.finishPlan(id)).missing).toBe(2)
    const sent = r.comfy1.seen.length
    await finish(id)
    expect(r.comfy1.seen.slice(sent)).toEqual(['0.2|two|5', '0.8|one|5'])
    expect(await readFile(join(dir(id), 'c0-r1.png'), 'utf8')).toBe('card1:0.2|two|5')
  })

  it('finishes a sweep that a crash left as running', async () => {
    const { id } = await stopped(2)
    await change(id, (rec) => {
      rec.job.status = 'running'
      rec.job.finishedAt = null
      rec.job.cells[1].status = 'running'
    })
    // The image that was being written: grid.json does not call it done, so it is made again.
    await writeFile(join(dir(id), 'c1-r0.png'), 'half')
    restart()
    expect((await r.grids.finishPlan(id)).missing).toBe(2)
    expect((await r.grids.getJob(id))?.status).toBe('cancelled')
    const job = await finish(id)
    expect(job.status).toBe('done')
    expect(Object.keys(await images(id)).sort()).toEqual(['c0-r0.png', 'c0-r1.png', 'c1-r0.png', 'c1-r1.png'])
    expect(await readFile(join(dir(id), 'c1-r0.png'), 'utf8')).toBe('card1:0.8|one|5')
  })

  it('a crash while it runs leaves a sweep that can be finished, with the images made until then', async () => {
    const { id } = await stopped(1)
    r.comfy1.holdFrom = r.comfy1.seen.length + 2
    await r.grids.finishMissing(id, [])
    await until(() => r.comfy1.holding === 1, 'the second image')
    await until(async () => done((await record(id)).job).length === 2, 'the first image to be saved')
    // The app is gone: another one reads what it left. It gets a copy of the folder, because the old service still lives in this
    // process and would write to the same grid.json once its image is let go.
    r.grids.close()
    const left = join(r.root, 'grids-after-the-crash')
    await cp(r.gridsDir, left, { recursive: true })
    r.gridsDir = left
    restart({ gridsDir: left })
    const cut = (await r.grids.getJob(id)) as GridJob
    expect(cut.status).toBe('cancelled')
    expect(cut.finishedAt).toBe(cut.resumedAt)
    expect(done(cut)).toHaveLength(2)
    r.comfy1.release()
    const job = await finish(id)
    expect(done(job)).toHaveLength(4)
    expect((await record(id)).job).toEqual(job)
    expect(Object.keys(await images(id))).toHaveLength(4)
  })

  it('a lost server keeps the images made so far', async () => {
    const { id } = await stopped(1)
    r.comfy1.holdFrom = r.comfy1.seen.length + 2
    await r.grids.finishMissing(id, [])
    await until(() => r.comfy1.holding === 1, 'the second image')
    r.comfy1.die()
    const job = await r.ended(id)
    expect(job.status).toBe('error')
    expect(done(job)).toHaveLength(2)
    r.comfy1.dead = false
    r.comfy1.release()
    expect(done(await finish(id))).toHaveLength(4)
  })

  it('uses the workflow in its own folder, not the file as it is now', async () => {
    const { id } = await stopped(1)
    await writeFile(templatePath, '{}')
    expect(done(await finish(id))).toHaveLength(4)
  })

  it('brings the input file over again when the server no longer has the copy', async () => {
    const { id } = await stopped(1)
    const input = join(r.root, 'base', 'input')
    const [copy] = await readdir(input)
    await rm(join(input, copy))
    expect((await r.grids.finishPlan(id)).blocks).toEqual([])
    expect(await readdir(input)).toEqual([])
    await finish(id)
    expect(await readdir(input)).toEqual([copy])
  })

  it('the later images read the copy of the input file, as the first ones did', async () => {
    const sent: unknown[] = []
    const { client } = r.comfy1
    const queue = client.queuePrompt
    client.queuePrompt = (prompt, ...rest) => {
      sent.push(Object.values(prompt as Record<string, { class_type: string; inputs: Record<string, unknown> }>).find((n) => n.class_type === 'LoadImage')?.inputs.image)
      return queue(prompt, ...rest)
    }
    const { id } = await stopped(1)
    const first = sent.length
    await finish(id)
    const [copy] = await readdir(join(r.root, 'base', 'input'))
    expect(copy).toMatch(/^rulz_[0-9a-f]{16}_pose\.png$/)
    expect([first, sent]).toEqual([2, Array.from({ length: 5 }, () => copy)])
  })

  it('grid.json is on the disk before it takes the place of the old one, for the run and for stars', async () => {
    const writes: Array<[string, unknown]> = []
    hooks.write = (path, options) => {
      if (nativePath.basename(path).startsWith('grid.json')) writes.push([nativePath.basename(path), (options as { flush?: unknown } | undefined)?.flush])
    }
    const { id } = await stopped(1)
    await r.grids.setFavourites(id, [{ col: 0, row: 0 }])
    // The app closes while the new record takes its place: the old one is put back.
    hooks.rename = (to) => void (to.endsWith('grid.json') && r.grids.close())
    await expect(r.grids.finishMissing(id, [])).rejects.toThrow('The app is closing.')
    hooks.rename = null
    restart()
    await finish(id)
    restart()
    await r.grids.setFavourites(id, [])
    expect(writes.map(([name]) => name)).toEqual(expect.arrayContaining(['grid.json.tmp', expect.stringMatching(/^grid\.json\.\d+\.tmp$/)]))
    expect(writes.filter(([, flush]) => flush !== true)).toEqual([])
  })

  it('two settings, seeds and Model file sweeps', async () => {
    await lora('l.safetensors')
    const added = { name: 'l.safetensors', strength: 1, clipStrength: 1 }
    const cases: Array<Partial<GridRequest>> = [
      { recipe: { ...r.oneCard().recipe, loras: [added] }, axisY: { kind: 'loraStrength', loraIndex: 0, values: [0, 1] } },
      { rowKind: 'seeds', prompts: ['one'], seeds: [7, 8, 9] },
      { axis: { kind: 'modelFile', loraIndex: null, values: [0, 1], models: ['a.safetensors', 'b.safetensors'] } }
    ]
    for (const over of cases) {
      const req = over.recipe ? { ...over, templatePath: r.oneCard().templatePath } : over
      const sent = r.comfy1.seen.length
      const old = await stopAfter(2, () => r.grids.start(sweep(req)))
      restart()
      const total = old.cells.length
      const job = await finish(old.id)
      expect([job.status, done(job).length]).toEqual(['done', total])
      // The one that was cancelled is sent twice, every other image once.
      expect(r.comfy1.seen.length - sent).toBe(total + 1)
    }
  })

  it('on a server by URL: asks because there are no file records, then runs there', async () => {
    r.live.mode = 'url'
    r.comfy2.holdFrom = 2
    const { id } = await r.grids.start(sweep())
    await until(() => r.comfy2.holding === 1, 'the second image')
    const cancelled = r.grids.cancel(id)
    r.comfy2.release()
    await cancelled
    const plan = await r.grids.finishPlan(id)
    expect(plan.blocks).toEqual([])
    expect(kinds(plan)).toEqual(['no-records'])
    await expect(r.grids.finishMissing(id, [])).rejects.toThrow('Agree to this first: The app kept no record')
    const job = await finish(id)
    expect([job.status, job.own, job.files]).toEqual(['done', false, undefined])
    expect(job.notes?.at(-1)).toMatch(/^Some images were made later, with Finish missing images, and not under the same conditions/)
    expect(r.comfy2.interrupted).toEqual([])
    expect(r.comfy1.seen).toEqual([])
  })
})

describe('what stops it', () => {
  it('ids and codes that are not valid, and unknown sweeps', async () => {
    const { id } = await stopped()
    for (const bad of [null, 5, '../x', 'gone', undefined]) {
      await expect(r.grids.finishPlan(bad)).rejects.toThrow('That grid is not known.')
      await expect(r.grids.finishMissing(bad, [])).rejects.toThrow('That grid is not known.')
    }
    for (const bad of [null, 'x', [1], Array.from({ length: 51 }, () => 'x')]) await expect(r.grids.finishMissing(id, bad)).rejects.toThrow('not valid')
    expect(r.grids.isBusy()).toBe(false)
  })

  it('the sweep, or another one, runs', async () => {
    const old = await stopped()
    r.comfy1.holdFrom = 1
    const { id } = await r.grids.start(sweep())
    await refused(old.id, 'A grid is already running')
    await until(() => r.comfy1.holding === 1, 'the image to render')
    expect((await r.grids.finishPlan(id)).blocks).toEqual(['This sweep is running. Wait for it to finish or cancel it first.'])
    await expect(r.grids.finishMissing(id, [])).rejects.toThrow('A grid is already running')
    r.comfy1.release()
    await r.ended(id)
  })

  it('it ran on two cards', async () => {
    r.comfy1.failWhen = (what) => what.startsWith('0.2|one')
    const { id } = await r.grids.start(r.req())
    await r.ended(id)
    await until(() => !r.grids.isBusy(), 'the second server to stop')
    r.comfy1.failWhen = () => false
    expect((await refused(id, FINISH_TWO_CARDS)).missing).toBe(1)
  })

  it('nothing is missing, or the record is damaged', async () => {
    const { id } = await r.ended((await r.grids.start(sweep())).id)
    await refused(id, FINISH_NOTHING)
    const old = await stopped()
    restart()
    await change(old.id, (rec) => (rec.job.cells[3] = { ...rec.job.cells[0] }))
    await refused(old.id, FINISH_DAMAGED)
  })

  it('its workflow file is missing or bad', async () => {
    const { id } = await stopped()
    const file = join(dir(id), 'template.json')
    await writeFile(file, '{ nope')
    await refused(id, /workflow that was saved with this sweep cannot be used\. The file is not valid JSON/)
    await writeFile(file, '{}')
    await refused(id, /./)
    await rm(file)
    await refused(id, /workflow that was saved with this sweep cannot be used/)
  })

  it('it is being scored, a reference image renders, or it is being deleted', async () => {
    const { id } = await stopped()
    let scoring: string | null = 'This grid is being scored. Cancel the scoring first.'
    let rendering: string | null = null
    let binned!: () => void
    const bin = new Promise<void>((ok) => (binned = ok))
    restart({ deleteBlocked: () => scoring, externalBusy: () => rendering, trashItem: vi.fn(async () => undefined).mockReturnValueOnce(bin as Promise<undefined>) })
    await refused(id, 'This grid is being scored.')
    scoring = null
    rendering = 'Model A alone is being rendered for a grid.'
    await refused(id, 'Model A alone is being rendered')
    rendering = null
    const deleted = r.grids.delete(id)
    await refused(id, 'This sweep is being deleted.')
    // A second delete is refused, and its end does not lift the guard of the first one.
    await expect(r.grids.delete(id)).rejects.toThrow('This sweep is being deleted.')
    await refused(id, 'This sweep is being deleted.')
    binned()
    await deleted
  })

  it('the rules of a normal start: server, shared queue, nodes and files, LoRAs', async () => {
    const { id } = await stopped()
    const deps = (r.grids as unknown as { d: GridServiceDeps }).d
    const conn = await deps.getConnection()
    restart({ getConnection: async () => ({ ...conn, reachable: false }) })
    await refused(id, 'No ComfyUI server is reachable')
    restart({ getConnection: async () => ({ ...conn, own: false, sharedQueueAccepted: false }) })
    await refused(id, 'Accept its shared queue')
    r.comfy1.info = objectInfo(['a.safetensors'])
    restart({ getConnection: deps.getConnection })
    await refused(id, 'Model B "b.safetensors" is not in the server\'s')
    r.comfy1.info = objectInfo()
    restart()
    // A LoRA for another model, as a normal start refuses it.
    await change(id, (rec) => (rec.job.request.recipe.loras = [{ name: 'l.safetensors', strength: 1, clipStrength: 1 }]))
    await lora('l.safetensors', 'other.0.attn')
    await refused(id, /does not fit model A/)
  })

  it('a model is another file now or is gone', async () => {
    const { id } = await stopped()
    // The same size and time, another header.
    const file = join(modelsDir, 'diffusion_models', 'b.safetensors')
    const { mtime } = await stat(file)
    await model('diffusion_models/b.safetensors', 'c')
    await utimes(file, mtime, mtime)
    await refused(id, '"b.safetensors" has changed since this sweep was made')
    // The same header, another size.
    await model('diffusion_models/b.safetensors', 'b', 'www')
    await refused(id, '"b.safetensors" has changed since this sweep was made')
    await rm(file)
    const plan = await refused(id, /b\.safetensors" is not there any more/)
    expect(plan.blocks.join()).toContain(file)
  })

  it('an input file has other content now or is gone', async () => {
    const { id } = await stopped()
    await writeFile(inputFile(), 'POSE')
    await refused(id, '"pose.png" has changed since this sweep was made')
    await rm(inputFile())
    await refused(id, 'files that were not found: "pose.png"')
    expect(await r.grids.filesChanged(id)).toBe(true)
    // Also when the sweep kept no records to compare with; the hint of Zoom in then claims no change.
    restart()
    await change(id, (rec) => delete rec.job.files)
    await refused(id, 'files that were not found: "pose.png"')
    expect(await r.grids.filesChanged(id)).toBe(false)
  })

  it('an input file changes, scoring starts or the app closes after the check: grid.json is not even written', async () => {
    const { id } = await stopped()
    let scoring: string | null = null
    restart({ deleteBlocked: () => scoring })
    const before = [await text(id), JSON.stringify(await images(id)), r.comfy1.seen.length]
    const writes: string[] = []
    hooks.write = (path) => void (nativePath.basename(path).startsWith('grid.json') && writes.push(path))
    const cases: Array<[() => Promise<void> | void, string]> = [
      [() => writeFile(inputFile(), 'POSE'), '"pose.png" has changed since this sweep was made'],
      [() => void (scoring = 'This grid is being scored.'), 'This grid is being scored.'],
      [() => r.grids.close(), 'The app is closing.']
    ]
    for (const [late, why] of cases) {
      expect(await r.grids.finishPlan(id)).toEqual({ missing: 3, blocks: [], confirms: [] })
      hooks.stage = late
      await expect(r.grids.finishMissing(id, [])).rejects.toThrow(why)
      hooks.stage = null
      expect([await text(id), JSON.stringify(await images(id)), r.comfy1.seen.length]).toEqual(before)
      await writeFile(inputFile(), 'pose')
      scoring = null
    }
    expect(writes).toEqual([])
  })

  it('the app closes', async () => {
    const { id } = await stopped()
    const before = await text(id)
    const p = r.grids.finishMissing(id, [])
    r.grids.close()
    await expect(p).rejects.toThrow('The app is closing.')
    await expect(r.grids.finishMissing(id, [])).rejects.toThrow('The app is closing.')
    expect(await text(id)).toBe(before)
  })
})

describe('what the user has to agree to', () => {
  /** Only with its own code: refused without it, and noted on the sweep once an image was made. */
  async function asks(id: string, kind: string, says: RegExp, note: RegExp): Promise<GridJob> {
    const before = await text(id)
    const plan = await r.grids.finishPlan(id)
    expect(plan.blocks).toEqual([])
    expect(kinds(plan)).toEqual([kind])
    expect(plan.confirms[0].message).toMatch(says)
    await expect(r.grids.finishMissing(id, [])).rejects.toThrow(says)
    await expect(r.grids.finishMissing(id, [kind, `${kind}:000000000000`])).rejects.toThrow(says)
    expect(await text(id)).toBe(before)
    const job = await finish(id)
    expect(job.status).toBe('done')
    expect(job.notes?.filter((n) => note.test(n))).toHaveLength(1)
    return job
  }

  it('an app that built the images in another way made it, or it is not known which; the record keeps that, so it is asked again', async () => {
    for (const [was, says, note] of [
      ['0.30.0', /made with version 0\.30\.0 of this app, which built the images in another way/, /version 0\.30\.0 of this app before, version 9\.9\.9 later/],
      [undefined, /not known which version of this app made this sweep/, /an unknown version of this app before/]
    ] as const) {
      const { id } = await stopped()
      restart()
      await change(id, (rec) => Object.assign(rec, { appVersion: was }))
      await asks(id, 'app', says, note)
      expect((await record(id)).appVersion).toBe(was ?? '')
      // Another finish, in this session and after a restart, and after a star.
      await rm(join(dir(id), 'c0-r0.png'))
      expect(kinds(await r.grids.finishPlan(id))).toEqual(['app'])
      await r.grids.setFavourites(id, [{ col: 0, row: 1 }])
      restart()
      await r.grids.setFavourites(id, [])
      expect(kinds(await r.grids.finishPlan(id))).toEqual(['app'])
      expect((await finish(id)).notes?.filter((n) => note.test(n))).toHaveLength(1)
    }
  })

  it('asks for every version before the limit and for what is no version, not for the limit or a later one', () => {
    const asked = (was: string): boolean => appDifferences(was, '9.9.9').length === 1
    for (const v of ['0.5.0', '0.9.9', '0.30.99', '', 'x', '1', '0.31', '0.31.0-beta', '__proto__']) expect([v, asked(v)]).toEqual([v, true])
    for (const v of [CELLS_BUILT_ALIKE_SINCE, '0.31.1', '0.34.0', '0.100.0', '1.0.0', '9.9.9']) expect([v, asked(v)]).toEqual([v, false])
  })

  it('there are no file records (an older sweep)', async () => {
    const { id } = await stopped()
    restart()
    await change(id, (rec) => delete rec.job.files)
    const job = await asks(id, 'no-records', /kept no record/, /not known whether the model and input files/)
    // It does not claim to know them now.
    expect(job.files).toBeUndefined()
  })

  it('malformed saved fields count as no record and break nothing', async () => {
    const { id } = await stopped()
    restart()
    await change(id, (rec) => Object.assign(rec.job, { files: [null, 5, { kind: 'model' }], notes: 'x', loraNotLoaded: 'y', resumedAt: 'z', favourites: 7 }))
    await asks(id, 'no-records', /kept no record/, /made later/)
    await expect(r.grids.finishPlan(id)).resolves.toMatchObject({ blocks: [FINISH_NOTHING] })
  })

  it('a file has no record, or cannot be read now', async () => {
    const { id } = await stopped()
    restart()
    await change(id, (rec) => (rec.job.files = rec.job.files?.filter((f) => f.name !== 'b.safetensors')))
    await asks(id, 'files-unchecked', /cannot check whether "b\.safetensors"/, /not known whether "b\.safetensors"/)
    const other = await stopped()
    // The same size, but no header that can be read.
    const file = join(modelsDir, 'diffusion_models', 'a.safetensors')
    await writeFile(file, Buffer.alloc((await stat(file)).size, 0xff))
    await asks(other.id, 'files-unchecked', /"a\.safetensors"/, /"a\.safetensors"/)
  })

  it('a model was saved again with the same size and header; the yes counts only for what was shown', async () => {
    const { id } = await stopped()
    const old = new Date('2020-01-01T00:00:00Z')
    for (const n of ['a', 'b']) await utimes(join(modelsDir, 'diffusion_models', `${n}.safetensors`), old, n === 'a' ? old : new Date('2021-01-01T00:00:00Z'))
    const both = codes(await r.grids.finishPlan(id))
    const rec = (await record(id)).job.files?.find((f) => f.name === 'b.safetensors')
    await utimes(join(modelsDir, 'diffusion_models', 'b.safetensors'), new Date(rec?.mtimeMs ?? 0), new Date(rec?.mtimeMs ?? 0))
    // utimes keeps whole milliseconds, which is all that counts.
    expect(codes(await r.grids.finishPlan(id))).not.toEqual(both)
    await expect(r.grids.finishMissing(id, both)).rejects.toThrow('"a.safetensors" was saved again')
    const files = (await record(id)).job.files
    const job = await asks(id, 'file-time', /"a\.safetensors" was saved again/, /"a\.safetensors" saved again in between/)
    expect(job.files).toEqual(files)
  })

  it('ComfyUI has another version, or either one is not known; the saved version stays the first one', async () => {
    const { id } = await stopped()
    r.versions.one = '0.50.0'
    await asks(id, 'version', /made with ComfyUI 0\.49\.0, and the server now runs ComfyUI 0\.50\.0/, /ComfyUI 0\.49\.0 before, ComfyUI 0\.50\.0 later/)
    expect((await record(id)).serverVersion).toBe('0.49.0')
    const other = await stopped()
    restart()
    await change(other.id, (rec) => (rec.serverVersion = null))
    await asks(other.id, 'version', /an unknown ComfyUI version/, /an unknown ComfyUI version before/)
    expect((await record(other.id)).serverVersion).toBeNull()
  })

  it('it was made on another server; where it was made stays as it was', async () => {
    const { id } = await stopped()
    restart()
    await change(id, (rec) => Object.assign(rec.job, { own: false, serverUrl: 'http://10.0.0.9:8188' }))
    const job = await asks(id, 'server', /made on http:\/\/10\.0\.0\.9:8188\. The missing images would be made on the app's own server/, /another server/)
    expect([job.own, job.serverUrl]).toEqual([false, 'http://10.0.0.9:8188'])
    // From the own server to one by URL: its files cannot be read there.
    const other = await stopped()
    r.live.mode = 'url'
    expect(kinds(await r.grids.finishPlan(other.id))).toEqual(['server', 'files-unchecked'])
  })

  it('another port of the own server is not another server', async () => {
    const { id } = await stopped()
    restart()
    await change(id, (rec) => (rec.job.serverUrl = 'http://127.0.0.1:9999'))
    expect((await r.grids.finishPlan(id)).confirms).toEqual([])
  })

  it('a finish that made no image leaves no note about images made later', async () => {
    const { id } = await stopped()
    r.versions.one = '0.50.0'
    const job = await stopAfter(0, async () => r.grids.finishMissing(id, codes(await r.grids.finishPlan(id))))
    expect(job.notes).toBeUndefined()
  })
})

describe('a failure before the run leaves everything as it was', () => {
  const fault = (code: string): Error => Object.assign(new Error(`${code}: test`), { code })
  const stages: Array<[string, () => void]> = [
    ['the server does not answer', () => (r.comfy1.dead = true)],
    ['the input file cannot be copied', () => (hooks.rename = (to) => void (to.includes('rulz_') && thrown('ENOSPC')))],
    ['grid.json cannot be written', () => (hooks.write = (path) => void (path.endsWith('grid.json.tmp') && thrown('ENOSPC')))],
    ['grid.json cannot be replaced', () => (hooks.rename = (to) => void (to.endsWith('grid.json') && thrown('ENOSPC')))],
    [
      'the app closes while grid.json is written',
      () => (hooks.rename = (to) => void (to.endsWith('grid.json') && r.grids.close()))
    ]
  ]
  function thrown(code: string): never {
    throw fault(code)
  }
  for (const where of ['this session', 'an earlier session']) {
    for (const [name, set] of stages) {
      it(`${name} (${where})`, async () => {
        const { id } = await stopped(2)
        await r.grids.setFavourites(id, [{ col: 0, row: 0 }])
        await rm(join(r.root, 'base', 'input'), { recursive: true })
        restart()
        if (where === 'this session') {
          // A run of this session that stops at once, so the service knows the sweep.
          await stopAfter(0, () => r.grids.finishMissing(id, []))
          await rm(join(r.root, 'base', 'input'), { recursive: true })
          r.grids.clearObjectInfoCache()
        }
        const [before, pics, state] = [await text(id), await images(id), await r.grids.getJob(id)]
        const [sent, events] = [r.comfy1.seen.length, r.jobs.length]
        set()
        await expect(r.grids.finishMissing(id, [])).rejects.toThrow()
        hooks.write = hooks.rename = null
        expect(await text(id)).toBe(before)
        expect(await images(id)).toEqual(pics)
        expect(existsSync(join(dir(id), 'grid.json.tmp'))).toBe(false)
        expect(await r.grids.getJob(id)).toEqual(state)
        expect([r.comfy1.seen.length, r.jobs.length, r.grids.isBusy()]).toEqual([sent, events, false])
        // And it still works afterwards.
        r.comfy1.dead = false
        restart()
        expect(done(await finish(id))).toHaveLength(4)
      })
    }
  }

  it('an input that changes between the check and the copy is refused by the hash of the copy', async () => {
    const job = await stopped()
    const input = job.files?.find((f) => f.kind === 'input') as GridFileRecord
    expect(() => checkStagedInputs(job, [input])).not.toThrow()
    expect(() => checkStagedInputs(job, [{ ...input, hash: '0'.repeat(64) }])).toThrow('"pose.png" has changed since this sweep was made')
  })

  it('an image that cannot be written whole is no image, and can be made later', async () => {
    const { id } = await stopped(3)
    const { writeFile: write } = await vi.importActual<Fs>('node:fs/promises')
    hooks.write = async (path) => {
      if (!path.endsWith('c1-r1.png')) return
      await write(path, 'half')
      throw fault('ENOSPC')
    }
    const job = await finish(id)
    expect(at(job, 1, 1)).toMatchObject({ status: 'error', file: null })
    expect(Object.keys(await images(id)).sort()).toEqual(['c0-r0.png', 'c0-r1.png', 'c1-r0.png'])
    hooks.write = null
    expect(done(await finish(id))).toHaveLength(4)
  })
})

describe('the rest of the app meanwhile', () => {
  it('stars, cancel, delete, getJob and the list all reach the running one', async () => {
    const { id } = await stopped(1)
    await r.grids.setFavourites(id, [{ col: 0, row: 0 }])
    const newer = await stopped(1)
    r.comfy1.holdFrom = r.comfy1.seen.length + 2
    await r.grids.finishMissing(id, [])
    await until(() => r.comfy1.holding === 1, 'the second image')
    expect((await r.grids.getJob(id))?.status).toBe('running')
    expect((await r.grids.list()).map((j) => [j.id, j.status])).toEqual([[newer.id, 'cancelled'], [id, 'running']])
    await expect(r.grids.setFavourites(id, [])).rejects.toThrow('still running')
    await expect(r.grids.delete(id)).rejects.toThrow('still running')
    // The queue waits for it.
    const idle = { isBusy: () => false, isTableRunning: () => false }
    const services = { merge: idle, lora: idle, extract: { isBusy: false }, combine: { isBusy: false }, diff: { isBusy: false }, quant: idle, grids: r.grids, scores: idle }
    expect(heavyBusyWhat(services as unknown as HeavyServices)).toBe('a sweep')
    const job = await r.grids.cancel(id)
    r.comfy1.release()
    expect(job).toMatchObject({ status: 'cancelled', favourites: [{ col: 0, row: 0 }] })
    expect(done(job)).toHaveLength(2)
    expect((await record(id)).job).toEqual(job)
    // Stars after it are saved with every cell.
    await r.grids.setFavourites(id, [{ col: 0, row: 1 }])
    const saved = (await record(id)).job
    expect(saved.cells).toEqual(job.cells)
    expect(saved.favourites).toEqual([{ col: 0, row: 1 }])
    expect(heavyBusyWhat(services as unknown as HeavyServices)).toBeNull()
  })

  for (const where of ['this session', 'an earlier session']) {
    it(`a star that is being saved when it starts is waited for and kept; one that comes after it is refused (${where})`, async () => {
      const { id } = await stopped(1)
      const seen = restartWatched()
      // A run that stops at once, so the service knows the sweep.
      if (where === 'this session') await stopAfter(0, () => r.grids.finishMissing(id, []))
      const checks = seen.checks()
      const write = holdWrite((path) => /^grid\.json\.(\d+\.)?tmp$/.test(nativePath.basename(path)))
      const star = r.grids.setFavourites(id, [{ col: 0, row: 0 }])
      await until(write.held, 'the star to be written')
      const started = r.grids.finishMissing(id, [])
      await expect(r.grids.setFavourites(id, [])).rejects.toThrow('about to be made')
      await settled()
      expect(seen.checks()).toBe(checks)
      write.release()
      expect((await star).favourites).toEqual([{ col: 0, row: 0 }])
      expect((await started).favourites).toEqual([{ col: 0, row: 0 }])
      const job = await r.ended(id)
      expect(done(job)).toHaveLength(4)
      expect((await record(id)).job).toEqual(job)
      expect(job.favourites).toEqual([{ col: 0, row: 0 }])
    })
  }

  it('a star asked for in the same moment, before anything is saved, is refused and not lost in silence', async () => {
    const { id } = await stopped(1)
    const star = expect(r.grids.setFavourites(id, [{ col: 0, row: 0 }])).rejects.toThrow('about to be made')
    await r.grids.finishMissing(id, [])
    await star
    const job = await r.ended(id)
    expect([done(job).length, job.favourites, (await record(id)).job.favourites]).toEqual([4, undefined, undefined])
  })

  it('it is not shown as cut off, deleted or changed while its record is written', async () => {
    const { id } = await stopped(1)
    restart()
    const seen: unknown[] = []
    hooks.rename = async (to) => {
      if (!to.endsWith('grid.json')) return
      hooks.rename = null
      const { rename } = await vi.importActual<Fs>('node:fs/promises')
      await rename(`${to}.tmp`, to)
      seen.push((await r.grids.getJob(id))?.resumedAt, (await r.grids.getJob(id))?.finishedAt === null)
      await expect(r.grids.delete(id)).rejects.toThrow('about to be made')
      await writeFile(`${to}.tmp`, await readFile(to))
    }
    await r.grids.finishMissing(id, [])
    expect(seen).toEqual([undefined, false])
    expect(done(await r.ended(id))).toHaveLength(4)
  })

  it('waits for a cancelled run that is still cleaning up, so it cannot remove a new image', async () => {
    const seen = restartWatched()
    const write = holdWrite((path) => path.endsWith('c0-r1.png'))
    const { id } = await r.grids.start(sweep())
    await until(write.held, 'the second image to be written')
    expect((await r.grids.cancel(id)).status).toBe('cancelled')
    const checks = seen.checks()
    const started = r.grids.finishMissing(id, [])
    await settled()
    expect(seen.checks()).toBe(checks)
    write.release()
    await started
    const job = await r.ended(id)
    expect(done(job)).toHaveLength(4)
    expect(Object.keys(await images(id))).toHaveLength(4)
  })

  it('keeps the larger count of LoRA weights that were not loaded', async () => {
    const say = (n: number): void => {
      for (let i = 0; i < n; i++) r.first.emit('log', `lora key not loaded: diffusion_model.x.${i}.lora_up.weight\n`)
    }
    const req = { templatePath: r.oneCard().templatePath }
    r.comfy1.holdFrom = 2
    const { id } = await r.grids.start(sweep(req))
    await until(() => r.comfy1.holding === 1, 'the second image')
    say(3)
    await r.grids.cancel(id)
    r.comfy1.holdFrom = r.comfy1.seen.length + 1
    expect((await r.grids.getJob(id))?.loraNotLoaded?.count).toBe(3)
    await r.grids.finishMissing(id, [])
    await until(() => r.comfy1.holding === 1, 'the next image')
    say(1)
    r.comfy1.release()
    const job = await r.ended(id)
    expect(job.loraNotLoaded).toEqual({ count: 3, sample: expect.any(Array) })
    expect(job.loraNotLoaded?.sample).toHaveLength(3)
  })

  it('the launcher\'s note counts from the second start', async () => {
    let now = 1_000_000
    restart({ now: () => now })
    const { id } = await stopped(1)
    now += 3_600_000
    r.comfy1.holdFrom = r.comfy1.seen.length + 3
    await r.grids.finishMissing(id, [])
    await until(() => r.comfy1.holding === 1, 'the last image')
    now += 90_000
    r.comfy1.release()
    const job = await r.ended(id)
    expect(job).toMatchObject({ createdAt: 1_000_000, resumedAt: 4_600_000, finishedAt: 4_690_000 })
    expect(jobNoteFor({ kind: 'grid', job })).toMatchObject({ result: 'done', seconds: 90, done: 4, failed: 0 })
    expect(jobNoteFor({ kind: 'grid', job: { ...job, resumedAt: 'x' as unknown as number } })?.seconds).toBe(3690)
    // The time per image never holds the pause.
    expect(job.cells.every((c) => (c.seconds as number) <= 90)).toBe(true)
  })

  it('a new sweep writes what it always wrote', async () => {
    const job = await r.ended((await r.grids.start(sweep())).id)
    expect(job.resumedAt).toBeUndefined()
    expect(job.cells.every((c) => !('madeAt' in c))).toBe(true)
    expect((await readdir(dir(job.id))).sort()).toEqual(['c0-r0.png', 'c0-r1.png', 'c1-r0.png', 'c1-r1.png', 'grid.json', 'template.json'])
  })
})

describe('scores made before', () => {
  const entry = (over: Partial<ScoreEntry>): ScoreEntry => ({ reference: { kind: 'column', col: 0 }, ssim: [1, 0.5, 1, null], lpips: [0, 0.4, 0, null], lpipsAbsent: null, notes: [], createdAt: 0, ...over })

  it('have no value for an image that was made after them, stay in the file, and scoring is offered again', async () => {
    // Columns 0 and 1 by rows 0 and 1; the last image is missing, and the image at 1/0 is gone from the disk.
    const old = await stopped(3)
    const { id } = old
    const column = entry({ createdAt: Date.now() })
    const other = entry({ reference: { kind: 'column', col: 1 }, ssim: [0.5, 1, 0.6, 1], createdAt: column.createdAt })
    const file = join(dir(id), 'scores.json')
    const saved = JSON.stringify({ version: SCORES_VERSION, app: 'RulZ Model Merger', appVersion: '1', entries: { 'col:0': column, 'col:1': other } })
    await writeFile(file, saved)
    const scores = new ScoreService({
      settings: () => r.live.own,
      appVersion: '1',
      gridsDir: r.gridsDir,
      grids: r.grids,
      client: () => r.comfy1.client,
      getConnection: async () => ({ url: null, reachable: false, own: true, sharedQueueAccepted: true, version: null }),
      engineDir: () => r.root,
      helpersDir: r.root,
      lpipsDir: r.root,
      pythonExists: () => true
    } as ScoreServiceDeps)
    expect((await scores.scores(id)).entries).toEqual([column, other].map((e) => ({ ...e, ssim: e.ssim.map((v, i) => (i === 3 || (e === other && i === 2) ? null : v)), lpips: e.lpips.map((v, i) => (i === 3 || (e === other && i === 2) ? null : v)) })))
    await rm(join(dir(id), 'c1-r0.png'))
    await until(() => Date.now() > column.createdAt, 'the clock to move')
    await finish(id)
    const now = await scores.scores(id)
    const [a, b] = now.entries
    expect([a.ssim, a.lpips]).toEqual([[1, null, 1, null], [0, null, 0, null]])
    // Against column 1, whose images are all new, no old value is left.
    expect(b.ssim).toEqual([null, null, null, null])
    expect([now.blocked, now.setupProblem]).toEqual([null, null])
    expect(await readFile(file, 'utf8')).toBe(saved)
  })
})
