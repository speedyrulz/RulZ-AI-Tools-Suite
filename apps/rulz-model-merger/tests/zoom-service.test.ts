// "Zoom in" in the main process: the real GridService over the fake servers of tests/fixtures/twoGpu.ts and real grid, model
// and input files. The new sweep comes from what was saved with the source, and the source is never touched.
import { mkdir, readdir, readFile, rm, writeFile } from 'node:fs/promises'
import * as nativePath from 'node:path'
import { dirname, join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { GridJob, GridRecord, GridRequest } from '@shared/grid'
import { GridService, type GridServiceDeps } from '../src/main/grid/service'
import { makeRig, until, WORKFLOW, type Rig } from './fixtures/twoGpu'

// Waits here end on an event, so a slow PC only needs more time.
vi.setConfig({ testTimeout: 30_000, hookTimeout: 30_000 })

let r: Rig
let modelsDir: string

/** A .safetensors file: `tag` changes the header. */
async function model(rel: string, tag: string): Promise<void> {
  const path = join(modelsDir, ...rel.split('/'))
  await mkdir(dirname(path), { recursive: true })
  const header = Buffer.from(JSON.stringify({ __metadata__: { tag }, 'blocks.0.proj.weight': { dtype: 'U8', shape: [1], data_offsets: [0, 1] } }))
  const length = Buffer.alloc(8)
  length.writeBigUInt64LE(BigInt(header.length))
  await writeFile(path, Buffer.concat([length, header, Buffer.from('w')]))
}

/** A service as after a start of the app: it knows nothing but what is on disk. It reads the own server's files. */
function restart(): GridService {
  const deps = (r.grids as unknown as { d: GridServiceDeps }).d
  r.grids = new GridService({ ...deps, ownFolders: () => ({ base: join(r.root, 'base'), comfy: join(r.root, 'comfy'), models: modelsDir, path: nativePath }) })
  r.grids.on('job', (j: GridJob) => r.jobs.push(j))
  return r.grids
}

beforeEach(async () => {
  r = await makeRig()
  modelsDir = join(r.root, 'models')
  for (const n of ['a', 'b']) await model(`diffusion_models/${n}.safetensors`, n)
  restart()
  await r.startFirst()
})
afterEach(async () => {
  await r.cleanUp()
})

const dir = (id: string): string => join(r.gridsDir, id)
const read = (id: string, name: string): Promise<string> => readFile(join(dir(id), name), 'utf8')
const folders = async (): Promise<string[]> => (await readdir(r.gridsDir).catch(() => [] as string[])).sort()
const run = async (req: GridRequest): Promise<GridJob> => r.ended((await r.grids.start(req)).id)
const source = (over: Partial<GridRequest> = {}): Promise<GridJob> => run(r.oneCard({ axis: { kind: 'ratio', loraIndex: null, values: [0, 0.5, 1] }, prompts: ['one', 'two'], ...over }))
const changes = { values: [0, 0.25, 0.5, 0.75, 1], pages: [1] }

describe('zoom', () => {
  it('starts a new sweep from the saved request and workflow, and leaves the source as it is', async () => {
    const old = await source()
    const before = { record: await read(old.id, 'grid.json'), files: (await readdir(dir(old.id))).sort() }
    // The workflow file has another content now, and then none at all: neither counts.
    await writeFile(old.request.templatePath, '{ not the workflow')
    await rm(old.request.templatePath)
    restart()
    const seen = r.comfy1.seen.length
    const made = await r.grids.zoom(old.id, changes)
    expect(made.id).not.toBe(old.id)
    const job = await r.ended(made.id)
    expect(job.status).toBe('done')
    expect(job.sourceId).toBe(old.id)
    expect(job.request).toEqual({ ...old.request, axis: { ...old.request.axis, values: changes.values }, prompts: ['two'] })
    expect(job.templateName).toBe(old.templateName)
    expect(job.cells).toHaveLength(5)
    expect(r.comfy1.seen.slice(seen).sort()).toEqual(['0.25|two|5', '0.5|two|5', '0.75|two|5', '0|two|5', '1|two|5'])
    expect(await read(job.id, 'template.json')).toBe(await read(old.id, 'template.json'))
    expect(await read(old.id, 'grid.json')).toBe(before.record)
    expect((await readdir(dir(old.id))).sort()).toEqual(before.files)
    // Kept on disk.
    expect((await restart().getJob(job.id))?.sourceId).toBe(old.id)
  })

  it('runs on one card when the source used two', async () => {
    const old = await run(r.req({ prompts: ['one', 'two'] }))
    expect(old.lanes).toHaveLength(2)
    await until(() => !r.grids.isBusy(), 'the second server to stop')
    const job = await r.ended((await r.grids.zoom(old.id, { values: [0.2, 0.5, 0.8] })).id)
    expect(job.status).toBe('done')
    expect(job.request.twoGpus).toBeUndefined()
    expect(job.lanes).toBeUndefined()
    expect(job.request.prompts).toEqual(['one', 'two'])
    expect(job.cells).toHaveLength(6)
  })

  it('refuses, and makes nothing', async () => {
    const old = await source()
    const have = await folders()
    await expect(r.grids.zoom('nothing', changes)).rejects.toThrow('That grid is not known.')
    await expect(r.grids.zoom('../x', changes)).rejects.toThrow('That grid is not known.')
    await expect(r.grids.zoom(old.id, { values: [0, 2] })).rejects.toThrow(/not valid/)
    await expect(r.grids.zoom(old.id, 'x')).rejects.toThrow(/not valid/)
    // A start rule: the server has to be there.
    r.live.mode = 'url'
    r.answers.one = false
    const deps = (r.grids as unknown as { d: GridServiceDeps }).d
    const connection = deps.getConnection
    deps.getConnection = async () => ({ ...(await connection()), url: null, reachable: false })
    await expect(r.grids.zoom(old.id, changes)).rejects.toThrow('No ComfyUI server is reachable.')
    deps.getConnection = connection
    r.live.mode = 'own'
    await writeFile(join(dir(old.id), 'template.json'), 'x')
    await expect(r.grids.zoom(old.id, changes)).rejects.toThrow(/saved with this sweep cannot be used/)
    expect(await folders()).toEqual(have)
    expect(r.grids.isBusy()).toBe(false)
  })

  it('does not start beside a running sweep', async () => {
    const old = await source()
    r.comfy1.holdFrom = r.comfy1.seen.length + 1
    const running = await r.grids.start(r.oneCard({ prompts: ['one'] }))
    await until(() => r.comfy1.holding === 1, 'an image to render')
    await expect(r.grids.zoom(old.id, changes)).rejects.toThrow('A grid is already running.')
    r.comfy1.release()
    await r.ended(running.id)
  })

  it('refuses a Model file sweep', async () => {
    const old = await source()
    const rec = JSON.parse(await read(old.id, 'grid.json')) as GridRecord
    rec.job.request.axis = { kind: 'modelFile', loraIndex: null, values: [0, 1, 2], models: ['a.safetensors', 'b.safetensors', 'c.safetensors'] }
    await writeFile(join(dir(old.id), 'grid.json'), JSON.stringify(rec))
    restart()
    await expect(r.grids.zoom(old.id, { values: [0, 1] })).rejects.toThrow(/compared model files/)
  })

  it('says when a model changed since the source, and starts all the same', async () => {
    const template = join(r.root, 'with-input.json')
    await mkdir(join(r.root, 'comfy', 'input'), { recursive: true })
    await writeFile(join(r.root, 'comfy', 'input', 'pose.png'), 'pose')
    await writeFile(template, JSON.stringify({ ...WORKFLOW, '10': { class_type: 'LoadImage', inputs: { image: 'pose.png' } }, '8': { ...WORKFLOW['8'], inputs: { ...WORKFLOW['8'].inputs, extra: ['10', 0] } } }))
    const old = await source({ templatePath: template })
    expect(await r.grids.filesChanged(old.id)).toBe(false)
    await writeFile(join(r.root, 'comfy', 'input', 'pose.png'), 'another pose')
    expect(await r.grids.filesChanged(old.id)).toBe(true)
    await writeFile(join(r.root, 'comfy', 'input', 'pose.png'), 'pose')
    expect(await r.grids.filesChanged(old.id)).toBe(false)
    await model('diffusion_models/a.safetensors', 'new')
    expect(await r.grids.filesChanged(old.id)).toBe(true)
    expect((await r.ended((await r.grids.zoom(old.id, changes)).id)).status).toBe('done')
  })

  it('says nothing about files it cannot know about, and drops a damaged source id', async () => {
    const old = await source()
    const rec = JSON.parse(await read(old.id, 'grid.json')) as GridRecord
    delete rec.job.files
    rec.job.sourceId = 7 as unknown as string
    await writeFile(join(dir(old.id), 'grid.json'), JSON.stringify(rec))
    restart()
    expect(await r.grids.filesChanged(old.id)).toBe(false)
    const listed = (await r.grids.list()).find((j) => j.id === old.id)
    expect(listed).toBeDefined()
    expect(listed?.sourceId).toBeUndefined()
  })
})
