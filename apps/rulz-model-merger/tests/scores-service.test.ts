import { createHash } from 'node:crypto'
import { mkdir, mkdtemp, readFile, readdir, rm, stat, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import * as nativePath from 'node:path'
import { join, win32 } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import type { GridJob, GridTemplateInfo } from '@shared/grid'
import type { MergeRecipe } from '@shared/merge'
import { referenceTarget, type ScoreJobState } from '@shared/scores'
import { DEFAULT_SETTINGS } from '@shared/types'
import type { ComfyEventHandlers, HistoryEntry, HistoryImage } from '../src/main/comfy/client'
import type { OwnFolders } from '../src/main/grid/inputs'
import { GridService, type GridClient } from '../src/main/grid/service'
import { ScoreService, pureARecipe, type ScoreGrids, type ScoreServiceDeps } from '../src/main/grid/scores'
import type { MergeConnection } from '../src/main/merge/runner'
import { FakeHostFactory } from './fixtures/fakeHosted'
import { makeGrid, multAxis, ratioAxis } from './scores-helpers'

interface Fx {
  root: string
  gridsDir: string
  host: FakeHostFactory
  client: GridClient & { handlers: ComfyEventHandlers | null; queued: Array<{ prompt: Record<string, unknown>; id: string }>; deleted: string[][]; interrupted: Array<string | undefined>; hold: boolean; deleteDelayMs: number; deleteGate: Promise<void> | null; deleteThrows: boolean; failWith: string | null; queueState: { running: string[]; pending: string[] }; histories: Map<string, HistoryEntry> }
  conn: MergeConnection
  built: Array<{ recipe: MergeRecipe; prompt: string; seed: number }>
  busy: boolean
  states: ScoreJobState[]
  svc: ScoreService
  objectInfo: Record<string, unknown>
  settings: typeof DEFAULT_SETTINGS.ownServer
  pythonThere: boolean
  lpipsThere: boolean
  lpipsDir: string
  /** Set by the tests of the input files. */
  ownFolders: OwnFolders | null
}

const ENGINE = 'C:\\app\\resources\\engine'
const img = (id: string, file: string): string => win32.join(fx.gridsDir, id, file)

const unetInfo = (names: string[]): Record<string, unknown> => ({
  UNETLoader: { input: { required: { unet_name: [names, {}] } } },
  CheckpointLoaderSimple: { input: { required: { ckpt_name: [names, {}] } } }
})

const okEntry = (id: string): HistoryEntry => ({ promptId: id, completed: true, statusStr: 'success', images: [{ nodeId: '9', image: { filename: 'out.png', subfolder: '', type: 'temp' } }], error: null })

let fx: Fx
let seq = 0
const settle = async (n = 15): Promise<void> => {
  for (let i = 0; i < n; i++) await new Promise((r) => setTimeout(r, 0))
}
const until = async (cond: () => boolean, what = 'condition'): Promise<void> => {
  for (let i = 0; i < 400; i++) {
    if (cond()) return
    await new Promise((r) => setTimeout(r, 5))
  }
  throw new Error(`timed out waiting for ${what}`)
}

const info = (): GridTemplateInfo => ({
  path: 'p',
  name: 'tpl.json',
  error: null,
  warnings: [],
  modelLoader: { id: '1', classType: 'UNETLoader' },
  promptInput: { id: '2', input: 'text', classType: 'CLIPTextEncode' },
  seedInputs: [],
  imageOutputs: ['9'],
  defaultPrompt: null
})

function build(): Fx {
  const root = ''
  const client = {
    handlers: null as ComfyEventHandlers | null,
    queued: [] as Array<{ prompt: Record<string, unknown>; id: string }>,
    deleted: [] as string[][],
    interrupted: [] as Array<string | undefined>,
    hold: false,
    deleteDelayMs: 0,
    /** When set, deletePending answers only once this resolves. */
    deleteGate: null as Promise<void> | null,
    deleteThrows: false,
    failWith: null as string | null,
    queueState: { running: [] as string[], pending: [] as string[] },
    histories: new Map<string, HistoryEntry>(),
    async objectInfo() {
      return fx.objectInfo
    },
    async queuePrompt(prompt: Record<string, unknown>) {
      const id = `p${client.queued.length + 1}`
      client.queued.push({ prompt, id })
      if (!client.hold) {
        setTimeout(() => {
          if (client.failWith) client.handlers?.onError?.({ promptId: id, message: client.failWith, nodeId: null })
          else {
            client.histories.set(id, okEntry(id))
            client.handlers?.onSuccess?.(id)
          }
        }, 1)
      }
      return { promptId: id, number: client.queued.length }
    },
    async history(id: string) {
      return client.histories.get(id) ?? null
    },
    async queue() {
      return client.queueState
    },
    async deletePending(ids: string[]) {
      client.deleted.push(ids)
      if (client.deleteDelayMs) await new Promise((r) => setTimeout(r, client.deleteDelayMs))
      if (client.deleteGate) await client.deleteGate
      if (client.deleteThrows) throw new Error('delete refused')
    },
    async interrupt(id?: string) {
      client.interrupted.push(id)
    },
    async viewImage(img: HistoryImage) {
      return Buffer.from(`REF-${img.filename}`)
    },
    openEvents(_c: string, h: ComfyEventHandlers) {
      client.handlers = h
      return { close() {} }
    }
  } as unknown as Fx['client']
  return {
    root,
    gridsDir: '',
    host: new FakeHostFactory(),
    client,
    conn: { url: 'http://127.0.0.1:8188', reachable: true, own: true, sharedQueueAccepted: true, version: '0.46' },
    built: [],
    busy: false,
    states: [],
    svc: undefined as unknown as ScoreService,
    objectInfo: unetInfo(['a.safetensors']),
    pythonThere: true,
    lpipsThere: false,
    lpipsDir: 'D:\\data\\python-libs\\lpips',
    ownFolders: null,
    settings: { ...DEFAULT_SETTINGS.ownServer, comfyDir: 'C:\\Comfy' }
  }
}

async function setup(): Promise<void> {
  fx = build()
  fx.root = await mkdtemp(join(tmpdir(), 'scores-svc-'))
  fx.gridsDir = join(fx.root, 'grids')
  await mkdir(fx.gridsDir, { recursive: true })
  await mkdir(join(fx.root, 'stage'), { recursive: true })
  const grids: ScoreGrids = {
    getJob: async (id) => {
      try {
        return (JSON.parse(await readFile(join(fx.gridsDir, id, 'grid.json'), 'utf8')) as { job: GridJob }).job
      } catch {
        return null
      }
    },
    isBusy: () => fx.busy,
    serverObjectInfo: async () => fx.objectInfo,
    isObjectInfoCached: () => false,
    serverVersionOf: async () => '0.46'
  }
  fx.svc = new ScoreService({
    settings: () => fx.settings,
    appVersion: '9.9.9',
    gridsDir: fx.gridsDir,
    grids,
    client: () => fx.client,
    getConnection: async () => fx.conn,
    engineDir: () => ENGINE,
    helpersDir: 'C:\\app\\engine\\win',
    lpipsDir: fx.lpipsDir,
    ownFolders: () => fx.ownFolders,
    start: fx.host.start,
    pythonExists: () => fx.pythonThere,
    lpipsInstalled: () => fx.lpipsThere,
    now: () => 5_000 + ++seq,
    newId: () => `score${++seq}`,
    template: {
      inspectTemplate: () => info(),
      checkTemplateForRecipe: () => null,
      buildGridPrompt: (_t, _i, recipe, prompt, seed) => {
        fx.built.push({ recipe, prompt, seed })
        return { '1': { class_type: 'UNETLoader', inputs: {} }, '9': { class_type: 'PreviewImage', inputs: {} } }
      }
    },
    pollMs: 5,
    historyRetryMs: 1,
    killMs: 5,
    disposeWaitMs: 200,
    progressMs: 0,
    stagingDir: async () => join(fx.root, 'stage'),
    baseEnv: { PATH: 'C:\\x', PYTHONPATH: 'C:\\mine' }
  })
  fx.svc.on('state', (s: ScoreJobState) => fx.states.push(s))
}

const summary = (n: number, over: Record<string, unknown> = {}): string =>
  JSON.stringify({ ssim: Array.from({ length: n }, (_, i) => 1 - i / 100), lpips: Array.from({ length: n }, (_, i) => i / 100), lpipsAbsent: null, notes: [], ...over })

/** Plays the script: named, a progress line, the result. */
async function finishScript(n: number, over: Record<string, unknown> = {}): Promise<void> {
  fx.host.last.named()
  fx.host.last.say(`RULZ_PROGRESS=1/${n}\n`)
  fx.host.last.say(`RULZ_RESULT=${summary(n, over)}\n`)
  fx.host.last.exit(0)
  await settle()
}

/** Reads the job file the script was started with: it is deleted at the end, so a spy on writes catches it. */
async function runColumn(gridId: string, col: number): Promise<{ state: ScoreJobState; pairs: Array<{ a: string; b: string } | null> }> {
  let pairs: Array<{ a: string; b: string } | null> = []
  const before = fx.host.runs.length
  const start = await fx.svc.start(gridId, { kind: 'column', col }, false)
  await until(() => fx.host.runs.length > before, 'spawn')
  const dirs = await readdir(join(fx.root, 'stage'))
  const jobPath = join(fx.root, 'stage', dirs[0], 'job.json')
  pairs = (JSON.parse(await readFile(jobPath, 'utf8')) as { pairs: typeof pairs }).pairs
  const n = pairs.length
  await finishScript(n)
  await until(() => fx.svc.state()?.status !== 'running', 'end')
  return { state: { ...start, ...(fx.svc.state() as ScoreJobState) }, pairs }
}

beforeEach(async () => {
  seq = 0
  await setup()
})
afterEach(async () => {
  await rm(fx.root, { recursive: true, force: true })
})

describe('arguments', () => {
  it('refuses a bad id, an unknown kind and a column outside the sweep', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    await expect(fx.svc.start('../x', { kind: 'column', col: 0 }, false)).rejects.toThrow('not known')
    await expect(fx.svc.start(5, { kind: 'column', col: 0 }, false)).rejects.toThrow('not known')
    await expect(fx.svc.start('nope', { kind: 'column', col: 0 }, false)).rejects.toThrow('not known')
    await expect(fx.svc.start('g1', null, false)).rejects.toThrow('Choose what to compare with')
    await expect(fx.svc.start('g1', { kind: 'row' }, false)).rejects.toThrow('Choose what to compare with')
    await expect(fx.svc.start('g1', { kind: 'column', col: 1.5 }, false)).rejects.toThrow('Choose what to compare with')
    await expect(fx.svc.start('g1', { kind: 'column', col: -1 }, false)).rejects.toThrow('Choose what to compare with')
    await expect(fx.svc.start('g1', { kind: 'column', col: 3 }, false)).rejects.toThrow('not in this sweep')
    expect(fx.host.runs).toEqual([])
  })

  it('does not offer Model A alone for a Model file sweep, but a column is fine', async () => {
    await makeGrid(fx.gridsDir, 'g1', { axis: { kind: 'modelFile', loraIndex: null, values: [0, 1], models: ['a.safetensors', 'b.safetensors'] } })
    await expect(fx.svc.start('g1', { kind: 'pureA' }, false)).rejects.toThrow('Model file sweep')
    await expect(fx.svc.start('g1', { kind: 'column', col: 0 }, false)).resolves.toMatchObject({ status: 'running', phase: 'scoring' })
    await fx.svc.cancel('g1')
  })

  it('refuses a grid that has no image in the reference column, and a running grid', async () => {
    await makeGrid(fx.gridsDir, 'g1', { skip: [[1, 0], [1, 1]] })
    await expect(fx.svc.start('g1', { kind: 'column', col: 1 }, false)).rejects.toThrow('no images')
    const g2 = await makeGrid(fx.gridsDir, 'g2')
    const record = JSON.parse(await readFile(join(g2.dir, 'grid.json'), 'utf8')) as { job: GridJob }
    record.job.status = 'running'
    await writeFile(join(g2.dir, 'grid.json'), JSON.stringify(record))
    await expect(fx.svc.start('g2', { kind: 'column', col: 0 }, false)).rejects.toThrow('still running')
  })

  it('says plainly when ComfyUI’s Python is missing, and only that is checked', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    expect((await fx.svc.scores('g1')).setupProblem).toBeNull()
    fx.pythonThere = false
    await expect(fx.svc.start('g1', { kind: 'column', col: 0 }, false)).rejects.toThrow('which was not found at C:\\Comfy\\venv\\Scripts\\python.exe')
    const problem = (await fx.svc.scores('g1')).setupProblem as string
    expect(problem).toContain('Set the ComfyUI folder and Python on the Server page')
    expect(problem).not.toMatch(/wsl|distro/i)
    const svc2 = new ScoreService({ ...(fx.svc as unknown as { d: ConstructorParameters<typeof ScoreService>[0] }).d, settings: () => ({ ...DEFAULT_SETTINGS.ownServer, comfyDir: '' }) })
    await expect(svc2.start('g1', { kind: 'column', col: 0 }, false)).rejects.toThrow('was not found')
    expect(fx.host.runs).toEqual([])
  })
})

describe('what a cell is compared with', () => {
  it('a column reference compares every row with its own cell in that column', async () => {
    const g = await makeGrid(fx.gridsDir, 'g1')
    const { state, pairs } = await runColumn('g1', 0)
    expect(state.status).toBe('done')
    // cells are row-major: row 0 holds columns 0..2, then row 1
    expect(pairs).toHaveLength(6)
    expect(pairs[0]).toEqual({ a: img('g1', 'c0-r0.png'), b: img('g1', 'c0-r0.png') })
    expect(pairs[2]).toEqual({ a: img('g1', 'c0-r0.png'), b: img('g1', 'c2-r0.png') })
    expect(pairs[4]).toEqual({ a: img('g1', 'c0-r1.png'), b: img('g1', 'c1-r1.png') })
    const saved = (await fx.svc.scores('g1')).entries
    expect(saved).toHaveLength(1)
    expect(saved[0].ssim).toHaveLength(g.job.cells.length)
    expect(saved[0].lpips[3]).toBeCloseTo(0.03)
    const spec = fx.host.runs[0].spec
    expect(spec.target[0]).toBe('C:\\Comfy\\venv\\Scripts\\python.exe')
    expect(spec.target.slice(2)).toEqual([expect.stringMatching(/job\.json$/), 'C:\\Comfy'])
    expect(spec.helpersDir).toBe('C:\\app\\engine\\win')
    expect(spec.env?.CUDA_VISIBLE_DEVICES).toBe('-1')
    expect(spec.env?.PYTHONDONTWRITEBYTECODE).toBe('1')
  })

  it('with a second setting: the same Y row of the same page', async () => {
    const g = await makeGrid(fx.gridsDir, 'g2', { axisY: multAxis(), mode: 'addDifference' })
    // 2 prompts x 2 Y values = 4 rows, 3 columns
    expect(g.job.cells).toHaveLength(12)
    const { pairs } = await runColumn('g2', 2)
    const idx = (col: number, row: number): number => row * 3 + col
    for (let row = 0; row < 4; row++) {
      for (let col = 0; col < 3; col++) expect(pairs[idx(col, row)]).toEqual({ a: img('g2', `c2-r${row}.png`), b: img('g2', `c${col}-r${row}.png`) })
    }
    expect(referenceTarget(g.job.request, { kind: 'column', col: 2 }, { col: 0, row: 3 })).toEqual({ kind: 'cell', col: 2, row: 3 })
    expect(referenceTarget(g.job.request, { kind: 'pureA' }, { col: 0, row: 3 })).toEqual({ kind: 'pureA', page: 1 })
    expect(referenceTarget(g.job.request, { kind: 'pureA' }, { col: 0, row: 1 })).toEqual({ kind: 'pureA', page: 0 })
  })

  it('a cell or reference without an image gives null, not a failed run', async () => {
    await makeGrid(fx.gridsDir, 'g1', { skip: [[2, 0], [0, 1]] })
    const { pairs, state } = await runColumn('g1', 0)
    expect(state.status).toBe('done')
    expect(pairs[2]).toBeNull()
    // row 1 has no reference cell: every cell of that row has no pair
    expect(pairs.slice(3)).toEqual([null, null, null])
  })

  it('the pure A recipe is A alone, no LoRAs, with the recipe’s weight type', () => {
    const r = pureARecipe({ kind: 'checkpoint', mode: 'weighted', a: 'a.safetensors', b: 'b', c: null, ratio: 0.3, multiplier: 1, blockNode: null, blocks: {}, clip: 'merge', vae: 'b', weightDtype: 'fp8_e4m3fn', outputName: 'x', loras: [{ name: 'l', strength: 1, clipStrength: 1 }] } as MergeRecipe)
    expect(r).toMatchObject({ kind: 'checkpoint', mode: 'bake', a: 'a.safetensors', loras: [], clip: 'a', vae: 'a', weightDtype: 'fp8_e4m3fn' })
  })
})

describe('Model A alone', () => {
  it('renders one image per page after one click, scores them and leaves grid.json alone', async () => {
    const g = await makeGrid(fx.gridsDir, 'g1', { axisY: multAxis(), mode: 'addDifference', prompts: ['one', 'two'] })
    const before = await readFile(join(g.dir, 'grid.json'))
    const start = await fx.svc.start('g1', { kind: 'pureA' }, false)
    expect(start).toMatchObject({ phase: 'rendering', total: 2 })
    expect(fx.svc.renderingMessage()).toContain('Model A alone')
    await until(() => fx.host.runs.length > 0, 'scoring to start')
    expect(fx.svc.renderingMessage()).toBeNull()
    // the prompts of the two pages, A alone each time
    expect(fx.built.map((b) => [b.prompt, b.seed])).toEqual([['one', 5], ['two', 5]])
    for (const b of fx.built) expect(b.recipe).toMatchObject({ mode: 'bake', loras: [], clip: 'a', vae: 'a', a: 'a.safetensors', weightDtype: 'fp8_e4m3fn' })
    const dirs = await readdir(join(fx.root, 'stage'))
    const pairs = (JSON.parse(await readFile(join(fx.root, 'stage', dirs[0], 'job.json'), 'utf8')) as { pairs: Array<{ a: string; b: string }> }).pairs
    // rows 0-1 are page 0, rows 2-3 page 1
    expect(pairs[0].a).toBe(img('g1', 'ref-a-p0.png'))
    expect(pairs[3 * 2].a).toBe(img('g1', 'ref-a-p1.png'))
    await finishScript(12)
    await until(() => fx.svc.state()?.status === 'done', 'done')
    const saved = await fx.svc.scores('g1')
    expect(saved.pureA?.files).toEqual(['ref-a-p0.png', 'ref-a-p1.png'])
    expect(saved.entries[0]).toMatchObject({ reference: { kind: 'pureA' }, pureA: { serverUrl: 'http://127.0.0.1:8188', serverVersion: '0.46' } })
    expect(await readFile(join(g.dir, 'ref-a-p0.png'), 'utf8')).toBe('REF-out.png')
    expect((await readdir(g.dir)).filter((f) => f.includes('-new-'))).toEqual([])
    expect(await readFile(join(g.dir, 'grid.json'))).toEqual(before)
    // the job's own scratch files are gone
    expect(await readdir(join(fx.root, 'stage'))).toEqual([])
  })

  it('a checkpoint recipe is loaded as a checkpoint', async () => {
    await makeGrid(fx.gridsDir, 'g1', { kind: 'checkpoint' })
    await fx.svc.start('g1', { kind: 'pureA' }, false)
    await until(() => fx.built.length === 2, 'prompts')
    expect(fx.built[0].recipe.kind).toBe('checkpoint')
    await fx.svc.cancel('g1')
  })

  it('score again does not render again; Render again does, and drops the old pure A scores', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    await fx.svc.start('g1', { kind: 'pureA' }, false)
    await until(() => fx.host.runs.length === 1, 'first scoring')
    await finishScript(6)
    await until(() => fx.svc.state()?.status === 'done', 'done')
    expect(fx.client.queued).toHaveLength(2)

    await fx.svc.start('g1', { kind: 'pureA' }, false)
    expect(fx.svc.state()?.phase).toBe('scoring')
    await until(() => fx.host.runs.length === 2, 'second scoring')
    await finishScript(6)
    await until(() => fx.svc.state()?.status === 'done', 'done again')
    expect(fx.client.queued).toHaveLength(2)

    // an explicit re-render: while it renders the old entry is still there, once it is done it is replaced
    await fx.svc.start('g1', { kind: 'pureA' }, true)
    await until(() => fx.client.queued.length === 4 && fx.host.runs.length === 3, 'render again')
    expect((await fx.svc.scores('g1')).entries.some((e) => e.reference.kind === 'pureA')).toBe(false)
    await finishScript(6)
    await until(() => fx.svc.state()?.status === 'done', 'done third')
    expect((await fx.svc.scores('g1')).entries).toHaveLength(1)
  })

  it('keeps the rendered images when scoring fails, and does not render them again', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    await fx.svc.start('g1', { kind: 'pureA' }, false)
    await until(() => fx.host.runs.length === 1, 'scoring')
    fx.host.last.say('RULZ_ERR=Something broke\n')
    fx.host.last.exit(2)
    await until(() => fx.svc.state()?.status === 'error', 'error')
    expect(fx.svc.state()?.error).toBe('Something broke')
    const saved = await fx.svc.scores('g1')
    expect(saved.pureA?.files).toHaveLength(2)
    expect(saved.entries).toEqual([])
    await fx.svc.start('g1', { kind: 'pureA' }, false)
    expect(fx.svc.state()?.phase).toBe('scoring')
    expect(fx.client.queued).toHaveLength(2)
    await fx.svc.cancel('g1')
  })

  it('a failed render keeps the old reference and leaves no temporary file', async () => {
    const g = await makeGrid(fx.gridsDir, 'g1')
    await writeFile(join(g.dir, 'ref-a-p0.png'), 'OLD')
    await writeFile(join(g.dir, 'ref-a-p1.png'), 'OLD')
    await writeFile(
      join(g.dir, 'scores.json'),
      JSON.stringify({ version: 1, app: 'RulZ Model Merger', appVersion: '1', entries: {}, pureARender: { files: ['ref-a-p0.png', 'ref-a-p1.png'], serverUrl: 'u', serverVersion: null, renderedAt: 1 } })
    )
    fx.client.failWith = 'out of memory'
    await fx.svc.start('g1', { kind: 'pureA' }, true)
    await until(() => fx.svc.state()?.status === 'error', 'error')
    expect(fx.svc.state()?.error).toContain('out of memory')
    expect(await readFile(join(g.dir, 'ref-a-p0.png'), 'utf8')).toBe('OLD')
    expect((await readdir(g.dir)).filter((f) => f.includes('-new-'))).toEqual([])
    expect(fx.host.runs).toEqual([])
  })

  it('says why Model A cannot be rendered: missing file, missing node, no server, shared queue not accepted', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    fx.objectInfo = unetInfo(['other.safetensors'])
    await fx.svc.start('g1', { kind: 'pureA' }, false)
    await until(() => fx.svc.state()?.status === 'error', 'error 1')
    expect(fx.svc.state()?.error).toContain('Model A "a.safetensors" is not in the server')
    fx.objectInfo = {}
    await fx.svc.start('g1', { kind: 'pureA' }, false)
    await until(() => fx.svc.state()?.status === 'error' && /UNETLoader/.test(fx.svc.state()?.error ?? ''), 'error 2')
    fx.conn = { ...fx.conn, own: false, sharedQueueAccepted: false }
    await fx.svc.start('g1', { kind: 'pureA' }, false)
    await until(() => /shared queue/.test(fx.svc.state()?.error ?? ''), 'error 3')
    fx.conn = { ...fx.conn, url: null, reachable: false }
    await fx.svc.start('g1', { kind: 'pureA' }, false)
    await until(() => /No ComfyUI server/.test(fx.svc.state()?.error ?? ''), 'error 4')
    expect(fx.client.queued).toEqual([])
  })
})

describe('busy rules', () => {
  it('no Model A alone render while a sweep runs', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    fx.busy = true
    await expect(fx.svc.start('g1', { kind: 'pureA' }, false)).rejects.toThrow('A sweep is running')
    expect(fx.client.queued).toEqual([])
    expect(fx.svc.state()).toBeNull()
  })

  it('a column reference only uses the CPU, so it may run while a sweep runs', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    fx.busy = true
    const r = await runColumn('g1', 0)
    expect(r.state.status).toBe('done')
  })

  it('no sweep and no delete while a reference renders, and one job at a time', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    await makeGrid(fx.gridsDir, 'g2')
    fx.client.hold = true
    const grids = new GridService({
      client: () => fx.client,
      getConnection: async () => fx.conn,
      appVersion: '1',
      gridsDir: fx.gridsDir,
      pickFile: async () => null,
      pickSavePath: async () => null,
      trashItem: async () => undefined,
      openPath: async () => undefined,
      externalBusy: () => fx.svc.renderingMessage(),
      deleteBlocked: (id) => fx.svc.deleteMessage(id)
    })
    await fx.svc.start('g1', { kind: 'pureA' }, false)
    await until(() => fx.client.queued.length === 1, 'queued')
    await expect(grids.start({} as never)).rejects.toThrow('Model A alone is being rendered')
    await expect(grids.delete('g1')).rejects.toThrow('being rendered')
    await expect(fx.svc.start('g2', { kind: 'column', col: 0 }, false)).rejects.toThrow('already being made')
    // another grid may be deleted
    await expect(grids.delete('g2')).resolves.toBeUndefined()
    await fx.svc.cancel('g1')
    expect(fx.svc.renderingMessage()).toBeNull()
  })

  it('no delete while a grid is being scored; a sweep may start meanwhile', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    await fx.svc.start('g1', { kind: 'column', col: 0 }, false)
    expect(fx.svc.deleteMessage('g1')).toContain('being scored')
    expect(fx.svc.deleteMessage('other')).toBeNull()
    expect(fx.svc.renderingMessage()).toBeNull()
    await fx.svc.cancel('g1')
    expect(fx.svc.deleteMessage('g1')).toBeNull()
  })
})

describe('cancel', () => {
  it('while rendering: deletes and interrupts only its own prompt on the own server', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    fx.client.hold = true
    await fx.svc.start('g1', { kind: 'pureA' }, false)
    await until(() => fx.client.queued.length === 1, 'queued')
    const done = await fx.svc.cancel('g1')
    expect(done?.status).toBe('cancelled')
    expect(fx.client.deleted).toEqual([['p1']])
    expect(fx.client.interrupted).toEqual(['p1'])
    expect(fx.host.runs).toEqual([])
    expect((await readdir(join(fx.gridsDir, 'g1'))).filter((f) => f.startsWith('ref-a'))).toEqual([])
    expect((await fx.svc.scores('g1')).pureA).toBeNull()
  })

  it('on a server the app did not start, never calls interrupt', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    fx.conn = { ...fx.conn, own: false }
    fx.client.hold = true
    await fx.svc.start('g1', { kind: 'pureA' }, false)
    await until(() => fx.client.queued.length === 1, 'queued')
    await fx.svc.cancel('g1')
    expect(fx.client.interrupted).toEqual([])
    expect(fx.client.deleted).toEqual([['p1']])
  })

  it('a cancel that did not reach the server is reported and the render goes on', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    fx.client.hold = true
    fx.client.deleteThrows = true
    fx.client.queueState = { running: [], pending: ['p1'] }
    await fx.svc.start('g1', { kind: 'pureA' }, false)
    await until(() => fx.client.queued.length === 1, 'queued')
    await expect(fx.svc.cancel('g1')).rejects.toThrow('the render goes on')
    expect(fx.svc.state()?.status).toBe('running')
    // the render finishes normally afterwards
    fx.client.histories.set('p1', okEntry('p1'))
    fx.client.handlers?.onSuccess?.('p1')
    await until(() => fx.client.queued.length === 2, 'second page')
    fx.client.hold = false
    fx.client.histories.set('p2', okEntry('p2'))
    fx.client.handlers?.onSuccess?.('p2')
    await until(() => fx.host.runs.length === 1, 'scoring')
    await finishScript(6)
    await until(() => fx.svc.state()?.status === 'done', 'done')
  })

  it('while scoring: asks the host to stop the process (Ctrl+C first), removes its files, keeps earlier scores', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    await runColumn('g1', 0)
    await fx.svc.start('g1', { kind: 'column', col: 1 }, false)
    await until(() => fx.host.runs.length === 2, 'second scoring')
    fx.host.last.named()
    await settle()
    const ended = await fx.svc.cancel('g1')
    expect(ended?.status).toBe('cancelled')
    expect(fx.host.last.stops).toEqual([{ ctrlCTimeoutMs: 5, closeTimeoutMs: 5, killTimeoutMs: 5 }])
    expect(await readdir(join(fx.root, 'stage'))).toEqual([])
    const saved = await fx.svc.scores('g1')
    expect(saved.entries.map((e) => e.reference)).toEqual([{ kind: 'column', col: 0 }])
  })

  it('cancelling before the host named the process closes the job at once', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    fx.host.holdName = true
    fx.host.onStop = (h) => {
      h.closeStdin()
      h.failStart('The program ended before it started (exit code 5).', 5)
      return { exited: true, step: 'stdin-closed' }
    }
    await fx.svc.start('g1', { kind: 'column', col: 0 }, false)
    await until(() => fx.host.runs.length === 1, 'scoring')
    expect((await fx.svc.cancel('g1'))?.status).toBe('cancelled')
    expect(fx.host.last.stdinClosed).toBe(1)
    expect(await readdir(join(fx.root, 'stage'))).toEqual([])
  })

  it('a process that cannot be ended is reported as not confirmed, and the next scoring can start', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    fx.host.onStop = () => ({ exited: false, step: 'taskkill' })
    await fx.svc.start('g1', { kind: 'column', col: 0 }, false)
    await until(() => fx.host.runs.length === 1, 'scoring')
    const ended = await fx.svc.cancel('g1')
    expect(ended?.status).toBe('error')
    expect(ended?.error).toMatch(/Windows did not confirm/)
    expect(ended?.error).not.toMatch(/wsl/i)
    fx.host.onStop = null
    await fx.svc.start('g1', { kind: 'column', col: 1 }, false)
    await fx.svc.cancel('g1')
  })

  it('a cancel for another grid or with nothing running changes nothing', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    expect(await fx.svc.cancel('g1')).toBeNull()
    await fx.svc.start('g1', { kind: 'column', col: 0 }, false)
    expect((await fx.svc.cancel('other'))?.status).toBe('running')
    await fx.svc.cancel('g1')
  })
})

describe('results of the script', () => {
  it('keeps a reason when LPIPS is absent, and SSIM is still given', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    await fx.svc.start('g1', { kind: 'column', col: 0 }, false)
    await until(() => fx.host.runs.length === 1, 'scoring')
    await finishScript(6, { lpips: null, lpipsAbsent: { code: 'noWeights', message: 'weights missing' } })
    await until(() => fx.svc.state()?.status === 'done', 'done')
    const e = (await fx.svc.scores('g1')).entries[0]
    expect(e.lpipsAbsent).toEqual({ code: 'noWeights', message: 'weights missing' })
    expect(e.lpips.every((v) => v === null)).toBe(true)
    expect(e.ssim[0]).toBe(1)
  })

  it('a result with the wrong length is an error and saves nothing', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    await fx.svc.start('g1', { kind: 'column', col: 0 }, false)
    await until(() => fx.host.runs.length === 1, 'scoring')
    await finishScript(2)
    await until(() => fx.svc.state()?.status === 'error', 'error')
    expect(fx.svc.state()?.error).toContain('without a usable result')
    expect((await fx.svc.scores('g1')).entries).toEqual([])
  })

  it('refuses to score when scores.json is from a newer version, and leaves it alone', async () => {
    const g = await makeGrid(fx.gridsDir, 'g1')
    const text = JSON.stringify({ version: 9, entries: {} })
    await writeFile(join(g.dir, 'scores.json'), text)
    await expect(fx.svc.start('g1', { kind: 'column', col: 0 }, false)).rejects.toThrow('newer version')
    expect(await readFile(join(g.dir, 'scores.json'), 'utf8')).toBe(text)
    expect((await fx.svc.scores('g1')).blocked).toContain('newer version')
  })

  it('reports the recovered state after a reload, and emits the events', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    await fx.svc.start('g1', { kind: 'column', col: 0 }, false)
    await until(() => fx.host.runs.length === 1, 'scoring')
    expect(fx.svc.state()).toMatchObject({ gridId: 'g1', status: 'running', phase: 'scoring', total: 6 })
    fx.host.last.named()
    fx.host.last.say('RULZ_PROGRESS=3/6\n')
    await settle()
    expect(fx.svc.state()?.done).toBe(3)
    await fx.svc.cancel('g1')
    expect(fx.svc.state()?.status).toBe('cancelled')
    expect(fx.states.at(-1)?.status).toBe('cancelled')
    expect((await stat(join(fx.gridsDir, 'g1'))).isDirectory()).toBe(true)
  })
})

void ratioAxis

describe('review fixes', () => {
  const readScores = async (id: string): Promise<{ entries: Record<string, unknown>; pureARender?: unknown }> =>
    JSON.parse(await readFile(join(fx.gridsDir, id, 'scores.json'), 'utf8'))

  async function withPureAScores(id: string): Promise<void> {
    await makeGrid(fx.gridsDir, id)
    await fx.svc.start(id, { kind: 'pureA' }, false)
    await until(() => fx.host.runs.length === 1, 'first scoring')
    await finishScript(6)
    await until(() => fx.svc.state()?.status === 'done', 'done')
    expect(Object.keys((await readScores(id)).entries)).toContain('pureA')
  }

  it('1: the old Model A alone scores go before the images are swapped, so a failure never leaves old scores with new images', async () => {
    await withPureAScores('g1')
    // Every write after the new images are in place fails (as a crash there would).
    const real = fx.svc.store.update.bind(fx.svc.store)
    let sawTempsAtFirst: boolean | null = null
    fx.svc.store.update = (async (job: never, fn: never) => {
      const names = await readdir(join(fx.gridsDir, 'g1'))
      const swapped = !names.some((n) => n.startsWith('ref-a-new-'))
      if (sawTempsAtFirst === null) sawTempsAtFirst = !swapped
      if (swapped) throw new Error('disk full')
      return real(job, fn)
    }) as typeof fx.svc.store.update
    await fx.svc.start('g1', { kind: 'pureA' }, true)
    await until(() => fx.svc.state()?.status === 'error', 'error')
    expect(sawTempsAtFirst).toBe(true)
    const saved = await readScores('g1')
    expect(Object.keys(saved.entries)).not.toContain('pureA')
    expect(saved.pureARender).toBeUndefined()
    expect((await fx.svc.scores('g1')).pureA).toBeNull()
  })

  it('1: files of an earlier crashed render are removed when a render starts; a failed swap cleans up and says so', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    await writeFile(join(fx.gridsDir, 'g1', 'ref-a-new-p7.png'), 'old crash')
    // A folder named like an old reference image cannot be removed: the swap fails.
    await mkdir(join(fx.gridsDir, 'g1', 'ref-a-p9.png'))
    await fx.svc.start('g1', { kind: 'pureA' }, false)
    await until(() => fx.svc.state()?.status === 'error', 'error')
    expect(fx.svc.state()?.error).toContain('could not be put in place')
    const names = await readdir(join(fx.gridsDir, 'g1'))
    expect(names.filter((n) => n.startsWith('ref-a-new-'))).toEqual([])
    expect((await fx.svc.scores('g1')).pureA).toBeNull()
  })

  it('3: the run keeps the settings it started with: the clean-up still finds its folder after the settings changed', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    await fx.svc.start('g1', { kind: 'column', col: 0 }, false)
    await until(() => fx.host.runs.length === 1, 'scoring')
    const python = fx.host.last.spec.python
    fx.settings = { ...fx.settings, comfyDir: 'C:\\Other' }
    expect((await fx.svc.cancel('g1'))?.status).toBe('cancelled')
    expect(fx.host.last.stops).toHaveLength(1)
    expect(await readdir(join(fx.root, 'stage'))).toEqual([])
    expect(python).toBe('C:\\Comfy\\venv\\Scripts\\python.exe')
  })

  it('5: a scores file that cannot be read is not "no scores": nothing is written over it, the page shows why', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    await mkdir(join(fx.gridsDir, 'g1', 'scores.json'))
    const s = await fx.svc.scores('g1')
    expect(s.blocked).toContain('could not be read')
    expect(s.entries).toEqual([])
    await expect(fx.svc.start('g1', { kind: 'column', col: 0 }, false)).rejects.toThrow('could not be read')
    expect(fx.host.runs).toEqual([])
  })

  it('7: an interrupted event that arrives before the cancel call returns ends as cancelled, not as an error', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    fx.client.hold = true
    fx.client.deleteDelayMs = 60
    await fx.svc.start('g1', { kind: 'pureA' }, false)
    await until(() => fx.client.queued.length === 1, 'queued')
    const p = fx.svc.cancel('g1')
    await settle(3)
    fx.client.handlers?.onError?.({ promptId: 'p1', message: 'Interrupted', nodeId: null })
    const done = await p
    expect(done?.status).toBe('cancelled')
    expect(done?.error).toBeNull()
  })

  it('7: repeated cancels share one stop', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    fx.client.hold = true
    fx.client.deleteDelayMs = 40
    await fx.svc.start('g1', { kind: 'pureA' }, false)
    await until(() => fx.client.queued.length === 1, 'queued')
    const [a, b] = await Promise.all([fx.svc.cancel('g1'), fx.svc.cancel('g1')])
    expect(a?.status).toBe('cancelled')
    expect(b?.status).toBe('cancelled')
    expect(fx.client.deleted).toEqual([['p1']])
  })

  it('7: a cancel that resolves after the render moved on to scoring stops the Python process too', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    fx.client.hold = true
    await fx.svc.start('g1', { kind: 'pureA' }, false)
    await until(() => fx.client.queued.length === 1, 'queued 1')
    fx.client.histories.set('p1', okEntry('p1'))
    fx.client.handlers?.onSuccess?.('p1')
    await until(() => fx.client.queued.length === 2, 'queued 2')
    fx.client.queueState = { running: ['p2'], pending: [] }
    let release: () => void = () => undefined
    fx.client.deleteGate = new Promise<void>((r) => {
      release = r
    })
    const p = fx.svc.cancel('g1')
    await settle(3)
    // the last image finishes while the cancel is on its way
    fx.client.histories.set('p2', okEntry('p2'))
    fx.client.handlers?.onSuccess?.('p2')
    await until(() => fx.host.runs.length === 1, 'scoring started')
    fx.host.last.named()
    release()
    const done = await p
    expect(done?.status).toBe('cancelled')
    expect(fx.host.last.stops).toHaveLength(1)
  })

  it('11: a Model A alone start that is still reading its files already blocks a sweep; a column start does not', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    const p = fx.svc.start('g1', { kind: 'pureA' }, false)
    expect(fx.svc.renderingMessage()).toContain('Model A alone')
    fx.client.hold = true
    await p
    await fx.svc.cancel('g1')
    expect(fx.svc.renderingMessage()).toBeNull()
    const q = fx.svc.start('g1', { kind: 'column', col: 0 }, false)
    expect(fx.svc.renderingMessage()).toBeNull()
    await q
    await fx.svc.cancel('g1')
  })
})

describe('on Windows', () => {
  const jobFile = async (): Promise<{ engine: string; allowDownload: boolean; pairs: unknown[] }> => {
    const dirs = await readdir(join(fx.root, 'stage'))
    return JSON.parse(await readFile(join(fx.root, 'stage', dirs[0], 'job.json'), 'utf8'))
  }

  it('puts the bundled engine folder in the job as it is, and the lpips folder at the end of PYTHONPATH only when it is installed', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    await fx.svc.start('g1', { kind: 'column', col: 0 }, false)
    await until(() => fx.host.runs.length === 1, 'scoring')
    expect(await jobFile()).toMatchObject({ engine: ENGINE, allowDownload: false })
    expect(fx.host.last.spec.env?.PYTHONPATH).toBe('C:\\mine')
    await finishScript(6)
    await until(() => fx.svc.state()?.status === 'done', 'done')

    fx.lpipsThere = true
    await fx.svc.start('g1', { kind: 'column', col: 1 }, false)
    await until(() => fx.host.runs.length === 2, 'second scoring')
    expect(await jobFile()).toMatchObject({ engine: ENGINE, allowDownload: true })
    expect(fx.host.last.spec.env?.PYTHONPATH).toBe(`C:\\mine;${fx.lpipsDir}`)
    await fx.svc.cancel('g1')
  })

  it.each([
    [3221225495, '', 'ran out of memory'], // 0xC0000017: no memory
    [3221225773, '', 'ran out of memory'], // 0xC000012D: the job's commit limit
    [1, 'Traceback\nMemoryError\n', 'ran out of memory'],
    [1, 'ImportError: no torch\n', 'ImportError: no torch']
  ])('explains exit code %s', async (code, err, text) => {
    await makeGrid(fx.gridsDir, 'g1')
    await fx.svc.start('g1', { kind: 'column', col: 0 }, false)
    await until(() => fx.host.runs.length === 1, 'scoring')
    fx.host.last.err(err)
    fx.host.last.exit(code)
    await until(() => fx.svc.state()?.status === 'error', 'error')
    expect(fx.svc.state()?.error).toContain(text)
    expect(await readdir(join(fx.root, 'stage'))).toEqual([])
  })

  it('a program the host could not start is an error and the files are removed', async () => {
    await makeGrid(fx.gridsDir, 'g1')
    fx.host.throwOnStart = new Error('spawn EACCES')
    await fx.svc.start('g1', { kind: 'column', col: 0 }, false)
    await until(() => fx.svc.state()?.status === 'error', 'error')
    expect(fx.svc.state()?.error).toContain('spawn EACCES')
    expect(await readdir(join(fx.root, 'stage'))).toEqual([])
  })
})

describe('Model A alone reads the input files of the sweep', () => {
  const copy = `rulz_${createHash('sha256').update('picture').digest('hex').slice(0, 16)}_a.png`
  const images = (): unknown[] => fx.client.queued.map((q) => (q.prompt['3'] as { inputs: { image: string } }).inputs.image)

  beforeEach(async () => {
    fx.ownFolders = { base: join(fx.root, 'base'), comfy: join(fx.root, 'ComfyUI'), models: join(fx.root, 'models'), path: nativePath }
    await mkdir(join(fx.root, 'ComfyUI', 'input'), { recursive: true })
    await makeGrid(fx.gridsDir, 'g1')
    const d = (fx.svc as unknown as { d: ScoreServiceDeps }).d
    d.template = { ...(d.template as NonNullable<ScoreServiceDeps['template']>), buildGridPrompt: () => ({ '3': { class_type: 'LoadImage', inputs: { image: 'a.png' } } }) }
    // The run ends once the images are rendered: the scoring itself is not what is looked at here.
    d.stagingDir = async () => {
      throw new Error('rendered')
    }
  })

  const run = async (): Promise<ScoreJobState> => {
    await fx.svc.start('g1', { kind: 'pureA' }, false)
    await until(() => fx.svc.state()?.status !== 'running', 'end')
    return fx.svc.state() as ScoreJobState
  }

  it('copies them over and sends the copy’s name on every page', async () => {
    await writeFile(join(fx.root, 'ComfyUI', 'input', 'a.png'), 'picture')
    expect((await run()).error).toBe('rendered')
    expect(images()).toEqual([copy, copy])
    expect(await readFile(join(fx.root, 'base', 'input', copy), 'utf8')).toBe('picture')
  })

  it('renders nothing when one is missing', async () => {
    expect((await run()).error).toContain('"a.png" (looked in')
    expect(images()).toEqual([])
  })

  it('changes nothing on a server by URL', async () => {
    fx.conn = { ...fx.conn, own: false }
    expect((await run()).error).toBe('rendered')
    expect(images()).toEqual(['a.png', 'a.png'])
  })
})
