import { win32 } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import { DEFAULT_COMBINE_RECIPE, type CombineJob, type CombineRecipe } from '@shared/combine'
import { CombineService, type CombineServiceDeps } from '../src/main/combine/service'
import type { CombineSummary } from '../src/main/combine/scripts'
import type { CombineVerifyRequest } from '../src/main/combine/verify'
import type { CombineWorkerMessage } from '../src/main/combine/worker'
import { MoveUnfinishedError, type MoveResult } from '../src/main/merge/modelFiles'
import type { SafetensorsHeader } from '../src/main/models/safetensors'
import { BusyError } from '../src/main/queue/busy'
import { pythonOf } from '../src/main/server/launch'
import { CTRL_C_EXIT, FakeHostFactory } from './fixtures/fakeHosted'
import { makeModelsTree } from './fixtures/modelsTree'

const GIB = 1024 ** 3
const tree = makeModelsTree(['diffusion_models/base.safetensors', 'diffusion_models/sub/one.safetensors', 'diffusion_models/two.safetensors', 'checkpoints/base.safetensors', 'checkpoints/sub/one.safetensors', 'checkpoints/two.safetensors'])
const MODELS = tree.models
const JOB = win32.join(tree.staging, 'job1')
const OUT = win32.join(JOB, 'my model.safetensors')
const MERGED = win32.join(MODELS, 'diffusion_models', 'merged')
const FINAL = win32.join(MERGED, 'my model.safetensors')
const ALL_FILES = ['combine_models.py', 'job.json', 'my model.safetensors.partial', 'my model.safetensors', 'my model.safetensors.recipe.json'].map((f) => win32.join(JOB, f))
// One real folder tree for the whole file; the service only reads it (the staging, the job files and the move are faked).
afterAll(() => tree.cleanup())

const recipe = (over: Partial<CombineRecipe> = {}): CombineRecipe => ({
  ...DEFAULT_COMBINE_RECIPE,
  a: 'base.safetensors',
  tunes: [
    { name: 'sub/one.safetensors', weight: 1 },
    { name: 'two.safetensors', weight: 0.5 }
  ],
  outputName: 'my model',
  ...over
})

const modelHeader = (sha: string): SafetensorsHeader => ({
  tensors: {
    'l.weight': { dtype: 'BF16', shape: [20, 30], offsets: [0, 1200] },
    'n.weight': { dtype: 'BF16', shape: [20], offsets: [1200, 1240] },
    count: { dtype: 'I64', shape: [1], offsets: [1240, 1248] }
  },
  metadata: { format: 'pt', 'modelspec.hash_sha256': 'old' },
  headerBytes: 10,
  fileBytes: 1266,
  headerSha256: sha
})
const summary: CombineSummary = { bytes: 1500, combined: 1, single: 1, unchanged: 0, copied: 1, kinds: 'cs-' }

/** The check's worker: the test says when it ends. Stopping it rejects, like a real worker that is terminated. */
class FakeWorker {
  terminated = 0
  say!: (m: CombineWorkerMessage) => void
  end!: (m: CombineWorkerMessage) => void
  private fail!: (e: Error) => void
  readonly done = new Promise<CombineWorkerMessage>((resolve, reject) => {
    this.end = resolve
    this.fail = reject
  })
  terminate(): void {
    this.terminated++
    this.fail(new Error('The worker was stopped.'))
  }
}

interface Moved {
  from: string
  toDir: string
}

interface Fake {
  svc: CombineService
  host: FakeHostFactory
  events: CombineJob[]
  written: Map<string, string>
  unlinked: string[]
  rmdirs: string[]
  checks: CombineVerifyRequest[]
  worker: FakeWorker
  moves: Moved[]
  move: { error: Error | null; gate: Promise<void>; result: (path: string, from: string) => MoveResult }
  /** Free bytes by folder; a folder not listed is not known. */
  disk: Map<string, number>
  mem: number | null
  stagingCalls: number
  other: string | null
}

function setup(over: Partial<CombineServiceDeps> = {}): Fake {
  const f: Omit<Fake, 'svc'> = {
    host: new FakeHostFactory(),
    events: [],
    written: new Map(),
    unlinked: [],
    rmdirs: [],
    checks: [],
    worker: new FakeWorker(),
    moves: [],
    move: { error: null, gate: Promise.resolve(), result: (path) => ({ path, sidecar: `${path}.recipe.json`, sourceKept: null }) },
    disk: new Map([
      [MODELS, 999999999999],
      [tree.base, 999999999999]
    ]),
    mem: 60000000 * 1024,
    stagingCalls: 0,
    other: null
  }
  let id = 0
  const svc = new CombineService({
    settings: () => tree.settings,
    appVersion: '9.9.9',
    helpersDir: 'C:\\app\\engine\\win',
    killMs: 5,
    disposeWaitMs: 200,
    progressMs: 0,
    otherRunning: () => f.other,
    now: () => 1000 + id,
    newId: () => `job${++id}`,
    start: f.host.start,
    stagingDir: async (base) => {
      f.stagingCalls++
      expect(base).toBe(tree.base)
      return tree.staging
    },
    freeSpace: async (dir) => f.disk.get(dir) ?? null,
    freeMemory: () => f.mem,
    readHeader: async (p) => {
      if (p.includes('broken')) throw new Error('not a safetensors file')
      return modelHeader(`sha:${p}`)
    },
    runWorker: (req, onMessage) => {
      f.checks.push(req)
      f.worker = new FakeWorker()
      f.worker.say = onMessage
      return f.worker
    },
    moveFile: async (from, toDir): Promise<MoveResult> => {
      f.moves.push({ from, toDir })
      await f.move.gate
      if (f.move.error) throw f.move.error
      return f.move.result(win32.join(toDir, win32.basename(from)), from)
    },
    writeText: async (p, t) => void f.written.set(p, t),
    unlinkFile: async (p) => void f.unlinked.push(p),
    removeDir: async (p) => void f.rmdirs.push(p),
    makeDir: async () => undefined,
    log: () => undefined,
    ...over
  })
  svc.on('job', (j: CombineJob) => f.events.push(j))
  return Object.assign(f, { svc })
}

const settle = async (): Promise<void> => {
  for (let i = 0; i < 10; i++) await new Promise((r) => setTimeout(r, 0))
}
async function start(f: Fake, over: Partial<CombineRecipe> = {}): Promise<void> {
  await f.svc.start(recipe(over))
  await settle()
}
/** The script ends well; the app's check is running afterwards. */
async function computed(f: Fake, result: unknown = summary): Promise<void> {
  f.host.last.say(`RULZ_RESULT=${JSON.stringify(result)}\n`)
  f.host.last.exit(0)
  await settle()
}
async function checked(f: Fake, message = 'All the same.'): Promise<void> {
  f.worker.end({ type: 'done', message })
  await settle()
}

describe('before a run', () => {
  it('inspects without starting anything', async () => {
    const f = setup()
    const { outputName: _, ...req } = recipe()
    expect(await f.svc.inspect(req)).toMatchObject({ problems: [], layers: 2, estimatedBytes: 1266, diskFreeBytes: 999999999999, ramFreeBytes: 60000000 * 1024 })
    const bad = await f.svc.inspect({ ...req, a: '', tunes: [{ name: '../../etc/x.safetensors', weight: 1 }, { name: 'broken.safetensors', weight: 1 }] })
    expect(bad.problems.join()).toMatch(/Choose the base model.*Fine-tune 1 could not be read.*not a name inside.*Fine-tune 2 could not be read/)
    expect(f.host.runs).toEqual([])
    expect(f.stagingCalls).toBe(0)
  })

  it('the free space is the smaller of the models folder and the folder the job writes to; unknown when neither is known', async () => {
    const f = setup()
    const { outputName: _, ...req } = recipe()
    f.disk.set(tree.base, 7 * GIB)
    expect((await f.svc.inspect(req)).diskFreeBytes).toBe(7 * GIB)
    f.disk.delete(tree.base)
    expect((await f.svc.inspect(req)).diskFreeBytes).toBe(999999999999)
    f.disk.clear()
    expect((await f.svc.inspect(req)).diskFreeBytes).toBeNull()
    f.mem = null
    expect((await f.svc.inspect(req)).ramFreeBytes).toBeNull()
  })

  it.each([
    [{ outputName: ' ' }, 'Give the model a name.'],
    [{ outputName: '***' }, 'no usable letters'],
    [{ outputName: 'con' }, 'cannot be used as a file name on Windows'],
    [{ keep: 0 }, 'from 1% to 100%'],
    [{ a: '' }, 'Choose the base model.'],
    [{ a: 'two.safetensors' }, 'same file'],
    [{ a: 'broken.safetensors' }, 'could not be read'],
    [{ kind: 'lora' as never }, 'Choose checkpoints'],
    [{ tunes: null as never }, 'Choose the fine-tunes.'],
    [{ tunes: Array(6).fill({ name: 'x', weight: 1 }) }, 'At most 5']
  ])('refuses %j and can start again', async (over, text) => {
    const f = setup()
    await expect(f.svc.start(recipe(over))).rejects.toThrow(text)
    expect(f.host.runs).toEqual([])
    expect(f.svc.isBusy).toBe(false)
    expect((await f.svc.start(recipe())).status).toBe('running')
  })

  it('refuses a second merge, and one beside another heavy job, as busy', async () => {
    const f = setup()
    f.other = 'An extract'
    const err = await f.svc.start(recipe()).catch((e: unknown) => e)
    expect(err).toBeInstanceOf(BusyError)
    expect((err as Error).message).toBe('An extract is running. Wait for it or cancel it.')
    f.other = null
    await f.svc.start(recipe())
    await expect(f.svc.start(recipe())).rejects.toBeInstanceOf(BusyError)
  })

  it('refuses when the disk or the memory is too small', async () => {
    const f = setup()
    f.disk.set(tree.base, 10)
    await expect(f.svc.start(recipe())).rejects.toThrow('Free some space')
    f.disk.clear()
    f.mem = 1000 * 1024
    await expect(f.svc.start(recipe())).rejects.toThrow('GiB of memory')
  })
})

describe('a run', () => {
  it('computes, checks, moves and reports', async () => {
    const f = setup()
    const { outputName: _, ...req } = recipe()
    const check = await f.svc.inspect(req)
    // The number of the other method is not checked, and is stored as its default.
    await start(f, { drop: 99 })
    const paths = ['base', 'sub\\one', 'two'].map((n) => win32.join(MODELS, 'diffusion_models', `${n}.safetensors`))
    const job = JSON.parse(f.written.get(win32.join(JOB, 'job.json')) as string)
    expect(job).toMatchObject({
      a: { path: paths[0], headerSha256: `sha:${paths[0]}` },
      tunes: [
        { path: paths[1], headerSha256: `sha:${paths[1]}`, weight: 1 },
        { path: paths[2], headerSha256: `sha:${paths[2]}`, weight: 0.5 }
      ],
      method: 'ties',
      keep: 0.2,
      drop: 0.5,
      seed: 0,
      out: OUT
    })
    expect(job.tensors).toEqual([
      { key: 'l.weight', name: 'l.weight', dtype: 'BF16', shape: [20, 30], from: ['l.weight', 'l.weight'] },
      { key: 'n.weight', name: 'n.weight', dtype: 'BF16', shape: [20], from: ['n.weight', 'n.weight'] },
      { key: 'count', name: 'count', dtype: 'I64', shape: [1], from: null }
    ])
    expect(Object.keys(job.metadata)).toEqual(['format', 'rulz_model_merger'])
    const record = JSON.parse(job.metadata.rulz_model_merger)
    expect(record).toEqual({
      app: 'RulZ Model Merger',
      appVersion: '9.9.9',
      kind: 'combine',
      jobId: 'job1',
      createdAt: new Date(1001).toISOString(),
      recipe: recipe(),
      sourceHeaderSha256: { a: `sha:${paths[0]}`, tunes: [`sha:${paths[1]}`, `sha:${paths[2]}`] }
    })
    const python = f.written.get(win32.join(JOB, 'combine_models.py')) as string
    expect(python).toContain('def combine(')
    expect(python).not.toContain('\r')

    // what the host runs: ComfyUI's Python, the script, the job file and the ComfyUI folder, on the CPU, under a memory limit
    const spec = f.host.last.spec
    expect(spec.helpersDir).toBe('C:\\app\\engine\\win')
    expect(spec.target).toEqual([pythonOf(tree.settings), win32.join(JOB, 'combine_models.py'), win32.join(JOB, 'job.json'), tree.comfy])
    expect(spec.cwd).toBe(JOB)
    expect(spec.env?.CUDA_VISIBLE_DEVICES).toBe('-1')
    expect(spec.env?.PYTHONDONTWRITEBYTECODE).toBe('1')
    const need = check.ramNeededBytes as number
    expect(spec.memLimitBytes).toBe(Math.max(need, Math.min(Math.max(need * 1.5, need + 4 * GIB), 60000000 * 1024)))

    f.host.last.say('some log\nRULZ_PROG')
    f.host.last.say('RESS=0/2\r\nRULZ_PROGRESS=1/2\n')
    expect(f.svc.jobs()[0].progress).toEqual({ done: 1, total: 2 })
    await computed(f)

    expect(f.svc.jobs()[0]).toMatchObject({ status: 'checking', progress: null })
    expect(f.moves).toEqual([])
    expect(f.checks).toEqual([
      {
        a: paths[0],
        tunes: [
          { path: paths[1], weight: 1 },
          { path: paths[2], weight: 0.5 }
        ],
        saved: OUT,
        headerSha256: paths.map((p) => `sha:${p}`),
        method: 'ties',
        keep: 0.2,
        drop: 0.5,
        seed: 0,
        tensors: job.tensors,
        kinds: 'cs-',
        bytes: 1500,
        metadata: job.metadata,
        nonFinite: []
      }
    ])
    f.worker.say({ type: 'progress', done: 1, total: 3 })
    expect(f.svc.jobs()[0].progress).toEqual({ done: 1, total: 3 })
    await checked(f)

    const done = f.svc.jobs()[0]
    expect(done.status).toBe('done')
    expect(done.output).toEqual({
      wslPath: FINAL,
      modelName: 'merged/my model.safetensors',
      sizeBytes: 1500,
      combined: 1,
      single: 1,
      unchanged: 0,
      copied: 1,
      verify: { ok: true, message: 'All the same.' },
      sidecarPath: `${FINAL}.recipe.json`
    })
    expect(f.worker.terminated).toBe(1)
    expect(f.events.map((e) => e.status).filter((s, i, all) => s !== all[i - 1])).toEqual(['running', 'checking', 'saving', 'done'])
    expect(JSON.parse(f.written.get(`${OUT}.recipe.json`) as string)).toEqual(record)
    expect(f.moves).toEqual([{ from: OUT, toDir: MERGED }])
    expect(f.unlinked).toEqual(ALL_FILES.slice(0, 2))
    expect(f.rmdirs).toEqual([JOB])
    expect((await f.svc.cancel('job1')).status).toBe('done')
    expect((await f.svc.start(recipe())).id).toBe('job2')
  })

  it('a layer of a fine-tune that holds no numbers is checked, warned about and listed in the recipe file', async () => {
    const f = setup()
    await start(f)
    const nonFinite = [{ tune: 2, layers: ['n.weight'] }]
    await computed(f, { ...summary, nonFinite })
    expect(f.checks[0].nonFinite).toEqual(nonFinite)
    await checked(f)
    const j = f.svc.jobs()[0]
    const named = [{ tune: 2, file: 'two.safetensors', layers: ['n.weight'] }]
    expect(j.status).toBe('done')
    expect(j.output?.nonFinite).toEqual(named)
    // The recipe file lists them; the record inside the model (written before any layer was read) does not.
    const sidecar = JSON.parse(f.written.get(`${OUT}.recipe.json`) as string)
    expect(sidecar.nonFinite).toEqual(named)
    const job = JSON.parse(f.written.get(win32.join(JOB, 'job.json')) as string)
    expect(JSON.parse(job.metadata.rulz_model_merger).nonFinite).toBeUndefined()
    const { nonFinite: _, ...rest } = sidecar
    expect(rest).toEqual(JSON.parse(job.metadata.rulz_model_merger))
  })

  describe('the text encoder of a checkpoint', () => {
    const POS = 'conditioner.embedders.0.transformer.text_model.embeddings.position_ids'
    const checkpointHeader = (sha: string, positionIds: 'F16' | 'I64'): SafetensorsHeader => ({
      tensors: {
        'model.diffusion_model.x.weight': { dtype: 'BF16', shape: [20, 30], offsets: [0, 1200] },
        [POS]: { dtype: positionIds, shape: [1, 77], offsets: [1200, 1200 + 77 * (positionIds === 'F16' ? 2 : 8)] }
      },
      metadata: { format: 'pt' },
      headerBytes: 10,
      fileBytes: 2000,
      headerSha256: sha
    })
    const asked = (positionIds: (path: string) => 'F16' | 'I64'): Fake =>
      setup({ readHeader: async (p) => checkpointHeader(`sha:${p}`, positionIds(p)) })
    const finish = async (f: Fake, over: Partial<CombineRecipe>): Promise<CombineJob> => {
      await start(f, { kind: 'checkpoint', ...over })
      await computed(f, { ...summary, single: 0, copied: 1, kinds: 'c-' })
      await checked(f)
      return f.svc.jobs()[0]
    }
    const sidecarOf = (f: Fake): Record<string, unknown> => JSON.parse(f.written.get(`${OUT}.recipe.json`) as string)

    it('records that the base model\'s was kept although combining was asked, and why', async () => {
      const f = asked((p) => (p.includes('two') ? 'I64' : 'F16'))
      const j = await finish(f, {})
      expect([j.status, j.error]).toEqual(['done', null])
      const reason = `${POS} is stored as F16 in the base model and as I64 in fine-tune 2`
      expect(j.output?.textEncoder).toEqual({ result: 'kept', reason })
      expect(sidecarOf(f).textEncoder).toEqual({ result: 'kept', reason })
      // Like the layers without numbers, only the recipe file says it; the record inside the model does not.
      const job = JSON.parse(f.written.get(win32.join(JOB, 'job.json')) as string)
      expect(JSON.parse(job.metadata.rulz_model_merger).textEncoder).toBeUndefined()
    })

    it('records that it was combined', async () => {
      const f = asked(() => 'F16')
      const j = await finish(f, {})
      expect(j.output?.textEncoder).toEqual({ result: 'combined', reason: null })
      expect(sidecarOf(f).textEncoder).toEqual({ result: 'combined', reason: null })
    })

    it('records nothing when the recipe keeps the base model\'s, and for a diffusion model', async () => {
      const f = asked(() => 'F16')
      const j = await finish(f, { textEncoder: 'a' })
      expect(j.output).not.toHaveProperty('textEncoder')
      expect(sidecarOf(f)).not.toHaveProperty('textEncoder')
      const g = setup()
      await start(g)
      await computed(g)
      await checked(g)
      expect(g.svc.jobs()[0].output).not.toHaveProperty('textEncoder')
    })
  })

  const failed = async (f: Fake, text: string): Promise<void> => {
    await settle()
    const j = f.svc.jobs()[0]
    expect(j.status).toBe('error')
    expect(j.error).toContain(text)
    expect(j.output).toBeNull()
    expect(f.unlinked).toEqual(ALL_FILES)
    expect(f.rmdirs).toEqual([JOB])
    expect(f.moves).toEqual([])
    expect((await f.svc.start(recipe())).status).toBe('running')
  }

  it.each([
    [[{ tune: 3, layers: ['n.weight'] }]],
    [[{ tune: 1, layers: ['count'] }]],
    [[{ tune: 1, layers: ['x.weight'] }]]
  ])('a list of layers without numbers that does not fit the plan is an error (%j)', async (nonFinite) => {
    const f = setup()
    await start(f)
    await computed(f, { ...summary, nonFinite })
    expect(f.checks).toEqual([])
    await failed(f, 'without a usable result')
  })

  it("shows the script's own sentence", async () => {
    const f = setup()
    await start(f)
    f.host.last.say('RULZ_ERR=None of the fine-tunes differs from the base model.\n')
    f.host.last.exit(3)
    await failed(f, 'None of the fine-tunes differs')
    expect(f.checks).toEqual([])
  })

  it.each([
    [3221225495, '', 'ran out of memory'], // 0xC0000017: no memory
    [3221225773, '', 'ran out of memory'], // 0xC000012D: the job's commit limit
    [1, 'Traceback\nMemoryError\n', 'ran out of memory'],
    [1, 'OSError: [WinError 1455] The paging file is too small for this operation to complete.\n', 'ran out of memory'],
    [1, 'Traceback\nImportError: no numpy\n', 'code 1): ImportError: no numpy'],
    [3221225477, '', 'code 3221225477'],
    [0, '', 'without a result']
  ])('explains exit code %s', async (code, err, text) => {
    const f = setup()
    await start(f)
    f.host.last.err(err)
    f.host.last.exit(code)
    await failed(f, text)
  })

  it('a result that does not fit the plan is an error', async () => {
    const f = setup()
    await start(f)
    await computed(f, { ...summary, kinds: 'cs', copied: 0 })
    await failed(f, 'without a usable result')
    const g = setup()
    await start(g)
    await computed(g, { bytes: 5 })
    await failed(g, 'without a result')
  })

  it('a program the host could not start is an error, and so is a start that throws', async () => {
    const f = setup()
    f.host.holdName = true
    await f.svc.start(recipe())
    await settle()
    f.host.last.failStart('Windows did not allow a job object for the process, so it was not started (error 5).')
    await failed(f, 'did not allow a job object')
    const g = setup()
    g.host.throwOnStart = new Error('spawn EACCES')
    await g.svc.start(recipe())
    await settle()
    expect(g.svc.jobs()[0]).toMatchObject({ status: 'error', error: 'The program could not be started: spawn EACCES' })
  })

  it('a model the app computes differently is not kept or moved', async () => {
    const f = setup()
    await start(f)
    await computed(f)
    f.worker.end({ type: 'error', message: 'The app got other values, so the model was not kept.' })
    await failed(f, 'got other values')
  })

  it.each([
    [new Error('The move failed.'), `The move failed. The combined model was kept at ${OUT}.`],
    [new MoveUnfinishedError(OUT, MERGED), new MoveUnfinishedError(OUT, MERGED).message]
  ])('a failed move keeps the finished model and its folder (%s)', async (error, text) => {
    const f = setup()
    f.move.error = error
    await start(f)
    await computed(f)
    await checked(f)
    const j = f.svc.jobs()[0]
    expect(j.status).toBe('error')
    // The move's own sentence already says where the model is; nothing is added to it.
    expect(j.error).toBe(text)
    expect(f.unlinked).toEqual(ALL_FILES.slice(0, 2))
    expect(f.rmdirs).toEqual([])
  })

  it('a checked model is kept when writing its recipe file fails', async () => {
    const f = setup({
      writeText: async (p, t) => {
        if (p.endsWith('.recipe.json')) throw new Error('ENOSPC: no space left on device')
        f.written.set(p, t)
      }
    })
    await start(f)
    await computed(f)
    await checked(f)
    const j = f.svc.jobs()[0]
    expect(j).toMatchObject({ status: 'error', output: null })
    expect(j.error).toBe(`ENOSPC: no space left on device The combined model was kept at ${OUT}.`)
    expect(f.unlinked).toEqual(ALL_FILES.slice(0, 2))
    expect(f.rmdirs).toEqual([])
    expect(f.moves).toEqual([])
  })

  it('the check message also says what the move left behind', async () => {
    const f = setup()
    f.move.result = (path, from) => ({
      path,
      sidecar: null,
      sourceKept: 'The original file could not be deleted (EBUSY).',
      leftover: 'A leftover file could not be removed.',
      sidecarKept: `${from}.recipe.json`
    })
    await start(f)
    await computed(f)
    await checked(f)
    const j = f.svc.jobs()[0]
    expect(j.status).toBe('done')
    expect(j.output?.sidecarPath).toBeNull()
    const message = j.output?.verify.message as string
    expect(message.startsWith('All the same. The original file could not be deleted (EBUSY). A leftover file could not be removed.')).toBe(true)
    expect(message).toContain(`so it is still at ${OUT}.recipe.json.`)
  })
})

describe('cancel and quit', () => {
  const cancelled = (f: Fake): void => {
    expect(f.svc.jobs()[0]).toMatchObject({ status: 'cancelled', error: null, output: null })
    expect(f.unlinked).toEqual(ALL_FILES)
    expect(f.moves).toEqual([])
  }

  it('while computing: asks the host to stop only its own process (Ctrl+C first) and removes its files after it ended', async () => {
    const f = setup()
    await start(f)
    f.host.last.onStop = (h) => {
      expect(f.unlinked).toEqual([])
      h.exit(CTRL_C_EXIT)
      return { exited: true, step: 'ctrl-c' }
    }
    expect((await f.svc.cancel('job1')).status).toBe('cancelled')
    expect(f.host.last.stops).toEqual([{ ctrlCTimeoutMs: 5, closeTimeoutMs: 5, killTimeoutMs: 5 }])
    cancelled(f)
    expect((await f.svc.start(recipe())).status).toBe('running')
  })

  it('while checking: stops the worker and removes the saved file', async () => {
    const f = setup()
    await start(f)
    await computed(f)
    expect((await f.svc.cancel('job1')).status).toBe('cancelled')
    expect(f.worker.terminated).toBeGreaterThan(0)
    cancelled(f)
  })

  it('before the process starts: never starts it', async () => {
    const f = setup()
    await f.svc.start(recipe())
    expect((await f.svc.cancel('job1')).status).toBe('cancelled')
    expect(f.host.runs).toEqual([])
    cancelled(f)
  })

  it('says so when nobody confirmed that the process ended, and keeps its files', async () => {
    const f = setup()
    await start(f)
    f.host.last.onStop = () => ({ exited: false, step: 'taskkill' })
    const c = await f.svc.cancel('job1')
    expect(c).toMatchObject({ status: 'error', error: expect.stringContaining('did not confirm'), output: null })
    expect(c.error).not.toMatch(/wsl/i)
    // The process may still be running and holding the job's files: none of them is deleted, and the message says where they are.
    expect(c.error).toContain(`The job files were kept in ${JOB} because the process may still be running.`)
    expect([f.unlinked, f.rmdirs]).toEqual([[], []])
    await f.svc.start(recipe())
  })

  it('while saving: refused, and the model is saved, also on quit', async () => {
    const f = setup()
    let open!: () => void
    f.move.gate = new Promise((r) => (open = r))
    await start(f)
    await computed(f)
    await checked(f)
    expect(f.svc.jobs()[0].status).toBe('saving')
    await expect(f.svc.cancel('job1')).rejects.toThrow('can no longer be cancelled')
    await expect(f.svc.cancel('nope')).rejects.toThrow('not known')
    const quit = f.svc.dispose()
    open()
    await quit
    expect(f.svc.jobs()[0].status).toBe('done')
  })

  it('quit cancels a run in either phase and starts nothing new', async () => {
    const f = setup()
    await start(f)
    await f.svc.dispose()
    cancelled(f)
    await expect(f.svc.start(recipe())).rejects.toThrow('closing')
    const g = setup()
    await start(g)
    await computed(g)
    await g.svc.dispose()
    cancelled(g)
  })

  it('is still busy at the final event and free a moment later', async () => {
    const f = setup()
    const busyAt: boolean[] = []
    f.svc.on('job', (j: CombineJob) => {
      if (j.status === 'done') busyAt.push(f.svc.isBusy)
    })
    await start(f)
    await computed(f)
    await checked(f)
    expect(busyAt).toEqual([true])
    expect(f.svc.isBusy).toBe(false)
  })
})

describe('leftovers', () => {
  const ioError = (code: string): Error => Object.assign(new Error(code), { code })

  it('a job file that cannot be deleted is named in the error and logged; its folder is not tried', async () => {
    const log: string[] = []
    const unlinked: string[] = []
    const rmdirs: string[] = []
    const f = setup({
      log: (t) => log.push(t),
      unlinkFile: async (p) => {
        unlinked.push(p)
        if (p.endsWith('job.json')) throw ioError('EBUSY')
      },
      removeDir: async (p) => void rmdirs.push(p)
    })
    await start(f)
    f.host.last.say('RULZ_ERR=None of the fine-tunes differs from the base model.\n')
    f.host.last.exit(3)
    await settle()
    const left = win32.join(JOB, 'job.json')
    expect(f.svc.jobs()[0].error).toBe(`None of the fine-tunes differs from the base model. Could not remove a leftover file or folder of this job: ${left} (EBUSY). Delete it by hand.`)
    expect(unlinked).toEqual(ALL_FILES)
    expect(rmdirs).toEqual([])
    expect(log).toEqual([`Could not remove ${left} (EBUSY).`])
  })

  it('a finished merge whose folder could not be removed says so in the check message', async () => {
    const f = setup({
      removeDir: async () => {
        throw ioError('ENOTEMPTY')
      }
    })
    await start(f)
    await computed(f)
    await checked(f)
    const j = f.svc.jobs()[0]
    expect(j.status).toBe('done')
    expect(j.output?.verify.message).toBe(`All the same. Could not remove a leftover file or folder of this job: ${JOB} (ENOTEMPTY). Delete it by hand.`)
  })

  it('a file or folder that is already gone (ENOENT) stays silent', async () => {
    const log: string[] = []
    const f = setup({
      log: (t) => log.push(t),
      unlinkFile: async () => {
        throw ioError('ENOENT')
      },
      removeDir: async () => {
        throw ioError('ENOENT')
      }
    })
    await start(f)
    f.host.last.say('RULZ_ERR=None of the fine-tunes differs.\n')
    f.host.last.exit(3)
    await settle()
    expect(f.svc.jobs()[0]).toMatchObject({ status: 'error', error: 'None of the fine-tunes differs.' })
    expect(log).toEqual([])
  })
})
