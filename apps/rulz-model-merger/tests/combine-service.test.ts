import { EventEmitter } from 'node:events'
import type { ChildProcess } from 'node:child_process'
import { describe, expect, it } from 'vitest'
import { DEFAULT_COMBINE_RECIPE, type CombineJob, type CombineRecipe } from '@shared/combine'
import { DEFAULT_SETTINGS } from '@shared/types'
import { CombineService } from '../src/main/combine/service'
import type { CombineVerifyRequest } from '../src/main/combine/verify'
import type { CombineWorkerMessage } from '../src/main/combine/worker'
import type { SafetensorsHeader } from '../src/main/models/safetensors'
import { BusyError } from '../src/main/queue/busy'
import type { WslRunner } from '../src/main/server/wsl'

const MODELS = '/home/j/ComfyUI/models'
const JOB = '/home/j/.rulz/lora-merge/job1'
const OUT = `${JOB}/my model.safetensors`
const FINAL = `${MODELS}/diffusion_models/merged/my model.safetensors`
const ALL_FILES = ['combine_models.py', 'job.json', 'my model.safetensors.partial', 'my model.safetensors', 'my model.safetensors.recipe.json'].map((f) => `U:${JOB}/${f}`)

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
const summary = { bytes: 1500, combined: 1, single: 1, unchanged: 0, copied: 1, kinds: 'cs-' }

class FakeChild extends EventEmitter {
  stdout = new EventEmitter()
  stderr = new EventEmitter()
  killed = 0
  kill(): boolean {
    this.killed++
    return true
  }
  say(text: string): void {
    this.stdout.emit('data', Buffer.from(text))
  }
  named(): void {
    this.say('RULZ_PID=4242\nRULZ_START=777\n')
  }
}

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

interface Fake {
  svc: CombineService
  scripts: string[]
  spawned: string[]
  child: FakeChild
  events: CombineJob[]
  written: Map<string, string>
  unlinked: string[]
  rmdirs: string[]
  checks: CombineVerifyRequest[]
  worker: FakeWorker
  onSignal: (signal: string) => void
  move: { stdout: string; code: number | null; gate: Promise<void> }
  free: string
  memory: string
  other: string | null
}

function setup(): Fake {
  const f: Omit<Fake, 'svc'> = {
    scripts: [],
    spawned: [],
    child: new FakeChild(),
    events: [],
    written: new Map(),
    unlinked: [],
    rmdirs: [],
    checks: [],
    worker: new FakeWorker(),
    onSignal: () => undefined,
    move: { stdout: `RULZ_SIDECAR=${FINAL}.recipe.json\nRULZ_MOVED=${FINAL}\n`, code: 0, gate: Promise.resolve() },
    free: 'RULZ_AVAIL=999999999999\n',
    memory: 'RULZ_MEM=60000000\n',
    other: null
  }
  f.onSignal = () => void f.child.emit('close', 130)
  const wsl: WslRunner = {
    run: async (_d, script) => {
      f.scripts.push(script)
      const out = (stdout: string, code: number | null = 0): { code: number | null; stdout: string; stderr: string } => ({ code, stdout, stderr: '' })
      if (script.includes('RULZ_STAGING')) return out('RULZ_STAGING=/home/j/.rulz/lora-merge\n')
      if (script.includes('RULZ_AVAIL')) return out(f.free)
      if (script.includes('RULZ_MEM')) return out(f.memory)
      const kill = /kill -s (\w+) 4242/.exec(script)
      if (kill) {
        expect(script).toContain("'777'")
        f.onSignal(kill[1])
        return out('RULZ_SENT\n')
      }
      if (script.includes('mv -n')) {
        await f.move.gate
        return out(f.move.stdout, f.move.code)
      }
      return out(`${MODELS}\n`)
    },
    spawn: (_d, script) => {
      f.spawned.push(script)
      return f.child as unknown as ChildProcess
    }
  }
  let id = 0
  const svc = new CombineService({
    wsl,
    settings: () => DEFAULT_SETTINGS.ownServer,
    appVersion: '9.9.9',
    killMs: 5,
    disposeWaitMs: 200,
    progressMs: 0,
    otherRunning: () => f.other,
    toUnc: (_d, p) => `U:${p}`,
    now: () => 1000 + id,
    newId: () => `job${++id}`,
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
    writeText: async (p, t) => void f.written.set(p, t),
    unlinkFile: async (p) => void f.unlinked.push(p),
    removeDir: async (p) => void f.rmdirs.push(p),
    makeDir: async () => undefined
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
  f.child.named()
}
/** The script ends well; the app's check is running afterwards. */
async function computed(f: Fake, result: unknown = summary): Promise<void> {
  f.child.say(`RULZ_RESULT=${JSON.stringify(result)}\n`)
  f.child.emit('close', 0)
  await settle()
}
async function checked(f: Fake): Promise<void> {
  f.worker.end({ type: 'done', message: 'All the same.' })
  await settle()
}
const moves = (f: Fake): string[] => f.scripts.filter((s) => s.includes('mv -n'))

describe('before a run', () => {
  it('inspects without starting anything', async () => {
    const f = setup()
    const { outputName: _, ...req } = recipe()
    expect(await f.svc.inspect(req)).toMatchObject({ problems: [], layers: 2, estimatedBytes: 1266, diskFreeBytes: 999999999999, ramFreeBytes: 60000000 * 1024 })
    const bad = await f.svc.inspect({ ...req, a: '', tunes: [{ name: '../../etc/x.safetensors', weight: 1 }, { name: 'broken.safetensors', weight: 1 }] })
    expect(bad.problems.join()).toMatch(/Choose the base model.*Fine-tune 1 could not be read.*not a name inside.*Fine-tune 2 could not be read/)
    expect(f.spawned).toEqual([])
    expect(f.scripts.some((s) => s.includes('RULZ_STAGING'))).toBe(false)
  })

  it.each([
    [{ outputName: ' ' }, 'Give the model a name.'],
    [{ outputName: '***' }, 'no usable letters'],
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
    expect(f.spawned).toEqual([])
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
    f.free = 'RULZ_AVAIL=10\n'
    await expect(f.svc.start(recipe())).rejects.toThrow('Free some space')
    f.free = ''
    f.memory = 'RULZ_MEM=1000\n'
    await expect(f.svc.start(recipe())).rejects.toThrow('GiB of memory')
  })
})

describe('a run', () => {
  it('computes, checks, moves and reports', async () => {
    const f = setup()
    // The number of the other method is not checked, and is stored as its default.
    await start(f, { drop: 99 })
    const paths = ['base', 'sub/one', 'two'].map((n) => `${MODELS}/diffusion_models/${n}.safetensors`)
    const job = JSON.parse(f.written.get(`U:${JOB}/job.json`) as string)
    expect(job).toMatchObject({
      a: { path: paths[0], headerSha256: `sha:U:${paths[0]}` },
      tunes: [
        { path: paths[1], headerSha256: `sha:U:${paths[1]}`, weight: 1 },
        { path: paths[2], headerSha256: `sha:U:${paths[2]}`, weight: 0.5 }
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
      sourceHeaderSha256: { a: `sha:U:${paths[0]}`, tunes: [`sha:U:${paths[1]}`, `sha:U:${paths[2]}`] }
    })
    const python = f.written.get(`U:${JOB}/combine_models.py`) as string
    expect(python).toContain('def combine(')
    expect(python).not.toContain('\r')
    expect(f.spawned[0]).toContain(`'${JOB}/combine_models.py' '${JOB}/job.json'`)
    expect(f.spawned[0]).toContain('CUDA_VISIBLE_DEVICES=-1')

    f.child.say('some log\nRULZ_PROG')
    f.child.say('RESS=0/2\r\nRULZ_PROGRESS=1/2\n')
    expect(f.svc.jobs()[0].progress).toEqual({ done: 1, total: 2 })
    await computed(f)

    expect(f.svc.jobs()[0]).toMatchObject({ status: 'checking', progress: null })
    expect(moves(f)).toEqual([])
    expect(f.checks).toEqual([
      {
        a: `U:${paths[0]}`,
        tunes: [
          { path: `U:${paths[1]}`, weight: 1 },
          { path: `U:${paths[2]}`, weight: 0.5 }
        ],
        saved: `U:${OUT}`,
        headerSha256: paths.map((p) => `sha:U:${p}`),
        method: 'ties',
        keep: 0.2,
        drop: 0.5,
        seed: 0,
        tensors: job.tensors,
        kinds: 'cs-',
        bytes: 1500,
        metadata: job.metadata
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
    expect(JSON.parse(f.written.get(`U:${OUT}.recipe.json`) as string)).toEqual(record)
    expect(moves(f)[0]).toContain(`SRC='${OUT}'`)
    expect(moves(f)[0]).toContain(`DIR='${MODELS}/diffusion_models/merged'`)
    expect(f.unlinked).toEqual(ALL_FILES.slice(0, 2))
    expect(f.rmdirs).toEqual([`U:${JOB}`])
    expect((await f.svc.cancel('job1')).status).toBe('done')
    expect((await f.svc.start(recipe())).id).toBe('job2')
  })

  const failed = async (f: Fake, text: string): Promise<void> => {
    await settle()
    const j = f.svc.jobs()[0]
    expect(j.status).toBe('error')
    expect(j.error).toContain(text)
    expect(j.output).toBeNull()
    expect(f.unlinked).toEqual(ALL_FILES)
    expect(f.rmdirs).toEqual([`U:${JOB}`])
    expect(moves(f)).toEqual([])
    expect((await f.svc.start(recipe())).status).toBe('running')
  }

  it("shows the script's own sentence", async () => {
    const f = setup()
    await start(f)
    f.child.say('RULZ_ERR=None of the fine-tunes differs from the base model.\n')
    f.child.emit('close', 3)
    await failed(f, 'None of the fine-tunes differs')
    expect(f.checks).toEqual([])
  })

  it.each([
    [9, '', 'ran out of memory'],
    [137, '', 'ran out of memory'],
    [1, 'Traceback\nImportError: no numpy\n', 'code 1): ImportError: no numpy'],
    [0, '', 'without a result']
  ])('explains exit code %s', async (code, err, text) => {
    const f = setup()
    await start(f)
    f.child.stderr.emit('data', Buffer.from(err))
    f.child.emit('close', code)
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

  it('a model the app computes differently is not kept or moved', async () => {
    const f = setup()
    await start(f)
    await computed(f)
    f.worker.end({ type: 'error', message: 'The app got other values, so the model was not kept.' })
    await failed(f, 'got other values')
  })

  it.each([
    ['RULZ_ERR=The move failed.\n', 0, `The move failed. The combined model was kept at ${OUT}.`],
    ['', null, 'did not finish in time']
  ])('a failed move keeps the finished model (%j)', async (stdout, code, text) => {
    const f = setup()
    f.move.stdout = stdout
    f.move.code = code
    await start(f)
    await computed(f)
    await checked(f)
    const j = f.svc.jobs()[0]
    expect(j.status).toBe('error')
    expect(j.error).toContain(text)
    expect(f.unlinked).toEqual(ALL_FILES.slice(0, 2))
  })
})

describe('cancel and quit', () => {
  const cancelled = (f: Fake): void => {
    expect(f.svc.jobs()[0]).toMatchObject({ status: 'cancelled', error: null, output: null })
    expect(f.unlinked).toEqual(ALL_FILES)
    expect(moves(f)).toEqual([])
  }

  it('while computing: stops only its own process and removes its files after it ended', async () => {
    const f = setup()
    await start(f)
    f.onSignal = () => {
      expect(f.unlinked).toEqual([])
      f.child.emit('close', 130)
    }
    expect((await f.svc.cancel('job1')).status).toBe('cancelled')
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
    expect(f.spawned).toEqual([])
    cancelled(f)
  })

  it('says so when nobody confirmed that the process ended', async () => {
    const f = setup()
    await start(f)
    f.onSignal = () => undefined
    expect(await f.svc.cancel('job1')).toMatchObject({ status: 'error', error: expect.stringContaining('did not confirm'), output: null })
    expect(f.unlinked).toEqual(ALL_FILES)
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
