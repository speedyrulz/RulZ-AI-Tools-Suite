// The LoRA merge service on real temp folders (staging, models, the move). The worker thread and the header reader are
// fakes; the worker "writes" the merged file by the test writing it when the fake worker finishes.
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_LORA_MERGE_RECIPE, type LoraMergeJob, type LoraMergeRecipe } from '@shared/loraMerge'
import { LoraMergeService, type LoraMergeServiceDeps, type WorkerHandle } from '../src/main/loras/service'
import type { LoraWorkerMessage, LoraWorkerRequest } from '../src/main/loras/workerTypes'
import { makeLoraEnv, type LoraEnv } from './lora-env'

const problems = vi.fn<() => string[]>(() => [])
vi.mock('../src/main/loras/merge', () => ({
  describeMergeInput: (name: string, header: { headerSha256: string } | null, error: string | null) => ({
    name,
    readable: !!header,
    error,
    sizeBytes: header ? 10 : null
  }),
  checkLoraMerge: (infos: unknown[]) => ({ inputs: infos, problems: problems(), warnings: [], totalModules: 1, sharedModules: 1, outputRank: null, estimatedBytes: null })
}))

const recipe = (over: Partial<LoraMergeRecipe> = {}): LoraMergeRecipe => ({
  ...DEFAULT_LORA_MERGE_RECIPE,
  inputs: [
    { name: 'a.safetensors', weight: 1 },
    { name: 'sub/b.safetensors', weight: 0.5 }
  ],
  outputName: 'my merge',
  ...over
})

interface Fake {
  env: LoraEnv
  svc: LoraMergeService
  events: LoraMergeJob[]
  clock: { t: number }
  /** Milliseconds the fake worker thread needs to exit after it ended or was stopped. */
  exitDelayMs: number
  order: string[]
  worker: {
    req: LoraWorkerRequest | null
    onMessage: (m: LoraWorkerMessage) => void
    /** Ends the worker; a 'done' message writes the merged file first, as the real worker does. */
    finish: (m: LoraWorkerMessage) => void
    terminated: number
  }
}

const doneMsg = (over: Partial<Extract<LoraWorkerMessage, { type: 'done' }>> = {}): LoraWorkerMessage => ({
  type: 'done',
  sizeBytes: 1234,
  modules: 7,
  rank: { min: 8, max: 16 },
  energyKept: null,
  verify: { ok: true, message: 'ok' },
  metadata: {},
  ...over
})

const envs: LoraEnv[] = []
// Every service setup() made: stopped (its worker and files let go) before its folder is removed, so a merge still
// running at the end of a test cannot hold a file open while Windows deletes the tree.
const services: LoraMergeService[] = []
afterEach(async () => {
  for (const s of services.splice(0)) await s.dispose().catch(() => undefined)
  for (const e of envs.splice(0)) e.cleanup()
})

function setup(extra: Partial<LoraMergeServiceDeps> = {}): Fake {
  const f = {} as Fake
  f.env = makeLoraEnv()
  envs.push(f.env)
  f.events = []
  f.order = []
  f.clock = { t: 1000 }
  f.exitDelayMs = 0
  f.worker = { req: null, onMessage: () => undefined, finish: () => undefined, terminated: 0 }
  f.svc = new LoraMergeService({
    settings: f.env.settings,
    appVersion: '9.9.9',
    now: () => f.clock.t,
    newId: () => 'job1',
    progressMs: 200,
    disposeWaitMs: 2000,
    readHeader: async (p) => {
      if (p.includes('broken')) throw new Error('cannot read it')
      return { tensors: {}, metadata: {}, headerBytes: 1, fileBytes: 10, headerSha256: `sha:${p}` }
    },
    ...extra,
    runWorker: (req, onMessage) => {
      f.worker.req = req
      f.worker.onMessage = onMessage
      let resolve!: (m: LoraWorkerMessage) => void
      const done = new Promise<LoraWorkerMessage>((r) => (resolve = r))
      let exit!: () => void
      const exited = new Promise<void>((r) => (exit = r))
      const exitSoon = (): void => void setTimeout(() => (f.order.push('exited'), exit()), f.exitDelayMs)
      f.worker.finish = (m) => {
        if (m.type === 'done') writeFileSync(req.outPath, 'LORA-BYTES')
        resolve(m)
        exitSoon()
      }
      const h: WorkerHandle = {
        terminate: async () => {
          f.worker.terminated++
          resolve({ type: 'error', message: 'The merge was stopped.' })
          exitSoon()
          await exited
        },
        done,
        exited
      }
      return h
    }
  })
  f.svc.on('job', (j: LoraMergeJob) => f.events.push(j))
  services.push(f.svc)
  return f
}

/** Waits (real time) until `cond` holds. */
async function until(cond: () => boolean, what = 'the condition', ms = 5000): Promise<void> {
  const end = Date.now() + ms
  while (!cond()) {
    if (Date.now() > end) throw new Error(`Timed out waiting for ${what}.`)
    await new Promise((r) => setTimeout(r, 5))
  }
}
const workerStarted = (f: Fake): Promise<void> => until(() => f.worker.req !== null, 'the worker to start')
const ended = (f: Fake): Promise<void> => until(() => ['done', 'error', 'cancelled'].includes(f.svc.jobs()[0]?.status ?? ''), 'the job to end')

beforeEach(() => problems.mockReset().mockReturnValue([]))

describe('start validation', () => {
  it.each([
    [{ inputs: [{ name: 'a', weight: 1 }] }, 'same file'],
    [{ inputs: [] }, 'at least two'],
    [{ inputs: Array.from({ length: 11 }, (_, i) => ({ name: `n${i}`, weight: 1 })) }, 'At most 10'],
    [{ inputs: [{ name: ' ', weight: 1 }, { name: 'b', weight: 1 }] }, 'file name'],
    [{ inputs: [{ name: 'a', weight: 11 }, { name: 'b', weight: 1 }] }, 'from -10 to 10'],
    [{ inputs: [{ name: 'a', weight: NaN }, { name: 'b', weight: 1 }] }, 'from -10 to 10'],
    [{ rank: 0 }, 'rank'],
    [{ rank: 2000 }, 'rank'],
    [{ outputName: '   ' }, 'name'],
    [{ outputName: '...' }, 'usable'],
    [{ outputName: 'con' }, 'cannot be used as a file name'],
    [{ outputName: 'NUL' }, 'cannot be used as a file name']
  ])('refuses %j', async (over, msg) => {
    const f = setup()
    await expect(f.svc.start(recipe(over as Partial<LoraMergeRecipe>))).rejects.toThrow(msg)
    expect(f.worker.req).toBeNull()
    // The failed start did not block the next one.
    const j = await f.svc.start(recipe())
    expect(j.status).toBe('running')
  })

  it('refuses when the check has problems', async () => {
    const f = setup()
    problems.mockReturnValue(['LoKr is not supported.', 'Second problem.'])
    await expect(f.svc.start(recipe())).rejects.toThrow('LoKr is not supported. Second problem.')
  })

  it('refuses a second merge while one runs', async () => {
    const f = setup()
    await f.svc.start(recipe())
    await expect(f.svc.start(recipe())).rejects.toThrow('A LoRA merge is already running.')
  })

  it('says so when the models folder is missing', async () => {
    const f = setup()
    const s = f.env.settings()
    ;(f.svc as unknown as { d: { settings: () => unknown } }).d.settings = () => ({ ...s, modelsDir: join(f.env.dir, 'nowhere') })
    await expect(f.svc.start(recipe())).rejects.toThrow(/was not found/)
  })
})

describe('inspect', () => {
  it('turns unreadable files and ".." names into error infos', async () => {
    const f = setup()
    const c = await f.svc.inspect({ names: ['ok.safetensors', 'broken.safetensors', '../etc/passwd', '/abs.safetensors', 'C:\\abs.safetensors'], mode: 'concat', rank: 64, dtype: 'source' })
    const infos = c.inputs as unknown as Array<{ name: string; readable: boolean; error: string | null }>
    expect(infos.map((i) => i.readable)).toEqual([true, false, false, false, false])
    expect(infos[1].error).toBe('cannot read it')
    for (const i of infos.slice(2)) expect(i.error).toContain('not a name inside the models folder')
  })
})

describe('list', () => {
  it('lists the LoRAs of the models folder', async () => {
    const f = setup()
    mkdirSync(join(f.env.loras, 'sub'))
    writeFileSync(join(f.env.loras, 'a.safetensors'), 'x')
    writeFileSync(join(f.env.loras, 'sub', 'b.safetensors'), 'x')
    writeFileSync(join(f.env.loras, 'c.txt'), 'x')
    expect(await f.svc.list()).toEqual(['a.safetensors', 'sub/b.safetensors'])
  })
})

describe('a merge', () => {
  it('runs, throttles progress, saves, moves and reports the output', async () => {
    const f = setup()
    const started = await f.svc.start(recipe())
    expect(started.status).toBe('running')
    await workerStarted(f)
    const jobDir = join(f.env.staging, 'job1')
    expect(existsSync(jobDir)).toBe(true)
    const req = f.worker.req!
    expect(req.outPath).toBe(join(jobDir, 'my merge.safetensors'))
    expect(req.inputs).toEqual([
      { name: 'a.safetensors', path: join(f.env.loras, 'a.safetensors'), weight: 1 },
      { name: 'sub/b.safetensors', path: join(f.env.loras, 'sub', 'b.safetensors'), weight: 0.5 }
    ])
    expect(req.appVersion).toBe('9.9.9')
    expect(req.inputHeaderSha256).toEqual([`sha:${join(f.env.loras, 'a.safetensors')}`, `sha:${join(f.env.loras, 'sub', 'b.safetensors')}`])

    const before = f.events.length
    f.worker.onMessage({ type: 'progress', done: 1, total: 10 }) // t=1000, first: emitted
    f.clock.t += 50
    f.worker.onMessage({ type: 'progress', done: 2, total: 10 }) // throttled
    f.clock.t += 50
    f.worker.onMessage({ type: 'progress', done: 3, total: 10 }) // throttled
    f.clock.t += 300
    f.worker.onMessage({ type: 'progress', done: 4, total: 10 }) // emitted
    f.worker.onMessage({ type: 'progress', done: 10, total: 10 }) // last: always emitted
    expect(f.events.length - before).toBe(3)
    expect(f.events[f.events.length - 1].progress).toEqual({ done: 10, total: 10 })

    f.worker.finish(doneMsg({ energyKept: { mean: 0.9, min: 0.8 } }))
    await ended(f)

    const final = join(f.env.loras, 'merged', 'my merge.safetensors')
    const job = f.svc.jobs()[0]
    expect(job.status).toBe('done')
    expect(job.error).toBeNull()
    expect(job.output).toEqual({
      wslPath: final,
      loraName: 'merged/my merge.safetensors',
      sizeBytes: 1234,
      modules: 7,
      rank: { min: 8, max: 16 },
      energyKept: { mean: 0.9, min: 0.8 },
      verify: { ok: true, message: 'ok' },
      sidecarPath: `${final}.recipe.json`
    })
    expect(f.events.map((e) => e.status)).toContain('saving')

    // the file and its recipe file are in the models folder; the staging folder holds nothing of the job any more
    expect(readFileSync(final, 'utf8')).toBe('LORA-BYTES')
    const rec = JSON.parse(readFileSync(`${final}.recipe.json`, 'utf8'))
    expect(rec).toMatchObject({ app: 'RulZ Model Merger', appVersion: '9.9.9', kind: 'lora-merge' })
    expect(rec.recipe.outputName).toBe('my merge')
    expect(rec.inputHeaderSha256).toHaveLength(2)
    expect(existsSync(jobDir)).toBe(false)
    expect(readdirSync(f.env.staging)).toEqual([])
  })

  it('uses the metadata record for the sidecar when the worker sent one', async () => {
    const f = setup()
    await f.svc.start(recipe())
    await workerStarted(f)
    const record = { app: 'RulZ Model Merger', appVersion: '1', kind: 'lora-merge', createdAt: 'x', recipe: recipe(), inputHeaderSha256: ['h1', 'h2'] }
    f.worker.finish(doneMsg({ metadata: { rulz_model_merger: JSON.stringify(record) } }))
    await ended(f)
    expect(JSON.parse(readFileSync(join(f.env.loras, 'merged', 'my merge.safetensors.recipe.json'), 'utf8'))).toEqual(record)
  })

  it('sanitises the output name and starts the next merge after one ends', async () => {
    const f = setup()
    await f.svc.start(recipe({ outputName: 'a/b:c*' }))
    await workerStarted(f)
    expect(f.worker.req!.outPath).toBe(join(f.env.staging, 'job1', 'a_b_c_.safetensors'))
    f.worker.finish(doneMsg())
    await ended(f)
    await expect(f.svc.start(recipe())).resolves.toBeDefined()
  })

  it('never overwrites: a second merge of the same name gets a free name', async () => {
    const f = setup()
    mkdirSync(join(f.env.loras, 'merged'))
    writeFileSync(join(f.env.loras, 'merged', 'my merge.safetensors'), 'MINE')
    await f.svc.start(recipe())
    await workerStarted(f)
    f.worker.finish(doneMsg())
    await ended(f)
    const out = f.svc.jobs()[0].output!
    expect(out.loraName).toBe('merged/my merge-2.safetensors')
    expect(readFileSync(join(f.env.loras, 'merged', 'my merge.safetensors'), 'utf8')).toBe('MINE')
    expect(readFileSync(out.wslPath, 'utf8')).toBe('LORA-BYTES')
  })

  it('names the file by its path below a loras folder that is a junction', async () => {
    const f = setup()
    const other = join(f.env.dir, 'real-loras')
    mkdirSync(other)
    // replace the empty loras folder by a junction to another folder
    rmSync(f.env.loras, { recursive: true })
    symlinkSync(other, f.env.loras, 'junction')
    await f.svc.start(recipe())
    await workerStarted(f)
    f.worker.finish(doneMsg())
    await ended(f)
    const out = f.svc.jobs()[0].output!
    expect(out.loraName).toBe('merged/my merge.safetensors')
    expect(out.wslPath.toLowerCase()).toBe(join(other, 'merged', 'my merge.safetensors').toLowerCase())
    expect(readFileSync(join(other, 'merged', 'my merge.safetensors'), 'utf8')).toBe('LORA-BYTES')
  })

  it('keeps a file whose verify failed, status done, with the message', async () => {
    const f = setup()
    await f.svc.start(recipe())
    await workerStarted(f)
    f.worker.finish(doneMsg({ verify: { ok: false, message: 'Layer x differs by 12%.' } }))
    await ended(f)
    const job = f.svc.jobs()[0]
    expect(job.status).toBe('done')
    expect(job.output?.verify).toEqual({ ok: false, message: 'Layer x differs by 12%.' })
    expect(existsSync(join(f.env.loras, 'merged', 'my merge.safetensors'))).toBe(true)
  })

  it('a worker error becomes an error job and removes only its own files', async () => {
    const f = setup()
    await f.svc.start(recipe())
    await workerStarted(f)
    const jobDir = join(f.env.staging, 'job1')
    writeFileSync(f.worker.req!.outPath, 'PARTIAL')
    writeFileSync(`${f.worker.req!.outPath}.recipe.json`, '{}')
    f.worker.finish({ type: 'error', message: 'Out of memory.' })
    await ended(f)
    const job = f.svc.jobs()[0]
    expect(job.status).toBe('error')
    expect(job.error).toBe('Out of memory.')
    expect(existsSync(jobDir)).toBe(false)
    expect(existsSync(join(f.env.loras, 'merged'))).toBe(false)
    // and a new merge may start
    await expect(f.svc.start(recipe())).resolves.toBeDefined()
  })

  it('a file of someone else in the job folder is never deleted (rmdir only)', async () => {
    const f = setup()
    await f.svc.start(recipe())
    await workerStarted(f)
    const stray = join(f.env.staging, 'job1', 'not-mine.txt')
    writeFileSync(stray, 'keep me')
    f.worker.finish({ type: 'error', message: 'boom' })
    await ended(f)
    expect(readFileSync(stray, 'utf8')).toBe('keep me')
  })

  it('waits for the worker thread to exit before it deletes the job files', async () => {
    const order: string[] = []
    const f = setup({
      unlinkFile: async (p) => {
        order.push(`unlink ${p.split('\\').pop()}`)
      }
    })
    f.exitDelayMs = 120
    f.order = order
    await f.svc.start(recipe())
    await workerStarted(f)
    f.worker.finish({ type: 'error', message: 'boom' })
    await ended(f)
    expect(order[0]).toBe('exited')
    expect(order.slice(1)).toEqual(['unlink my merge.safetensors', 'unlink my merge.safetensors.recipe.json'])
  })

  it('waits for the worker thread to exit before it moves the finished file', async () => {
    const f = setup()
    f.exitDelayMs = 150
    await f.svc.start(recipe())
    await workerStarted(f)
    f.worker.finish(doneMsg())
    await until(() => f.svc.jobs()[0].status === 'saving' || f.svc.jobs()[0].status === 'done', 'saving')
    // Not saved before the worker has exited.
    expect(f.order).toContain('exited')
    await ended(f)
    expect(f.svc.jobs()[0].status).toBe('done')
  })

  it('a failed move is an error job that keeps the staged file and says where it is', async () => {
    const f = setup()
    // a FILE where the "merged" folder has to be made
    writeFileSync(join(f.env.loras, 'merged'), 'in the way')
    await f.svc.start(recipe())
    await workerStarted(f)
    f.worker.finish(doneMsg())
    await ended(f)
    const job = f.svc.jobs()[0]
    const staged = join(f.env.staging, 'job1', 'my merge.safetensors')
    expect(job.status).toBe('error')
    // Audit 2026-12-13: a failed move keeps the finished merge in the staging folder and says where it is.
    expect(job.error).toBe(`Could not create the target folder. The merged LoRA was kept at ${staged}.`)
    expect(readFileSync(staged, 'utf8')).toBe('LORA-BYTES')
    expect(existsSync(`${staged}.recipe.json`)).toBe(true)
  })

  it('cancel stops the worker and leaves the staging folder empty', async () => {
    const f = setup()
    await f.svc.start(recipe())
    await workerStarted(f)
    // the worker had begun writing
    writeFileSync(f.worker.req!.outPath, 'PARTIAL')
    writeFileSync(`${f.worker.req!.outPath}.recipe.json`, '{}')
    const job = await f.svc.cancel('job1')
    expect(job.status).toBe('cancelled')
    expect(f.worker.terminated).toBe(1)
    expect(existsSync(f.env.staging)).toBe(true)
    expect(readdirSync(f.env.staging)).toEqual([])
    expect(existsSync(join(f.env.loras, 'merged'))).toBe(false)
    expect(f.svc.jobs()[0].status).toBe('cancelled')
    expect(f.events[f.events.length - 1].status).toBe('cancelled')
    await expect(f.svc.start(recipe())).resolves.toBeDefined()
  })

  it('cancel waits for the worker thread to exit before it deletes anything', async () => {
    const order: string[] = []
    const f = setup({ unlinkFile: async () => void order.push('unlink') })
    f.exitDelayMs = 100
    f.order = order
    await f.svc.start(recipe())
    await workerStarted(f)
    await f.svc.cancel('job1')
    expect(order[0]).toBe('exited')
    expect(order).toContain('unlink')
  })

  it('cancel of an unknown id fails, of a finished job returns it', async () => {
    const f = setup()
    await expect(f.svc.cancel('nope')).rejects.toThrow('not known')
    await f.svc.start(recipe())
    await workerStarted(f)
    f.worker.finish(doneMsg())
    await ended(f)
    expect((await f.svc.cancel('job1')).status).toBe('done')
  })

  it('jobs() is newest first', async () => {
    const f = setup()
    let n = 0
    const ids = ['j1', 'j2']
    ;(f.svc as unknown as { d: { newId: () => string } }).d.newId = () => ids[n++]
    await f.svc.start(recipe())
    await workerStarted(f)
    f.worker.finish(doneMsg())
    await ended(f)
    f.clock.t += 5000
    await f.svc.start(recipe())
    expect(f.svc.jobs().map((j) => j.id)).toEqual(['j2', 'j1'])
  })
})

describe('review fixes: after the merged file is complete, and what cleanup leaves behind', () => {
  const ioError = (code: string, message = code): Error => Object.assign(new Error(message), { code })

  it('a recipe file that cannot be written keeps the finished merge in the staging folder and says where it is', async () => {
    const f = setup({
      writeText: async () => {
        throw ioError('ENOSPC', 'ENOSPC: no space left on device')
      }
    })
    await f.svc.start(recipe())
    await workerStarted(f)
    f.worker.finish(doneMsg())
    await ended(f)
    const job = f.svc.jobs()[0]
    const staged = join(f.env.staging, 'job1', 'my merge.safetensors')
    expect(job.status).toBe('error')
    expect(job.error).toBe(`The recipe file could not be written (ENOSPC: no space left on device). The merged LoRA was kept at ${staged}.`)
    expect(readFileSync(staged, 'utf8')).toBe('LORA-BYTES')
    expect(existsSync(join(f.env.loras, 'merged'))).toBe(false)
    // the service is free again
    await expect(f.svc.start(recipe())).resolves.toBeDefined()
  })

  it('a failure after the worker finished and before the move also keeps the file (the staging folder is not cleaned)', async () => {
    const f = setup({
      moveFile: async () => {
        throw new Error('The move failed.')
      }
    })
    await f.svc.start(recipe())
    await workerStarted(f)
    f.worker.finish(doneMsg())
    await ended(f)
    const staged = join(f.env.staging, 'job1', 'my merge.safetensors')
    expect(f.svc.jobs()[0].error).toBe(`The move failed. The merged LoRA was kept at ${staged}.`)
    expect(readFileSync(staged, 'utf8')).toBe('LORA-BYTES')
    expect(readFileSync(`${staged}.recipe.json`, 'utf8')).toContain('lora-merge')
  })

  it('a file that is already gone is not a leftover (ENOENT is silent)', async () => {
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
    await f.svc.start(recipe())
    await workerStarted(f)
    f.worker.finish({ type: 'error', message: 'Out of memory.' })
    await ended(f)
    expect(f.svc.jobs()[0]).toMatchObject({ status: 'error', error: 'Out of memory.' })
    expect(log).toEqual([])
  })

  it('a file that cannot be deleted is named in the job error and logged; its folder is not tried', async () => {
    const log: string[] = []
    const removed: string[] = []
    const f = setup({
      log: (t) => log.push(t),
      unlinkFile: async (p) => {
        if (p.endsWith('.recipe.json')) throw ioError('EBUSY')
      },
      removeDir: async (p) => void removed.push(p)
    })
    await f.svc.start(recipe())
    await workerStarted(f)
    f.worker.finish({ type: 'error', message: 'Out of memory.' })
    await ended(f)
    const job = f.svc.jobs()[0]
    const left = join(f.env.staging, 'job1', 'my merge.safetensors.recipe.json')
    expect(job.status).toBe('error')
    expect(job.error).toBe(`Out of memory. Could not remove a leftover file or folder of this job: ${left} (EBUSY). Delete it by hand.`)
    expect(removed).toEqual([])
    expect(log).toEqual([`Could not remove ${left} (EBUSY).`])
  })

  it('a job folder that is not empty is named too', async () => {
    const f = setup({
      removeDir: async () => {
        throw ioError('ENOTEMPTY')
      }
    })
    await f.svc.start(recipe())
    await workerStarted(f)
    f.worker.finish({ type: 'error', message: 'boom' })
    await ended(f)
    expect(f.svc.jobs()[0].error).toBe(`boom Could not remove a leftover file or folder of this job: ${join(f.env.staging, 'job1')} (ENOTEMPTY). Delete it by hand.`)
  })

  it('the real folder removal waits for a stray file of someone else, then names the folder (nothing of theirs is deleted)', async () => {
    const f = setup()
    await f.svc.start(recipe())
    await workerStarted(f)
    const stray = join(f.env.staging, 'job1', 'not-mine.txt')
    writeFileSync(stray, 'keep me')
    f.worker.finish({ type: 'error', message: 'boom' })
    await ended(f)
    expect(readFileSync(stray, 'utf8')).toBe('keep me')
    expect(f.svc.jobs()[0].error).toContain(`${join(f.env.staging, 'job1')} (ENOTEMPTY)`)
  })

  it('a done job whose staging folder could not be removed says so in the verify message', async () => {
    const f = setup({
      removeDir: async () => {
        throw ioError('EBUSY')
      }
    })
    await f.svc.start(recipe())
    await workerStarted(f)
    f.worker.finish(doneMsg())
    await ended(f)
    const job = f.svc.jobs()[0]
    expect(job.status).toBe('done')
    expect(job.error).toBeNull()
    expect(job.output?.verify).toEqual({
      ok: true,
      message: `ok Could not remove a leftover file or folder of this job: ${join(f.env.staging, 'job1')} (EBUSY). Delete it by hand.`
    })
  })

  it('a cancelled job whose file could not be deleted carries the sentence in its error', async () => {
    const f = setup({
      unlinkFile: async (p) => {
        if (p.endsWith('my merge.safetensors')) throw ioError('EPERM')
      }
    })
    await f.svc.start(recipe())
    await workerStarted(f)
    const job = await f.svc.cancel('job1')
    expect(job.status).toBe('cancelled')
    expect(job.error).toContain(`${join(f.env.staging, 'job1', 'my merge.safetensors')} (EPERM)`)
  })

  it('a recipe file that stayed behind is said in the verify message', async () => {
    const f = setup({
      moveFile: async (from, toDir) => {
        const path = join(toDir, 'my merge.safetensors')
        mkdirSync(toDir, { recursive: true })
        writeFileSync(path, readFileSync(from))
        return { path, sidecar: null, sourceKept: null, sidecarKept: `${from}.recipe.json` }
      }
    })
    await f.svc.start(recipe())
    await workerStarted(f)
    f.worker.finish(doneMsg())
    await ended(f)
    const job = f.svc.jobs()[0]
    expect(job.status).toBe('done')
    expect(job.output?.sidecarPath).toBeNull()
    expect(job.output?.verify.message).toContain(`The recipe file could not be moved next to the model (the name was taken or the copy failed), so it is still at ${join(f.env.staging, 'job1', 'my merge.safetensors.recipe.json')}.`)
  })
})
