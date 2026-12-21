import { win32 } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import { DEFAULT_EXTRACT_RECIPE, type ExtractJob, type ExtractRecipe } from '@shared/extract'
import type { ExtractSummary } from '../src/main/extract/scripts'
import { ExtractService, type ExtractServiceDeps } from '../src/main/extract/service'
import type { MoveResult } from '../src/main/merge/modelFiles'
import type { SafetensorsHeader } from '../src/main/models/safetensors'
import { BusyError } from '../src/main/queue/busy'
import { pythonOf } from '../src/main/server/launch'
import { CTRL_C_EXIT, FakeHostFactory } from './fixtures/fakeHosted'
import { makeModelsTree, type ModelsTree } from './fixtures/modelsTree'

const GIB = 1024 ** 3
const tree = makeModelsTree(['diffusion_models/base.safetensors', 'diffusion_models/sub/tuned.safetensors', 'diffusion_models/sub/other.txt', 'checkpoints/b.safetensors', 'checkpoints/sub/a.safetensors'])
const MODELS = tree.models
const JOB = win32.join(tree.staging, 'job1')
const OUT = win32.join(JOB, 'my lora.safetensors')
const LORAS = win32.join(MODELS, 'loras')
const FINAL = win32.join(LORAS, 'extracted', 'my lora.safetensors')
const ALL_FILES = ['extract_lora.py', 'job.json', 'my lora.safetensors.partial', 'my lora.safetensors', 'my lora.safetensors.recipe.json'].map((f) => win32.join(JOB, f))
// One real folder tree for the whole file; the services only read it (the staging and the move are faked).
afterAll(() => tree.cleanup())

const recipe = (over: Partial<ExtractRecipe> = {}): ExtractRecipe => ({
  ...DEFAULT_EXTRACT_RECIPE,
  a: 'base.safetensors',
  b: 'sub/tuned.safetensors',
  rank: 4,
  outputName: 'my lora',
  ...over
})

const modelHeader = (sha: string): SafetensorsHeader => ({
  tensors: {
    'l.weight': { dtype: 'BF16', shape: [20, 30], offsets: [0, 1200] },
    'n.weight': { dtype: 'BF16', shape: [20], offsets: [1200, 1240] }
  },
  metadata: {},
  headerBytes: 10,
  fileBytes: 1258,
  headerSha256: sha
})

const summary: ExtractSummary = {
  bytes: 500,
  layers: 1,
  diffs: 1,
  unchanged: 2,
  unmatched: 1,
  unmatchedSample: ['x.weight'],
  kept: { overall: 0.9, min: 0.8, minLayer: 'l' },
  quantized: false,
  tables: 0
}

interface Moved {
  from: string
  toDir: string
}

interface Fake {
  svc: ExtractService
  host: FakeHostFactory
  events: ExtractJob[]
  written: Map<string, string>
  unlinked: string[]
  dirExists: boolean
  rmdirs: string[]
  moves: Moved[]
  move: { error: Error | null; gate: Promise<void>; sourceKept: string | null }
  /** Free bytes by folder; a folder not listed is not known. */
  disk: Map<string, number>
  mem: number | null
  stagingCalls: number
  outHeader: (h: SafetensorsHeader) => SafetensorsHeader
  tree: ModelsTree
}

function setup(over: Partial<ExtractServiceDeps> = {}): Fake {
  const f: Omit<Fake, 'svc'> = {
    host: new FakeHostFactory(),
    events: [],
    written: new Map(),
    unlinked: [],
    dirExists: false,
    rmdirs: [],
    moves: [],
    move: { error: null, gate: Promise.resolve(), sourceKept: null },
    disk: new Map([
      [MODELS, 999999999999],
      [tree.base, 999999999999]
    ]),
    mem: 60000000 * 1024,
    stagingCalls: 0,
    outHeader: (h) => h,
    tree
  }
  let id = 0
  const svc = new ExtractService({
    settings: () => tree.settings,
    appVersion: '9.9.9',
    helpersDir: 'C:\\app\\engine\\win',
    killMs: 5,
    disposeWaitMs: 200,
    progressMs: 0,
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
      if (p !== OUT) return modelHeader(`sha:${p}`)
      const { metadata } = JSON.parse(f.written.get(win32.join(JOB, 'job.json')) as string) as { metadata: Record<string, string> }
      return f.outHeader({
        tensors: {
          'diffusion_model.l.lora_up.weight': { dtype: 'F16', shape: [20, 4], offsets: [0, 160] },
          'diffusion_model.l.lora_down.weight': { dtype: 'F16', shape: [4, 30], offsets: [160, 400] },
          'diffusion_model.l.alpha': { dtype: 'F16', shape: [], offsets: [400, 402] },
          'diffusion_model.n.diff': { dtype: 'F32', shape: [20], offsets: [402, 482] }
        },
        metadata,
        headerBytes: 10,
        fileBytes: 500,
        headerSha256: 'o'
      })
    },
    moveFile: async (from, toDir): Promise<MoveResult> => {
      f.moves.push({ from, toDir })
      await f.move.gate
      if (f.move.error) throw f.move.error
      const path = win32.join(toDir, win32.basename(from))
      return { path, sidecar: `${path}.recipe.json`, sourceKept: f.move.sourceKept }
    },
    writeText: async (p, text) => void f.written.set(p, text),
    unlinkFile: async (p) => void f.unlinked.push(p),
    removeDir: async (p) => void f.rmdirs.push(p),
    makeDir: async (p) => {
      if (f.dirExists) throw new Error(`EEXIST: ${p}`)
    },
    log: () => undefined,
    ...over
  })
  svc.on('job', (j: ExtractJob) => f.events.push(j))
  return Object.assign(f, { svc })
}

const settle = async (): Promise<void> => {
  for (let i = 0; i < 10; i++) await new Promise((r) => setTimeout(r, 0))
}
const finish = async (f: Fake): Promise<void> => {
  f.host.last.say(`RULZ_RESULT=${JSON.stringify(summary)}\n`)
  f.host.last.exit(0)
  await settle()
}
async function start(f: Fake): Promise<void> {
  await f.svc.start(recipe())
  await settle()
}

describe('before a run', () => {
  it('lists the model files of a kind, below its folder, with "/" separators', async () => {
    const f = setup()
    expect(await f.svc.models('checkpoint')).toEqual(['b.safetensors', 'sub/a.safetensors'])
    expect(await f.svc.models('diffusion')).toEqual(['base.safetensors', 'sub/tuned.safetensors'])
    await expect(f.svc.models('loras' as never)).rejects.toThrow('Choose checkpoints')
  })

  it('inspects without starting anything', async () => {
    const f = setup()
    const c = await f.svc.inspect(recipe())
    expect(c.problems).toEqual([])
    expect(c).toMatchObject({ layers: 1, diskFreeBytes: 999999999999, ramFreeBytes: 60000000 * 1024 })
    const bad = await f.svc.inspect(recipe({ a: '', b: '../../etc/x.safetensors' }))
    expect(bad.problems.join()).toMatch(/Choose model A.*Model B could not be read.*not a name inside/)
    expect(f.host.runs).toEqual([])
    expect(f.stagingCalls).toBe(0)
  })

  it('the free space is the smaller of the models folder and the folder the job writes to; unknown when neither is known', async () => {
    const f = setup()
    f.disk.set(tree.base, 7 * GIB)
    expect((await f.svc.inspect(recipe())).diskFreeBytes).toBe(7 * GIB)
    f.disk.delete(tree.base)
    expect((await f.svc.inspect(recipe())).diskFreeBytes).toBe(999999999999)
    f.disk.clear()
    expect((await f.svc.inspect(recipe())).diskFreeBytes).toBeNull()
    f.mem = null
    expect((await f.svc.inspect(recipe())).ramFreeBytes).toBeNull()
  })

  it.each([
    [{ rank: 0 }, 'from 1 to 512'],
    [{ rank: 513 }, 'from 1 to 512'],
    [{ outputName: ' ' }, 'a name'],
    [{ outputName: '***' }, 'usable'],
    [{ outputName: 'con' }, 'cannot be used as a file name on Windows'],
    [{ a: '' }, 'Choose model A'],
    [{ b: 'base.safetensors' }, 'same file'],
    [{ b: 'broken.safetensors' }, 'could not be read'],
    [{ kind: 'lora' as never }, 'Choose checkpoints']
  ])('refuses %j and can start again', async (over, text) => {
    const f = setup()
    await expect(f.svc.start(recipe(over))).rejects.toThrow(text)
    expect(f.host.runs).toEqual([])
    expect((await f.svc.start(recipe())).status).toBe('running')
  })

  it('refuses when the disk is full, and a second extract', async () => {
    const f = setup()
    f.disk.set(tree.base, 10)
    await expect(f.svc.start(recipe())).rejects.toThrow('Free some space')
    f.disk.clear()
    await f.svc.start(recipe())
    await expect(f.svc.start(recipe())).rejects.toThrow('already running')
  })
})

describe('a run', () => {
  it('computes, checks, moves and reports', async () => {
    const f = setup()
    const check = await f.svc.inspect(recipe())
    await start(f)
    const job = JSON.parse(f.written.get(win32.join(JOB, 'job.json')) as string)
    expect(job).toMatchObject({
      kind: 'diffusion',
      a: win32.join(MODELS, 'diffusion_models', 'base.safetensors'),
      b: win32.join(MODELS, 'diffusion_models', 'sub', 'tuned.safetensors'),
      rank: 4,
      out: OUT
    })
    const record = JSON.parse(job.metadata.rulz_model_merger)
    expect(record).toMatchObject({ app: 'RulZ Model Merger', appVersion: '9.9.9', kind: 'extract', jobId: 'job1', recipe: recipe() })
    expect(record.sourceHeaderSha256.b).toBe(`sha:${win32.join(MODELS, 'diffusion_models', 'sub', 'tuned.safetensors')}`)
    const python = f.written.get(win32.join(JOB, 'extract_lora.py')) as string
    expect(python).toContain('def extract(')
    expect(python).not.toContain('\r')

    // what the host runs: ComfyUI's Python, the script, the job file and the ComfyUI folder, on the CPU, under a memory limit
    const spec = f.host.last.spec
    expect(spec.helpersDir).toBe('C:\\app\\engine\\win')
    expect(spec.target).toEqual([pythonOf(tree.settings), win32.join(JOB, 'extract_lora.py'), win32.join(JOB, 'job.json'), tree.comfy])
    expect(spec.python).toBe(pythonOf(tree.settings))
    expect(spec.cwd).toBe(JOB)
    expect(spec.env?.CUDA_VISIBLE_DEVICES).toBe('-1')
    expect(spec.env?.PYTHONDONTWRITEBYTECODE).toBe('1')
    const need = check.ramNeededBytes as number
    expect(spec.memLimitBytes).toBe(Math.max(need, Math.min(Math.max(need * 1.5, need + 4 * GIB), 60000000 * 1024)))

    // a line split over two chunks, with ComfyUI's own output before it
    f.host.last.say('some log\nRULZ_PROG')
    f.host.last.say('RESS=0/2\r\nRULZ_PROGRESS=1/2\n')
    expect(f.svc.jobs()[0].progress).toEqual({ done: 1, total: 2 })
    await finish(f)

    const done = f.svc.jobs()[0]
    expect(done.status).toBe('done')
    expect(done.output).toEqual({
      wslPath: FINAL,
      loraName: 'extracted/my lora.safetensors',
      sizeBytes: 500,
      layers: 1,
      diffs: 1,
      unchanged: 2,
      unmatched: 1,
      unmatchedSample: ['x.weight'],
      kept: { overall: 0.9, min: 0.8, minLayer: 'l' },
      quantized: false,
      verify: { ok: true, message: 'Read back and complete: 1 layer and 1 small weight.' },
      sidecarPath: `${FINAL}.recipe.json`
    })
    expect(f.events.map((e) => e.status).filter((s, i, all) => s !== all[i - 1])).toEqual(['running', 'saving', 'done'])
    expect(JSON.parse(f.written.get(`${OUT}.recipe.json`) as string)).toEqual(record)
    expect(f.moves).toEqual([{ from: OUT, toDir: win32.join(LORAS, 'extracted') }])
    expect(f.unlinked).toEqual(ALL_FILES.slice(0, 2))
    expect(f.rmdirs).toEqual([JOB])
    expect((await f.svc.cancel('job1')).status).toBe('done')
    expect((await f.svc.start(recipe())).id).toBe('job2')
  })

  it('says when the original could not be deleted after the move', async () => {
    const f = setup()
    f.move.sourceKept = 'The original file could not be deleted (EBUSY).'
    await start(f)
    await finish(f)
    expect(f.svc.jobs()[0].output?.verify.message).toBe('Read back and complete: 1 layer and 1 small weight. The original file could not be deleted (EBUSY).')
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

  it("shows the script's own sentence", async () => {
    const f = setup()
    await start(f)
    f.host.last.say('RULZ_ERR=Nothing to extract: B has the same weights as A. Nothing was saved.\n')
    f.host.last.exit(3)
    await failed(f, 'Nothing to extract')
  })

  it.each([
    [3221225495, '', 'ran out of memory'], // 0xC0000017: no memory
    [3221225773, '', 'ran out of memory'], // 0xC000012D: the job's commit limit
    [1, 'Traceback\nMemoryError\n', 'ran out of memory'],
    [1, 'OSError: [WinError 1455] The paging file is too small for this operation to complete.\n', 'ran out of memory'],
    [1, 'Traceback\nImportError: no comfy\n', 'code 1): ImportError: no comfy'],
    [3221225477, '', 'code 3221225477'],
    [0, '', 'without a result']
  ])('explains exit code %s', async (code, err, text) => {
    const f = setup()
    await start(f)
    f.host.last.err(err)
    f.host.last.exit(code)
    await failed(f, text)
  })

  it('a result that does not parse, or comes with a failed exit, is an error', async () => {
    const f = setup()
    await start(f)
    f.host.last.say('RULZ_RESULT={"layers": 1}\n')
    f.host.last.exit(0)
    await failed(f, 'without a result')
    const g = setup()
    await start(g)
    g.host.last.say(`RULZ_RESULT=${JSON.stringify(summary)}\n`)
    g.host.last.exit(1)
    await failed(g, 'code 1')
  })

  it('a file that is not complete is not kept or moved', async () => {
    const f = setup()
    f.outHeader = (h) => {
      delete h.tensors['diffusion_model.l.alpha']
      return h
    }
    await start(f)
    await finish(f)
    await failed(f, 'not complete: the layer diffusion_model.l is incomplete')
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

  it.each([
    [new Error('The move failed.'), `The move failed. The extracted LoRA was kept at ${OUT}.`],
    [Object.assign(new Error('did not finish in time'), { name: 'MoveUnfinishedError' }), 'did not finish in time']
  ])('a failed move keeps the finished LoRA (%s)', async (error, text) => {
    const f = setup()
    f.move.error = error
    await start(f)
    await finish(f)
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
    expect(f.moves).toEqual([])
  }

  it('asks the host to stop its own process (Ctrl+C first) and removes its files after it ended', async () => {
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

  it('a process that only the later steps end is cancelled too; one that cannot be ended is reported as not confirmed', async () => {
    const f = setup()
    await start(f)
    f.host.last.onStop = (h) => {
      h.exit(1)
      return { exited: true, step: 'taskkill' }
    }
    await f.svc.cancel('job1')
    cancelled(f)

    const g = setup()
    await start(g)
    g.host.last.onStop = () => ({ exited: false, step: 'taskkill' })
    const c = await g.svc.cancel('job1')
    // Not called cancelled: nobody confirmed that the process ended.
    expect(c).toMatchObject({ status: 'error', error: expect.stringContaining('did not confirm'), output: null })
    expect(c.error).not.toMatch(/wsl/i)
    expect(g.host.last.stdinClosed).toBe(1)
    // The process may still be running and holding the job's files: none of them is deleted, and the message says where they are.
    expect(g.unlinked).toEqual([])
    expect(g.rmdirs).toEqual([])
    expect(c.error).toContain(`The job files were kept in ${JOB} because the process may still be running.`)
    // The next extract can start.
    await g.svc.start(recipe())
  })

  it('a cancel before the host named the process closes the job at once', async () => {
    const f = setup()
    f.host.holdName = true
    await f.svc.start(recipe())
    await settle()
    f.host.last.onStop = (h) => {
      h.closeStdin()
      h.failStart('The program ended before it started (exit code 5).', 5)
      return { exited: true, step: 'stdin-closed' }
    }
    expect((await f.svc.cancel('job1')).status).toBe('cancelled')
    expect(f.host.last.stdinClosed).toBe(1)
    cancelled(f)
  })

  it('never writes to or cleans a job folder that was there before', async () => {
    const f = setup()
    f.dirExists = true
    await f.svc.start(recipe())
    await settle()
    expect(f.svc.jobs()[0]).toMatchObject({ status: 'error', error: expect.stringContaining('EEXIST') })
    expect([f.written.size, f.unlinked, f.rmdirs, f.host.runs]).toEqual([0, [], [], []])
  })

  it('a cancel before the process starts never starts it', async () => {
    const f = setup()
    await f.svc.start(recipe())
    expect((await f.svc.cancel('job1')).status).toBe('cancelled')
    expect(f.host.runs).toEqual([])
    cancelled(f)
  })

  it('a cancel during the move is refused and the LoRA is saved, also on quit', async () => {
    const f = setup()
    let open!: () => void
    f.move.gate = new Promise((r) => (open = r))
    await start(f)
    await finish(f)
    expect(f.svc.jobs()[0].status).toBe('saving')
    await expect(f.svc.cancel('job1')).rejects.toThrow('can no longer be cancelled')
    const quit = f.svc.dispose()
    open()
    await quit
    expect(f.svc.jobs()[0].status).toBe('done')
    await expect(f.svc.cancel('nope')).rejects.toThrow('not known')
  })

  it('quit cancels a run, starts nothing new, and does not wait for ever', async () => {
    const f = setup()
    await start(f)
    await f.svc.dispose()
    cancelled(f)
    await expect(f.svc.start(recipe())).rejects.toThrow('closing')

    const g = setup()
    g.move.gate = new Promise(() => undefined)
    await start(g)
    await finish(g)
    await g.svc.dispose()
    expect(g.svc.jobs()[0].status).toBe('saving')
  })
})

describe('what the job queue relies on', () => {
  it('is still busy at the final event, refuses the next start with a BusyError, and is free a moment later', async () => {
    const f = setup()
    const busyAt: boolean[] = []
    f.svc.on('job', (j: ExtractJob) => {
      if (j.status === 'done') busyAt.push(f.svc.isBusy)
    })
    await start(f)
    await expect(f.svc.start(recipe())).rejects.toBeInstanceOf(BusyError)
    await finish(f)
    expect(f.svc.jobs()[0].status).toBe('done')
    expect(busyAt).toEqual([true])
    expect(f.svc.isBusy).toBe(false)
  })
})

describe('review fixes: leftovers, an unconfirmed stop, a recipe that stayed behind', () => {
  const ioError = (code: string): Error => Object.assign(new Error(code), { code })
  const only = (name: string, code: string) => async (p: string): Promise<void> => {
    if (p.endsWith(name)) throw ioError(code)
  }

  it('a job file that cannot be deleted is named in the error and logged; its folder is not tried', async () => {
    const log: string[] = []
    const unlinked: string[] = []
    const rmdirs: string[] = []
    const f = setup({
      log: (t) => log.push(t),
      unlinkFile: async (p) => {
        unlinked.push(p)
        await only('job.json', 'EBUSY')(p)
      },
      removeDir: async (p) => void rmdirs.push(p)
    })
    await start(f)
    f.host.last.say('RULZ_ERR=Nothing to extract: B has the same weights as A. Nothing was saved.\n')
    f.host.last.exit(3)
    await settle()
    const j = f.svc.jobs()[0]
    const left = win32.join(JOB, 'job.json')
    expect(j.status).toBe('error')
    expect(j.error).toBe(`Nothing to extract: B has the same weights as A. Nothing was saved. Could not remove a leftover file or folder of this job: ${left} (EBUSY). Delete it by hand.`)
    // every file is still tried, the folder is not (it cannot go while a file is in it)
    expect(unlinked).toEqual(ALL_FILES)
    expect(rmdirs).toEqual([])
    expect(log).toEqual([`Could not remove ${left} (EBUSY).`])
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
    f.host.last.say('RULZ_ERR=Nothing to extract: same.\n')
    f.host.last.exit(3)
    await settle()
    expect(f.svc.jobs()[0]).toMatchObject({ status: 'error', error: 'Nothing to extract: same.' })
    expect(log).toEqual([])
  })

  it('a finished extract whose folder could not be removed says so in the verify message', async () => {
    const f = setup({
      removeDir: async () => {
        throw ioError('ENOTEMPTY')
      }
    })
    await start(f)
    await finish(f)
    const j = f.svc.jobs()[0]
    expect(j.status).toBe('done')
    expect(j.error).toBeNull()
    expect(j.output?.verify.message).toBe(`Read back and complete: 1 layer and 1 small weight. Could not remove a leftover file or folder of this job: ${JOB} (ENOTEMPTY). Delete it by hand.`)
  })

  it('a cancelled extract whose file could not be deleted carries the sentence in its error', async () => {
    const f = setup({ unlinkFile: only('extract_lora.py', 'EPERM') })
    await start(f)
    f.host.last.onStop = (h) => {
      h.exit(1)
      return { exited: true, step: 'ctrl-c' }
    }
    const j = await f.svc.cancel('job1')
    expect(j.status).toBe('cancelled')
    expect(j.error).toContain(`${win32.join(JOB, 'extract_lora.py')} (EPERM)`)
  })

  it('a failed move keeps the finished LoRA and the folder: the folder is not removed, so nothing is called a leftover', async () => {
    const rmdirs: string[] = []
    const f = setup({ removeDir: async (p) => void rmdirs.push(p) })
    f.move.error = new Error('The move failed.')
    await start(f)
    await finish(f)
    const j = f.svc.jobs()[0]
    expect(j.error).toBe(`The move failed. The extracted LoRA was kept at ${OUT}.`)
    expect(rmdirs).toEqual([])
  })

  it('an extract whose process cannot be confirmed ended keeps its job files and names their folder', async () => {
    const f = setup()
    await start(f)
    f.host.last.onStop = () => ({ exited: false, step: 'taskkill' })
    const j = await f.svc.cancel('job1')
    expect(j.status).toBe('error')
    expect(j.error).toContain('did not confirm')
    expect(j.error).toContain(JOB)
    expect([f.unlinked, f.rmdirs]).toEqual([[], []])
  })

  it('says when the recipe file stayed behind after the move', async () => {
    const f = setup({
      moveFile: async (from, toDir): Promise<MoveResult> => ({
        path: win32.join(toDir, win32.basename(from)),
        sidecar: null,
        sourceKept: null,
        sidecarKept: `${from}.recipe.json`
      })
    })
    await start(f)
    await finish(f)
    const j = f.svc.jobs()[0]
    expect(j.status).toBe('done')
    expect(j.output?.sidecarPath).toBeNull()
    expect(j.output?.verify.message).toContain(`so it is still at ${OUT}.recipe.json.`)
  })
})
