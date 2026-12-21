import { win32 } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import type { DiffJob, DiffLayer, DiffRecipe, DiffSummary } from '../src/shared/diffmap'
import { DEFAULT_EXTRACT_RECIPE } from '../src/shared/extract'
import { DiffService, type DiffServiceDeps, type FileStat } from '../src/main/diffmap/service'
import { checkDiff } from '../src/main/diffmap/check'
import { describeModelFile } from '../src/main/merge/inspect'
import { DiffStore } from '../src/main/diffmap/store'
import { ExtractService } from '../src/main/extract/service'
import type { SafetensorsHeader } from '../src/main/models/safetensors'
import { pythonOf } from '../src/main/server/launch'
import { CTRL_C_EXIT, FakeHostFactory } from './fixtures/fakeHosted'
import { makeModelsTree } from './fixtures/modelsTree'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'

// One real folder tree for the whole file; the services only read it (the staging is faked).
const tree = makeModelsTree(['diffusion_models/base.safetensors', 'diffusion_models/sub/tuned.safetensors', 'checkpoints/b.safetensors'])
afterAll(() => tree.cleanup())
const MODELS = tree.models
const JOB = win32.join(tree.staging, 'job1')
const FILES = ['diff_models.py', 'extract_lora.py', 'job.json'].map((f) => win32.join(JOB, f))

const recipe = (over: Partial<DiffRecipe> = {}): DiffRecipe => ({ kind: 'diffusion', a: 'base.safetensors', b: 'sub/tuned.safetensors', ...over })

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

const layer = (n: string, over: Partial<DiffLayer> = {}): DiffLayer => ({ n, s: [20, 30], d2: 2, a2: 100, b2: 101, ab: 99, f2: 0.5, ...over })
const layers = [layer('l.weight'), layer('n.weight', { s: [20], d2: 0 })]
const summary: DiffSummary = { layers: 2, unchanged: 1, unmatched: 1, unmatchedSample: ['x.weight'], quantized: false, tables: 0, bothInt8: false }

interface Fake {
  svc: DiffService
  host: FakeHostFactory
  events: DiffJob[]
  written: Map<string, string>
  unlinked: string[]
  rmdirs: string[]
  stats: Map<string, FileStat>
  free: number | null
  otherRunning: boolean
  store: DiffStore
  /** While set, the stat of a file waits for it. */
  gate: Promise<void> | null
  /** Called when the store is asked to write. */
  onWrite: () => void
}

const cleanups: string[] = []
function storeDir(): string {
  const d = mkdtempSync(win32.join(tmpdir(), 'diffmap-service-'))
  cleanups.push(d)
  return d
}
afterAll(() => {
  for (const d of cleanups) rmSync(d, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

function setup(over: Partial<DiffServiceDeps> = {}): Fake {
  const f: Omit<Fake, 'svc'> = {
    host: new FakeHostFactory(),
    events: [],
    written: new Map(),
    unlinked: [],
    rmdirs: [],
    stats: new Map(),
    free: 60000000 * 1024,
    otherRunning: false,
    store: new DiffStore(storeDir()),
    gate: null,
    onWrite: () => undefined
  }
  let id = 0
  const svc = new DiffService({
    settings: () => tree.settings,
    appVersion: '9.9.9',
    helpersDir: 'C:\\app\\engine\\win',
    start: f.host.start,
    stagingDir: async () => tree.staging,
    freeMemory: () => f.free,
    results: f.store,
    otherRunning: () => f.otherRunning,
    killMs: 5,
    disposeWaitMs: 200,
    progressMs: 0,
    now: () => 1000 + id,
    newId: () => `job${++id}`,
    readHeader: async (p) => {
      if (p.includes('broken')) throw new Error('not a safetensors file')
      return modelHeader(`sha`)
    },
    statFile: async (p) => {
      if (f.gate) await f.gate
      return f.stats.get(p) ?? { size: 1258, mtimeMs: 5000 }
    },
    writeText: async (p, t) => void f.written.set(p, t),
    unlinkFile: async (p) => void f.unlinked.push(p),
    removeDir: async (p) => void f.rmdirs.push(p),
    makeDir: async () => undefined,
    log: () => undefined,
    ...over
  })
  const write = f.store.write.bind(f.store)
  f.store.write = async (...args) => {
    f.onWrite()
    return write(...args)
  }
  svc.on('job', (j: DiffJob) => f.events.push(j))
  return Object.assign(f, { svc })
}

const settle = async (): Promise<void> => {
  for (let i = 0; i < 10; i++) await new Promise((r) => setTimeout(r, 0))
}
const emitLayers = (f: Fake, list: DiffLayer[] = layers): void => {
  f.host.last.say('RULZ_PROGRESS=0/2\n')
  list.forEach((l, i) => f.host.last.say(`RULZ_LAYER=${JSON.stringify(l)}\nRULZ_PROGRESS=${i + 1}/2\n`))
}
const finish = async (f: Fake, s: DiffSummary = summary, code = 0): Promise<void> => {
  f.host.last.say(`RULZ_RESULT=${JSON.stringify(s)}\n`)
  f.host.last.exit(code)
  await settle()
}
async function start(f: Fake): Promise<void> {
  await f.svc.start(recipe())
  await settle()
}
const a = win32.join(MODELS, 'diffusion_models', 'base.safetensors')
const b = win32.join(MODELS, 'diffusion_models', 'sub', 'tuned.safetensors')

describe('before a run', () => {
  it('inspects without starting anything, and says there is no kept result', async () => {
    const f = setup()
    const r = await f.svc.inspect(recipe())
    expect(r.check.problems).toEqual([])
    expect(r.check).toMatchObject({ layers: 2, ramFreeBytes: 60000000 * 1024 })
    expect(r.stored).toBeNull()
    const bad = await f.svc.inspect(recipe({ a: '', b: '../../etc/x.safetensors' }))
    expect(bad.check.problems.join()).toMatch(/Choose model A.*Model B could not be read.*not a name inside/)
    await expect(f.svc.inspect(recipe({ kind: 'lora' as never }))).rejects.toThrow('Choose checkpoints')
    expect(f.host.runs).toEqual([])
  })

  it.each([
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

  it('refuses a second comparison, and one while an extract runs', async () => {
    const f = setup()
    f.otherRunning = true
    await expect(f.svc.start(recipe())).rejects.toThrow('An extract is running')
    f.otherRunning = false
    await f.svc.start(recipe())
    await expect(f.svc.start(recipe())).rejects.toThrow('already running')
    expect(f.svc.isBusy).toBe(true)
  })

  it('an extract does not start while a comparison runs', async () => {
    const f = setup()
    const ex = new ExtractService({ settings: () => tree.settings, appVersion: '9', helpersDir: 'C:\\h', start: f.host.start, otherRunning: () => f.svc.isBusy })
    await f.svc.start(recipe())
    await expect(ex.start({ ...DEFAULT_EXTRACT_RECIPE, a: 'a', b: 'b', outputName: 'x' })).rejects.toThrow('A comparison is running')
  })

  it('refuses when the memory is not enough', async () => {
    const f = setup()
    f.free = 1
    await expect(f.svc.start(recipe())).rejects.toThrow('of memory')
  })
})

describe('a run', () => {
  it('computes, keeps the result and cleans up only its own files', async () => {
    const f = setup()
    await start(f)
    const job = JSON.parse(f.written.get(win32.join(JOB, 'job.json')) as string)
    expect(job).toEqual({ kind: 'diffusion', a, b })
    expect(f.written.get(win32.join(JOB, 'diff_models.py'))).toContain('def compare(')
    expect(f.written.get(win32.join(JOB, 'extract_lora.py'))).toContain('def open_models(')
    for (const p of ['diff_models.py', 'extract_lora.py']) expect(f.written.get(win32.join(JOB, p))).not.toContain('\r')
    // what the host runs: ComfyUI's Python and the script, on the CPU, in the job folder, under a memory limit
    const spec = f.host.last.spec
    expect(spec.helpersDir).toBe('C:\\app\\engine\\win')
    expect(spec.target).toEqual([pythonOf(tree.settings), win32.join(JOB, 'diff_models.py'), win32.join(JOB, 'job.json'), tree.comfy])
    expect(spec.cwd).toBe(JOB)
    expect(spec.env?.CUDA_VISIBLE_DEVICES).toBe('-1')
    expect(spec.memLimitBytes).toBeGreaterThan(0)

    // a line split over two chunks, with ComfyUI's own output before it
    f.host.last.say('some log\nRULZ_PROG')
    f.host.last.say('RESS=0/2\r\n')
    f.host.last.say(`RULZ_LAYER=${JSON.stringify(layers[0])}\nRULZ_PROGRESS=1/2\n`)
    expect(f.svc.state()?.progress).toEqual({ done: 1, total: 2 })
    f.host.last.say(`RULZ_LAYER=${JSON.stringify(layers[1])}\nRULZ_PROGRESS=2/2\n`)
    await finish(f)

    const done = f.svc.state() as DiffJob
    expect(done).toMatchObject({ status: 'done', error: null, note: null, recipe: recipe() })
    expect(done.result).toEqual({ summary, layers })
    expect(f.events.map((e) => e.status).filter((s, i, all) => s !== all[i - 1])).toEqual(['running', 'done'])
    expect(f.unlinked).toEqual(FILES)
    expect(f.rmdirs).toEqual([JOB])
    // kept: the inspect for the same files shows it at once
    const again = await f.svc.inspect(recipe())
    expect(again.stored?.result).toEqual({ summary, layers })
    expect((await f.svc.cancel('job1')).status).toBe('done')
    expect((await f.svc.start(recipe())).id).toBe('job2')
  })

  it('a kept result is not current when a file changed (same headers, other mtime or size)', async () => {
    const f = setup()
    await start(f)
    emitLayers(f)
    await finish(f)
    expect((await f.svc.inspect(recipe())).stored).not.toBeNull()
    f.stats.set(b, { size: 1258, mtimeMs: 5001 })
    expect((await f.svc.inspect(recipe())).stored).toBeNull()
    f.stats.set(b, { size: 1259, mtimeMs: 5000 })
    expect((await f.svc.inspect(recipe())).stored).toBeNull()
    f.stats.delete(b)
    expect((await f.svc.inspect(recipe())).stored).not.toBeNull()
    // a file that is gone is not shown as current either
    expect((await f.svc.inspect(recipe({ b: 'broken.safetensors' }))).stored).toBeNull()
  })

  it('a file that changed during the run ends with an error and stores nothing', async () => {
    const f = setup()
    await start(f)
    emitLayers(f)
    f.stats.set(a, { size: 1258, mtimeMs: 6000 })
    await finish(f)
    const j = f.svc.state() as DiffJob
    expect(j.status).toBe('error')
    expect(j.error).toMatch(/changed while it was being compared/)
    expect(j.result).toBeNull()
    f.stats.clear()
    expect((await f.svc.inspect(recipe())).stored).toBeNull()
    expect(f.unlinked).toEqual(FILES)
  })

  it('identical models are a valid result', async () => {
    const f = setup()
    await start(f)
    const same = layers.map((l) => ({ ...l, d2: 0, b2: l.a2, ab: l.a2 }))
    emitLayers(f, same)
    await finish(f, { ...summary, unchanged: 2, unmatched: 0, unmatchedSample: [] })
    expect(f.svc.state()?.status).toBe('done')
  })

  it('the job and the inspection carry the same identity key, which changes with the files', async () => {
    const f = setup()
    const before = await f.svc.inspect(recipe())
    expect(before.key).toEqual(expect.any(String))
    await start(f)
    expect((f.svc.state() as DiffJob).key).toBe(before.key)
    emitLayers(f)
    await finish(f)
    expect((await f.svc.inspect(recipe())).key).toBe(before.key)
    f.stats.set(b, { size: 1258, mtimeMs: 5001 })
    expect((await f.svc.inspect(recipe())).key).not.toBe(before.key)
    expect((await f.svc.inspect(recipe({ b: 'broken.safetensors' }))).key).toBeNull()
  })

  it('a cancel during the final stats ends as cancelled and stores nothing', async () => {
    const f = setup()
    let writes = 0
    f.onWrite = () => writes++
    await start(f)
    emitLayers(f)
    let open!: () => void
    f.gate = new Promise<void>((r) => (open = r))
    f.host.last.say(`RULZ_RESULT=${JSON.stringify(summary)}\n`)
    f.host.last.exit(0)
    await settle() // the run now waits for the stat
    const cancelled = f.svc.cancel('job1')
    open()
    const j = await cancelled
    expect(j.status).toBe('cancelled')
    expect(j.result).toBeNull()
    expect(writes).toBe(0)
    f.gate = null
    expect((await f.svc.inspect(recipe())).stored).toBeNull()
    expect(f.unlinked).toEqual(FILES)
  })

  it('a cancel once the write has begun lets it finish as done', async () => {
    const f = setup()
    await start(f)
    emitLayers(f)
    let cancelled: Promise<DiffJob> | null = null
    f.onWrite = () => {
      cancelled = f.svc.cancel('job1')
    }
    await finish(f)
    const j = await (cancelled as unknown as Promise<DiffJob>)
    expect(j.status).toBe('done')
    expect((await f.svc.inspect(recipe())).stored).not.toBeNull()
  })

  it('counts the weights both headers have, without the quantization side tensors', () => {
    const t = (shape: number[], dtype = 'BF16') => ({ dtype, shape, offsets: [0, 0] as [number, number] })
    const header = (tensors: SafetensorsHeader['tensors']): SafetensorsHeader => ({ tensors, metadata: {}, headerBytes: 1, fileBytes: 1, headerSha256: 'x' })
    const src = (h: SafetensorsHeader) => ({ info: describeModelFile('m', h), header: h })
    const quant = header({
      'l1.weight': t([4, 4], 'I8'),
      'l1.weight_scale': t([4, 1], 'F32'),
      'l1.comfy_quant': t([8], 'U8'),
      'l1.input_scale': t([1], 'F32'),
      'l2.weight': t([4, 4], 'I8'),
      'l2.scale_weight': t([1], 'F32'),
      'n.weight': t([4]),
      'only_a.weight': t([2, 2]),
      'bias': t([4])
    })
    const plain = header({ 'l1.weight': t([4, 4]), 'l2.weight': t([4, 4]), 'n.weight': t([4]), bias: t([4]), 'only_b.weight': t([2, 2]) })
    const c = checkDiff({ kind: 'diffusion', a: src(quant), b: src(plain), ramFreeBytes: null })
    // l1, l2, n, bias: the matrices and the vectors, no scale, input_scale or comfy_quant entry
    expect(c.layers).toBe(4)
    expect(checkDiff({ kind: 'diffusion', a: src(quant), b: null, ramFreeBytes: null }).layers).toBeNull()
  })

  it('a result that could not be kept is still shown, with a reason', async () => {
    const f = setup()
    f.store.write = async () => {
      throw new Error('disk full')
    }
    await start(f)
    emitLayers(f)
    await finish(f)
    const j = f.svc.state() as DiffJob
    expect(j.status).toBe('done')
    expect(j.result).not.toBeNull()
    expect(j.note).toMatch(/could not be kept for later: disk full/)
  })

  const failed = async (f: Fake, text: string): Promise<void> => {
    await settle()
    const j = f.svc.state() as DiffJob
    expect(j.status).toBe('error')
    expect(j.error).toContain(text)
    expect(j.result).toBeNull()
    expect(f.unlinked).toEqual(FILES)
    expect(f.rmdirs).toEqual([JOB])
    expect((await f.svc.start(recipe())).status).toBe('running')
  }

  it("shows the script's own sentence", async () => {
    const f = setup()
    await start(f)
    f.host.last.say('RULZ_ERR=The layer l.weight of model B holds values that are not numbers (NaN or infinity).\n')
    f.host.last.exit(3)
    await failed(f, 'l.weight of model B')
  })

  it.each([
    [3221225495, '', 'ran out of memory'], // 0xC0000017: no memory
    [3221225773, '', 'ran out of memory'], // 0xC000012D: the job's commit limit
    [1, 'Traceback\nMemoryError\n', 'ran out of memory'],
    [1, 'OSError: [WinError 1455] The paging file is too small for this operation to complete.\n', 'ran out of memory'],
    [1, 'Traceback\nImportError: no comfy\n', 'code 1): ImportError: no comfy'],
    [0, '', 'without a complete result']
  ])('explains exit code %s', async (code, err, text) => {
    const f = setup()
    await start(f)
    f.host.last.err(err)
    f.host.last.exit(code)
    await failed(f, text)
  })

  it('a missing layer, a layer that does not parse or a bad summary is an error', async () => {
    const f = setup()
    await start(f)
    f.host.last.say(`RULZ_LAYER=${JSON.stringify(layers[0])}\n`)
    await finish(f)
    await failed(f, 'without a complete result')
    const g = setup()
    await start(g)
    g.host.last.say(`RULZ_LAYER={"n":"x"}\nRULZ_LAYER=${JSON.stringify(layers[0])}\nRULZ_LAYER=${JSON.stringify(layers[1])}\n`)
    await finish(g)
    await failed(g, 'without a complete result')
    const h = setup()
    await start(h)
    emitLayers(h)
    h.host.last.say('RULZ_RESULT={"layers":2}\n')
    h.host.last.exit(0)
    await failed(h, 'without a complete result')
  })

  it('a result with a failed exit is an error', async () => {
    const f = setup()
    await start(f)
    emitLayers(f)
    await finish(f, summary, 1)
    await failed(f, 'code 1')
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
    expect(g.svc.state()).toMatchObject({ status: 'error', error: 'The program could not be started: spawn EACCES' })
  })
})

describe('cancel', () => {
  it('asks the host to stop its own process (Ctrl+C first) and removes its files after it ended', async () => {
    const f = setup()
    await start(f)
    emitLayers(f)
    f.host.last.onStop = (h) => {
      expect(f.unlinked).toEqual([])
      h.exit(CTRL_C_EXIT)
      return { exited: true, step: 'ctrl-c' }
    }
    expect((await f.svc.cancel('job1')).status).toBe('cancelled')
    expect(f.host.last.stops).toEqual([{ ctrlCTimeoutMs: 5, closeTimeoutMs: 5, killTimeoutMs: 5 }])
    expect(f.unlinked).toEqual(FILES)
    expect(f.rmdirs).toEqual([JOB])
    expect((await f.svc.inspect(recipe())).stored).toBeNull()
    expect((await f.svc.start(recipe())).status).toBe('running')
  })

  it('a process that only the later steps end is cancelled too', async () => {
    const f = setup()
    await start(f)
    f.host.last.onStop = (h) => {
      h.exit(1)
      return { exited: true, step: 'taskkill' }
    }
    expect((await f.svc.cancel('job1')).status).toBe('cancelled')
  })

  it('cancelled before the host named the process: the job is closed at once', async () => {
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
    expect(f.unlinked).toEqual(FILES)
  })

  it('says so when the process cannot be ended, and gives up waiting', async () => {
    const f = setup()
    await start(f)
    f.host.last.onStop = () => ({ exited: false, step: 'taskkill' })
    const j = await f.svc.cancel('job1')
    expect(j.status).toBe('error')
    expect(j.error).toMatch(/did not confirm/)
    expect(j.error).not.toMatch(/wsl/i)
    expect(f.host.last.stdinClosed).toBe(1)
    // The process may still be running and holding the job's files: none of them is deleted, and the message says where they are.
    expect([f.unlinked, f.rmdirs]).toEqual([[], []])
    expect(j.error).toContain(`The job files were kept in ${JOB} because the process may still be running.`)
  })

  it('does not know another id; dispose cancels a running one and refuses new ones', async () => {
    const f = setup()
    await expect(f.svc.cancel('nope')).rejects.toThrow('not known')
    await start(f)
    await f.svc.dispose()
    expect(f.svc.state()?.status).toBe('cancelled')
    await expect(f.svc.start(recipe())).rejects.toThrow('closing')
  })
})

describe('review fixes: leftovers and an unconfirmed stop', () => {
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
    f.host.last.say('RULZ_ERR=Not enough memory.\n')
    f.host.last.exit(3)
    await settle()
    const j = f.svc.state() as DiffJob
    const left = win32.join(JOB, 'job.json')
    expect(j.status).toBe('error')
    expect(j.error).toBe(`Not enough memory. Could not remove a leftover file or folder of this job: ${left} (EBUSY). Delete it by hand.`)
    expect(unlinked).toEqual(FILES)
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
    f.host.last.say('RULZ_ERR=Not enough memory.\n')
    f.host.last.exit(3)
    await settle()
    expect(f.svc.state()).toMatchObject({ status: 'error', error: 'Not enough memory.' })
    expect(log).toEqual([])
  })

  it('a finished comparison keeps its result and says in its note which file or folder could not be removed', async () => {
    const f = setup({
      removeDir: async () => {
        throw ioError('ENOTEMPTY')
      }
    })
    await start(f)
    emitLayers(f)
    await finish(f)
    const j = f.svc.state() as DiffJob
    expect(j.status).toBe('done')
    expect(j.error).toBeNull()
    expect(j.result).toEqual({ summary, layers })
    expect(j.note).toBe(`Could not remove a leftover file or folder of this job: ${JOB} (ENOTEMPTY). Delete it by hand.`)
  })

  it('a cancelled comparison whose file could not be deleted carries the sentence in its error', async () => {
    const f = setup({
      unlinkFile: async (p) => {
        if (p.endsWith('diff_models.py')) throw ioError('EPERM')
      }
    })
    await start(f)
    f.host.last.onStop = (h) => {
      h.exit(1)
      return { exited: true, step: 'ctrl-c' }
    }
    const j = await f.svc.cancel('job1')
    expect(j.status).toBe('cancelled')
    expect(j.error).toContain(`${win32.join(JOB, 'diff_models.py')} (EPERM)`)
  })
})
