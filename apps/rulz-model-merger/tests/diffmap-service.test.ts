import { EventEmitter } from 'node:events'
import type { ChildProcess } from 'node:child_process'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import type { DiffJob, DiffLayer, DiffRecipe, DiffSummary } from '../src/shared/diffmap'
import { DEFAULT_EXTRACT_RECIPE } from '../src/shared/extract'
import { DEFAULT_SETTINGS } from '../src/shared/types'
import { DiffService, type FileStat } from '../src/main/diffmap/service'
import { checkDiff } from '../src/main/diffmap/check'
import { describeModelFile } from '../src/main/merge/inspect'
import { DiffStore } from '../src/main/diffmap/store'
import { ExtractService } from '../src/main/extract/service'
import type { SafetensorsHeader } from '../src/main/models/safetensors'
import type { WslRunner } from '../src/main/server/wsl'

const MODELS = '/home/j/ComfyUI/models'
const JOB = '/home/j/.rulz/lora-merge/job1'
const FILES = ['diff_models.py', 'extract_lora.py', 'job.json'].map((f) => `U:${JOB}/${f}`)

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

interface Fake {
  svc: DiffService
  scripts: string[]
  spawned: string[]
  child: FakeChild
  events: DiffJob[]
  written: Map<string, string>
  unlinked: string[]
  rmdirs: string[]
  stats: Map<string, FileStat>
  signals: string[]
  onSignal: (signal: string) => void
  free: string
  otherRunning: boolean
  store: DiffStore
  /** While set, the stat of a file waits for it. */
  gate: Promise<void> | null
  /** Called when the store is asked to write. */
  onWrite: () => void
}

let dir = ''
beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), 'diffmap-service-'))
})
afterEach(async () => {
  await rm(dir, { recursive: true, force: true })
})

function setup(): Fake {
  const f: Omit<Fake, 'svc'> = {
    scripts: [],
    spawned: [],
    child: new FakeChild(),
    events: [],
    written: new Map(),
    unlinked: [],
    rmdirs: [],
    stats: new Map(),
    signals: [],
    onSignal: () => undefined,
    free: 'RULZ_MEM=60000000\n',
    otherRunning: false,
    store: new DiffStore(dir),
    gate: null,
    onWrite: () => undefined
  }
  f.onSignal = () => void f.child.emit('close', 130)
  const wsl: WslRunner = {
    run: async (_d, script) => {
      f.scripts.push(script)
      const out = (stdout: string, code: number | null = 0): { code: number | null; stdout: string; stderr: string } => ({ code, stdout, stderr: '' })
      if (script.includes('RULZ_STAGING')) return out('RULZ_STAGING=/home/j/.rulz/lora-merge\n')
      if (script.includes('RULZ_MEM')) return out(f.free)
      const kill = /kill -s (\w+) 4242/.exec(script)
      if (kill) {
        expect(script).toContain("'777'")
        f.signals.push(kill[1])
        f.onSignal(kill[1])
        return out('RULZ_SENT\n')
      }
      return out(`${MODELS}\n`)
    },
    spawn: (_d, script) => {
      f.spawned.push(script)
      return f.child as unknown as ChildProcess
    }
  }
  let id = 0
  const svc = new DiffService({
    wsl,
    settings: () => DEFAULT_SETTINGS.ownServer,
    appVersion: '9.9.9',
    results: f.store,
    otherRunning: () => f.otherRunning,
    killMs: 5,
    disposeWaitMs: 200,
    progressMs: 0,
    toUnc: (_d, p) => `U:${p}`,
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
    makeDir: async () => undefined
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
  f.child.say('RULZ_PROGRESS=0/2\n')
  list.forEach((l, i) => f.child.say(`RULZ_LAYER=${JSON.stringify(l)}\nRULZ_PROGRESS=${i + 1}/2\n`))
}
const finish = async (f: Fake, s: DiffSummary = summary, code = 0): Promise<void> => {
  f.child.say(`RULZ_RESULT=${JSON.stringify(s)}\n`)
  f.child.emit('close', code)
  await settle()
}
async function start(f: Fake): Promise<void> {
  await f.svc.start(recipe())
  await settle()
  f.child.named()
}
const a = `${MODELS}/diffusion_models/base.safetensors`
const b = `${MODELS}/diffusion_models/sub/tuned.safetensors`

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
    expect(f.spawned).toEqual([])
    expect(f.scripts.some((s) => s.includes('RULZ_STAGING'))).toBe(false)
  })

  it.each([
    [{ a: '' }, 'Choose model A'],
    [{ b: 'base.safetensors' }, 'same file'],
    [{ b: 'broken.safetensors' }, 'could not be read'],
    [{ kind: 'lora' as never }, 'Choose checkpoints']
  ])('refuses %j and can start again', async (over, text) => {
    const f = setup()
    await expect(f.svc.start(recipe(over))).rejects.toThrow(text)
    expect(f.spawned).toEqual([])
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
    const ex = new ExtractService({ wsl: { run: async () => ({ code: 0, stdout: '', stderr: '' }), spawn: () => f.child as unknown as ChildProcess }, settings: () => DEFAULT_SETTINGS.ownServer, appVersion: '9', otherRunning: () => f.svc.isBusy })
    await f.svc.start(recipe())
    await expect(ex.start({ ...DEFAULT_EXTRACT_RECIPE, a: 'a', b: 'b', outputName: 'x' })).rejects.toThrow('A comparison is running')
  })

  it('refuses when the memory is not enough', async () => {
    const f = setup()
    f.free = 'RULZ_MEM=1\n'
    await expect(f.svc.start(recipe())).rejects.toThrow('of memory')
  })
})

describe('a run', () => {
  it('computes, keeps the result and cleans up only its own files', async () => {
    const f = setup()
    await start(f)
    const job = JSON.parse(f.written.get(`U:${JOB}/job.json`) as string)
    expect(job).toEqual({ kind: 'diffusion', a, b })
    expect(f.written.get(`U:${JOB}/diff_models.py`)).toContain('def compare(')
    expect(f.written.get(`U:${JOB}/extract_lora.py`)).toContain('def open_models(')
    for (const p of ['diff_models.py', 'extract_lora.py']) expect(f.written.get(`U:${JOB}/${p}`)).not.toContain('\r')
    expect(f.spawned[0]).toContain(`'${JOB}/diff_models.py' '${JOB}/job.json'`)
    expect(f.spawned[0]).toContain('CUDA_VISIBLE_DEVICES=-1')

    // a line split over two chunks, with ComfyUI's own output before it
    f.child.say('some log\nRULZ_PROG')
    f.child.say('RESS=0/2\r\n')
    f.child.say(`RULZ_LAYER=${JSON.stringify(layers[0])}\nRULZ_PROGRESS=1/2\n`)
    expect(f.svc.state()?.progress).toEqual({ done: 1, total: 2 })
    f.child.say(`RULZ_LAYER=${JSON.stringify(layers[1])}\nRULZ_PROGRESS=2/2\n`)
    await finish(f)

    const done = f.svc.state() as DiffJob
    expect(done).toMatchObject({ status: 'done', error: null, note: null, recipe: recipe() })
    expect(done.result).toEqual({ summary, layers })
    expect(f.events.map((e) => e.status).filter((s, i, all) => s !== all[i - 1])).toEqual(['running', 'done'])
    expect(f.unlinked).toEqual(FILES)
    expect(f.rmdirs).toEqual([`U:${JOB}`])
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
    f.stats.set(`U:${b}`, { size: 1258, mtimeMs: 5001 })
    expect((await f.svc.inspect(recipe())).stored).toBeNull()
    f.stats.set(`U:${b}`, { size: 1259, mtimeMs: 5000 })
    expect((await f.svc.inspect(recipe())).stored).toBeNull()
    f.stats.delete(`U:${b}`)
    expect((await f.svc.inspect(recipe())).stored).not.toBeNull()
    // a file that is gone is not shown as current either
    expect((await f.svc.inspect(recipe({ b: 'broken.safetensors' }))).stored).toBeNull()
  })

  it('a file that changed during the run ends with an error and stores nothing', async () => {
    const f = setup()
    await start(f)
    emitLayers(f)
    f.stats.set(`U:${a}`, { size: 1258, mtimeMs: 6000 })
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
    f.stats.set(`U:${b}`, { size: 1258, mtimeMs: 5001 })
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
    f.child.say(`RULZ_RESULT=${JSON.stringify(summary)}\n`)
    f.child.emit('close', 0)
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
    expect(f.rmdirs).toEqual([`U:${JOB}`])
    expect((await f.svc.start(recipe())).status).toBe('running')
  }

  it("shows the script's own sentence", async () => {
    const f = setup()
    await start(f)
    f.child.say('RULZ_ERR=The layer l.weight of model B holds values that are not numbers (NaN or infinity).\n')
    f.child.emit('close', 3)
    await failed(f, 'l.weight of model B')
  })

  it.each([
    [9, '', 'ran out of memory'],
    [137, '', 'ran out of memory'],
    [1, 'Traceback\nImportError: no comfy\n', 'code 1): ImportError: no comfy'],
    [0, '', 'without a complete result']
  ])('explains exit code %s', async (code, err, text) => {
    const f = setup()
    await start(f)
    f.child.stderr.emit('data', Buffer.from(err))
    f.child.emit('close', code)
    await failed(f, text)
  })

  it('a missing layer, a layer that does not parse or a bad summary is an error', async () => {
    const f = setup()
    await start(f)
    f.child.say(`RULZ_LAYER=${JSON.stringify(layers[0])}\n`)
    await finish(f)
    await failed(f, 'without a complete result')
    const g = setup()
    await start(g)
    g.child.say(`RULZ_LAYER={"n":"x"}\nRULZ_LAYER=${JSON.stringify(layers[0])}\nRULZ_LAYER=${JSON.stringify(layers[1])}\n`)
    await finish(g)
    await failed(g, 'without a complete result')
    const h = setup()
    await start(h)
    emitLayers(h)
    h.child.say('RULZ_RESULT={"layers":2}\n')
    h.child.emit('close', 0)
    await failed(h, 'without a complete result')
  })

  it('a result with a failed exit is an error', async () => {
    const f = setup()
    await start(f)
    emitLayers(f)
    await finish(f, summary, 1)
    await failed(f, 'code 1')
  })

  it('WSL that cannot be started is an error', async () => {
    const f = setup()
    await start(f)
    f.child.emit('error', new Error('spawn failed'))
    await failed(f, 'WSL could not be started: spawn failed')
  })
})

describe('cancel', () => {
  it('sends INT to this process by pid and start time, and removes its files', async () => {
    const f = setup()
    await start(f)
    emitLayers(f)
    const done = f.svc.cancel('job1')
    expect((await done).status).toBe('cancelled')
    expect(f.signals).toEqual(['INT'])
    expect(f.unlinked).toEqual(FILES)
    expect(f.rmdirs).toEqual([`U:${JOB}`])
    expect((await f.svc.inspect(recipe())).stored).toBeNull()
    expect((await f.svc.start(recipe())).status).toBe('running')
  })

  it('kills a process that ignores INT', async () => {
    const f = setup()
    f.onSignal = (s) => {
      if (s === 'KILL') f.child.emit('close', 137)
    }
    await start(f)
    expect((await f.svc.cancel('job1')).status).toBe('cancelled')
    expect(f.signals).toEqual(['INT', 'KILL'])
  })

  it('cancelled before the process is named: stopped when the start line comes', async () => {
    const f = setup()
    await f.svc.start(recipe())
    await settle()
    const done = f.svc.cancel('job1')
    expect(f.signals).toEqual([])
    f.child.named()
    expect((await done).status).toBe('cancelled')
    expect(f.signals).toEqual(['INT'])
  })

  it('says so when the process cannot be reached, and gives up waiting', async () => {
    const f = setup()
    f.onSignal = () => undefined
    await start(f)
    const j = await f.svc.cancel('job1')
    expect(j.status).toBe('error')
    expect(j.error).toMatch(/did not confirm/)
    expect(f.child.killed).toBe(1)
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
