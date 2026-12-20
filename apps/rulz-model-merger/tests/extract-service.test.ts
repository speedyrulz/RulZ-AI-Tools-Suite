import { EventEmitter } from 'node:events'
import type { ChildProcess } from 'node:child_process'
import { describe, expect, it } from 'vitest'
import { DEFAULT_EXTRACT_RECIPE, type ExtractJob, type ExtractRecipe } from '@shared/extract'
import { DEFAULT_SETTINGS } from '@shared/types'
import type { ExtractSummary } from '../src/main/extract/scripts'
import { ExtractService } from '../src/main/extract/service'
import type { SafetensorsHeader } from '../src/main/models/safetensors'
import type { WslRunner } from '../src/main/server/wsl'
import { BusyError } from '../src/main/queue/busy'

const MODELS = '/home/j/ComfyUI/models'
const JOB = '/home/j/.rulz/lora-merge/job1'
const OUT = `${JOB}/my lora.safetensors`
const FINAL = `${MODELS}/loras/extracted/my lora.safetensors`
const ALL_FILES = ['extract_lora.py', 'job.json', 'my lora.safetensors.partial', 'my lora.safetensors', 'my lora.safetensors.recipe.json'].map((f) => `U:${JOB}/${f}`)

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
  svc: ExtractService
  scripts: string[]
  spawned: string[]
  child: FakeChild
  events: ExtractJob[]
  written: Map<string, string>
  unlinked: string[]
  dirExists: boolean
  rmdirs: string[]
  /** What the process does when it gets a signal. */
  onSignal: (signal: string) => void
  move: { stdout: string; code: number | null; gate: Promise<void> }
  free: string
  spawnError: Error | null
  outHeader: (h: SafetensorsHeader) => SafetensorsHeader
}

function setup(): Fake {
  const f: Omit<Fake, 'svc'> = {
    scripts: [],
    spawned: [],
    child: new FakeChild(),
    events: [],
    written: new Map(),
    unlinked: [],
    dirExists: false,
    rmdirs: [],
    onSignal: () => undefined,
    move: { stdout: `RULZ_SIDECAR=${FINAL}.recipe.json\nRULZ_MOVED=${FINAL}\n`, code: 0, gate: Promise.resolve() },
    free: 'RULZ_AVAIL=999999999999\n',
    spawnError: null,
    outHeader: (h) => h
  }
  f.onSignal = () => void f.child.emit('close', 130)
  const wsl: WslRunner = {
    run: async (_d, script) => {
      f.scripts.push(script)
      const out = (stdout: string, code: number | null = 0): { code: number | null; stdout: string; stderr: string } => ({ code, stdout, stderr: '' })
      if (script.includes('RULZ_STAGING')) return out('RULZ_STAGING=/home/j/.rulz/lora-merge\n')
      if (script.includes('RULZ_AVAIL')) return out(f.free)
      if (script.includes('RULZ_MEM')) return out('RULZ_MEM=60000000\n')
      if (script.includes('RULZ_MODEL')) return out('RULZ_MODEL|b.safetensors\nRULZ_MODEL|sub/a.safetensors\n')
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
      if (f.spawnError) throw f.spawnError
      f.spawned.push(script)
      return f.child as unknown as ChildProcess
    }
  }
  let id = 0
  const svc = new ExtractService({
    wsl,
    settings: () => DEFAULT_SETTINGS.ownServer,
    appVersion: '9.9.9',
    killMs: 5,
    disposeWaitMs: 200,
    progressMs: 0,
    toUnc: (_d, p) => `U:${p}`,
    now: () => 1000 + id,
    newId: () => `job${++id}`,
    readHeader: async (p) => {
      if (p.includes('broken')) throw new Error('not a safetensors file')
      if (p !== `U:${OUT}`) return modelHeader(`sha:${p}`)
      const { metadata } = JSON.parse(f.written.get(`U:${JOB}/job.json`) as string) as { metadata: Record<string, string> }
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
    writeText: async (p, t) => void f.written.set(p, t),
    unlinkFile: async (p) => void f.unlinked.push(p),
    removeDir: async (p) => void f.rmdirs.push(p),
    makeDir: async (p) => {
      if (f.dirExists) throw new Error(`EEXIST: ${p}`)
    }
  })
  svc.on('job', (j: ExtractJob) => f.events.push(j))
  return Object.assign(f, { svc })
}

const settle = async (): Promise<void> => {
  for (let i = 0; i < 10; i++) await new Promise((r) => setTimeout(r, 0))
}
const finish = async (f: Fake): Promise<void> => {
  f.child.say(`RULZ_RESULT=${JSON.stringify(summary)}\n`)
  f.child.emit('close', 0)
  await settle()
}
async function start(f: Fake): Promise<void> {
  await f.svc.start(recipe())
  await settle()
  f.child.named()
}

describe('before a run', () => {
  it('lists models of a kind', async () => {
    const f = setup()
    expect(await f.svc.models('checkpoint')).toEqual(['b.safetensors', 'sub/a.safetensors'])
    expect(f.scripts.some((s) => s.includes(`${MODELS}/checkpoints`))).toBe(true)
    await expect(f.svc.models('loras' as never)).rejects.toThrow('Choose checkpoints')
  })

  it('inspects without starting anything', async () => {
    const f = setup()
    const c = await f.svc.inspect(recipe())
    expect(c.problems).toEqual([])
    expect(c).toMatchObject({ layers: 1, diskFreeBytes: 999999999999, ramFreeBytes: 60000000 * 1024 })
    const bad = await f.svc.inspect(recipe({ a: '', b: '../../etc/x.safetensors' }))
    expect(bad.problems.join()).toMatch(/Choose model A.*Model B could not be read.*not a name inside/)
    expect(f.spawned).toEqual([])
    expect(f.scripts.some((s) => s.includes('RULZ_STAGING'))).toBe(false)
  })

  it.each([
    [{ rank: 0 }, 'from 1 to 512'],
    [{ rank: 513 }, 'from 1 to 512'],
    [{ outputName: ' ' }, 'a name'],
    [{ outputName: '***' }, 'usable'],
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

  it('refuses when the disk is full, and a second extract', async () => {
    const f = setup()
    f.free = 'RULZ_AVAIL=999999999999\nRULZ_AVAIL=10\n'
    await expect(f.svc.start(recipe())).rejects.toThrow('Free some space')
    f.free = ''
    await f.svc.start(recipe())
    await expect(f.svc.start(recipe())).rejects.toThrow('already running')
  })
})

describe('a run', () => {
  it('computes, checks, moves and reports', async () => {
    const f = setup()
    await start(f)
    const job = JSON.parse(f.written.get(`U:${JOB}/job.json`) as string)
    expect(job).toMatchObject({
      kind: 'diffusion',
      a: `${MODELS}/diffusion_models/base.safetensors`,
      b: `${MODELS}/diffusion_models/sub/tuned.safetensors`,
      rank: 4,
      out: OUT
    })
    const record = JSON.parse(job.metadata.rulz_model_merger)
    expect(record).toMatchObject({ app: 'RulZ Model Merger', appVersion: '9.9.9', kind: 'extract', jobId: 'job1', recipe: recipe() })
    expect(record.sourceHeaderSha256.b).toBe(`sha:U:${MODELS}/diffusion_models/sub/tuned.safetensors`)
    const python = f.written.get(`U:${JOB}/extract_lora.py`) as string
    expect(python).toContain('def extract(')
    expect(python).not.toContain('\r')
    expect(f.spawned[0]).toContain(`'${JOB}/extract_lora.py' '${JOB}/job.json'`)

    // a line split over two chunks, with ComfyUI's own output before it
    f.child.say('some log\nRULZ_PROG')
    f.child.say('RESS=0/2\r\nRULZ_PROGRESS=1/2\n')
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
    expect(JSON.parse(f.written.get(`U:${OUT}.recipe.json`) as string)).toEqual(record)
    const move = f.scripts.find((s) => s.includes('mv -n')) as string
    expect(move).toContain(`SRC='${OUT}'`)
    expect(move).toContain(`DIR='${MODELS}/loras/extracted'`)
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
    expect(f.scripts.some((s) => s.includes('mv -n'))).toBe(false)
    expect((await f.svc.start(recipe())).status).toBe('running')
  }

  it("shows the script's own sentence", async () => {
    const f = setup()
    await start(f)
    f.child.say('RULZ_ERR=Nothing to extract: B has the same weights as A. Nothing was saved.\n')
    f.child.emit('close', 3)
    await failed(f, 'Nothing to extract')
  })

  it.each([
    [9, '', 'ran out of memory'],
    [137, '', 'ran out of memory'],
    [1, 'Traceback\nImportError: no comfy\n', 'code 1): ImportError: no comfy'],
    [0, '', 'without a result']
  ])('explains exit code %s', async (code, err, text) => {
    const f = setup()
    await start(f)
    f.child.stderr.emit('data', Buffer.from(err))
    f.child.emit('close', code)
    await failed(f, text)
  })

  it('a result that does not parse, or comes with a failed exit, is an error', async () => {
    const f = setup()
    await start(f)
    f.child.say('RULZ_RESULT={"layers": 1}\n')
    f.child.emit('close', 0)
    await failed(f, 'without a result')
    const g = setup()
    await start(g)
    g.child.say(`RULZ_RESULT=${JSON.stringify(summary)}\n`)
    g.child.emit('close', 1)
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

  it('WSL that does not start is an error', async () => {
    const f = setup()
    await f.svc.start(recipe())
    await settle()
    f.child.emit('error', new Error('ENOENT'))
    await failed(f, 'WSL could not be started: ENOENT')
    const g = setup()
    g.spawnError = new Error('no temp folder')
    await g.svc.start(recipe())
    await settle()
    expect(g.svc.jobs()[0]).toMatchObject({ status: 'error', error: 'no temp folder' })
  })

  it.each([
    ['RULZ_ERR=The move failed.\n', 0, `The move failed. The extracted LoRA was kept at ${OUT}.`],
    ['', null, 'did not finish in time']
  ])('a failed move keeps the finished LoRA (%j)', async (stdout, code, text) => {
    const f = setup()
    f.move.stdout = stdout
    f.move.code = code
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
    expect(f.scripts.some((s) => s.includes('mv -n'))).toBe(false)
  }

  it('stops only its own process and removes its files after it ended', async () => {
    const f = setup()
    await start(f)
    const seen: string[] = []
    f.onSignal = (s) => {
      seen.push(s)
      expect(f.unlinked).toEqual([])
      f.child.emit('close', 130)
    }
    expect((await f.svc.cancel('job1')).status).toBe('cancelled')
    expect(seen).toEqual(['INT'])
    cancelled(f)
    expect((await f.svc.start(recipe())).status).toBe('running')
  })

  it('kills a process that does not end, and gives up on one that cannot be reached', async () => {
    const f = setup()
    await start(f)
    const seen: string[] = []
    f.onSignal = (s) => {
      seen.push(s)
      if (s === 'KILL') f.child.emit('close', 137)
    }
    await f.svc.cancel('job1')
    expect(seen).toEqual(['INT', 'KILL'])
    cancelled(f)

    const g = setup()
    await start(g)
    g.onSignal = () => undefined
    const c = await g.svc.cancel('job1')
    expect(g.child.killed).toBe(1)
    // Not called cancelled: nobody confirmed that the process ended.
    expect(c).toMatchObject({ status: 'error', error: expect.stringContaining('did not confirm'), output: null })
    expect(g.unlinked).toEqual(ALL_FILES)
    // The next extract can start.
    await g.svc.start(recipe())
  })

  it('a cancel before the process is named waits for its name', async () => {
    const f = setup()
    await f.svc.start(recipe())
    await settle()
    const c = f.svc.cancel('job1')
    expect(f.scripts.some((s) => s.includes('kill -s'))).toBe(false)
    f.child.named()
    expect((await c).status).toBe('cancelled')
    cancelled(f)

    const g = setup()
    await g.svc.start(recipe())
    await settle()
    // Never named: whether it ended is not known, and the job says so.
    expect(await g.svc.cancel('job1')).toMatchObject({ status: 'error', error: expect.stringContaining('did not confirm') })
    expect(g.child.killed).toBe(1)

    const h = setup()
    await h.svc.start(recipe())
    await settle()
    h.child.say('RULZ_START=777\n') // the pid line was lost
    expect((await h.svc.cancel('job1')).error).toContain('did not confirm')
  })

  it('never writes to or cleans a job folder that was there before', async () => {
    const f = setup()
    f.dirExists = true
    await f.svc.start(recipe())
    await settle()
    expect(f.svc.jobs()[0]).toMatchObject({ status: 'error', error: expect.stringContaining('EEXIST') })
    expect([f.written.size, f.unlinked, f.rmdirs, f.spawned]).toEqual([0, [], [], []])
  })

  it('a cancel before the process starts never starts it', async () => {
    const f = setup()
    await f.svc.start(recipe())
    expect((await f.svc.cancel('job1')).status).toBe('cancelled')
    expect(f.spawned).toEqual([])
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
