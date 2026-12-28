// Basalt models in InstanceManager: starting `basalt serve`, waiting until it says that the model is loaded, its own words
// for failures, memory planning beside llama.cpp models, and cleaning up. The servers are small HTTP servers in this
// process, `--gpu-plan` is answered here, and no nvidia-smi, tasklist or taskkill runs.
import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs'
import { rm } from 'node:fs/promises'
import { createServer, type Server } from 'node:http'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { AdapterEntry, BasaltLoad, InstanceErrorEvent, LoadConfig, LoadedInstance, MemoryEstimate, ModelEntry } from '@shared/types'
import { BasaltPlanner } from '../src/main/basalt/planner'
import type { BasaltLaunch } from '../src/main/basalt/runtime'
import type { EngineService } from '../src/main/engine/engine'
import { InstanceManager, LoadNeedsUnloadError, type InstanceManagerDeps } from '../src/main/engine/instances'
import { basaltHealth } from '../src/main/engine/progress'
import { parseTasklistPids } from '../src/main/engine/process'
import { freeForFit } from '../src/main/models/estimate'

const sync = vi.hoisted(() => ({ answer: null as null | ((exe: string, args: string[]) => string) }))
vi.mock('node:child_process', async (importOriginal) => {
  const real = await importOriginal<typeof import('node:child_process')>()
  const spawnSync = (...a: unknown[]): unknown =>
    sync.answer ? { stdout: sync.answer(a[0] as string, a[1] as string[]) } : (real.spawnSync as (...x: unknown[]) => unknown)(...a)
  return { ...real, spawnSync }
})
vi.setConfig({ testTimeout: 30_000 })

const G = 1024 ** 3
const CARD = 16 * G
/** What a planned Basalt model needs on its card besides experts, without its KV cache. */
const DENSE = 3 * G
const PER_TOKEN = 32 * 1024
const RESERVE = G / 2

type Health = { code: number; body: unknown }
const LOADED: Health = { code: 200, body: { status: 'ok', loaded: true, loading: false, percent: null } }
const loading = (percent: number | null): Health => ({ code: 503, body: { status: 'loading', loaded: false, loading: true, percent } })

/** A server process: an HTTP server on the port it was given, with the memory it takes on GPU 1. */
class FakeProc extends EventEmitter {
  stdout = new EventEmitter()
  stderr = new EventEmitter()
  dead = false
  readonly server: Server
  constructor(
    readonly name: string,
    readonly pid: number,
    readonly args: string[],
    readonly holds: number,
    health: () => Health,
    readonly onGone: () => void
  ) {
    super()
    this.server = createServer((req, res) => {
      const { code, body } =
        req.url === '/health' ? health() : req.url === '/props' ? { code: 200, body: { default_generation_settings: { n_ctx: 8192 }, modalities: { vision: true } } } : { code: 404, body: {} }
      res.writeHead(code, { 'Content-Type': 'application/json' }).end(JSON.stringify(body))
    })
    this.server.listen(Number(args[args.indexOf('--port') + 1]), '127.0.0.1')
  }
  exit(code: number): void {
    if (this.dead) return
    this.dead = true
    this.server.close()
    this.server.closeAllConnections()
    this.onGone()
    this.emit('exit', code)
  }
}

interface RigOptions {
  free?: number
  /** What the health of a Basalt model says; loaded at once when left out. */
  health?: () => Health
  /** GPU memory a llama.cpp model needs, by id. */
  needs?: Record<string, number>
  unloadPrevious?: boolean
  config?: Partial<Omit<LoadConfig, 'basalt'>> & { basalt?: Partial<BasaltLoad> }
  launch?: () => Promise<BasaltLaunch>
  /** Basalt cannot say what a model needs. */
  noPlan?: boolean
  maxContext?: number
  deps?: Partial<InstanceManagerDeps>
}

const LAUNCH: BasaltLaunch = {
  exe: join('basalt', 'bin', 'basalt.exe'),
  dir: 'basalt',
  version: '0.11.0',
  env: { PATH: 'cublas' },
  flags: new Set(['model', 'alias', 'host', 'port', 'gpu', 'max-context', 'kv', 'health-loading', 'fit-max-tokens', 'more-samplers', 'gbnf-grammar', 'totals-file', 'gpu-plan', 'plan-reclaim-mib', 'spec']),
  gpus: [
    { index: 0, name: '4060 Ti', arch: '8.9', vramMiB: 16384, main: false },
    { index: 1, name: '5060 Ti', arch: '12.0', vramMiB: 16384, main: true }
  ]
}

let dir: string
let rigs: Rig[]

class Rig {
  readonly events: string[] = []
  readonly errors: InstanceErrorEvent[] = []
  readonly changes: LoadedInstance[][] = []
  readonly procs = new Map<string, FakeProc>()
  readonly spawned: { exe: string; args: string[]; cwd: string; env: NodeJS.ProcessEnv }[] = []
  readonly plans: string[][] = []
  free: number
  /** Memory of an ended server that the card still shows as used, for this many readings. */
  lag = 0
  private late = 0
  private pid = 100
  readonly mgr: InstanceManager
  readonly planner: BasaltPlanner

  constructor(readonly o: RigOptions = {}) {
    this.free = o.free ?? CARD
    this.planner = new BasaltPlanner({
      launch: o.launch ?? (async () => LAUNCH),
      run: async (_exe, args) => {
        this.plans.push(args)
        return { code: 0, stdout: JSON.stringify(o.noPlan ? { memory: null, memory_reason: 'no dry run' } : this.plan(args)), lines: [], error: null, timedOut: false }
      }
    })
    const gpus = (): { index: number; name: string; freeBytes: number; totalBytes: number }[] => [
      { index: 0, name: '4060 Ti', freeBytes: CARD, totalBytes: CARD },
      { index: 1, name: '5060 Ti', freeBytes: this.free, totalBytes: CARD }
    ]
    const llamaEstimate = (id: string, free: number): MemoryEstimate => {
      const bytes = o.needs?.[id] ?? G
      const perGpu = [{ index: 1, name: '5060 Ti', share: 1, bytes, freeBytes: free, totalBytes: CARD }]
      return { weightsBytes: bytes, kvBytes: 0, overheadBytes: 0, gpuBytes: bytes, totalBytes: bytes, contextLength: null, freeVramBytes: free, freeRamBytes: 64 * G, verdict: 'fits', perGpu, cpuExpertBytes: 0, adapterBytes: 0 }
    }
    this.mgr = new InstanceManager({
      engine: {
        resolveExe: async () => {
          this.events.push('resolve llama-server')
          return 'llama-server.exe'
        }
      } as unknown as EngineService,
      basalt: this.planner,
      getModel: (id) => this.model(id),
      draftFor: () => undefined,
      getDefaults: () => ({ ...DEFAULT_LOAD_CONFIG, contextLength: 8192, ...o.config, basalt: { ...DEFAULT_LOAD_CONFIG.basalt, ...o.config?.basalt } }),
      unloadPreviousOnLoad: () => !!o.unloadPrevious,
      estimate: (m, cfg) => (m.engine ? this.planner.estimate(m, cfg, { vramBytes: this.free, ramBytes: 64 * G, gpus: gpus() }) : llamaEstimate(m.id, this.free)),
      fitEstimate: (m, cfg, freed) => {
        const free = freeForFit(gpus(), 64 * G, cfg, this.mgr.list(), freed)
        return m.engine ? this.planner.estimate(m, cfg, free) : llamaEstimate(m.id, free.gpus![1].freeBytes)
      },
      refreshHardware: async () => true,
      vramSettleMs: 1,
      loadSettleMs: 5000,
      pidFile: join(dir, 'pids.json'),
      onChange: (list) => this.changes.push(list),
      onError: (e) => this.errors.push(e),
      spawnServer: (exe, args, where) => {
        const name = args[args.indexOf('--alias') + 1]
        const basalt = exe === LAUNCH.exe
        this.events.push(`spawn ${name}`)
        this.spawned.push({ exe, args, ...where })
        const holds = basalt ? Math.min(this.free, 14 * G) : (o.needs?.[name] ?? G)
        this.free -= holds
        const proc = new FakeProc(name, this.pid++, args, holds, basalt && o.health ? o.health : () => LOADED, () => {
          if (this.lag) this.late += holds
          else this.free += holds
        })
        this.procs.set(name, proc)
        return proc as unknown as ChildProcess
      },
      killProcess: (proc) => {
        const p = proc as unknown as FakeProc
        this.events.push(`kill ${p.name}`)
        setTimeout(() => p.exit(1), 2)
      },
      sendBreak: async () => {
        this.events.push('break')
        return true
      },
      unloadWaitMs: [500, 500],
      ...o.deps
    })
    rigs.push(this)
  }

  model(id: string): ModelEntry {
    const base = { id, name: id, folder: '', path: join('models', id), files: [], sizeBytes: 20 * G, modifiedAt: 0 }
    if (!id.startsWith('basalt')) return { ...base, info: null }
    return {
      ...base,
      engine: 'basalt',
      basalt: { expertBytes: 16 * G, visionBytes: 0, drafterBytes: 0, drafters: [], vision: false, parts: 1 },
      info: { architecture: 'qwen4exp', contextLength: this.o.maxContext ?? 262144, expertCount: 256, expertUsedCount: 8 } as ModelEntry['info']
    }
  }

  /** What Basalt would answer: the card as it is, or an empty one with --plan-reclaim-mib. */
  private plan(args: string[]): unknown {
    if (!args.includes('--plan-reclaim-mib') && this.lag && !--this.lag) {
      this.free += this.late
      this.late = 0
    }
    const free = args.includes('--plan-reclaim-mib') ? CARD : this.free
    const context = Number(args[args.indexOf('--max-context') + 1])
    const kv = context * PER_TOKEN
    const room = free - RESERVE - DENSE - kv
    const starts = Math.max(0, Math.floor((free - RESERVE - DENSE - G / 2) / PER_TOKEN / 1024) * 1024)
    return {
      memory: {
        kv: 'int8',
        context,
        verdict: room < G / 2 ? 'no' : 'ram',
        why: room < G / 2 ? 'too little free VRAM for the KV cache' : '',
        experts: { bytes: 16 * G },
        cards: [{ device: 0, visible: 1, role: 'main', free, total: CARD, reserve: RESERVE, weights: DENSE, kv: { bytes: kv, per_token: PER_TOKEN, full: kv }, workspace: 0, runtime: 0, vision: 0, experts: { bytes: Math.max(0, room) } }],
        host: { total: 17 * G, expert_bytes: 16 * G },
        largest_context: { int8: { starts } }
      }
    }
  }
}

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-basalt-'))
  rigs = []
})
afterEach(async () => {
  for (const r of rigs) for (const p of r.procs.values()) p.exit(0)
  sync.answer = null
  vi.unstubAllGlobals()
  await new Promise((r) => setTimeout(r, 5))
  // Not the sync form: a file the manager is still writing can only be finished between two tries.
  await rm(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 })
})

const argOf = (args: string[], flag: string): string | undefined => (args.includes(flag) ? args[args.indexOf(flag) + 1] : undefined)

describe('starting a Basalt model', () => {
  it('starts basalt serve in its own folder and environment, without asking llama.cpp for anything', async () => {
    const rig = new Rig()
    const info = await rig.mgr.load('basalt-a', null)
    expect(rig.events).toEqual(['spawn basalt-a'])
    expect(rig.spawned[0]).toMatchObject({ exe: LAUNCH.exe, cwd: 'basalt', env: LAUNCH.env })
    expect(rig.spawned[0].args.slice(0, 3)).toEqual(['serve', '--model', join('models', 'basalt-a')])
    expect(argOf(rig.spawned[0].args, '--gpu')).toBe('1')
    expect(info).toMatchObject({ status: 'ready', engine: 'basalt', progress: 1, contextLength: 8192, hasVision: true, adapters: [], estimate: { basalt: { source: 'plan' } } })
    expect(info.estimate!.perGpu.map((g) => g.index)).toEqual([1])
    expect(rig.mgr.getLog(info.instanceId)[0]).toMatch(/^\$ basalt serve --model /)
    expect(rig.mgr.getLog(info.instanceId).join('\n')).not.toContain('llama')
    await vi.waitFor(() => expect(JSON.parse(readFileSync(join(dir, 'pids.json'), 'utf8'))).toEqual([100]))
  })

  it('is ready only when the model is loaded, and the bar follows what the server says', async () => {
    let state: Health = { code: 503, body: { status: 'starting', startup: { state: 'starting', total: 1, checked: 0, failed: [] } } }
    const rig = new Rig({ health: () => state })
    let done = false
    const load = rig.mgr.load('basalt-a', null).then((i) => {
      done = true
      return i
    })
    const at = (stage: string, progress: number) => vi.waitFor(() => expect(rig.mgr.list()[0]).toMatchObject({ status: 'loading', stage, progress: expect.closeTo(progress) }), 5000)
    await at('Checking the model', 0.04)
    // Its log has no say in the bar, whatever is in it.
    rig.procs.get('basalt-a')!.stdout.emit('data', '[server] ready    http://127.0.0.1\nserver is listening\n....................\n')
    state = loading(null)
    await at('Reading model', 0.06)
    state = loading(50)
    await at('Loading weights', 0.48)
    // It never goes back.
    state = loading(10)
    const emitted = rig.changes.length
    await new Promise((r) => setTimeout(r, 600))
    expect(rig.mgr.list()[0].progress).toBeCloseTo(0.48)
    expect(rig.changes.length).toBe(emitted)
    state = loading(100)
    await at('Preparing the GPU', 0.92)
    // A 200 without the model is not ready either.
    state = { code: 200, body: { status: 'ok', loaded: false, loading: false } }
    await new Promise((r) => setTimeout(r, 600))
    expect(done).toBe(false)
    state = LOADED
    expect(await load).toMatchObject({ status: 'ready', stage: 'Ready', progress: 1 })
  })

  it('an open context is the longest that starts, or the whole one of the model', async () => {
    // 16 GB - 0.5 reserve - 3 dense - 0.5 experts = 12 GB of KV cache.
    const starts = (12 * G) / PER_TOKEN
    const rig = new Rig({ config: { contextLength: null }, maxContext: 1_000_000 })
    const info = await rig.mgr.load('basalt-a', null)
    const context = Number(argOf(rig.spawned[0].args, '--max-context'))
    expect(context).toBeLessThan(starts)
    expect(context).toBeGreaterThan(starts * 0.9)
    // The settings stay as they were saved, so that the same load finds this instance again.
    expect(info.config.contextLength).toBeNull()
    expect(info.estimate!.contextLength).toBe(context)

    const small = new Rig({ config: { contextLength: null }, maxContext: 32768 })
    await small.mgr.load('basalt-a', null)
    expect(argOf(small.spawned[0].args, '--max-context')).toBe('32768')
    const unknown = new Rig({ config: { contextLength: null }, noPlan: true })
    expect((await unknown.mgr.load('basalt-a', null)).estimate).toMatchObject({ verdict: 'unknown', perGpu: [] })
    expect(argOf(unknown.spawned[0].args, '--max-context')).toBe('65536')
  })
})

describe('a Basalt load that cannot work', () => {
  it('unloads nothing when Basalt is not installed or the settings are refused', async () => {
    const missing = new Rig({ unloadPrevious: true, launch: () => Promise.reject(new Error('Basalt is not installed. Install it in Settings.')) })
    await missing.mgr.load('llama', null)
    await expect(missing.mgr.load('basalt-a', null)).rejects.toThrow('Basalt is not installed. Install it in Settings.')
    const card = new Rig({ unloadPrevious: true, config: { basalt: { gpu: 0 } } })
    await card.mgr.load('llama', null)
    await expect(card.mgr.load('basalt-a', null)).rejects.toThrow(/cannot be the main GPU/)
    const adapter = { id: 'tone', name: 'Tone', path: join('loras', 'tone.gguf') } as AdapterEntry
    const tuned = new Rig({ unloadPrevious: true, config: { adapters: [{ id: 'tone', scale: 1 }] }, deps: { getAdapter: () => adapter } })
    await tuned.mgr.load('llama', null)
    await expect(tuned.mgr.load('basalt-a', null)).rejects.toThrow('Basalt 0.11.0 cannot load LoRA adapters.')
    for (const rig of [missing, card, tuned]) {
      expect(rig.events).toEqual(['resolve llama-server', 'spawn llama'])
      expect(rig.mgr.list()).toMatchObject([{ modelId: 'llama', status: 'ready' }])
    }
  })

  it('stops before the start when Basalt says it does not fit, with its reason', async () => {
    const rig = new Rig({ free: 3 * G })
    await expect(rig.mgr.load('basalt-a', null)).rejects.toThrow(/basalt-a was not loaded, because it does not fit into memory: too little free VRAM for the KV cache\nThere is not enough free GPU memory/)
    expect(rig.events).toEqual([])
    expect(rig.mgr.list()).toEqual([])
    expect(rig.plans).toHaveLength(1)
  })

  it('asks again while the memory of the unloaded model is not back yet', async () => {
    const rig = new Rig({ unloadPrevious: true, needs: { llama: 15 * G } })
    await rig.mgr.load('llama', null)
    rig.lag = 2
    expect((await rig.mgr.load('basalt-a', null)).status).toBe('ready')
    expect(rig.events).toEqual(['resolve llama-server', 'spawn llama', 'kill llama', 'spawn basalt-a'])
    expect(rig.plans).toHaveLength(2)
  })

  it('a start that ends gives the reason in its log, and never speaks of llama-server', async () => {
    const rig = new Rig({ health: () => loading(20) })
    const load = rig.mgr.load('basalt-a', null)
    load.catch(() => undefined)
    await vi.waitFor(() => expect(rig.procs.size).toBe(1))
    const proc = rig.procs.get('basalt-a')!
    proc.stdout.emit('data', '[server] error: basalt-a did not load: out of device memory: 9.1 GiB free\n[server] engine log: engine.log\n')
    proc.exit(1)
    const said = await load.catch((e: Error) => e.message)
    expect(said).toMatch(/^Basalt could not load basalt-a: out of device memory: 9.1 GiB free\nThere is not enough free GPU memory/)
    expect(said).not.toMatch(/llama/i)
    expect(rig.errors).toEqual([])
  })

  it('an unload while it loads cancels it by a kill', async () => {
    const rig = new Rig({ health: () => loading(20) })
    const load = rig.mgr.load('basalt-a', null)
    load.catch(() => undefined)
    await vi.waitFor(() => expect(rig.mgr.list()).toHaveLength(1))
    await rig.mgr.unload(rig.mgr.list()[0].instanceId)
    await expect(load).rejects.toThrow(/cancelled/i)
    expect(rig.events).toEqual(['spawn basalt-a', 'kill basalt-a'])
    expect(rig.mgr.list()).toEqual([])
  })
})

describe('a running Basalt model', () => {
  it('that stops by itself is reported as Basalt; an unload is a kill and says nothing', async () => {
    const rig = new Rig()
    await rig.mgr.load('basalt-a', null)
    rig.procs.get('basalt-a')!.exit(3)
    expect(rig.errors).toMatchObject([{ modelName: 'basalt-a', error: 'Basalt stopped unexpectedly (exit code 3).' }])
    const again = await rig.mgr.load('basalt-a', null)
    await rig.mgr.unload(again.instanceId)
    expect(rig.errors).toHaveLength(1)
    expect(rig.events).toEqual(['spawn basalt-a', 'spawn basalt-a', 'kill basalt-a'])
  })

  it('does not hold up an update of llama.cpp', async () => {
    const rig = new Rig({ free: 64 * G })
    await rig.mgr.load('basalt-a', null)
    expect(rig.mgr.localActivity()).toEqual([])
    const queued = rig.mgr.load('basalt-b', null)
    expect(rig.mgr.localActivity()).toEqual([])
    await queued
    await rig.mgr.load('llama', null)
    expect(rig.mgr.localActivity()).toEqual(['llama'])
  })

  it('left behind by a crash is ended at the next start, and only what the app started', async () => {
    const calls: string[] = []
    const table: Record<string, string> = { 'basalt.exe': '"basalt.exe","11","Console","1","9 K"\r\n"basalt.exe","99","Console","1","9 K"\r\n', 'llama-server.exe': '"llama-server.exe","12","Console","1","9 K"\r\n' }
    sync.answer = (exe, args) => {
      calls.push([exe, ...args].join(' '))
      return exe === 'tasklist' ? (table[args[1].split(' ').at(-1)!] ?? '') : ''
    }
    vi.stubGlobal('process', Object.create(process, { platform: { value: 'win32' } }))
    // 11 and 12 are left from the last run, 13 now belongs to another program, and 99 is the user's own Basalt.
    writeFileSync(join(dir, 'pids.json'), '[11, 12, 13]')
    await new Rig().mgr.cleanupOrphans()
    expect(calls.filter((c) => c.startsWith('taskkill'))).toEqual(['taskkill /pid 11 /T /F', 'taskkill /pid 12 /T /F'])
    expect(JSON.parse(readFileSync(join(dir, 'pids.json'), 'utf8'))).toEqual([])
    expect([...parseTasklistPids(table['basalt.exe'], 'basalt')]).toEqual([11, 99])
    expect(parseTasklistPids(table['basalt.exe']).size).toBe(0)
  })
})

describe('making room, with both engines', () => {
  it('a Basalt model that would not fit beside an idle llama.cpp model asks for it, and loads once it is gone', async () => {
    const rig = new Rig({ needs: { llama: 14 * G }, config: { contextLength: 32768, gpuLayers: 0 } })
    await rig.mgr.load('llama', null)
    const asked = await rig.mgr.load('basalt-a', null, undefined, undefined, { autoUnload: 'ask' }).catch((e: unknown) => e)
    expect(asked).toBeInstanceOf(LoadNeedsUnloadError)
    expect((asked as LoadNeedsUnloadError).plan.unload).toMatchObject([{ modelId: 'llama', freesBytes: 14 * G }])
    expect(rig.mgr.list()).toHaveLength(1)
    expect((await rig.mgr.load('basalt-a', null, undefined, undefined, { autoUnload: 'auto' })).status).toBe('ready')
    expect(rig.mgr.list().map((i) => i.modelId)).toEqual(['basalt-a'])
  })

  it('one whose base fits unloads nothing: its experts go to RAM', async () => {
    const rig = new Rig({ needs: { llama: 8 * G } })
    await rig.mgr.load('llama', null)
    const info = await rig.mgr.load('basalt-a', null, undefined, undefined, { autoUnload: 'auto' })
    expect(rig.mgr.list()).toHaveLength(2)
    expect(info.estimate).toMatchObject({ verdict: 'partial' })
    expect(rig.events).not.toContain('kill llama')
  })

  it('an idle Basalt model makes room for a llama.cpp one', async () => {
    const rig = new Rig({ needs: { llama: 10 * G } })
    const basalt = await rig.mgr.load('basalt-a', null)
    // What it is expected to give back is what it was given.
    expect(basalt.estimate!.perGpu[0].bytes).toBeGreaterThan(14 * G)
    expect(basalt.estimate!.perGpu[0].bytes).toBeLessThanOrEqual(CARD * 0.95)
    await rig.mgr.load('llama', null, undefined, undefined, { autoUnload: 'auto' })
    expect(rig.mgr.list().map((i) => i.modelId)).toEqual(['llama'])
    expect(rig.events).toEqual(['spawn basalt-a', 'kill basalt-a', 'resolve llama-server', 'spawn llama'])
  })
})

describe('basaltHealth', () => {
  it('reads only what it knows', () => {
    expect(basaltHealth(LOADED.body)).toEqual({ loaded: true, progress: null })
    for (const body of [null, 'x', {}, { status: 'ok', loaded: 'yes' }, { error: { message: 'the server is starting' } }]) expect(basaltHealth(body)).toEqual({ loaded: false, progress: null })
    expect(basaltHealth(loading(250).body).progress).toEqual({ progress: 0.92, stage: 'Preparing the GPU' })
    expect(basaltHealth({ loading: true, percent: 'x' }).progress).toEqual({ progress: 0.06, stage: 'Reading model' })
  })
})
