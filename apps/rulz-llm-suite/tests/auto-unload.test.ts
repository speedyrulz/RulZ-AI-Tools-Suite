// VRAM-aware auto-unload (docs/feature-plan-2026-12.md, feature 8): when a load on this PC would not fit on its GPUs, the
// least recently used idle models that make it fit are offered ('ask'), unloaded ('auto' or a confirmed set), or the load
// goes as before. Fake llama-server processes, a fake nvidia-smi (a free-bytes table per GPU) and a fake estimate.
import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_LOAD_CONFIG, DEFAULT_SETTINGS } from '@shared/defaults'
import type { ApiServerSettings, LoadConfig, MemoryEstimate, ModelEntry } from '@shared/types'
import type { CloudGateway } from '../src/main/cloud/contract'
import type { EngineService } from '../src/main/engine/engine'
import { InstanceManager, LoadNeedsUnloadError, type InstanceManagerDeps } from '../src/main/engine/instances'
import { adjustFree, fitsPerGpu, freeForFit, pickUnloadSet } from '../src/main/models/estimate'
import { HardwareMonitor } from '../src/main/engine/hardware'
import { ApiServer } from '../src/main/server/apiServer'
import { parseSettings } from '../src/main/settings/schema'

// nvidia-smi for the HardwareMonitor tests; everything else goes to the real execFile.
const smi = vi.hoisted(() => ({ answer: null as null | ((cb: (err: Error | null, stdout: string) => void) => void), runs: 0 }))
vi.mock('node:child_process', async (importOriginal) => {
  const real = await importOriginal<typeof import('node:child_process')>()
  const execFile = (...args: unknown[]) => {
    if (args[0] === 'nvidia-smi' && smi.answer) {
      smi.runs++
      smi.answer(args[args.length - 1] as (err: Error | null, stdout: string) => void)
      return undefined
    }
    return (real.execFile as (...a: unknown[]) => unknown)(...args)
  }
  return { ...real, execFile }
})

const G = 1024 ** 3
type Need = { index: number; bytes: number }[]

const entry = (id: string): ModelEntry =>
  ({ id, name: id, folder: '', path: `C:\\LLM\\${id}.gguf`, files: [`C:\\LLM\\${id}.gguf`], sizeBytes: 1e9, info: null, modifiedAt: 0, ...(id.startsWith('cloud') ? { cloud: true } : {}) }) as ModelEntry

class FakeServer extends EventEmitter {
  stdout = new EventEmitter()
  stderr = new EventEmitter()
  constructor(readonly name: string) {
    super()
  }
}

const realFetch = globalThis.fetch
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))

interface RigOptions {
  needs: Record<string, Need>
  free: Record<number, number>
  configs?: Record<string, Partial<LoadConfig>>
  unloadPrevious?: boolean
  /** Models whose loaded instance has no memory estimate. */
  noEstimate?: string[]
  deps?: Partial<InstanceManagerDeps>
}

let current: Rig | null = null

class Rig {
  events: string[] = []
  refreshes = 0
  fitCalls = 0
  /** Memory of a killed server is not given back (a driver that holds on to it). */
  leak = false
  /** nvidia-smi shows a server's memory as soon as it is spawned (off = it lags behind). */
  deductOnSpawn = true
  /** Models whose /health stays 503, so they stay 'loading'. */
  holdHealth = new Set<string>()
  /** nvidia-smi fails every time (the reading stays the old one). */
  smiDown = false
  /** The next this many nvidia-smi reads fail. */
  failReads = 0
  /** How long a killed server takes to exit (its memory shows until then). */
  exitDelayMs = 2
  /** Models whose server cannot be stopped (the kill throws). */
  failKill = new Set<string>()
  /** Runs at every nvidia-smi read, before it answers. */
  onRefresh: (() => void) | null = null
  /** Runs at every fit estimate. */
  onFit: (() => void) | null = null
  mgr: InstanceManager

  constructor(readonly o: RigOptions) {
    const estimateOf = (id: string, freeOn: (gpu: number) => number): MemoryEstimate => {
      const perGpu = (o.needs[id] ?? []).map((n) => ({ index: n.index, name: `GPU ${n.index}`, share: 1, bytes: n.bytes, freeBytes: freeOn(n.index), totalBytes: 24 * G }))
      const gpuBytes = perGpu.reduce((s, g) => s + g.bytes, 0)
      return {
        weightsBytes: gpuBytes,
        kvBytes: null,
        overheadBytes: 0,
        gpuBytes,
        totalBytes: gpuBytes,
        contextLength: null,
        freeVramBytes: perGpu.reduce((s, g) => s + g.freeBytes, 0),
        freeRamBytes: 64 * G,
        verdict: perGpu.every((g) => g.bytes <= g.freeBytes * 0.95) ? 'fits' : 'tight',
        perGpu,
        cpuExpertBytes: 0,
        adapterBytes: 0
      } as MemoryEstimate
    }
    this.mgr = new InstanceManager({
      engine: { resolveExe: async () => 'C:\\llama\\llama-server.exe' } as unknown as EngineService,
      getModel: (id) => entry(id),
      draftFor: () => undefined,
      getDefaults: (id) => ({ ...DEFAULT_LOAD_CONFIG, ...(o.configs?.[id] ?? {}) }),
      unloadPreviousOnLoad: () => !!o.unloadPrevious,
      estimate: (model) => (model.cloud || o.noEstimate?.includes(model.id) ? null : estimateOf(model.id, (g) => o.free[g] ?? 0)),
      // As main's fitEstimate: the reading, adjusted by the app's own helper (freed and stopping instances given back).
      fitEstimate: (model, cfg, freed) => {
        this.fitCalls++
        this.onFit?.()
        const read = Object.keys(o.free).map((k) => ({ index: Number(k), name: `GPU ${k}`, freeBytes: Math.max(0, o.free[Number(k)]), totalBytes: 24 * G }))
        const local = this.mgr.list().filter((i) => !i.host && !i.cloud)
        const free = freeForFit(read, 64 * G, cfg, local, freed)
        return estimateOf(model.id, (g) => free.gpus?.find((x) => x.index === g)?.freeBytes ?? 0)
      },
      refreshHardware: async () => {
        this.refreshes++
        this.onRefresh?.()
        if (this.smiDown) return false
        if (this.failReads > 0) {
          this.failReads--
          return false
        }
        return true
      },
      vramSettleMs: 1,
      loadSettleMs: 400,
      cloud: {
        check: () => undefined,
        props: () => ({ contextLength: 4096, hasVision: false, free: true }),
        fetch: async () => new Response('{}')
      } as unknown as CloudGateway,
      pidFile: join(mkdtempSync(join(tmpdir(), 'rulz-auto-')), 'pids.json'),
      onChange: () => undefined,
      onError: () => undefined,
      spawnServer: (_exe, args) => {
        const name = args[args.indexOf('--alias') + 1]
        this.events.push(`spawn ${name}`)
        if (this.deductOnSpawn) for (const n of o.needs[name] ?? []) o.free[n.index] -= n.bytes
        return new FakeServer(name) as unknown as ChildProcess
      },
      killProcess: (proc) => {
        const p = proc as unknown as FakeServer
        this.events.push(`kill ${p.name}`)
        if (this.failKill.has(p.name)) throw new Error('access denied')
        // The memory shows in the reading until the process is gone.
        setTimeout(() => {
          if (!this.leak) for (const n of o.needs[p.name] ?? []) o.free[n.index] += n.bytes
          p.emit('exit', 0)
        }, this.exitDelayMs)
      },
      ...o.deps
    })
    current = this
  }

  /** Marks a model used now (acquire + release), so the order of these calls is the LRU order. */
  async use(modelId: string): Promise<void> {
    const inst = this.mgr.list().find((i) => i.modelId === modelId)!
    this.mgr.acquire(inst.instanceId)()
    await sleep(3)
  }

  id(modelId: string): string {
    return this.mgr.list().find((i) => i.modelId === modelId)!.instanceId
  }
}

vi.stubGlobal('fetch', async (url: string | URL, init?: RequestInit) => {
  const u = new URL(String(url))
  const inst = current?.mgr.list().find((i) => i.port === Number(u.port))
  if (!current || !inst || (u.pathname !== '/health' && u.pathname !== '/props')) return realFetch(url, init)
  if (u.pathname === '/health') return new Response('{}', { status: current.holdHealth.has(inst.modelName) ? 503 : 200 })
  return new Response('{"default_generation_settings":{"n_ctx":4096}}', { status: 200 })
})

afterEach(async () => {
  if (current) {
    current.holdHealth.clear()
    await current.mgr.unloadAll().catch(() => undefined)
  }
  current = null
})

/** Loads `ids` one after another (each ready before the next), then uses them in the order given by `lru`. */
async function loaded(r: Rig, ids: string[], lru: string[] = ids): Promise<void> {
  for (const id of ids) await r.mgr.load(id, null)
  for (const id of lru) await r.use(id)
}

const caught = async (p: Promise<unknown>): Promise<unknown> => p.then(() => null, (e: unknown) => e)

describe('pure helpers', () => {
  it('fitsPerGpu uses the 5% margin on every GPU and says null when it cannot tell', () => {
    const g = (bytes: number, freeBytes: number) => ({ index: 0, name: '', share: 1, bytes, freeBytes, totalBytes: 24 * G })
    expect(fitsPerGpu({ perGpu: [g(95, 100)] })).toBe(true)
    expect(fitsPerGpu({ perGpu: [g(96, 100)] })).toBe(false)
    expect(fitsPerGpu({ perGpu: [g(1, 100), g(96, 100)] })).toBe(false)
    expect(fitsPerGpu({ perGpu: [] })).toBeNull()
    expect(fitsPerGpu(null)).toBeNull()
  })

  it('adjustFree gives back freed memory, takes reserved memory, and stays within 0 and the total', () => {
    const gpus = [{ index: 0, name: '', freeBytes: 2 * G, totalBytes: 10 * G }, { index: 1, name: '', freeBytes: 1 * G, totalBytes: 10 * G }]
    const out = adjustFree(gpus, [{ perGpu: [{ index: 0, bytes: 20 * G }] }], [{ perGpu: [{ index: 1, bytes: 3 * G }] }])
    expect(out.map((g) => g.freeBytes)).toEqual([10 * G, 0])
  })

  it('freeForFit gives back the freed and the stopping instances, takes nothing for loads still starting, and sums the GPUs the config uses', () => {
    const gpus = [{ index: 0, name: '', freeBytes: 2 * G, totalBytes: 24 * G }, { index: 1, name: '', freeBytes: 8 * G, totalBytes: 24 * G }]
    const on = (index: number, bytes: number) => ({ perGpu: [{ index, bytes }] })
    const local = [
      { instanceId: 'ready', status: 'ready', estimate: on(0, 4 * G) },
      { instanceId: 'other', status: 'ready', estimate: on(0, 5 * G) },
      // Part of a starting load's memory is in the reading already: it is not taken off again (review item 2).
      { instanceId: 'starting', status: 'loading', estimate: on(1, 3 * G) },
      // An instance being unloaded still shows in the reading until its process is gone (review item 6).
      { instanceId: 'ejected', status: 'stopping', estimate: on(1, 1 * G) }
    ]
    const free = freeForFit(gpus, 16 * G, { splitMode: 'auto', mainGpu: 0 }, local, ['ready'])
    expect(free.gpus?.map((g) => g.freeBytes)).toEqual([6 * G, 9 * G])
    expect(free.vramBytes).toBe(15 * G)
    expect(free.ramBytes).toBe(16 * G)
    expect(freeForFit(gpus, 16 * G, { splitMode: 'single', mainGpu: 1 }, local, []).vramBytes).toBe(9 * G)
  })

  it('pickUnloadSet adds in LRU order until it fits, then drops what is not needed; null when nothing is enough', () => {
    const size: Record<string, number> = { a: 1, b: 6, c: 2 }
    const fits = (need: number) => (ids: string[]) => ids.reduce((s, id) => s + size[id], 0) >= need
    expect(pickUnloadSet(['a', 'b', 'c'], fits(1))).toEqual(['a'])
    expect(pickUnloadSet(['a', 'b', 'c'], fits(6))).toEqual(['b'])
    expect(pickUnloadSet(['a', 'b', 'c'], fits(7))).toEqual(['a', 'b'])
    expect(pickUnloadSet(['a', 'b', 'c'], fits(10))).toBeNull()
    expect(pickUnloadSet([], fits(1))).toBeNull()
  })
})

describe('auto-unload in the load path', () => {
  it('a load that fits is not asked about and unloads nothing', async () => {
    const r = new Rig({ needs: { a: [{ index: 0, bytes: 4 * G }], z: [{ index: 0, bytes: 4 * G }] }, free: { 0: 20 * G } })
    await loaded(r, ['a'])
    await r.mgr.load('z', null, undefined, undefined, { autoUnload: 'ask' })
    expect(r.events).toEqual(['spawn a', 'spawn z'])
  })

  it('a load that does not fit offers the least recently used idle models that make it fit, and changes nothing', async () => {
    const r = new Rig({ needs: { a: [{ index: 0, bytes: 4 * G }], b: [{ index: 0, bytes: 4 * G }], z: [{ index: 0, bytes: 5 * G }] }, free: { 0: 10 * G } })
    // b used first, so b is the least recently used.
    await loaded(r, ['a', 'b'], ['b', 'a'])
    const err = await caught(r.mgr.load('z', null, undefined, undefined, { autoUnload: 'ask' }))
    expect(err).toBeInstanceOf(LoadNeedsUnloadError)
    const plan = (err as LoadNeedsUnloadError).plan
    expect(plan.unload.map((u) => u.modelName)).toEqual(['b'])
    expect(plan.unload[0]).toMatchObject({ instanceId: r.id('b'), freesBytes: 4 * G, gpus: [0] })
    expect(plan.message).toContain('b (4.0 GB)')
    expect(plan.changed).toBeUndefined()
    expect(r.events).toEqual(['spawn a', 'spawn b'])
    // A bigger load needs both.
    r.o.needs.y = [{ index: 0, bytes: 8 * G }]
    const both = (await caught(r.mgr.load('y', null, undefined, undefined, { autoUnload: 'ask' }))) as LoadNeedsUnloadError
    expect(both.plan.unload.map((u) => u.modelName)).toEqual(['b', 'a'])
  })

  it('prefers the smallest set: a small least-recently-used model that is not needed is dropped again', async () => {
    const r = new Rig({ needs: { a: [{ index: 0, bytes: 1 * G }], b: [{ index: 0, bytes: 6 * G }], z: [{ index: 0, bytes: 7 * G }] }, free: { 0: 10 * G } })
    await loaded(r, ['a', 'b'], ['a', 'b'])
    const err = (await caught(r.mgr.load('z', null, undefined, undefined, { autoUnload: 'ask' }))) as LoadNeedsUnloadError
    expect(err.plan.unload.map((u) => u.modelName)).toEqual(['b'])
  })

  it("'auto' unloads the chosen models, reads free VRAM again, then loads", async () => {
    const r = new Rig({ needs: { a: [{ index: 0, bytes: 4 * G }], b: [{ index: 0, bytes: 4 * G }], z: [{ index: 0, bytes: 5 * G }] }, free: { 0: 10 * G } })
    await loaded(r, ['a', 'b'], ['a', 'b'])
    const before = r.refreshes
    await r.mgr.load('z', null, undefined, undefined, { autoUnload: 'auto' })
    expect(r.events).toEqual(['spawn a', 'spawn b', 'kill a', 'spawn z'])
    // Once before deciding, once after the unload.
    expect(r.refreshes - before).toBe(2)
    expect(r.mgr.list().map((i) => i.modelName).sort()).toEqual(['b', 'z'])
  })

  it('never offers a model in use, kept, marked busy, at OpenRouter, or the model being loaded', async () => {
    const busy = new Set<string>()
    const r = new Rig({
      needs: { a: [{ index: 0, bytes: 2 * G }], b: [{ index: 0, bytes: 2 * G }], c: [{ index: 0, bytes: 2 * G }], z: [{ index: 0, bytes: 4.5 * G }] },
      free: { 0: 10 * G },
      deps: { busy: (i) => busy.has(i.modelId) }
    })
    await loaded(r, ['a', 'b', 'c'])
    await r.mgr.ensure('cloud/x')
    // Free by the reading 10 - 2*3 = 4 GB; z needs 4.5 GB, so any one of the others would do. a in use, b kept, c busy:
    // none can be offered, so it loads as before.
    const release = r.mgr.acquire(r.id('a'))
    busy.add('c')
    const fits = r.fitCalls
    await r.mgr.load('z', null, undefined, undefined, { autoUnload: 'ask', keep: ['b'] })
    expect(r.fitCalls).toBeGreaterThan(fits)
    expect(r.events).toEqual(['spawn a', 'spawn b', 'spawn c', 'spawn z'])
    release()
    busy.clear()
  })

  it('waits for another load on this PC to finish starting before it reads, and never offers that load', async () => {
    // Review item 2: a starting load's memory is partly in the reading; it is read again once that load is ready.
    const r = new Rig({ needs: { c: [{ index: 0, bytes: 3 * G }], x: [{ index: 0, bytes: 4 * G }], y: [{ index: 0, bytes: 2.5 * G }] }, free: { 0: 10 * G } })
    await loaded(r, ['c'])
    r.holdHealth.add('x')
    const x = r.mgr.load('x', null)
    x.catch(() => undefined)
    await vi.waitFor(() => expect(r.events).toContain('spawn x'))
    const fits = r.fitCalls
    const y = r.mgr.load('y', null, undefined, undefined, { autoUnload: 'auto' })
    y.catch(() => undefined)
    await sleep(100)
    // Still waiting for x: nothing read, nothing decided.
    expect(r.fitCalls).toBe(fits)
    r.holdHealth.clear()
    await Promise.all([x, y])
    // 10 - 3 - 4 = 3 GB free once x is up: y's 2.5 GB fits without unloading c (counting x's 4 GB twice would not).
    expect(r.events).toEqual(['spawn c', 'spawn x', 'spawn y'])
  })

  it('a load still starting after the wait: the load goes as before, nothing is unloaded', async () => {
    const r = new Rig({ needs: { c: [{ index: 0, bytes: 3 * G }], x: [{ index: 0, bytes: 4 * G }], y: [{ index: 0, bytes: 8 * G }] }, free: { 0: 10 * G } })
    await loaded(r, ['c'])
    r.holdHealth.add('x')
    const x = r.mgr.load('x', null)
    x.catch(() => undefined)
    await vi.waitFor(() => expect(r.events).toContain('spawn x'))
    const fits = r.fitCalls
    // loadSettleMs is 400 in the rig.
    await r.mgr.load('y', null, undefined, undefined, { autoUnload: 'auto' })
    expect(r.fitCalls).toBe(fits)
    expect(r.events).toEqual(['spawn c', 'spawn x', 'spawn y'])
    r.holdHealth.clear()
    await x
  })

  it('counts the old instance of the model being reloaded as gone, and never offers it', async () => {
    const r = new Rig({ needs: { a: [{ index: 0, bytes: 6 * G }], b: [{ index: 0, bytes: 3 * G }] }, free: { 0: 10 * G } })
    await loaded(r, ['a', 'b'], ['a', 'b'])
    // Reloading a with other settings: 1 GB free, plus a's own 6 GB: it fits, nothing is asked.
    await r.mgr.load('a', { ...DEFAULT_LOAD_CONFIG, contextLength: 1234 }, undefined, undefined, { autoUnload: 'ask' })
    expect(r.events).toEqual(['spawn a', 'spawn b', 'kill a', 'spawn a'])
    // Bigger now: b is offered, the old a never.
    r.o.needs.a = [{ index: 0, bytes: 9 * G }]
    const err = (await caught(r.mgr.load('a', { ...DEFAULT_LOAD_CONFIG, contextLength: 4321 }, undefined, undefined, { autoUnload: 'ask' }))) as LoadNeedsUnloadError
    expect(err.plan.unload.map((u) => u.modelName)).toEqual(['b'])
  })

  it('a model on GPU 0 is not offered for a load pinned to GPU 1', async () => {
    const r = new Rig({
      needs: { a: [{ index: 0, bytes: 6 * G }], b: [{ index: 1, bytes: 6 * G }], z: [{ index: 1, bytes: 6 * G }] },
      free: { 0: 10 * G, 1: 10 * G },
      configs: { a: { splitMode: 'single', mainGpu: 0 }, b: { splitMode: 'single', mainGpu: 1 }, z: { splitMode: 'single', mainGpu: 1 } }
    })
    await loaded(r, ['a', 'b'], ['a', 'b'])
    const err = (await caught(r.mgr.load('z', null, undefined, undefined, { autoUnload: 'ask' }))) as LoadNeedsUnloadError
    // a is the least recently used, but it is on GPU 0.
    expect(err.plan.unload.map((u) => u.modelName)).toEqual(['b'])
    // With b in use, nothing on GPU 1 can go: the load goes as before.
    const release = r.mgr.acquire(r.id('b'))
    await r.mgr.load('z', null, undefined, undefined, { autoUnload: 'ask' })
    expect(r.events).toEqual(['spawn a', 'spawn b', 'spawn z'])
    release()
  })

  it('when no set of idle models makes it fit, nothing is unloaded and the load goes as before', async () => {
    const r = new Rig({ needs: { a: [{ index: 0, bytes: 2 * G }], z: [{ index: 0, bytes: 30 * G }] }, free: { 0: 10 * G } })
    await loaded(r, ['a'])
    await r.mgr.load('z', null, undefined, undefined, { autoUnload: 'auto' })
    expect(r.events).toEqual(['spawn a', 'spawn z'])
  })

  it('a confirmed set that changed is asked about again, or fails cleanly, with nothing unloaded', async () => {
    const r = new Rig({ needs: { a: [{ index: 0, bytes: 4 * G }], b: [{ index: 0, bytes: 4 * G }], z: [{ index: 0, bytes: 5 * G }] }, free: { 0: 10 * G } })
    await loaded(r, ['a', 'b'], ['a', 'b'])
    const asked = (await caught(r.mgr.load('z', null, undefined, undefined, { autoUnload: 'ask' }))) as LoadNeedsUnloadError
    expect(asked.plan.unload.map((u) => u.modelName)).toEqual(['a'])
    // a starts being used before the confirmed load's turn: b is offered instead.
    const releaseA = r.mgr.acquire(r.id('a'))
    const again = (await caught(r.mgr.load('z', null, undefined, undefined, { autoUnload: { confirmed: [r.id('a')] } }))) as LoadNeedsUnloadError
    expect(again).toBeInstanceOf(LoadNeedsUnloadError)
    expect(again.plan.changed).toBe(true)
    expect(again.plan.unload.map((u) => u.modelName)).toEqual(['b'])
    // Both busy: no other set, so it fails with a sentence and leaves everything loaded.
    const releaseB = r.mgr.acquire(r.id('b'))
    const failed = await caught(r.mgr.load('z', null, undefined, undefined, { autoUnload: { confirmed: [r.id('a')] } }))
    expect(failed).not.toBeInstanceOf(LoadNeedsUnloadError)
    expect((failed as Error).message).toBe('Could not make room for z: a is in use now. Nothing was unloaded.')
    // A confirmed instance that is gone.
    releaseB()
    const gone = await caught(r.mgr.load('z', null, undefined, undefined, { autoUnload: { confirmed: ['no-such-instance'] } }))
    expect((gone as LoadNeedsUnloadError).plan.changed).toBe(true)
    expect(r.events).toEqual(['spawn a', 'spawn b'])
    releaseA()
    // Confirmed and still valid: unloaded, then loaded.
    await r.mgr.load('z', null, undefined, undefined, { autoUnload: { confirmed: [r.id('a')] } })
    expect(r.events).toEqual(['spawn a', 'spawn b', 'kill a', 'spawn z'])
  })

  it('a confirmed load that fits by now unloads nothing', async () => {
    const r = new Rig({ needs: { a: [{ index: 0, bytes: 4 * G }], b: [{ index: 0, bytes: 4 * G }], z: [{ index: 0, bytes: 5 * G }] }, free: { 0: 10 * G } })
    await loaded(r, ['a', 'b'])
    const idA = r.id('a')
    await r.mgr.unload(r.id('b'))
    await r.mgr.load('z', null, undefined, undefined, { autoUnload: { confirmed: [idA] } })
    expect(r.events).toEqual(['spawn a', 'spawn b', 'kill b', 'spawn z'])
  })

  it('stops with a message, without loading, when free VRAM is still too low after the unload', async () => {
    const r = new Rig({ needs: { a: [{ index: 0, bytes: 4 * G }], z: [{ index: 0, bytes: 8 * G }] }, free: { 0: 10 * G } })
    await loaded(r, ['a'])
    r.leak = true
    const before = r.refreshes
    const err = await caught(r.mgr.load('z', null, undefined, undefined, { autoUnload: 'auto' }))
    expect((err as Error).message).toMatch(/^Unloaded a, but z still does not fit in GPU memory \(GPU 0: needs 8\.0 GB, 6\.0 GB free\)\. It was not loaded\.$/)
    expect(r.events).toEqual(['spawn a', 'kill a'])
    // Read before deciding, then up to three times after the unload.
    expect(r.refreshes - before).toBe(4)
    expect(r.mgr.list()).toEqual([])
  })

  it('two overlapping auto loads: the second decides once the first is up, with its memory in the reading', async () => {
    const r = new Rig({ needs: { c: [{ index: 0, bytes: 3 * G }], x: [{ index: 0, bytes: 4 * G }], y: [{ index: 0, bytes: 4 * G }] }, free: { 0: 10 * G } })
    await loaded(r, ['c'])
    r.holdHealth.add('x')
    const x = r.mgr.load('x', null, undefined, undefined, { autoUnload: 'auto' })
    x.catch(() => undefined)
    const y = r.mgr.load('y', null, undefined, undefined, { autoUnload: 'auto' })
    y.catch(() => undefined)
    await vi.waitFor(() => expect(r.events).toContain('spawn x'))
    await sleep(50)
    expect(r.events).toEqual(['spawn c', 'spawn x'])
    r.holdHealth.clear()
    // 3 GB free once x is up: y's 4 GB needs c gone.
    await vi.waitFor(() => expect(r.events).toEqual(['spawn c', 'spawn x', 'kill c', 'spawn y']))
    await Promise.all([x, y])
  })

  it('an instance that starts being used while the plan is made is not unloaded (one synchronous step with the stops)', async () => {
    // Review item 1.
    const r = new Rig({ needs: { a: [{ index: 0, bytes: 4 * G }], b: [{ index: 0, bytes: 4 * G }], z: [{ index: 0, bytes: 5 * G }] }, free: { 0: 10 * G } })
    await loaded(r, ['a', 'b'], ['a', 'b'])
    let release: (() => void) | null = null
    // A chat takes a, the model the plan picks, in a microtask that runs after the plan is made and before the load
    // goes on (awaiting the plan yields).
    r.onFit = () => {
      r.onFit = null
      queueMicrotask(() => (release = r.mgr.acquire(r.id('a'))))
    }
    const err = await caught(r.mgr.load('z', null, undefined, undefined, { autoUnload: 'auto' }))
    expect(release).not.toBeNull()
    expect((err as Error).message).toBe('Could not make room for z: a is in use now. Nothing was unloaded.')
    expect(r.events).toEqual(['spawn a', 'spawn b'])
    release!()
  })

  it('refuse is asked again after planning, in the step of the first stop', async () => {
    // Review item 1: a refusal that comes up while the plan is made stops the load before anything is unloaded.
    const r = new Rig({ needs: { a: [{ index: 0, bytes: 4 * G }], b: [{ index: 0, bytes: 4 * G }], z: [{ index: 0, bytes: 5 * G }] }, free: { 0: 10 * G } })
    await loaded(r, ['a', 'b'], ['a', 'b'])
    let calls = 0
    const refuse = () => (++calls >= 2 ? 'A guided run started.' : null)
    const err = await caught(r.mgr.load('z', null, undefined, refuse, { autoUnload: 'auto' }))
    expect((err as Error).message).toBe('A guided run started.')
    expect(calls).toBe(2)
    expect(r.events).toEqual(['spawn a', 'spawn b'])
  })

  it('a confirmed reload whose old instance came into use meanwhile is refused, and nothing is unloaded', async () => {
    // Review item 3.
    const r = new Rig({ needs: { a: [{ index: 0, bytes: 6 * G }], b: [{ index: 0, bytes: 3 * G }] }, free: { 0: 10 * G } })
    await loaded(r, ['a', 'b'], ['b', 'a'])
    r.o.needs.a = [{ index: 0, bytes: 9 * G }]
    const cfg = { ...DEFAULT_LOAD_CONFIG, contextLength: 4321 }
    const asked = (await caught(r.mgr.load('a', cfg, undefined, undefined, { autoUnload: 'ask' }))) as LoadNeedsUnloadError
    expect(asked.plan.unload.map((u) => u.modelName)).toEqual(['b'])
    const release = r.mgr.acquire(r.id('a'))
    const err = await caught(r.mgr.load('a', cfg, undefined, undefined, { autoUnload: { confirmed: [r.id('b')] } }))
    expect((err as Error).message).toBe('a is in use now, so it was not reloaded. Nothing was unloaded.')
    expect(r.events).toEqual(['spawn a', 'spawn b'])
    release()
  })

  it('a reload that fits but starts being used while free memory is read is refused, and nothing is unloaded', async () => {
    // Grok review: no question is needed, but the reload still waits for nvidia-smi before stopping the old instance.
    const r = new Rig({ needs: { a: [{ index: 0, bytes: 3 * G }], b: [{ index: 0, bytes: 3 * G }] }, free: { 0: 10 * G } })
    await loaded(r, ['a', 'b'], ['b', 'a'])
    const cfg = { ...DEFAULT_LOAD_CONFIG, contextLength: 4321 }
    let release: (() => void) | null = null
    r.onRefresh = () => {
      if (!release) release = r.mgr.acquire(r.id('a'))
    }
    const err = await caught(r.mgr.load('a', cfg, undefined, undefined, { autoUnload: 'ask' }))
    expect((err as Error).message).toBe('a is in use now, so it was not reloaded. Nothing was unloaded.')
    expect(r.events).toEqual(['spawn a', 'spawn b'])
    release!()
  })

  it('when nvidia-smi cannot be read before deciding, the load goes as before', async () => {
    // Review item 4: a failed read repeats the old reading, so nothing is decided on it.
    const r = new Rig({ needs: { a: [{ index: 0, bytes: 4 * G }], z: [{ index: 0, bytes: 8 * G }] }, free: { 0: 10 * G } })
    await loaded(r, ['a'])
    r.smiDown = true
    const fits = r.fitCalls
    await r.mgr.load('z', null, undefined, undefined, { autoUnload: 'ask' })
    expect(r.fitCalls).toBe(fits)
    expect(r.events).toEqual(['spawn a', 'spawn z'])
  })

  it('when no reading after the unload succeeds, the load goes on instead of failing', async () => {
    // Review item 4: three failed reads after the unload are not "still does not fit".
    const r = new Rig({ needs: { a: [{ index: 0, bytes: 4 * G }], z: [{ index: 0, bytes: 8 * G }] }, free: { 0: 10 * G } })
    await loaded(r, ['a'])
    r.leak = true
    let reads = 0
    r.onRefresh = () => {
      if (++reads === 2) r.smiDown = true
    }
    const before = r.refreshes
    await r.mgr.load('z', null, undefined, undefined, { autoUnload: 'auto' })
    expect(r.events).toEqual(['spawn a', 'kill a', 'spawn z'])
    expect(r.refreshes - before).toBe(4)
  })

  it('a stop that fails says which models were unloaded and that the new one was not loaded', async () => {
    // Review item 5.
    const r = new Rig({ needs: { a: [{ index: 0, bytes: 4 * G }], b: [{ index: 0, bytes: 4 * G }], z: [{ index: 0, bytes: 9 * G }] }, free: { 0: 10 * G } })
    await loaded(r, ['a', 'b'], ['a', 'b'])
    r.failKill.add('b')
    const err = await caught(r.mgr.load('z', null, undefined, undefined, { autoUnload: 'auto' }))
    expect((err as Error).message).toBe('Could not unload b to make room for z: access denied. a was unloaded; z was not loaded.')
    expect(r.events).toEqual(['spawn a', 'spawn b', 'kill a', 'kill b'])
    expect(r.mgr.list().map((i) => i.modelName)).not.toContain('z')
  })

  it('a model being unloaded counts as gone, so an unrelated model is not offered', async () => {
    // Review item 6: nvidia-smi still shows a stopping model's memory until its process is gone.
    const r = new Rig({ needs: { a: [{ index: 0, bytes: 6 * G }], b: [{ index: 0, bytes: 3.5 * G }], z: [{ index: 0, bytes: 3.5 * G }] }, free: { 0: 10 * G } })
    await loaded(r, ['a', 'b'], ['b', 'a'])
    // Without a counted as gone, 0.5 GB is free and unloading b (3.5 GB) would be offered.
    r.exitDelayMs = 300
    const ejecting = r.mgr.unload(r.id('a'))
    await r.mgr.load('z', null, undefined, undefined, { autoUnload: 'ask' })
    expect(r.events).toEqual(['spawn a', 'spawn b', 'kill a', 'spawn z'])
    await ejecting
  })

  it('a reload whose old instance has no memory estimate goes as before', async () => {
    // Review item 7: what the reload gives back can't be told, so it would offer needless unloads.
    const r = new Rig({ needs: { a: [{ index: 0, bytes: 6 * G }], b: [{ index: 0, bytes: 3 * G }] }, free: { 0: 10 * G }, noEstimate: ['a'] })
    await loaded(r, ['a', 'b'], ['b', 'a'])
    // 1 GB free by the reading; without a's own 6 GB added back, unloading b would be offered for a 3.5 GB reload.
    r.o.needs.a = [{ index: 0, bytes: 3.5 * G }]
    const fits = r.fitCalls
    await r.mgr.load('a', { ...DEFAULT_LOAD_CONFIG, contextLength: 1234 }, undefined, undefined, { autoUnload: 'ask' })
    expect(r.fitCalls).toBe(fits)
    expect(r.events).toEqual(['spawn a', 'spawn b', 'kill a', 'spawn a'])
  })

  it('a load that puts no layers on the GPU is never asked about', async () => {
    // Review item 8.
    const r = new Rig({ needs: { a: [{ index: 0, bytes: 8 * G }], z: [{ index: 0, bytes: 4 * G }] }, free: { 0: 10 * G }, configs: { z: { gpuLayers: 0 } } })
    await loaded(r, ['a'])
    const fits = r.fitCalls
    await r.mgr.load('z', null, undefined, undefined, { autoUnload: 'ask' })
    expect(r.fitCalls).toBe(fits)
    expect(r.events).toEqual(['spawn a', 'spawn z'])
  })

  it('with "unload the previous model" on, nothing changes: no estimate, everything else on this PC goes', async () => {
    const r = new Rig({ needs: { a: [{ index: 0, bytes: 4 * G }], z: [{ index: 0, bytes: 30 * G }] }, free: { 0: 10 * G }, unloadPrevious: true })
    await loaded(r, ['a'])
    const calls = r.fitCalls
    const refreshes = r.refreshes
    await r.mgr.load('z', null, undefined, () => null, { autoUnload: 'ask' })
    expect(r.events).toEqual(['spawn a', 'kill a', 'spawn z'])
    expect(r.fitCalls).toBe(calls)
    expect(r.refreshes).toBe(refreshes)
  })

  it('without the option a load goes as it always did, even when it does not fit', async () => {
    const r = new Rig({ needs: { a: [{ index: 0, bytes: 4 * G }], z: [{ index: 0, bytes: 8 * G }] }, free: { 0: 10 * G } })
    await loaded(r, ['a'])
    await r.mgr.load('z', null)
    await r.mgr.ensure('y')
    expect(r.events).toEqual(['spawn a', 'spawn z', 'spawn y'])
    expect(r.fitCalls).toBe(0)
  })
})

describe('HardwareMonitor.readFresh (review items 4 and 9)', () => {
  afterEach(() => {
    smi.answer = null
    smi.runs = 0
  })
  const csv = (usedMiB: number) => `0, GPU, ${usedMiB}, 24576, 0\n`

  it('runs nvidia-smi once when no refresh is under way, and says the reading is fresh', async () => {
    smi.answer = (cb) => setTimeout(() => cb(null, csv(1000)), 1)
    const hw = new HardwareMonitor(() => undefined)
    expect(await hw.readFresh()).toBe(true)
    expect(smi.runs).toBe(1)
    expect(hw.snapshot().gpus[0].memUsedMiB).toBe(1000)
  })

  it('waits for a refresh already under way and reads once more after it', async () => {
    smi.answer = (cb) => setTimeout(() => cb(null, csv(smi.runs * 100)), 5)
    const hw = new HardwareMonitor(() => undefined)
    void hw.refresh()
    expect(await hw.readFresh()).toBe(true)
    expect(smi.runs).toBe(2)
    expect(hw.snapshot().gpus[0].memUsedMiB).toBe(200)
  })

  it('says not fresh when nvidia-smi fails, and the snapshot keeps the previous reading', async () => {
    smi.answer = (cb) => setTimeout(() => cb(null, csv(1000)), 1)
    const hw = new HardwareMonitor(() => undefined)
    await hw.readFresh()
    smi.answer = (cb) => setTimeout(() => cb(Object.assign(new Error('timed out'), { code: 'ETIMEDOUT' }), ''), 1)
    expect(await hw.readFresh()).toBe(false)
    expect(hw.snapshot().gpus[0].memUsedMiB).toBe(1000)
    smi.answer = (cb) => setTimeout(() => cb(null, csv(500)), 1)
    expect(await hw.readFresh()).toBe(true)
  })
})

describe('auto-unload through the API server', () => {
  let stop: (() => Promise<void>) | null = null
  afterEach(async () => {
    await stop?.()
    stop = null
  })

  const serve = async (r: Rig, settings: Partial<ApiServerSettings>) => {
    const s: ApiServerSettings = { ...DEFAULT_SETTINGS.apiServer, port: 0, cors: false, ...settings }
    const probe = await import('node:http').then((http) => http.createServer())
    await new Promise<void>((res) => probe.listen(0, '127.0.0.1', () => res()))
    s.port = (probe.address() as { port: number }).port
    await new Promise<void>((res) => probe.close(() => res()))
    const server = new ApiServer({
      instances: r.mgr,
      getModels: () => ['a', 'b', 'z'].map(entry),
      getSettings: () => s,
      getLoadDefaults: () => ({ config: DEFAULT_LOAD_CONFIG, custom: false }),
      setLoadDefaults: async () => undefined,
      estimate: () => null,
      gpus: () => [],
      onStatus: () => undefined,
      onRequest: () => undefined
    })
    await server.start()
    stop = async () => void (await server.stop())
    return (model: string) =>
      realFetch(`http://127.0.0.1:${s.port}/v1/chat/completions`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model, messages: [{ role: 'user', content: 'hi' }] }) })
  }

  it('refuses by default with 409 model_wont_fit, naming the models, and unloads nothing', async () => {
    const r = new Rig({ needs: { a: [{ index: 0, bytes: 4 * G }], b: [{ index: 0, bytes: 4 * G }], z: [{ index: 0, bytes: 5 * G }] }, free: { 0: 10 * G } })
    await loaded(r, ['a', 'b'], ['a', 'b'])
    const ask = await serve(r, {})
    const res = await ask('z')
    expect(res.status).toBe(409)
    const body = (await res.json()) as { error: { message: string; type: string; code: string } }
    expect(body.error.code).toBe('model_wont_fit')
    expect(body.error.type).toBe('invalid_request_error')
    expect(body.error.message).toContain('Unloading a (4.0 GB)')
    expect(body.error.message).toContain('"a"')
    expect(body.error.message).toContain('Let the API server unload idle models to make room')
    expect(r.events).toEqual(['spawn a', 'spawn b'])
  })

  it('with the setting on, unloads the least recently used idle model and loads', async () => {
    const r = new Rig({ needs: { a: [{ index: 0, bytes: 4 * G }], b: [{ index: 0, bytes: 4 * G }], z: [{ index: 0, bytes: 5 * G }] }, free: { 0: 10 * G } })
    await loaded(r, ['a', 'b'], ['a', 'b'])
    const ask = await serve(r, { autoUnloadIdle: true })
    const res = await ask('z')
    // The fake z has no real server behind its port, so the request itself fails upstream; the load is the point.
    expect(res.status).not.toBe(409)
    expect(r.events).toEqual(['spawn a', 'spawn b', 'kill a', 'spawn z'])
  })

  it('a request for a model that fits is not refused', async () => {
    const r = new Rig({ needs: { a: [{ index: 0, bytes: 4 * G }], z: [{ index: 0, bytes: 2 * G }] }, free: { 0: 10 * G } })
    await loaded(r, ['a'])
    const ask = await serve(r, {})
    const res = await ask('z')
    expect(res.status).not.toBe(409)
    expect(r.events).toEqual(['spawn a', 'spawn z'])
  })
})

describe('the setting', () => {
  it('is off by default and is kept by the settings parser', () => {
    expect(parseSettings({}).apiServer.autoUnloadIdle).toBe(false)
    expect(parseSettings({ apiServer: { ...DEFAULT_SETTINGS.apiServer, autoUnloadIdle: true } }).apiServer.autoUnloadIdle).toBe(true)
    expect(parseSettings({ apiServer: { ...DEFAULT_SETTINGS.apiServer, autoUnloadIdle: 'yes' } }).apiServer.autoUnloadIdle).toBe(false)
  })
})
