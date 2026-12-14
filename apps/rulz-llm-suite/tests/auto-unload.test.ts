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
import { ApiServer } from '../src/main/server/apiServer'
import { parseSettings } from '../src/main/settings/schema'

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
      estimate: (model) => (model.cloud ? null : estimateOf(model.id, (g) => o.free[g] ?? 0)),
      // As main's fitEstimate: the reading, adjusted by the app's own helper (freed given back, starting loads reserved).
      fitEstimate: (model, cfg, freed) => {
        this.fitCalls++
        const read = Object.keys(o.free).map((k) => ({ index: Number(k), name: `GPU ${k}`, freeBytes: Math.max(0, o.free[Number(k)]), totalBytes: 24 * G }))
        const local = this.mgr.list().filter((i) => !i.host && !i.cloud)
        const free = freeForFit(read, 64 * G, cfg, local, freed)
        return estimateOf(model.id, (g) => free.gpus?.find((x) => x.index === g)?.freeBytes ?? 0)
      },
      refreshHardware: async () => void this.refreshes++,
      vramSettleMs: 1,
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
        if (!this.leak) for (const n of o.needs[p.name] ?? []) o.free[n.index] += n.bytes
        setTimeout(() => p.emit('exit', 0), 2)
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

  it('freeForFit gives back the freed instances, reserves loads still starting, and sums the GPUs the config uses', () => {
    const gpus = [{ index: 0, name: '', freeBytes: 2 * G, totalBytes: 24 * G }, { index: 1, name: '', freeBytes: 8 * G, totalBytes: 24 * G }]
    const on = (index: number, bytes: number) => ({ perGpu: [{ index, bytes }] })
    const local = [
      { instanceId: 'ready', status: 'ready', estimate: on(0, 4 * G) },
      { instanceId: 'starting', status: 'loading', estimate: on(1, 3 * G) },
      { instanceId: 'starting-freed', status: 'loading', estimate: on(1, 1 * G) }
    ]
    const free = freeForFit(gpus, 16 * G, { splitMode: 'auto', mainGpu: 0 }, local, ['ready', 'starting-freed'])
    expect(free.gpus?.map((g) => g.freeBytes)).toEqual([6 * G, 6 * G])
    expect(free.vramBytes).toBe(12 * G)
    expect(free.ramBytes).toBe(16 * G)
    expect(freeForFit(gpus, 16 * G, { splitMode: 'single', mainGpu: 1 }, local, []).vramBytes).toBe(4 * G)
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

  it('never offers a model in use, kept, marked busy, still loading, at OpenRouter, or the model being loaded', async () => {
    const busy = new Set<string>()
    const r = new Rig({
      needs: { a: [{ index: 0, bytes: 2 * G }], b: [{ index: 0, bytes: 2 * G }], c: [{ index: 0, bytes: 2 * G }], d: [{ index: 0, bytes: 2 * G }], z: [{ index: 0, bytes: 1.5 * G }] },
      free: { 0: 10 * G },
      deps: { busy: (i) => busy.has(i.modelId) }
    })
    await loaded(r, ['a', 'b', 'c'])
    await r.mgr.ensure('cloud/x')
    r.holdHealth.add('d')
    void r.mgr.load('d', null).catch(() => undefined)
    await vi.waitFor(() => expect(r.events).toContain('spawn d'))
    // Free by the reading 10 - 2*4 = 2 GB, and d (starting) is reserved too: 0 GB. z needs 1.5 GB, so any one of the others
    // would do. a in use, b kept, c busy, d loading: none can be offered, so it loads as before.
    const release = r.mgr.acquire(r.id('a'))
    busy.add('c')
    await r.mgr.load('z', null, undefined, undefined, { autoUnload: 'ask', keep: ['b'] })
    expect(r.events).toEqual(['spawn a', 'spawn b', 'spawn c', 'spawn d', 'spawn z'])
    release()
    busy.clear()
    r.holdHealth.clear()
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

  it('two overlapping loads: the second counts the memory of the first, still loading, before deciding', async () => {
    const r = new Rig({ needs: { c: [{ index: 0, bytes: 3 * G }], x: [{ index: 0, bytes: 4 * G }], y: [{ index: 0, bytes: 4 * G }] }, free: { 0: 10 * G } })
    await loaded(r, ['c'])
    // From here nvidia-smi lags: a starting load's memory does not show yet.
    r.deductOnSpawn = false
    r.holdHealth.add('x')
    const x = r.mgr.load('x', null, undefined, undefined, { autoUnload: 'auto' })
    x.catch(() => undefined)
    const y = r.mgr.load('y', null, undefined, undefined, { autoUnload: 'auto' })
    y.catch(() => undefined)
    // x fits in the 7 GB free; y would too by the reading, but x's 4 GB is spoken for, so c goes first.
    await vi.waitFor(() => expect(r.events).toEqual(['spawn c', 'spawn x', 'kill c', 'spawn y']))
    r.holdHealth.clear()
    await Promise.all([x, y])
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
